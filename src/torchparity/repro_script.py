import ast

from torchparity.compile_configs import CONFIGS, Config
from torchparity.finding_causes import path_tokens
from torchparity.reduce import _python_literal
from torchparity.tensor_inputs import SPECIAL_VALUES

SETTINGS = ("GRAD", "CALLS", "PROBE", "VARIANTS")
KEPT_FUNCTIONS = ("fn", "scenario", "inputs", "make_data", "build")

SPECIAL_HELPER = """
def special(shape, dtype, p=0.4):
    values = torch.tensor({values}, dtype=torch.float64)
    picks = values[torch.randint(0, len(values), shape)]
    chosen = torch.rand(shape) < p
    return torch.where(chosen, picks, torch.randn(shape).double()).to(dtype)
"""

SNAP_HELPER = """
def snap(value, seen=()):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if id(value) in seen:
        return "<cycle>"
    if isinstance(value, dict):
        return {k: snap(v, (*seen, id(value))) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        items = [snap(v, (*seen, id(value))) for v in value]
        return type(value)(*items) if hasattr(value, "_fields") else type(value)(items)
    try:
        return copy.deepcopy(value)
    except Exception:
        return value
"""

LIKE = "torch.randn(tuple({t}.shape), dtype=torch.float64).to(torch.bfloat16).to(torch.float16).to({t})"


class _FactoryCallRewriter(ast.NodeTransformer):
    """Rewrites the calls of the tensor factory T into plain torch calls on the device of the finding."""

    def __init__(self, device: str):
        self.device = device
        self.uses_special = False
        self.uses_snap = False

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        func = node.func
        if not (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "T"):
            return node
        kwargs = {k.arg: ast.unparse(k.value) for k in node.keywords}
        args = [ast.unparse(a) for a in node.args]
        dtype = kwargs.get("dtype", "torch.float32")
        name = func.attr
        if name == "snap":
            self.uses_snap = True
            return ast.Call(ast.Name("snap", ast.Load()), node.args, [])
        if name == "like":
            return ast.parse(LIKE.format(t=args[0]), mode="eval").body
        if name in ("randn", "rand"):
            shape = _shape(args)
            if name == "randn" and "complex" in dtype:
                expr = f"torch.randn({shape}, dtype=torch.complex64).to({dtype})"
            else:
                expr = f"torch.{name}({shape})" + ("" if dtype == "torch.float32" else f".to({dtype})")
        elif name == "randint":
            low, high, *dims = args
            dtype = kwargs.get("dtype", "torch.int64")
            expr = f"torch.randint({low}, {high}, {_shape(dims)})" + ("" if dtype == "torch.int64" else f".to({dtype})")
        elif name == "perm":
            dtype = kwargs.get("dtype", "torch.int64")
            expr = f"torch.randperm({args[0]})" + ("" if dtype == "torch.int64" else f".to({dtype})")
        elif name == "mask":
            expr = f"(torch.rand({_shape(args)}) < {kwargs.get('p', '0.5')})"
        elif name == "special":
            self.uses_special = True
            expr = f"special({_shape(args)}, {dtype}, {kwargs.get('p', '0.4')})"
        elif name == "tensor":
            expr = f"torch.tensor({args[0]}" + ("" if dtype == "torch.float32" else f", dtype={dtype}") + ")"
        else:
            return node
        if self.device != "cpu":
            expr += f".to({self.device!r})"
        if kwargs.get("requires_grad") == "True":
            expr += ".requires_grad_()"
        return ast.parse(expr, mode="eval").body

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.value, ast.Name) and node.value.id == "T" and node.attr == "device":
            return ast.Constant(self.device)
        return node


def _shape(dims: list[str]) -> str:
    return f"({', '.join(dims)}{',' if len(dims) == 1 else ''})"


def compile_call(config: Config, target: str = "fn") -> str:
    """Return the text of the torch.compile call of a target for a configuration."""
    parts = []
    if config.backend != "inductor":
        parts.append(f"backend={config.backend!r}")
    if config.mode:
        parts.append(f"mode={config.mode!r}")
    if config.dynamic is not None:
        parts.append(f"dynamic={config.dynamic}")
    if config.options:
        parts.append(f"options={dict(config.options)!r}")
    return f"torch.compile({target}" + "".join(f", {p}" for p in parts) + ")"


def _module_constant(tree: ast.Module, name: str, default):
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in stmt.targets):
            return ast.literal_eval(stmt.value)
    return default


def _has_module_state(tree: ast.Module) -> bool:
    """Return whether a run of the program could change state that outlives it: globals or class attributes."""
    if any(isinstance(node, (ast.Global, ast.Nonlocal)) for node in ast.walk(tree)):
        return True
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and not all(isinstance(t, ast.Name) and t.id in SETTINGS for t in stmt.targets):
            if not isinstance(stmt.value, ast.Constant):
                return True
        if isinstance(stmt, ast.ClassDef) and any(isinstance(s, (ast.Assign, ast.AnnAssign)) for s in stmt.body):
            return True
    return False


def _compiled_name(names: set[str]) -> str:
    for name, call in (("build", "build()"), ("fn", "fn"), ("Model", "Model()")):
        if name in names:
            return call
    return "fn"


def _access(tokens: list) -> str:
    text = ""
    for token in tokens:
        if isinstance(token, str) and token.startswith("."):
            text += token
        else:
            text += f"[{token!r}]"
    return text


def render_repro(source: str, config_name: str, device: str, path: str = "", kind: str = "") -> str:
    """Return a short standalone script that runs a program without compilation and compiled and prints both.

    The script prints the value at the differing path of each run. Its inputs come from torch calls in the
    order of the tensor factory of torchparity, therefore both runs see the values that torchparity checked.
    """
    config = CONFIGS[config_name]
    tree = ast.parse(source)
    rewriter = _FactoryCallRewriter(device)
    body = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and all(isinstance(t, ast.Name) and t.id in SETTINGS for t in stmt.targets):
            continue
        if isinstance(stmt, ast.FunctionDef) and stmt.args.args and stmt.args.args[-1].arg == "T":
            stmt.args.args = stmt.args.args[:-1]
        body.append(rewriter.visit(stmt))
    names = {s.name for s in tree.body if isinstance(s, (ast.FunctionDef, ast.ClassDef))}
    scenario = "scenario" in names
    tokens = path_tokens(path)
    if scenario:
        lines, shown = _scenario_run(tokens)
    else:
        lines, shown = _default_run(tree, config, tokens)
    fresh = _has_module_state(tree)
    target = _compiled_name(names)
    head = ["def run(compiled):"]
    if fresh:
        # Each run gets the program in a fresh module, as torchparity loads it, since a run may change its state.
        head.append('    program = runpy.run_path(__file__, run_name="program")')
        lines = [line.replace("scenario(f)", 'program["scenario"](f)') for line in lines]
        lines = [line.replace("inputs()", 'program["inputs"]()') for line in lines]
        target = f'program["{target.removesuffix("()")}"]' + ("()" if target.endswith("()") else "")
    head += [
        "    torch.manual_seed(0)",
        f"    f = {compile_call(config, target)} if compiled else {target}",
    ]
    imports = _imports(tree, rewriter, fresh)
    helpers = [SPECIAL_HELPER.format(values=_python_literal(list(SPECIAL_VALUES)))] if rewriter.uses_special else []
    helpers += [SNAP_HELPER] if rewriter.uses_snap or "snap(" in "\n".join(lines) else []
    run = "\n".join(head + lines)
    main = _main(shown, kind, config.inference)
    if fresh:
        main = 'if __name__ == "__main__":\n' + "\n".join("    " + line if line else "" for line in main.split("\n"))
    parts = [imports, ast.unparse(ast.Module(body, [])), *helpers, run, main]
    return "\n\n\n".join(part.strip() for part in parts if part.strip()) + "\n"


def _imports(tree: ast.Module, rewriter: _FactoryCallRewriter, fresh: bool) -> str:
    present = {a.name for s in tree.body if isinstance(s, ast.Import) for a in s.names}
    needed = {"torch"} - present
    if rewriter.uses_snap:
        needed.add("copy")
    if fresh:
        needed.add("runpy")
    return "\n".join(f"import {name}" for name in sorted(needed, key=lambda n: (n == "torch", n)))


def _default_run(tree: ast.Module, config: Config, tokens: list) -> tuple[list[str], str]:
    """Return the body of run for a program with fn and inputs, and the access of the differing value."""
    calls = int(_module_constant(tree, "CALLS", 1))
    variants = list(_module_constant(tree, "VARIANTS", []))
    makers = ["inputs", *variants]
    observation = tokens[0] if tokens and isinstance(tokens[0], int) else 0
    section = tokens[1] if len(tokens) > 1 and isinstance(tokens[1], str) else "out"
    rest = tokens[2:]
    lines = []
    if len(makers) * calls == 1 or section in ("grads", "probe"):
        last = (
            makers[-1] if section in ("grads", "probe") else makers[min(observation // max(calls, 1), len(makers) - 1)]
        )
        earlier = makers[: makers.index(last)]
        for maker in earlier:
            lines += [f"    args = {maker}()", *(["    f(*args)"] * calls)]
        lines.append(f"    args = {last}()")
        if section == "grads":
            lines += [
                "    for a in args:",
                "        if isinstance(a, torch.Tensor) and a.requires_grad and not a.is_leaf:",
                "            a.retain_grad()",
            ]
        lines += ["    out = f(*args)"] * (calls if section in ("grads", "probe") else observation % calls + 1)
        if section == "grads":
            lines += [
                "    leaves = torch.utils._pytree.tree_leaves(out)",
                "    roots = [t for t in leaves if isinstance(t, torch.Tensor) and t.requires_grad]",
                f"    torch.autograd.backward(roots, [{LIKE.format(t='t')} for t in roots])",
                "    return [a.grad if isinstance(a, torch.Tensor) else None for a in args]",
            ]
        elif section == "probe":
            lines += [
                "    raised = []",
                "    with torch.no_grad():",
                "        for t in torch.utils._pytree.tree_leaves(out):",
                "            if isinstance(t, torch.Tensor) and (t.is_floating_point() or t.is_complex()):",
                "                try:",
                "                    t.add_(1)",
                "                    raised.append(None)",
                "                except RuntimeError as exc:",
                "                    raised.append(type(exc).__name__)",
                '    return {"raised": raised, "args": list(args)}',
            ]
        else:
            lines.append("    return out" if section == "out" else "    return args")
        return lines, _access(rest)
    lines += [
        "    observed = []",
        f"    for make in ({', '.join(makers)}{',' if len(makers) == 1 else ''}):",
        "        args = make()",
        f"        for _ in range({calls}):",
        "            out = f(*args)",
        "            observed.append({'out': snap(out), 'args': snap(list(args))})",
        f"    return observed[{observation}]",
    ]
    return lines, _access([section, *rest]) if section in ("out", "args") else ""


def _scenario_run(tokens: list) -> tuple[list[str], str]:
    observation = tokens[0] if tokens and isinstance(tokens[0], int) else None
    if observation is None:
        return ["    return scenario(f)"], ""
    return [f"    return scenario(f)[{observation}]"], _access(tokens[1:])


def _main(shown: str, kind: str, inference: bool) -> str:
    label = f"result{shown}" if shown else "result"
    if kind == "accepts-invalid":
        statements = [
            "try:",
            "    run(False)",
            "except Exception as exc:",
            '    print("uncompiled run raised", type(exc).__name__, exc)',
            'print("compiled run returned", run(True))',
        ]
    else:
        # The uncompiled result prints first; a compile error or a crash then ends the script at the compiled run.
        statements = [
            "uncompiled = run(False)",
            f'print("uncompiled {label}:", uncompiled{shown})',
            "compiled = run(True)",
            f'print("compiled {label}:  ", compiled{shown})',
        ]
    if kind in ("value", "nonfinite") and shown:
        statements.append(
            f'print("largest difference:", (uncompiled{shown}.double() - compiled{shown}.double()).abs().max().item())'
        )
    if inference:
        statements = ["with torch.no_grad():", *("    " + line for line in statements)]
    return "\n".join(statements)
