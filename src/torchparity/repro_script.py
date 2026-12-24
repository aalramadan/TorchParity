import ast
import inspect

from torchparity.compile_configs import Config, config_on
from torchparity.finding_causes import path_tokens
from torchparity.reduce import _python_literal
from torchparity.tensor_inputs import SPECIAL_VALUES, float_profile, tensor_device

SETTINGS = ("GRAD", "CALLS", "PROBE", "VARIANTS")
KEPT_FUNCTIONS = ("fn", "scenario", "inputs", "make_data", "build")
# TorchTPU multiplies float32 matrices in bfloat16 unless a program asks for more, as a check does.
FULL_PRECISION = 'torch.set_float32_matmul_precision("highest")'
ONE_ARGUMENT = "    args = args if isinstance(args, tuple) else (args,)"

SPECIAL_HELPER = """
def special(shape, dtype, p=0.4):
    values = torch.tensor({values}, dtype=torch.float64)
    picks = values[torch.randint(0, len(values), shape)]
    chosen = torch.rand(shape) < p
    return torch.where(chosen, picks, torch.randn(shape).double()).to(dtype)
"""

PROFILE_HELPER = """
SPECIAL_VALUES = {values}


{float_profile}

def special(shape, dtype, p=0.4, profile="special"):
    if dtype.is_floating_point:
        picks = float_profile(profile, shape, dtype)
        chosen = torch.rand(shape) < p
        base = torch.randn(shape).double()
    else:
        info = torch.iinfo(dtype)
        limits = (info.min, info.min + 1, info.max - 1, info.max, 0, 1, max(info.min, -1))
        picks = torch.tensor(limits, dtype=torch.int64)[torch.randint(0, len(limits), shape)]
        chosen = torch.rand(shape) < p
        base = torch.randint(max(info.min, -4), 5, shape)
    return torch.where(chosen, picks, base).to(dtype)
"""

COMPILED_AUTOGRAD_RUN = """


def run_compiled():
    with compiled_autograd._enable(torch.compile):
        return run(True)"""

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
    if type(value).__name__ == "deque":
        return type(value)([snap(v, (*seen, id(value))) for v in value], value.maxlen)
    try:
        return copy.deepcopy(value)
    except Exception:
        return value
"""

DIFFERS_HELPER = """
def differs(a, b):
    # Values differ beyond rounding, in the sign of a zero, or in their form.
    if type(a) is type(b) is float:
        a, b = torch.tensor(a, dtype=torch.float64), torch.tensor(b, dtype=torch.float64)
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        if (a.dtype, a.shape, a.requires_grad) != (b.dtype, b.shape, b.requires_grad):
            return True
        if not (a.is_floating_point() or a.is_complex()):
            return not torch.equal(a, b)
        eps = torch.finfo(a.dtype).eps
        x, y = (torch.view_as_real(t.detach().to(torch.complex128).resolve_conj()) for t in (a, b))
        limit = (8 * eps * torch.minimum(x.abs(), y.abs())).clamp(min={limit})
        near = (x == y) | (x.isnan() & y.isnan()) | ((x - y).abs() <= limit)
        same_sign = (x != 0) | (y != 0) | (x.signbit() == y.signbit())
        return not bool((near & same_sign).all())
    if type(a).__name__ != type(b).__name__:
        return True
    if isinstance(a, dict):
        return [*map(repr, a)] != [*map(repr, b)] or any(map(differs, a.values(), b.values()))
    if isinstance(a, (list, tuple)) or type(a).__name__ == "deque":
        bounds = [getattr(value, "maxlen", None) for value in (a, b)]
        return len(a) != len(b) or bounds[0] != bounds[1] or any(map(differs, a, b))
    if isinstance(a, (set, frozenset)):
        return sorted(map(repr, a)) != sorted(map(repr, b))
    if hasattr(a, "__dict__") and not callable(a):
        return differs(vars(a), vars(b))
    return re.sub(" at 0x[0-9a-f]+", "", repr(a)) != re.sub(" at 0x[0-9a-f]+", "", repr(b))
"""
# The uncompiled value lies within a third of the allowance of its float64 value, therefore a reported value
# lies at least two thirds of the allowance from it.
SCRIPT_SHARE = 0.6

LIKE = "torch.randn(tuple({t}.shape), dtype=torch.float64).to(torch.bfloat16).to(torch.float16).to({t})"


class _FactoryCallRewriter(ast.NodeTransformer):
    """Rewrites the calls of the tensor factory T into plain torch calls on the device of the finding."""

    def __init__(self, device: str, without_factory: set[str]):
        self.device = device
        self.without_factory = without_factory
        self.uses_special = False
        self.uses_profiles = False
        self.uses_snap = False

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        func = node.func
        last = node.args[-1] if node.args else None
        if isinstance(func, ast.Name) and func.id in self.without_factory and isinstance(last, ast.Name):
            if last.id == "T":
                node.args = node.args[:-1]
            return node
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
            profile = kwargs.get("profile", "'special'")
            expr = f"special({_shape(args)}, {dtype}, {kwargs.get('p', '0.4')}"
            if profile != "'special'" or "int" in dtype:
                self.uses_profiles = True
                expr += f", {profile}"
            expr += ")"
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
    arguments = {k: v for k, v in config.compile_arguments().items() if v != "inductor"}
    # A backend given as a function appears by its name, which the script imports.
    texts = {k: v.__name__ if callable(v) else repr(v) for k, v in arguments.items()}
    return f"torch.compile({target}" + "".join(f", {k}={v}" for k, v in texts.items()) + ")"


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


def render_repro(
    source: str,
    config_name: str,
    device: str,
    path: str = "",
    kind: str = "",
    random: bool = False,
    allowed: float | None = None,
) -> str:
    """Return a short standalone script that runs a program without compilation and compiled and prints both.

    The script prints the value at the differing path of each run. Its inputs come from torch calls in the
    order of the tensor factory of torchparity, therefore both runs see the values that torchparity checked.
    A random program runs under Inductor with the random numbers of the uncompiled run. The script tells a
    difference from rounding by the error that torchparity allowed at the worst element.
    """
    config = config_on(config_name, device)
    if random and config.backend == "inductor":
        config = config.with_fallback_random()
    tree = ast.parse(source)
    without_factory = {
        s.name for s in tree.body if isinstance(s, ast.FunctionDef) and s.args.args and s.args.args[-1].arg == "T"
    }
    tensors = tensor_device(device, [config_name])
    rewriter = _FactoryCallRewriter(tensors, without_factory)
    # A setting that the program itself reads, such as CALLS in a scenario, stays in the script.
    read = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    body = []
    for stmt in tree.body:
        targets = stmt.targets if isinstance(stmt, ast.Assign) else []
        if targets and all(isinstance(t, ast.Name) and t.id in SETTINGS and t.id not in read for t in targets):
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
    in_globals = path.startswith("globals") and bool(tokens)
    if in_globals:
        # The calls run to their end; then the globals of the program hold the value.
        calls = _scenario_run([])[0] if scenario else _default_run(tree, config, [])[0]
        lines = [line.replace("return ", "result = ", 1) if line.startswith("    return ") else line for line in calls]
        lines.append(f'    return program["{"scenario" if scenario else "inputs"}"].__globals__')
        shown = _access(tokens)
    fresh = in_globals or _has_module_state(tree)
    target = _compiled_name(names)
    head = ["def run(compiled):"]
    if fresh:
        # Each run gets the program in a fresh module, as torchparity loads it, since a run may change its state.
        head.append('    program = runpy.run_path(__file__, run_name="program")')
        lines = [line.replace("scenario(f)", 'program["scenario"](f)') for line in lines]
        lines = [line.replace("inputs()", 'program["inputs"]()') for line in lines]
        target = f'program["{target.removesuffix("()")}"]' + ("()" if target.endswith("()") else "")
    if tensors == "tpu":
        head.append(f"    {FULL_PRECISION}")
    head += [
        "    torch.manual_seed(0)",
        f"    f = {compile_call(config, target)} if compiled else {target}",
    ]
    snaps = rewriter.uses_snap or "snap(" in "\n".join(lines)
    imports = _imports(tree, snaps, fresh, kind in ("accepts-invalid", "exception"))
    if config.compiled_autograd:
        imports += "\nfrom torch._dynamo import compiled_autograd"
    if callable(config.backend):
        imports += f"\n\nfrom torchparity.{config.backend.__name__} import {config.backend.__name__}"
    helpers = []
    if rewriter.uses_special:
        values = _python_literal(list(SPECIAL_VALUES))
        text = PROFILE_HELPER if rewriter.uses_profiles else SPECIAL_HELPER
        helpers.append(text.format(values=values, float_profile=inspect.getsource(float_profile)))
    helpers += [SNAP_HELPER] if snaps else []
    if kind not in ("accepts-invalid", "exception"):
        helpers.append(DIFFERS_HELPER.format(limit=f"{SCRIPT_SHARE * allowed:.3g}" if allowed else "16 * eps"))
    run = "\n".join(head + lines)
    if config.compiled_autograd:
        run += COMPILED_AUTOGRAD_RUN
    main = _main(shown, kind, config)
    if fresh:
        main = 'if __name__ == "__main__":\n' + "\n".join("    " + line if line else "" for line in main.split("\n"))
    parts = [imports, ast.unparse(ast.Module(body, [])), *helpers, run, main]
    return "\n\n\n".join(part.strip() for part in parts if part.strip()) + "\n"


def _imports(tree: ast.Module, snaps: bool, fresh: bool, exceptions: bool) -> str:
    present = {a.name for s in tree.body if isinstance(s, ast.Import) for a in s.names}
    needed = ({"sys", "torch"} if exceptions else {"re", "sys", "torch"}) - present
    if snaps:
        needed.add("copy")
    if fresh:
        needed.add("runpy")
    return "\n".join(f"import {name}" for name in sorted(needed, key=lambda n: (n == "torch", n)))


def _returns_tuple(tree: ast.Module, maker: str) -> bool:
    """Return whether each return of a function of the program is written as a tuple."""
    function = next((s for s in tree.body if isinstance(s, ast.FunctionDef) and s.name == maker), None)
    returns = [node for node in ast.walk(function) if isinstance(node, ast.Return)] if function else []
    return bool(returns) and all(isinstance(node.value, ast.Tuple) for node in returns)


def _default_run(tree: ast.Module, config: Config, tokens: list) -> tuple[list[str], str]:
    """Return the body of run for a program with fn and inputs, and the access of the differing value."""
    calls = int(_module_constant(tree, "CALLS", 1))
    variants = list(_module_constant(tree, "VARIANTS", []))
    makers = ["inputs", *variants]
    observation = tokens[0] if tokens and isinstance(tokens[0], int) else 0
    section = tokens[1] if len(tokens) > 1 and isinstance(tokens[1], str) else "out"
    rest = tokens[2:]
    lines = []
    wrap = [] if all(_returns_tuple(tree, maker) for maker in makers) else [ONE_ARGUMENT]
    # These observations follow the last call of the scenario.
    ending = section in ("grads", "module", "probe")
    with_grads = section == "grads" or (section == "module" and rest[:1] == ["grads"])
    if len(makers) * calls == 1 or ending:
        last = makers[-1] if ending else makers[min(observation // max(calls, 1), len(makers) - 1)]
        earlier = makers[: makers.index(last)]
        for maker in earlier:
            lines += [f"    args = {maker}()", *wrap, *(["    f(*args)"] * calls)]
        lines += [f"    args = {last}()", *wrap]
        if with_grads:
            lines += [
                "    for a in args:",
                "        if isinstance(a, torch.Tensor) and a.requires_grad and not a.is_leaf:",
                "            a.retain_grad()",
            ]
        lines += ["    out = f(*args)"] * (calls if ending else observation % calls + 1)
        if with_grads:
            lines += [
                "    leaves = torch.utils._pytree.tree_leaves(out)",
                "    roots = [t for t in leaves if isinstance(t, torch.Tensor) and t.requires_grad]",
                f"    torch.autograd.backward(roots, [{LIKE.format(t='t')} for t in roots])",
            ]
        if section == "grads":
            lines.append("    return [a.grad if isinstance(a, torch.Tensor) else None for a in args]")
        elif section == "module":
            lines += [
                '    model = getattr(f, "_orig_mod", f)',
                "    grads = {name: p.grad for name, p in model.named_parameters()}",
                '    return {"grads": grads, "buffers": dict(model.named_buffers())}',
            ]
        elif section == "probe":
            lines += [
                "    leaves = torch.utils._pytree.tree_leaves((out, args))",
                "    tensors = [t for t in leaves if isinstance(t, torch.Tensor)]",
                "    storages = [(t.numel() and t.untyped_storage().data_ptr()) or -i for i, t in enumerate(tensors)]",
                "    # For each output and input, the position of the first earlier tensor in the same storage.",
                "    sharing = [storages.index(s) if storages.index(s) < i else None for i, s in enumerate(storages)]",
                "    raised = []",
                "    with torch.no_grad():",
                "        for t in torch.utils._pytree.tree_leaves(out):",
                "            if isinstance(t, torch.Tensor) and (t.is_floating_point() or t.is_complex()):",
                "                try:",
                "                    t.add_(1)",
                "                    raised.append(None)",
                "                except RuntimeError as exc:",
                "                    raised.append(type(exc).__name__)",
                '    return {"storage": sharing, "raised": raised, "args": list(args)}',
            ]
        else:
            lines.append("    return out" if section == "out" else "    return args")
        return lines, _access(rest)
    lines += [
        "    observed = []",
        f"    for make in ({', '.join(makers)}{',' if len(makers) == 1 else ''}):",
        "        args = make()",
        *("    " + line for line in wrap),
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


def _main(shown: str, kind: str, config: Config) -> str:
    compiled_run = "run_compiled()" if config.compiled_autograd else "run(True)"
    label = f"result{shown}" if shown else "result"
    if kind == "accepts-invalid":
        statements = [
            "try:",
            "    run(False)",
            "except Exception as exc:",
            '    print("uncompiled run raised", type(exc).__name__, exc)',
            "try:",
            f"    returned = {compiled_run}",
            "except Exception as exc:",
            '    print("compiled run raised", type(exc).__name__, exc)',
            "else:",
            '    print("compiled run returned", returned)',
            "    sys.exit(1)",
        ]
    elif kind == "exception":
        statements = [
            "def raised(compiled):",
            "    try:",
            f"        {compiled_run} if compiled else run(False)",
            "    except torch._dynamo.exc.TorchDynamoException:",
            "        return None",
            "    except Exception as exc:",
            "        # Dynamo appends the place in the user code to the message.",
            '        return type(exc).__name__, str(exc).split("\\nfrom user code:")[0].rstrip()',
            "    return None",
            "",
            "",
            "uncompiled, compiled = raised(False), raised(True)",
            'print("uncompiled run raised", uncompiled)',
            'print("compiled run raised", compiled)',
            "if None not in (uncompiled, compiled) and uncompiled != compiled:",
            "    sys.exit(1)",
        ]
    else:
        # The uncompiled result prints first; a compile error or a crash then ends the script at the compiled run.
        statements = [
            "uncompiled = run(False)",
            f'print("uncompiled {label}:", uncompiled{shown})',
            f"compiled = {compiled_run}",
            f'print("compiled {label}:  ", compiled{shown})',
        ]
    if kind in ("value", "nonfinite") and shown:
        pair = (f"torch.as_tensor({name}{shown}).to(torch.complex128)" for name in ("uncompiled", "compiled"))
        statements.append(f'print("largest difference:", ({" - ".join(pair)}).abs().max().item())')
    if kind not in ("accepts-invalid", "exception"):
        # The script ends with exit code 1 while it shows the difference, for git bisect run and CI.
        statements += [f"if differs(uncompiled{shown}, compiled{shown}):", "    sys.exit(1)"]
    if config.inference:
        statements = ["with torch.no_grad():", *("    " + line for line in statements)]
    return "\n".join(statements)
