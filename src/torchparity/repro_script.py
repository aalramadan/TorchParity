import ast

from torchparity.compare import TOLERANCE
from torchparity.compile_configs import CONFIGS, Config
from torchparity.reduce import _python_literal
from torchparity.tensor_inputs import SPECIAL_VALUES

SPECIAL_HELPER = """
def special(shape, dtype, p=0.4):
    values = torch.tensor({values}, dtype=torch.float64)
    picks = values[torch.randint(0, len(values), shape)]
    chosen = torch.rand(shape) < p
    return torch.where(chosen, picks, torch.randn(shape).double()).to(dtype)
"""

SNAP_HELPER = """
def snap(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone().requires_grad_(value.requires_grad)
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(snap(v) for v in value))
    if isinstance(value, (list, tuple)):
        return type(value)(snap(v) for v in value)
    if isinstance(value, dict):
        return {k: snap(v) for k, v in value.items()}
    return copy.deepcopy(value)
"""

FACTORY_HELPER = '''
class T:
    """The tensor factory of torchparity, drawing from the global generator in the same order."""

    device = DEVICE
    snap = staticmethod(snap)

    @staticmethod
    def place(tensor, requires_grad=False):
        tensor = tensor.to(DEVICE)
        return tensor.requires_grad_() if requires_grad else tensor

    @staticmethod
    def randn(*shape, dtype=torch.float32, requires_grad=False):
        base = torch.randn(shape, dtype=torch.complex64) if dtype.is_complex else torch.randn(shape)
        return T.place(base.to(dtype), requires_grad)

    @staticmethod
    def rand(*shape, dtype=torch.float32, requires_grad=False):
        return T.place(torch.rand(shape).to(dtype), requires_grad)

    @staticmethod
    def randint(low, high, *shape, dtype=torch.int64):
        return T.place(torch.randint(low, high, shape).to(dtype))

    @staticmethod
    def perm(n, dtype=torch.int64):
        return T.place(torch.randperm(n).to(dtype))

    @staticmethod
    def mask(*shape, p=0.5):
        return T.place(torch.rand(shape) < p)

    @staticmethod
    def special(*shape, dtype=torch.float32, p=0.4, requires_grad=False):
        return T.place(special(shape, dtype, p), requires_grad)

    @staticmethod
    def tensor(data, dtype=torch.float32, requires_grad=False):
        return T.place(torch.tensor(data, dtype=dtype), requires_grad)

    @staticmethod
    def like(tensor):
        base = torch.randn(tuple(tensor.shape), dtype=torch.float64).to(torch.bfloat16).to(torch.float16)
        return base.to(device=tensor.device, dtype=tensor.dtype)
'''

RUN_HELPER = """
def tensors(value):
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (list, tuple)):
        return [t for item in value for t in tensors(item)]
    if isinstance(value, dict):
        return [t for item in value.values() for t in tensors(item)]
    return []


def backward(out, args):
    roots = [t for t in tensors(out) if t.requires_grad and (t.is_floating_point() or t.is_complex())]
    if not roots:
        return "no differentiable output"
    like = [
        torch.randn(tuple(t.shape), dtype=torch.float64).to(torch.bfloat16).to(torch.float16).to(t.device, t.dtype)
        for t in roots
    ]
    torch.autograd.backward(roots, like)
    return [snap(a.grad) if isinstance(a, torch.Tensor) else None for a in args]


def probe(out, args):
    raised = []
    with torch.no_grad():
        for t in tensors(out):
            if t.is_floating_point() or t.is_complex():
                try:
                    t.add_(1)
                    raised.append(None)
                except RuntimeError as exc:
                    raised.append(type(exc).__name__)
    return {"raised": raised, "args": snap(list(args))}


def show(name, e, c):
    if isinstance(e, torch.Tensor) and isinstance(c, torch.Tensor):
        tol = TOLERANCE.get(e.dtype, 1e-4)
        if e.dtype != c.dtype or e.shape != c.shape:
            print(f"{name}: uncompiled {e.dtype} {tuple(e.shape)}, compiled {c.dtype} {tuple(c.shape)}")
        elif e.requires_grad != c.requires_grad:
            print(f"{name}: uncompiled requires_grad={e.requires_grad}, compiled requires_grad={c.requires_grad}")
        elif not torch.equal(e, c) and not (
            (e.is_floating_point() or e.is_complex()) and torch.allclose(c, e, atol=tol, rtol=tol, equal_nan=True)
        ):
            print(f"{name}: uncompiled {e.flatten()[:8].tolist()}, compiled {c.flatten()[:8].tolist()}")
    elif type(e) is not type(c):
        # Zero gradients where eager has None pass, as in torchparity (PyTorch issue #131794).
        if not (e is None and "['grads']" in name and isinstance(c, torch.Tensor) and not c.count_nonzero()):
            print(f"{name}: uncompiled {type(e).__name__} {e!r}, compiled {type(c).__name__} {c!r}")
    elif isinstance(e, (list, tuple)):
        if len(e) != len(c):
            print(f"{name}: uncompiled has {len(e)} items, compiled {len(c)}")
        for i, (a, b) in enumerate(zip(e, c)):
            show(f"{name}[{i}]", a, b)
    elif isinstance(e, dict):
        if list(e) != list(c):
            print(f"{name}: uncompiled keys {list(e)}, compiled keys {list(c)}")
        for key in e:
            if key in c:
                show(f"{name}[{key!r}]", e[key], c[key])
    elif isinstance(e, float):
        if not (math.isclose(e, c, rel_tol=1e-5, abs_tol=1e-7) or (math.isnan(e) and math.isnan(c))):
            print(f"{name}: uncompiled {e!r}, compiled {c!r}")
    elif e != c:
        print(f"{name}: uncompiled {e!r}, compiled {c!r}")
"""


class _FactoryCallRewriter(ast.NodeTransformer):
    """Rewrites the calls of the tensor factory T into plain torch calls on DEVICE."""

    def __init__(self):
        self.uses_special = False

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        func = node.func
        if not (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "T"):
            return node
        kwargs = {k.arg: ast.unparse(k.value) for k in node.keywords}
        args = [ast.unparse(a) for a in node.args]
        dtype = kwargs.get("dtype", "torch.float32")
        grad = kwargs.get("requires_grad") == "True"
        name = func.attr
        if name in ("randn", "rand"):
            shape = f"({', '.join(args)}{',' if len(args) == 1 else ''})"
            if name == "randn" and "complex" in dtype:
                expr = f"torch.randn({shape}, dtype=torch.complex64).to({dtype})"
            else:
                expr = f"torch.{name}({shape}).to({dtype})"
        elif name == "randint":
            low, high, *dims = args
            dtype = kwargs.get("dtype", "torch.int64")
            expr = f"torch.randint({low}, {high}, ({', '.join(dims)}{',' if len(dims) == 1 else ''})).to({dtype})"
        elif name == "perm":
            expr = f"torch.randperm({args[0]}).to({kwargs.get('dtype', 'torch.int64')})"
        elif name == "mask":
            expr = f"(torch.rand(({', '.join(args)}{',' if len(args) == 1 else ''})) < {kwargs.get('p', '0.5')})"
        elif name == "special":
            self.uses_special = True
            shape = f"({', '.join(args)}{',' if len(args) == 1 else ''})"
            expr = f"special({shape}, {dtype}, {kwargs.get('p', '0.4')})"
        elif name == "tensor":
            expr = f"torch.tensor({args[0]}, dtype={dtype})"
        else:
            return node
        expr += ".to(DEVICE)"
        if grad:
            expr += ".requires_grad_()"
        return ast.parse(expr, mode="eval").body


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


def render_repro(source: str, config_name: str, device: str) -> str:
    """Return a standalone script that runs a program eagerly and compiled and prints both results."""
    config = CONFIGS[config_name]
    tree = ast.parse(source)
    names = {s.name for s in tree.body if isinstance(s, ast.FunctionDef)}
    if "scenario" in names:
        return _render_scenario(source, tree, config, device)
    return _render_default(tree, config, device)


def _module_constant(tree: ast.Module, name: str, default):
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in stmt.targets):
            return ast.literal_eval(stmt.value)
    return default


def _compiled_callable(tree: ast.Module, scope: str = "{}") -> str:
    """Return the expression of the callable that torchparity compiles: build(), fn, or Model()."""
    names = {s.name for s in tree.body if isinstance(s, (ast.FunctionDef, ast.ClassDef))}
    names |= {t.id for s in tree.body if isinstance(s, ast.Assign) for t in s.targets if isinstance(t, ast.Name)}
    for name, call in (("build", "()"), ("fn", ""), ("Model", "()")):
        if name in names:
            return scope.format(name) + call
    return scope.format("fn")


def _runs(config: Config) -> str:
    runs = "uncompiled = run(False)\ncompiled = run(True)"
    if config.inference:
        return "with torch.no_grad():\n    " + runs.replace("\n", "\n    ")
    return runs


def _tolerance() -> str:
    return "{" + ", ".join(f"{dtype}: {tol!r}" for dtype, tol in TOLERANCE.items()) + "}"


def _render_default(tree: ast.Module, config: Config, device: str) -> str:
    grad = _module_constant(tree, "GRAD", None)
    calls = _module_constant(tree, "CALLS", 1)
    probe = _module_constant(tree, "PROBE", True)
    variants = _module_constant(tree, "VARIANTS", [])
    factory = _FactoryCallRewriter()
    body = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in ("GRAD", "CALLS", "PROBE", "VARIANTS") for t in stmt.targets
        ):
            continue
        if isinstance(stmt, ast.FunctionDef) and (stmt.name == "inputs" or stmt.name in variants):
            stmt = factory.visit(stmt)
            stmt.name = "make_" + stmt.name
            stmt.args = ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[])
        body.append(stmt)
    module = ast.unparse(ast.Module(body, []))
    special = SPECIAL_HELPER.format(values=_python_literal(list(SPECIAL_VALUES))) if factory.uses_special else ""
    lines = [
        "def run(compiled):",
        "    random.seed(0)",
        "    torch.manual_seed(0)",
        f"    f = {_compiled_callable(tree)}",
        "    if compiled:",
        f"        f = {compile_call(config, 'f')}",
        "    observed = []",
        f"    for make in [make_inputs{''.join(', make_' + v for v in variants)}]:",
        "        args = make()",
        "        args = args if isinstance(args, tuple) else (args,)",
        "        for a in args:",
        "            if isinstance(a, torch.Tensor) and a.requires_grad and not a.is_leaf:",
        "                a.retain_grad()",
        f"        for _ in range({calls}):",
        "            out = f(*args)",
        '            observed.append({"out": snap(out), "args": snap(list(args))})',
    ]
    if config.inference:
        pass
    elif grad is None:
        lines += [
            "    if any(isinstance(a, torch.Tensor) and a.requires_grad for a in args):",
            '        observed.append({"grads": backward(out, args)})',
        ]
    elif grad:
        lines.append('    observed.append({"grads": backward(out, args)})')
    if probe:
        lines.append('    observed.append({"probe": probe(out, args)})')
    lines.append("    return observed")
    return _join_sections(
        "import copy\nimport math\nimport random\n\nimport torch\nimport torch.nn.functional as F",
        f'DEVICE = "{device}"\nTOLERANCE = {_tolerance()}',
        module,
        special,
        SNAP_HELPER,
        RUN_HELPER,
        "\n".join(lines),
        _runs(config) + "\nshow('result', uncompiled, compiled)",
    )


def _render_scenario(source: str, tree: ast.Module, config: Config, device: str) -> str:
    lines = [
        "def run(compiled):",
        '    namespace = {"__name__": "program"}',
        '    exec(compile(SOURCE, "program.py", "exec"), namespace)',
        "    random.seed(0)",
        "    torch.manual_seed(0)",
        f"    f = {_compiled_callable(tree, 'namespace[{!r}]')}",
        "    if compiled:",
        f"        f = {compile_call(config, 'f')}",
        '    return namespace["scenario"](f, T)',
    ]
    return _join_sections(
        "import copy\nimport random\n\nimport torch",
        f'DEVICE = "{device}"\nSOURCE = {source!r}',
        SPECIAL_HELPER.format(values=_python_literal(list(SPECIAL_VALUES))),
        SNAP_HELPER,
        FACTORY_HELPER,
        "\n".join(lines),
        _runs(config) + "\nprint('uncompiled:', uncompiled)\nprint('compiled:  ', compiled)",
    )


def _join_sections(*parts: str) -> str:
    return "\n\n\n".join(part.strip() for part in parts if part) + "\n"
