import ast
import re

from torchparity.crash_findings import UNCOMPILED
from torchparity.reduce import CRASH, Target, error_key, path_section
from torchparity.value_paths import normalize_repr

# The frame of CallsInContext, which wraps the program in every run, the uncompiled one included.
CALL_WRAPPER = "float64_reference.py:__call__"
STAGES = (
    ("eager", "Dynamo"),
    ("aot_eager", "AOTAutograd"),
    ("inductor", "Inductor"),
    ("openvino", "OpenVINO"),
    ("onnxruntime", "ONNX Runtime"),
)
NAMED_SECTIONS = ("out", "args", "grads", "probe")
PYTHON_NUMBERS = ("int", "float", "bool")
# The dtypes that reduce.leaf_type names for a tensor, apart from bool, which a Python bool shares.
TENSOR_DTYPES = frozenset(
    {"float16", "bfloat16", "float32", "float64", "int8", "int16", "int32", "int64", "uint8"}
    | {"uint16", "uint32", "uint64", "complex64", "complex128"}
)
PATH_TOKEN = re.compile(r"\[(-?\d+|'[^']*'|\"[^\"]*\")\]|\.(\w+)")


def stage_of(config: str) -> str:
    """Return the stage of torch.compile that a configuration adds last, such as Dynamo, AOTAutograd, or Inductor."""
    for prefix, stage in reversed(STAGES):
        if config == prefix or config.startswith(prefix):
            return stage
    return config


def first_stage(verdict: dict, target: Target) -> str:
    """Return the earliest stage among the configurations of a verdict that show the target's kind and section."""
    configs = {target.config}
    for finding in verdict.get("findings", []):
        if target.kind.startswith("error:") and finding.get("kind") == "error":
            if "error:" + error_key(finding.get("error", "")) == target.kind:
                configs.add(finding["config"])
        elif any(
            m.get("kind") == target.kind and path_section(m.get("path", "")) == target.section
            for m in finding.get("mismatches", [])
            if not target.gross or m.get("severity") == "gross"
        ):
            configs.add(finding["config"])
    order = [stage for _, stage in STAGES]
    return min((stage_of(c) for c in configs), key=lambda s: order.index(s) if s in order else len(order))


def path_tokens(path: str) -> list[int | str]:
    """Split a value path such as [6][1][0].value into its indices, keys, and attribute names."""
    tokens: list[int | str] = []
    for index, attribute in PATH_TOKEN.findall(path):
        if attribute:
            tokens.append("." + attribute)
        elif index.lstrip("-").isdigit():
            tokens.append(int(index))
        else:
            tokens.append(index[1:-1])
    return tokens


def differing_call(source: str, path: str) -> str:
    """Return the operation in fn that produces the value at a differing path, or "" when it cannot be traced."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ""
    functions = {s.name: s for s in tree.body if isinstance(s, ast.FunctionDef)}
    classes = {s.name: s for s in tree.body if isinstance(s, ast.ClassDef)}
    fn = functions.get("fn")
    if fn is None:
        return ""
    tokens = path_tokens(path)
    if "scenario" in functions:
        observed = _observations(functions["scenario"])
        if not tokens or not isinstance(tokens[0], int) or tokens[0] >= len(observed):
            return _last_operation(fn, classes)
        if not _calls_f(observed[tokens[0]]):
            return _mutation(fn) or _last_operation(fn, classes)
        rest = tokens[1:]
    else:
        if len(tokens) < 3 or tokens[1] not in NAMED_SECTIONS:
            return _last_operation(fn, classes)
        if tokens[1] == "args" and isinstance(tokens[2], int):
            params = [a.arg for a in fn.args.args]
            name = params[tokens[2]] if tokens[2] < len(params) else ""
            return _mutation(fn, name) or _last_operation(fn, classes)
        if tokens[1] != "out" and tokens[2] != "storage":
            return _last_operation(fn, classes)
        # The storage list of the probe counts the outputs of fn first, then its inputs.
        rest = tokens[2:] if tokens[1] == "out" else tokens[3:]
    returned = _returned(fn)
    if returned is None:
        return ""
    return _operation(fn, classes, returned, rest)


def _observations(scenario: ast.FunctionDef) -> list[ast.expr]:
    """Return the expressions that a scenario observes, in order, from its list literals and appends."""
    found: list[ast.expr] = []
    for stmt in scenario.body:
        value = None
        if isinstance(stmt, ast.Assign) or isinstance(stmt, ast.AugAssign):
            value = stmt.value
        elif isinstance(stmt, ast.Return):
            value = stmt.value
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            if isinstance(call.func, ast.Attribute) and call.func.attr == "append" and call.args:
                found.append(call.args[0])
            continue
        if isinstance(value, ast.List):
            found += value.elts
        elif isinstance(value, ast.ListComp):
            found.append(value.elt)
    return found


def _calls_f(node: ast.expr) -> bool:
    return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "f" for n in ast.walk(node))


def _returned(fn: ast.FunctionDef) -> ast.expr | None:
    returns = [s for s in ast.walk(fn) if isinstance(s, ast.Return) and s.value is not None]
    return returns[-1].value if returns else None


def _assignment(fn: ast.FunctionDef, name: str) -> ast.expr | None:
    """Return the value of the last assignment to a name in fn."""
    value = None
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            value = node.value
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and isinstance(node.target, ast.Name):
            if node.target.id == name and node.value is not None:
                value = node.value
    return value


def _operation(fn: ast.FunctionDef, classes: dict, node: ast.expr, rest: list, depth: int = 0) -> str:
    """Follow a value through names, literals, and constructor attributes to the operation that makes it."""
    if depth > 12:
        return ""
    if isinstance(node, ast.Name):
        value = _assignment(fn, node.id)
        return _operation(fn, classes, value, rest, depth + 1) if value is not None else f"argument {node.id}"
    if isinstance(node, (ast.Tuple, ast.List)) and rest and isinstance(rest[0], int) and -len(node.elts) <= rest[0]:
        if rest[0] < len(node.elts):
            return _operation(fn, classes, node.elts[rest[0]], rest[1:], depth + 1)
    if isinstance(node, (ast.Tuple, ast.List)) and not rest and len(node.elts) == 1:
        # A difference in a one-element container lies in its element.
        return _operation(fn, classes, node.elts[0], rest, depth + 1)
    if isinstance(node, ast.Dict) and rest and isinstance(rest[0], str):
        for key, value in zip(node.keys, node.values, strict=True):
            if isinstance(key, ast.Constant) and key.value == rest[0]:
                return _operation(fn, classes, value, rest[1:], depth + 1)
    if isinstance(node, (ast.Tuple, ast.List)) and node.elts:
        # A gradient or a whole container depends on every element, therefore each names its operation.
        return ", ".join(dict.fromkeys(_operation(fn, classes, element, [], depth + 1) for element in node.elts))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in classes and rest:
        argument = _constructor_argument(classes[node.func.id], node, rest[0])
        if argument is not None:
            return _operation(fn, classes, argument, rest[1:], depth + 1)
    return _operation_name(node)


def _constructor_argument(cls: ast.ClassDef, call: ast.Call, token) -> ast.expr | None:
    """Return the argument of a constructor call that __init__ stores in the attribute that a path names."""
    if not isinstance(token, str) or not token.startswith("."):
        return None
    init = next((s for s in cls.body if isinstance(s, ast.FunctionDef) and s.name == "__init__"), None)
    if init is None:
        return None
    params = [a.arg for a in init.args.args][1:]
    for node in ast.walk(init):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Name):
            continue
        for target in node.targets:
            if isinstance(target, ast.Attribute) and target.attr == token[1:] and node.value.id in params:
                position = params.index(node.value.id)
                return call.args[position] if position < len(call.args) else None
    return None


def _operation_name(node: ast.expr) -> str:
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute):
            return func.attr
        if isinstance(func, ast.Name):
            return func.id
        return _operation_name(func)
    if isinstance(node, ast.JoinedStr):
        spec = any(isinstance(v, ast.FormattedValue) and v.format_spec is not None for v in node.values)
        return "f-string with a format spec" if spec else "f-string"
    if isinstance(node, (ast.BinOp, ast.UnaryOp, ast.BoolOp)):
        return type(node.op).__name__
    if isinstance(node, ast.Compare):
        return type(node.ops[0]).__name__
    if isinstance(node, ast.Subscript):
        return "subscript"
    if isinstance(node, ast.Attribute):
        return node.attr
    return type(node).__name__


def _mutation(fn: ast.FunctionDef, name: str = "") -> str:
    """Return the last method that fn calls on a parameter, or on the given one, to change it in place."""
    params = {a.arg for a in fn.args.args}
    found = ""
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            receiver = node.func.value
            while isinstance(receiver, (ast.Subscript, ast.Attribute)):
                receiver = receiver.value
            if isinstance(receiver, ast.Name) and (receiver.id == name or (not name and receiver.id in params)):
                found = node.func.attr
    return found


def _last_operation(fn: ast.FunctionDef, classes: dict) -> str:
    returned = _returned(fn)
    return _operation(fn, classes, returned, []) if returned is not None else ""


def normalized_exception(cause: dict) -> str:
    """Return the innermost exception of a compile error without names, numbers, paths, and hashes."""
    message = re.sub(r"(/[\w.+-]+)+/([\w.+-]+)", r"\2", normalize_repr(cause.get("message", "")))
    # Inductor names its generated files by a hash of letters and digits.
    message = re.sub(r"\b[0-9a-zA-Z]{20,}\b|\b[0-9a-f]{12,}\b", "<hash>", message)
    message = re.sub(r"'[^']*'|\"[^\"]*\"", "'<name>'", message)
    message = re.sub(r"\d+", "N", message)
    where = re.sub(r"torchparity_program_\d+\.py", "program", cause.get("where", ""))
    return f"{cause.get('type', '')}: {message[:160]} (in {where})"


def cause_key(verdict: dict, target: Target, record: dict, source: str) -> tuple[str, str, str]:
    """Return the stage, the kind, and the cause of a reduced finding, the key that groups one bug.

    The cause is the operation that makes the differing value, the normalized innermost exception of a
    compile error, or the innermost frames of a crash.
    """
    if target.kind.startswith(CRASH):
        frames = [normalize_repr(frame) for frame in record.get("frames", []) if frame != CALL_WRAPPER]
        stage = UNCOMPILED if target.section == UNCOMPILED else stage_of(target.config)
        return (stage, target.kind, " < ".join(frames[:3]))
    if target.kind.startswith("error:"):
        cause = record.get("cause")
        text = normalized_exception(cause) if cause else re.sub(r"'[^']*'", "'<name>'", target.kind)
        return (first_stage(verdict, target), "error", text)
    path = (record.get("difference") or {}).get("path", "")
    section = target.section if target.section in NAMED_SECTIONS else ""
    number, _, dtype = target.leaf.partition("/")
    if target.kind == "type" and number in PYTHON_NUMBERS and dtype in TENSOR_DTYPES:
        # A compiler that returns every number as a tensor does so whatever operation made the number.
        call = f"Python {number} became a {dtype} tensor"
    elif target.kind == "type" and section == "grads" and "NoneType" in (number, dtype):
        # Whether a graph gives an input a gradient does not depend on the operation of its output.
        call = "None became a gradient" if number == "NoneType" else "a gradient became None"
    else:
        call = differing_call(source, path) if path else ""
    return (first_stage(verdict, target), f"{target.kind} {section}".strip(), call)
