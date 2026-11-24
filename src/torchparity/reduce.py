import ast
import copy
import itertools
import math
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from torchparity.tensor_inputs import TensorFactory

KEEP_NAMES = {"fn", "inputs", "scenario", "make_data", "build", "Model", "GRAD", "CALLS", "PROBE"}
DRAWS = ("randn", "rand", "randint", "special", "mask", "perm")
TENSOR_KINDS = ("value", "nonfinite", "shape", "requires_grad")
job_ids = itertools.count()


class CheckPool(Protocol):
    """The part of a worker pool that reduction and triage use."""

    workers: list[Any]

    def run(self, jobs: Iterator[dict], on_result: Callable[[dict], None]) -> None:
        """Check each job and pass its result to on_result."""


@dataclass
class Target:
    """The mismatch that a reduction keeps: its configuration, device, kind, path section, and leaf type."""

    config: str
    device: str
    kind: str
    gross: bool
    section: str
    leaf: str


def error_key(message: str) -> str:
    """Return the part of a compile error that identifies it across programs."""
    text = re.sub(r"\(at ([^):]*)(:\d+)?\)", r"(at \1)", message)
    text = re.sub(r"torchparity_program_\d+", "program", text)
    return re.sub(r"\d+", "N", text).strip()[:120]


def error_type(message: str) -> str:
    """Return the exception names that open a compile error, such as "InductorError: CppCompileError"."""
    found = re.match(r"(?:\w+: )*\w+(?=:)", message)
    return found.group(0) if found else message.split(":")[0]


def path_section(path: str) -> str:
    """Return the part of a default scenario that a path lies in, or the observation of a scenario program."""
    found = re.search(r"\['(out|args|grads|probe)'\]", path)
    if found:
        return found.group(1)
    observation = re.match(r"\[\d+\]", path)
    return observation.group(0) if observation else ""


def leaf_type(mismatch: dict) -> str:
    """Return the types of the eager and compiled values of a mismatch, or the dtype of a tensor difference."""
    found = re.fullmatch(r"(?:eager|uncompiled) (.*), compiled (.*)", mismatch.get("detail", ""), re.DOTALL)
    if mismatch["kind"] in ("python", "type", "dtype") and found:
        return "/".join(_value_type(text) for text in found.groups())
    return (mismatch.get("dtype") or "tensor") if mismatch["kind"] in TENSOR_KINDS else ""


def _value_type(text: str) -> str:
    if text.startswith("tensor ("):
        return text.rsplit(" ", 1)[-1]
    if text.startswith("torch."):
        return text.removeprefix("torch.")
    try:
        return type(ast.literal_eval(text)).__name__
    except (ValueError, SyntaxError, TypeError):
        pass
    opening = {"'": "str", '"': "str", "[": "list", "(": "tuple", "{": "dict"}
    if text[:1] in opening:
        return opening[text[:1]]
    name = re.match(r"[A-Za-z_]\w*", text)
    return name.group(0) if name else "repr"


def keeps_target(result: dict, target: Target) -> bool:
    """Return whether a check result still shows the target mismatch or compile error."""
    verdict = result.get("verdict", {})
    if target.kind.startswith("error:"):
        return any(
            f.get("config") == target.config
            and f.get("kind") == "error"
            and "error:" + error_key(f.get("error", "")) == target.kind
            for f in verdict.get("findings", [])
        )
    if verdict.get("status") != "mismatch":
        return False
    for finding in verdict.get("findings", []):
        if finding.get("config") != target.config:
            continue
        for mismatch in finding.get("mismatches", []):
            if (
                mismatch["kind"] == target.kind
                and (not target.gross or mismatch["severity"] == "gross")
                and path_section(mismatch["path"]) == target.section
                and _same_leaf(leaf_type(mismatch), target.leaf, mismatch["kind"])
            ):
                return True
    return False


def _same_leaf(found: str, wanted: str, kind: str) -> bool:
    # A verdict saved before mismatches named their dtype gives each tensor leaf the type "tensor".
    return found == wanted or (wanted == "tensor" and kind in TENSOR_KINDS)


class Reducer:
    """Shrinks a failing program by deleting statements, inputs, and dimensions while the mismatch remains."""

    def __init__(self, pool: CheckPool, target: Target):
        self.pool = pool
        self.target = target
        self.checks = 0

    def fails(self, sources: list[str], repeat_eager: bool = False) -> list[bool]:
        """Check candidate sources in parallel and return which still show the target mismatch."""
        verdicts: dict[int, bool] = {}
        jobs = []
        for source in sources:
            job_id = next(job_ids)
            jobs.append(
                {
                    "id": job_id,
                    "source": source,
                    "device": self.target.device,
                    "configs": [self.target.config],
                    "repeat_eager": repeat_eager,
                    "invalid_inputs": self.target.kind == "accepts-invalid",
                    "timeout": 300,
                }
            )
        index = {job["id"]: i for i, job in enumerate(jobs)}

        def collect(result: dict) -> None:
            verdicts[index[result["id"]]] = keeps_target(result, self.target)

        self.pool.run(iter(jobs), collect)
        self.checks += len(sources)
        return [verdicts.get(i, False) for i in range(len(sources))]

    def reduce(self, source: str, rounds: int = 6) -> str:
        """Return the smallest source found that keeps the target mismatch."""
        current = self.first_failing(source, [literal_inputs(source)])
        for _ in range(rounds):
            before = current
            for transform in (
                self.statements,
                self.returns,
                self.elements,
                self.unused_inputs,
                self.shapes,
                self.module_level,
            ):
                current = transform(current)
            if current == before:
                break
        return current

    def first_failing(self, current: str, candidates: list[str]) -> str:
        """Return the first candidate that keeps the mismatch with a deterministic eager run, or the current source."""
        candidates = [c for c in dict.fromkeys(candidates) if c != current]
        if not candidates:
            return current
        for start in range(0, len(candidates), max(1, len(self.pool.workers))):
            batch = candidates[start : start + len(self.pool.workers)]
            for candidate, failed in zip(batch, self.fails(batch), strict=True):
                if failed and self.fails([candidate], repeat_eager=True)[0]:
                    return candidate
        return current

    def statements(self, source: str) -> str:
        """Delete chunks of statements from the bodies of fn and scenario, halving the chunk size."""
        for function in ("fn", "scenario", "make_data"):
            current = source
            size = None
            while True:
                tree = ast.parse(current)
                body = _function_body(tree, function)
                if body is None:
                    break
                count = len(body) - 1 if body and isinstance(body[-1], ast.Return) else len(body)
                if count == 0:
                    break
                size = count if size is None else size
                candidates = []
                for start in range(0, count, size):
                    trial = copy.deepcopy(tree)
                    trial_body = _required_function(trial, function).body
                    del trial_body[start : start + size]
                    if not trial_body:
                        trial_body.append(ast.Pass())
                    candidates.append(ast.unparse(trial) + "\n")
                    if size == 1:
                        candidates += self.unwrapped(tree, function, start)
                chosen = self.first_failing(current, candidates)
                if chosen != current:
                    current = chosen
                    continue
                if size == 1:
                    break
                size = max(1, size // 2)
            source = current
        return source

    def unwrapped(self, tree: ast.Module, function: str, index: int) -> list[str]:
        """Return candidates that replace a compound statement by one of its blocks."""
        statement = _required_function(tree, function).body[index]
        blocks = []
        for field in ("body", "orelse", "finalbody"):
            block = getattr(statement, field, None)
            if block:
                blocks.append(block)
        for handler in getattr(statement, "handlers", []) or []:
            blocks.append(handler.body)
        out = []
        for block in blocks:
            if block is getattr(statement, "body", None) and isinstance(statement, ast.FunctionDef):
                continue
            trial = copy.deepcopy(tree)
            _required_function(trial, function).body[index : index + 1] = copy.deepcopy(block)
            out.append(ast.unparse(trial) + "\n")
        return out

    def returns(self, source: str) -> str:
        """Drop elements of the tuple that fn returns."""
        current = source
        while True:
            tree = ast.parse(current)
            body = _function_body(tree, "fn")
            if not body or not isinstance(body[-1], ast.Return) or not isinstance(body[-1].value, ast.Tuple):
                return current
            candidates = []
            for path in _tuple_paths(body[-1].value):
                trial = copy.deepcopy(tree)
                last = _required_function(trial, "fn").body[-1]
                assert isinstance(last, ast.Return) and isinstance(last.value, ast.Tuple)
                container = _tuple_at_path(last.value, path[:-1])
                if len(container.elts) <= 1 and not path[:-1]:
                    continue
                del container.elts[path[-1]]
                candidates.append(ast.unparse(trial) + "\n")
            chosen = self.first_failing(current, candidates)
            if chosen == current:
                return current
            current = chosen

    def elements(self, source: str) -> str:
        """Drop elements of tuple, list, and dict literals in scenario and make_data."""
        current = source
        while True:
            tree = ast.parse(current)
            candidates = []
            for function in ("scenario", "make_data"):
                node = _top_level_function(tree, function)
                if node is None:
                    continue
                literals = [n for n in ast.walk(node) if isinstance(n, (ast.Tuple, ast.List, ast.Dict))]
                for li, literal in enumerate(literals):
                    count = len(literal.keys) if isinstance(literal, ast.Dict) else len(literal.elts)
                    for i in range(count):
                        trial = copy.deepcopy(tree)
                        target = [
                            n
                            for n in ast.walk(_required_function(trial, function))
                            if isinstance(n, (ast.Tuple, ast.List, ast.Dict))
                        ][li]
                        if isinstance(target, ast.Dict):
                            del target.keys[i]
                            del target.values[i]
                        else:
                            del target.elts[i]
                        candidates.append(ast.unparse(trial) + "\n")
            chosen = self.first_failing(current, candidates)
            if chosen == current:
                return current
            current = chosen

    def unused_inputs(self, source: str) -> str:
        """Remove parameters of fn that its body never reads, with their lines in inputs."""
        tree = ast.parse(source)
        fn = _top_level_function(tree, "fn")
        inputs = _top_level_function(tree, "inputs")
        if fn is None or inputs is None or not isinstance(inputs.body[-1], ast.Return):
            return source
        used = {n.id for stmt in fn.body for n in ast.walk(stmt) if isinstance(n, ast.Name)}
        params = [a.arg for a in fn.args.args]
        unused = [p for p in params if p not in used]
        if not unused:
            return source
        trial = copy.deepcopy(tree)
        tfn, tin = _required_function(trial, "fn"), _required_function(trial, "inputs")
        keep = [i for i, p in enumerate(params) if p not in unused]
        tfn.args.args = [tfn.args.args[i] for i in keep]
        last = tin.body[-1]
        assert isinstance(last, ast.Return) and last.value is not None
        elements = last.value.elts if isinstance(last.value, ast.Tuple) else [last.value]
        kept = [elements[i] for i in keep if i < len(elements)]
        last.value = ast.Tuple(kept, ast.Load())
        needed = {n.id for e in kept for n in ast.walk(e) if isinstance(n, ast.Name)}
        lines = tin.body[:-1]
        for stmt in reversed(lines):
            targets = {t.id for t in getattr(stmt, "targets", []) if isinstance(t, ast.Name)}
            value = getattr(stmt, "value", None)
            if targets & needed and value is not None:
                needed |= {n.id for n in ast.walk(value) if isinstance(n, ast.Name)}
        tin.body = [
            s
            for s in lines
            if {t.id for t in getattr(s, "targets", []) if isinstance(t, ast.Name)} & needed
            or not getattr(s, "targets", None)
        ] + [tin.body[-1]]
        return self.first_failing(source, [ast.unparse(trial) + "\n"])

    def shapes(self, source: str) -> str:
        """Shrink the integer sizes passed to the tensor factory in inputs."""
        current = source
        changed = True
        while changed:
            changed = False
            tree = ast.parse(current)
            inputs = _top_level_function(tree, "inputs") or _top_level_function(tree, "scenario")
            if inputs is None:
                return current
            sizes = [
                node
                for node in ast.walk(inputs)
                if isinstance(node, ast.Constant)
                and isinstance(node.value, int)
                and not isinstance(node.value, bool)
                and node.value > 2
                and _inside_factory(inputs, node)
            ]
            candidates = []
            for node in sizes:
                old = node.value
                assert isinstance(old, int)
                for smaller in sorted({old // 2, 2, 1}):
                    if smaller >= old:
                        continue
                    node.value = smaller
                    candidates.append(ast.unparse(tree) + "\n")
                    node.value = old
            chosen = self.first_failing(current, candidates)
            if chosen != current:
                current = chosen
                changed = True
        return current

    def module_level(self, source: str) -> str:
        """Remove module-level definitions and imports that nothing uses, the last ones first."""
        current = source
        progress = True
        while progress:
            progress = False
            tree = ast.parse(current)
            for i in reversed(range(len(tree.body))):
                names = _defined_names(tree.body[i])
                if not names or names & KEEP_NAMES:
                    continue
                rest = ast.unparse(ast.Module(tree.body[:i] + tree.body[i + 1 :], []))
                if any(_mentions_name(rest, name) for name in names):
                    continue
                candidate = rest + "\n"
                if self.first_failing(current, [candidate]) == candidate:
                    current = candidate
                    progress = True
                    break
        return current


class _DrawRecorder(TensorFactory):
    def __init__(self):
        super().__init__("cpu")
        self.drawn: list[torch.Tensor] = []

    def place(self, tensor, requires_grad=False):
        self.drawn.append(tensor.clone())
        return super().place(tensor, requires_grad)


def literal_inputs(source: str, limit: int = 64) -> str:
    """Replace the random inputs of a program by the literal values they draw, when each draw is small."""
    tree = ast.parse(source)
    inputs = _top_level_function(tree, "inputs")
    if inputs is None:
        return source
    calls = [
        n
        for n in _calls_in_order(inputs)
        if isinstance(n.func, ast.Attribute)
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "T"
        and n.func.attr in (*DRAWS, "tensor")
    ]
    namespace: dict = {}
    recorder = _DrawRecorder()
    try:
        exec(compile(source, "<literal>", "exec"), namespace)
        torch.manual_seed(0)
        namespace["inputs"](recorder)
    except Exception:
        return source
    if len(recorder.drawn) != len(calls) or any(t.numel() > limit for t in recorder.drawn):
        return source
    for call, drawn in zip(calls, recorder.drawn, strict=True):
        grad = next((k for k in call.keywords if k.arg == "requires_grad"), None)
        if drawn.numel() == 0:
            text = f"T.randn({', '.join(str(n) for n in drawn.shape)}, dtype={drawn.dtype}"
        else:
            text = f"T.tensor({_python_literal(drawn.tolist())}, dtype={drawn.dtype}"
        text += f", requires_grad={ast.unparse(grad.value)})" if grad is not None else ")"
        replacement = ast.parse(text, mode="eval").body
        assert isinstance(replacement, ast.Call)
        call.func, call.args, call.keywords = replacement.func, replacement.args, replacement.keywords
    return ast.unparse(tree) + "\n"


def _calls_in_order(node: ast.AST) -> list[ast.Call]:
    found: list[ast.Call] = []

    class Visitor(ast.NodeVisitor):
        def visit_Call(self, node: ast.Call) -> None:
            self.generic_visit(node)
            found.append(node)

    Visitor().visit(node)
    return found


def _python_literal(value) -> str:
    if isinstance(value, list):
        return "[" + ", ".join(_python_literal(v) for v in value) + "]"
    if isinstance(value, float):
        if math.isnan(value):
            return "float('nan')"
        if math.isinf(value):
            return "float('inf')" if value > 0 else "float('-inf')"
    return repr(value)


def _top_level_function(tree: ast.Module, name: str) -> ast.FunctionDef | None:
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == name:
            return stmt
    return None


def _required_function(tree: ast.Module, name: str) -> ast.FunctionDef:
    function = _top_level_function(tree, name)
    if function is None:
        raise KeyError(name)
    return function


def _function_body(tree: ast.Module, name: str) -> list | None:
    function = _top_level_function(tree, name)
    return None if function is None else function.body


def _tuple_paths(node: ast.Tuple, prefix: tuple = ()) -> list[tuple]:
    paths = []
    for i, element in enumerate(node.elts):
        if isinstance(element, ast.Tuple):
            paths += _tuple_paths(element, prefix + (i,))
        paths.append(prefix + (i,))
    return paths


def _tuple_at_path(node: ast.Tuple, path: tuple) -> ast.Tuple:
    for i in path:
        node = node.elts[i]
    return node


def _inside_factory(function: ast.FunctionDef, target: ast.Constant) -> bool:
    for node in ast.walk(function):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "T"
            and node.func.attr in DRAWS
        ):
            if any(arg is target for arg in node.args):
                return True
    return False


def _defined_names(stmt: ast.stmt) -> set[str]:
    if isinstance(stmt, (ast.FunctionDef, ast.ClassDef)):
        return {stmt.name}
    if isinstance(stmt, ast.Assign):
        return {t.id for t in stmt.targets if isinstance(t, ast.Name)}
    if isinstance(stmt, (ast.Import, ast.ImportFrom)):
        return {(a.asname or a.name).split(".")[0] for a in stmt.names}
    return set()


def _mentions_name(text: str, name: str) -> bool:
    return any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(ast.parse(text)))
