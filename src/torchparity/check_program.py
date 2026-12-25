import random
import time
import traceback
from collections import deque
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field

import torch
from torch._dynamo.exc import TorchDynamoException
from torch._dynamo.utils import counters

from torchparity.compare import Mismatch, compare_runs, exceeds_float32, explained_by_tpu
from torchparity.compile_configs import Config
from torchparity.copied_outputs import without_lost_views
from torchparity.float64_reference import CallsInContext, CastRecord, RandomDraws, to_float64, watch_eager
from torchparity.program_loader import Program, build_target, load_module, unload_module
from torchparity.tensor_inputs import NUDGED, TensorFactory, snapshot, tensor_device
from torchparity.tie_order import ReversedTies, may_pick
from torchparity.uncompiled_errors import lies_in_float64, without_uncompiled_errors
from torchparity.value_paths import Leaf, flatten, normalize_repr

DIVERGED = "Float64RunDiverged"
CUDA_FAILURES = ("CUDA error", "CUDA driver error", "CUDA out of memory", "AcceleratorError")
RANDOM_SKIP = "the program draws random numbers, which this configuration draws in another order"
# These backends run the operations of the program as they are, therefore they draw what the uncompiled run draws.
DRAWS_AS_UNCOMPILED = ("eager", "aot_eager")
NUDGES = (0, 1, 2)
DYNAMO_TRACE = "\nfrom user code:"


@dataclass
class Run:
    """The leaves of one run of a program, or the error that ended the run."""

    leaves: list[Leaf] | None
    error: str | None = None
    error_type: str | None = None
    seconds: float = 0.0
    random_draws: bool = False
    casts: CastRecord | None = None
    exception: tuple[str, str] | None = None
    compiled: dict | None = None
    # The path of the gradients that the run would have given, for an error of the backward pass.
    failed_at: str = ""


@dataclass
class Verdict:
    """The outcome of checking one program on one device against several configurations."""

    status: str
    device: str
    findings: list[dict] = field(default_factory=list)
    eager_error: str | None = None
    seconds: float = 0.0
    skipped: list[dict] = field(default_factory=list)
    compiled: dict[str, dict] = field(default_factory=dict)
    random: bool = False

    def to_dict(self) -> dict:
        """Return the verdict as a plain dictionary, with what each configuration compiled and what it skipped."""
        found = {
            "status": self.status,
            "device": self.device,
            "findings": self.findings,
            "eager_error": self.eager_error,
            "seconds": round(self.seconds, 3),
        }
        if self.compiled:
            found["compiled"] = self.compiled
        if self.random:
            found["random"] = True
        if self.skipped:
            found["skipped"] = self.skipped
        return found


def seed_everything(seed: int) -> None:
    """Seed the generators that a program may draw from."""
    random.seed(seed)
    torch.manual_seed(seed)


def default_scenario(module, f, T: TensorFactory):
    """Call f on inputs(T) and on each input variant CALLS times, then run backward and probe aliasing."""
    makers = [module.inputs] + [getattr(module, name) for name in getattr(module, "VARIANTS", ())]
    calls = int(getattr(module, "CALLS", 1))
    observed = []
    out = None
    args: tuple = ()
    for make in makers:
        args = make(T)
        if not isinstance(args, tuple):
            args = (args,)
        for a in args:
            if isinstance(a, torch.Tensor) and a.requires_grad and not a.is_leaf:
                a.retain_grad()
        for _ in range(calls):
            out = f(*args)
            observed.append({"out": snapshot(out), "args": snapshot(list(args))})
    grad = getattr(module, "GRAD", None)
    if grad is None:
        grad = any(isinstance(a, torch.Tensor) and a.requires_grad for a in args)
    if grad and torch.is_grad_enabled():
        observed.append({"grads": _backward(out, args, T)})
    target = getattr(f, "_orig_mod", None)
    if isinstance(target, torch.nn.Module):
        observed.append({"module": _module_state(target)})
    if getattr(module, "PROBE", True):
        observed.append({"probe": _probe_aliasing(out, args)})
    return observed


def _module_state(target: torch.nn.Module) -> dict:
    """Return the gradients of the parameters and the buffers of a module under test."""
    return {
        "grads": {name: snapshot(p.grad) for name, p in target.named_parameters()},
        "buffers": {name: snapshot(b) for name, b in target.named_buffers()},
    }


def _tensors_in(value) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (list, tuple, deque)):
        return [t for item in value for t in _tensors_in(item)]
    if isinstance(value, dict):
        return [t for item in value.values() for t in _tensors_in(item)]
    return []


def _backward(out, args, T: TensorFactory):
    roots = [t for t in _tensors_in(out) if t.requires_grad and (t.is_floating_point() or t.is_complex())]
    if not roots:
        return "no differentiable output"
    torch.autograd.backward(roots, [T.like(t) for t in roots])
    return [snapshot(a.grad) if isinstance(a, torch.Tensor) else None for a in args]


def _storage_sharing(tensors: list[torch.Tensor]) -> list[int | None]:
    """Return, for each tensor with elements, the position of the first earlier tensor that shares its storage."""
    first: dict[int, int] = {}
    found: list[int | None] = []
    for i, t in enumerate(tensors):
        storage = t.untyped_storage()
        pointer = storage.data_ptr() if t.numel() and storage.nbytes() else None
        found.append(first.get(pointer) if pointer is not None else None)
        if pointer is not None:
            first.setdefault(pointer, i)
    return found


def _probe_aliasing(out, args):
    """Map the storage that outputs and inputs share, then add one to each floating output in place."""
    returned = _tensors_in(out)
    sharing = _storage_sharing(returned + _tensors_in(list(args)))
    raised = []
    with torch.no_grad():
        for t in returned:
            if not (t.is_floating_point() or t.is_complex()):
                continue
            try:
                t.add_(1)
                raised.append(None)
            except RuntimeError as exc:
                raised.append(type(exc).__name__)
    return {"outputs": len(returned), "storage": sharing, "raised": raised, "args": snapshot(list(args))}


def run_program(
    program: Program,
    device: str,
    config: Config | None = None,
    reference: bool = False,
    seed: int = 0,
    inference: bool = False,
    casts: CastRecord | None = None,
    fill: bool = False,
    nudge: int | None = None,
    reverse_ties: bool = False,
) -> Run:
    """Run a program once, eagerly, as the float64 reference with the casts of eager, or compiled.

    With fill, an eager run writes fixed values into the memory that the program leaves uninitialized.
    With a nudge, a seed, each float32 and float64 input moves by one step up or down.
    With reverse_ties, an eager run gives the equal values of an unstable sort in reverse order.
    """
    start = time.perf_counter()
    if config is not None:
        torch._dynamo.reset()
        counters.clear()
    # Module-level code that draws random numbers draws the same values in every run.
    seed_everything(seed)
    if device == "tpu":
        # TorchTPU multiplies float32 matrices in bfloat16 unless a program asks for more.
        torch.set_float32_matmul_precision("highest")
    try:
        module = load_module(program, device)
    except (Exception, SystemExit) as exc:
        return Run(None, _error_summary(exc), type(exc).__name__, time.perf_counter() - start)
    draws = RandomDraws(device)
    record = CastRecord()
    replay = casts if casts is not None else CastRecord()
    replay.rewind()
    try:
        with torch.set_grad_enabled(not (inference or (config is not None and config.inference))):
            seed_everything(seed)
            target = build_target(module)
            if reference:
                f = to_float64(target, replay)
            elif config is not None:
                f = config.compile(target)
            elif reverse_ties:
                f = CallsInContext(target, ReversedTies)
            else:
                f = CallsInContext(target, lambda: watch_eager(draws, record, fill))
            T = TensorFactory(device, reference=reference, nudge=nudge)
            with config.run_context() if config is not None else nullcontext():
                if hasattr(module, "scenario"):
                    observed = module.scenario(f, T)
                else:
                    observed = default_scenario(module, f, T)
            if device == "cuda":
                torch.cuda.synchronize()
            leaves = flatten(observed) + flatten(snapshot(_plain_globals(module)), "globals")
        if reference and not replay.complete():
            detail = "the float64 run took another path than the uncompiled run"
            return Run(None, detail, DIVERGED, time.perf_counter() - start)
        compiled = _compiled_parts() if config is not None else None
        seconds = time.perf_counter() - start
        return Run(leaves, seconds=seconds, random_draws=draws.seen, casts=record, compiled=compiled)
    except (Exception, SystemExit) as exc:
        seconds, failed_at = time.perf_counter() - start, _gradients_missed(exc)
        raised = _raised(exc)
        return Run(None, _error_summary(exc), type(exc).__name__, seconds, exception=raised, failed_at=failed_at)
    finally:
        unload_module(module)


def _compiled_parts() -> dict:
    """Return the graphs that Dynamo built and the graph breaks it met in the last compiled run."""
    return {
        "graphs": int(counters["stats"]["unique_graphs"]),
        "graph_breaks": int(sum(counters["graph_break"].values())),
    }


PLAIN_SCALARS = (type(None), bool, int, float, complex, str, bytes, torch.Tensor)


def _plain_globals(module) -> dict:
    """Return the data that a program keeps in module globals, such as a list that fn appends to."""
    return {name: value for name, value in vars(module).items() if not name.startswith("__") and _is_plain(value)}


def _is_plain(value) -> bool:
    if isinstance(value, PLAIN_SCALARS):
        return True
    if isinstance(value, (list, tuple, set, frozenset, deque)):
        return all(_is_plain(v) for v in value)
    if isinstance(value, dict):
        return all(_is_plain(k) and _is_plain(v) for k, v in value.items())
    return False


def _raised(exc: BaseException) -> tuple[str, str] | None:
    """Return the type and normalized message of an exception that the program raised, or None for the compiler."""
    if isinstance(exc, TorchDynamoException):
        return None
    return type(exc).__name__, normalize_repr(str(exc).split(DYNAMO_TRACE)[0].rstrip())


def _gradients_missed(exc: BaseException) -> str:
    """Return the path of the gradients in the default scenario for an exception of its backward pass, or ''."""
    observed: list = []
    for frame, _ in traceback.walk_tb(exc.__traceback__):
        if frame.f_code is default_scenario.__code__:
            observed = frame.f_locals["observed"]
        elif frame.f_code is _backward.__code__:
            return f"[{len(observed)}]['grads']"
    return ""


def _error_summary(exc: BaseException) -> str:
    cause = getattr(exc, "inner_exception", None) or exc.__cause__
    if cause is not None and type(exc).__name__ in ("BackendCompilerFailed", "InductorError", "ConversionError"):
        return f"{type(exc).__name__}: {_error_summary(cause)}"
    text = [line for line in str(exc).strip().splitlines() if line.strip()]
    head = text[0] if text else ""
    if len(head) > 300:
        head = head[:297] + "..."
    frames = traceback.extract_tb(exc.__traceback__)
    where = f" (at {frames[-1].filename.rsplit('/', 2)[-1]}:{frames[-1].lineno})" if frames else ""
    return f"{type(exc).__name__}: {head}{where}"


def check_program(
    program: Program,
    device: str,
    configs: list[Config],
    seed: int = 0,
    repeat_eager: bool = True,
    invalid_inputs: bool = False,
    on_stage: Callable[[str], object] | None = None,
) -> Verdict:
    """Check a program on one device: uncompiled, float64, each configuration, and a repeat after a difference.

    on_stage receives the name of each run before it starts: uncompiled, float64, or a configuration.
    """
    stage = on_stage or _no_stage
    start = time.perf_counter()
    tensors = tensor_device(device, [config.name for config in configs])
    stage("uncompiled")
    eager = run_program(program, tensors, seed=seed)
    if eager.leaves is None:
        if eager.error_type == DIVERGED or any(marker in (eager.error or "") for marker in CUDA_FAILURES):
            return Verdict("invalid", device, eager_error=eager.error, seconds=time.perf_counter() - start)
        findings, skipped = _check_raising(program, tensors, configs, seed, eager, invalid_inputs, stage)
        status = "mismatch" if findings else "invalid"
        seconds = time.perf_counter() - start
        return Verdict(status, device, findings, eager_error=eager.error, seconds=seconds, skipped=skipped)
    baselines: dict[bool, tuple[Run, list[Leaf] | None]] = {}
    on_cpu: dict[bool, list[Leaf] | None] = {}
    tied: dict[bool, set[str]] = {}
    findings = []
    skipped = []
    compiled_parts = {}
    for config in configs:
        if eager.random_draws:
            if config.backend == "inductor":
                config = config.with_fallback_random()
            elif not config.own_random and config.backend not in DRAWS_AS_UNCOMPILED:
                skipped.append({"config": config.name, "reason": RANDOM_SKIP})
                continue
        if config.inference not in baselines:
            stage("uncompiled")
            plain = run_program(program, tensors, seed=seed, inference=True) if config.inference else eager
            stage("float64")
            baselines[config.inference] = (plain, _reference(program, tensors, seed, plain, config.inference))
        plain, reference = baselines[config.inference]
        if plain.leaves is None:
            skipped.append({"config": config.name, "reason": f"the uncompiled run without grad raised {plain.error}"})
            continue
        stage(config.name)
        compiled = run_program(program, tensors, config=config, seed=seed)
        if compiled.leaves is None and config.fullgraph and compiled.error_type == "Unsupported":
            skipped.append({"config": config.name, "reason": f"fullgraph refuses the graph break: {compiled.error}"})
            continue
        if compiled.leaves is None:
            place = {"path": compiled.failed_at} if compiled.failed_at else {}
            findings.append({"config": config.name, "kind": "error", "error": compiled.error, **place})
            if any(marker in (compiled.error or "") for marker in CUDA_FAILURES):
                # A CUDA failure breaks every later run of this process, the repeat included.
                repeat_eager = False
                break
            continue
        compiled_parts[config.name] = compiled.compiled
        beyond_tpu = device == "tpu" and exceeds_float32(plain.leaves)
        values = not (plain.random_draws and config.own_random) and not beyond_tpu
        moved: list[list[Leaf]] = []
        mismatches = compare_runs(plain.leaves, compiled.leaves, reference, values)
        if values and any(_may_be_amplified_rounding(m) for m in mismatches):
            stage("uncompiled")
            nudged = [run_program(program, tensors, seed=seed, inference=config.inference, nudge=n) for n in NUDGES]
            moved = [run.leaves for run in nudged if run.leaves is not None]
            mismatches = compare_runs(plain.leaves, compiled.leaves, reference, values, moved)
        if mismatches and config.flushes_subnormals:
            stage("uncompiled")
            with _flushed_subnormals():
                flushed = run_program(program, tensors, seed=seed, inference=config.inference)
            if flushed.leaves is not None:
                paths = {m.path for m in mismatches}
                left = compare_runs(flushed.leaves, compiled.leaves, reference, values, moved)
                mismatches = [m for m in left if m.path in paths]
        if device == "tpu":
            mismatches = [m for m in mismatches if not explained_by_tpu(m)]
        if device == "cuda" and any(lies_in_float64(m) for m in mismatches):
            if config.inference not in on_cpu:
                stage("float64")
                on_cpu[config.inference] = _reference(program, "cpu", seed, plain, config.inference)
            mismatches = without_uncompiled_errors(mismatches, compiled.leaves, on_cpu[config.inference], moved)
        if config.returns_copies:
            mismatches = without_lost_views(mismatches, plain.leaves, compiled.leaves)
        if mismatches and may_pick(program.source):
            if config.inference not in tied:
                stage("uncompiled")
                again = run_program(program, tensors, seed=seed, inference=config.inference, reverse_ties=True)
                other = compare_runs(plain.leaves, again.leaves, None) if again.leaves is not None else []
                tied[config.inference] = {m.path for m in other}
            mismatches = [m for m in mismatches if m.path not in tied[config.inference]]
        if mismatches:
            severity = "gross" if any(m.severity == "gross" for m in mismatches) else "precision"
            findings.append(
                {
                    "config": config.name,
                    "kind": "mismatch",
                    "severity": severity,
                    "mismatches": [m.to_dict() for m in mismatches[:8]],
                }
            )
    # Only a difference needs the repeat that tells a nondeterministic program from a compiled one.
    if any(f["kind"] == "mismatch" for f in findings) and repeat_eager:
        stage("uncompiled")
        again = run_program(program, tensors, seed=seed, fill=True)
        if again.leaves is None or compare_runs(eager.leaves, again.leaves, None):
            findings = [f for f in findings if f["kind"] == "error"]
            if not findings:
                return Verdict("nondeterministic", device, seconds=time.perf_counter() - start)
    status = "ok"
    if any(f["kind"] == "mismatch" for f in findings):
        status = "mismatch"
    elif findings:
        status = "error"
    elif not any(parts["graphs"] for parts in compiled_parts.values()):
        status = "not-compiled"
    return Verdict(
        status,
        device,
        findings,
        seconds=time.perf_counter() - start,
        skipped=skipped,
        compiled=compiled_parts,
        random=eager.random_draws,
    )


@contextmanager
def _flushed_subnormals():
    """Set each number below the smallest normal number of its type to zero on the CPU."""
    torch.set_flush_denormal(True)
    try:
        yield
    finally:
        torch.set_flush_denormal(False)


def _may_be_amplified_rounding(mismatch: Mismatch) -> bool:
    """Return whether a difference lies in values whose rounding the nudged runs measure."""
    number = mismatch.kind == "python" and mismatch.error is not None
    return number or (mismatch.kind == "value" and mismatch.dtype in [str(d).removeprefix("torch.") for d in NUDGED])


def _no_stage(name: str) -> None:
    pass


def _reference(program: Program, device: str, seed: int, eager: Run, inference: bool) -> list[Leaf] | None:
    if eager.leaves is None or eager.random_draws:
        return None
    # A TPU holds each float64 number in two float32 numbers, which round more than the float64 of a CPU.
    first = "cpu" if device == "tpu" else device
    reference = run_program(program, first, reference=True, seed=seed, inference=inference, casts=eager.casts)
    if reference.leaves is None and reference.error_type != DIVERGED and first != "cpu":
        reference = run_program(program, "cpu", reference=True, seed=seed, inference=inference, casts=eager.casts)
    return reference.leaves


def _check_raising(
    program: Program,
    device: str,
    configs: list[Config],
    seed: int,
    eager: Run,
    invalid_inputs: bool,
    stage: Callable[[str], object],
) -> tuple[list[dict], list[dict]]:
    """Return the findings of a program whose uncompiled run raises, and the skipped configurations."""
    findings = []
    skipped = []
    without_grad = None
    for config in configs:
        uncompiled = eager
        if config.inference:
            stage("uncompiled")
            without_grad = without_grad or run_program(program, device, seed=seed, inference=True)
            uncompiled = without_grad
            if uncompiled.leaves is not None:
                skipped.append({"config": config.name, "reason": "the uncompiled run raises only with grad"})
                continue
        stage(config.name)
        compiled = run_program(program, device, config=config, seed=seed)
        if any(marker in (compiled.error or "") for marker in CUDA_FAILURES):
            break
        if compiled.leaves is not None and invalid_inputs:
            kind, detail = "accepts-invalid", "the compiled run returned a result"
        elif compiled.leaves is None and compiled.exception is not None and compiled.exception != uncompiled.exception:
            kind, detail = "exception", f"the compiled run raised {compiled.error}"
        else:
            continue
        mismatch = Mismatch("", kind, "gross", f"the uncompiled run raised {uncompiled.error}; {detail}")
        findings.append(
            {
                "config": config.name,
                "kind": "accepts-invalid" if kind == "accepts-invalid" else "mismatch",
                "severity": "gross",
                "mismatches": [mismatch.to_dict()],
            }
        )
    return findings, skipped
