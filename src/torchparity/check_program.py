import random
import time
import traceback
from dataclasses import dataclass, field

import torch

from torchparity.compare import compare_runs
from torchparity.compile_configs import Config
from torchparity.float64_reference import CallsInContext, CastRecord, RandomDraws, to_float64, watch_eager
from torchparity.program_loader import Program, build_target, load_module, unload_module
from torchparity.tensor_inputs import TensorFactory, snapshot
from torchparity.value_paths import Leaf, flatten

INVALID_INPUT_ERRORS = ("RuntimeError", "ValueError", "IndexError")
DIVERGED = "Float64RunDiverged"


@dataclass
class Run:
    """The leaves of one run of a program, or the error that ended the run."""

    leaves: list[Leaf] | None
    error: str | None = None
    error_type: str | None = None
    seconds: float = 0.0
    random_draws: bool = False
    casts: CastRecord | None = None


@dataclass
class Verdict:
    """The outcome of checking one program on one device against several configurations."""

    status: str
    device: str
    findings: list[dict] = field(default_factory=list)
    eager_error: str | None = None
    seconds: float = 0.0
    skipped: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Return the verdict as a plain dictionary, with the configurations that could not run."""
        found = {
            "status": self.status,
            "device": self.device,
            "findings": self.findings,
            "eager_error": self.eager_error,
            "seconds": round(self.seconds, 3),
        }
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
    if getattr(module, "PROBE", True):
        observed.append({"probe": _probe_aliasing(out, args)})
    return observed


def _tensors_in(value) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (list, tuple)):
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


def _probe_aliasing(out, args):
    """Add one to each floating output in place and report the inputs, which change only through aliases."""
    raised = []
    with torch.no_grad():
        for t in _tensors_in(out):
            if not (t.is_floating_point() or t.is_complex()):
                continue
            try:
                t.add_(1)
                raised.append(None)
            except RuntimeError as exc:
                raised.append(type(exc).__name__)
    return {"raised": raised, "args": snapshot(list(args))}


def run_program(
    program: Program,
    device: str,
    config: Config | None = None,
    reference: bool = False,
    seed: int = 0,
    inference: bool = False,
    casts: CastRecord | None = None,
) -> Run:
    """Run a program once, eagerly, as the float64 reference with the casts of eager, or compiled."""
    start = time.perf_counter()
    if config is not None:
        torch._dynamo.reset()
    try:
        module = load_module(program)
    except Exception as exc:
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
            else:
                f = CallsInContext(target, lambda: watch_eager(draws, record))
            T = TensorFactory(device, reference=reference)
            if hasattr(module, "scenario"):
                observed = module.scenario(f, T)
            else:
                observed = default_scenario(module, f, T)
            if device == "cuda":
                torch.cuda.synchronize()
        if reference and not replay.complete():
            detail = "the float64 run took another path than the uncompiled run"
            return Run(None, detail, DIVERGED, time.perf_counter() - start)
        return Run(flatten(observed), seconds=time.perf_counter() - start, random_draws=draws.seen, casts=record)
    except Exception as exc:
        return Run(None, _error_summary(exc), type(exc).__name__, time.perf_counter() - start)
    finally:
        unload_module(module)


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
) -> Verdict:
    """Check a program on one device: eager twice, the float64 reference, then each configuration."""
    start = time.perf_counter()
    eager = run_program(program, device, seed=seed)
    if eager.leaves is None:
        if invalid_inputs and eager.error_type in INVALID_INPUT_ERRORS:
            return _check_invalid(program, device, configs, seed, eager, start)
        return Verdict("invalid", device, eager_error=eager.error, seconds=time.perf_counter() - start)
    if repeat_eager:
        again = run_program(program, device, seed=seed)
        if again.leaves is None or compare_runs(eager.leaves, again.leaves, None):
            return Verdict("nondeterministic", device, seconds=time.perf_counter() - start)
    baselines: dict[bool, tuple[Run, list[Leaf] | None]] = {}
    findings = []
    skipped = []
    for config in configs:
        if config.inference not in baselines:
            plain = run_program(program, device, seed=seed, inference=True) if config.inference else eager
            baselines[config.inference] = (plain, _reference(program, device, seed, plain, config.inference))
        plain, reference = baselines[config.inference]
        if plain.leaves is None:
            skipped.append({"config": config.name, "reason": f"the uncompiled run without grad raised {plain.error}"})
            continue
        compiled = run_program(program, device, config=config, seed=seed)
        if compiled.leaves is None:
            findings.append({"config": config.name, "kind": "error", "error": compiled.error})
            if "CUDA error" in (compiled.error or "") or "AcceleratorError" in (compiled.error or ""):
                break
            continue
        values = not (plain.random_draws and config.own_random)
        mismatches = compare_runs(plain.leaves, compiled.leaves, reference, values)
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
    status = "ok"
    if any(f["kind"] == "mismatch" for f in findings):
        status = "mismatch"
    elif findings:
        status = "error"
    return Verdict(status, device, findings, seconds=time.perf_counter() - start, skipped=skipped)


def _reference(program: Program, device: str, seed: int, eager: Run, inference: bool) -> list[Leaf] | None:
    if eager.leaves is None or eager.random_draws:
        return None
    reference = run_program(program, device, reference=True, seed=seed, inference=inference, casts=eager.casts)
    if reference.leaves is None and reference.error_type != DIVERGED and device != "cpu":
        reference = run_program(program, "cpu", reference=True, seed=seed, inference=inference, casts=eager.casts)
    return reference.leaves


def _check_invalid(
    program: Program, device: str, configs: list[Config], seed: int, eager: Run, start: float
) -> Verdict:
    findings = []
    for config in configs:
        compiled = run_program(program, device, config=config, seed=seed)
        if compiled.leaves is not None:
            findings.append(
                {
                    "config": config.name,
                    "kind": "accepts-invalid",
                    "severity": "gross",
                    "mismatches": [
                        {
                            "path": "",
                            "kind": "accepts-invalid",
                            "severity": "gross",
                            "detail": f"the uncompiled run raised {eager.error}; the compiled run returned a result",
                        }
                    ],
                }
            )
    status = "mismatch" if findings else "invalid"
    return Verdict(status, device, findings, eager_error=eager.error, seconds=time.perf_counter() - start)
