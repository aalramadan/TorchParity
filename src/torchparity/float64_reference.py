from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager, nullcontext

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_map

LOW_FLOATS = (torch.float16, torch.bfloat16, torch.float32)
CASTS = {torch.Tensor.float: torch.float32, torch.Tensor.half: torch.float16, torch.Tensor.bfloat16: torch.bfloat16}
ALIASING = frozenset(
    {torch.Tensor.to, torch.Tensor.type, torch.Tensor.type_as, torch.Tensor.double, torch.as_tensor, *CASTS}
)
RANDOM = frozenset(
    {
        torch.rand,
        torch.randn,
        torch.randint,
        torch.randperm,
        torch.rand_like,
        torch.randn_like,
        torch.randint_like,
        torch.bernoulli,
        torch.normal,
        torch.multinomial,
        torch.poisson,
        F.dropout,
        torch.Tensor.uniform_,
        torch.Tensor.normal_,
        torch.Tensor.bernoulli_,
        torch.Tensor.random_,
        torch.Tensor.exponential_,
    }
)


UNINITIALIZED = frozenset(
    {torch.empty, torch.empty_like, torch.empty_permuted, torch.empty_strided, torch.Tensor.new_empty}
)


class CallsInContext:
    """A callable that runs each call of a target inside a fresh context; scenarios reach the target as _orig_mod."""

    def __init__(self, target, context: Callable[[], AbstractContextManager]):
        self._orig_mod = target
        self.context = context

    def __call__(self, *args, **kwargs):
        """Call the target inside a fresh context."""
        with self.context():
            return self._orig_mod(*args, **kwargs)


class RandomDraws:
    """Notes whether the calls of a target draw from the generator of the CPU or of the device of the run."""

    def __init__(self, device: str):
        self.device = device
        self.seen = False

    def _states(self) -> list[torch.Tensor]:
        states = [torch.get_rng_state()]
        if self.device == "cuda":
            states.append(torch.cuda.get_rng_state())
        elif self.device == "tpu":
            states.append(torch.accelerator.random.get_rng_state())
        return states

    @contextmanager
    def watch(self):
        """Compare the generator states before and after a block."""
        before = self._states()
        yield
        self.seen = self.seen or any(not torch.equal(a, b) for a, b in zip(before, self._states(), strict=True))


class CastRecord:
    """The casts of fn in the eager run, in call order, each with whether it returned its input."""

    def __init__(self):
        self.calls: list[tuple[Callable, bool]] = []
        self.position = 0
        self.diverged = False

    def rewind(self) -> None:
        """Start a new replay at the first cast."""
        self.position = 0
        self.diverged = False

    def replay(self, func: Callable) -> bool | None:
        """Return whether the next cast of the eager run returned its input, or None once the runs part."""
        if self.diverged or self.position >= len(self.calls) or self.calls[self.position][0] is not func:
            self.diverged = True
            return None
        self.position += 1
        return self.calls[self.position - 1][1]

    def complete(self) -> bool:
        """Return whether a replay met every cast of the eager run in its order."""
        return not self.diverged and self.position == len(self.calls)


class _FillUninitialized(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func in UNINITIALIZED and out.dtype != torch.bool:
            with torch.no_grad():
                out.fill_(3)
                if out.dim():
                    out[::2] = 5
        return out


class _CastRecorder(TorchFunctionMode):
    def __init__(self, casts: CastRecord):
        super().__init__()
        self.casts = casts

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func in ALIASING:
            self.casts.calls.append((func, bool(args) and out is args[0]))
        return out


def record_casts(casts: CastRecord) -> AbstractContextManager:
    """Record the casts of a block of the eager run, for the float64 run to replay."""
    return _CastRecorder(casts)


@contextmanager
def watch_eager(draws: RandomDraws, casts: CastRecord, fill: bool = False):
    """Note the random draws and record the casts of a block of the eager run.

    With fill, uninitialized memory gets fixed values, which differ from those that another run finds there.
    """
    with draws.watch(), record_casts(casts), _FillUninitialized() if fill else nullcontext():
        yield


@contextmanager
def _default_dtype(dtype: torch.dtype):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def _low(value) -> bool:
    return isinstance(value, torch.dtype) and value in LOW_FLOATS


def _wide(value):
    return torch.float64 if _low(value) else value


def _rounded(value, dtype: torch.dtype):
    if not isinstance(value, torch.Tensor) or value.dtype != torch.float64:
        return value
    return value.to(dtype).to(torch.float64)


class _Float64Mode(TorchFunctionMode):
    """Computes each float16, bfloat16, or float32 operation in float64, rounded to that dtype; draws keep theirs."""

    def __init__(self, casts: CastRecord):
        super().__init__()
        self.casts = casts

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in RANDOM:
            with _default_dtype(torch.float32):
                return func(*args, **kwargs)
        # Whether a cast copies depends on the dtype that its input has in eager, which only the eager run knows.
        if func in ALIASING and self.casts.replay(func):
            return args[0]
        if func in CASTS:
            dtype = CASTS[func]
            out = args[0].to(torch.float64)
        else:
            dtype = next((a for a in (*args, *kwargs.values()) if _low(a)), None)
            if dtype is None:
                out = func(*args, **kwargs)
            else:
                out = func(*(_wide(a) for a in args), **{k: _wide(v) for k, v in kwargs.items()})
        if dtype is not None:
            out = tree_map(lambda value: _rounded(value, dtype), out)
        if func in ALIASING and isinstance(out, torch.Tensor) and out is args[0]:
            out = out.clone()
        return out


@contextmanager
def _in_float64(casts: CastRecord):
    with _default_dtype(torch.float64), _Float64Mode(casts):
        yield


def to_float64(target, casts: CastRecord) -> CallsInContext:
    """Return the target, its floating parameters and buffers in float64, called in float64 as eager cast."""
    if isinstance(target, torch.nn.Module):
        target = target.to(torch.float64)
    return CallsInContext(target, lambda: _in_float64(casts))
