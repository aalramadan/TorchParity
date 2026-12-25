import math
import random
import re

import torch

from torchparity.check_program import run_program
from torchparity.found_bugs import switched_on
from torchparity.generators.tensor_modules import ModuleParts, module_scenario, module_statement
from torchparity.preflight import sampled
from torchparity.program_loader import Program
from torchparity.tensor_inputs import TensorFactory

FLOAT_DTYPES = ((torch.float32, 55), (torch.bfloat16, 20), (torch.float16, 15), (torch.float64, 10))
RANDOM_DTYPES = (torch.float32, torch.float64)
SIZES = (0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 8, 9, 12, 16, 17, 31, 32, 33)
RANKS = ((0, 4), (1, 18), (2, 34), (3, 22), (4, 16), (5, 6))
MAX_NUMEL = 4096
LARGE_NUMEL = 2**21
LARGE_SHAPES = ((4097,), (131073,), (10240, 4), (4097, 3), (2049, 65), (513, 257), (8193, 129), (1025, 1023))
LARGE_KINDS = ("unary", "binary", "reduce", "view", "inplace", "setitem", "index", "scatter", "norm", "out")
PROFILES = ((None, 82), ("special", 8), ("limits", 4), ("subnormal", 3), ("negative_zero", 3))
INT_DTYPES = (torch.int64, torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8, torch.bool)
MAX_MAGNITUDE = {torch.float16: 1e3, torch.bfloat16: 1e4, torch.float32: 1e4, torch.float64: 1e4}
VALUE_SHAPED = re.compile(
    r"torch\.nonzero\(|torch\.unique\(|\.masked_select\(|torch\.where\(\w+ > 0\)|\[(\w+) [<>] 0\]"
)
ASSIGNED = re.compile(r"(v\d+) = (.*)", re.S)
LOOP_LIMIT = 12
SAME_DTYPE = (
    "{a}.sin()",
    "{a}.cos()",
    "{a} * 2",
    "{a}.abs()",
    "F.relu({a})",
    "torch.tanh({a})",
    "{a} - 1",
    "{a}.sigmoid()",
    "{a}.neg()",
    "{a} * {a}",
    "F.silu({a})",
    "{a}.clamp(-1, 1)",
)

UNARY = (
    "torch.abs({x})",
    "torch.neg({x})",
    "torch.sin({x})",
    "torch.cos({x})",
    "torch.tan({x})",
    "torch.tanh({x})",
    "torch.sigmoid({x})",
    "torch.exp({x})",
    "torch.exp2({x})",
    "torch.expm1({x})",
    "torch.log({x}.abs() + 1)",
    "torch.log1p({x}.abs())",
    "torch.log2({x})",
    "torch.sqrt({x})",
    "torch.rsqrt({x})",
    "torch.reciprocal({x})",
    "torch.square({x})",
    "torch.erf({x})",
    "torch.erfc({x})",
    "torch.erfinv({x}.tanh())",
    "torch.lgamma({x})",
    "torch.digamma({x})",
    "torch.sign({x})",
    "torch.sgn({x})",
    "torch.signbit({x})",
    "torch.floor({x})",
    "torch.ceil({x})",
    "torch.round({x})",
    "torch.round({x}, decimals=2)",
    "torch.trunc({x})",
    "torch.frac({x})",
    "torch.relu({x})",
    "F.gelu({x})",
    "F.gelu({x}, approximate='tanh')",
    "F.silu({x})",
    "F.mish({x})",
    "F.softplus({x}, beta={beta}, threshold={threshold})",
    "F.elu({x}, alpha={alpha})",
    "F.celu({x})",
    "F.selu({x})",
    "F.leaky_relu({x}, {slope})",
    "F.hardtanh({x}, {lo}, {hi})",
    "F.hardsigmoid({x})",
    "F.hardswish({x})",
    "F.logsigmoid({x})",
    "F.softsign({x})",
    "F.tanhshrink({x})",
    "F.hardshrink({x}, {lam})",
    "F.softshrink({x}, {lam})",
    "F.threshold({x}, {cut}, {value})",
    "torch.logit({x}.sigmoid(), eps={eps})",
    "torch.nan_to_num({x}, nan={nan}, posinf={posinf}, neginf={neginf})",
    "{x}.clamp(min={lo}, max={hi})",
    "{x}.clamp(min={lo})",
    "{x}.clamp(max={hi})",
    "torch.isnan({x})",
    "torch.isinf({x})",
    "torch.isfinite({x})",
    "torch.deg2rad({x})",
    "torch.sinc({x})",
    "torch.special.i0({x})",
    "torch.special.i0e({x})",
    "torch.special.i1({x})",
    "torch.special.ndtr({x})",
    "torch.special.ndtri({x}.sigmoid())",
    "torch.special.log_ndtr({x})",
    "torch.special.erfcx({x})",
    "torch.special.entr({x})",
    "torch.special.expit({x})",
    "torch.pow({x}, {power})",
    "{x} ** 2",
    "torch.pow({base}, {x})",
    "{x}.to(torch.bfloat16).to({x}.dtype)",
    "{x}.to(torch.float16).to({x}.dtype)",
    "{x}.to(torch.float32)",
    "{x}.to(torch.float64).to({x}.dtype)",
    "torch.frexp({x}).mantissa",
    "torch.asinh({x})",
    "torch.acosh({x}.abs() + 1)",
    "torch.atanh({x}.tanh() * 0.9)",
    "torch.asin({x}.tanh())",
    "torch.atan({x})",
    "torch.sinh({x})",
    "torch.cosh({x})",
    "torch.fix({x})",
    "torch.rad2deg({x})",
    "torch.logical_not({x})",
    "{x}.to(torch.int32)",
    "{x}.to(torch.bool)",
    "({x} * 4).round().to(torch.int64)",
    "{x}.abs().mul(3).floor().clamp(0, 255).to(torch.uint8)",
)
UNARY_INPLACE = (
    "abs",
    "neg",
    "sin",
    "cos",
    "sigmoid",
    "tanh",
    "relu",
    "floor",
    "ceil",
    "round",
    "trunc",
    "frac",
    "square",
    "sign",
    "erf",
    "expm1",
    "zero",
    "nan_to_num",
    "exp",
    "reciprocal",
)
# In these templates, y stands for a tensor or a number, and b and c stand for tensors.
BINARY = (
    "{x} + {y}",
    "{x} - {y}",
    "{x} * {y}",
    "{x} / {y}",
    "torch.add({x}, {y}, alpha={alpha})",
    "torch.sub({x}, {y}, alpha={alpha})",
    "torch.div({x}, {y}, rounding_mode='floor')",
    "torch.div({x}, {y}, rounding_mode='trunc')",
    "torch.floor_divide({x}, {y})",
    "torch.remainder({x}, {y})",
    "torch.fmod({x}, {y})",
    "torch.atan2({x}, {b})",
    "torch.hypot({x}, {b})",
    "torch.maximum({x}, {b})",
    "torch.minimum({x}, {b})",
    "torch.fmax({x}, {b})",
    "torch.fmin({x}, {b})",
    "torch.copysign({x}, {y})",
    "torch.nextafter({x}, {b})",
    "torch.xlogy({x}, {y})",
    "torch.logaddexp({x}, {b})",
    "torch.logaddexp2({x}, {b})",
    "torch.lerp({x}, {b}, {weight})",
    "torch.where({x} > {y}, {x}, {y})",
    "torch.heaviside({x}, {b})",
    "{x} > {y}",
    "{x} <= {y}",
    "{x} == {y}",
    "torch.isclose({x}, {b})",
    "torch.pow({x}.abs(), {y})",
    "torch.float_power({x}, 2)",
    "torch.mul({x}, {y}).sum(-1, keepdim=True)",
    "torch.addcmul({x}, {b}, {c}, value={value})",
    "torch.addcdiv({x}, {b}, {c}.abs() + 1, value={value})",
    "torch.clamp({x}, min={b}, max={c})",
    "torch.lerp({x}, {b}, {c}.sigmoid())",
)
REDUCE = (
    "{x}.sum({d}, keepdim={keep})",
    "{x}.sum()",
    "{x}.mean({d}, keepdim={keep})",
    "{x}.amax({d}, keepdim={keep})",
    "{x}.amin({d})",
    "{x}.max({d}).values",
    "{x}.max({d}).indices",
    "{x}.min({d}, keepdim={keep}).values",
    "{x}.argmax({d})",
    "{x}.argmin({d}, keepdim={keep})",
    "{x}.argmax()",
    "{x}.prod({d})",
    "{x}.var({d}, correction={correction})",
    "{x}.std({d}, correction={correction}, keepdim={keep})",
    "torch.logsumexp({x}, {d})",
    "{x}.norm(p={p}, dim={d})",
    "torch.linalg.vector_norm({x}, ord={ord}, dim={d})",
    "{x}.cumsum({d})",
    "{x}.cumprod({d})",
    "torch.cummax({x}, {d}).values",
    "torch.cummax({x}, {d}).indices",
    "torch.logcumsumexp({x}, {d})",
    "{x}.softmax({d})",
    "{x}.log_softmax({d})",
    "torch.softmax({x}, {d}, dtype=torch.float32)",
    "{x}.any({d})",
    "{x}.all({d})",
    "torch.count_nonzero({x}, {d})",
    "{x}.nansum({d})",
    "{x}.nanmean({d})",
    "torch.aminmax({x}, dim={d}).max",
    "{x}.sum({d}, dtype=torch.float64)",
    "torch.sort({x}, dim={d}, stable=True, descending={flag}).values",
    "torch.sort({x}, dim={d}, stable=True).indices",
    "torch.topk({x}, 1, {d}).values",
    "torch.topk({x}, 1, {d}, largest=False).indices",
    "{x}.median({d}).values",
    "torch.diff({x}, dim={d})",
    "{x}.mean(({d}, {d2}))",
    "{x}.sum(dim=({d}, {d2}), keepdim={keep})",
    "{x}.amax(dim=({d}, {d2}))",
    "torch.var_mean({x}, {d})[0]",
    "torch.std_mean({x}, {d}, correction=0)[1]",
    "{x}.max()",
    "{x}.min()",
    "torch.cumsum({x}, {d}, dtype=torch.float64)",
    "{x}.sum(dim=())",
    "{x}.amax(())",
)


class TensorProgramBuilder:
    """Grows a straight-line tensor program, keeping each statement that runs eagerly on the CPU."""

    def __init__(self, seed: int, device: str):
        self.rng = random.Random(seed)
        self.seed = seed
        self.device = device
        self.dtype: torch.dtype = self.weighted(FLOAT_DTYPES)
        self.profile: str | None = self.weighted(PROFILES)
        self.large = self.rng.random() < 0.03
        self.grad = self.rng.random() < 0.25
        self.calls = self.rng.choice((1, 1, 1, 1, 1, 1, 1, 1, 2, 3))
        self.random_ops = self.rng.random() < 0.04
        if self.random_ops and self.dtype not in RANDOM_DTYPES:
            self.dtype = torch.float32
        self.parts = ModuleParts(self.rng.random() < 0.5) if self.rng.random() < 0.15 and not self.random_ops else None
        if self.parts is not None:
            self.grad = True
        self.module_changes: list[str] = []
        self.input_lines: list[str] = []
        self.variant: list[str] = []
        self.last_error = ""
        self.input_names: list[str] = []
        self.lines: list[str] = []
        self.env: dict = {}
        self.counter = 0
        self.input_counter = 0

    def weighted(self, pairs):
        """Pick one item of (item, weight) pairs."""
        items, weights = zip(*pairs, strict=True)
        return self.rng.choices(items, weights=weights)[0]

    def source(self, lines: list[str], ret: str, final: bool = False) -> str:
        """Render the program with these body lines and this return statement."""
        out = ["import torch", "import torch.nn.functional as F", ""]
        names = ", ".join(self.input_names)
        if self.parts is not None:
            out += [f'DEVICE = "{self.device}"', f"CALLS = {self.calls}", "", ""]
            out += self.parts.model_source(names, _dtype_name(self.dtype), self.grad)
        elif final:
            out += [f"GRAD = {self.grad}", f"CALLS = {self.calls}"]
            if self.variant:
                out.append('VARIANTS = ["inputs_resized"]')
            out.append("")
        out.append(f"def fn({'m, ' if self.parts is not None else ''}{names}):")
        out += [f"    {part}" for line in lines for part in line.split("\n")] or ["    pass"]
        out += [f"    {ret}", "", "", "def inputs(T):"]
        out += [f"    {line}" for line in self.input_lines]
        ret_line = f"    return ({names},)" if len(self.input_names) == 1 else f"    return {names}"
        out.append(ret_line)
        if final and self.variant:
            out += ["", "", "def inputs_resized(T):"] + [f"    {line}" for line in self.variant] + [ret_line]
        if final and self.parts is not None:
            out += ["", ""] + module_scenario(self.module_changes, self.grad)
        return "\n".join(out) + "\n"

    def run(self, source: str, makers: tuple[str, ...] = ("inputs",), shapes: list | None = None, exact: bool = False):
        """Run fn CALLS times on each input maker of a source in turn, on the CPU, and return the last result.

        The makers draw from one stream, as in default_scenario. The shapes of their arguments go into shapes.
        Unless exact is set, torch.cond runs as the Python branch it stands for, which costs no tracing.
        """
        namespace: dict = {"_python_cond": _python_cond}
        if not exact:
            source = source.replace("torch.cond(", "_python_cond(")
        exec(compile(source, "<generator>", "exec"), namespace)
        namespace["DEVICE"] = "cpu"
        torch.manual_seed(0)
        target = namespace["build"]() if self.parts is not None else namespace["fn"]
        factory = TensorFactory("cpu")
        out = None
        for name in makers:
            args = namespace[name](factory)
            args = args if isinstance(args, tuple) else (args,)
            if shapes is not None:
                shapes.append([tuple(a.shape) if isinstance(a, torch.Tensor) else None for a in args])
            # The scenario of a module program calls it once more, after its changes between calls.
            for _ in range(self.calls + 1 if self.parts is not None else self.calls):
                out = target(*args)
        return out

    def execute(self, lines: list[str], exact: bool = False) -> dict | None:
        """Run the inputs and the body on the CPU and return the locals of the last call, or None on an error."""
        try:
            return self.run(self.source(lines, "return dict(locals())"), exact=exact)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {str(exc)[:200]}"
            return None

    def save(self) -> tuple:
        """Return a checkpoint of the inputs and the module, to undo a rejected statement."""
        parts = self.parts.save() if self.parts is not None else None
        return len(self.input_lines), len(self.input_names), self.input_counter, self.counter, parts

    def restore(self, checkpoint: tuple) -> None:
        """Undo the inputs, names, and module parts added after a checkpoint."""
        lines, names, inputs, counter, parts = checkpoint
        del self.input_lines[lines:]
        del self.input_names[names:]
        self.input_counter, self.counter = inputs, counter
        if self.parts is not None:
            self.parts.restore(parts)

    def fresh(self) -> str:
        """Return the name of a new body variable."""
        self.counter += 1
        return f"v{self.counter - 1}"

    def shape(self, rank: int | None = None) -> tuple[int, ...]:
        """Return a random shape whose element count stays small."""
        rank = int(self.weighted(RANKS)) if rank is None else rank
        for _ in range(20):
            shape = tuple(self.rng.choice(SIZES) for _ in range(rank))
            if math.prod(shape) <= 1024 and (0 not in shape or self.rng.random() < 0.15):
                return shape
        return (2,) * rank

    def add_input(
        self, shape: tuple[int, ...], dtype: torch.dtype | None = None, kind: str = "values", layout: str | None = None
    ) -> str:
        """Add an input of this shape and dtype and return its name."""
        dtype = dtype if dtype is not None else self.dtype
        name = f"a{self.input_counter}"
        self.input_counter += 1
        dims = ", ".join(str(s) for s in shape)
        dt = f"dtype={_dtype_name(dtype)}"
        grad = ", requires_grad=True" if self.grad and dtype.is_floating_point and kind == "values" else ""
        layout = layout or self.layout(shape)
        build_shape = shape
        if layout == "transposed" and len(shape) >= 2:
            build_shape = shape[:-2] + (shape[-1], shape[-2])
        elif layout == "strided" and len(shape) >= 1:
            build_shape = shape[:-1] + (shape[-1] * 2,)
        elif layout == "offset" and len(shape) >= 1:
            build_shape = (shape[0] + 1,) + shape[1:]
        elif layout == "expanded" and len(shape) >= 1:
            build_shape = (1,) + shape[1:]
        bdims = "".join(f"{s}, " for s in build_shape)
        if kind == "values" and dtype.is_floating_point and self.profile:
            expr = f"T.special({bdims}{dt}{grad}, profile={self.profile!r})"
        elif kind == "values" and dtype.is_floating_point:
            expr = f"T.randn({bdims}{dt}{grad})"
        elif kind == "values" and dtype.is_complex:
            expr = f"T.randn({bdims}{dt})"
        elif kind == "positive":
            expr = f"T.rand({bdims}{dt})"
        elif kind == "mask" or dtype == torch.bool:
            expr = f"T.mask({bdims.rstrip(', ')})"
        elif kind == "values" and self.profile == "limits":
            expr = f"T.special({bdims}{dt}, profile='limits')"
        else:
            expr = f"T.randint({0 if dtype == torch.uint8 else -4}, 5, {bdims}{dt})"
        if layout == "transposed" and len(shape) >= 2:
            expr += ".transpose(-1, -2)"
        elif layout == "strided" and len(shape) >= 1:
            expr += "[..., ::2]"
        elif layout == "offset" and len(shape) >= 1:
            expr += "[1:]"
        elif layout == "expanded" and len(shape) >= 1:
            expr += f".expand({dims})"
        elif layout == "channels_last" and len(shape) == 4:
            expr += ".contiguous(memory_format=torch.channels_last)"
        self.input_lines.append(f"{name} = {expr}")
        self.input_names.append(name)
        return name

    def add_index(self, size: int, count: int, unique: bool) -> str:
        """Add an int64 index input with values in range(size)."""
        name = f"a{self.input_counter}"
        self.input_counter += 1
        if unique:
            expr = f"T.perm({size})[:{min(count, size)}]"
        else:
            expr = f"T.randint(0, {size}, {count})"
        self.input_lines.append(f"{name} = {expr}")
        self.input_names.append(name)
        return name

    def add_raw_input(self, expr: str) -> str:
        """Add an input built by an expression over T."""
        name = f"a{self.input_counter}"
        self.input_counter += 1
        self.input_lines.append(f"{name} = {expr}")
        self.input_names.append(name)
        return name

    def layout(self, shape: tuple[int, ...]) -> str:
        """Pick how an input sits in memory."""
        options = [("contiguous", 55), ("transposed", 15), ("strided", 10), ("offset", 10), ("expanded", 5)]
        if len(shape) == 4:
            options.append(("channels_last", 8))
        if not shape:
            return "contiguous"
        return self.weighted(options)

    def tensors(self, predicate=None, any_size: bool = False) -> list[str]:
        """Return the tensors in scope that satisfy a predicate; any_size admits those of value-dependent shape."""
        skip = set() if any_size else self.value_shaped()
        return [
            k
            for k, v in self.env.items()
            if isinstance(v, torch.Tensor) and k[0] in "av" and k not in skip and (predicate is None or predicate(v))
        ]

    def value_shaped(self) -> set[str]:
        """Return the body variables whose shape depends on values, such as the result of torch.unique."""
        found: set[str] = set()
        for line in self.lines:
            match = ASSIGNED.fullmatch(line)
            if not match:
                continue
            name, expr = match.groups()
            value = self.env.get(name)
            if isinstance(value, torch.Tensor) and value.dim() == 0:
                continue
            if VALUE_SHAPED.search(expr) or any(re.search(rf"\b{n}\b", expr) for n in found):
                found.add(name)
        return found

    def writable(self, tensor: torch.Tensor) -> bool:
        """Return whether a statement may write into a tensor: no element overlaps another, nor in its inputs."""
        if _overlaps(tensor):
            return False
        storage = tensor.untyped_storage().data_ptr()
        return not any(
            isinstance(v, torch.Tensor) and _overlaps(v) and v.untyped_storage().data_ptr() == storage
            for k, v in self.env.items()
            if k in self.input_names
        )

    def pick(self, predicate=None, any_size: bool = False) -> str | None:
        """Pick a tensor in scope, favoring the most recent ones."""
        names = self.tensors(predicate, any_size)
        if not names:
            return None
        if self.rng.random() < 0.6:
            return self.rng.choice(names[-4:])
        return self.rng.choice(names)

    def dim(self, name: str) -> int | None:
        """Return a random valid dimension of a tensor, sometimes negative."""
        ndim = self.env[name].dim()
        if ndim == 0:
            return None
        d = self.rng.randrange(ndim)
        return d - ndim if self.rng.random() < 0.3 else d

    def scalar(self) -> str:
        """Return a Python scalar for an operand: a literal, or a number that the body computed."""
        numbers = self.numbers()
        if numbers and self.rng.random() < 0.3:
            return self.rng.choice(numbers)
        return self.rng.choice(("2", "0.5", "-1.5", "3", "0.1", "-0.0", "1e-3", "7", "-2", "1"))

    def numbers(self) -> list[str]:
        """Return the body variables that hold a Python int or float, such as the result of .item()."""
        return [k for k, v in self.env.items() if k[0] == "v" and type(v) in (int, float)]

    def lists(self) -> list[str]:
        """Return the body variables that hold a flat list of Python numbers, such as the result of .tolist()."""
        return [
            k
            for k, v in self.env.items()
            if k[0] == "v" and type(v) is list and all(type(item) in (int, float) for item in v)
        ]

    def operand(self, x: str) -> str:
        """Return a tensor or scalar that broadcasts with x."""
        shape = tuple(self.env[x].shape)
        roll = self.rng.random()
        if roll < 0.25 or x in self.value_shaped():
            return self.scalar()
        same = [n for n in self.tensors(_floating) if tuple(self.env[n].shape) == shape and n != x]
        if roll < 0.55 and same:
            return self.rng.choice(same)
        broad = [n for n in self.tensors(_floating) if n != x and _broadcasts(tuple(self.env[n].shape), shape)]
        if roll < 0.7 and broad:
            return self.rng.choice(broad)
        target = list(shape)
        for i in range(len(target)):
            if self.rng.random() < 0.3:
                target[i] = 1
        if target and self.rng.random() < 0.2:
            target = target[1:]
        return self.add_input(tuple(target))

    def tensor_operand(self, x: str) -> str:
        """Return a tensor that broadcasts with x, for a function that takes no scalar there."""
        operand = self.operand(x)
        if operand in self.input_names or isinstance(self.env.get(operand), torch.Tensor):
            return operand
        return x if x in self.value_shaped() else self.add_input(tuple(self.env[x].shape))

    def operands(self, template: str, x: str) -> dict[str, str]:
        """Return the operands of a template that broadcast with x: y a tensor or a number, b and c tensors, a mask."""
        makers = {
            "y": lambda: self.operand(x),
            "b": lambda: self.tensor_operand(x),
            "c": lambda: self.tensor_operand(x),
            "mask": lambda: self.add_input(tuple(self.env[x].shape), torch.bool, kind="mask"),
        }
        return {name: make() for name, make in makers.items() if f"{{{name}}}" in template}

    def fill(self, template: str, **given) -> str:
        """Fill the placeholders of a template with random choices."""
        r = self.rng
        values = {
            "beta": r.choice((0.5, 1, 2, 10)),
            "threshold": r.choice((1, 5, 20)),
            "alpha": r.choice((0.5, 1.0, 2.0, -1)),
            "slope": r.choice((0.01, 0.2, -0.5)),
            "lo": r.choice((-1, -0.5, 0)),
            "hi": r.choice((0.5, 1, 2)),
            "lam": r.choice((0.1, 0.5)),
            "cut": r.choice((-0.5, 0, 0.3)),
            "value": r.choice((0, -1, 2.5)),
            "eps": r.choice((0, 1e-6, 0.1)),
            "nan": r.choice((0.0, 1.0)),
            "posinf": r.choice(("None", 100.0)),
            "neginf": r.choice(("None", -100.0)),
            "power": r.choice((2, 3, 0.5, -1, -2, 1.5, 0, 0.25)),
            "base": r.choice((2, 0.5, 1.5)),
            "weight": r.choice((0.25, 0.5, 0.9)),
            "keep": r.choice((True, False)),
            "correction": r.choice((0, 1)),
            "p": r.choice((1, 2, 3)),
            "ord": r.choice((1, 2, "float('inf')", 0)),
            "flag": r.choice((True, False)),
        }
        values.update(given)
        return template.format(**values)

    def assign(self, expr: str) -> str:
        """Return a statement that binds an expression to a new variable."""
        return f"{self.fresh()} = {expr}"

    def statement(self) -> str | None:
        """Return one random statement, or None when its template does not apply."""
        if self.parts is not None and (not self.parts.lines or self.rng.random() < 0.3):
            return module_statement(self, self.parts)
        if self.large:
            return getattr(self, f"t_{self.rng.choice(LARGE_KINDS)}")()
        kind = self.weighted(
            (
                ("unary", 13),
                ("binary", 13),
                ("reduce", 11),
                ("view", 12),
                ("inplace", 15),
                ("setitem", 7),
                ("index", 8),
                ("scatter", 6),
                ("matmul", 5),
                ("norm", 5),
                ("cat", 4),
                ("out", 4),
                ("nn", 6),
                ("branch", 3),
                ("choice", 2),
                ("loop", 3),
                ("scalar", 4),
                ("helper", 3),
                ("grad_mode", 3),
                ("graph_break", 1),
                ("integer", 6),
                ("factory", 4),
                ("complex", 2),
                ("random", 3 if self.random_ops else 0),
            )
        )
        return getattr(self, f"t_{kind}")()

    def t_unary(self):
        """Apply an elementwise function to a floating tensor."""
        x = self.pick(_floating, any_size=True)
        return None if x is None else self.assign(self.fill(self.rng.choice(UNARY), x=x))

    def t_binary(self):
        """Combine a floating tensor with a tensor or a scalar that broadcasts with it."""
        x = self.pick(_floating, any_size=True)
        if x is None:
            return None
        template = self.rng.choice(BINARY)
        return self.assign(self.fill(template, x=x, **self.operands(template, x)))

    def t_reduce(self):
        """Reduce, sort, scan, or normalize a tensor along one or two dimensions."""
        x = self.pick(lambda t: t.dim() >= 1, any_size=True)
        if x is None:
            return None
        d = self.dim(x)
        d2 = self.dim(x)
        if self.env[x].dim() >= 2:
            while d2 is not None and d is not None and d2 % self.env[x].dim() == d % self.env[x].dim():
                d2 = self.dim(x)
        return self.assign(self.fill(self.rng.choice(REDUCE), x=x, d=d, d2=d2))

    def t_view(self):
        """Take a view, a reshape, a copy, or a layout change of a tensor."""
        x = self.pick()
        if x is None:
            return None
        t = self.env[x]
        n = t.dim()
        r = self.rng
        options = [f"{x}.unsqueeze({r.randint(-n - 1, n)})", f"{x}.clone()", f"{x}.contiguous()", f"{x}.detach()"]
        if n >= 1:
            d = self.dim(x)
            options += [
                f"{x}.squeeze({d})",
                f"{x}.flip({d})",
                f"{x}[{self.slices(x)}]",
                f"{x}.view({self.factor(t.numel())})",
                f"{x}.reshape({self.factor(t.numel())})",
                f"{x}.view(-1)",
                f"{x}.flatten()",
                f"{x}.unbind({d})[0]",
                f"{x}.unbind({d})[-1]",
                f"{x}.chunk({r.choice((2, 3))}, {d})[0]",
                f"{x}.split({r.choice((1, 2, 3))}, {d})[-1]",
                f"{x}.select({d}, {r.randint(-1, 0)})",
                f"{x}.narrow({d}, {r.randint(0, 1)}, {max(0, t.shape[d] - 1)})",
            ]
            if t.shape[d] >= 2:
                options.append(f"{x}.unfold({d}, 2, {r.choice((1, 2))})")
        if n >= 2:
            d1, d2 = r.sample(range(n), 2)
            perm = list(range(n))
            r.shuffle(perm)
            options += [
                f"{x}.transpose({d1}, {d2})",
                f"{x}.permute({', '.join(map(str, perm))})",
                f"{x}.mT",
                f"{x}.movedim({d1}, {d2})",
                f"{x}.diagonal({r.choice((0, 1, -1))}, {d1}, {d2})",
                f"{x}.flatten({min(d1, d2)}, {max(d1, d2)})",
            ]
            if n == 2:
                options.append(f"{x}.t()")
        if t.dtype.is_complex:
            options += [f"{x}.real", f"{x}.imag", f"torch.view_as_real({x})", f"{x}.conj()"]
        if n == 4:
            options.append(f"{x}.contiguous(memory_format=torch.channels_last)")
        if n >= 1 and t.numel() >= 2:
            size = max(1, t.numel() // 2)
            offset = f"{x}.contiguous().storage_offset() + {t.numel() % 2}"
            if "as-strided-offset" in switched_on():
                offset = str(t.numel() % 2)
            options.append(f"{x}.contiguous().as_strided(({size},), (2,), {offset})")
        dims = [d for d in range(n) if t.shape[d] == 1]
        if dims:
            shape = list(t.shape)
            shape[dims[0]] = r.choice((2, 3))
            options.append(f"{x}.expand({', '.join(map(str, shape))})")
        return self.assign(r.choice(options))

    def slices(self, x: str) -> str:
        """Return the text of a random basic index of x."""
        t = self.env[x]
        parts = []
        for size in t.shape[: self.rng.randint(1, t.dim())]:
            roll = self.rng.random()
            if roll < 0.3:
                parts.append(":")
            elif roll < 0.5:
                parts.append(f"{self.rng.randint(0, max(0, size - 1))}:")
            elif roll < 0.65:
                parts.append(f"::{self.rng.choice((2, 3))}")
            elif roll < 0.75 and size > 0:
                parts.append(str(self.rng.randint(-size, size - 1)))
            elif roll < 0.85:
                parts.append(f":{self.rng.randint(-2, size)}")
            elif roll < 0.92:
                parts.append("None")
            else:
                parts.append("...")
                break
        return ", ".join(parts) or ":"

    def factor(self, numel: int) -> str:
        """Return a random shape with this element count, as text."""
        if numel == 0:
            return "0, -1" if self.rng.random() < 0.5 else "-1"
        dims = []
        rest = numel
        for _ in range(self.rng.randint(1, 3)):
            small = [d for d in range(1, math.isqrt(rest) + 1) if rest % d == 0]
            d = self.rng.choice(sorted({*small, *(rest // d for d in small)}))
            dims.append(d)
            rest //= d
        dims.append(rest)
        if self.rng.random() < 0.3:
            dims[self.rng.randrange(len(dims))] = -1
        return ", ".join(map(str, dims))

    def t_inplace(self):
        """Change a floating tensor in place."""
        t = self.pick(lambda v: _floating(v) and self.writable(v))
        if t is None:
            return None
        r = self.rng
        options = [
            f"{t}.add_({{y}}, alpha={r.choice((1, 2, -0.5))})",
            f"{t}.sub_({{y}})",
            f"{t}.mul_({{y}})",
            f"{t}.div_({r.choice(('2', '-4', '0.5'))})",
            f"{t}.{r.choice(UNARY_INPLACE)}_()",
            f"{t}.clamp_({r.choice((-1, -0.5))}, {r.choice((0.5, 1))})",
            f"{t}.clamp_(min={r.choice((-1, 0))})",
            f"{t}.copy_({{b}})",
            f"{t}.fill_({self.scalar()})",
            f"{t}.mul_({self.scalar()}).add_({self.scalar()})",
            f"{t}.addcmul_({{b}}, {{c}}, value={r.choice((0.5, 2, -1))})",
            f"{t}.addcdiv_({{b}}, {{c}}.abs() + 1, value={r.choice((0.5, 2, -1))})",
            f"{t}.lerp_({{b}}, {r.choice((0.25, 0.75))})",
            f"{t}.pow_(2)",
            f"F.relu({t}, inplace=True)",
            f"F.dropout({t}, p=0.0, training=True, inplace=True)",
            f"F.leaky_relu_({t}, {r.choice((0.1, 0.3))})",
            f"F.hardtanh_({t}, -0.5, 0.5)",
            f"torch.sigmoid_({t})",
            f"{t}.masked_fill_({t} > 0, {self.scalar()})",
            f"{t}.masked_fill_({{mask}}, {self.scalar()})",
        ]
        n = self.env[t].dim()
        if n >= 2:
            d1, d2 = r.sample(range(n), 2)
            options += [f"{t}.transpose_({d1}, {d2})", f"{t}.unsqueeze_({r.randint(0, n)})"]
            if n == 2:
                options.append(f"{t}.t_()")
        if n >= 1:
            options.append(f"{t}.squeeze_()")
            if self.env[t].numel() and _storage_holds_numel(self.env[t]):
                options.append(f"{t}.resize_({self.factor(self.env[t].numel())})")
        template = r.choice(options)
        return template.format(**self.operands(template, t))

    def t_setitem(self):
        """Write into a slice, an index, or a mask of a tensor."""
        t = self.pick(lambda v: v.dim() >= 1 and self.writable(v))
        if t is None:
            return None
        r = self.rng
        value = r.choice((self.scalar(), self.pick(_floating) or self.scalar()))
        size = self.env[t].shape[0]
        options = [
            f"{t}[{self.slices(t)}] = {value}",
            f"{t}[{self.slices(t)}] += {value}",
            f"{t}[{self.slices(t)}] *= {self.scalar()}",
        ]
        if size > 0:
            idx = self.add_index(size, r.randint(1, size), unique=True)
            options += [f"{t}[{idx}] = {value}", f"{t}[{idx}] += {self.scalar()}"]
        mask = self.add_input(tuple(self.env[t].shape), torch.bool, kind="mask")
        options.append(f"{t}[{mask}] = {self.scalar()}")
        return r.choice(options)

    def t_index(self):
        """Gather, select, or move the values of a tensor by index."""
        x = self.pick(lambda v: v.dim() >= 1 and v.numel() > 0)
        if x is None:
            return None
        t = self.env[x]
        r = self.rng
        d = r.randrange(t.dim())
        size = t.shape[d]
        k = r.randint(1, max(1, size + 2))
        idx = self.add_index(size, k, unique=r.random() < 0.5)
        options = [
            f"{x}.index_select({d}, {idx})",
            f"{x}[{idx}]" if d == 0 else f"{x}[{':, ' * d}{idx}]",
            f"torch.flip({x}, ({d},))",
            f"torch.roll({x}, {r.randint(-3, 3)}, {d})",
            f"{x}.repeat_interleave({r.choice((2, 3))}, {d})",
            f"torch.tril({x}, {r.randint(-1, 1)})" if t.dim() >= 2 else f"{x}.cumsum(0)",
            f"{x}.masked_fill({x} > 0, {self.scalar()})",
            f"torch.take({x}, {self.add_index(t.numel(), k, unique=False)})",
            f"{x}[{x} > 0]",
            f"torch.nonzero({x} > 0)",
            f"torch.unique({x})",
            f"torch.where({x} > 0)[0]",
            f"{x}.masked_select({x} < 0)",
        ]
        gather_shape = list(t.shape)
        gather_shape[d] = k
        gidx = self.add_raw_input(f"T.randint(0, {size}, {', '.join(map(str, gather_shape))})")
        options += [f"torch.gather({x}, {d}, {gidx})", f"torch.take_along_dim({x}, {gidx}, {d})"]
        return self.assign(r.choice(options))

    def t_scatter(self):
        """Scatter, add, copy, or fill values into a tensor by index, in place or not."""
        x = self.pick(lambda v: _floating(v) and v.dim() >= 1 and v.numel() > 0)
        if x is None:
            return None
        t = self.env[x]
        r = self.rng
        d = r.randrange(t.dim())
        size = t.shape[d]
        k = r.randint(1, size)
        unique = self.add_index(size, k, unique=True)
        repeated = self.add_index(size, r.randint(1, size + 3), unique=False)
        src_shape = list(t.shape)
        src_shape[d] = k
        src = self.add_input(tuple(src_shape))
        sidx = self.add_raw_input(f"T.rand({', '.join(map(str, t.shape))}).argsort(dim={d}).narrow({d}, 0, {k})")
        ssrc = self.add_input(tuple(src_shape))
        reduce = r.choice(("sum", "prod", "mean", "amax", "amin"))
        inplace = r.random() < 0.6 and self.writable(t)
        suffix = "_" if inplace else ""
        options = [
            f"{x}.index_add{suffix}({d}, {unique}, {src}, alpha={r.choice((1, 2, -0.5))})",
            f"{x}.index_copy{suffix}({d}, {unique}, {src})",
            f"{x}.index_fill{suffix}({d}, {repeated}, {self.scalar()})",
            f"{x}.scatter{suffix}({d}, {sidx}, {ssrc})",
            f"{x}.scatter_add{suffix}({d}, {sidx}, {ssrc})",
            f"{x}.scatter_reduce{suffix}({d}, {sidx}, {ssrc}, reduce='{reduce}', "
            f"include_self={r.choice((True, False))})",
            f"{x}.scatter{suffix}({d}, {sidx}, {self.scalar()})",
        ]
        if d == 0:
            options += [
                f"{x}.index_put{suffix}(({unique},), {src}, accumulate={r.choice((True, False))})",
                f"{x}.index_put{suffix}(({repeated},), torch.tensor({self.scalar()}, dtype={x}.dtype), "
                "accumulate=True)",
            ]
        choice = r.choice(options)
        return choice if inplace else self.assign(choice)

    def t_matmul(self):
        """Multiply a tensor by a matrix or a batch of matrices."""
        x = self.pick(lambda v: _floating(v) and 1 <= v.dim() <= 3)
        if x is None:
            return None
        t = self.env[x]
        r = self.rng
        k = t.shape[-1]
        n = r.choice((1, 3, 4, 8, 16))
        options = []
        w = self.add_input((k, n))
        options += [f"{x} @ {w}", f"torch.matmul({x}, {w})"]
        if t.dim() == 2:
            c = self.add_input((t.shape[0], n) if r.random() < 0.5 else (n,))
            options += [
                f"torch.mm({x}, {w})",
                f"torch.addmm({c}, {x}, {w}, beta={r.choice((0, 0.5, 1, 2))}, alpha={r.choice((1, 0.5, -1))})",
                f"F.linear({x}, {w}.t(), {self.add_input((n,)) if r.random() < 0.5 else 'None'})",
                f"torch.einsum('ij,jk->ik', {x}, {w})",
                f"torch.einsum('ij,ij->i', {x}, {x})",
                f"{x}.t() @ {x}",
            ]
        if t.dim() == 3:
            b = self.add_input((t.shape[0], k, n))
            c = self.add_input((t.shape[0], t.shape[1], n))
            options += [
                f"torch.bmm({x}, {b})",
                f"torch.baddbmm({c}, {x}, {b}, beta={r.choice((0, 1, 0.5))}, alpha={r.choice((1, 2))})",
                f"torch.einsum('bij,bjk->bik', {x}, {b})",
            ]
        if t.dim() == 1:
            v = self.add_input((k,))
            options += [f"torch.dot({x}, {v})", f"torch.outer({x}, {v})", f"torch.mv({w}.t(), {x})"]
        return self.assign(r.choice(options))

    def t_norm(self):
        """Normalize a tensor with layer, RMS, batch, group, or instance normalization."""
        x = self.pick(lambda v: _floating(v) and v.dim() >= 1 and v.numel() > 0)
        if x is None:
            return None
        t = self.env[x]
        r = self.rng
        last = t.shape[-1]
        w = self.add_input((last,)) if r.random() < 0.6 else "None"
        b = self.add_input((last,)) if r.random() < 0.5 else "None"
        eps = r.choice((1e-5, 1e-6, 0.1))
        d = self.dim(x)
        options = [
            f"F.layer_norm({x}, ({last},), {w}, {b}, eps={eps})",
            f"F.rms_norm({x}, ({last},), {w}, eps={eps})",
            f"F.normalize({x}, p={r.choice((1, 2))}, dim={d})",
            f"{x} * torch.rsqrt({x}.pow(2).mean(-1, keepdim=True) + {eps})",
            f"({x} - {x}.mean(-1, keepdim=True)) / ({x}.var(-1, keepdim=True, correction=0) + {eps}).sqrt()",
        ]
        if t.dim() >= 2:
            channels = t.shape[1]
            rm = self.add_raw_input(f"T.randn({channels}, dtype={_dtype_name(t.dtype)})")
            rv = self.add_raw_input(f"T.rand({channels}, dtype={_dtype_name(t.dtype)})")
            options += [
                f"F.batch_norm({x}, {rm}, {rv}, training={r.choice((True, False))}, momentum={r.choice((0.1, 0.5))})",
                f"F.group_norm({x}, 1)",
                f"F.instance_norm({x})" if t.dim() >= 3 else f"F.group_norm({x}, 1)",
            ]
        return self.assign(r.choice(options))

    def t_cat(self):
        """Concatenate, stack, pad, or repeat a tensor."""
        x = self.pick(lambda v: v.dim() >= 1)
        if x is None:
            return None
        t = self.env[x]
        r = self.rng
        d = self.dim(x)
        same = [n for n in self.tensors(lambda v: v.dtype == t.dtype and v.shape == t.shape)]
        y = r.choice(same)
        pads = ", ".join(str(r.randint(0, 2)) for _ in range(2 * min(t.dim(), 2)))
        options = [
            f"torch.cat([{x}, {y}], {d})",
            f"torch.stack([{x}, {y}], {r.randint(0, t.dim())})",
            f"torch.cat([{x}, {x}.flip({d})], {d})",
            f"torch.cat([{x}[:1], {x}], {d})",
            f"F.pad({x}, ({pads}), value={self.scalar()})",
            f"{x}.repeat({', '.join('1' if i else '2' for i in range(t.dim()))})",
            f"torch.tile({x}, (2,))",
            f"torch.cat([{x}, {x}.new_zeros({x}.shape)], {d})",
        ]
        if _floating(t) and t.dim() in (2, 3):
            mode = r.choice(("reflect", "replicate", "circular"))
            options.append(f"F.pad({x}{'.unsqueeze(0)' if t.dim() == 2 else ''}, (1, 1), mode='{mode}')")
        return self.assign(r.choice(options))

    def t_out(self):
        """Write the result of an operation into an existing tensor through out=."""
        t = self.pick(lambda v: _floating(v) and self.writable(v))
        if t is None:
            return None
        r = self.rng
        shape = tuple(self.env[t].shape)
        x = self.pick(lambda v: _floating(v) and tuple(v.shape) == shape) or t
        options = [
            f"torch.add({x}, {{y}}, out={t})",
            f"torch.mul({x}, {{y}}, out={t})",
            f"torch.sin({x}, out={t})",
            f"torch.clamp({x}, -0.5, 0.5, out={t})",
            f"torch.where({x} > 0, {x}, {{b}}, out={t})",
            f"torch.exp({x}, out={t})",
            f"torch.neg({x}, out={t})",
        ]
        if len(shape) >= 1:
            bigger = self.add_input((2,) + shape)
            options.append(f"torch.sum({bigger}, 0, out={t})")
            options.append(f"torch.amax({bigger}, 0, out={t})")
        template = r.choice(options)
        return template.format(**self.operands(template, x))

    def t_nn(self):
        """Apply a loss, an attention, a pooling, an interpolation, or a convolution."""
        r = self.rng
        x = self.pick(lambda v: _floating(v) and v.dim() >= 2 and v.numel() > 0)
        if x is None:
            return None
        t = self.env[x]
        n_cls = t.shape[-1]
        options = []
        if t.dim() == 2:
            target = self.add_raw_input(f"T.randint(0, {n_cls}, {t.shape[0]})")
            options += [
                f"F.cross_entropy({x}, {target}, label_smoothing={r.choice((0.0, 0.1))}, "
                f"reduction='{r.choice(('mean', 'sum', 'none'))}')",
                f"F.cross_entropy({x}, {target}, ignore_index={r.randint(0, n_cls - 1)})",
                f"F.nll_loss({x}.log_softmax(-1), {target}, reduction='none')",
                f"F.one_hot({target}, {n_cls}).to({x}.dtype) * {x}",
                f"F.embedding({target}, {x}, padding_idx={r.randint(0, t.shape[0] - 1)})"
                if t.shape[0] > n_cls
                else f"{x}.logsumexp(-1)",
            ]
        y = self.add_input(tuple(t.shape))
        options += [
            f"F.mse_loss({x}, {y}, reduction='{r.choice(('mean', 'sum', 'none'))}')",
            f"F.smooth_l1_loss({x}, {y}, beta={r.choice((0.5, 1.0, 0.0))})",
            f"F.huber_loss({x}, {y}, delta={r.choice((0.5, 1.0, 2.0))})",
            f"F.kl_div({x}.log_softmax(-1), {y}.softmax(-1), reduction='batchmean', log_target=False)",
            f"F.binary_cross_entropy_with_logits({x}, {y}.sigmoid())",
            f"F.cosine_similarity({x}, {y}, dim=-1)",
            f"F.glu({x}, -1)",
            f"F.softmin({x}, -1)",
            f"torch.cdist({x}, {y})" if t.dim() == 2 else f"{x}.softmax(-2)",
        ]
        if t.dim() == 3:
            seq, emb = t.shape[1], t.shape[2]
            k = self.add_input((t.shape[0], seq, emb))
            v = self.add_input((t.shape[0], seq, emb))
            mask = self.add_input((seq, seq), torch.bool, kind="mask")
            options += [
                f"F.scaled_dot_product_attention({x}, {k}, {v}, is_causal={r.choice((True, False))})",
                f"F.scaled_dot_product_attention({x}, {k}, {v}, attn_mask={mask})",
                f"F.avg_pool1d({x}, {r.choice((1, 2))})",
                f"F.max_pool1d({x}, 2, ceil_mode={r.choice((True, False))})",
                f"F.adaptive_avg_pool1d({x}, {r.choice((1, 2, 3))})",
                f"F.interpolate({x}, scale_factor={r.choice((2, 0.5, 1.5))}, mode='{r.choice(('nearest', 'linear'))}')",
                f"F.conv1d({x}, {self.add_input((r.choice((1, 3)), t.shape[1], r.choice((1, 2))))}, "
                f"padding={r.choice((0, 1))})",
            ]
        if t.dim() == 4:
            channels = t.shape[1]
            options += [
                f"F.avg_pool2d({x}, {r.choice((1, 2))})",
                f"F.max_pool2d({x}, 2, ceil_mode={r.choice((True, False))})",
                f"F.max_pool2d({x}, 2, return_indices=True)[1]",
                f"F.adaptive_avg_pool2d({x}, {r.choice((1, 2))})",
                f"F.adaptive_max_pool2d({x}, {r.choice((1, 3))})",
                f"F.interpolate({x}, scale_factor={r.choice((2, 0.5))}, "
                f"mode='{r.choice(('nearest', 'bilinear', 'bicubic'))}')",
                f"F.conv2d({x}, {self.add_input((r.choice((1, 4)), channels, r.choice((1, 3)), r.choice((1, 2))))}, "
                f"padding={r.choice((0, 1))}, stride={r.choice((1, 2))})",
                f"F.pixel_shuffle({x}, 2)",
                f"F.unfold({x}, 2)",
                f"{x}.flatten(1).sum(-1)",
            ]
        return self.assign(r.choice(options))

    def t_random(self):
        """Draw random values, for the configuration with fallback_random."""
        x = self.pick(_floating)
        if x is None:
            return None
        r = self.rng
        return self.assign(
            r.choice(
                (
                    f"F.dropout({x}, p={r.choice((0.2, 0.5))}, training=True)",
                    f"torch.rand_like({x})",
                    f"torch.randn_like({x}) + {x}",
                    f"torch.bernoulli({x}.sigmoid())",
                    f"{x} * torch.rand_like({x})",
                )
            )
        )

    def same_dtype(self, name: str, count: int = 1) -> list[str]:
        """Return distinct elementwise expressions of a name that keep its shape and dtype."""
        return [template.format(a=name) for template in self.rng.sample(SAME_DTYPE, count)]

    def tensor_condition(self, x: str) -> str:
        """Return a condition on the values of a tensor, as a 0-d bool tensor."""
        options = [f"{x}.sum() > 0", f"({x} > 0).any()"]
        if self.env[x].numel():
            options += [f"{x}.mean() < 0", f"{x}.amax() > 1"]
        return self.rng.choice(options)

    def t_branch(self):
        """Branch on a Python value, such as a size, or on the value of a tensor, which breaks the graph."""
        x = self.pick(_floating)
        if x is None:
            return None
        r = self.rng
        t = self.env[x]
        python = [f"{x}.dim() > {r.randint(0, 3)}", f"{x}.numel() % 2 == 0"]
        if t.dim():
            d = self.dim(x)
            python.append(f"{x}.shape[{d}] > {r.randint(1, 8)}")
        tensor = [self.tensor_condition(x), f"bool(({x} < 0).all())"]
        if t.numel():
            tensor.append(f"{x}.sum().item() > 0")
        condition = r.choice(python + tensor)
        first, second = self.same_dtype(x, 2)
        v = self.fresh()
        forms = [
            f"if {condition}:\n    {v} = {first}\nelse:\n    {v} = {second}",
            f"{v} = {first}\nif {condition}:\n    {v} = {v} + 1",
            f"if {condition}:\n    {v} = {first}\nelif {r.choice(python)}:\n    {v} = {second}\n"
            f"else:\n    {v} = {x} * 0.5",
        ]
        return r.choice(forms)

    def t_choice(self):
        """Choose between two results by a tensor value with torch.where or torch.cond."""
        x = self.pick(_floating)
        if x is None:
            return None
        condition = self.tensor_condition(x)
        first, second = self.same_dtype(x, 2)
        if self.rng.random() < 0.5:
            return self.assign(f"torch.where({condition}, {first}, {second})")
        left, right = self.same_dtype("a", 2)
        return self.assign(f"torch.cond({condition}, lambda a: {left}, lambda a: {right}, ({x},))")

    def t_loop(self):
        """Loop a fixed number of times, over a range that depends on a size, or while a bounded condition holds."""
        x = self.pick(_floating)
        if x is None:
            return None
        r = self.rng
        t = self.env[x]
        v = self.fresh()
        c = f"c{self.counter}"
        step = self.same_dtype(v)[0]
        options = [
            f"{v} = {x}\nfor _ in range({r.randint(2, 4)}):\n    {v} = {step}",
            f"{v} = {x}\n{c} = 0\nwhile {c} < {x}.dim() + 1:\n    {v} = {step}\n    {c} += 1",
            f"{v} = {x}.clone()\n{c} = 0\nwhile {c} < 4 and {v}.abs().sum() > 1:\n    {v} = {v} * 0.5\n    {c} += 1",
        ]
        sized = [d for d in range(t.dim()) if 1 <= t.shape[d] <= LOOP_LIMIT]
        if sized:
            d = r.choice(sized)
            options += [
                f"{v} = {x}.select({d}, 0)\nfor i in range(1, {x}.shape[{d}]):\n"
                f"    {v} = {v} + {x}.select({d}, i) * {self.scalar()}",
                f"{v} = []\nfor row in {x}.unbind({d}):\n    {v}.append(({self.same_dtype('row')[0]}).sum())\n"
                f"{v} = torch.stack({v})",
            ]
            if d == 0:
                options.append(f"{v} = {x}.clone()\nfor i in range({x}.shape[0]):\n    {v}[i] = {v}[i] * (i + 1)")
        return r.choice(options)

    def t_scalar(self):
        """Read a Python number or list out of a tensor with .item() or .tolist(), or compute with one."""
        r = self.rng
        numbers, lists = self.numbers(), self.lists()
        if (numbers or lists) and r.random() < 0.5:
            x = self.pick(_floating)
            if x is None:
                return None
            options = [f"{x} * {r.choice(numbers)}"] if numbers else []
            if lists:
                lst = r.choice(lists)
                options += [f"{x} + sum({lst})", f"{x} * max({lst}, default=1.0)", f"{x} * len({lst})"]
                options.append(f"{x}.new_tensor({lst})")
            return self.assign(r.choice(options))
        x = self.pick(lambda v: v.numel() > 0 and v.dtype != torch.bool)
        if x is None:
            return None
        options = [f"{x}.sum().item()", f"{x}.amax().item()", f"{x}.flatten()[0].item()", f"int({x}.argmax())"]
        if _floating(self.env[x]):
            options.append(f"float({x}.mean())")
        if self.env[x].numel() <= 8:
            options.append(f"{x}.flatten().tolist()")
        return self.assign(r.choice(options))

    def t_helper(self):
        """Define a function or a closure in fn and call it."""
        x = self.pick(_floating)
        if x is None:
            return None
        r = self.rng
        v = self.fresh()
        h, c = f"h{self.counter}", f"c{self.counter}"
        body = self.same_dtype("a")[0]
        y = self.operand(x)
        options = [
            f"def {h}(a):\n    return {body}\n{v} = {h}({x})",
            f"def {h}(a, b):\n    return {body} + b\n{v} = {h}({x}, {y})",
            f"def {h}(a):\n    return {body} * {y}\n{v} = {h}({x})",
            f"{c} = 0\ndef {h}(a):\n    nonlocal {c}\n    {c} += 1\n    return a * {c}\n{v} = {h}({x}) + {h}({x})",
            f"{c} = 1.0\ndef {h}(a):\n    return a * {c}\n{c} = {self.scalar()}\n{v} = {h}({x})",
            f"def {h}(a, scale={r.choice((1, 2))}):\n    return {body} * scale\n{v} = {h}({x}, scale={self.scalar()})",
            f"{h} = lambda a: {body}\n{v} = {h}({h}({x}))",
            f"def {h}(a):\n    a.{r.choice(UNARY_INPLACE)}_()\n    return a\n{v} = {h}({x}.clone())",
        ]
        if self.env[x].numel():
            g = self.pick(lambda t: _floating(t) and t.shape == self.env[x].shape) or x
            m = f"m{self.counter}"
            options.append(
                f"def {h}(p, g, m):\n    m.mul_(0.9).add_(g, alpha=0.1)\n    step = m.abs().amax().item()\n"
                f"    p.addcdiv_(m, m.abs() + 1, value=-0.01 * step)\n"
                f"{v} = {x}.detach().clone()\n{m} = torch.zeros_like({v})\n"
                f"for _ in range({r.randint(2, 3)}):\n    {h}({v}, {g}, {m})"
            )
        return r.choice(options)

    def t_grad_mode(self):
        """Compute or change a tensor in place inside a no_grad, enable_grad, or inference_mode block."""
        x = self.pick(_floating)
        if x is None:
            return None
        r = self.rng
        v = self.fresh()
        value = self.same_dtype(x)[0]
        options = [
            f"with torch.no_grad():\n    {v} = {value}",
            f"with torch.enable_grad():\n    {v} = {value}",
            f"with torch.inference_mode():\n    {v} = {value}\n{v} = {v}.clone()",
            f"with torch.set_grad_enabled({r.choice((True, False))}):\n    {v} = {value}",
            f"with torch.no_grad():\n    {v} = {x} * 2\n{v} = {v} + {x}",
        ]
        t = self.pick(lambda w: _floating(w) and self.writable(w))
        if t is not None:
            options.append(f"with torch.no_grad():\n    {t}.mul_({self.scalar()})\n{v} = {t} + 1")
            options.append(f"with torch.no_grad():\n    {t}.{r.choice(UNARY_INPLACE)}_()\n{v} = {t} * 1")
        return r.choice(options)

    def t_graph_break(self):
        """Break the graph between two statements."""
        return "torch._dynamo.graph_break()" if self.lines else None

    def t_integer(self):
        """Compute with integer or bool tensors, alone or promoted against floats."""
        x = self.pick(lambda v: not (v.is_floating_point() or v.is_complex()) and v.dim() >= 1)
        if x is None:
            return None
        r = self.rng
        t = self.env[x]
        same = [n for n in self.tensors(lambda v: not (v.is_floating_point() or v.is_complex())) if n != x]
        y = r.choice([n for n in same if self.env[n].shape == t.shape] or [x])
        f = self.pick(lambda v: _floating(v) and _broadcasts(tuple(v.shape), tuple(t.shape)))
        d = self.dim(x)
        options = [
            f"{x} == {y}",
            f"{x} > 0",
            f"{x}.amax({d})",
            f"{x}.amin()",
            f"torch.maximum({x}, {y})",
            f"torch.sort({x}, {d}).values",
            f"{x}.argmax()",
            f"torch.where({x} > 0, {x}, {y})",
            f"{x}.flip({d})",
            f"{x}.to(torch.float64)",
            f"{x} / 2",
            f"{x} + 0.5",
            f"{x}.sum({d})",
            f"{x}.float().mean()",
        ]
        if t.dtype != torch.bool:
            options += [f"{x}.clamp(-3, 3)", f"{x} & {y}", f"{x} | {y}", f"{x} ^ {y}", f"~{x}"]
        else:
            options += [f"{x} & {y}", f"~{x}", f"{x}.any({d})", f"{x}.to(torch.int32) * 3"]
        if f is not None:
            options += [f"{x} * {f}", f"{f} + {x}", f"torch.where({x} > 0, {f}, {x})"]
        if t.dtype != torch.bool and self.profile != "limits":
            options += [
                f"{x} + {y}",
                f"{x} - {y}",
                f"{x} * {y}",
                f"{x} * 3",
                f"{x} // 2",
                f"{x} % 3",
                f"torch.remainder({x}, -3)",
                f"torch.div({x}, 2, rounding_mode='floor')",
                f"{x}.abs()",
                f"{x}.cumsum({d})",
                f"{x} << 1",
                f"{x} >> 1",
                f"torch.pow({x}, 2)",
            ]
        return self.assign(r.choice(options))

    def t_factory(self):
        """Create a tensor inside fn with a factory function, on the device and in the dtype of a tensor."""
        x = self.pick(lambda v: v.dim() >= 1)
        if x is None:
            return None
        r = self.rng
        t = self.env[x]
        on = f"dtype={x}.dtype, device={x}.device"
        value = self.scalar()
        dims = ", ".join(map(str, t.shape)) + ("," if t.dim() == 1 else "")
        options = [
            f"torch.zeros({x}.shape, {on})",
            f"torch.ones(({dims}), {on}) + {x}",
            f"torch.full({x}.shape, {value}, {on})",
            f"torch.full((2,), {x}.sum(), device={x}.device)",
            f"torch.arange({x}.shape[{self.dim(x)}], device={x}.device)",
            f"torch.arange(0, {r.choice((3, 5))}, 0.5, device={x}.device)",
            f"torch.empty({x}.shape, {on}).fill_({value})",
            f"torch.empty_like({x}).fill_({value}) * {x}",
            f"{x}.new_full({x}.shape, {value})",
            f"{x}.new_ones(({r.choice((1, 3, 4))},))",
            f"torch.zeros_like({x}) + {x}",
            f"torch.Tensor({x}.size()).fill_({value}).to({x})",
            f"torch.eye({r.choice((2, 3))}, {on})",
        ]
        return self.assign(r.choice(options))

    def t_complex(self):
        """Build a complex tensor from floating ones, or compute with a complex tensor."""
        r = self.rng
        c = self.pick(lambda v: v.is_complex())
        if c is not None and r.random() < 0.7:
            f = self.pick(lambda v: v.dtype in (torch.float32, torch.float64) and v.shape == self.env[c].shape)
            options = [
                f"{c}.abs()",
                f"{c}.angle()",
                f"{c}.real * 2",
                f"{c}.imag",
                f"{c} * {c}",
                f"{c}.conj() * {c}",
                f"torch.view_as_real({c})",
                f"{c}.exp()",
                f"{c}.sum()",
                f"{c} / ({c}.abs() + 1)",
                f"torch.sgn({c})",
                f"{c} * 1j",
            ]
            if f is not None:
                options.append(f"{c} + {f}")
            return self.assign(r.choice(options))
        f = self.pick(lambda v: v.dtype in (torch.float32, torch.float64))
        if f is None:
            return None
        options = [
            f"torch.complex({f}, {f}.sin())",
            f"torch.polar({f}.abs(), {f})",
            f"torch.view_as_complex(torch.stack([{f}, {f}.cos()], -1))",
            f"{f} * (1 + 2j)",
        ]
        return self.assign(r.choice(options))

    def initial_inputs(self) -> None:
        """Add one to three inputs, sometimes aliasing each other; a large program starts with one large input."""
        count = self.rng.choice((1, 1, 2, 2, 3))
        shape = self.rng.choice(LARGE_SHAPES) if self.large else self.shape()
        while self.parts is not None and not (shape and math.prod(shape)):
            # Every layer of a module takes an input with elements and at least one dimension.
            shape = self.shape()
        first = self.add_input(shape)
        for _ in range(count - 1):
            roll = self.rng.random()
            if roll < 0.1:
                self.add_raw_input(f"{first}.t()" if len(self.env_shape(first)) == 2 else first)
            elif roll < 0.2 and self.env_shape(first):
                self.add_raw_input(f"{first}[1:]")
            elif roll < 0.35:
                self.add_input(self.env_shape(first))
            elif roll < 0.45:
                self.add_input(self.shape(), self.rng.choice(INT_DTYPES))
            elif roll < 0.48:
                self.add_input(self.shape(), torch.complex64)
            else:
                self.add_input(self.shape())

    def env_shape(self, name: str) -> tuple[int, ...]:
        """Return the shape of an input declared so far."""
        env = self.execute([]) or {}
        value = env.get(name)
        return tuple(value.shape) if isinstance(value, torch.Tensor) else ()

    def acceptable(self, env: dict) -> bool:
        """Return whether every tensor stays small and its values fit the profile, without overflow in the body."""
        loose = self.profile in ("special", "limits")
        for name, value in env.items():
            if type(value) is float and not loose and not abs(value) <= 1e4:
                return False
            if not isinstance(value, torch.Tensor) or not value.numel():
                continue
            if value.numel() > (LARGE_NUMEL if self.large else MAX_NUMEL):
                return False
            if value.dtype == torch.bool:
                continue
            magnitude = value.detach().abs().double()
            if value.is_floating_point() and self.profile == "limits" and name.startswith("v"):
                if not bool(torch.isfinite(magnitude).all()):
                    return False
            elif value.is_floating_point() and not loose:
                if not bool(torch.isfinite(magnitude).all()) or float(magnitude.max()) > MAX_MAGNITUDE.get(
                    value.dtype, 1e4
                ):
                    return False
            elif not (value.is_floating_point() or value.is_complex() or loose):
                if float(magnitude.max()) > 2 ** (8 * value.element_size() - 2):
                    return False
        return True

    def build(self) -> Program:
        """Grow the program and return it with its configurations."""
        self.initial_inputs()
        env = self.execute([])
        if env is None:
            raise RuntimeError(f"inputs failed: {self.last_error}")
        self.env = env
        for _ in range(self.rng.randint(2, 5) if self.large else self.rng.randint(3, 10)):
            for _ in range(4 if self.large else 12):
                checkpoint = self.save()
                try:
                    line = self.statement()
                except (IndexError, ValueError, KeyError, ZeroDivisionError):
                    line = None
                if line is not None:
                    env = self.execute(self.lines + [line])
                    if env is not None and "torch.cond(" in line:
                        env = self.execute(self.lines + [line], exact=True)
                    if env is not None and self.acceptable(env):
                        self.lines.append(line)
                        self.env = env
                        break
                self.restore(checkpoint)
        body = [n for n in self.env if n.startswith("v")]
        chosen = unread_values(self.lines)
        read = [n for n in body if n not in chosen]
        chosen += self.rng.sample(read, min(len(read), self.rng.randint(0, 2)))
        if not chosen:
            chosen = body[-1:] or self.input_names[:1]
        self.prune_inputs(_return_statement(chosen))
        ret = self.differentiable_return(chosen) if self.grad else _return_statement(chosen)
        if self.parts is not None:
            return self.module_program(ret)
        if self.grad and not self.backward_works(ret):
            self.grad = False
            self.input_lines = [line.replace(", requires_grad=True", "") for line in self.input_lines]
        resizes = any(".resize_(" in line for line in self.lines)
        if not (self.random_ops or resizes or self.large) and self.rng.random() < 0.35:
            self.variant = self.resized_inputs(ret)
        source = self.source(self.lines, ret, final=True)
        return Program(source, f"tensor-{self.seed}", {"configs": self.configs(), "family": "tensor"})

    def differentiable_return(self, names: list[str]) -> str:
        """Return the return statement of fn, which detaches a value whose backward fails, as after a write in place."""
        ret = _return_statement(names)
        if self.backward_works(ret):
            return ret
        failing = [n for n in names if not self.backward_works(_return_statement([n]))]
        detached = _return_statement([f"{n}.detach()" if n in failing else n for n in names])
        return detached if len(failing) < len(names) and self.backward_works(detached) else ret

    def module_program(self, ret: str) -> Program:
        """Return the module program with changes of the module between calls, falling back to fewer features."""
        assert self.parts is not None
        changes = [c for c in self.parts.changes if not (self.parts.dropout and c.startswith("model.train("))]
        chosen = self.rng.sample(changes, min(len(changes), self.rng.choice((0, 1, 1, 2))))
        for self.module_changes, self.grad in ((chosen, True), ([], True), ([], False)):
            if not self.grad:
                self.input_lines = [line.replace(", requires_grad=True", "") for line in self.input_lines]
            program = Program(self.source(self.lines, ret, final=True), f"tensor-{self.seed}")
            if run_program(program, "cpu").leaves is not None:
                break
        program.meta = {"configs": self.configs(), "family": "tensor"}
        return program

    def resized_inputs(self, ret: str) -> list[str]:
        """Return input lines with one size of a bound input changed, if fn still runs on them, else []."""
        bound = [line for line in self.input_lines if " = " in line]
        sizes = sorted({int(m) for line in bound for m in re.findall(r"(?<![\w.])(\d+)(?=[,)])", line) if int(m) >= 2})
        if not sizes:
            return []
        old = self.rng.choice(sizes)
        new = self.rng.choice((old + 1, old * 2, 1, max(2, old - 1)))
        pattern = re.compile(rf"(?<![\w.]){old}(?=[,)])")
        lines = [pattern.sub(str(new), line) if " = " in line else line for line in self.input_lines]
        shapes: list = []
        self.variant = lines
        try:
            source = self.source(self.lines, ret, final=True)
            out = self.run(source, ("inputs", "inputs_resized"), shapes, exact=self.uses_cond())
            if self.grad:
                _backward_from(out)
        except Exception:
            return []
        finally:
            self.variant = []
        return lines if shapes[0] != shapes[1] else []

    def prune_inputs(self, ret: str) -> None:
        """Drop the inputs that neither the body nor a kept input uses, keeping the first input and every draw."""
        text = "\n".join(self.lines + [ret])
        used = {n for n in self.input_names if re.search(rf"\b{n}\b", text)} | {self.input_names[0]}
        for line in reversed(self.input_lines):
            name, expr = line.split(" = ", 1)
            if name in used:
                used |= {n for n in self.input_names if re.search(rf"\b{n}\b", expr)}
        lines = []
        for line in self.input_lines:
            name, expr = line.split(" = ", 1)
            if name in used:
                lines.append(line)
            elif "T." in expr:
                # An unbound draw keeps the stream, so the kept inputs get their validated values.
                lines.append(expr)
        self.input_lines = lines
        self.input_names = [n for n in self.input_names if n in used]

    def uses_cond(self) -> bool:
        """Return whether the body calls torch.cond, whose backward differs from the branch it stands for."""
        return any("torch.cond(" in line for line in self.lines)

    def backward_works(self, ret: str) -> bool:
        """Return whether backward through the outputs runs eagerly."""
        try:
            _backward_from(self.run(self.source(self.lines, ret), exact=self.uses_cond()))
            return True
        except Exception:
            return False

    def configs(self) -> list[str]:
        """Pick the configurations that this program runs under."""
        if self.random_ops and any("rand" in line or "dropout" in line or "bernoulli" in line for line in self.lines):
            return ["inductor-fallback-random"]
        names = ["aot_eager", "inductor"]
        r = self.rng
        if r.random() < 0.5:
            names.append("inductor-dynamic")
        if self.device == "cuda" and r.random() < 0.06 and sampled(self.device, "inductor-max-autotune"):
            names.append("inductor-max-autotune")
        if self.device == "cuda" and self.calls > 1 and r.random() < 0.5:
            names.append("inductor-cudagraphs")
        if r.random() < 0.05 and sampled(self.device, "inductor-cpp-wrapper"):
            names.append("inductor-cpp-wrapper")
        if (self.parts is not None or not self.grad) and r.random() < (0.25 if self.parts is not None else 0.05):
            names.append("inductor-freezing")
        return names


def _return_statement(values: list[str]) -> str:
    return f"return {', '.join(values)}" + ("," if len(values) == 1 else "")


def unread_values(lines: list[str]) -> list[str]:
    """Return the body variables whose last value no later statement reads, which only a return shows."""
    unread: list[str] = []
    for line in lines:
        # A statement that assigns nothing changes the tensor of its out argument or else the one that it names first.
        changed = re.findall(r"^\s*(v\d+) = ", line, re.M)
        changed = changed or re.findall(r"\bout=(\w+)\)$", line) or re.findall(r"\b[av]\d+\b", line)[:1]
        named = set(re.findall(r"\bv\d+\b", line))
        unread = [n for n in unread if n not in named] + [n for n in dict.fromkeys(changed) if n[0] == "v"]
    return unread


def _floating(t: torch.Tensor) -> bool:
    return t.is_floating_point()


def _python_cond(pred, true_fn, false_fn, operands):
    return true_fn(*operands) if pred else false_fn(*operands)


def _overlaps(t: torch.Tensor) -> bool:
    extent = 1
    dims = [(size, stride) for size, stride in zip(t.shape, t.stride(), strict=True) if size > 1]
    for size, stride in sorted(dims, key=lambda dim: dim[1]):
        if stride < extent:
            return True
        extent += (size - 1) * stride
    return False


def _backward_from(out) -> None:
    roots = [
        t
        for t in (out if isinstance(out, tuple) else (out,))
        if isinstance(t, torch.Tensor) and t.requires_grad and (t.is_floating_point() or t.is_complex())
    ]
    if roots:
        torch.autograd.backward(roots, [torch.ones_like(t) for t in roots])


def _storage_holds_numel(t: torch.Tensor) -> bool:
    return bool((t.storage_offset() + t.numel()) * t.element_size() <= t.untyped_storage().nbytes())


def _broadcasts(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
    for x, y in zip(reversed(a), reversed(b), strict=False):
        if x != y and x != 1:
            return False
    return len(a) <= len(b)


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype)


def generate(seed: int, device: str) -> Program:
    """Return the tensor program of a seed."""
    return TensorProgramBuilder(seed, device).build()
