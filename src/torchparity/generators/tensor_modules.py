from dataclasses import dataclass, field

LAYER_KINDS = ("linear", "conv", "batch_norm", "layer_norm", "embedding", "dropout", "parameter", "buffer", "attribute")


@dataclass
class ModuleParts:
    """The layers, parameters, buffers, and attributes of the nn.Module that a tensor program tests."""

    training: bool
    lines: list[str] = field(default_factory=list)
    changes: list[str] = field(default_factory=list)
    dropout: bool = False

    def save(self) -> tuple[int, int, bool]:
        """Return a checkpoint, to undo the parts of a rejected statement."""
        return len(self.lines), len(self.changes), self.dropout

    def restore(self, checkpoint: tuple[int, int, bool]) -> None:
        """Undo the parts added after a checkpoint."""
        lines, changes, self.dropout = checkpoint
        del self.lines[lines:]
        del self.changes[changes:]

    def model_source(self, params: str, dtype: str, grad: bool) -> list[str]:
        """Return the lines of the Model class, whose forward calls fn, and of build()."""
        out = ["class Model(torch.nn.Module):", "    def __init__(self):", "        super().__init__()"]
        out += [f"        {line}" for line in self.lines]
        out += [f"        self.train({self.training})", "", f"    def forward(self, {params}):"]
        out += [f"        return fn(self, {params})", "", "", "def build():"]
        model = f"Model().to(DEVICE, {dtype})"
        out += [f"    return {model}" if grad else f"    return {model}.requires_grad_(False)", "", ""]
        return out


def module_statement(builder, parts: ModuleParts) -> str | None:
    """Add a layer, a parameter, a buffer, or an attribute to the module and return the statement that uses it."""
    r = builder.rng
    x = builder.pick(lambda v: v.dtype == builder.dtype and v.dim() >= 1 and v.numel() > 0)
    if x is None:
        return None
    t = builder.env[x]
    v = builder.fresh()
    k = builder.counter
    last = t.shape[-1]
    kind = r.choice([kind for kind in LAYER_KINDS if kind != "dropout" or not parts.training])
    if kind == "linear":
        out = r.choice((1, 3, 4, 8))
        parts.lines.append(f"self.lin{k} = torch.nn.Linear({last}, {out}, bias={r.choice((True, False))})")
        parts.changes += [
            f"model.lin{k} = torch.nn.Linear({last}, {out}).to(model.lin{k}.weight)",
            f"with torch.no_grad():\n    model.lin{k}.weight.mul_(0.5)",
        ]
        return f"{v} = m.lin{k}({x})"
    if kind == "conv" and t.dim() in (3, 4):
        layer = "Conv1d" if t.dim() == 3 else "Conv2d"
        size, pad, out = r.choice((1, 3)), r.choice((0, 1)), r.choice((1, 2, 4))
        parts.lines.append(f"self.conv{k} = torch.nn.{layer}({t.shape[1]}, {out}, {size}, padding={pad})")
        parts.changes.append(f"with torch.no_grad():\n    model.conv{k}.weight.add_(0.25)")
        return f"{v} = m.conv{k}({x})"
    if kind == "batch_norm" and t.dim() in (2, 3, 4):
        layer = "BatchNorm2d" if t.dim() == 4 else "BatchNorm1d"
        parts.lines.append(f"self.bn{k} = torch.nn.{layer}({t.shape[1]}, momentum={r.choice((0.1, 0.5))})")
        parts.changes += [f"model.bn{k}.reset_running_stats()", f"model.train({not parts.training})"]
        return f"{v} = m.bn{k}({x})"
    if kind == "layer_norm":
        parts.lines.append(f"self.ln{k} = torch.nn.LayerNorm({last}, elementwise_affine={r.choice((True, False))})")
        return f"{v} = m.ln{k}({x})"
    if kind == "embedding":
        rows, width = r.choice((3, 5, 10)), r.choice((2, 4, 8))
        index = builder.add_raw_input(f"T.randint(0, {rows}, {', '.join(map(str, builder.shape(r.randint(1, 2))))})")
        padding = f", padding_idx={r.randrange(rows)}" if r.random() < 0.3 else ""
        parts.lines.append(f"self.emb{k} = torch.nn.Embedding({rows}, {width}{padding})")
        parts.changes.append(f"with torch.no_grad():\n    model.emb{k}.weight[0] = 1.5")
        return f"{v} = m.emb{k}({index})"
    if kind == "dropout":
        parts.dropout = True
        parts.lines.append(f"self.drop{k} = torch.nn.Dropout({r.choice((0.2, 0.5))})")
        return f"{v} = m.drop{k}({x})"
    if kind == "parameter":
        parts.lines.append(f"self.w{k} = torch.nn.Parameter(torch.randn({last}))")
        parts.changes.append(f"with torch.no_grad():\n    model.w{k}.copy_(torch.randn({last}))")
        return f"{v} = {x} {r.choice(('*', '+', '-'))} m.w{k}"
    if kind == "buffer":
        if r.random() < 0.5:
            parts.lines.append(f'self.register_buffer("s{k}", torch.zeros(()))')
            parts.changes.append(f"model.s{k}.zero_()")
            return f"m.s{k}.add_(1)\n{v} = {x} * m.s{k}"
        parts.lines.append(f'self.register_buffer("s{k}", torch.zeros({last}))')
        parts.changes.append(f"model.s{k}.fill_(1.0)")
        return f"m.s{k}.mul_(0.9).add_({x}.detach().reshape(-1, {last}).mean(0), alpha=0.1)\n{v} = {x} - m.s{k}"
    if kind == "attribute":
        roll = r.random()
        if roll < 0.35:
            parts.lines.append(f"self.n{k} = 0")
            parts.changes.append(f"model.n{k} = {r.choice((5, -2))}")
            return f"m.n{k} += 1\n{v} = {x} * m.n{k}"
        if roll < 0.7:
            parts.lines.append(f"self.scale{k} = {r.choice((0.5, 2.0, -1.0))}")
            parts.changes.append(f"model.scale{k} = {r.choice((3.0, 0.25))}")
            return f"{v} = {x} * m.scale{k}"
        first, second = builder.same_dtype(x, 2)
        parts.lines.append(f"self.flag{k} = {r.choice((True, False))}")
        parts.changes.append(f"model.flag{k} = not model.flag{k}")
        return f"if m.flag{k}:\n    {v} = {first}\nelse:\n    {v} = {second}\nm.flag{k} = not m.flag{k}"
    return None


def module_scenario(changes: list[str], grad: bool) -> list[str]:
    """Return the scenario of a module program: calls, changes of the module between calls, and backward."""
    out = [
        "def scenario(f, T):",
        '    model = getattr(f, "_orig_mod", f)',
        "    args = inputs(T)",
        "    observed = [T.snap(f(*args)) for _ in range(CALLS)]",
    ]
    out += [f"    {part}" for change in changes for part in change.split("\n")]
    out.append("    out = f(*args)")
    if grad:
        out += [
            "    roots = [t for t in out if isinstance(t, torch.Tensor) and t.requires_grad]",
            "    if roots and torch.is_grad_enabled():",
            "        torch.autograd.backward(roots, [T.like(t) for t in roots])",
        ]
    out.append("    observed += [T.snap(out), T.snap(list(args)), T.snap(model.state_dict())]")
    if grad:
        out.append('    observed.append({"grads": T.snap([p.grad for p in model.parameters()])})')
    out.append("    return observed")
    return out
