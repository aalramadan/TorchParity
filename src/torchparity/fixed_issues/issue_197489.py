import torch
from torch._inductor import config
from torch._inductor.fx_passes.post_grad import remove_noop_ops

ISSUE = 197489
TITLE = "remove_noop_ops removes clone with a different storage_offset"
DEVICE = "cpu"
CONFIG = "inductor"

# Each run loads the program again, and an op can be registered once per process.
if not hasattr(torch.ops, "storage_offset_repro") or not hasattr(torch.ops.storage_offset_repro, "as_tensor"):

    @torch.library.custom_op("storage_offset_repro::as_tensor", mutates_args=())
    def storage_offset_as_tensor(x: torch.Tensor) -> torch.Tensor:
        """Return a tensor's storage offset as a scalar tensor."""
        return torch.tensor(x.storage_offset(), device=x.device, dtype=torch.int64)

    @storage_offset_as_tensor.register_fake
    def _(x: torch.Tensor) -> torch.Tensor:
        return torch.empty((), device=x.device, dtype=torch.int64)


def fn(x):
    return torch.ops.storage_offset_repro.as_tensor(x[1:].clone())


def scenario(f, T):
    x = T.tensor([float(i) for i in range(8)])
    with config.patch({"post_grad_custom_post_pass": remove_noop_ops}):
        out = f(x)
    return [T.snap(out)]
