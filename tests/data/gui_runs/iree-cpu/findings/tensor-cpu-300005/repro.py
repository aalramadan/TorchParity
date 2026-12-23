import torch

def fn(a0, a2, a7, a10, a15, a17):
    v0 = a2.softmax(-2)
    v6 = v0.unbind(2)[0]
    return (v6, v0)

def inputs():
    a0 = torch.randn((1, 1, 1, 1))
    torch.randint(-4, 1, (1,))[..., ::2]
    a2 = torch.randn((2, 1, 1))
    torch.randn((1, 1))
    torch.randn((2, 2, 1, 1))
    torch.randn((2, 1, 1))
    torch.randn((2, 1, 1))
    a7 = torch.randn((2, 1, 1))
    torch.rand((1, 1)) < 0.5
    torch.randn((1, 1, 1))
    a10 = torch.randn((2, 1, 1))
    torch.randn((2, 1, 1))
    torch.randn((2, 1, 1)).transpose(-1, -2)
    (torch.rand((1, 1)) < 0.5)[1:]
    torch.randn((1, 1, 2))
    a15 = torch.randperm(2)[:1]
    (torch.rand((1, 1, 1)) < 0.5).expand(2, 8, 31)
    a17 = torch.randn((1, 1, 1, 1))
    torch.randn((1,)).expand(31)
    torch.randn((1,))
    torch.rand((1,))
    torch.randn((1, 1)).transpose(-1, -2)
    torch.rand((2, 1)) < 0.5
    return (a0, a2, a7, a10, a15, a17)

def inputs_resized():
    a0 = torch.randn((7, 1, 3, 3))
    torch.randint(-4, 5, (6,))[..., ::2]
    a2 = torch.randn((2, 31, 8))
    torch.randn((31, 8))
    torch.randn((2, 2, 31, 8))
    torch.randn((2, 31, 8))
    torch.randn((2, 31, 8))
    a7 = torch.randn((2, 31, 8))
    torch.rand((31, 31)) < 0.5
    torch.randn((1, 31, 1))
    a10 = torch.randn((2, 8, 31))
    torch.randn((2, 8, 31))
    torch.randn((2, 31, 8)).transpose(-1, -2)
    (torch.rand((9, 8)) < 0.5)[1:]
    torch.randn((3, 8, 2))
    a15 = torch.randperm(2)[:1]
    (torch.rand((1, 8, 31)) < 0.5).expand(2, 8, 31)
    a17 = torch.randn((7, 1, 3, 3))
    torch.randn((1,)).expand(31)
    torch.randn((8,))
    torch.rand((8,))
    torch.randn((8, 1)).transpose(-1, -2)
    torch.rand((2, 8)) < 0.5
    return (a0, a2, a7, a10, a15, a17)


def run(compiled):
    torch.manual_seed(0)
    f = torch.compile(fn, backend='iree_turbine', dynamic=False) if compiled else fn
    args = inputs()
    f(*args)
    args = inputs_resized()
    out = f(*args)
    leaves = torch.utils._pytree.tree_leaves((out, args))
    tensors = [t for t in leaves if isinstance(t, torch.Tensor)]
    storages = [t.untyped_storage().data_ptr() or -i for i, t in enumerate(tensors)]
    # For each output and input, the position of the first earlier tensor in the same storage.
    sharing = [storages.index(s) if storages.index(s) < i else None for i, s in enumerate(storages)]
    raised = []
    with torch.no_grad():
        for t in torch.utils._pytree.tree_leaves(out):
            if isinstance(t, torch.Tensor) and (t.is_floating_point() or t.is_complex()):
                try:
                    t.add_(1)
                    raised.append(None)
                except RuntimeError as exc:
                    raised.append(type(exc).__name__)
    return {"storage": sharing, "raised": raised, "args": list(args)}


with torch.no_grad():
    uncompiled = run(False)
    print("uncompiled result['storage'][1]:", uncompiled['storage'][1])
    compiled = run(True)
    print("compiled result['storage'][1]:  ", compiled['storage'][1])
