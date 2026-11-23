import torch

ISSUE = 205697
TITLE = "in-place slice mutation inside a cuda stream returns stale or zero memory"
DEVICE = "cuda"
CONFIG = "inductor"

s1 = torch.cuda.Stream()


def fn(x, w1, w2):
    a = (x @ w1).clone()
    ev = torch.cuda.Event()
    ev.record()
    with torch.cuda.stream(s1):
        s1.wait_event(ev)
        b = (x @ w2).clone()
        b[:, :8].mul_(2.0).add_(0.5)
        ev2 = torch.cuda.Event()
        ev2.record()
    a[:, 8:].add_(x[:, 8:].sin())
    torch.cuda.current_stream().wait_event(ev2)
    return a + b, b[:, :8]


def scenario(f, T):
    x = T.randn(16, 16)
    w1 = T.randn(16, 16) * 0.2
    w2 = T.randn(16, 16) * 0.2
    seen = []
    with torch.no_grad():
        for i in range(3):
            seen.append(T.snap(f(x + i * 0.1, w1, w2)))
            torch.cuda.synchronize()
    return seen
