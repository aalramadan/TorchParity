"""Checks with TorchTPU on a TPU, which run only where TorchTPU is installed and finds one."""

import pytest
import torch

from torchparity.check_program import run_program
from torchparity.compile_configs import CONFIGS
from torchparity.program_loader import Program
from torchparity.worker import run_job

pytestmark = pytest.mark.skipif(not hasattr(torch, "tpu"), reason="TorchTPU is not installed or finds no TPU")

MODEL = """
import torch

DEVICE = "tpu"


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = torch.nn.BatchNorm1d(4)
        self.linear = torch.nn.Linear(4, 3)

    def forward(self, x):
        return self.linear(self.norm(x)).relu()


def build():
    return Model().to(DEVICE, torch.float32)


def inputs(T):
    return T.randn(6, 4, requires_grad=True)
"""


ONE_CALL = "import torch\n\n\ndef fn(x):\n    return {}\n\n\ndef inputs(T):\n    return T.randn(3)\n"


def check(source: str, tmp_path) -> dict:
    job = {"id": 0, "source": source, "device": "tpu", "configs": ["torchtpu"]}
    return run_job(job, tmp_path / "program.py")["verdict"]


def test_a_module_with_buffers_and_gradients_passes_on_the_tpu(tmp_path):
    verdict = check(MODEL, tmp_path)
    assert verdict["status"] == "ok", verdict
    assert verdict["compiled"]["torchtpu"]["graphs"] == 1


def test_a_generated_program_passes_on_the_tpu(tmp_path):
    job = {"id": 0, "family": "tensor", "seed": 5, "device": "tpu", "configs": ["torchtpu"]}
    result = run_job(job, tmp_path / "program.py")
    assert result["verdict"]["status"] == "ok", result["verdict"]


def test_an_operator_that_torchtpu_lacks_makes_a_program_invalid(tmp_path):
    verdict = check(ONE_CALL.format("torch.special.i1e(x)"), tmp_path)
    assert verdict["status"] == "invalid" and "is not implemented for TPU" in verdict["eager_error"]


def test_a_draw_from_the_generator_of_the_tpu_is_seen():
    assert run_program(Program(ONE_CALL.format("torch.rand_like(x)")), "tpu").random_draws
    assert not run_program(Program(ONE_CALL.format("x + 1")), "tpu").random_draws


def test_products_run_at_the_full_precision_of_float32():
    torch.set_float32_matmul_precision("medium")
    for config in (None, CONFIGS["torchtpu"]):
        run = run_program(Program(ONE_CALL.format("torch.get_float32_matmul_precision()")), "tpu", config=config)
        assert "highest" in [leaf.value for leaf in run.leaves or []]
