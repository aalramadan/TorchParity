import json

import pytest
from test_findings import SIN, add_finding

from torchparity.finding_causes import (
    cause_key,
    differing_call,
    first_stage,
    normalized_exception,
    path_tokens,
    stage_of,
)
from torchparity.findings import group_findings
from torchparity.reduce import Target

DEFAULT = """import torch

def fn(a0, a1):
    v0 = a0.sin()
    v1 = a1 * 2
    a1.add_(1)
    return (v1, v0)
"""

SCENARIO = """class WithMeter:

    def __init__(self, value):
        self.value = value

def fn(x, data):
    count_ = data['count']
    n1 = len(data)
    n5 = max(n1, count_)
    n8 = WithMeter(n5)
    return ((n8,),)

def scenario(f, T):
    x = T.randn(1)
    data = {'count': -2}
    observed = [T.snap(f(x, data)), T.snap(data)]
    data['count'] = float(data['count']) / 2
    observed += [T.snap(f(x, data)), T.snap(data)]
    return observed
"""


def test_path_tokens_split_indices_keys_and_attributes():
    assert path_tokens("[6][1]['a'][0].value") == [6, 1, "a", 0, ".value"]


def test_differing_call_follows_a_returned_name_to_the_call_that_made_it():
    assert differing_call(DEFAULT, "[0]['out'][1]") == "sin"
    assert differing_call(DEFAULT, "[0]['out'][0]") == "Mult"
    assert differing_call(DEFAULT, "[0]['args'][1]") == "add_"


def test_differing_call_follows_a_constructor_attribute_into_the_argument_that_set_it():
    assert differing_call(SCENARIO, "[2][0][0].value") == "max"


def test_normalized_exception_ignores_quoted_names_and_numbers_but_keeps_the_raising_frame():
    code_f = {"type": "ValueError", "message": "Unknown format code 'f' for object of type 'str'", "where": "lazy.py:x"}
    code_d = {**code_f, "message": "Unknown format code 'd' for object of type 'str'"}
    assert normalized_exception(code_f) == normalized_exception(code_d)
    box = {"type": "AttributeError", "message": "'Box' object has no attribute 'value'", "where": "p_1.py:__hash__"}
    sub = {**box, "message": "'SubBox' object has no attribute 'value'"}
    assert normalized_exception(box) == normalized_exception(sub)
    pow_cause = {"type": "RuntimeError", "message": "Expected cond to be True, but got False.", "where": "a.py:f"}
    isqrt = {"type": "TypeError", "message": "'SymFloat' object cannot be interpreted as an integer", "where": "b.py:g"}
    assert normalized_exception(pow_cause) != normalized_exception(isqrt)


def test_first_stage_is_the_earliest_configuration_that_shows_the_same_kind():
    difference = {"path": "[0]['out'][0]", "kind": "python", "severity": "gross", "detail": "d"}
    verdict = {
        "findings": [
            {"config": "inductor", "kind": "mismatch", "mismatches": [difference]},
            {"config": "eager", "kind": "mismatch", "mismatches": [difference]},
        ]
    }
    assert first_stage(verdict, Target("inductor", "cpu", "python", True, "out", "")) == "Dynamo"


def test_first_stage_ignores_a_smaller_difference_and_one_in_another_section_of_an_earlier_stage():
    wrong = {"path": "[0]['out'][0]", "kind": "value", "severity": "gross", "detail": "d"}
    rounded = {**wrong, "severity": "precision"}
    elsewhere = {**wrong, "path": "[1]['grads'][0]"}
    for earlier in (rounded, elsewhere):
        verdict = {
            "findings": [
                {"config": "aot_eager", "kind": "mismatch", "mismatches": [earlier]},
                {"config": "inductor", "kind": "mismatch", "mismatches": [wrong]},
            ]
        }
        assert first_stage(verdict, Target("inductor", "cpu", "value", True, "out", "float32")) == "Inductor"


TWO_OUTPUTS = """
def fn(a0):
    v0 = a0.tanh()
    v1 = v0 / 1
    return (v0, v1)
"""


def test_differing_call_names_the_operations_behind_a_gradient_or_a_shared_storage():
    assert differing_call(TWO_OUTPUTS, "[1]['probe']['storage'][1]") == "Div"
    assert differing_call(TWO_OUTPUTS, "[1]['grads'][0]") == "tanh, Div"
    assert differing_call(TWO_OUTPUTS.replace("/ 1", "* 2"), "[1]['grads'][0]") == "tanh, Mult"


def test_groups_keep_apart_errors_with_one_message_and_two_causes_and_merge_one_cause_over_configs(tmp_path):
    message = "TorchRuntimeError: RuntimeError when making fake tensor call (at utils.py:4479)"
    pow_cause = {"type": "RuntimeError", "message": "Expected cond to be True", "where": "s.py:f"}
    causes = {
        "pow-a": (["eager"], pow_cause),
        "pow-b": (["aot_eager", "eager"], pow_cause),
        "isqrt": (["eager"], {"type": "TypeError", "message": "'SymFloat' object cannot be", "where": "u.py:g"}),
    }
    for name, (configs, cause) in causes.items():
        folder = add_finding(tmp_path, name, SIN)
        errors = [{"config": config, "kind": "error", "error": message} for config in configs]
        failed = {"status": "error", "device": "cpu", "findings": errors}
        (folder / "verdict.json").write_text(json.dumps(failed))
        (folder / "reduced.py").write_text(SIN)
        (folder / "reduced.json").write_text(json.dumps({"reproduced": True, "cause": cause}))
    found = sorted((g["count"], g["stage"]) for g in group_findings(tmp_path))
    assert found == [(1, "Dynamo"), (2, "Dynamo")]


def test_differing_call_follows_a_one_element_tuple_into_its_element():
    assert differing_call(SCENARIO, "[2][0]") == "WithMeter"


def test_normalized_exception_merges_messages_that_differ_only_in_generated_file_names():
    message = "cgndsmebzzjesh4qkqkwwqtgmjny6ewzur.main.so: file too short"
    first = {"type": "ImportError", "message": message, "where": "a:b"}
    second = {**first, "message": "c7vsNwi2rlgk9faibfyca3xNegu4qrjuuh.main.so: file too short"}
    assert normalized_exception(first) == normalized_exception(second)


def test_normalized_exception_merges_messages_that_differ_only_in_an_address():
    message = "4*s92 is not tracked with proxy for <torch.fx.PythonKeyTracer object at 0x7c5a6d99af90>"
    first = {"type": "RuntimeError", "message": message, "where": "a:b"}
    second = {**first, "message": message.replace("0x7c5a6d99af90", "0x75936ef3c590")}
    assert normalized_exception(first) == normalized_exception(second)


@pytest.mark.parametrize(
    ("config", "stage"), [("inductor-dynamic", "Inductor"), ("openvino", "OpenVINO"), ("onnxruntime", "ONNX Runtime")]
)
def test_stage_names_the_compiler_of_a_configuration(config, stage):
    assert stage_of(config) == stage


def test_crash_causes_name_the_program_without_its_module_number_or_the_float64_wrapper():
    target = Target("eager", "cpu", "crash:SIGSEGV", True, "", "")
    keys = []
    for number in (0, 5):
        frames = ["__init__.py:string_at", f"torchparity_program_{number}.py:fn", "float64_reference.py:__call__"]
        keys.append(cause_key({}, target, {"frames": [*frames, "check_program.py:run_program"]}, ""))
    assert keys[0] == keys[1]
    assert keys[0][2] == "__init__.py:string_at < program.py:fn < check_program.py:run_program"


def test_python_numbers_that_become_tensors_group_without_the_call_that_made_them():
    target = Target("openvino", "cpu", "type", True, "out", "int/int64")
    sources = ["def fn(x):\n    return (x, 2 * 3)\n", "def fn(x):\n    return (x, len(x) - 1)\n"]
    record = {"difference": {"path": "[0]['out'][1]"}}
    keys = {cause_key({}, target, record, source) for source in sources}
    assert keys == {("OpenVINO", "type out", "Python int became a int64 tensor")}
    other = Target("openvino", "cpu", "type", True, "out", "int/float")
    assert cause_key({}, other, record, sources[0])[2] == "Mult"


def test_gradients_that_appear_or_vanish_group_without_the_operation_of_the_output():
    verdict = {"findings": []}
    record = {"difference": {"path": "[1]['grads'][0]"}}
    for leaf, cause in (("NoneType/float32", "None became a gradient"), ("float16/NoneType", "a gradient became None")):
        target = Target("aot_eager", "cpu", "type", True, "grads", leaf)
        assert cause_key(verdict, target, record, TWO_OUTPUTS) == ("AOTAutograd", "type grads", cause)
