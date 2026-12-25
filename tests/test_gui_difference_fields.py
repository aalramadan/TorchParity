import pytest

from torchparity.gui.difference_fields import FIELDS, detail_fields, difference_fields


@pytest.mark.parametrize(
    ("detail", "expected"),
    [
        (
            "1 of 32 elements differ beyond the rounding of float32; at (19,) uncompiled -32, compiled -31.4150372, "
            "float64 -31.9778339; error 0.563, allowed 0.107",
            {"count": 1, "total": 32, "index": "(19,)", "uncompiled": "-32", "compiled": "-31.4150372"}
            | {"float64": "-31.9778339", "error": "0.563", "allowed": "0.107"},
        ),
        (
            "uncompiled 76.5, compiled 5.0; error 71.5, allowed 4.08e-13, float64 76.5",
            {"uncompiled": "76.5", "compiled": "5.0", "float64": "76.5", "error": "71.5", "allowed": "4.08e-13"},
        ),
        (
            "4 of 96 zeros differ in sign; at (2, 9) uncompiled -0.0, compiled 0.0",
            {"count": 4, "total": 96, "index": "(2, 9)", "uncompiled": "-0.0", "compiled": "0.0"},
        ),
        (
            "33 of 96 elements differ in NaN or infinity; at (0, 0, 5) uncompiled 0.84375, compiled inf",
            {"count": 33, "total": 96, "index": "(0, 0, 5)", "uncompiled": "0.84375", "compiled": "inf"},
        ),
        (
            "3 of 9 elements differ beyond the rounding of float16; at (7,) uncompiled -0.15, compiled -1.15; "
            "error 1, allowed 0.001; no float64 reference",
            {"count": 3, "total": 9, "index": "(7,)", "uncompiled": "-0.15", "compiled": "-1.15"}
            | {"error": "1", "allowed": "0.001"},
        ),
        ("uncompiled int 0, compiled NoneType None", {"uncompiled": "int 0", "compiled": "NoneType None"}),
        ("uncompiled torch.uint8, compiled torch.int8", {"uncompiled": "torch.uint8", "compiled": "torch.int8"}),
        ("uncompiled on cpu, compiled on cuda", {"uncompiled": "cpu", "compiled": "cuda"}),
        ("the compiled run returned fewer leaves", {}),
    ],
)
def test_detail_fields_reads_each_value_that_the_text_of_a_difference_names(detail, expected):
    assert detail_fields(detail) == dict.fromkeys(FIELDS) | expected


def test_difference_fields_prefers_the_fields_of_the_verdict_over_its_text():
    mismatch = {
        "path": "[0]",
        "kind": "value",
        "severity": "gross",
        "detail": "uncompiled 1, compiled 2",
        "dtype": "float32",
        "uncompiled": 1.0,
        "compiled": 3.0,
    }
    fields = difference_fields(mismatch)
    assert (fields["uncompiled"], fields["compiled"], fields["float64"]) == (1.0, 3.0, None)
    assert fields["source"] == "fields" and fields["detail"] == "uncompiled 1, compiled 2"


def test_difference_fields_names_a_nan_or_an_infinity_that_a_verdict_stores_as_null():
    mismatch = {
        "path": "[0]",
        "kind": "nonfinite",
        "severity": "gross",
        "detail": "12 of 16 elements differ in NaN or infinity; at (0, 1) uncompiled -0.0, compiled nan",
        "dtype": "float32",
        "count": 12,
        "total": 16,
        "index": [0, 1],
        "uncompiled": -0.0,
        "compiled": None,
        "float64": 1.0,
    }
    fields = difference_fields(mismatch)
    assert (fields["compiled"], fields["float64"], fields["index"]) == ("nan", 1.0, [0, 1])
    assert fields["source"] == "fields"


def test_difference_fields_falls_back_to_the_text_of_an_older_verdict():
    mismatch = {"path": "[0]", "kind": "python", "severity": "gross", "detail": "uncompiled 1, compiled 2"}
    fields = difference_fields(mismatch)
    assert (fields["uncompiled"], fields["compiled"], fields["dtype"], fields["source"]) == ("1", "2", None, "detail")
