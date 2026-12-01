import pytest

from investor_rag.kpi.numbers import digits_key, numbers_in_text, parse_indian_number, to_crore


@pytest.mark.parametrize("text, expected", [
    ("10,75,675", 1075675.0),
    ("**10,75,675**", 1075675.0),
    ("(1,246)", -1246.0),
    ("59.69", 59.69),
    ("₹ 71.58", 71.58),
    ("-", 0.0),
    ("–", 0.0),
    ("n/a", None),
    ("", None),
])
def test_parse_indian_number(text, expected):
    assert parse_indian_number(text) == expected


@pytest.mark.parametrize("unit, value, expected", [
    ("crore", 100.0, 100.0),
    ("(Iin crore)", 100.0, 100.0),
    ("lakh", 100.0, 1.0),
    ("million", 100.0, 10.0),
    ("billion", 1.0, 100.0),
    ("unknown", 1.0, None),
    (None, 1.0, None),
])
def test_to_crore(unit, value, expected):
    assert to_crore(value, unit) == expected


def test_value_matching_ignores_formatting():
    assert digits_key("10,75,675") == "1075675"
    assert "1075675" in numbers_in_text("|**Revenue from Operations**|25|**10,75,675**|**9,80,136**|")
