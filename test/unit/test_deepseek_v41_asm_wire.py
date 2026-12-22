"""The asm all-reduces' wire setting (``deepseek_v41/asm/layer.py``) on CPU."""

import pytest

from sgl_amd_mono.deepseek_v41.asm import layer


def test_a_rows_rule_switches_the_wire_at_its_row_count():
    rule = layer.parse_wire_rule("bf16<128:i4f8")
    assert rule == ("bf16", 128, "i4f8")
    assert [layer.wire_for(rule, m) for m in (49, 127, 128, 256)] == [
        "bf16",
        "bf16",
        "i4f8",
        "i4f8",
    ]
    for plain in layer.WIRE_NAMES:
        plain_rule = layer.parse_wire_rule(plain)
        assert [layer.wire_for(plain_rule, m) for m in (49, 256)] == [plain, plain]


@pytest.mark.parametrize(
    "bad", ["int8", "bf16<128", "bf16<x:fp8", "bf16<128:int8", "int8<128:fp8"]
)
def test_an_unknown_wire_or_rule_is_refused(bad, monkeypatch):
    monkeypatch.setenv("SGLANG_AMD_MONO_ASM_WIRE", bad)
    with pytest.raises(ValueError, match="SGLANG_AMD_MONO_ASM_WIRE"):
        layer.wire()
