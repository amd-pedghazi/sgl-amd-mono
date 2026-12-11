"""The DeepSeek-V4.1 gfx950 monokernel spec on CPU (RFC #43949).

The layers its forward covers on DeepSeek-V4.1-Flash, its registry entry, its per-output bounds
and its model refusal reasons; SGLang checks its declared requirements, as for every spec."""

from types import SimpleNamespace

import pytest
import torch

try:
    from sglang.kernels.plugin_kernels.amd import spec as registry
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels import spec as registry

import sgl_amd_mono
from sgl_amd_mono.deepseek_v41 import CANDIDATES, HF_CONFIG, draft
from sgl_amd_mono.deepseek_v41 import spec as dsv41

# DeepSeek-V4.1-Flash's layer structure (its config.json)
FLASH = SimpleNamespace(
    num_hidden_layers=40,
    compress_ratios=[0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0],
    kv_source_layer_ids=[2, 8, 14, 20],
    index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
    engram_layer_ids=[1, 14],
    **HF_CONFIG,
    model_type="deepseek_v41",
    architectures=["DeepseekV4ForCausalLM"],
)


def test_the_forward_covers_every_flash_layer():
    # the first layer, the Engram layers, the index sources and DSpark's target layers (37-39) too
    assert dsv41._covered_layers(FLASH) == list(range(40))


def test_other_layers_have_no_kernels():
    hashed = SimpleNamespace(**{**vars(FLASH), "num_hash_layers": 4})
    assert dsv41._covered_layers(hashed) == list(range(4, 40))  # hash-routed MoE
    ratio4 = SimpleNamespace(**{**vars(FLASH), "compress_ratios": [4] * 43})
    assert dsv41._covered_layers(ratio4) == []  # another compress ratio


def test_the_plugin_registers_both_specs():
    # what SGLang's load_plugins() runs, from the sglang.srt.plugins entry point
    sgl_amd_mono.register_specs()
    for arch, spec in (
        ("DeepseekV4ForCausalLM", dsv41.SPEC),
        ("DeepseekV4ForCausalLMDSpark", draft.SPEC),
    ):
        found, why = registry.find_spec(
            backend=sgl_amd_mono.BACKEND,
            architectures=[arch],
            isa="gfx950",
            model_type="deepseek_v41",
        )
        assert found is spec, why


def test_kv_records_are_bit_exact():
    # the normal path (a prefill, a batch past the largest width) reads the KV records K1 writes
    for spec in (dsv41.SPEC, draft.SPEC):
        assert spec.numerics.bound("k1.kv.max_abs") == 0.0


def _layer(i, **attn):
    attn = {
        "compressor": None,
        "indexer": None,
        "q_head_norm": False,
        "fuse_wqa_wkv": True,
        "n_local_heads": 16,
        "compress_ratio": 0 if i < 2 else 2 if i < 20 else 1,
        **{lin: SimpleNamespace() for lin in ("wqkv_a", "wq_b", "wo_a", "wo_b")},
        **attn,
    }
    experts = SimpleNamespace(w13_weight=SimpleNamespace(is_shuffled=True))
    return SimpleNamespace(
        hc_boundary_fused=True,
        engram=None,
        self_attn=SimpleNamespace(**attn),
        mlp=SimpleNamespace(is_nextn=False, is_hash=False, experts=experts),
    )


def test_model_reasons(monkeypatch):
    import sglang.srt.runtime_context as rc

    monkeypatch.setattr(rc, "get_parallel", lambda: SimpleNamespace(tp_size=4))
    layers = [_layer(i) for i in range(40)]
    model = SimpleNamespace(model=SimpleNamespace(layers=layers))
    seen = {
        ("shared expert fp8", i, p, k): None
        for i in range(40)
        for p in dsv41._SHARED
        for k in ("weight", "scale")
    }
    assert dsv41.SPEC.model_disable_reasons(model, FLASH, seen) == []
    # wo_b shuffled in place (layer 5), a compressor at ratio 0 (layer 1), no load hook (layer 7)
    layers[5] = _layer(5, wo_b=SimpleNamespace(aiter_bpreshuffled=True))
    layers[1] = _layer(1, compress_ratio=0, compressor=SimpleNamespace())
    seen = {k: v for k, v in seen.items() if k[1] != 7}
    reasons = dsv41.SPEC.model_disable_reasons(model, FLASH, seen)
    assert len(reasons) == 3, reasons
    assert reasons[0].startswith("layer 1: a compressor or indexer at compress ratio 0")
    assert reasons[1].startswith("layer 5: an FP8 linear method reordered")
    assert "(layers [7])" in reasons[2]
    # the forward runs every layer, so one without kernels refuses the model
    hashed = SimpleNamespace(**{**vars(FLASH), "num_hash_layers": 2})
    reasons = dsv41.SPEC.model_disable_reasons(model, hashed, seen)
    assert reasons[0].startswith("layers [0, 1]: no kernels"), reasons
    # K2i's indexers: the candidate blocks REINDEX layers score, SGLang's decode-row query path
    layers[1], layers[5] = _layer(1), _layer(5)
    seen |= {
        ("shared expert fp8", 7, p, k): None
        for p in dsv41._SHARED
        for k in ("weight", "scale")
    }
    rope = SimpleNamespace(dtype=torch.complex64)
    ix = SimpleNamespace(
        is_candidate_source=True,
        uses_candidates=False,
        weights_proj_hip_max_tokens=64,
        **CANDIDATES,
    )
    layers[20] = _layer(20, indexer=ix, freqs_cis=rope)
    assert dsv41.SPEC.model_disable_reasons(model, FLASH, seen) == []
    other_blocks = SimpleNamespace(**{**vars(ix), "candidate_topk_blocks": 1024})
    layers[20] = _layer(20, indexer=other_blocks, freqs_cis=rope)
    no_gemv = SimpleNamespace(**{**vars(ix), "weights_proj_hip_max_tokens": -1})
    layers[24] = _layer(24, indexer=no_gemv, freqs_cis=rope)
    reasons = dsv41.SPEC.model_disable_reasons(model, FLASH, seen)
    assert [r.split(":")[0] for r in reasons] == ["layer 20", "layer 24"], reasons


def _wide_server(monkeypatch, *, tp=4, missing=None):
    """SGLANG_AMD_MONO_ASM_WIDE=1 on a published TP ``tp`` decode server without speculation,
    decode graphs at 8, 64 and 128 requests; ``missing``: the tools not found."""
    import sglang.srt.runtime_context as rc
    from sglang.srt.model_executor.cuda_graph_config import Backend

    from sgl_amd_mono.deepseek_v41.asm.kernels import build

    decode = SimpleNamespace(backend=Backend.FULL, bs=[8, 64, 128])
    exec_ = SimpleNamespace(
        graph=SimpleNamespace(cuda_graph_config=SimpleNamespace(decode=decode))
    )
    spec = SimpleNamespace(
        speculative_algorithm=None, speculative_num_draft_tokens=None
    )
    ctx = SimpleNamespace(is_config_namespace_published=lambda name: True)
    monkeypatch.setattr(dsv41, "WIDE", True)
    monkeypatch.setattr(rc, "get_context", lambda: ctx)
    monkeypatch.setattr(rc, "get_exec", lambda: exec_)
    monkeypatch.setattr(rc, "get_spec", lambda: spec)
    monkeypatch.setattr(rc, "get_parallel", lambda: SimpleNamespace(tp_size=tp))
    monkeypatch.setattr(build, "toolchain_missing", lambda: missing)


def test_the_wide_path_takes_the_decode_graphs_above_48_rows(monkeypatch):
    _wide_server(monkeypatch)
    assert dsv41.SPEC.widths("gfx950") == (*range(1, 49), 64, 128)


def test_the_wide_path_stays_off_where_it_cannot_run(monkeypatch, caplog):
    # the monokernel keeps its widths; steps above 48 rows run SGLang's layers
    for tp, missing, why in ((2, None, "need TP4"), (4, "clang", "needs clang")):
        _wide_server(monkeypatch, tp=tp, missing=missing)
        caplog.clear()
        assert dsv41.SPEC.widths("gfx950") == tuple(range(1, 49))
        assert why in caplog.text


def test_the_wide_path_refuses_no_model(monkeypatch):
    _wide_server(monkeypatch, tp=2, missing="clang and lld")
    layers = [_layer(i, n_local_heads=32) for i in range(40)]
    model = SimpleNamespace(model=SimpleNamespace(layers=layers))
    seen = {
        ("shared expert fp8", i, p, k): None
        for i in range(40)
        for p in dsv41._SHARED
        for k in ("weight", "scale")
    }
    assert dsv41.SPEC.model_disable_reasons(model, FLASH, seen) == []


def test_a_step_above_48_rows_needs_the_asm_layers():
    rows = torch.empty(dsv41.MONO_MAX + 1, 1)
    with pytest.raises(RuntimeError, match="no asm decode layers"):
        dsv41._launch(
            runner=None,
            L=SimpleNamespace(i=3, swa=object()),
            plan=None,
            positions=None,
            forward_batch=None,
            pending_post=(None, rows, None, None),
            prev_pre=None,
        )


# the 51 captured verify batch sizes of a DSpark serving recipe
RECIPE_BS = [*range(1, 9), *range(10, 33, 2), *range(40, 65, 4), *range(72, 257, 8)]


def _wide_widths(
    monkeypatch, *, switches=((), 64), algorithm="DSPARK", tokens=6, graphs=True
):
    """``_wide_widths`` on a published TP4 server with the recipe's capture sizes.
    ``switches``: the values of SGLANG_DSPARK_VERIFY_WIDTHS and
    SGLANG_DSPARK_VERIFY_WIDTH_MAX_BS, or None for an SGLang without them."""
    import sglang.srt.runtime_context as rc
    from sglang.srt.environ import Envs
    from sglang.srt.model_executor.cuda_graph_config import Backend

    from sgl_amd_mono.deepseek_v41.asm.kernels import build

    monkeypatch.setattr(rc, "get_parallel", lambda: SimpleNamespace(tp_size=4))
    monkeypatch.setattr(build, "toolchain_missing", lambda: None)
    for name, value in zip(
        ("SGLANG_DSPARK_VERIFY_WIDTHS", "SGLANG_DSPARK_VERIFY_WIDTH_MAX_BS"),
        switches or (None, None),
    ):
        if switches is None:
            monkeypatch.delattr(Envs, name, raising=False)
        else:
            field = SimpleNamespace(get=lambda value=value: value)
            monkeypatch.setattr(Envs, name, field, raising=False)
    monkeypatch.setattr(dsv41, "WIDE", True)
    decode = SimpleNamespace(
        bs=RECIPE_BS, backend="graph" if graphs else Backend.DISABLED
    )
    monkeypatch.setattr(
        rc,
        "get_context",
        lambda: SimpleNamespace(is_config_namespace_published=lambda ns: True),
    )
    monkeypatch.setattr(
        rc,
        "get_spec",
        lambda: SimpleNamespace(
            speculative_algorithm=algorithm, speculative_num_draft_tokens=tokens
        ),
    )
    monkeypatch.setattr(
        rc,
        "get_exec",
        lambda: SimpleNamespace(
            graph=SimpleNamespace(cuda_graph_config=SimpleNamespace(decode=decode))
        ),
    )
    return dsv41._wide_widths()


def test_wide_widths_cover_each_verify_width(monkeypatch):
    full = _wide_widths(monkeypatch)
    assert full == (60, 72, 84, 96, 108, 120, 132, 144, 156, 168, 180, 192, 240)
    # an SGLang without the two switches keeps the verify rows
    assert _wide_widths(monkeypatch, switches=None) == full
    # SGLang's binding routes DSpark's 4-row verify steps up to the bs limit (64)
    on = _wide_widths(monkeypatch, switches=(("4",), 64))
    new = (56, 64, 80, 88, 104, 112, 128, 160, 176, 208, 224, 256)
    assert sorted(set(on) - set(full)) == list(new)
    assert set(full) <= set(on)
    limited = _wide_widths(monkeypatch, switches=(("4",), 16))
    assert sorted(set(limited) - set(full)) == [56, 64]
    # without graphs: every row of whole requests, the 4-row ones up to the bs limit
    eager = _wide_widths(monkeypatch, switches=(("4",), 64), graphs=False)
    assert eager == tuple(
        w for w in range(49, 257) if w % 6 == 0 or (w % 4 == 0 and w // 4 <= 64)
    )
    # the switch is DSpark's: a decode server's widths ignore it
    decode = _wide_widths(
        monkeypatch, switches=(("4",), 64), algorithm=None, tokens=None
    )
    assert decode == tuple(bs for bs in RECIPE_BS if bs > 48)


def test_pd_runs_on_a_mori_decode_server_only():
    def reasons(mode, backend="mori"):
        cfg = SimpleNamespace(
            disaggregation_mode=mode, disaggregation_transfer_backend=backend
        )
        return [
            r for r in dsv41._config_disable_reasons(cfg, FLASH) if "FlyDSL" not in r
        ]

    pd = registry.Feature.PD_DISAGGREGATION
    assert pd in dsv41.SPEC.features and pd in draft.SPEC.features
    assert reasons("null") == reasons(None) == []
    assert reasons("decode") == []
    assert reasons("prefill") == ["PD monokernels support the decode role only"]
    assert reasons("decode", "mooncake") == [
        "PD monokernels require the mori transfer backend"
    ]
