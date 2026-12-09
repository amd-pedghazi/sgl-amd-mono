# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vllm-project/vllm#65421 at 7ba343d8 (Apache-2.0):
# vllm/models/deepseek_v41/amd/asm/kernels/comb_ar.py (changed: import paths, the waits' deadline and fail-stop
# (asm/guard.py) instead of the 2^30-poll timeout, a guard kernarg)
# mypy: ignore-errors
# ruff: noqa: E501  (one asm instruction or template line per source line)
"""K2's MoE combine with all-reduce #2 folded in, in kernels/wob_ar.py's shape
: one launch from the weighted expert rows to the all-reduced
FFN output, replacing moe_combine(add) + the all-reduce (vLLM's custom AR at
M ≤ 128, ar2's fp8 above).

part = bf16(bf16(Σ_k y[t·6 + k]) + add[t]) (moe_combine's ops; picks with
ids < 0 read 0) is split into 4 flat quarters as in ar2 (n = M·160 granules of
16 B each); rank q owns quarter q. Grid ceil(n / 64) CTAs of 4 waves; wave w
of CTA c takes granule x = 64 c + lane of quarter w:
- every wave computes its granule of part; a non-owner wave (w ≠ R) pushes it
  to rank w's ``land`` slot R (wire "bf16": 16 B; "fp8": MXFP8 codes, 8 B,
  one E8M0 per lane quad = 32 elements, packed 16 per dword store) and flags
  hop 0, then waits for rank w's hop-1 flag and copies its ``land2`` slot w
  (bf16, or bf16(dequant)) to ``out``;
- the owner wave (w = R) keeps its granule, waits for the 3 hop-0 flags, sums
  the 4 partials in fp32 in rank order (its own exact), rounds (bf16 RNE, or
  MXFP8 of the sum and bf16(dequant) everywhere), pushes the result to the
  peers' land2 slot R, writes its own ``out`` granule and flags hop 1.
So "bf16" = bf16(((p0 + p1) + p2) + p3) (vLLM's custom all-reduce) and "fp8"
= moe_combine + ar2.source_fp8 bitwise (the same quarters and blocks).

Buffers (IPC, this rank's address space): land[d] / land2[d] as ar2's
([4 slots][QMAX], codes at 8·x, scales at SCALE_OFF + x / 4), flags[d]: [2
hops][4 sources][NC CTAs][4 waves] dwords, ctr [NC·4], err [NC·4]. Seq per
(CTA, wave) as in ar2 / wob_ar; every rank launches the same grids, so a
CTA's counters move together on every rank even though the grid follows M.
Each wait has the guard's deadline and fail-stop (asm/guard.py; kernarg guard).

Wire "i4f8" = the fp8 wire with symmetric INT4 codes on the reduce-scatter hop (8 nibbles =
one dword per lane granule, 4 B at 4·x) and one bf16 scale per lane quad (32 elements; amax
/ 7, RNE to bf16, codes = round(x / scale) in [-8, 7]) at SCALE_OFF + 2·(x / 4); the owner
sums its own exact granule and the 3 dequantised ones in fp32 in rank order, quantises the
sum once to fp8 for the all-gather hop and every rank writes bf16(dequant).
"""

from sgl_amd_mono.deepseek_v41.asm.guard import SITES, WaitGuard
from sgl_amd_mono.deepseek_v41.asm.kernels.ar2 import QMAX, SCALE_OFF
from sgl_amd_mono.deepseek_v41.asm.kernels.kmod import KArgs, kernel_source, rsrc

H, MAX_M = 5120, 256
NC = MAX_M * 160 // 64  # CTAs at M 256
NW = NC * 4
CTR_OFF = 2 * 4 * NW * 4
ERR_OFF = CTR_OFF + NW * 4
FLAG_BYTES = ERR_OFF + NW * 4

KA = KArgs(
    *[(f"land{d}", "ptr") for d in range(4)],
    *[(f"land2_{d}", "ptr") for d in range(4)],
    *[(f"flags{d}", "ptr") for d in range(4)],
    ("out", "ptr"),
    ("y", "ptr"),
    ("ids", "ptr"),
    ("add", "ptr"),
    ("m", "u32"),
    ("y_bytes", "u32"),
    ("ids_bytes", "u32"),
    ("add_bytes", "u32"),
    ("guard", "ptr"),
)


def grid(m: int) -> int:
    return -(-m * 160 // 64)


def source(
    R: int,
    wire: str = "bf16",
    name: str | None = None,
    stop: int = 99,
    y_bf16: bool = False,
    halt: bool = True,
):
    """Stop (debug): end after 0 the combine (own granule → out), 1 the pushes + hop-0 flags, 2 the owner's
    receive. y_bf16: y bf16 [M·6, 5120] (moe_down1 y_bf16), one dwordx4 per pick, widened to f32
    and summed in the same order (moe_combine's y_bf16). halt=False (tests only): a failed wait ends
    its wave instead of stopping the launch."""
    assert wire in ("bf16", "fp8", "i4f8") and 0 <= R < 4
    name = name or f"comb_ar_{wire}_r{R}" + ("_yb" if y_bf16 else "") + (
        f"_stop{stop}" if stop < 99 else ""
    ) + ("" if halt else "_nohalt")
    yb = 2 if y_bf16 else 4
    # i4f8: the reduce-scatter hop (3 of the 4 partials) in INT4, the all-gather hop (the
    # fp32 sum, quantised once) in fp8: rs_i4 / ag_f8 select the codec per hop; the landing buffers are separate
    rs_i4 = wire == "i4f8"
    ag_f8 = wire in ("fp8", "i4f8")
    f8 = wire == "fp8"
    peers = [d for d in range(4) if d != R]
    vA, vC, vS, vF = (
        2,
        3,
        4,
        5,
    )  # 16 x, 8 x, x / 4, 16 f (flat byte offset in part / out)
    vC4, vS2 = 6, 7  # INT4 hop: 4 x (codes), 2 (x / 4) (bf16 scale of the quad)
    I, Y, AD, B = 8, 16, 64, 68  # noqa: E741 ids 6, y 6 × 8, add 4, own granule (packed bf16) 4
    F, T = 72, 80  # 8 f32, temps 12
    L = 92  # received: 3 × 4
    SM = 104  # sum (8 f32)
    QC = 112  # codes 2 + scale 1 (+1)
    FV = 120  # flag offset, value, 3 poll offsets, 3 polled
    LAND, LAND2, FLAGS = 20, 28, 36  # SGPR pairs (+2 d)
    c = []
    A = c.append
    # free SGPRs (t0, now, words, gptr), polls s19; land 0..3 dead on a failure
    wg = WaitGuard(
        A, R, KA.off["guard"], polls=19, t0=92, now=94, words=84, gptr=4, table=LAND,
        vp=FV + 6, halt=halt,
    )  # fmt: skip

    def pair(base, d):
        return f"s[{base + 2 * d}:{base + 2 * d + 1}]"

    def nop(n):
        while n > 0:
            A(f"  s_nop {min(n, 8) - 1}")
            n -= 8

    def unpack(src, f):
        for k in range(4):
            A(f"  v_lshlrev_b32 v{f + 2 * k}, 16, v{src + k}")
            A(f"  v_and_b32 v{f + 2 * k + 1}, 0xffff0000, v{src + k}")

    def pack(f, dst):
        for k in range(4):
            A(f"  v_cvt_pk_bf16_f32 v{dst + k}, v{f + 2 * k}, v{f + 2 * k + 1}")

    def quant(f, codes, scale):
        """8 f32 v[f..] (clobbered) → codes v[codes:codes+2], E8M0 byte in v[scale]; amax over the lane quad
        (ar2.source_fp8's quant)."""
        a, e, mt = T + 8, T + 9, T + 10
        A(f"  v_max_f32 v{a}, |v{f}|, |v{f + 1}|")
        for i in range(2, 8):
            A(f"  v_max_f32 v{a}, v{a}, |v{f + i}|")
        nop(2)
        A(
            f"  v_max_f32_dpp v{a}, v{a}, v{a} quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
        )
        nop(2)
        A(
            f"  v_max_f32_dpp v{a}, v{a}, v{a} quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf"
        )
        A(f"  v_max_f32 v{a}, 0x00800000, v{a}")
        A(f"  v_frexp_exp_i32_f32 v{e}, v{a}")
        A(f"  v_frexp_mant_f32 v{mt}, v{a}")
        A(f"  v_cmp_lt_f32 vcc, 0x3f600000, v{mt}")
        A(f"  v_addc_co_u32 v{e}, vcc, -9, v{e}, vcc")
        A(f"  v_max_i32 v{e}, 0xffffff81, v{e}")
        A(f"  v_min_i32 v{e}, 0x7f, v{e}")
        A(f"  v_sub_u32 v{mt}, 0, v{e}")
        for i in range(8):
            A(f"  v_ldexp_f32 v{f + i}, v{f + i}, v{mt}")
        for h in range(2):
            A(f"  v_cvt_pk_fp8_f32 v{codes + h}, v{f + 4 * h}, v{f + 4 * h + 1}")
            A(
                f"  v_cvt_pk_fp8_f32 v{codes + h}, v{f + 4 * h + 2}, v{f + 4 * h + 3} op_sel:[0,0,1]"
            )
        A(f"  v_add_u32 v{scale}, 0x7f, v{e}")

    def dequant(codes, scale, f):
        sc = T + 11
        A(f"  v_lshlrev_b32 v{sc}, 23, v{scale}")
        for h in range(2):
            A(
                f"  v_cvt_scalef32_pk_f32_fp8 v[{f + 4 * h}:{f + 4 * h + 1}], v{codes + h}, v{sc}"
            )
            A(
                f"  v_cvt_scalef32_pk_f32_fp8 v[{f + 4 * h + 2}:{f + 4 * h + 3}], v{codes + h}, v{sc} op_sel:[1,0,0]"
            )

    def scale_store(sv, base_pair):
        """The wave's 16 quad scales (byte in v[sv] of lanes 4b) → 4 dwords from lanes 0..3 at SCALE_OFF + c·16
        (ar2's scale_store); exec ends as the valid mask s[8:9]."""
        a, t = T, T + 1
        A("  s_mov_b64 exec, -1")
        A(f"  v_lshlrev_b32 v{a}, 6, v1")
        for i in range(4):
            A(f"  ds_bpermute_b32 v{t + i}, v{a}, v{sv} offset:{16 * i}")
        A("  s_lshl_b32 s14, s2, 6")
        A(f"  v_mad_u32_u24 v{a}, 16, v1, s14")  # granule of lane 16 k
        A(f"  v_cmp_gt_u32 vcc, s7, v{a}")
        A("  s_and_b64 exec, vcc, 0xf")
        A("  s_waitcnt lgkmcnt(0)")
        A(f"  v_and_b32 v{t}, 0xff, v{t}")
        for i in range(1, 4):
            A(f"  v_and_b32 v{t + i}, 0xff, v{t + i}")
            A(f"  v_lshl_or_b32 v{t}, v{t + i}, {8 * i}, v{t}")
        A(f"  v_lshlrev_b32 v{a}, 2, v1")
        A(f"  v_add_u32 v{a}, v{vS}, v{a}")  # lanes 0..3: c·16 + 4 k
        A(f"  global_store_dword v{a}, v{t}, {base_pair} sc1")
        A("  s_mov_b64 exec, s[8:9]")

    def quant4(f, code, scale, sf):
        """8 f32 v[f..] (clobbered) → INT4 codes (8 nibbles) in v[code], the quad's bf16 scale (packed, lo = hi)
        in v[scale] and its f32 value in v[sf]; amax over the lane quad as quant()."""
        a, inv = T + 8, T + 9
        A(f"  v_max_f32 v{a}, |v{f}|, |v{f + 1}|")
        for i in range(2, 8):
            A(f"  v_max_f32 v{a}, v{a}, |v{f + i}|")
        nop(2)
        A(
            f"  v_max_f32_dpp v{a}, v{a}, v{a} quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
        )
        nop(2)
        A(
            f"  v_max_f32_dpp v{a}, v{a}, v{a} quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf"
        )
        A(f"  v_max_f32 v{a}, 0x00800000, v{a}")
        A(f"  v_mul_f32 v{sf}, 0x3e124925, v{a}")  # amax / 7
        A(f"  v_cvt_pk_bf16_f32 v{scale}, v{sf}, v{sf}")  # bf16 RNE scale
        A(f"  v_lshlrev_b32 v{sf}, 16, v{scale}")  # its f32 value
        A(f"  v_rcp_f32 v{inv}, v{sf}")
        A("  s_nop 0")
        for i in range(8):
            A(f"  v_mul_f32 v{f + i}, v{f + i}, v{inv}")
            A(f"  v_rndne_f32 v{f + i}, v{f + i}")
            A(f"  v_cvt_i32_f32 v{f + i}, v{f + i}")
            A(f"  v_med3_i32 v{f + i}, v{f + i}, -8, 7")
        A(f"  v_and_b32 v{code}, 15, v{f}")
        for i in range(1, 8):
            A(f"  v_and_b32 v{f + i}, 15, v{f + i}")
            A(f"  v_lshl_or_b32 v{code}, v{f + i}, {4 * i}, v{code}")

    def dequant4(code, sf, f):
        """INT4 codes v[code] + the f32 scale v[sf] → 8 f32 v[f..] (exact)."""
        for i in range(8):
            A(f"  v_bfe_i32 v{f + i}, v{code}, {4 * i}, 4")
            A(f"  v_cvt_f32_i32 v{f + i}, v{f + i}")
            A(f"  v_mul_f32 v{f + i}, v{f + i}, v{sf}")

    def scale_store4(sv, base_pair):
        """The wave's 16 quad bf16 scales (packed in v[sv] of lanes 4b) → 8 dwords from lanes 0..7 at
        SCALE_OFF-relative byte 32 c + 4 k (dword k = quads 2k, 2k + 1); exec ends as the valid mask s[8:9]."""
        a, t = T, T + 1
        A("  s_mov_b64 exec, -1")
        A(f"  v_lshlrev_b32 v{a}, 5, v1")  # lane 8 k, as a byte address
        A(f"  ds_bpermute_b32 v{t}, v{a}, v{sv}")
        A(f"  ds_bpermute_b32 v{t + 1}, v{a}, v{sv} offset:16")  # lane 8 k + 4
        A("  s_lshl_b32 s14, s2, 6")
        A(f"  v_mad_u32_u24 v{a}, 8, v1, s14")  # granule of lane 8 k
        A(f"  v_cmp_gt_u32 vcc, s7, v{a}")
        A("  s_and_b64 exec, vcc, 0xff")
        A("  s_waitcnt lgkmcnt(0)")
        A(f"  v_and_b32 v{t}, 0xffff, v{t}")
        A(f"  v_lshl_or_b32 v{t}, v{t + 1}, 16, v{t}")
        A("  s_lshl_b32 s14, s2, 5")  # 32 c
        A(f"  v_lshl_add_u32 v{a}, v1, 2, s14")  # lanes 0..7: 32 c + 4 k
        A(f"  global_store_dword v{a}, v{t}, {base_pair} sc1")
        A("  s_mov_b64 exec, s[8:9]")

    def poll(offs, tag):
        """Wait until the dwords at flags[R] + the SGPR offsets all equal seq (sc1 polls)."""
        A("  s_mov_b64 exec, 1")
        for k, so in enumerate(offs):
            A(f"  v_mov_b32 v{FV + 2 + k}, {so}")
        wg.start()
        A(f".Lw{tag}:")
        wg.check(tag, SITES[f"comb_ar.{tag}"])
        for k in range(len(offs)):
            A(f"  global_load_dword v{FV + 5 + k}, v{FV + 2 + k}, {pair(FLAGS, R)} sc1")
        A("  s_waitcnt vmcnt(0)")
        for k in range(len(offs)):
            A(f"  v_readfirstlane_b32 s{88 + k}, v{FV + 5 + k}")
        for k in range(len(offs)):
            A(f"  s_cmp_eq_u32 s{88 + k}, s13")
            A(f"  s_cbranch_scc0 .Lw{tag}")
        A("  s_mov_b64 exec, s[8:9]")

    def flag_to(d_pair, off_sgpr):
        A("  s_mov_b64 exec, 1")
        A(f"  v_mov_b32 v{FV}, {off_sgpr}")
        A(f"  v_mov_b32 v{FV + 1}, s13")
        A(f"  global_store_dword v{FV}, v{FV + 1}, {d_pair} sc0 sc1")
        A("  s_mov_b64 exec, s[8:9]")

    # ---- prologue
    A("  s_load_dwordx16 s[20:35], s[0:1], 0")  # land 0..3, land2 0..3
    A("  s_load_dwordx8 s[36:43], s[0:1], 64")  # flags 0..3
    A(f"  s_load_dwordx8 s[44:51], s[0:1], {KA.off['out']:#x}")  # out y ids add
    A(
        f"  s_load_dwordx4 s[52:55], s[0:1], {KA.off['m']:#x}"
    )  # m, y_bytes, ids_bytes, add_bytes
    A("  v_readfirstlane_b32 s74, v0")
    A("  s_lshr_b32 s74, s74, 6")  # wave = quarter
    A("  v_and_b32 v1, 63, v0")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_mul_i32 s7, s52, 160")  # n
    A("  s_lshl_b32 s14, s2, 6")
    A(f"  v_add_u32 v{vA}, s14, v1")  # x
    A(f"  v_cmp_gt_u32 s[8:9], s7, v{vA}")  # valid lanes
    A("  s_mul_i32 s15, s7, s74")
    A(f"  v_add_u32 v{vF}, s15, v{vA}")  # flat granule f
    A(f"  v_lshlrev_b32 v{vC}, 3, v{vA}")
    A(f"  v_lshrrev_b32 v{vS}, 2, v{vA}")
    if rs_i4:
        A(f"  v_lshlrev_b32 v{vC4}, 2, v{vA}")
        A(f"  v_lshlrev_b32 v{vS2}, 1, v{vS}")
    A(f"  v_lshlrev_b32 v{vA}, 4, v{vA}")
    A("  s_lshl_b32 s16, s2, 2")
    A("  s_add_u32 s16, s16, s74")
    A("  s_lshl_b32 s16, s16, 2")  # (c·4 + w)·4
    A(f"  s_add_u32 s17, s16, {CTR_OFF}")
    A(f"  s_load_dword s13, {pair(FLAGS, R)}, s17")
    for line in (
        rsrc(56, 46, nbytes_sgpr=53)
        + rsrc(60, 48, nbytes_sgpr=54)
        + rsrc(64, 50, nbytes_sgpr=55)
    ):
        A(line)
    A("  s_mov_b32 s68, 0xcccccccd")
    A("  s_mov_b64 exec, s[8:9]")

    # ---- this wave's granule of part (moe_combine's ops)
    A(f"  v_lshrrev_b32 v{T}, 7, v{vF}")
    A(f"  v_mul_hi_u32 v{T}, v{T}, s68")
    A(f"  v_lshrrev_b32 v{T}, 2, v{T}")  # token = f / 640
    A(f"  v_mul_u32_u24 v{T + 1}, {H // 8}, v{T}")
    A(f"  v_sub_u32 v{T + 1}, v{vF}, v{T + 1}")  # chunk
    A(f"  v_mul_u32_u24 v{T + 2}, 24, v{T}")
    for k in range(6):
        A(f"  buffer_load_dword v{I + k}, v{T + 2}, s[60:63], 0 offen offset:{4 * k}")
    A(f"  v_mul_u32_u24 v{T + 3}, {H * 2}, v{T}")
    A(f"  v_lshl_add_u32 v{T + 3}, v{T + 1}, 4, v{T + 3}")
    A(f"  buffer_load_dwordx4 v[{AD}:{AD + 3}], v{T + 3}, s[64:67], 0 offen")
    A(f"  v_mul_u32_u24 v{T + 2}, {6 * H * yb}, v{T}")
    A(f"  v_lshl_add_u32 v{T + 2}, v{T + 1}, {4 if y_bf16 else 5}, v{T + 2}")
    A(f"  v_mov_b32 v{T + 10}, 0x7fff0000")
    A(f"  v_lshlrev_b32 v{vF}, 4, v{vF}")  # flat byte offset (out)
    A("  s_waitcnt vmcnt(1)")  # the ids (add may still be in flight)
    for k in range(6):
        A(f"  v_add_u32 v{T + 3 + k}, {k * H * yb}, v{T + 2}")
        A(f"  v_cmp_le_i32 vcc, 0, v{I + k}")
        A(f"  v_cndmask_b32 v{T + 3 + k}, v{T + 10}, v{T + 3 + k}, vcc")
    for k in range(6):
        if y_bf16:
            A(
                f"  buffer_load_dwordx4 v[{Y + 8 * k + 4}:{Y + 8 * k + 7}], v{T + 3 + k}, s[56:59], 0 offen"
            )
        else:
            A(
                f"  buffer_load_dwordx4 v[{Y + 8 * k}:{Y + 8 * k + 3}], v{T + 3 + k}, s[56:59], 0 offen"
            )
            A(
                f"  buffer_load_dwordx4 v[{Y + 8 * k + 4}:{Y + 8 * k + 7}], v{T + 3 + k}, s[56:59], 0 offen offset:16"
            )
    A("  s_waitcnt vmcnt(0)")
    if y_bf16:
        for k in range(6):
            unpack(Y + 8 * k + 4, Y + 8 * k)
    for k in range(1, 6):
        for i in range(8):
            A(f"  v_add_f32 v{Y + i}, v{Y + i}, v{Y + 8 * k + i}")
    for w in range(4):
        A(f"  v_cvt_pk_bf16_f32 v{B + w}, v{Y + 2 * w}, v{Y + 2 * w + 1}")
        A(f"  v_lshlrev_b32 v{T}, 16, v{B + w}")
        A(f"  v_and_b32 v{T + 1}, 0xffff0000, v{B + w}")
        A(f"  v_lshlrev_b32 v{T + 2}, 16, v{AD + w}")
        A(f"  v_and_b32 v{T + 3}, 0xffff0000, v{AD + w}")
        A(f"  v_add_f32 v{T}, v{T}, v{T + 2}")
        A(f"  v_add_f32 v{T + 1}, v{T + 1}, v{T + 3}")
        A(f"  v_cvt_pk_bf16_f32 v{B + w}, v{T}, v{T + 1}")
    A("  s_waitcnt lgkmcnt(0)")
    A("  s_add_u32 s13, s13, 1")  # this launch's seq
    if stop == 0:
        A(f"  global_store_dwordx4 v{vF}, v[{B}:{B + 3}], s[44:45]")
        A("  s_branch .Lbump")
    A(f"  s_cmp_eq_u32 s74, {R}")
    A("  s_cbranch_scc1 .Lowner")

    # ---- non-owner wave w: push to land[w] slot R, hop-0 flag, wait for hop 1, land2[R] slot w → out
    A(f"  s_mov_b64 s[70:71], {pair(LAND, 0)}")  # land[w], flags[w]
    A(f"  s_mov_b64 s[72:73], {pair(FLAGS, 0)}")
    for d in (1, 2, 3):
        A(f"  s_cmp_eq_u32 s74, {d}")
        A(f"  s_cselect_b64 s[70:71], {pair(LAND, d)}, s[70:71]")
        A(f"  s_cselect_b64 s[72:73], {pair(FLAGS, d)}, s[72:73]")
    A(f"  s_add_u32 s70, s70, {R * QMAX}")
    A("  s_addc_u32 s71, s71, 0")
    if rs_i4:
        unpack(B, F)
        quant4(F, QC, QC + 1, QC + 2)
        A(f"  global_store_dword v{vC4}, v{QC}, s[70:71] sc1")
        A(f"  s_add_u32 s70, s70, {SCALE_OFF}")
        A("  s_addc_u32 s71, s71, 0")
        scale_store4(QC + 1, "s[70:71]")
    elif not f8:
        A(f"  global_store_dwordx4 v{vA}, v[{B}:{B + 3}], s[70:71] sc1")
    else:
        unpack(B, F)
        quant(F, QC, QC + 2)
        A(f"  global_store_dwordx2 v{vC}, v[{QC}:{QC + 1}], s[70:71] sc1")
        A(f"  s_add_u32 s70, s70, {SCALE_OFF}")
        A("  s_addc_u32 s71, s71, 0")
        scale_store(QC + 2, "s[70:71]")
    A("  s_waitcnt vmcnt(0)")
    A(f"  s_add_u32 s17, s16, {(0 * 4 + R) * NW * 4}")
    flag_to("s[72:73]", "s17")
    if stop <= 2:
        A("  s_branch .Lbump")
    A(f"  s_mul_i32 s18, s74, {NW * 4}")  # hop 1, source w
    A(f"  s_add_u32 s18, s18, {4 * NW * 4}")
    A("  s_add_u32 s18, s18, s16")
    poll(["s18"], "ag")
    A(f"  s_mul_i32 s17, s74, {QMAX}")  # land2[R] slot w
    A(f"  s_add_u32 s70, s{LAND2 + 2 * R}, s17")
    A(f"  s_addc_u32 s71, s{LAND2 + 2 * R + 1}, 0")
    if not ag_f8:
        A(f"  global_load_dwordx4 v[{L}:{L + 3}], v{vA}, s[70:71] sc1")
    else:
        A(f"  global_load_dwordx2 v[{L}:{L + 1}], v{vC}, s[70:71] sc1")
        A(f"  s_add_u32 s70, s70, {SCALE_OFF}")
        A("  s_addc_u32 s71, s71, 0")
        A(f"  global_load_ubyte v{L + 2}, v{vS}, s[70:71] sc1")
    A("  s_waitcnt vmcnt(0)")
    if ag_f8:
        dequant(L, L + 2, F)
        pack(F, L)
    A(f"  global_store_dwordx4 v{vF}, v[{L}:{L + 3}], s[44:45]")
    A("  s_branch .Lbump")

    # ---- owner wave R
    A(".Lowner:")
    for k, s_ in enumerate(peers):
        A(f"  s_add_u32 s{80 + k}, s16, {(0 * 4 + s_) * NW * 4}")
    if stop == 1:
        A("  s_branch .Lbump")
    poll([f"s{80 + k}" for k in range(3)], "rs")
    for k, s_ in enumerate(peers):  # land[R] slot s
        A(f"  s_add_u32 s70, s{LAND + 2 * R}, {s_ * QMAX}")
        A(f"  s_addc_u32 s71, s{LAND + 2 * R + 1}, 0")
        r = L + 4 * k
        if rs_i4:
            A(f"  global_load_dword v{r}, v{vC4}, s[70:71] sc1")
            A(f"  s_add_u32 s70, s70, {SCALE_OFF}")
            A("  s_addc_u32 s71, s71, 0")
            A(f"  global_load_ushort v{r + 1}, v{vS2}, s[70:71] sc1")
        elif not f8:
            A(f"  global_load_dwordx4 v[{r}:{r + 3}], v{vA}, s[70:71] sc1")
        else:
            A(f"  global_load_dwordx2 v[{r}:{r + 1}], v{vC}, s[70:71] sc1")
            A(f"  s_add_u32 s70, s70, {SCALE_OFF}")
            A("  s_addc_u32 s71, s71, 0")
            A(f"  global_load_ubyte v{r + 2}, v{vS}, s[70:71] sc1")
    A("  s_waitcnt vmcnt(0)")
    if stop == 2:
        A("  s_branch .Lbump")
    for r in range(4):
        dst = SM if r == 0 else F
        if r == R:
            unpack(B, dst)
        elif rs_i4:
            src = L + 4 * peers.index(r)
            A(f"  v_lshlrev_b32 v{src + 2}, 16, v{src + 1}")
            dequant4(src, src + 2, dst)
        elif f8:
            dequant(L + 4 * peers.index(r), L + 4 * peers.index(r) + 2, dst)
        else:
            unpack(L + 4 * peers.index(r), dst)
        if r:
            for e in range(8):
                A(f"  v_add_f32 v{SM + e}, v{SM + e}, v{F + e}")
    if ag_f8:
        quant(SM, QC, QC + 2)
        dequant(QC, QC + 2, F)
        pack(F, B)
    else:
        pack(SM, B)
    for d in peers:  # land2[d] slot R
        A(f"  s_add_u32 s70, s{LAND2 + 2 * d}, {R * QMAX}")
        A(f"  s_addc_u32 s71, s{LAND2 + 2 * d + 1}, 0")
        if not ag_f8:
            A(f"  global_store_dwordx4 v{vA}, v[{B}:{B + 3}], s[70:71] sc1")
        else:
            A(f"  global_store_dwordx2 v{vC}, v[{QC}:{QC + 1}], s[70:71] sc1")
    if ag_f8:
        for d in peers:
            A(f"  s_add_u32 s70, s{LAND2 + 2 * d}, {R * QMAX + SCALE_OFF}")
            A(f"  s_addc_u32 s71, s{LAND2 + 2 * d + 1}, 0")
            scale_store(QC + 2, "s[70:71]")
    A(f"  global_store_dwordx4 v{vF}, v[{B}:{B + 3}], s[44:45]")
    A("  s_waitcnt vmcnt(0)")
    A(f"  s_add_u32 s17, s16, {(1 * 4 + R) * NW * 4}")
    for d in peers:
        flag_to(pair(FLAGS, d), "s17")
    A("  s_branch .Lbump")

    A(".Lbump:")
    A("  s_mov_b64 exec, 1")
    A(f"  s_add_u32 s17, s16, {CTR_OFF}")
    A(f"  v_mov_b32 v{FV}, s17")
    A(f"  v_mov_b32 v{FV + 1}, s13")
    A(f"  global_store_dword v{FV}, v{FV + 1}, {pair(FLAGS, R)}")
    A("  s_endpgm")
    # a wait past its deadline: the err word (this launch's seq), then the guard's stop
    wg.tails(
        [
            f"  s_add_u32 s17, s16, {ERR_OFF}",
            f"  v_mov_b32 v{FV}, s17",
            f"  v_mov_b32 v{FV + 1}, s13",
            f"  global_store_dword v{FV}, v{FV + 1}, {pair(FLAGS, R)} sc1",
        ]
    )
    src = kernel_source(name, c, KA, lds=0, vgprs=FV + 8, agprs=0, sgprs=96, block=256)
    return dict(name=name, src=src, ka=KA)
