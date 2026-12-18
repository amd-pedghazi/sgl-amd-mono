"""The Qwen3.8-Flash-Next server the serving tests launch: one MI355X, TP1,
NEXTN with 3 draft steps (verify steps of 4 rows a request, 8 requests at the
largest width: 32 rows).

The default is the Quark MXFP4 checkpoint. Set QWEN38_FLASH_NEXT_FP8_MODEL_PATH
to run the same tests against the native FP8 checkpoint."""

import os

FP8_MODEL = os.environ.get("QWEN38_FLASH_NEXT_FP8_MODEL_PATH")
MODEL = FP8_MODEL or os.environ.get(
    "QWEN38_FLASH_NEXT_MODEL_PATH", "amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8"
)
ENV = {
    "SGLANG_USE_AITER": "1",
    "SGLANG_USE_AITER_UNIFIED_ATTN": "1",
    "AITER_FLYDSL_FORCE": "1",
    "SGLANG_MAMBA_SSM_DTYPE": "bfloat16",
    "SGLANG_USE_AITER_FP8_PER_TOKEN": "1",
}
# Without --enable-amd-monokernel, so a test can launch the normal path too.
ARGS = [
    "--tp",
    "1",
    "--attention-backend",
    "triton",
    "--speculative-algorithm",
    "NEXTN",
    "--speculative-num-steps",
    "3",
    "--speculative-eagle-topk",
    "1",
    "--speculative-num-draft-tokens",
    "4",
    "--cuda-graph-max-bs-decode",
    "8",
    "--max-running-requests",
    "16",
]
if FP8_MODEL:
    ARGS += ["--moe-runner-backend", "aiter", "--kv-cache-dtype", "bfloat16"]
