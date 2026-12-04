"""The asm decode kernels' code-object cache (``deepseek_v41/asm/kernels/build.py``) on CPU."""

from sgl_amd_mono.deepseek_v41.asm.kernels import build

# a stand-in clang / ld.lld: prints its version, else logs the call and copies its input to -o
TOOL = """#!/bin/sh
[ "$1" = --version ] && {{ echo "{version}"; exit 0; }}
echo "$0" >> "{log}"
while [ $# -gt 0 ]; do
  case "$1" in -o) out="$2"; shift ;; *.s|*.o) src="$1" ;; esac
  shift
done
cp "$src" "$out"
"""


def test_a_tool_upgrade_rebuilds_the_cached_kernels(tmp_path, monkeypatch):
    log = tmp_path / "calls"

    def install(where, version):
        tools = {
            "clang": tmp_path / where / "clang",
            "lld": tmp_path / where / "ld.lld",
        }
        for path in tools.values():
            path.parent.mkdir(exist_ok=True)
            path.write_text(TOOL.format(version=version, log=log))
            path.chmod(0o755)
        monkeypatch.setattr(build, "_tools", {k: str(v) for k, v in tools.items()})

    def calls():
        return len(log.read_text().splitlines()) if log.exists() else 0

    monkeypatch.setenv("SGLANG_AMD_MONO_ASM_CACHE", str(tmp_path / "cache"))
    install("a", "LLVM 20.0.0")
    assert build.build("s_endpgm", "k") == b"s_endpgm"
    assert calls() == 2  # assembled and linked
    build.build("s_endpgm", "k")
    install("b", "LLVM 20.0.0")  # the same tools elsewhere
    build.build("s_endpgm", "k")
    assert calls() == 2
    install("c", "LLVM 21.0.0")
    assert build.build("s_endpgm", "k") == b"s_endpgm"
    assert calls() == 4
