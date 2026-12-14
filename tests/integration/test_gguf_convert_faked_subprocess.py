"""quantize.gguf_convert with a faked subprocess (CI has no llama.cpp, no torch)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from quantize import gguf_convert as gc

pytestmark = pytest.mark.integration


@pytest.fixture
def tools(monkeypatch, tmp_path):
    """A llama.cpp dir with the script, a fake converter interpreter, and a recording run()."""
    home = tmp_path / "llama.cpp"
    home.mkdir()
    (home / "convert_hf_to_gguf.py").write_text("")
    (home / "llama-quantize").write_text("")
    monkeypatch.setenv("LLAMA_CPP_DIR", str(home))
    monkeypatch.setenv("LLAMA_CONVERT_PYTHON", "/venv/bin/python")
    calls: list[list[str]] = []
    state = {"fail": None}

    def run(cmd, check=False, **kw):
        assert check is True
        calls.append(list(cmd))
        if state["fail"]:
            if "--outfile" in cmd:
                Path(cmd[cmd.index("--outfile") + 1]).write_bytes(b"half")  # a partial write
            raise subprocess.CalledProcessError(1, cmd)
        out = cmd[cmd.index("--outfile") + 1] if "--outfile" in cmd else cmd[2]
        Path(out).write_bytes(b"gguf")

    monkeypatch.setattr(gc.subprocess, "run", run)
    return type("T", (), {"home": home, "calls": calls, "state": state})


def test_f16_argv_and_atomic_rename(tools, tmp_path):
    out = tmp_path / "build" / "E4B-F16.gguf"
    assert gc.to_f16_gguf("hf", str(out)) == str(out)
    assert tools.calls == [
        ["/venv/bin/python", str(tools.home / "convert_hf_to_gguf.py"), "hf",
         "--outfile", str(out) + ".partial", "--outtype", "f16"]
    ]
    assert out.read_bytes() == b"gguf"
    assert not Path(str(out) + ".partial").exists()


def test_failed_convert_leaves_no_finished_file(tools, tmp_path):
    out = tmp_path / "E4B-F16.gguf"
    tools.state["fail"] = True
    with pytest.raises(subprocess.CalledProcessError):
        gc.to_f16_gguf("hf", str(out))
    assert not out.exists()
    assert not Path(str(out) + ".partial").exists()  # the half-written file is removed


def test_stale_partial_is_replaced(tools, tmp_path):
    out = tmp_path / "E4B-F16.gguf"
    Path(str(out) + ".partial").write_bytes(b"stale")
    gc.to_f16_gguf("hf", str(out))
    assert out.read_bytes() == b"gguf"


def test_quantize_argv(tools, tmp_path):
    f16 = tmp_path / "E4B-F16.gguf"
    f16.write_bytes(b"x" * 10)
    out = tmp_path / "E4B-Q8_0.gguf"
    assert gc.build("hf", str(out), "Q8_0", f16_path=str(f16)) == str(out)
    assert tools.calls == [[str(tools.home / "llama-quantize"), str(f16), str(out), "Q8_0"]]


def test_f16_build_runs_only_the_convert_step(tools, tmp_path):
    gc.build("hf", str(tmp_path / "E4B-F16.gguf"), "F16")
    assert len(tools.calls) == 1 and "--outtype" in tools.calls[0]


@pytest.mark.parametrize("make", ["missing", "empty"])
def test_quantized_types_need_a_finished_f16(tools, tmp_path, make):
    f16 = tmp_path / "E4B-F16.gguf"
    if make == "empty":
        f16.write_bytes(b"")
    with pytest.raises(ValueError, match="F16"):
        gc.build("hf", str(tmp_path / "E4B-Q4_K_M.gguf"), "Q4_K_M", f16_path=str(f16))
    with pytest.raises(ValueError, match="F16"):
        gc.build("hf", str(tmp_path / "E4B-Q4_K_M.gguf"), "Q4_K_M")  # no f16_path at all
    assert tools.calls == []


def test_failed_quantize_propagates(tools, tmp_path):
    f16 = tmp_path / "E4B-F16.gguf"
    f16.write_bytes(b"x")
    tools.state["fail"] = True
    with pytest.raises(subprocess.CalledProcessError):
        gc.quantize_gguf(str(f16), str(tmp_path / "o.gguf"), "Q4_K_M")


def test_cli_builds_f16_and_a_quantized_type(tools, tmp_path, capsys):
    f16 = tmp_path / "E4B-F16.gguf"
    assert gc.main(["--hf-path", "hf", "--type", "F16", "--out", str(f16)]) == 0
    q = tmp_path / "E4B-Q4_K_M.gguf"
    assert gc.main(
        ["--hf-path", "hf", "--type", "Q4_K_M", "--out", str(q), "--f16-path", str(f16)]
    ) == 0
    assert "Q4_K_M written" in capsys.readouterr().out
