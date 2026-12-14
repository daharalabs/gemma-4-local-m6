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
    state = {"fail": None, "write_before_fail": True}

    def run(cmd, check=False, **kw):
        assert check is True
        calls.append(list(cmd))
        out = Path(cmd[cmd.index("--outfile") + 1] if "--outfile" in cmd else cmd[2])
        assert not out.exists(), "a stale partial must be cleared before the tool runs"
        if state["fail"]:
            if state["write_before_fail"]:
                out.write_bytes(b"half")  # a partial write
            raise state["fail"]
        out.write_bytes(b"gguf")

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
    tools.state["fail"] = subprocess.CalledProcessError(1, "convert")
    with pytest.raises(subprocess.CalledProcessError):
        gc.to_f16_gguf("hf", str(out))
    assert not out.exists()
    assert not Path(str(out) + ".partial").exists()  # the half-written file is removed


def test_ctrl_c_also_removes_the_partial_and_propagates(tools, tmp_path):
    out = tmp_path / "E4B-F16.gguf"
    tools.state["fail"] = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        gc.to_f16_gguf("hf", str(out))
    assert not out.exists() and not Path(str(out) + ".partial").exists()


def test_a_tool_that_dies_before_writing_anything_does_not_mask_its_error(tools, tmp_path):
    tools.state["fail"] = subprocess.CalledProcessError(1, "convert")
    tools.state["write_before_fail"] = False  # e.g. it died on `import torch`
    with pytest.raises(subprocess.CalledProcessError):
        gc.to_f16_gguf("hf", str(tmp_path / "E4B-F16.gguf"))


def test_a_failed_rebuild_keeps_the_earlier_finished_file(tools, tmp_path):
    out = tmp_path / "E4B-F16.gguf"
    out.write_bytes(b"old finished")
    tools.state["fail"] = subprocess.CalledProcessError(1, "convert")
    with pytest.raises(subprocess.CalledProcessError):
        gc.to_f16_gguf("hf", str(out))
    assert out.read_bytes() == b"old finished"


def test_stale_partial_is_replaced(tools, tmp_path):
    out = tmp_path / "E4B-F16.gguf"
    Path(str(out) + ".partial").write_bytes(b"stale")
    gc.to_f16_gguf("hf", str(out))  # the fake run() asserts the stale partial is gone
    assert out.read_bytes() == b"gguf"


def test_quantize_argv(tools, tmp_path):
    f16 = tmp_path / "E4B-F16.gguf"
    f16.write_bytes(b"x" * 10)
    out = tmp_path / "E4B-Q8_0.gguf"
    assert gc.build("hf", str(out), "Q8_0", f16_path=str(f16)) == str(out)
    assert tools.calls == [
        [str(tools.home / "llama-quantize"), str(f16), str(out) + ".partial", "Q8_0"]
    ]
    assert out.read_bytes() == b"gguf" and not Path(str(out) + ".partial").exists()


def test_quantize_creates_the_output_directory_and_is_atomic_on_failure(tools, tmp_path):
    f16 = tmp_path / "E4B-F16.gguf"
    f16.write_bytes(b"x")
    out = tmp_path / "new" / "dir" / "E4B-Q4_K_M.gguf"
    tools.state["fail"] = subprocess.CalledProcessError(1, "quantize")
    with pytest.raises(subprocess.CalledProcessError):
        gc.quantize_gguf(str(f16), str(out), "Q4_K_M")
    assert out.parent.is_dir() and not out.exists()
    assert not Path(str(out) + ".partial").exists()


def test_f16_build_runs_only_the_convert_step(tools, tmp_path):
    gc.build("hf", str(tmp_path / "E4B-F16.gguf"), "F16")
    assert len(tools.calls) == 1 and "--outtype" in tools.calls[0]


@pytest.mark.parametrize("make", ["missing", "empty", "directory"])
def test_quantized_types_need_a_finished_f16(tools, tmp_path, make):
    f16 = tmp_path / "E4B-F16.gguf"
    if make == "empty":
        f16.write_bytes(b"")
    if make == "directory":
        f16.mkdir()
    with pytest.raises(ValueError, match="finished F16"):
        gc.build("hf", str(tmp_path / "E4B-Q4_K_M.gguf"), "Q4_K_M", f16_path=str(f16))
    with pytest.raises(ValueError, match="finished F16"):
        gc.build("hf", str(tmp_path / "E4B-Q4_K_M.gguf"), "Q4_K_M")  # no f16_path at all
    assert tools.calls == []


def test_failed_quantize_propagates(tools, tmp_path):
    f16 = tmp_path / "E4B-F16.gguf"
    f16.write_bytes(b"x")
    tools.state["fail"] = subprocess.CalledProcessError(1, "quantize")
    with pytest.raises(subprocess.CalledProcessError):
        gc.quantize_gguf(str(f16), str(tmp_path / "o.gguf"), "Q4_K_M")


def test_cli_errors_cleanly_without_the_inputs_a_type_needs(tools, tmp_path, capsys):
    with pytest.raises(SystemExit) as err:
        gc.main(["--type", "Q4_K_M", "--out", str(tmp_path / "o.gguf")])
    assert err.value.code == 2 and "--f16-path" in capsys.readouterr().err
    with pytest.raises(SystemExit) as err:
        gc.main(["--type", "F16", "--out", str(tmp_path / "o.gguf")])
    assert err.value.code == 2 and "--hf-path" in capsys.readouterr().err
    assert tools.calls == []


def test_cli_builds_f16_and_a_quantized_type(tools, tmp_path, capsys):
    f16 = tmp_path / "E4B-F16.gguf"
    assert gc.main(["--hf-path", "hf", "--type", "F16", "--out", str(f16)]) == 0
    q = tmp_path / "E4B-Q4_K_M.gguf"
    assert gc.main(["--type", "Q4_K_M", "--out", str(q), "--f16-path", str(f16)]) == 0
    assert "Q4_K_M written" in capsys.readouterr().out
