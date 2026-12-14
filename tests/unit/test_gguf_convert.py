"""quantize.gguf_convert: tool lookup, validation, argv (subprocess patched, no llama.cpp)."""

from __future__ import annotations

import sys

import pytest

from quantize import gguf_convert as gc


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("LLAMA_CPP_DIR", raising=False)
    monkeypatch.delenv("LLAMA_CONVERT_PYTHON", raising=False)


def test_missing_script_names_llama_cpp_dir():
    with pytest.raises(FileNotFoundError, match="LLAMA_CPP_DIR"):
        gc._convert_script()


def test_script_comes_from_llama_cpp_dir(monkeypatch, tmp_path):
    (tmp_path / "convert_hf_to_gguf.py").write_text("")
    monkeypatch.setenv("LLAMA_CPP_DIR", str(tmp_path))
    assert gc._convert_script() == str(tmp_path / "convert_hf_to_gguf.py")


def test_llama_cpp_dir_dir_without_the_script_still_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("LLAMA_CPP_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match=str(tmp_path)):
        gc._convert_script()


def test_tool_prefers_llama_cpp_dir_then_path(monkeypatch, tmp_path):
    assert gc._tool("llama-quantize") == "llama-quantize"
    (tmp_path / "llama-quantize").write_text("")
    monkeypatch.setenv("LLAMA_CPP_DIR", str(tmp_path))
    assert gc._tool("llama-quantize") == str(tmp_path / "llama-quantize")
    assert gc._tool("llama-cli") == "llama-cli"  # not in the dir: falls back to PATH


def test_convert_python_defaults_to_the_current_interpreter(monkeypatch):
    assert gc._convert_python() == sys.executable
    monkeypatch.setenv("LLAMA_CONVERT_PYTHON", "/x/venv/bin/python")
    assert gc._convert_python() == "/x/venv/bin/python"


def test_unknown_type_is_rejected_before_any_subprocess(monkeypatch):
    monkeypatch.setattr(gc.subprocess, "run", lambda *a, **k: pytest.fail("must not run"))
    with pytest.raises(ValueError, match="Q9"):
        gc.quantize_gguf("f16", "out", "Q9")
    with pytest.raises(ValueError, match="Q9"):
        gc.build("hf", "out", "Q9", f16_path="f16")


def test_help_no_longer_says_the_script_is_found_on_path(capsys):
    with pytest.raises(SystemExit):
        gc.main(["--help"])
    assert "must be on PATH" not in capsys.readouterr().out
