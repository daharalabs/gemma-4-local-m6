"""quantize.awq_export with fake awq/transformers modules (CI has neither, and no GPU)."""

from __future__ import annotations

import sys
import types

import pytest

from quantize import awq_export


@pytest.fixture
def fakes(monkeypatch):
    log: list[tuple] = []

    class Model:
        def quantize(self, tokenizer, quant_config):
            log.append(("quantize", tokenizer, quant_config))

        def save_quantized(self, path):
            log.append(("save_quantized", path))

    class AutoAWQForCausalLM:
        @staticmethod
        def from_pretrained(path, **kw):
            log.append(("from_pretrained", path, kw))
            return Model()

    class Tok:
        def save_pretrained(self, path):
            log.append(("tok_save", path, self))

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(path, **kw):
            tok = Tok()
            log.append(("tok_from_pretrained", path, kw, tok))
            return tok

    awq = types.ModuleType("awq")
    awq.AutoAWQForCausalLM = AutoAWQForCausalLM
    tf = types.ModuleType("transformers")
    tf.AutoTokenizer = AutoTokenizer
    monkeypatch.setitem(sys.modules, "awq", awq)
    monkeypatch.setitem(sys.modules, "transformers", tf)
    return log


def test_export_quantizes_4bit_awq_and_saves_model_and_tokenizer(fakes):
    assert awq_export.export("hf", "out", group_size=64) == "out"
    kinds = [e[0] for e in fakes]
    assert kinds == [
        "from_pretrained", "tok_from_pretrained", "quantize", "save_quantized", "tok_save",
    ]
    assert fakes[0][2] == {"device_map": "auto"}
    assert fakes[1][2] == {"trust_remote_code": True}
    assert fakes[2][2] == {"zero_point": True, "q_group_size": 64, "w_bit": 4, "version": "GEMM"}
    assert fakes[3][1] == "out" and fakes[4][1] == "out"


def test_cli_default_group_size_is_128(fakes):
    assert awq_export.main(["--hf-path", "hf", "--out", "o"]) == 0
    assert fakes[2][2]["q_group_size"] == 128


def test_the_loaded_tokenizer_is_the_one_quantized_and_saved(fakes):
    awq_export.export("hf", "out")
    assert fakes[2][1] is fakes[1][3]  # quantize() gets the tokenizer from_pretrained returned
    assert fakes[4][2] is fakes[1][3]  # and that same object is saved


def test_default_group_size_is_128(fakes):
    awq_export.export("hf", "out")
    assert fakes[2][2]["q_group_size"] == 128


def test_cli(fakes, capsys):
    assert awq_export.main(["--hf-path", "hf", "--group-size", "32", "--out", "o"]) == 0
    assert fakes[2][2]["q_group_size"] == 32
    assert "AWQ 4-bit checkpoint written to o" in capsys.readouterr().out


def test_module_imports_without_the_dependencies(monkeypatch):
    for name in ("awq", "transformers"):
        monkeypatch.setitem(sys.modules, name, None)
    import importlib

    importlib.reload(awq_export)  # import must not need awq; only export() does
    with pytest.raises(ImportError):
        awq_export.export("hf", "out")
