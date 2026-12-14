"""quantize.gptq_export with fake gptqmodel/datasets modules (CI has neither, and no GPU)."""

from __future__ import annotations

import sys
import types

import pytest

from quantize import gptq_export


@pytest.fixture
def fakes(monkeypatch):
    log: list[tuple] = []

    class QuantizeConfig:
        def __init__(self, bits, group_size):
            self.bits, self.group_size = bits, group_size

    class Model:
        def quantize(self, texts):
            log.append(("quantize", list(texts)))

        def save(self, path):
            log.append(("save", path))

    class GPTQModel:
        @staticmethod
        def load(path, cfg):
            log.append(("load", path, cfg.bits, cfg.group_size))
            return Model()

    mod = types.ModuleType("gptqmodel")
    mod.GPTQModel, mod.QuantizeConfig = GPTQModel, QuantizeConfig
    monkeypatch.setitem(sys.modules, "gptqmodel", mod)

    rows = {"data": []}
    ds = types.ModuleType("datasets")

    def load_dataset(*args, **kwargs):
        log.append(("load_dataset", args, kwargs))
        return iter(rows["data"])

    ds.load_dataset = load_dataset
    monkeypatch.setitem(sys.modules, "datasets", ds)
    return types.SimpleNamespace(log=log, rows=rows)


def _long(n=300, ch="a"):
    return {"text": ch * n}


def test_calibration_streams_c4_and_filters_and_truncates(fakes):
    fakes.rows["data"] = [{"text": "short"}, _long(5000), {"text": "  " + "b" * 250 + "  "}, {}]
    texts = gptq_export._calibration_texts(n=10)
    assert texts == ["a" * 2000, "b" * 250]  # short and empty rows dropped, long one cut, stripped
    assert fakes.log[0] == (
        "load_dataset", ("allenai/c4", "en"), {"split": "train", "streaming": True}
    )


def test_calibration_stops_at_n(fakes):
    fakes.rows["data"] = [_long(300, c) for c in "abcdef"]
    assert len(gptq_export._calibration_texts(n=3)) == 3


def test_export_configures_loads_quantizes_and_saves(fakes):
    fakes.rows["data"] = [_long(300)] * 200
    assert gptq_export.export("hf", "out", bits=3, group_size=64) == "out"
    kinds = [e[0] for e in fakes.log]
    assert kinds == ["load", "load_dataset", "quantize", "save"]
    assert fakes.log[0] == ("load", "hf", 3, 64)
    assert len(fakes.log[2][1]) == 128  # the default calibration size
    assert fakes.log[3] == ("save", "out")


def test_cli_defaults_and_choices(fakes, capsys):
    fakes.rows["data"] = [_long(300)] * 200
    assert gptq_export.main(["--hf-path", "hf", "--out", "o"]) == 0
    assert fakes.log[0] == ("load", "hf", 4, 128)
    assert "GPTQ 4-bit checkpoint written to o" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        gptq_export.main(["--hf-path", "hf", "--bits", "2", "--out", "o"])
