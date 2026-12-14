"""bench's default --out is results/m6-32gb/<variant>-<runtime>-<detail>.json."""

from __future__ import annotations

import argparse

import pytest

from harness import bench


def ns(runtime, detail, variant="E4B"):
    return argparse.Namespace(runtime=runtime, quant_detail=detail, variant=variant)


@pytest.mark.parametrize(
    ("runtime", "detail", "name"),
    [("mlx", "int4", "E4B-mlx-int4.json"), ("llamacpp", "Q4_K_M", "E4B-llamacpp-Q4_K_M.json"),
     ("gguf", "Q8_0", "E4B-llamacpp-Q8_0.json"), ("LLAMA", "F16", "E4B-llamacpp-F16.json"),
     ("fake", "x", "E4B-fake-x.json")],
)
def test_default_out_names_use_the_canonical_runtime_key(runtime, detail, name):
    assert bench.default_out(ns(runtime, detail)).replace("\\", "/") == f"results/m6-32gb/{name}"


def test_the_default_quant_detail_has_no_mlx_prefix():
    p = bench.build_parser()
    assert p.parse_args(["--model", "m", "--variant", "E4B"]).quant_detail == "int4"


def test_main_uses_the_default_out_when_none_is_given(monkeypatch, tmp_path, capsys):
    seen = {}

    def fake_run_bench(args, runner=None):
        seen["out"] = args.out
        raise SystemExit("stop")

    monkeypatch.setattr(bench, "run_bench", fake_run_bench)
    with pytest.raises(SystemExit):
        bench.main(["--model", "m", "--variant", "E4B", "--runtime", "mlx"])
    assert seen["out"].replace("\\", "/") == "results/m6-32gb/E4B-mlx-int4.json"


def test_a_fake_run_without_an_out_is_refused_because_the_default_is_under_results(monkeypatch):
    monkeypatch.setattr(bench, "run_bench", lambda a, r=None: pytest.fail("must refuse first"))
    with pytest.raises(SystemExit, match="synthetic"):
        bench.main(["--model", "m", "--variant", "E4B", "--runtime", "fake",
                    "--bandwidth-gb-s", "170"])
