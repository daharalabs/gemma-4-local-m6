"""bench's default --out is <repo>/results/m6-32gb/<variant>-<runtime>-<detail>.json."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from harness import bench

ROOT = Path(bench.__file__).resolve().parent.parent


def ns(runtime, detail, variant="E4B"):
    return argparse.Namespace(runtime=runtime, quant_detail=detail, variant=variant)


@pytest.mark.parametrize(
    ("runtime", "detail", "name"),
    [("mlx", "int4", "E4B-mlx-int4.json"), ("llamacpp", "Q4_K_M", "E4B-llamacpp-Q4_K_M.json"),
     ("gguf", "Q8_0", "E4B-llamacpp-Q8_0.json"), ("LLAMA", "F16", "E4B-llamacpp-F16.json"),
     ("fake", "x", "E4B-fake-x.json")],
)
def test_default_out_names_use_the_canonical_runtime_key(runtime, detail, name):
    assert Path(bench.default_out(ns(runtime, detail))) == ROOT / "results" / "m6-32gb" / name


def test_the_default_out_is_anchored_at_the_repo_not_the_working_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert Path(bench.default_out(ns("mlx", "int4"))).is_absolute()
    assert bench._under_results(bench.default_out(ns("fake", "x")))  # the guard agrees


@pytest.mark.parametrize(
    ("runtime", "quant", "detail"),
    [("mlx", "four_bit", "int4"), ("mlx", "eight_bit", "int8"), ("mlx", "full", "bf16"),
     ("llamacpp", "four_bit", "Q4_K_M"), ("gguf", "eight_bit", "Q8_0"), ("llama", "full", "F16")],
)
def test_the_default_detail_follows_the_rung_so_quant_alone_cannot_mislabel(runtime, quant, detail):
    assert bench.default_detail(runtime, quant) == detail


def test_main_derives_the_detail_and_out_from_the_rung(monkeypatch):
    seen = {}

    def fake_run_bench(args, runner=None):
        seen.update(detail=args.quant_detail, out=args.out)
        raise SystemExit("stop")

    monkeypatch.setattr(bench, "run_bench", fake_run_bench)
    monkeypatch.setattr(bench, "default_out", lambda a: "/nonexistent/never-written.json")
    with pytest.raises(SystemExit):
        bench.main(["--model", "m", "--variant", "E4B", "--runtime", "llamacpp",
                    "--quant", "eight_bit"])
    assert seen == {"detail": "Q8_0", "out": "/nonexistent/never-written.json"}


def test_an_explicit_quant_detail_wins(monkeypatch):
    seen = {}

    def fake_run_bench(args, runner=None):
        seen["detail"] = args.quant_detail
        raise SystemExit("stop")

    monkeypatch.setattr(bench, "run_bench", fake_run_bench)
    monkeypatch.setattr(bench, "default_out", lambda a: "/nonexistent/x.json")
    with pytest.raises(SystemExit):
        bench.main(["--model", "m", "--variant", "E4B", "--quant-detail", "custom"])
    assert seen["detail"] == "custom"


def test_a_fake_run_without_an_out_is_refused_because_the_default_is_under_results(monkeypatch):
    monkeypatch.setattr(bench, "run_bench", lambda a, r=None: pytest.fail("must refuse first"))
    with pytest.raises(SystemExit, match="synthetic"):
        bench.main(["--model", "m", "--variant", "E4B", "--runtime", "fake",
                    "--bandwidth-gb-s", "170"])


def test_an_existing_result_is_never_replaced_silently(monkeypatch, tmp_path):
    out = tmp_path / "keep.json"
    out.write_text("committed result")
    monkeypatch.setattr(bench, "run_bench", lambda a, r=None: pytest.fail("must refuse first"))
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        bench.main(["--model", "m", "--variant", "E4B", "--out", str(out)])
    assert out.read_text() == "committed result"


def test_an_out_that_is_a_directory_is_refused_before_measuring(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "run_bench", lambda a, r=None: pytest.fail("must refuse first"))
    with pytest.raises(SystemExit, match="is a directory"):
        bench.main(["--model", "m", "--variant", "E4B", "--out", str(tmp_path)])


def test_the_makefile_never_passes_a_rung_blind_quant_detail_or_out():
    text = (ROOT / "Makefile").read_text()
    guarded = {
        "--quant-detail $(DETAIL)": "$(if $(DETAIL),--quant-detail $(DETAIL))",
        "--out $(OUT)": "$(if $(OUT),--out $(OUT))",
        "--quant-detail $(GGUF_DETAIL)": "$(if $(GGUF_DETAIL),--quant-detail $(GGUF_DETAIL))",
    }
    for bare, wrapped in guarded.items():
        assert bare not in text.replace(wrapped, ""), bare


def test_the_scripts_that_rerun_pass_force_or_offer_it():
    assert "--force" in (ROOT / "scripts" / "smoke.sh").read_text()
    ladder = (ROOT / "scripts" / "run_full_ladder.sh").read_text()
    assert "FORCE" in ladder and "${FORCE_FLAG}" in ladder
