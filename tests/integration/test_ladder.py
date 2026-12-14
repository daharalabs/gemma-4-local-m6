"""quantize.ladder: validation, skip-existing, atomic MLX rungs, sizes, disk pre-flight."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from quantize import ladder
from quantize.ladder import LadderError, run_ladder, rung_path

pytestmark = pytest.mark.integration

GB = 10**9


def _free(n):
    return lambda path: SimpleNamespace(total=10**13, used=0, free=n)


@pytest.fixture
def fake(monkeypatch):
    """Replace build_rung with a fake that writes a file (gguf) or a directory (mlx)."""
    calls: list[dict] = []
    state = {"fail_on": None, "size": 1000}

    def build_rung(variant, target, rung, hf_path, build_dir, out=None, f16_path=None):
        out = out or rung_path(variant, target, rung, build_dir)
        calls.append({"rung": rung, "target": target, "out": out, "f16_path": f16_path})
        if out.endswith(".partial"):
            assert not os.path.exists(out), "a stale partial must be cleared before the build"
        if state["fail_on"] == rung:
            os.makedirs(out) if target == "mlx" else Path(out).write_bytes(b"half")
            raise RuntimeError("boom")
        if target == "mlx":
            os.makedirs(out)
            (Path(out) / "model.safetensors").write_bytes(b"x" * state["size"])
            (Path(out) / "config.json").write_bytes(b"{}")
        else:
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_bytes(b"x" * state["size"])
        return out

    monkeypatch.setattr(ladder, "build_rung", build_rung)
    return SimpleNamespace(calls=calls, state=state)


def _run(tmp_path, target="mlx", rungs=("full", "eight_bit", "four_bit"), **kw):
    kw.setdefault("disk_usage", _free(10**12))
    return run_ladder("E4B", target, list(rungs), None, str(tmp_path / "build"), **kw)


def test_unknown_rung_in_the_list_raises_before_any_build(fake, tmp_path):
    with pytest.raises(ValueError, match="two_bit"):
        _run(tmp_path, rungs=("four_bit", "two_bit"))
    assert fake.calls == []


def test_unknown_target_raises_before_any_build(fake, tmp_path):
    with pytest.raises(ValueError, match="target"):
        _run(tmp_path, target="onnx")
    assert fake.calls == []


def test_builds_in_order_and_reports_real_sizes(fake, tmp_path):
    results = _run(tmp_path)
    assert [r.rung for r in results] == ["full", "eight_bit", "four_bit"]
    assert [r.status for r in results] == ["built"] * 3
    assert all(r.size_bytes == 1002 for r in results)  # 1000 + the 2-byte config.json
    assert all(Path(r.path).is_dir() for r in results)


def test_mlx_rungs_are_built_into_partial_then_moved(fake, tmp_path):
    _run(tmp_path, rungs=("four_bit",))
    final = rung_path("E4B", "mlx", "four_bit", str(tmp_path / "build"))
    assert fake.calls[0]["out"] == final + ".partial"
    assert Path(final).is_dir() and not Path(final + ".partial").exists()


def test_gguf_rungs_are_built_straight_to_the_final_path(fake, tmp_path):
    _run(tmp_path, target="gguf", rungs=("full",))
    assert fake.calls[0]["out"] == rung_path("E4B", "gguf", "full", str(tmp_path / "build"))


def test_a_finished_rung_is_skipped_unless_forced(fake, tmp_path):
    _run(tmp_path, rungs=("four_bit",))
    fake.calls.clear()
    [again] = _run(tmp_path, rungs=("four_bit",))
    assert again.status == "skipped" and again.size_bytes == 1002 and fake.calls == []
    [forced] = _run(tmp_path, rungs=("four_bit",), force=True)
    assert forced.status == "built" and len(fake.calls) == 1


def test_force_over_an_existing_directory_rung_replaces_it(fake, tmp_path):
    [first] = _run(tmp_path, rungs=("four_bit",))
    (Path(first.path) / "old-only.txt").write_text("old")
    fake.state["size"] = 5
    [second] = _run(tmp_path, rungs=("four_bit",), force=True)
    assert second.size_bytes == 7 and not (Path(second.path) / "old-only.txt").exists()
    assert not Path(second.path + ".partial").exists()


def test_a_leftover_partial_is_cleared_and_rebuilt(fake, tmp_path):
    final = rung_path("E4B", "mlx", "four_bit", str(tmp_path / "build"))
    Path(final + ".partial").mkdir(parents=True)
    (Path(final + ".partial") / "stale").write_text("x")
    [r] = _run(tmp_path, rungs=("four_bit",))  # the fake asserts the partial is gone
    assert r.status == "built" and not (Path(final) / "stale").exists()


def test_a_partial_without_a_finished_rung_is_not_treated_as_existing(fake, tmp_path):
    final = rung_path("E4B", "mlx", "four_bit", str(tmp_path / "build"))
    Path(final + ".partial").mkdir(parents=True)
    [r] = _run(tmp_path, rungs=("four_bit",))
    assert r.status == "built"


def test_a_failed_rung_stops_the_run_names_the_rung_and_keeps_finished_ones(fake, tmp_path):
    fake.state["fail_on"] = "eight_bit"
    with pytest.raises(RuntimeError, match="eight_bit"):
        _run(tmp_path)
    build = str(tmp_path / "build")
    assert Path(rung_path("E4B", "mlx", "full", build)).is_dir()
    assert not Path(rung_path("E4B", "mlx", "eight_bit", build)).exists()
    assert not Path(rung_path("E4B", "mlx", "eight_bit", build) + ".partial").exists()
    assert [c["rung"] for c in fake.calls] == ["full", "eight_bit"]  # four_bit never started


def test_gguf_quantized_rung_builds_the_f16_rung_first_and_passes_it(fake, tmp_path):
    results = _run(tmp_path, target="gguf", rungs=("four_bit",))
    assert [c["rung"] for c in fake.calls] == ["full", "four_bit"]
    assert fake.calls[1]["f16_path"] == rung_path("E4B", "gguf", "full", str(tmp_path / "build"))
    assert [r.rung for r in results] == ["full", "four_bit"]


def test_gguf_f16_is_reused_when_it_is_already_finished(fake, tmp_path):
    _run(tmp_path, target="gguf", rungs=("full",))
    fake.calls.clear()
    _run(tmp_path, target="gguf", rungs=("eight_bit", "four_bit"))
    assert [c["rung"] for c in fake.calls] == ["eight_bit", "four_bit"]


def test_disk_preflight_refuses_before_building_anything(fake, tmp_path):
    # E4B: 8.0 B params x (2 + 1 + 0.5) bytes = 28 GB, plus a 20% margin = 33.6 GB
    with pytest.raises(OSError, match="free disk"):
        _run(tmp_path, disk_usage=_free(30 * GB))
    assert fake.calls == []
    _run(tmp_path, disk_usage=_free(34 * GB))
    assert len(fake.calls) == 3


def test_disk_preflight_counts_the_f16_dependency_of_a_gguf_rung(fake, tmp_path):
    # four_bit alone is 4 GB (4.8 with margin) but needs the 16 GB F16 first: 20 GB, 24 GB margin
    with pytest.raises(OSError, match="free disk"):
        _run(tmp_path, target="gguf", rungs=("four_bit",), disk_usage=_free(23 * GB))
    _run(tmp_path, target="gguf", rungs=("four_bit",), disk_usage=_free(25 * GB))


def test_skipped_rungs_do_not_count_toward_the_disk_estimate(fake, tmp_path):
    _run(tmp_path, target="gguf", rungs=("full",))
    _run(tmp_path, target="gguf", rungs=("four_bit",), disk_usage=_free(5 * GB))  # 4.8 GB needed


def test_the_build_dir_is_created_before_the_disk_probe(fake, tmp_path):
    seen = []

    def probe(path):
        seen.append(os.path.exists(path))
        return SimpleNamespace(total=1, used=0, free=10**12)

    _run(tmp_path, rungs=("four_bit",), disk_usage=probe)
    assert seen == [True]


def test_main_prints_measured_sizes_and_labels_the_estimate(fake, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(ladder.shutil, "disk_usage", _free(10**12))
    rc = ladder.main(
        ["--variant", "E4B", "--target", "mlx", "--rungs", "four_bit",
         "--build-dir", str(tmp_path / "b")]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "E4B-mlx-int4" in out and "built" in out and "estimate" in out and "GB" in out


def test_main_force_flag_rebuilds(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(ladder.shutil, "disk_usage", _free(10**12))
    argv = ["--variant", "E4B", "--rungs", "four_bit", "--build-dir", str(tmp_path / "b")]
    ladder.main(argv)
    ladder.main(argv)
    assert len(fake.calls) == 1
    ladder.main([*argv, "--force"])
    assert len(fake.calls) == 2


def test_build_rung_dispatches_to_the_converters(monkeypatch, tmp_path):
    import quantize.gguf_convert as gc
    import quantize.mlx_convert as mc

    seen = {}
    monkeypatch.setattr(mc, "convert", lambda src, out, bits=4: seen.update(mlx=(src, out, bits)))

    def fake_build(src, out, qtype, f16_path=None):
        seen["gguf"] = (src, out, qtype, f16_path)

    monkeypatch.setattr(gc, "build", fake_build)
    b = str(tmp_path)
    ladder.build_rung("E4B", "mlx", "full", "SRC", b)
    ladder.build_rung("E4B", "mlx", "eight_bit", "SRC", b, out="custom")
    ladder.build_rung("E4B", "gguf", "four_bit", "SRC", b, f16_path="F16")
    assert seen["mlx"] == ("SRC", "custom", 8)
    assert seen["gguf"] == ("SRC", rung_path("E4B", "gguf", "four_bit", b), "Q4_K_M", "F16")
    with pytest.raises(ValueError, match="rung"):
        ladder.build_rung("E4B", "mlx", "nope", "SRC", b)


def test_a_rung_named_twice_is_built_once_and_counted_once(fake, tmp_path):
    results = _run(tmp_path, rungs=("four_bit", "four_bit"), disk_usage=_free(5 * GB))
    assert len(fake.calls) == 1 and len(results) == 1  # 4.8 GB needed, once


def test_gguf_full_listed_later_is_moved_to_the_front_without_duplicates(fake, tmp_path):
    _run(tmp_path, target="gguf", rungs=("four_bit", "eight_bit", "full", "four_bit"))
    assert [c["rung"] for c in fake.calls] == ["full", "four_bit", "eight_bit"]


def test_a_zero_byte_gguf_is_not_a_finished_rung(fake, tmp_path):
    build = tmp_path / "build"
    build.mkdir()
    Path(rung_path("E4B", "gguf", "full", str(build))).write_bytes(b"")
    [r] = _run(tmp_path, target="gguf", rungs=("full",))
    assert r.status == "built"


@pytest.mark.parametrize("content", ["empty", "config-only"])
def test_an_incomplete_mlx_directory_is_not_a_finished_rung(fake, tmp_path, content):
    final = Path(rung_path("E4B", "mlx", "four_bit", str(tmp_path / "build")))
    final.mkdir(parents=True)
    if content == "config-only":
        (final / "config.json").write_text("{}")
    [r] = _run(tmp_path, rungs=("four_bit",))
    assert r.status == "built" and len(fake.calls) == 1
    assert not Path(str(final) + ".old").exists()


def test_force_over_a_symlinked_rung_keeps_the_new_build_and_the_link_target(fake, tmp_path):
    build = tmp_path / "build"
    build.mkdir()
    elsewhere = tmp_path / "external-disk"
    elsewhere.mkdir()
    (elsewhere / "config.json").write_text("{}")
    (elsewhere / "model.safetensors").write_bytes(b"old")
    final = Path(rung_path("E4B", "mlx", "four_bit", str(build)))
    final.symlink_to(elsewhere, target_is_directory=True)
    [r] = _run(tmp_path, rungs=("four_bit",), force=True)
    assert r.status == "built" and not final.is_symlink() and final.is_dir()
    assert (final / "model.safetensors").stat().st_size == 1000  # the new build survived
    assert (elsewhere / "model.safetensors").read_bytes() == b"old"  # the link target untouched
    assert not Path(str(final) + ".old").exists()


def test_force_with_a_failing_build_keeps_the_old_rung(fake, tmp_path):
    [first] = _run(tmp_path, rungs=("four_bit",))
    fake.state["fail_on"] = "four_bit"
    with pytest.raises(LadderError):
        _run(tmp_path, rungs=("four_bit",), force=True)
    assert (Path(first.path) / "model.safetensors").is_file()  # old rung intact
    assert not Path(first.path + ".partial").exists()


def test_a_failure_carries_the_rungs_finished_earlier_in_the_run(fake, tmp_path):
    fake.state["fail_on"] = "four_bit"
    with pytest.raises(LadderError, match="RuntimeError: boom") as err:
        _run(tmp_path)
    assert [r.rung for r in err.value.results] == ["full", "eight_bit"]
    assert all(r.status == "built" for r in err.value.results)


def test_main_reports_finished_rungs_and_exits_nonzero_on_failure(
    fake, tmp_path, capsys, monkeypatch
):
    monkeypatch.setattr(ladder.shutil, "disk_usage", _free(10**12))
    fake.state["fail_on"] = "four_bit"
    rc = ladder.main(["--variant", "E4B", "--rungs", "all", "--build-dir", str(tmp_path / "b")])
    cap = capsys.readouterr()
    assert rc == 1 and "full" in cap.out and "eight_bit" in cap.out
    assert "four_bit" in cap.err and "failed" in cap.err


def test_disk_margin_is_adjustable_and_reported(fake, tmp_path):
    lines: list[str] = []
    # 28 GB estimate: refused at margin 1.2 with 30 GB free, accepted at 1.05
    with pytest.raises(OSError):
        _run(tmp_path, disk_usage=_free(30 * GB))
    _run(tmp_path, disk_usage=_free(30 * GB), disk_margin=1.05, log=lines.append)
    assert "1.05" in lines[0] and len(fake.calls) == 3


def test_main_accepts_a_disk_margin_flag(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(ladder.shutil, "disk_usage", _free(30 * GB))
    argv = ["--variant", "E4B", "--rungs", "all", "--build-dir", str(tmp_path / "b")]
    with pytest.raises(OSError):
        ladder.main(argv)
    assert ladder.main([*argv, "--disk-margin", "1.05"]) == 0


def test_rungs_all_tolerates_surrounding_whitespace(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(ladder.shutil, "disk_usage", _free(10**12))
    ladder.main(["--variant", "E4B", "--rungs", " all ", "--build-dir", str(tmp_path / "b")])
    assert len(fake.calls) == 3


def test_a_forced_quantized_rung_does_not_rebuild_the_f16_dependency(fake, tmp_path):
    _run(tmp_path, target="gguf", rungs=("full", "four_bit"))
    fake.calls.clear()
    _run(tmp_path, target="gguf", rungs=("four_bit",), force=True)
    assert [c["rung"] for c in fake.calls] == ["four_bit"]


def test_a_broken_symlink_inside_a_rung_does_not_crash_the_size_report(fake, tmp_path):
    [r] = _run(tmp_path, rungs=("four_bit",))
    (Path(r.path) / "dangling").symlink_to(tmp_path / "missing")
    [again] = _run(tmp_path, rungs=("four_bit",))
    assert again.status == "skipped" and again.size_bytes == 1002
