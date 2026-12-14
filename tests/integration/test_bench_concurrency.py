"""bench's concurrency flags and the llama.cpp server block, against the stub (issue #24)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from harness import bench
from harness.runtimes.fake import FakeRuntime
from harness.runtimes.llamacpp_runtime import LlamaCppRuntime

pytestmark = pytest.mark.integration

GIB = 2**30
RUNNER = {"machdep.cpu.brand_string": "Apple M6", "hw.memsize": str(32 * GIB)}.get


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr("harness.power.shutil", SimpleNamespace(which=lambda name: None))
    monkeypatch.setattr(LlamaCppRuntime, "version", lambda self: "version: test (stub)")
    monkeypatch.delenv("LLAMA_SERVER_URL", raising=False)


@pytest.fixture
def factory(monkeypatch, stub_llama_server):
    """bench builds a LlamaCppRuntime attached to a stub; the kwargs it passed are recorded."""
    seen: dict = {}

    def attach(**stub_options):
        stub = stub_llama_server(**stub_options)

        def make(name, **kw):
            seen.update(kw)
            seen["name"] = name
            keep = {k: v for k, v in kw.items() if k in ("n_parallel", "n_ctx")}
            return LlamaCppRuntime(server_url=stub.url, **keep)

        monkeypatch.setattr(bench, "load_runtime", make)
        return stub

    attach.seen = seen
    return attach


def argv(out, *extra, runtime="llamacpp"):
    return [
        "--model", "m.gguf", "--variant", "E4B", "--runtime", runtime, "--bandwidth-gb-s", "170",
        "--iters", "1", "--max-tokens", "5", "--out", str(out), *extra,
    ]


def _read(out):
    return json.loads(out.read_text())


def test_concurrency_is_refused_for_the_in_process_mlx_runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "load_runtime", lambda *a, **k: pytest.fail("loaded a runtime"))
    with pytest.raises(SystemExit, match="in-process"):
        bench.main(argv(tmp_path / "f.json", "--concurrency", runtime="mlx"), RUNNER)
    assert list(tmp_path.iterdir()) == []


def test_an_unknown_llamacpp_slot_count_refuses_the_ramp(tmp_path, factory):
    factory()  # no /props, and no --parallel
    with pytest.raises(SystemExit, match="--parallel"):
        bench.main(argv(tmp_path / "f.json", "--concurrency"), RUNNER)
    assert list(tmp_path.iterdir()) == []


def test_a_declared_slot_count_limits_the_ramp_and_is_recorded(tmp_path, factory):
    stub = factory()
    out = tmp_path / "f.json"
    args = argv(out, "--concurrency", "--parallel", "2", "--levels", "1,2,4")
    assert bench.main(args, RUNNER) == 0
    data = _read(out)
    conc = data["derived"]["concurrency"]
    assert [lv["concurrency"] for lv in conc["levels"]] == [1, 2]
    assert conc["skipped_levels"] == [4] and conc["limited_by"] == "slots"
    assert conc["parallel_slots"] == 2
    server = data["observed"]["server"]
    assert server["parallel_slots"] == 2 and server["parallel_slots_source"] == "declared"
    assert server["label"] == "MEASURE"
    assert set(server) == {"label", "cache_check", "parallel_slots", "parallel_slots_source"}
    assert set(server["cache_check"]) == {
        "first_cache_n", "second_cache_n", "second_prompt_n", "bypassed"
    }
    # The cache check runs after load and before the warm-up: two non-streaming posts first.
    posts = [body for _, body in stub.requests if body]
    assert [p["stream"] for p in posts[:3]] == [False, False, True]


def test_every_level_above_the_slot_count_refuses_before_the_run(tmp_path, factory):
    stub = factory()
    args = argv(tmp_path / "f.json", "--concurrency", "--parallel", "1", "--levels", "2,4")
    with pytest.raises(SystemExit, match="slots"):
        bench.main(args, RUNNER)
    assert list(tmp_path.iterdir()) == []
    assert not [b for _, b in stub.requests if b and b.get("stream")]  # no measured generation


def test_the_servers_own_props_beat_a_declared_parallel(tmp_path, factory):
    # An attached server that reports 2 slots is not made bigger by --parallel 8.
    factory(props=True, slots=2)
    out = tmp_path / "f.json"
    args = argv(out, "--concurrency", "--parallel", "8", "--levels", "1,2,4,8")
    assert bench.main(args, RUNNER) == 0
    data = _read(out)
    assert data["observed"]["server"]["parallel_slots_source"] == "server-props"
    assert data["derived"]["concurrency"]["parallel_slots"] == 2
    assert data["derived"]["concurrency"]["skipped_levels"] == [4, 8]


def test_a_spawned_servers_parallel_beats_props(tmp_path, factory):
    factory(props=True, slots=2)
    out = tmp_path / "f.json"
    args = argv(out, "--spawn-server", "--parallel", "8", "--concurrency", "--levels", "1")
    assert bench.main(args, RUNNER) == 0
    server = _read(out)["observed"]["server"]
    assert (server["parallel_slots"], server["parallel_slots_source"]) == (8, "spawned")


def test_props_slots_are_used_and_recorded(tmp_path, factory):
    factory(props=True, slots=4)
    out = tmp_path / "f.json"
    assert bench.main(argv(out, "--concurrency", "--levels", "1,2"), RUNNER) == 0
    server = _read(out)["observed"]["server"]
    assert server["parallel_slots"] == 4 and server["parallel_slots_source"] == "server-props"


def test_a_spawned_server_gets_its_slots_from_parallel(tmp_path, factory):
    factory()
    out = tmp_path / "f.json"
    args = argv(out, "--spawn-server", "--parallel", "8", "--concurrency", "--levels", "1")
    assert bench.main(args, RUNNER) == 0
    assert factory.seen["n_parallel"] == 8 and factory.seen["spawn"] is True
    assert _read(out)["observed"]["server"]["parallel_slots_source"] == "spawned"


def test_the_cache_check_is_recorded_for_every_llamacpp_run_even_without_concurrency(
    tmp_path, factory
):
    factory(timings={})
    out = tmp_path / "f.json"
    assert bench.main(argv(out), RUNNER) == 0
    check = _read(out)["observed"]["server"]["cache_check"]
    assert check["bypassed"] is True and check["second_cache_n"] == 0


def test_levels_and_full_ramp_reach_the_ramp(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "load_runtime", lambda name, **kw: FakeRuntime())
    out = tmp_path / "f.json"
    args = argv(out, "--concurrency", "--levels", "1,2", "--budget-ms", "1", "--full-ramp",
                runtime="fake")
    assert bench.main(args, RUNNER) == 0
    data = _read(out)
    assert [lv["concurrency"] for lv in data["derived"]["concurrency"]["levels"]] == [1, 2]
    assert "server" not in data["observed"]  # a llama-server block only for llama.cpp


@pytest.mark.parametrize("bad", ["0,1", "a,b", "", "2,2"])
def test_bad_levels_are_a_usage_error(tmp_path, bad):
    with pytest.raises(SystemExit) as exc:
        bench.main(argv(tmp_path / "f.json", "--concurrency", "--levels", bad), RUNNER)
    assert exc.value.code == 2
