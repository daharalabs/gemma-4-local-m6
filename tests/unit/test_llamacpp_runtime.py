"""LlamaCppRuntime internals with patched subprocess and clock (no server, no sleeping)."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from harness.runtimes import llamacpp_runtime as lc
from harness.runtimes.llamacpp_runtime import LlamaCppRuntime


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("LLAMA_SERVER_URL", raising=False)
    monkeypatch.delenv("LLAMA_CPP_DIR", raising=False)


def _run(stdout="", stderr=""):
    return lambda *a, **k: SimpleNamespace(stdout=stdout, stderr=stderr)


def test_version_returns_the_line_that_mentions_version(monkeypatch):
    monkeypatch.setattr(lc.subprocess, "run", _run(stderr="noise\nversion: 12977 (abc)\nmore"))
    assert LlamaCppRuntime().version() == "version: 12977 (abc)"


def test_version_falls_back_to_the_first_line_then_unknown(monkeypatch):
    monkeypatch.setattr(lc.subprocess, "run", _run(stdout="build 5\nx"))
    assert LlamaCppRuntime().version() == "build 5"
    monkeypatch.setattr(lc.subprocess, "run", _run())
    assert LlamaCppRuntime().version() == "unknown"


def test_version_is_unknown_when_the_binary_is_missing(monkeypatch):
    def missing(*a, **k):
        raise FileNotFoundError

    monkeypatch.setattr(lc.subprocess, "run", missing)
    assert LlamaCppRuntime().version() == "unknown"


def test_bin_prefers_llama_cpp_dir_when_the_file_exists(tmp_path):
    (tmp_path / "llama-server").write_text("")
    assert LlamaCppRuntime(llama_cpp_dir=str(tmp_path))._bin("llama-server") == str(
        tmp_path / "llama-server"
    )
    assert LlamaCppRuntime(llama_cpp_dir=str(tmp_path))._bin("llama-cli") == "llama-cli"
    assert LlamaCppRuntime()._bin("llama-server") == "llama-server"


def test_llama_cpp_dir_comes_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("LLAMA_CPP_DIR", str(tmp_path))
    assert LlamaCppRuntime().llama_cpp_dir == str(tmp_path)


class _Proc:
    def __init__(self, polls=(None,), wait_times_out=False):
        self._polls = list(polls)
        self.wait_times_out = wait_times_out
        self.terminated = self.killed = 0
        self.waits = 0
        self.pid = 1

    def poll(self):
        return self._polls.pop(0) if len(self._polls) > 1 else self._polls[0]

    def terminate(self):
        self.terminated += 1
        self._polls = [0] if not self.wait_times_out else self._polls

    def wait(self, timeout=None):
        self.waits += 1
        if self.wait_times_out and not self.killed:
            raise subprocess.TimeoutExpired("llama-server", timeout)

    def kill(self):
        self.killed += 1
        self._polls = [-9]


def _spawn(monkeypatch, proc, healthy_after=1, **kw):
    seen = {}
    clock = {"t": 0.0}
    calls = {"n": 0}

    def health_ok():
        calls["n"] += 1
        return calls["n"] >= healthy_after

    def popen(cmd, **kw):
        seen["cmd"] = cmd
        return proc

    monkeypatch.setattr(lc.subprocess, "Popen", popen)
    monkeypatch.setattr(
        lc, "time",
        SimpleNamespace(
            perf_counter=lambda: clock["t"],
            sleep=lambda s: clock.__setitem__("t", clock["t"] + 100.0),  # fast-forward the poll
        ),
    )
    rt = LlamaCppRuntime(
        spawn=True, model_path="m.gguf", port=9123, n_ctx=512, n_gpu_layers=7, **kw
    )
    monkeypatch.setattr(rt, "_health_ok", health_ok)
    return rt, seen


def test_spawn_without_a_model_path_raises():
    with pytest.raises(RuntimeError, match="model_path"):
        LlamaCppRuntime(spawn=True).load("")


def test_spawn_builds_the_command_and_measures_cold_start(monkeypatch):
    rt, seen = _spawn(monkeypatch, _Proc())
    rt.load("m.gguf")
    assert seen["cmd"][1:] == [
        "-m", "m.gguf", "--host", "127.0.0.1", "--port", "9123", "-c", "512", "-ngl", "7",
    ]
    assert rt.cold_start_seconds is not None  # spawned: the health poll IS the cold start


def test_parallel_slots_add_np_and_scale_the_context_so_n_ctx_stays_per_slot(monkeypatch):
    rt, seen = _spawn(monkeypatch, _Proc(), n_parallel=8)
    rt.load("m.gguf")
    assert seen["cmd"][1:] == [
        "-m", "m.gguf", "--host", "127.0.0.1", "--port", "9123", "-c", "4096", "-ngl", "7",
        "-np", "8",
    ]  # 8 slots x 512 tokens each; -c is the total the server divides between slots


def test_spawned_process_that_dies_before_healthy_raises(monkeypatch):
    rt, _ = _spawn(monkeypatch, _Proc(polls=(3,)), healthy_after=10)
    with pytest.raises(RuntimeError, match="exited before"):
        rt.load("m.gguf")


def test_spawn_that_never_becomes_healthy_times_out_and_close_reaps_the_child(monkeypatch):
    proc = _Proc()
    rt, _ = _spawn(monkeypatch, proc, healthy_after=10**6)
    with pytest.raises(RuntimeError, match="within 300s"):
        rt.load("m.gguf")
    rt.close()
    assert proc.terminated == 1


def test_close_terminates_and_is_idempotent(monkeypatch):
    proc = _Proc()
    rt, _ = _spawn(monkeypatch, proc)
    rt.load("m.gguf")
    rt.close()
    rt.close()
    assert proc.terminated == 1


def test_close_kills_a_child_that_ignores_terminate_then_is_a_no_op(monkeypatch):
    proc = _Proc(wait_times_out=True)
    rt, _ = _spawn(monkeypatch, proc)
    rt.load("m.gguf")
    rt.close()
    rt.close()
    assert proc.terminated == 1 and proc.killed == 1


def test_memory_pids_follows_the_spawned_process(monkeypatch):
    proc = _Proc()
    rt, _ = _spawn(monkeypatch, proc)
    assert rt.memory_pids() == []  # nothing spawned yet: the pid appears only inside load()
    rt.load("m.gguf")
    proc.pid = 4242
    assert rt.memory_pids() == [4242]
    rt.close()
    assert rt.memory_pids() == []


def test_memory_pids_is_empty_for_an_attached_server():
    assert LlamaCppRuntime().memory_pids() == []


def test_close_without_a_spawned_process_is_a_no_op():
    LlamaCppRuntime().close()


def test_cache_check_treats_a_json_body_that_is_not_an_object_as_unknown(monkeypatch):
    class _Reply:
        def raise_for_status(self):
            return None

        def json(self):
            return ["not", "an", "object"]

    monkeypatch.setattr(lc.requests, "post", lambda *a, **k: _Reply())
    check = LlamaCppRuntime(server_url="http://x").cache_check("p")
    assert check["bypassed"] is None and check["second_cache_n"] is None
