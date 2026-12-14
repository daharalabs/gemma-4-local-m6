"""MLXRuntime against a fake ``mlx_lm`` injected through sys.modules (runs on CI)."""

from __future__ import annotations

import math
import sys
import types
from types import SimpleNamespace

import pytest

from harness.runtimes.mlx_runtime import MLXRuntime

pytestmark = pytest.mark.integration


class _Tok:
    def __init__(self, chat_template):
        self.chat_template = chat_template
        self.templated = []

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        assert add_generation_prompt is True and tokenize is False
        self.templated.append(messages)
        return "<T>" + messages[0]["content"]

    def encode(self, text):
        return list(text)  # one "token" per character


@pytest.fixture
def fake_mlx(monkeypatch):
    calls = SimpleNamespace(load=[], sampler=[], stream=[], stream_tokenizers=[])
    state = SimpleNamespace(tok=_Tok("tmpl"), pieces=["a", "b", "c"])

    mlx_lm = types.ModuleType("mlx_lm")
    sample_utils = types.ModuleType("mlx_lm.sample_utils")

    def load(path):
        calls.load.append(path)
        return "MODEL", state.tok

    def make_sampler(temp):
        calls.sampler.append(temp)
        return "SAMPLER"

    def stream_generate(model, tokenizer, text, max_tokens, sampler):
        calls.stream.append((model, text, max_tokens, sampler))
        calls.stream_tokenizers.append(tokenizer)
        for p in state.pieces:
            yield SimpleNamespace(text=p)

    mlx_lm.load = load
    mlx_lm.stream_generate = stream_generate
    sample_utils.make_sampler = make_sampler
    mlx_lm.sample_utils = sample_utils
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", sample_utils)
    return SimpleNamespace(calls=calls, state=state)


def test_load_passes_the_path_and_records_cold_start(fake_mlx):
    rt = MLXRuntime()
    secs = rt.load("some/dir")
    assert fake_mlx.calls.load == ["some/dir"]
    assert secs >= 0 and rt.cold_start_seconds == secs


def test_generate_returns_timings_text_and_token_counts(fake_mlx):
    rt = MLXRuntime()
    rt.load("p")
    res = rt.generate("hi", max_tokens=7, temperature=0.4)
    assert res.text == "abc"
    assert res.generated_tokens == len(res.per_token_ms) == 3
    assert all(t >= 0 for t in res.per_token_ms)
    assert res.prompt_tokens == len("<T>hi")
    assert fake_mlx.calls.sampler == [0.4]
    model, text, max_tokens, sampler = fake_mlx.calls.stream[0]
    assert (model, text, max_tokens, sampler) == ("MODEL", "<T>hi", 7, "SAMPLER")


def test_per_token_ms_are_inter_token_gaps_from_the_clock(fake_mlx, monkeypatch):
    from harness.runtimes import mlx_runtime

    ticks = iter([0.0, 1.0, 3.0, 6.0])  # generate() start, then one reading per token
    rt = MLXRuntime()
    rt.load("p")  # load() times itself with the real clock; patch only after it
    monkeypatch.setattr(mlx_runtime, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    res = rt.generate("hi")
    assert res.per_token_ms == [1000.0, 2000.0, 3000.0]
    assert res.ttft_ms == 1000.0


def test_defaults_and_tokenizer_reach_stream_generate(fake_mlx):
    rt = MLXRuntime()
    rt.load("p")
    rt.generate("hi")
    assert fake_mlx.calls.sampler == [0.0]
    assert fake_mlx.calls.stream[0][2] == 128
    assert fake_mlx.calls.stream_tokenizers == [fake_mlx.state.tok]


def test_chat_template_is_applied_when_present(fake_mlx):
    rt = MLXRuntime()
    rt.load("p")
    rt.generate("hi")
    assert fake_mlx.state.tok.templated == [[{"role": "user", "content": "hi"}]]


def test_raw_prompt_is_used_without_a_chat_template(fake_mlx):
    fake_mlx.state.tok = _Tok(None)
    rt = MLXRuntime()
    rt.load("p")
    res = rt.generate("hi")
    assert fake_mlx.calls.stream[0][1] == "hi"
    assert res.prompt_tokens == 2
    assert fake_mlx.state.tok.templated == []


def test_empty_stream_gives_empty_result_with_nan_stats(fake_mlx):
    fake_mlx.state.pieces = []
    rt = MLXRuntime()
    rt.load("p")
    res = rt.generate("hi")
    assert res.text == "" and res.generated_tokens == 0
    assert math.isnan(res.ttft_ms) and math.isnan(res.tpot_ms())
