"""Repo-id and gated-access checks for models/download.py (S3 #8), with a fake hub.

No test here touches the network. ``FakeApi`` stands in for ``huggingface_hub.HfApi``.
"""

from __future__ import annotations

import fnmatch
from types import SimpleNamespace

import pytest
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

from models import download as dl


def _exc(cls, message="boom"):
    # Hub errors need a live HTTP response to construct; isinstance is all the code uses.
    e = cls.__new__(cls)
    Exception.__init__(e, message)
    return e


class _Info:
    def __init__(self, gated=False, tags=("license:apache-2.0",)):
        self.gated = gated
        self.tags = list(tags)
        self.siblings = [SimpleNamespace(rfilename="model.safetensors", size=10)]


class FakeApi:
    """auth_check/model_info outcomes per repo id: an exception, or None for ok."""

    def __init__(self, outcomes, infos=None):
        self.outcomes = outcomes
        self.infos = infos or {}
        self.calls = []

    def auth_check(self, repo_id, token=None):
        self.calls.append(repo_id)
        out = self.outcomes.get(repo_id, _exc(RepositoryNotFoundError))
        if isinstance(out, Exception):
            raise out

    def model_info(self, repo_id, token=None, **_):
        return self.infos.get(repo_id, _Info())


def test_check_access_ok_records_gated_and_license():
    api = FakeApi({"a/b": None}, {"a/b": _Info(gated=False)})
    r = dl.check_access("a/b", api=api)
    assert (r.repo_id, r.status, r.gated) == ("a/b", "ok", False)
    assert "apache-2.0" in r.detail


def test_check_access_gated_when_auth_check_raises_gated():
    r = dl.check_access("a/b", api=FakeApi({"a/b": _exc(GatedRepoError)}))
    assert r.status == "gated"
    assert "https://huggingface.co/a/b" in r.detail


def test_check_access_not_found_says_not_authorized_too():
    r = dl.check_access("a/b", api=FakeApi({}))
    assert r.status == "not_found"
    assert "not found or not authorized" in r.detail


def test_check_access_other_error_keeps_message():
    r = dl.check_access("a/b", api=FakeApi({"a/b": RuntimeError("network down")}))
    assert r.status == "error"
    assert "network down" in r.detail


def _variant(repo_id="x/primary", fallbacks=()):
    return {"repo_id": repo_id, "fallback_repo_ids": list(fallbacks), "params_total_b": 8.0}


def test_resolve_repo_id_falls_back_and_says_so(monkeypatch, capsys):
    monkeypatch.setattr(dl, "get_variant", lambda name: _variant(fallbacks=["x/other"]))
    api = FakeApi({"x/other": None})
    repo_id, results = dl.resolve_repo_id("E4B", api=api)
    assert repo_id == "x/other"
    assert [r.status for r in results] == ["not_found", "ok"]
    assert "using fallback x/other" in capsys.readouterr().err


def test_resolve_repo_id_primary_ok_does_not_probe_fallbacks(monkeypatch):
    monkeypatch.setattr(dl, "get_variant", lambda name: _variant(fallbacks=["x/other"]))
    api = FakeApi({"x/primary": None})
    repo_id, _ = dl.resolve_repo_id("E4B", api=api)
    assert repo_id == "x/primary"
    assert api.calls == ["x/primary"]


def test_resolve_raises_naming_every_id(monkeypatch):
    monkeypatch.setattr(dl, "get_variant", lambda name: _variant(fallbacks=["x/other"]))
    with pytest.raises(dl.RepoUnavailableError) as ei:
        dl.resolve_repo_id("E4B", api=FakeApi({}))
    msg = str(ei.value)
    assert "x/primary" in msg and "x/other" in msg


def test_resolve_without_fallback_field_works(monkeypatch):
    monkeypatch.setattr(dl, "get_variant", lambda name: {"repo_id": "x/p"})
    repo_id, _ = dl.resolve_repo_id("E4B", api=FakeApi({"x/p": None}))
    assert repo_id == "x/p"


def test_patterns_match_real_e4b_file_list():
    files = [
        ".gitattributes", "chat_template.jinja", "config.json", "generation_config.json",
        "model.safetensors", "processor_config.json", "tokenizer.json", "tokenizer_config.json",
    ]
    kept = {f for f in files if any(fnmatch.fnmatch(f, p) for p in dl.ALLOW_PATTERNS)}
    assert "chat_template.jinja" in kept
    assert "processor_config.json" in kept
    assert "model.safetensors" in kept
    assert ".gitattributes" not in kept


def test_main_check_exit_codes(monkeypatch, capsys):
    reg = {"variants": {"E4B": _variant("x/e4b"), "31B": _variant("x/big")}}
    monkeypatch.setattr(dl, "load_registry", lambda: reg)
    monkeypatch.setattr(dl, "get_variant", lambda n: reg["variants"][n])
    # E4B ok, stretch variant missing: still exit 0, but the miss is reported.
    monkeypatch.setattr(dl, "_make_api", lambda: FakeApi({"x/e4b": None}))
    assert dl.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "31B" in out and "not_found" in out
    # E4B itself missing: exit 1.
    monkeypatch.setattr(dl, "_make_api", lambda: FakeApi({"x/big": None}))
    assert dl.main(["--check"]) == 1


def test_main_gated_error_exit_4_names_license_url(monkeypatch, capsys):
    monkeypatch.setattr(dl, "get_variant", lambda n: _variant("x/gate"))
    monkeypatch.setattr(dl, "load_registry", lambda: {"variants": {"E4B": _variant("x/gate")}})
    monkeypatch.setattr(dl, "_make_api", lambda: FakeApi({"x/gate": _exc(GatedRepoError)}))
    monkeypatch.setattr(dl, "_token", lambda: "t")
    assert dl.main(["--variant", "E4B"]) == 4
    assert "https://huggingface.co/x/gate" in capsys.readouterr().err


def test_main_repo_unavailable_exit_3(monkeypatch, capsys):
    monkeypatch.setattr(dl, "get_variant", lambda n: _variant("x/gone"))
    monkeypatch.setattr(dl, "load_registry", lambda: {"variants": {"E4B": _variant("x/gone")}})
    monkeypatch.setattr(dl, "_make_api", lambda: FakeApi({}))
    monkeypatch.setattr(dl, "_token", lambda: "t")
    assert dl.main(["--variant", "E4B"]) == 3
    assert "x/gone" in capsys.readouterr().err


def test_no_token_note_when_logged_in(monkeypatch, capsys):
    monkeypatch.setattr(dl, "_token", lambda: "cached-login")
    dl.print_token_note()
    assert capsys.readouterr().err == ""


def test_no_token_note_names_real_options_when_absent(monkeypatch, capsys):
    monkeypatch.setattr(dl, "_token", lambda: None)
    dl.print_token_note()
    err = capsys.readouterr().err
    assert "hf auth login" in err and "HF_TOKEN" in err and ".env" not in err


def test_download_wraps_gated_error_from_downloader(monkeypatch, tmp_path):
    monkeypatch.setattr(dl, "get_variant", lambda n: _variant("x/p"))
    monkeypatch.setattr(dl, "_token", lambda: "t")

    def boom(**_):
        raise _exc(GatedRepoError)

    with pytest.raises(dl.GatedAccessError) as ei:
        dl.download("E4B", model_dir=str(tmp_path), api=FakeApi({"x/p": None}), downloader=boom)
    assert "https://huggingface.co/x/p" in str(ei.value)


def test_download_passes_allow_patterns_and_token(monkeypatch, tmp_path):
    monkeypatch.setattr(dl, "get_variant", lambda n: _variant("x/p"))
    monkeypatch.setattr(dl, "_token", lambda: "t")
    seen = {}

    def fake(**kw):
        seen.update(kw)
        return kw["local_dir"]

    dl.download("E4B", model_dir=str(tmp_path), api=FakeApi({"x/p": None}), downloader=fake)
    assert seen["allow_patterns"] == dl.ALLOW_PATTERNS
    assert seen["repo_id"] == "x/p" and seen["token"] == "t"


def test_main_returns_4_when_downloader_hits_gated(monkeypatch, tmp_path):
    import huggingface_hub

    monkeypatch.setattr(dl, "get_variant", lambda n: _variant("x/p"))
    monkeypatch.setattr(dl, "load_registry", lambda: {"variants": {"E4B": _variant("x/p")}})
    monkeypatch.setattr(dl, "_make_api", lambda: FakeApi({"x/p": None}))
    monkeypatch.setattr(dl, "_token", lambda: "t")

    def boom(**_):
        raise _exc(GatedRepoError)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", boom)
    assert dl.main(["--variant", "E4B", "--model-dir", str(tmp_path)]) == 4


def test_check_access_model_info_failure_is_an_error_status():
    class Flaky(FakeApi):
        def model_info(self, *a, **k):
            raise RuntimeError("rate limited")

    r = dl.check_access("a/b", api=Flaky({"a/b": None}))
    assert r.status == "error" and "rate limited" in r.detail


def test_check_all_gated_mandatory_exits_1_and_gated_stretch_exits_0(monkeypatch, capsys):
    reg = {"variants": {"E4B": _variant("x/e4b"), "31B": _variant("x/big")}}
    monkeypatch.setattr(dl, "get_variant", lambda n: reg["variants"][n])
    monkeypatch.setattr(dl, "_token", lambda: "t")
    gated_big = FakeApi({"x/e4b": None, "x/big": _exc(GatedRepoError)})
    assert dl._check_all(reg, api=gated_big) == 0
    out = capsys.readouterr().out
    assert "31B" in out and "gated" in out and "31B: gated" not in out
    gated_e4b = FakeApi({"x/e4b": _exc(GatedRepoError), "x/big": None})
    assert dl._check_all(reg, api=gated_e4b) == 1


def test_gated_primary_does_not_try_fallbacks(monkeypatch):
    monkeypatch.setattr(dl, "get_variant", lambda n: _variant("x/p", fallbacks=["x/other"]))
    api = FakeApi({"x/p": _exc(GatedRepoError), "x/other": None})
    with pytest.raises(dl.GatedAccessError):
        dl.resolve_repo_id("E4B", api=api)
    assert api.calls == ["x/p"]
