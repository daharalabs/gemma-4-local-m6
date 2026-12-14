"""verify_local: compare a local weights folder with the hub's file list (S3 #61). No network."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from models import download as dl


def _sib(name, size):
    return SimpleNamespace(rfilename=name, size=size)


class HubApi:
    def __init__(self, siblings):
        self.siblings = siblings
        self.kwargs = None

    def auth_check(self, repo_id, token=None):
        return None

    def model_info(self, repo_id, token=None, **kw):
        self.kwargs = kw
        self.seen = (repo_id, token)
        return SimpleNamespace(gated=False, tags=[], siblings=self.siblings)


@pytest.fixture
def variant(monkeypatch):
    spec = {"repo_id": "x/p", "verified": True, "params_total_b": 1.0}
    monkeypatch.setattr(dl, "get_variant", lambda n: spec)
    monkeypatch.setattr(dl, "_token", lambda: None)


SIBS = [
    _sib(".gitattributes", 5),
    _sib("README.md", 7),
    _sib("chat_template.jinja", 10),
    _sib("config.json", 20),
    _sib("model.safetensors", 100),
]


def _write(tmp_path, files):
    d = tmp_path / "E4B"
    d.mkdir(exist_ok=True)
    for name, n in files.items():
        (d / name).write_bytes(b"0" * n)


def test_complete_download_is_ok(variant, tmp_path):
    _write(tmp_path, {"chat_template.jinja": 10, "config.json": 20, "model.safetensors": 100})
    r = dl.verify_local("E4B", model_dir=str(tmp_path), api=HubApi(SIBS))
    assert r.ok and r.missing_files == [] and r.mismatched_files == []
    assert r.local_bytes == r.expected_bytes == 130


def test_missing_chat_template_fails(variant, tmp_path):
    _write(tmp_path, {"config.json": 20, "model.safetensors": 100})
    r = dl.verify_local("E4B", model_dir=str(tmp_path), api=HubApi(SIBS))
    assert not r.ok and r.missing_files == ["chat_template.jinja"]


def test_truncated_file_fails_and_is_named(variant, tmp_path):
    _write(tmp_path, {"chat_template.jinja": 10, "config.json": 20, "model.safetensors": 60})
    r = dl.verify_local("E4B", model_dir=str(tmp_path), api=HubApi(SIBS))
    assert not r.ok
    assert r.mismatched_files == [("model.safetensors", 60, 100)]


def test_extra_local_files_are_ignored(variant, tmp_path):
    _write(tmp_path, {"chat_template.jinja": 10, "config.json": 20,
                      "model.safetensors": 100, "notes.txt": 3})
    assert dl.verify_local("E4B", model_dir=str(tmp_path), api=HubApi(SIBS)).ok


def test_missing_target_dir_reports_everything_missing(variant, tmp_path):
    r = dl.verify_local("E4B", model_dir=str(tmp_path), api=HubApi(SIBS))
    assert not r.ok and set(r.missing_files) == {
        "chat_template.jinja", "config.json", "model.safetensors"}


def test_file_without_hub_size_is_only_checked_for_presence(variant, tmp_path):
    api = HubApi([_sib("config.json", None)])
    _write(tmp_path, {"config.json": 3})
    assert dl.verify_local("E4B", model_dir=str(tmp_path), api=api).ok
    (tmp_path / "E4B" / "config.json").unlink()
    assert not dl.verify_local("E4B", model_dir=str(tmp_path), api=api).ok


def test_revision_is_forwarded_and_repo_id_can_be_pinned(variant, tmp_path):
    api = HubApi(SIBS)
    _write(tmp_path, {"chat_template.jinja": 10, "config.json": 20, "model.safetensors": 100})
    dl.verify_local("E4B", model_dir=str(tmp_path), revision="abc", repo_id="y/q", api=api)
    assert api.kwargs["revision"] == "abc" and api.kwargs["files_metadata"] is True


def test_main_verify_exit_codes(variant, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dl, "load_registry", lambda: {"variants": {"E4B": {}}})
    monkeypatch.setattr(dl, "_make_api", lambda: HubApi(SIBS))
    assert dl.main(["--verify", "--model-dir", str(tmp_path)]) == 5
    assert "missing" in capsys.readouterr().out.lower()
    _write(tmp_path, {"chat_template.jinja": 10, "config.json": 20, "model.safetensors": 100})
    assert dl.main(["--verify", "--model-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("E4B: ok") and "NOT ok" not in out


class NoAuthApi(HubApi):
    def auth_check(self, repo_id, token=None):
        raise AssertionError("auth_check must not run when repo_id is pinned")


def test_pinned_repo_id_skips_resolution_and_forwards_token(variant, tmp_path):
    api = NoAuthApi(SIBS)
    _write(tmp_path, {"chat_template.jinja": 10, "config.json": 20, "model.safetensors": 100})
    r = dl.verify_local("E4B", model_dir=str(tmp_path), repo_id="y/q", token="tok", api=api)
    assert r.ok and api.seen == ("y/q", "tok")


def test_directory_where_a_file_is_expected_counts_as_missing(variant, tmp_path):
    _write(tmp_path, {"chat_template.jinja": 10, "model.safetensors": 100})
    (tmp_path / "E4B" / "config.json").mkdir()
    r = dl.verify_local("E4B", model_dir=str(tmp_path), api=HubApi(SIBS))
    assert r.missing_files == ["config.json"]


def test_nested_hub_path_is_checked(variant, tmp_path):
    api = HubApi([_sib("sub/x.json", 4)])
    (tmp_path / "E4B" / "sub").mkdir(parents=True)
    (tmp_path / "E4B" / "sub" / "x.json").write_bytes(b"0000")
    assert dl.verify_local("E4B", model_dir=str(tmp_path), api=api).ok


def _cli(monkeypatch, api):
    monkeypatch.setattr(dl, "load_registry", lambda: {"variants": {"E4B": {}}})
    monkeypatch.setattr(dl, "_make_api", lambda: api)


def test_main_verify_prints_size_mismatch_and_forwards_revision(variant, tmp_path, monkeypatch,
                                                                capsys):
    api = HubApi(SIBS)
    _cli(monkeypatch, api)
    _write(tmp_path, {"chat_template.jinja": 10, "config.json": 20, "model.safetensors": 60})
    rc = dl.main(["--verify", "--revision", "abc", "--model-dir", str(tmp_path)])
    assert rc == 5
    assert "size mismatch: model.safetensors local 60 B, hub 100 B" in capsys.readouterr().out
    assert api.kwargs["revision"] == "abc"


def test_main_verify_repo_unavailable_exits_3(variant, tmp_path, monkeypatch, capsys):
    class Gone(HubApi):
        def auth_check(self, repo_id, token=None):
            from huggingface_hub.errors import RepositoryNotFoundError

            e = RepositoryNotFoundError.__new__(RepositoryNotFoundError)
            Exception.__init__(e, "nf")
            raise e

    _cli(monkeypatch, Gone(SIBS))
    assert dl.main(["--verify", "--model-dir", str(tmp_path)]) == 3
    assert "x/p" in capsys.readouterr().err


def test_main_verify_gated_exits_4(variant, tmp_path, monkeypatch, capsys):
    class Gated(HubApi):
        def auth_check(self, repo_id, token=None):
            from huggingface_hub.errors import GatedRepoError

            e = GatedRepoError.__new__(GatedRepoError)
            Exception.__init__(e, "g")
            raise e

    _cli(monkeypatch, Gated(SIBS))
    assert dl.main(["--verify", "--model-dir", str(tmp_path)]) == 4
    assert "https://huggingface.co/x/p" in capsys.readouterr().err


def test_main_verify_offline_exits_6_without_traceback(variant, tmp_path, monkeypatch, capsys):
    class Offline(HubApi):
        def auth_check(self, repo_id, token=None):
            raise ConnectionError("offline")

    _cli(monkeypatch, Offline(SIBS))
    assert dl.main(["--verify", "--model-dir", str(tmp_path)]) == 3  # resolve reports "error"
    assert "offline" in capsys.readouterr().err


def test_main_verify_hub_failure_after_resolve_exits_6(variant, tmp_path, monkeypatch, capsys):
    class Flaky(HubApi):
        def model_info(self, repo_id, token=None, **kw):
            if kw.get("files_metadata"):
                raise ConnectionError("dropped")
            return super().model_info(repo_id, token=token, **kw)

    _cli(monkeypatch, Flaky(SIBS))
    assert dl.main(["--verify", "--model-dir", str(tmp_path)]) == 6
    assert "dropped" in capsys.readouterr().err


def test_check_and_verify_are_mutually_exclusive(variant, monkeypatch):
    _cli(monkeypatch, HubApi(SIBS))
    with pytest.raises(SystemExit) as ei:
        dl.main(["--check", "--verify"])
    assert ei.value.code == 2
