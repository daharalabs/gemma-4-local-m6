"""download() and main() end to end against a fake hub and a fake downloader."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from models import download as dl

pytestmark = pytest.mark.integration


class HubApi:
    def __init__(self, siblings):
        self.siblings = siblings

    def auth_check(self, repo_id, token=None):
        return None

    def model_info(self, repo_id, token=None, **kw):
        return SimpleNamespace(gated=False, tags=["license:apache-2.0"], siblings=self.siblings)


def _sib(name, size):
    return SimpleNamespace(rfilename=name, size=size)


@pytest.fixture
def one_variant(monkeypatch):
    spec = {"repo_id": "x/p", "verified": True, "params_total_b": 0.000001}
    monkeypatch.setattr(dl, "get_variant", lambda n: spec)
    monkeypatch.setattr(dl, "load_registry", lambda: {"variants": {"E4B": spec}})
    monkeypatch.setattr(dl, "_token", lambda: "t")
    return spec


def _tiny_free(free):
    return lambda path: SimpleNamespace(total=free * 10, used=0, free=free)


def test_download_refuses_before_fetching(one_variant, tmp_path):
    calls = []
    api = HubApi([_sib("model.safetensors", 10_000)])
    with pytest.raises(dl.InsufficientDiskError):
        dl.download(
            "E4B", model_dir=str(tmp_path), api=api,
            downloader=lambda **kw: calls.append(kw), disk_usage=_tiny_free(100),
        )
    assert calls == []


def test_main_returns_2_and_explains_on_low_disk(one_variant, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dl, "_make_api", lambda: HubApi([_sib("model.safetensors", 10_000)]))
    monkeypatch.setattr(dl.shutil, "disk_usage", _tiny_free(100))
    called = []
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: called.append(kw))
    assert dl.main(["--model-dir", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert "free" in err and "needed" in err
    assert called == []


def test_download_happy_path_reports_size_source(one_variant, tmp_path, capsys):
    api = HubApi([_sib("model.safetensors", 1000), _sib("config.json", 24)])

    def fake(**kw):
        (tmp_path / "E4B").mkdir(exist_ok=True)
        (tmp_path / "E4B" / "model.safetensors").write_bytes(b"0" * 1000)
        (tmp_path / "E4B" / "config.json").write_bytes(b"0" * 24)
        return kw["local_dir"]

    local = dl.download(
        "E4B", model_dir=str(tmp_path), api=api, downloader=fake,
        disk_usage=_tiny_free(10**9),
    )
    assert local.endswith("E4B")
    out = capsys.readouterr()
    assert "size source: hub" in out.out
    assert "incomplete" not in out.err


def test_short_pull_warns_against_exact_hub_bytes(one_variant, tmp_path, capsys):
    api = HubApi([_sib("model.safetensors", 1000)])

    def fake(**kw):
        (tmp_path / "E4B").mkdir(exist_ok=True)
        (tmp_path / "E4B" / "model.safetensors").write_bytes(b"0" * 900)
        return kw["local_dir"]

    dl.download("E4B", model_dir=str(tmp_path), api=api, downloader=fake,
                disk_usage=_tiny_free(10**9))
    assert "incomplete" in capsys.readouterr().err


def test_bf16_estimate_source_is_printed(one_variant, tmp_path, capsys):
    api = HubApi([_sib("model.safetensors", None)])
    dl.download("E4B", model_dir=str(tmp_path), api=api,
                downloader=lambda **kw: kw["local_dir"], disk_usage=_tiny_free(10**9))
    assert "size source: bf16-estimate" in capsys.readouterr().out


def test_resume_counts_bytes_already_in_target(one_variant, tmp_path):
    # 900 of 1000 bytes are already on disk: only 100 (+10%) must fit, so 111 free is enough.
    (tmp_path / "E4B").mkdir()
    (tmp_path / "E4B" / "model.safetensors").write_bytes(b"0" * 900)
    api = HubApi([_sib("model.safetensors", 1000)])
    calls = []
    dl.download("E4B", model_dir=str(tmp_path), api=api,
                downloader=lambda **kw: calls.append(kw) or kw["local_dir"],
                disk_usage=_tiny_free(111))
    assert len(calls) == 1
    with pytest.raises(dl.InsufficientDiskError):
        dl.download("E4B", model_dir=str(tmp_path), api=api,
                    downloader=lambda **kw: calls.append(kw), disk_usage=_tiny_free(109))
