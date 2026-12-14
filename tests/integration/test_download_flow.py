"""download() and main() end to end against a fake hub and a fake downloader."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from models import download as dl

pytestmark = pytest.mark.integration


class HubApi:
    def __init__(self, siblings):
        self.siblings = siblings
        self.info_kwargs = {}

    def auth_check(self, repo_id, token=None):
        return None

    def model_info(self, repo_id, token=None, **kw):
        if kw.get("files_metadata"):
            self.info_kwargs = {"token": token, **kw}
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


def test_short_pull_with_estimate_source_warns_below_half(one_variant, tmp_path, capsys):
    one_variant["params_total_b"] = 0.001  # BF16 estimate: 2,000,000 bytes
    api = HubApi([_sib("model.safetensors", None)])

    def fake(**kw):
        (tmp_path / "E4B").mkdir(exist_ok=True)
        (tmp_path / "E4B" / "model.safetensors").write_bytes(b"0" * 500_000)  # < half
        return kw["local_dir"]

    dl.download("E4B", model_dir=str(tmp_path), api=api, downloader=fake,
                disk_usage=_tiny_free(10**9))
    assert "BF16 estimate" in capsys.readouterr().err


def test_estimate_is_two_bytes_per_param_and_refuses_on_low_disk(one_variant, tmp_path):
    one_variant["params_total_b"] = 0.001  # 2,000,000 bytes at BF16; +10% = 2,200,000
    api = HubApi([_sib("model.safetensors", None)])
    with pytest.raises(dl.InsufficientDiskError) as ei:
        dl.download("E4B", model_dir=str(tmp_path), api=api, downloader=lambda **kw: None,
                    disk_usage=_tiny_free(1))
    assert ei.value.needed == 2_200_000


def test_revision_and_token_reach_the_hub_size_call(one_variant, tmp_path):
    api = HubApi([_sib("model.safetensors", 10)])
    dl.download("E4B", model_dir=str(tmp_path), revision="abc", api=api,
                downloader=lambda **kw: kw["local_dir"], disk_usage=_tiny_free(10**9))
    assert api.info_kwargs["revision"] == "abc" and api.info_kwargs["token"] == "t"


def test_disk_check_measures_the_model_target_dir(one_variant, tmp_path):
    seen = []

    def usage(path):
        seen.append(path)
        return SimpleNamespace(total=10**9, used=0, free=10**9)

    dl.download("E4B", model_dir=str(tmp_path), api=HubApi([_sib("model.safetensors", 10)]),
                downloader=lambda **kw: kw["local_dir"], disk_usage=usage)
    assert seen == [str(tmp_path / "E4B")]


def test_cache_metadata_does_not_mask_a_missing_small_file(one_variant, tmp_path, capsys):
    api = HubApi([_sib("model.safetensors", 1000), _sib("processor_config.json", 100)])

    def fake(**kw):
        d = tmp_path / "E4B"
        (d / ".cache" / "huggingface" / "download").mkdir(parents=True)
        (d / "model.safetensors").write_bytes(b"0" * 1000)
        (d / ".cache" / "huggingface" / "download" / "m.metadata").write_bytes(b"m" * 500)
        return kw["local_dir"]  # processor_config.json is missing

    dl.download("E4B", model_dir=str(tmp_path), api=api, downloader=fake,
                disk_usage=_tiny_free(10**9))
    assert "incomplete" in capsys.readouterr().err
