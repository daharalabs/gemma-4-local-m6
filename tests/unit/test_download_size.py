"""Expected-size and free-disk checks for models/download.py (S3 #9). No network."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from models import download as dl


def _sib(name, size):
    return SimpleNamespace(rfilename=name, size=size)


class HubApi:
    """Fake HfApi: every repo is reachable and ships ``siblings``."""

    def __init__(self, siblings):
        self.siblings = siblings
        self.model_info_kwargs = None

    def auth_check(self, repo_id, token=None):
        return None

    def model_info(self, repo_id, token=None, **kw):
        self.model_info_kwargs = kw
        return SimpleNamespace(gated=False, tags=["license:apache-2.0"], siblings=self.siblings)


E4B_FILES = [
    _sib(".gitattributes", 1570),
    _sib("chat_template.jinja", 18569),
    _sib("config.json", 5145),
    _sib("model.safetensors", 15992595884),
    _sib("README.md", 9999),
]


def test_expected_bytes_sums_only_matching_files():
    api = HubApi(E4B_FILES)
    n, source = dl.expected_download_bytes("x/p", estimate_bytes=1, api=api)
    assert source == "hub"
    assert n == 18569 + 5145 + 15992595884
    assert api.model_info_kwargs["files_metadata"] is True


def test_expected_bytes_passes_revision():
    api = HubApi(E4B_FILES)
    dl.expected_download_bytes("x/p", estimate_bytes=1, api=api, revision="abc")
    assert api.model_info_kwargs["revision"] == "abc"


def test_expected_bytes_falls_back_when_any_size_none():
    api = HubApi([_sib("model.safetensors", 100), _sib("config.json", None)])
    n, source = dl.expected_download_bytes("x/p", estimate_bytes=777, api=api)
    assert (n, source) == (777, "bf16-estimate")


def test_expected_bytes_falls_back_when_no_file_matches():
    api = HubApi([_sib("README.md", 5)])
    assert dl.expected_download_bytes("x/p", estimate_bytes=9, api=api) == (9, "bf16-estimate")


def _usage(free, seen=None):
    def usage(path):
        if seen is not None:
            seen.append(path)
        return SimpleNamespace(total=free * 10, used=0, free=free)

    return usage


def test_ensure_free_space_refuses_when_free_equals_needed():
    # Margin 10%: free == expected is not enough.
    with pytest.raises(dl.InsufficientDiskError) as ei:
        dl.ensure_free_space(1000, ".", disk_usage=_usage(1000))
    assert ei.value.needed == 1100 and ei.value.free == 1000


def test_ensure_free_space_ok_with_margin():
    dl.ensure_free_space(1000, ".", disk_usage=_usage(1100))


def test_ensure_free_space_counts_partial_download():
    dl.ensure_free_space(1000, ".", already_bytes=900, disk_usage=_usage(111))
    with pytest.raises(dl.InsufficientDiskError):
        dl.ensure_free_space(1000, ".", already_bytes=900, disk_usage=_usage(109))


def test_ensure_free_space_nothing_needed_when_already_complete():
    dl.ensure_free_space(1000, ".", already_bytes=5000, disk_usage=_usage(0))


def test_insufficient_disk_message_is_human_readable():
    msg = str(dl.InsufficientDiskError(16_000_000_000, 2_000_000_000))
    assert "16.0 GB" in msg and "2.0 GB" in msg


def test_dir_size_bytes_includes_incomplete_cache_files(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"x" * 10)
    cache = tmp_path / ".cache" / "huggingface" / "download"
    cache.mkdir(parents=True)
    (cache / "a.incomplete").write_bytes(b"y" * 5)
    assert dl.dir_size_bytes(str(tmp_path)) == 15


def test_ensure_free_space_measures_the_target_path():
    seen = []
    dl.ensure_free_space(10, "/some/target", disk_usage=_usage(10**9, seen))
    assert seen == ["/some/target"]


def test_insufficient_disk_message_names_target_and_resume():
    msg = str(dl.InsufficientDiskError(3_200_000_000, 1_000_000_000, "/w/E4B", 12_800_000_000))
    assert "/w/E4B" in msg and "12.8 GB is already" in msg


def test_dir_size_can_skip_cache_metadata(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"x" * 10)
    cache = tmp_path / ".cache" / "huggingface" / "download"
    cache.mkdir(parents=True)
    (cache / "a.metadata").write_bytes(b"m" * 100)
    assert dl.dir_size_bytes(str(tmp_path)) == 110
    assert dl.dir_size_bytes(str(tmp_path), include_cache=False) == 10


def test_expected_bytes_tolerates_missing_siblings_list():
    api = HubApi(None)
    assert dl.expected_download_bytes("x/p", estimate_bytes=5, api=api) == (5, "bf16-estimate")
