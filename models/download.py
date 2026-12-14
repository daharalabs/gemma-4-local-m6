"""Pull a Gemma 4 variant from Hugging Face and sanity-check its size.

Reads the variant from ``registry.yaml``, downloads it into ``MODEL_DIR``, and checks
the downloaded size against the hub's own file sizes (BF16 from the parameter count only
as a fallback when the hub lists no sizes) and refuses to start when free disk is too small.

Auth: ``huggingface_hub`` uses ``HF_TOKEN`` from the process environment, else the login
cached by ``hf auth login``. Nothing here reads ``.env`` and no token is stored in the repo.
The Gemma 4 repos are not gated (FACTS [C22]), so a token is optional for them; a repo that
is gated gets a clear "accept the license at <url>" message, not a traceback.

Exit codes: 0 ok; 1 ``--check`` found no reachable id for E4B; 2 not enough free disk (also
argparse usage errors); 3 no reachable repo id; 4 gated repo; 5 ``--verify`` found missing or
truncated files; 6 ``--verify`` could not reach the hub. ``--check`` and ``--verify`` exclude
each other.

A registry entry with ``verified: false`` has an id that was not read from a source; this
script prints a warning and asks you to confirm it. ``python -m models.download --check``
probes every id on the hub (read-only) and lists any fallback it would use.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import shutil
import sys
from dataclasses import dataclass

from . import get_variant, load_registry

# Everything a runtime needs: weights, configs, tokenizer, the chat template (*.jinja).
ALLOW_PATTERNS = [
    "*.safetensors", "*.json", "*.model", "*.txt", "*.jinja", "tokenizer*",
]

MANDATORY_VARIANT = "E4B"


@dataclass(frozen=True)
class AccessResult:
    repo_id: str
    status: str  # "ok" | "gated" | "not_found" | "error"
    detail: str
    gated: bool | None = None


class RepoUnavailableError(RuntimeError):
    """No registry id (primary or fallback) is reachable."""


class InsufficientDiskError(RuntimeError):
    """Free disk is below what the download needs (with margin)."""

    def __init__(self, needed: int, free: int, target: str = "", already: int = 0):
        self.needed, self.free = needed, free
        where = f" on the volume of {target}" if target else ""
        resumed = f" ({already / 1e9:.1f} GB is already in the target)" if already else ""
        super().__init__(
            f"not enough free disk{where}: {needed / 1e9:.1f} GB still needed (including a "
            f"safety margin){resumed}, {free / 1e9:.1f} GB free. Free some space or point "
            "--model-dir at a bigger disk."
        )


class GatedAccessError(RuntimeError):
    """The repo is gated and this account has not been granted access."""


def _license_url(repo_id: str) -> str:
    return f"https://huggingface.co/{repo_id}"


def _token() -> str | None:
    from huggingface_hub import get_token

    return get_token()


def _make_api():
    from huggingface_hub import HfApi

    return HfApi()


def print_token_note() -> None:
    """Say how to authenticate, only when no token is found (env or cached login)."""
    if not _token():
        print(
            "[note] No Hugging Face token found. The Gemma 4 repos are public, so this is "
            "fine for them; for a gated repo run `hf auth login` or export HF_TOKEN.",
            file=sys.stderr,
        )


def check_access(repo_id: str, api=None, token: str | None = None) -> AccessResult:
    """Probe ``repo_id`` with ``auth_check`` (``model_info`` succeeds for gated repos)."""
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    api = api or _make_api()
    try:
        api.auth_check(repo_id, token=token)
        info = api.model_info(repo_id, token=token)
    except GatedRepoError:  # a subclass of RepositoryNotFoundError: test it first
        return AccessResult(
            repo_id, "gated",
            f"gated: accept the license at {_license_url(repo_id)} and retry", True,
        )
    except RepositoryNotFoundError:
        return AccessResult(repo_id, "not_found", "repo not found or not authorized")
    except Exception as e:  # noqa: BLE001 - report any hub/network failure verbatim
        return AccessResult(repo_id, "error", f"{type(e).__name__}: {e}")
    licenses = [t for t in getattr(info, "tags", []) if str(t).startswith("license:")]
    return AccessResult(
        repo_id, "ok", f"gated={info.gated} {' '.join(licenses)}".strip(), bool(info.gated)
    )


def resolve_repo_id(
    variant: str, api=None, token: str | None = None
) -> tuple[str, list[AccessResult]]:
    """First reachable id among ``repo_id`` and ``fallback_repo_ids``; says when it falls back."""
    spec = get_variant(variant)
    candidates = [spec["repo_id"], *spec.get("fallback_repo_ids", [])]
    results: list[AccessResult] = []
    for i, repo_id in enumerate(candidates):
        r = check_access(repo_id, api=api, token=token)
        results.append(r)
        if r.status == "ok":
            if i > 0:
                print(f"[note] {variant}: using fallback {repo_id} "
                      f"({candidates[0]} unavailable)", file=sys.stderr)
            return repo_id, results
        if r.status == "gated":  # gated is a permission problem: a fallback id would not fix it
            raise GatedAccessError(f"{variant}: {r.detail}")
    tried = "; ".join(f"{r.repo_id} -> {r.status} ({r.detail})" for r in results)
    raise RepoUnavailableError(f"{variant}: no reachable repo id. Tried: {tried}")


def expected_full_gb(params_billions: float) -> float:
    """BF16 weight memory in GB (2 bytes/param), the fallback yardstick for a size check."""
    return params_billions * 2.0


def dir_size_bytes(path: str, include_cache: bool = True) -> int:
    """Bytes under ``path``. With ``include_cache`` the ``.cache/huggingface/download/*.incomplete``
    partials count (a resumed pull does not fetch those bytes again, so they are already
    downloaded). Without it the top-level ``.cache`` (hub metadata, not payload) is skipped."""
    total = 0
    for root, dirs, files in os.walk(path):
        if not include_cache and root == path:
            dirs[:] = [d for d in dirs if d != ".cache"]
        for name in files:
            fp = os.path.join(root, name)
            if os.path.exists(fp):
                total += os.path.getsize(fp)
    return total


def expected_download_bytes(
    repo_id: str,
    estimate_bytes: int,
    api=None,
    token: str | None = None,
    revision: str | None = None,
) -> tuple[int, str]:
    """Bytes the pull will fetch: the hub's own file sizes for files matching
    ``ALLOW_PATTERNS`` (source ``"hub"``), or ``estimate_bytes`` (source ``"bf16-estimate"``)
    when no file matches or any matching file lacks a size (all or nothing)."""
    api = api or _make_api()
    info = api.model_info(repo_id, revision=revision, token=token, files_metadata=True)
    sizes = [
        f.size
        for f in info.siblings or []
        if any(fnmatch.fnmatch(f.rfilename, pat) for pat in ALLOW_PATTERNS)
    ]
    if not sizes or any(sz is None for sz in sizes):
        return estimate_bytes, "bf16-estimate"
    return sum(sizes), "hub"


def ensure_free_space(
    expected_bytes: int,
    target: str,
    already_bytes: int = 0,
    margin: float = 0.10,
    disk_usage=None,
) -> None:
    """Refuse when ``free < (expected_bytes - already_bytes) * (1 + margin)``."""
    free = (disk_usage or shutil.disk_usage)(target).free
    needed = int(max(expected_bytes - already_bytes, 0) * (1 + margin))
    if free < needed:
        raise InsufficientDiskError(needed, free, target, already_bytes)


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    local_bytes: int
    expected_bytes: int
    missing_files: list
    mismatched_files: list  # (name, local_bytes, expected_bytes)


def verify_local(
    variant: str,
    model_dir: str | None = None,
    revision: str | None = None,
    repo_id: str | None = None,
    api=None,
    token: str | None = None,
) -> VerifyResult:
    """Compare ``<model_dir>/<variant>`` with the hub's file list, file by file.

    Every file matching ``ALLOW_PATTERNS`` must exist with the hub's exact size (a file the
    hub lists without a size is only checked for presence). Extra local files are ignored.
    """
    api = api or _make_api()
    token = token or _token()
    if repo_id is None:
        repo_id, _ = resolve_repo_id(variant, api=api, token=token)
    info = api.model_info(repo_id, revision=revision, token=token, files_metadata=True)
    target = os.path.join(model_dir or os.environ.get("MODEL_DIR", "./models/weights"), variant)
    missing, mismatched, local, expected = [], [], 0, 0
    for f in info.siblings or []:
        if not any(fnmatch.fnmatch(f.rfilename, pat) for pat in ALLOW_PATTERNS):
            continue
        expected += f.size or 0
        path = os.path.join(target, f.rfilename)
        if not os.path.isfile(path):
            missing.append(f.rfilename)
            continue
        got = os.path.getsize(path)
        local += got
        if f.size is not None and got != f.size:
            mismatched.append((f.rfilename, got, f.size))
    return VerifyResult(not missing and not mismatched, local, expected, missing, mismatched)


def download(
    variant: str,
    model_dir: str | None = None,
    revision: str | None = None,
    *,
    api=None,
    downloader=None,
    disk_usage=None,
) -> str:
    """Download ``variant`` into ``model_dir`` and return the local path."""
    from huggingface_hub.errors import GatedRepoError

    if downloader is None:
        from huggingface_hub import snapshot_download as downloader

    spec = get_variant(variant)
    token = _token()
    repo_id, _ = resolve_repo_id(variant, api=api, token=token)
    if not spec.get("verified", False):
        print(
            f"[warn] {variant}: repo id {repo_id!r} is not citation-verified. "
            "Run `python -m models.download --check` and confirm it on Hugging Face.",
            file=sys.stderr,
        )

    model_dir = model_dir or os.environ.get("MODEL_DIR", "./models/weights")
    target = os.path.join(model_dir, variant)
    os.makedirs(target, exist_ok=True)

    want_est = int(expected_full_gb(spec["params_total_b"]) * 1_000_000_000)
    want, source = expected_download_bytes(
        repo_id, want_est, api=api, token=token, revision=revision
    )
    print(f"Expected download {want / 1e9:.1f} GB (size source: {source})")
    ensure_free_space(want, target, dir_size_bytes(target), disk_usage=disk_usage)

    print(f"Downloading {repo_id} -> {target}")
    try:
        local = downloader(
            repo_id=repo_id,
            revision=revision,
            local_dir=target,
            token=token,
            allow_patterns=ALLOW_PATTERNS,
        )
    except GatedRepoError as e:
        raise GatedAccessError(
            f"{variant}: gated: accept the license at {_license_url(repo_id)} and retry"
        ) from e

    got = dir_size_bytes(local, include_cache=False)
    print(f"Downloaded {got / 1e9:.1f} GB (expected {want / 1e9:.1f} GB, source: {source})")
    short = got < want if source == "hub" else got < 0.5 * want
    if short:
        print(
            "[warn] downloaded size is below what the hub lists: the pull is incomplete"
            if source == "hub"
            else "[warn] downloaded size is well below the BF16 estimate. Either the pull is "
            "incomplete or the repo ships a pre-quantized checkpoint. Check before benchmarking.",
            file=sys.stderr,
        )
    return local


def _check_all(reg: dict, api=None) -> int:
    """Print one line per variant; exit 1 only if the mandatory variant is unreachable."""
    api = api or _make_api()
    token = _token()
    mandatory_ok = False
    for name in reg["variants"]:
        try:
            repo_id, results = resolve_repo_id(name, api=api, token=token)
            r = results[-1]
            print(f"  {name:<8} {repo_id:<28} {r.status}  {r.detail}")
            mandatory_ok |= name == MANDATORY_VARIANT
        except (RepoUnavailableError, GatedAccessError) as e:
            status = "gated" if isinstance(e, GatedAccessError) else "not_found"
            detail = str(e).removeprefix(f"{name}: ")
            print(f"  {name:<8} {get_variant(name)['repo_id']:<28} {status}  {detail}")
    return 0 if mandatory_ok else 1


def main(argv: list[str] | None = None) -> int:
    reg = load_registry()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", default=os.environ.get("GEMMA_VARIANT", MANDATORY_VARIANT),
                   choices=sorted(reg["variants"]),
                   help="Which Gemma 4 variant to pull.")
    p.add_argument("--model-dir", default=None, help="Where to store weights (default $MODEL_DIR).")
    p.add_argument("--revision", default=None, help="Optional HF revision/commit to pin.")
    p.add_argument("--list", action="store_true", help="List the variants and exit.")
    p.add_argument("--check", action="store_true",
                   help="Probe every registry id on the hub (read-only) and exit.")
    p.add_argument("--verify", action="store_true",
                   help="Compare the local weights with the hub's file list and exit "
                        "(0 ok, 5 missing or truncated files).")
    args = p.parse_args(argv)

    if args.list:
        for name, spec in reg["variants"].items():
            verified = "verified" if spec.get("verified") else "UNVERIFIED id"
            print(
                f"  {name:<8} {spec['repo_id']:<28} {spec['params_total_b']}B total  [{verified}]"
            )
        return 0

    if args.check and args.verify:
        p.error("--check and --verify are mutually exclusive")

    if args.check:
        return _check_all(reg)

    if args.verify:
        print_token_note()
        try:
            r = verify_local(args.variant, model_dir=args.model_dir, revision=args.revision)
        except RepoUnavailableError as e:
            print(f"[error] {e}", file=sys.stderr)
            return 3
        except GatedAccessError as e:
            print(f"[error] {e}", file=sys.stderr)
            return 4
        except Exception as e:  # noqa: BLE001 - offline or hub failure: say so, not a traceback
            print(f"[error] could not read the hub's file list: {type(e).__name__}: {e}",
                  file=sys.stderr)
            return 6
        print(f"{args.variant}: {'ok' if r.ok else 'NOT ok'}  local {r.local_bytes} B, "
              f"hub lists {r.expected_bytes} B")
        for name in r.missing_files:
            print(f"  missing: {name}")
        for name, got, want in r.mismatched_files:
            print(f"  size mismatch: {name} local {got} B, hub {want} B")
        return 0 if r.ok else 5

    print_token_note()
    try:
        download(args.variant, model_dir=args.model_dir, revision=args.revision)
    except RepoUnavailableError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 3
    except GatedAccessError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 4
    except InsufficientDiskError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
