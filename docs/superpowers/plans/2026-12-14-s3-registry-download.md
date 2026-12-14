# S3 Registry + Download Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox syntax. Each task is one issue → branch → PR under the CLAUDE.md PR loop.

**Goal:** Confirm every registry HF repo id and gated access, make the downloader refuse when the disk is too small, and download the E4B weights locally (never committed).

**Architecture:** `models/download.py` gains injectable hub access (`api` and `downloader` parameters, `huggingface_hub` imported lazily) so every test mocks the hub. The registry gains an optional `fallback_repo_ids` list. Sizes come from the hub's own file metadata, not from a BF16 estimate.

**Tech Stack:** Python 3.12, `huggingface_hub>=0.24` (already core), pytest, PyYAML.

**Spec:** `docs/superpowers/specs/2026-12-14-m6-capstone-design.md` §3 (disk ~262 GB, E4B mandatory), §6 row S3, §9 (fallback paragraph).

## Global Constraints

- Never read, print or grep `.env`. Auth comes from the process `HF_TOKEN` or the cached `hf auth login`; never echo either.
- Honesty rule: a repo id is `verified: true` only after a hub metadata read, with a FACTS citation and read date. Sizes are [MEASURE] (from hub metadata or local files), never typed in by hand.
- Weights are git-ignored (`models/weights/`, confirmed). Nothing downloaded is committed.
- Drift test: write weight sizes as "24 GB" (with a space); no "M4", "273", "24GB" outside historical markers.
- Coverage ratchet: any PR that adds tests sets `fail_under` and `BASELINE_COVERAGE_FLOOR` together to `floor(total %)`.
- New `os.environ` names must appear in `.env.example` (`tests/regression/test_env_example.py`). This plan adds none.

## Review Focus

- A gated repo whose license is not accepted gives a clear "accept the license at <url>" message, not a raw traceback.
- A 404 repo id falls through to the next fallback id and says so; with none left it fails and names every id tried.
- Free disk below the expected download (plus 10% margin) refuses before any byte is fetched; a partial earlier download is counted, not double-counted.
- `HF_TOKEN` unset but logged in via `hf auth login` must not print the "not set" note.
- Hub metadata with missing file sizes (None) falls back to the BF16 estimate and says so.

---

### Task 1: Verify repo ids and gated access (issue #8)

**Files:** Modify `models/download.py`, `models/registry.yaml`, `FACTS.md`, `tests/unit/test_registry.py`; Create `tests/unit/test_download_access.py`.

**Interfaces:**
- Produces: `check_access(repo_id: str, api=None, token: str | None = None) -> AccessResult` where `AccessResult(repo_id, status, detail)` and `status` is `"ok" | "gated" | "not_found" | "error"`; `resolve_repo_id(variant: str, api=None, token=None) -> tuple[str, list[AccessResult]]` (tries `repo_id` then each `fallback_repo_ids`, returns the first `ok`, raises `RepoUnavailableError` listing all results).
- Produces: CLI `--check` (all variants, prints one status line each, exit 1 if any variant has no accessible id).

- [ ] Write `test_check_access_*` with a fake `api` object: `ok` (model_info returns), `gated` (raises `GatedRepoError`), `not_found` (`RepositoryNotFoundError`), `error` (other exception, message kept). Run: expect FAIL (names undefined).
- [ ] Write `test_resolve_repo_id_falls_back_and_says_so` (first 404, second ok → returns second, result list has both) and `test_resolve_raises_naming_every_id`. Expect FAIL.
- [ ] Implement `check_access` via `api.model_info(repo_id, token=token)` and `resolve_repo_id`; import hub exceptions lazily. Registry loader treats a missing `fallback_repo_ids` as `[]`.
- [ ] Write `test_gated_message_names_license_url` (message contains `https://huggingface.co/<repo_id>`). Implement. Run `pytest tests/unit/test_download_access.py`; expect PASS.
- [ ] Replace the stale `.env` hint at `models/download.py` (~line 97): print the note only when `huggingface_hub.get_token()` returns nothing, and say "run `hf auth login` or export HF_TOKEN". Test `test_no_note_when_logged_in` (monkeypatch `get_token`). Fix README lines 120 and 167 the same way (website text is S10).
- [ ] Real read-only run: `python -m models.download --check`. For each id that returns `ok`, set `verified: true` in the registry, add `fallback_repo_ids` only for ids the hub confirmed, add FACTS [C22] "Hugging Face model_info, read 2026-12-14", and update `test_only_moe_id_is_marked_verified` to match what the hub said. If E4B's id is gated and the license is not accepted, stop and report to Sourav (the license acceptance is theirs to do).
- [ ] `ruff check . && pytest --cov`, ratchet floor if it rose, commit, PR `feat(models): verify HF repo ids and gated access`, `Closes #8`.

### Task 2: Free-disk check and mocked-hub tests (issue #9)

**Files:** Modify `models/download.py`; Create `tests/unit/test_download_size.py`, `tests/integration/test_download_flow.py`.

**Interfaces:**
- Consumes: `resolve_repo_id` from Task 1.
- Produces: `expected_download_bytes(repo_id, api=None, token=None, revision=None) -> tuple[int, str]` (bytes and source `"hub"` or `"bf16-estimate"`); `ensure_free_space(needed_bytes: int, target: str, already_bytes: int = 0, margin: float = 0.10, disk_usage=shutil.disk_usage) -> None` raising `InsufficientDiskError(needed, free)`; `download(variant, model_dir=None, revision=None, *, api=None, downloader=None, disk_usage=shutil.disk_usage) -> str`.

- [ ] Write `test_expected_bytes_sums_matching_files` (fake `model_info(files_metadata=True)` siblings, only files matching the existing `allow_patterns` counted) and `test_expected_bytes_falls_back_when_size_none`. Expect FAIL.
- [ ] Write `test_ensure_free_space_refuses` (free = needed → raises because of the 10% margin), `test_ensure_free_space_counts_partial_download` (`already_bytes` subtracted), `test_ensure_free_space_ok`. Expect FAIL.
- [ ] Implement the three functions. `allow_patterns` becomes a module constant used by both the size sum and `downloader`.
- [ ] Integration test `test_download_refuses_before_fetching`: fake `downloader` records calls; with tiny fake free space assert it is never called and `InsufficientDiskError` surfaces as exit code 2 from `main()` with a message in stderr. Expect FAIL, then implement `main()` handling.
- [ ] Integration test `test_download_happy_path_mocked`: fake downloader writes small files; assert the post-download size report and that the below-half warning still fires for a short pull.
- [ ] `ruff check . && pytest --cov`, ratchet, commit, PR `feat(models): free-disk check and mocked-hub tests`, `Closes #9`.

### Task 3: Download E4B and verify (issue #10)

**Files:** Modify `models/download.py`; Create `tests/hardware/test_e4b_weights.py` (marker `hardware`, skipped by default); Modify `docs/HANDOFF.md`, `docs/ROADMAP.md`.

**Interfaces:**
- Consumes: `expected_download_bytes`, `download`.
- Produces: `verify_local(variant, model_dir=None, api=None, token=None) -> VerifyResult(ok, local_bytes, expected_bytes, missing_files, extra_files)`; CLI `--verify`.

- [ ] Write unit tests for `verify_local` with a temp dir and a fake hub: complete → ok; a file missing → listed; a truncated file (size mismatch) → not ok. Expect FAIL, implement, expect PASS.
- [ ] Write the `hardware` test that runs `verify_local("E4B")` against the real local copy (skipped in CI by the default `-m 'not hardware'`).
- [ ] PR 1 of this task: code and tests, `feat(models): verify local weights against hub metadata`, `Closes #10` is held back to PR 2. Review loop as usual.
- [ ] Real run (Sourav's disk, after the disk check passes): `python -m models.download --variant E4B`, then `python -m models.download --variant E4B --verify`, then `pytest -m hardware tests/hardware/test_e4b_weights.py`. Confirm `git status` shows no weights. Record the measured size and the command in the PR body as [MEASURE].
- [ ] Last PR (`docs: S3 handoff`, `Closes #10`): update `docs/HANDOFF.md` (State: S3 complete, next S4 issue #11; new gotchas) and `docs/ROADMAP.md` (#8-#10 done with PR numbers). Stop. Do not start S4.

## Self-review notes

- Spec coverage: gated ids and `HF_TOKEN` (Task 1), size check (Task 2), E4B download (Task 3), fallback sentence in §9 (Task 1). The spec has no explicit free-disk rule; Task 2's 10% margin is a ruling, ledgered.
- Types: `resolve_repo_id` returns the id string consumed by `download`; `expected_download_bytes` source string is printed, never branched on elsewhere.
- Not covered here (deferred, recorded in HANDOFF): the stale website `HF_TOKEN` text (S10), pre-quantized `mlx-community` cross-check (S5).
