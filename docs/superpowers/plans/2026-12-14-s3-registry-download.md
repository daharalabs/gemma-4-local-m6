# S3 Registry + Download Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox syntax. Each task is one issue → branch → PR under the CLAUDE.md PR loop.

**Goal:** Confirm every registry HF repo id and gated access, make the downloader refuse when the disk is too small, and download the E4B weights locally (never committed).

**Architecture:** `models/download.py` gains injectable hub access (`api` and `downloader` parameters, `huggingface_hub` imported lazily) so every test mocks the hub. The registry gains an optional `fallback_repo_ids` list. Sizes come from the hub's own file metadata, not from a BF16 estimate.

**Tech Stack:** Python 3.12, `huggingface_hub>=0.34` (already core; was `>=0.24`, a `>=1.0` bump in PR #59 was reverted to `>=0.34` because `transformers<5.0` caps the hub below 1.0), pytest, PyYAML.

**Spec:** `docs/superpowers/specs/2026-12-14-m6-capstone-design.md` §3 (disk ~262 GB, E4B mandatory), §6 row S3, §9 (fallback paragraph).

## Global Constraints

- Never read, print or grep `.env`. Auth comes from the process `HF_TOKEN` or the cached `hf auth login`; never echo either.
- Hub facts read 2026-12-14 (public API, re-checked in review round 1): the five Gemma 4 repos report `gated: False` and `license:apache-2.0`; E4B is one 15.99 GB `model.safetensors` plus `chat_template.jinja`, `config.json`, `generation_config.json`, `processor_config.json`, `tokenizer.json`, `tokenizer_config.json`. So `HF_TOKEN` is optional for these repos; "gated" wording in README, `.env.example`, HANDOFF and the website is wrong once the real run confirms it.
- `huggingface_hub` pin is `>=0.34` (PR #59): `auth_check` and the `hf` CLI both exist from 0.34, and `transformers<5.0` requires hub `<1.0`, so `>=1.0` would break the `export` extra.
- Honesty rule: a repo id is `verified: true` only after a hub metadata read, with a FACTS citation and read date. Sizes are [MEASURE] (from hub metadata or local files), never typed in by hand.
- Weights are git-ignored (`models/weights/`, confirmed). Nothing downloaded is committed.
- Drift test: write weight sizes as "24 GB" (with a space); no "M4", "273", "24GB" outside historical markers.
- Coverage ratchet: any PR that adds tests sets `fail_under` and `BASELINE_COVERAGE_FLOOR` together to `floor(total %)`.
- New `os.environ` names must appear in `.env.example` (`tests/regression/test_env_example.py`). This plan adds none.

## Review Focus

- A gated repo whose license is not accepted gives a clear "accept the license at <url>" message, not a raw traceback. `model_info` succeeds for gated repos, so access is probed with `HfApi.auth_check`, and a `GatedRepoError` raised inside `download()` is wrapped the same way.
- A 401 or missing token surfaces from the hub as "not found"; the message says "not found or not authorized".
- Every file the repo ships that a runtime needs (notably `chat_template.jinja`) is downloaded; `verify_local` fails if one is missing.
- A 404 repo id falls through to the next fallback id and prints which id it used; with none left it fails (exit code 3, stderr names every id tried).
- Free disk: refuse when `free < (expected_bytes - already_bytes) * 1.10`, before any byte is fetched. `already_bytes` is measured in bytes from the target directory (including `.cache/huggingface/download/*.incomplete`, which is correct: those bytes are not downloaded again).
- `HF_TOKEN` unset but logged in via `hf auth login` must not print the "not set" note.
- Hub metadata where any matching file has `size=None` falls back (all or nothing) to the BF16 estimate and prints `size source: bf16-estimate`.

---

### Task 1: Verify repo ids and gated access (issue #8)

**Files:** Modify `models/download.py`, `models/registry.yaml`, `FACTS.md`, `tests/unit/test_registry.py`; Create `tests/unit/test_download_access.py`.

**Interfaces:**
- Produces: `check_access(repo_id: str, api=None, token: str | None = None) -> AccessResult` where `AccessResult(repo_id, status, detail, gated)` and `status` is `"ok" | "gated" | "not_found" | "error"`; it calls `api.auth_check(repo_id, token=token)` (not `model_info`, which succeeds for gated repos) and records `model_info(...).gated` and the license tag in `detail`; `resolve_repo_id(variant: str, api=None, token=None) -> tuple[str, list[AccessResult]]` (tries `repo_id` then each `spec.get("fallback_repo_ids", [])`, returns the first `ok`, prints which id it chose, raises `RepoUnavailableError` listing all results). Tests monkeypatch `models.download.get_variant`.
- Produces: CLI `--check` (all variants, one status line each; exit 1 only if **E4B** has no accessible id, stretch variants are reported but do not fail); `main()` maps `RepoUnavailableError` to exit 3 and a gated error to exit 4, each with a stderr message.

- [ ] Write `test_check_access_*` with a fake `api` object: `ok` (model_info returns), `gated` (raises `GatedRepoError`), `not_found` (`RepositoryNotFoundError`), `error` (other exception, message kept). Run: expect FAIL (names undefined).
- [ ] Write `test_resolve_repo_id_falls_back_and_says_so` (first 404, second ok → returns second, result list has both) and `test_resolve_raises_naming_every_id`. Expect FAIL.
- [ ] Implement `check_access` via `api.model_info(repo_id, token=token)` and `resolve_repo_id`; import hub exceptions lazily. Registry loader treats a missing `fallback_repo_ids` as `[]`.
- [ ] Write `test_gated_message_names_license_url` (the CLI stderr for a gated result, and the wrapped `GatedRepoError` from a fake downloader, both contain `https://huggingface.co/<repo_id>`) and `test_not_found_message_says_not_authorized_too`. Implement. Run `pytest tests/unit/test_download_access.py`; expect PASS.
- [ ] Move `allow_patterns` to a module constant that also matches `*.jinja` (and the existing patterns); test `test_patterns_match_real_e4b_file_list` using the E4B file names above, asserting `chat_template.jinja` and `processor_config.json` match and `.gitattributes` does not.
- [x] Bump `huggingface_hub` in `pyproject.toml` (done as `>=0.34`, see Global Constraints).
- [ ] Replace the stale `.env` hint at `models/download.py` (~line 97): print the note only when `huggingface_hub.get_token()` returns nothing, and say "run `hf auth login` or export HF_TOKEN". Test `test_no_note_when_logged_in` (monkeypatch `get_token`). Fix README lines 120 and 167 the same way, and correct the "gated" wording in README, `.env.example` and the `models/download.py` and `registry.yaml` header comments once the real run confirms `gated: False` (website text is S10).
- [ ] Real read-only run: `python -m models.download --check`. For each id that returns `ok`, set `verified: true` in the registry, add `fallback_repo_ids` only for ids the hub confirmed, add FACTS [C22] "Hugging Face model_info, read 2026-12-14" recording `gated` and license per id, and replace `test_only_moe_id_is_marked_verified` with `test_every_verified_id_is_cited_in_facts`. A fallback id is added only if the primary 404s, found with `api.list_models(author="google", search=...)`, and confirmed by `auth_check`. If E4B's id is gated and `auth_check` fails, stop and report to Sourav (the license acceptance is theirs to do).
- [ ] `ruff check . && pytest --cov`, ratchet floor if it rose, commit, PR `feat(models): verify HF repo ids and gated access`, `Closes #8`.

### Task 2: Free-disk check and mocked-hub tests (issue #9)

**Files:** Modify `models/download.py`; Create `tests/unit/test_download_size.py`, `tests/integration/test_download_flow.py`.

**Interfaces:**
- Consumes: `resolve_repo_id` from Task 1.
- Produces: `expected_download_bytes(repo_id, estimate_bytes, api=None, token=None, revision=None) -> tuple[int, str]` (ruling: `estimate_bytes` added so the BF16 fallback needs no registry access) (bytes and source `"hub"` or `"bf16-estimate"`, the source is printed); `dir_size_bytes(path) -> int`; `ensure_free_space(expected_bytes: int, target: str, already_bytes: int = 0, margin: float = 0.10, disk_usage=shutil.disk_usage) -> None` raising `InsufficientDiskError(needed, free)`; `download(variant, model_dir=None, revision=None, *, api=None, downloader=None, disk_usage=shutil.disk_usage) -> str`.

- [ ] Write `test_expected_bytes_sums_matching_files` (fake `model_info(files_metadata=True)` siblings, only files matching the existing `allow_patterns` counted) `test_expected_bytes_falls_back_when_any_size_none` (one sibling `None` → all-or-nothing estimate, source printed) and `test_download_computes_already_bytes_from_target` (pre-seeded files in the target are subtracted). Expect FAIL.
- [ ] Write `test_ensure_free_space_refuses` (free = needed → raises because of the 10% margin), `test_ensure_free_space_counts_partial_download` (`already_bytes` subtracted), `test_ensure_free_space_ok`. Expect FAIL.
- [ ] Implement the three functions. `allow_patterns` becomes a module constant used by both the size sum and `downloader`.
- [ ] Integration test `test_download_refuses_before_fetching`: fake `downloader` records calls; with tiny fake free space assert it is never called and `InsufficientDiskError` surfaces as exit code 2 from `main()` with a message in stderr. Expect FAIL, then implement `main()` handling.
- [ ] Integration test `test_download_happy_path_mocked`: fake downloader writes small files; assert the post-download size report and that the post-download check compares against the exact expected bytes (replacing the old below-half warning when the source is `hub`).
- [ ] `ruff check . && pytest --cov`, ratchet, commit, PR `feat(models): free-disk check and mocked-hub tests`, `Closes #9`.

### Task 3: Download E4B and verify (issue #10)

**Files:** Modify `models/download.py`; Create `tests/integration/test_e4b_weights.py` (markers `hardware` and `integration`, skipped by default, needs network for hub sizes); Create `results/s3-e4b-download.txt`; Modify `docs/HANDOFF.md`, `docs/ROADMAP.md`. Code PR gets its own issue; #10 closes with the download/handoff PR.

**Interfaces:**
- Consumes: `expected_download_bytes`, `download`.
- Produces: `verify_local(variant, model_dir=None, revision=None, repo_id=None, api=None, token=None) -> VerifyResult(ok, local_bytes, expected_bytes, missing_files, mismatched_files)` (ruling: extra local files are ignored, truncated files are reported instead); CLI `--verify` (exit 0 ok, 5 missing or truncated, 3/4 repo unreachable or gated, 6 hub unreachable).

- [ ] Write unit tests for `verify_local` with a temp dir and a fake hub: complete → ok; a file missing → listed; a truncated file (size mismatch) → not ok. Expect FAIL, implement, expect PASS.
- [ ] Write a unit test that a missing `chat_template.jinja` makes `verify_local` fail.
- [ ] Write the `hardware` test that runs `verify_local("E4B")` against the real local copy (skipped in CI by the default `-m 'not hardware'`).
- [ ] PR 1 of this task: open its own issue, code and tests, `feat(models): verify local weights against hub metadata`, `Closes #<new>`. Review loop as usual.
- [ ] Real run (Sourav's disk, after the disk check passes): `python -m models.download --variant E4B`, then `python -m models.download --variant E4B --verify`, then `pytest -m hardware tests/integration/test_e4b_weights.py`. Confirm `git status` shows no weights. Save the `--verify` output and the exact commands to `results/s3-e4b-download.txt` (committed in the last PR) as the [MEASURE] evidence; the PR body links it. The 10% margin and the E4B-only `--check` exit rule are recorded as rulings in HANDOFF.
- [ ] Last PR (`docs: S3 handoff`, `Closes #10`): update `docs/HANDOFF.md` (State: S3 complete, next S4 issue #11; new gotchas) and `docs/ROADMAP.md` (#8-#10 done with PR numbers). Stop. Do not start S4.

## Self-review notes

- Spec coverage: gated ids and `HF_TOKEN` (Task 1), size check (Task 2), E4B download (Task 3), fallback sentence in §9 (Task 1). The spec has no explicit free-disk rule; Task 2's 10% margin is a ruling, ledgered.
- Types: `resolve_repo_id` returns `(repo_id, results)`; `download` uses the first element; `expected_download_bytes` source string is printed, never branched on elsewhere.
- Not covered here (deferred, recorded in HANDOFF): the stale website `HF_TOKEN` text (S10), pre-quantized `mlx-community` cross-check (S5).
