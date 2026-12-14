# S4 Runtime Layer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the three S4 issues (#11, #12, #13) a tested runtime layer: a deterministic fake runtime, an MLX runtime proven by fake-`mlx_lm` tests, and a llama.cpp runtime proven by a local stub server.

**Architecture:** `harness/runtimes/{base,mlx_runtime,llamacpp_runtime}.py` already exist from the starter import and have zero tests. S4 adds `harness/runtimes/fake.py` (a real `Runtime` subclass registered in `load_runtime` as `"fake"`), tests that inject fake `mlx_lm` modules through `sys.modules`, and a threaded `http.server` stub that speaks `/health` and streaming `/v1/chat/completions`. Production code changes only where tests expose a defect.

**Tech Stack:** Python 3.11/3.12, pytest, `http.server`, `requests` (core dep), `unittest.mock`. No new dependencies; no pin changes.

**Spec:** `docs/superpowers/specs/2026-12-14-m6-capstone-design.md` §3, §5, §6, §8 (fake-runtime design is the builder's call), §9. Issues #11, #12, #13 (one-line bodies, no comments).

## Global Constraints

- CI installs `.[dev]` only and has no Metal: every module under `harness/ models/ quantize/ analysis/` must import without `mlx`/`mlx_lm` (enforced by `tests/unit/test_import_without_mlx.py`). `mlx`/`mlx_lm` are imported lazily inside methods.
- Real runs are local only. No invented tokens/sec, ms/token or memory figures: every number is [PUBLISHED], [MEASURE] or [DERIVED]. Fake-runtime timings are synthetic test inputs; they never go into `results/` or docs as evidence, and `FakeRuntime`'s docstring says so.
- Coverage ratchet: each PR that adds tests sets `fail_under` in `pyproject.toml` and `BASELINE_COVERAGE_FLOOR` in `tests/regression/test_repo_hygiene.py` to `floor(total %)` together, measured by `pytest --cov`. Now 43 (measured 43.50%). Never lower.
- Drift test scans git-tracked files only: `git add` new files before `pytest`. Never write `M4`, a bare `273`, or `24GB` (write "24 GB") in tracked files outside labelled history. Use fake bandwidths such as 170 or 123.
- Hub-exception tests (none expected in S4) build them with `cls.__new__`; `GatedRepoError` subclasses `RepositoryNotFoundError`.
- `huggingface_hub>=0.34` pin stays. No pin changes are planned; if one becomes necessary, first run `uv pip install --dry-run -e '.[mlx]'` and confirm the `mlx` extra still resolves (mlx-lm pulls transformers 5.x).
- E4B weights exist at `models/weights/E4B` (git-ignored). Download nothing. Never read `.env`.
- Any new `os.environ` read must be mirrored in `.env.example` (`tests/regression/test_env_example.py`). None is planned.
- Tests live in `tests/{unit,integration,e2e,regression}`; integration files carry `pytestmark = pytest.mark.integration`. Same basenames in different layers are fine (`--import-mode=importlib`).
- PR loop per CLAUDE.md for every PR; commits end with `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`, PR bodies with `🤖 Generated with [Claude Code](https://claude.com/claude-code)`.

## Review Focus

Most likely first. Each line is pinned by a test in the task named.

1. llama-server stream ends without `[DONE]` or without a `usage` chunk: result must still be returned, `generated_tokens` falling back to the number of timed deltas (Task 3).
2. llama-server answers HTTP 500 on `/v1/chat/completions`: `generate` raises `requests.HTTPError`, no partial result (Task 3).
3. Attached llama-server: `Runtime.load()` returns the health-check time, and `bench._measure` records it as `cold_start_s` [MEASURE] even though `cold_start_seconds` is `None`. That is a dishonest number. Bench must use the property and omit the `cold_start_s` run for an attached server (omit, not NaN: NaN is not valid JSON); a measured `0.0` stays a run, so test `is None`, not truthiness (Task 3). It rides in the #13 PR as a second `Closes`, with its own `fix(bench)` issue.
4. `spawn=True` where the health poll times out (clock and sleep patched in the module, never a real 300 s wait) or the process dies: the child must be terminated by `close()`, which must be idempotent, including after a kill (Task 3).
6. `bench --runtime fake` must not write synthetic numbers under `results/`: `main` refuses it (Task 1).
5. `generate` before `load` on every runtime raises `RuntimeError("call load() before generate()")`; `max_tokens=0`/empty stream yields NaN stats, not an exception (Tasks 1, 2, 3).

---

### Task 0: Plan PR (docs)

**Files:** Create `docs/superpowers/plans/2026-12-14-s4-runtime-layer.md` (this file).

- [x] **Step 1 (done: issue #64, PR #65):** Open issue `docs: S4 runtime-layer plan` (milestone "S4 Runtime layer", label type:docs if present), branch `docs/<n>-s4-plan`, commit this file, gitleaks staged, `ruff check .`, push, PR `docs(plans): S4 runtime layer plan` with `Closes #<n>`, `gh pr checks --watch`, Sonnet-high cold review, merge squash, `git switch main && git pull`. S3 did the same (PR #57).

---

### Task 1: Issue #11, base interface and fake runtime

**Branch:** `feat/11-fake-runtime`. **PR title:** `feat(runtimes): deterministic fake runtime`.

**Files:**
- Create: `harness/runtimes/fake.py`
- Modify: `harness/runtimes/__init__.py` (register `"fake"`), `harness/bench.py` (runtime dispatch), `tests/integration/test_bench_bandwidth.py` (reuse the real fake)
- Test: `tests/unit/test_runtime_base.py`, `tests/unit/test_fake_runtime.py`, `tests/integration/test_fake_runtime_bench.py`

**Interfaces:**
- Produces: `FakeRuntime(per_token_ms: Sequence[float] = (40.0, 10.0, 10.0, 10.0, 10.0), text: str = "fake output", fail_on_load: bool = False)`, a `Runtime` subclass with `name = "fake"`, `version() -> "fake-1.0"` (never `"unknown"`, so `Env.validate` passes), `_load` records `loaded_path`, `generate(prompt, max_tokens=128, temperature=0.0) -> GenerationResult` returning at most the first `max_tokens` timings (fewer if the list is shorter; documented); `close()` also clears `_loaded`; counters are not thread-safe (tests only), `prompt_tokens = len(prompt.split())`, counters `generate_calls` and `closed: bool` set by `close()`. `generate` before `load` raises `RuntimeError("call load() before generate()")`. `load_runtime("fake", **kw)` returns a `FakeRuntime`.
- Consumes: `Runtime`, `GenerationResult` from `harness/runtimes/base.py`.

- [ ] **Step 1: Write failing unit tests** in `test_runtime_base.py` for `GenerationResult`: `ttft_ms` is the first timing; `tpot_ms(warmup=1)` is the median of the rest; empty `per_token_ms` gives NaN for `ttft_ms`, `tpot_ms`, `tokens_per_sec`; `tokens_per_sec == 1000/tpot`. For `Runtime.load`: returns seconds `>= 0`, sets `cold_start_seconds`; a subclass that does not implement `generate` cannot be instantiated.
- [ ] **Step 2: Write failing tests** in `test_fake_runtime.py`: deterministic (two runs identical); `max_tokens=3` truncates `per_token_ms` to 3 and `generated_tokens == 3`; `max_tokens=0` gives NaN stats; `generate` before `load` raises; `fail_on_load=True` makes `load` raise `RuntimeError`; `close()` sets `closed` and is idempotent; `version() != "unknown"`; `load_runtime("fake")` returns `FakeRuntime`, `load_runtime("bogus")` raises `ValueError` mentioning the name.
- [ ] **Step 3: Write failing integration test** in `test_fake_runtime_bench.py`: `bench.run_bench` with `args.runtime="fake"`, `bench.load_runtime` NOT patched, `bench.capture_env`, `resolve_bandwidth`, `PowerSampler`, `MemorySampler` patched (samplers' `reading()` returns objects with `source, avg_watts` and `peak_rss_gb, limit_gb, spilled, headroom_gb`), asserts the runtime was a `FakeRuntime`, `runtime.closed` after a failing `_measure`, and the report holds the five MEASURE runs with `runtime == "fake"`. Mark `integration`.
- [ ] **Step 4:** `git add` new tests; run `.venv/bin/python -m pytest tests/unit/test_runtime_base.py tests/unit/test_fake_runtime.py tests/integration/test_fake_runtime_bench.py -v`. Expected: FAIL (`harness.runtimes.fake` missing; bench routes `"fake"` to MLX).
- [ ] **Step 5: Implement** `harness/runtimes/fake.py` as specified; add the `"fake"` branch to `load_runtime` (lazy import) and update its error message to list all three names; in `bench.run_bench`, send `args.runtime == "fake"` to `load_runtime("fake")` before the llama/mlx branches. Replace the private duck-typed `FakeRuntime` in `test_bench_bandwidth.py` with the real one.
- [ ] **Step 6:** Rerun the new tests plus `tests/integration/test_bench_bandwidth.py` and `tests/unit/test_import_without_mlx.py`. Expected: PASS.
- [ ] **Step 7: Mutation check.** Temporarily (a) change `ttft_ms` to return the second element, (b) drop the `closed` assignment, (c) make `load_runtime("fake")` fall through to MLX. Each must turn at least one new test red; revert each.
- [ ] **Step 7b (review finding, honesty):** add a regression test that `bench.main([... '--runtime','fake'])` with the default or any `results/...` `--out` exits via `SystemExit` before writing, while `--out` under a tmp dir works; assert exact values in the fake-bench report (`ttft_ms == 40.0`, `tpot_ms == 10.0`, `tokens_per_sec == 100.0`) and drive `--concurrency` once. Implement the guard in `bench.main`.
- [ ] **Step 8:** `ruff check .`; `.venv/bin/python -m pytest --cov`; set `fail_under` and `BASELINE_COVERAGE_FLOOR` to `floor(total)`; rerun. Commit, gitleaks (`--pre-commit --staged`), push after the range scan, then PR loop (template, `Closes #11`, checks, Sonnet-high review, merge).

---

### Task 2: Issue #12, MLX runtime with lazy import

**Branch:** `test/12-mlx-runtime`. **PR title:** `test(runtimes): MLX runtime lazy import and fake-mlx tests`. Production code changes only if a test finds a defect.

**Files:**
- Test: `tests/unit/test_mlx_runtime.py`, `tests/integration/test_mlx_runtime_fake_mlx.py`
- Modify (only if needed): `harness/runtimes/mlx_runtime.py`

**Interfaces:**
- Consumes: `MLXRuntime()` (`name == "mlx-lm"`), lazy `mlx_lm.load`, `mlx_lm.stream_generate`, `mlx_lm.sample_utils.make_sampler`. Tests install fakes with `monkeypatch.setitem(sys.modules, "mlx_lm", fake)` and `"mlx_lm.sample_utils"`; the fake `stream_generate(model, tokenizer, text, max_tokens, sampler)` yields objects with `.text`.

- [ ] **Step 1: Write failing tests.**
  - Unit: importing `harness.runtimes.mlx_runtime` leaves `"mlx"` and `"mlx_lm"` out of `sys.modules` (use a subprocess with a blocker, like `test_import_without_mlx`); `MLXRuntime().version()` reads `importlib.metadata.version("mlx-lm")` (patched) and returns `"unknown"` when the package is absent; `generate` before `load` raises `RuntimeError("call load() before generate()")`; `load_runtime("mlx")`, `"MLX-LM"`, `"mlx_lm"` all give `MLXRuntime`.
  - Integration (fake mlx): `load(path)` calls the fake `load` with that path and returns seconds; a tokenizer with a truthy `chat_template` gets `apply_chat_template` and one without uses the raw prompt; `generate` returns `generated_tokens == len(per_token_ms) == number of yielded responses`, `text` is the concatenation, `prompt_tokens == len(tokenizer.encode(text))`, `temperature` reaches `make_sampler(temp=...)`, `max_tokens` reaches `stream_generate`; zero responses gives an empty result with NaN stats.
- [ ] **Step 2:** `git add`; run both files. Expected: FAIL only where behavior differs from these assertions (the file did not exist, so any red must be read: a red caused by a test bug is fixed in the test, one caused by production code is fixed there with a one-line note in the PR).
- [ ] **Step 3:** Fix any real defect found, keeping `mlx`/`mlx_lm` imports inside methods.
- [ ] **Step 4:** Rerun. Expected: PASS. **Mutation check:** move `from mlx_lm import load` to module top (must fail the lazy-import test); change the chat-template condition; drop `temp=temperature`. Revert each.
- [ ] **Step 5:** `ruff check .`, `pytest --cov`, ratchet both floors, commit, gitleaks, push, PR loop with `Closes #12`.
- [ ] **Step 6 (approved by Sourav):** add `tests/integration/test_mlx_runtime_real.py`, `pytestmark = [pytest.mark.hardware, pytest.mark.integration]`, skipped if `models/weights/E4B` or `mlx_lm` is missing: `MLXRuntime().load("models/weights/E4B")` then `generate("Say hi.", max_tokens=8)` returns `generated_tokens > 0` and non-empty text. It asserts no speed figures. Needs the `mlx` extra in the local venv (`uv pip install -e '.[mlx]'`, after a `--dry-run`). If it fails because `mlx_lm` cannot open the raw multimodal checkpoint, do not commit it as a failing test: record the failure text for #14 (S5 spike) and commit only the fake-mlx tests. Run it once locally with `pytest -m hardware tests/integration/test_mlx_runtime_real.py` and report the pass/fail output; CI never runs it.

---

### Task 3: Issue #13, llama.cpp runtime with stub server, plus the S4 docs

**Branch:** `feat/13-llamacpp-stub-server`. **PR title:** `feat(runtimes): llama.cpp runtime stub-server tests and cold-start fix`.

**Files:**
- Create: `tests/integration/conftest.py` (holds `StubLlamaServer` and a `stub_llama_server` factory fixture; there is no `__init__.py`/`pythonpath` and tests run in importlib mode, so a conftest is the one import-free way to share it; S7 reuses the fixture), `tests/integration/test_llamacpp_runtime.py`, `tests/unit/test_llamacpp_runtime.py`
- Modify: `results/SCHEMA.md` (note: `cold_start_s` is omitted for an attached server), `harness/runtimes/llamacpp_runtime.py` (error hint `make serve-gguf GGUF=<file.gguf>`, matching the Makefile variable), `harness/bench.py` (cold start), `docs/HANDOFF.md`, `docs/ROADMAP.md`

**Interfaces:**
- Produces: `StubLlamaServer(health_status=200, tokens=("Hel","lo"," world"), send_usage=True, send_done=True, chat_status=200, token_delay_s=0.0)`, a context manager starting a `ThreadingHTTPServer` on `127.0.0.1:0`; `.url`; records `.requests` (path, JSON body). `GET /health` returns `health_status`; `POST /v1/chat/completions` streams SSE `data: {"choices":[{"delta":{"content":t}}]}` lines, an optional final `usage` chunk (`prompt_tokens`, `completion_tokens`), and an optional `data: [DONE]`.
- Consumes: `LlamaCppRuntime(server_url, model_path, llama_cpp_dir, spawn, n_ctx, n_gpu_layers, port)`.

- [ ] **Step 1: Write failing tests.**
  - Integration with the stub: attach succeeds on 200 health; `load` against 503 raises `RuntimeError` whose text contains `make serve-gguf GGUF=` and the URL; `generate` sends `stream: true`, `stream_options == {"include_usage": True}`, `max_tokens`, `temperature`, one user message, and returns `text == "Hello world"`, `generated_tokens` from `usage`, `len(per_token_ms) == 3`, all timings `>= 0`; empty-content deltas are not counted; no `usage` chunk falls back to `len(per_token_ms)`; no `[DONE]` still returns; `chat_status=500` raises `requests.HTTPError`; `generate` before `load` raises; `server_url` precedence: argument over env `LLAMA_SERVER_URL` over `http://127.0.0.1:{port}`, trailing slash stripped; `cold_start_seconds is None` when attached.
  - Unit with patches: `version()` returns the line containing "version" from patched `subprocess.run` stdout, else first non-empty line, else `"unknown"` on `FileNotFoundError`; `_bin` prefers `LLAMA_CPP_DIR/<name>` when the file exists; `spawn=True` without `model_path` raises `RuntimeError`; spawn with patched `Popen` and health that turns healthy builds argv `-m <path> --host 127.0.0.1 --port <p> -c <n> -ngl <n>`, and `cold_start_seconds` is a float; a process that exits before healthy raises; `close()` terminates a live child, kills after a `TimeoutExpired`, and a second `close()` is a no-op.
  - Bench cold start (integration, patched samplers/env, stub server): with an attached server the report has no `cold_start_s` run, not the health-check time; with the fake runtime it is the measured load time, and a measured `0.0` is kept.
- [ ] **Step 2:** `git add`; run the three files. Expected: FAIL (hint text mismatch; bench still records the health-check time).
- [ ] **Step 3: Implement.** Fix the error hint. In `bench._measure`, take cold start from `runtime.cold_start_seconds` (after `runtime.load(...)`), so `None` becomes NaN, never the health-poll duration. Any other red is triaged as in Task 2.
- [ ] **Step 4:** Rerun. Expected: PASS, no test sleeping longer than 1 s (stub uses `token_delay_s=0`, the spawn poll is patched). **Mutation check:** revert the `cold_start_s` change; change `[DONE]` handling to require it; remove `raise_for_status()`; drop the `stream_options` field. Each must go red; revert.
- [ ] **Step 5: Docs.** `docs/ROADMAP.md`: rows #11, #12, #13 become `done, PR #<n>` with real PR numbers (fill #13's own after `gh pr create` returns it; commit and push that line before CI finishes). `docs/HANDOFF.md`: State "S4 complete, next S5 issue #14 (E4B multimodal conversion spike and ADR)", merged-in-S4 list, and new gotchas: `FakeRuntime` and `load_runtime("fake")` exist; stub server helper path and how to reuse it for S7's ramp; bench now records attached-server cold start as NaN; real MLX/llama runs still local only; the Makefile variable is `GGUF`; the fake timings are synthetic. Weight sizes written "24 GB"; no `M4`/`273` outside labelled history.
- [ ] **Step 6:** `ruff check .`, `pytest --cov`, ratchet floors, commit, gitleaks (staged, then `origin/main..HEAD` before push), PR with `Closes #13`, `gh pr checks <pr> --watch`, cold Sonnet-high review (`docs/review-prompt.md` + PR number) posted verbatim headed "AI review (Sonnet)", fix material findings (max two rounds), `gh pr merge --squash --delete-branch`, `git switch main && git pull`. Then stop; do not start S5.

---

## Self-review

- Spec coverage: §6 S4 line (base interface, fake runtime, MLX and llama.cpp runtimes tested with fakes and stub server) is Tasks 1-3; §9 lazy import and CI-without-mlx are Task 2 and the Global Constraints; coverage ratchet is in every task; HANDOFF/ROADMAP updates are in Task 3.
- Types: `FakeRuntime`, `StubLlamaServer`, `cold_start_seconds`, `load_runtime("fake")` are named identically across tasks.
- Proportion: three code tasks, tests specified by name and assertion, bodies left to the implementer.
