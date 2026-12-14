# S5 Quantization Ladder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decide how E4B is converted (spike + ADR), put tests and hardening around the inherited `quantize/` modules, and build the real E4B rungs on this Mac with their sizes recorded.

**Architecture:** `quantize/{mlx_convert,gguf_convert,ladder,awq_export,gptq_export}.py` already exist from the starter import and have no tests. S5 first runs a one-hour hardware spike (#14) whose ADR fixes the open conversion questions, then tests each module with fakes (`mlx_lm.convert` injected through `sys.modules`, as in S4; `subprocess.run` patched for GGUF), hardens the ladder (skip-existing, sizes, disk pre-flight, atomic rungs), and finally builds the real rungs locally (#19).

**Tech Stack:** Python 3.12 (uv), mlx-lm 0.32.2 (already in the local venv), Homebrew llama.cpp build 12977 (`llama-quantize`), pytest. No new CI dependencies.

**Spec:** `docs/superpowers/specs/2026-12-14-m6-capstone-design.md` §2, §3, §5, §6, §9 (Toolchain: "no source builds"; one-hour spike; `mlx-community` only as a labelled cross-check). Issues #14-#19 (one-line bodies, no comments).

## Global Constraints

- CI installs `.[dev]` only, no Metal, no llama.cpp, no `mlx`: `quantize/*` must import without them (`tests/unit/test_import_without_mlx.py`); `mlx_lm`, `awq`, `gptqmodel`, `datasets` stay lazy imports. CI tests use fakes.
- Real builds are local only; their output is the evidence. Every number is [PUBLISHED], [MEASURE] (reproduce command + committed evidence file) or [DERIVED]. Rung sizes from #19 are [MEASURE]; `bytes_per_param` figures are [DERIVED] ceilings. No tokens/sec, ms/token or memory figures are invented.
- Coverage ratchet: each PR that adds tests sets `fail_under` and `BASELINE_COVERAGE_FLOOR` to `floor(total %)`, measured with `pytest --cov`. Now 63. Never lower.
- Drift test scans git-tracked files (a new `docs/adr/*.md` IS scanned; `docs/superpowers/**` is not): `git add` new files before `pytest`; write sizes as "24 GB"; no `M4`, bare `273`, `24GB` outside labelled history.
- Any new `os.environ` read in `quantize/` must be mirrored in `.env.example` (`tests/regression/test_env_example.py`). Existing: `LLAMA_CPP_DIR`, `MODEL_DIR`, `BUILD_DIR`.
- E4B weights are at `models/weights/E4B` (single 16.0 GB safetensors, git-ignored, verified). Download no model weights, except the one approved `mlx-community` cross-check build in Task 7 (about 4 GB, checked with the downloader's free-disk rule). Build outputs go to `models/build/` (git-ignored). Never read `.env`.
- `huggingface_hub>=0.34` pin stays; before adding any dependency or extra, `uv pip install --dry-run` the `mlx` and `export` extras. Local disk: about 71 GiB free at planning time; the full ladder needs about 57 GB [DERIVED from `bytes_per_param`], so the disk pre-flight (Task 4) gates Task 6.
- PR loop per CLAUDE.md for every PR; commits end `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`, PR bodies end with the Claude Code line. Reviews: Sonnet high, posted verbatim, at most two rounds; the S4 lesson applies: a test must not depend on a binary or package that CI lacks.

## Review Focus

1. A rung build that dies halfway (`CalledProcessError`, Ctrl-C, full disk) leaves a partial directory or file; the next run must not treat it as "existing" and skip it (Task 4: build to `<out>.partial`, rename on success).
2. `--rungs` containing an unknown name builds the earlier rungs, then raises: validate the whole list before building anything (Task 4).
3. `convert_hf_to_gguf.py` missing (no `LLAMA_CPP_DIR`): today `python convert_hf_to_gguf.py` dies with a bare file-not-found; it must raise a clear error naming `LLAMA_CPP_DIR` (Task 3).
4. The shared `_f16.gguf` intermediate collides across variants and duplicates the 16 GB `full` rung: name it per variant and reuse the `full` rung's F16 file when present; a zero-byte or missing intermediate is rebuilt (Task 3).
5. Not enough free disk for the requested rungs: refuse before writing anything, with a 10% margin like the downloader (Task 4).

---

### Task 0: Plan PR (docs)

**Files:** Create `docs/superpowers/plans/2026-12-14-s5-quantization-ladder.md` (this file).

- [ ] **Step 1:** Issue `docs: S5 quantization-ladder plan` (milestone "S5 Quantization ladder", label `type:docs`), branch `docs/<n>-s5-plan`, commit this file, `ruff check .`, gitleaks, push, PR `docs(plans): S5 quantization ladder plan` with `Closes #<n>`, CI, Sonnet-high cold review, merge.

---

### Task 1: Issue #14, E4B conversion spike and ADR (hardware, time-boxed to one hour)

**Branch:** `chore/14-e4b-conversion-spike`. **PR title:** `docs(adr): E4B conversion spike outcome`.

**Files:**
- Create: `docs/adr/0001-e4b-conversion.md`, `results/s5-spike-evidence.txt` (commands run and their output; no speed figures; style of `results/s3-e4b-download.txt`)
- Modify: this plan (an addendum at the bottom if the outcome changes Tasks 2-3)

**Questions the ADR must answer** (each with the command that shows it):
1. Does `mlx_lm.convert` (0.32.2) convert `models/weights/E4B` to INT4 and INT8, and does `MLXRuntime().load()` + `generate()` work on the output? `mlx_lm`'s `gemma4.Model.sanitize` drops the vision and audio towers, so expect a text-only model: record exactly which weights are absent and whether the chat template still applies. Is `mlx-vlm` needed? Default decision: text-only, because the harness measures text decode (design §2); record multimodal as out of scope for the MLX rungs.
2. "Full" MLX rung dtype: BF16 (source dtype, FACTS and registry say BF16) or FP16 (code uses `float16`)? Decide, and rename the output directory accordingly (`E4B-mlx-bf16` or keep `fp16`).
3. How the GGUF F16 conversion gets `convert_hf_to_gguf.py` without a source build (Homebrew ships only binaries): try the single script from the llama.cpp commit matching build 12977 (1579b0254) into an untracked `tools/` dir (add to `.gitignore`) plus `uv pip install gguf` and the converter's own Python needs; confirm it converts E4B to F16 and `llama-quantize` makes Q4_K_M, and that `llama-server` loads and answers. If it cannot, record the failure and stop GGUF for E4B; do not build llama.cpp from source without asking Sourav.
4. mmproj (vision/audio projector): in or out of scope for the GGUF rungs. Default: out, text-only on both runtimes, stated in the ADR.
5. Sizes of the spike's outputs, from `du -sh`/`stat` ([MEASURE], written in the evidence file only).

- [ ] **Step 1:** Run the spike (outputs under `models/build/spike-*`, deleted afterwards), appending each command and its output to `results/s5-spike-evidence.txt`. Stop at one hour; record what was not tried.
- [ ] **Step 2:** Write `docs/adr/0001-e4b-conversion.md` (Status, Context, Decision, Consequences; links relative and valid, lychee runs offline and case-sensitive on ubuntu). Re-read it for banned drift strings.
- [ ] **Step 3:** If the decision differs from the defaults above, edit the Task 2/3 text in this plan in the same PR.
- [ ] **Step 4:** `ruff check .`, `pytest --cov` (drift and link tests), gitleaks, PR with `Closes #14`, loop.

---

### Task 2: Issue #15, MLX converter tests and fixes

**Branch:** `test/15-mlx-converter`. **PR title:** `test(quantize): MLX converter with a fake mlx_lm`.

**Files:** Modify `quantize/mlx_convert.py`; Test `tests/unit/test_mlx_convert.py`, `tests/integration/test_mlx_convert_fake_mlx.py`.

**Interfaces:**
- Consumes: `convert(hf_path: str, out_path: str, bits: int | None = 4, group_size: int = 64) -> str` and `main(argv) -> int` as they exist; `mlx_lm.convert.convert(hf_path, mlx_path, quantize, q_group_size, q_bits, dtype, ...)` (real signature in mlx-lm 0.32.2).
- Produces: `convert` passes `dtype` per the ADR for `bits=None` and never imports `mlx_lm` at module import.

- [ ] **Step 1: Failing tests** with a fake `mlx_lm.convert` module installed in `sys.modules` (pattern of `tests/integration/test_mlx_runtime_fake_mlx.py`): `bits=4` calls `convert(hf, mlx_path=out, quantize=True, q_bits=4, q_group_size=64)`; `bits=8` likewise; `bits=None` calls `quantize=False, dtype=<ADR dtype>`; `group_size` is passed; bits `3` raises `ValueError` before importing `mlx_lm`; the parent dir of `out_path` is created; return value is `out_path`; `main(["--hf-path","h","--bits","8","--out","o"])` builds INT8 and prints a line naming the bits; `main(["--full", ...])` builds the full rung; importing the module without `mlx_lm` works; the `--bits` help no longer mentions `--quantize-off`.
- [ ] **Step 2:** `git add`; run; expected FAIL where fixes are needed (dtype per ADR, help text).
- [ ] **Step 3:** Implement the dtype and help-text fixes.
- [ ] **Step 4:** Rerun PASS. **Mutation check:** change `q_bits`, drop `quantize=True`, flip the `bits=None` branch, move the `mlx_lm` import to module top; each turns a test red; revert.
- [ ] **Step 5:** `ruff check .`, `pytest --cov`, ratchet both floors, commit, gitleaks, PR `Closes #15`, loop.

---

### Task 3: Issue #16, GGUF converter tests and fixes

**Branch:** `test/16-gguf-converter`. **PR title:** `test(quantize): GGUF converter with a faked subprocess`.

**Files:** Modify `quantize/gguf_convert.py`; Test `tests/unit/test_gguf_convert.py`, `tests/integration/test_gguf_convert_faked_subprocess.py`.

**Interfaces:**
- Consumes: `to_f16_gguf(hf_path, out_f16)`, `quantize_gguf(f16_path, out_path, qtype)`, `build(hf_path, out_path, qtype)`, `_tool(name)`, `_convert_script()`, `GGUF_TYPES`.
- Produces: `_convert_script()` raises `FileNotFoundError` naming `LLAMA_CPP_DIR` when the script is not found (and the ADR's location is the documented default); `build()` uses the intermediate `<stem-of-out-dir>/<variant stem>-f16.gguf` derived from the output name (no shared `_f16.gguf`), reuses an existing `*-F16.gguf` rung file as the intermediate, and rebuilds a zero-byte intermediate.

- [ ] **Step 1: Failing tests** with `subprocess.run` patched to record argv and create the output file: exact argv of the F16 step (`[sys.executable, script, hf, "--outfile", out, "--outtype", "f16"]`) and of `llama-quantize` (`[tool, f16, out, qtype]`); `check=True` is passed; `qtype` outside `GGUF_TYPES` raises `ValueError` before any subprocess; `build(..., "F16")` runs only the convert step; `build(..., "Q8_0")` runs convert then quantize; an existing non-empty `E4B-F16.gguf` is reused (no convert call); a zero-byte intermediate is rebuilt; two variants never share an intermediate name; `LLAMA_CPP_DIR` wins over PATH for both tools (`monkeypatch.setenv`/`delenv`, tmp dir with the files); missing script raises the clear `FileNotFoundError`; a failing subprocess (`CalledProcessError`) propagates; `main` CLI wiring.
- [ ] **Step 2:** `git add`; run; expected FAIL (naming, missing-script message, reuse rules).
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun PASS. **Mutation check:** drop `check=True`; swap argv order; remove the zero-byte test; restore the shared `_f16.gguf` name; each red; revert.
- [ ] **Step 5:** `ruff check .`, `pytest --cov`, ratchet, commit, gitleaks, PR `Closes #16`, loop.

---

### Task 4: Issue #17, ladder orchestrator

**Branch:** `feat/17-ladder-orchestrator`. **PR title:** `feat(quantize): ladder skips existing rungs, reports sizes, checks disk`.

**Files:** Modify `quantize/ladder.py`; Test `tests/integration/test_ladder.py`, `tests/unit/test_rung_names.py`.

**Interfaces:**
- Consumes: `build_rung(variant, target, rung, hf_path, build_dir) -> str`; `quantize.RUNGS`; `models.get_variant`; `harness.references.BYTES_PER_PARAM`.
- Produces: `RungResult(rung: str, path: str, status: str, size_bytes: int | None)` with `status` in `{"built", "skipped"}`; `run_ladder(variant, target, rungs, hf_path, build_dir, force=False, disk_usage=shutil.disk_usage) -> list[RungResult]`; `main` gains `--force` and prints one line per rung with the size in GB. Rungs are validated up front; each rung is built to `<out>.partial` and renamed on success; a failed rung stops the run, reports which rung failed, and leaves finished rungs in place; the disk pre-flight refuses when `free < sum(params_total_b * bytes_per_param[rung] GB) * 1.10` for the rungs that will actually be built ([DERIVED] estimate, printed as such).

- [ ] **Step 1: Failing tests** with `build_rung` replaced by a fake that writes a file or directory: unknown rung in the list raises before any build; `--rungs all` order is full, eight_bit, four_bit; an existing finished rung is skipped (status `skipped`, fake not called) unless `force`; a leftover `.partial` is removed and rebuilt; a fake that raises mid-build leaves no finished path and the error names the rung; sizes are the real size of the file/dir on disk; the disk pre-flight refuses (tiny fake `disk_usage`) before calling the fake, and passes when skipped rungs reduce the need; `quantize.RUNGS` equals `tuple(BYTES_PER_PARAM)` keys (new unit test).
- [ ] **Step 2:** `git add`; run; expected FAIL.
- [ ] **Step 3:** Implement `run_ladder`, atomic rename (`os.replace`), size helper (file or recursive dir), CLI changes. Print sizes as measured values, the estimate labelled `estimate`.
- [ ] **Step 4:** Rerun PASS. **Mutation check:** remove the skip; remove the rename; validate rungs lazily again; drop the margin; each red; revert.
- [ ] **Step 5:** `ruff check .`, `pytest --cov`, ratchet, commit, gitleaks, PR `Closes #17`, loop.

---

### Task 5: Issue #18, AWQ and GPTQ exports with faked dependencies

**Branch:** `test/18-awq-gptq-fakes`. **PR title:** `test(quantize): AWQ and GPTQ exports with faked dependencies`.

**Files:** Test `tests/unit/test_awq_export.py`, `tests/unit/test_gptq_export.py`, `tests/regression/test_no_fp8_convert.py`; no production change unless a test finds a defect.

**Interfaces:** Consumes `awq_export.export(hf_path, out_path, group_size=128)`, `gptq_export.export(hf_path, out_path, bits=4, group_size=128)`, `gptq_export._calibration_texts(n=128)`.

- [ ] **Step 1: Failing/characterising tests** with fake `awq`, `transformers`, `gptqmodel`, `datasets` modules in `sys.modules`: AWQ builds `quant_config == {"zero_point": True, "q_group_size": g, "w_bit": 4, "version": "GEMM"}`, loads with `device_map="auto"`, tokenizer with `trust_remote_code=True`, quantizes, saves model and tokenizer to `out_path`; GPTQ builds `QuantizeConfig(bits, group_size)`, loads, quantizes the calibration texts, saves; `_calibration_texts(3)` keeps only rows longer than 200 characters, truncates to 2000, stops at `n`, and streams `allenai/c4` `en` `train`; `--bits 2` is rejected by the CLI; the modules import with none of those packages installed; `quantize/fp8_note.md` exists and no `quantize/fp8_convert.py` exists.
- [ ] **Step 2:** `git add`; run (these characterise existing code, so a red means a test bug or a real defect: triage each).
- [ ] **Step 3:** **Mutation check:** change `w_bit`, drop the length filter, change the save target; each red; revert.
- [ ] **Step 4:** `ruff check .`, `pytest --cov`, ratchet, commit, gitleaks, PR `Closes #18`, loop.

---

### Task 6: Issue #19, build the real E4B rungs (hardware, local)

**Branch:** `chore/19-build-e4b-rungs`. **PR title:** `chore(quantize): E4B rungs built on the M6 with sizes recorded`.

**Files:** Create `results/s5-e4b-rungs.txt`; Modify `docs/HANDOFF.md`, `docs/ROADMAP.md`, `.gitignore` if needed.

- [ ] **Step 1:** Confirm free disk, then run `python -m quantize.ladder --variant E4B --target mlx --rungs all` and the same for `--target gguf` (GGUF only if the ADR says it works). Rungs that were skipped or failed are reported as such, never faked.
- [ ] **Step 2:** `results/s5-e4b-rungs.txt`: the reproduce commands, tool versions (mlx-lm, llama.cpp build), and the size of each rung measured with `du`/`stat` as [MEASURE]; next to each, the [DERIVED] `bytes_per_param` estimate. Verify each MLX rung loads and generates through `MLXRuntime` (pass/fail only), and each GGUF rung loads in `llama-server` (pass/fail only). No speed figures.
- [ ] **Step 3:** `ruff check .`, `pytest --cov`, gitleaks, PR `Closes #19` (ROADMAP row #19 set to `done, PR #<n>` in the Task 7 PR), loop.

---

### Task 7: New issue, `mlx-community` cross-check (hardware, local) and close S5

Approved by Sourav (not in the original issue list; design §9 allows it only as a labelled cross-check). **Branch:** `chore/<n>-mlx-community-cross-check`. **PR title:** `chore(quantize): labelled mlx-community INT4 cross-check; S5 handoff`.

**Files:** Create `results/s5-mlx-community-cross-check.txt`; Modify `docs/HANDOFF.md`, `docs/ROADMAP.md` (add the new row under S5 and mark #14-#19 and it done).

- [ ] **Step 1:** Open the issue (label `type:chore`, `hardware`, milestone S5). Find the pre-quantized E4B 4-bit repo id with the HF tools (`hf_fs`/`hub_repo_details`), never guessing it; record id, revision and license. Download with the existing downloader rules (free-disk check, 10% margin) into git-ignored `models/build/crosscheck-*`.
- [ ] **Step 2:** Compare against our own `E4B-mlx-int4`: on-disk size ([MEASURE]), quantization parameters from each `config.json` (bits, group size), weights present (text-only or with towers), and a pass/fail load and 8-token generate through `MLXRuntime`. No speed figures. Everything is labelled "cross-check only, not a rung of the ladder" in the evidence file and HANDOFF.
- [ ] **Step 3:** HANDOFF: State "S5 complete, next S6 issue #20", merged list, new gotchas (rung dir names, ADR decisions, how S6 reuses the ladder, anything not built and why, the cross-check outcome). ROADMAP rows to `done, PR #<n>` (fill this PR's own number after `gh pr create`).
- [ ] **Step 4:** `ruff check .`, `pytest --cov`, gitleaks, PR with `Closes #<n>`, loop, then stop. Do not start S6.

---

## Self-review

- Spec coverage: §9 toolchain and spike -> Task 1; §6 S5 outcome (converters with faked subprocess, real rungs) -> Tasks 2, 3, 6; #17 skip/sizes -> Task 4; #18 -> Task 5. The `mlx-community` cross-check has no starting issue; Sourav approved it, so it is Task 7 with a new issue.
- #15 says "faked subprocess" but `mlx_convert` is an in-process call: tested with a fake `mlx_lm.convert` module instead; recorded in the PR body.
- Names are used identically across tasks (`run_ladder`, `RungResult`, `build_rung`, `convert`, `build`).
- Proportion: tests named by behaviour, code bodies left to the implementer.
