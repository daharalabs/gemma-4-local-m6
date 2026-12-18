# Roadmap

One milestone per session (design: `docs/superpowers/specs/2026-12-14-m6-capstone-design.md` §6).
Every row is a GitHub issue in `sourav-dhar/gemma-4-local-m6`; the issue holds the acceptance criteria and test plan.
Status is updated in each session's last PR (see `docs/HANDOFF.md`).

| Milestone | Issue | Title | Status |
|---|---|---|---|
| S1 Bootstrap | #1 | Lint, test layout and coverage floor | done, PR #45 |
| S1 Bootstrap | #2 | GitHub Actions CI | done, PR #46 |
| S1 Bootstrap | #3 | Scaffolding: templates, .env.example, CLAUDE.md, HANDOFF, ROADMAP, authorship | done, PR #47 |
| S1 Bootstrap | #48 | S1 final-review fixes: dead credit link, env ignore rules, handoff accuracy | done, PR #49 |
| S2 M6 retarget | #4 | Verify and cite M6 bandwidth, re-read prices and Gemma facts, bump READ_DATE | done, PR #50 |
| S2 M6 retarget | #5 | Injectable hardware detection, CHIPS M6 rows and results schema 1.1 | done, PR #51 |
| S2 M6 retarget | #6 | Retarget registry, references, README, SPEC and website to M6 | done, PR #52 |
| S2 M6 retarget | #7 | Drift regression test for M4 / 273 / 24GB | done, PR #53 |
| S3 Registry + download | #8 | Verify HF repo ids and license access | done, PR #59 |
| S3 Registry + download | #9 | Downloader size check with mocked-hub tests | done, PR #60 |
| S3 Registry + download | #10 | Download E4B weights | done, PR #63 |
| S4 Runtime layer | #11 | Runtime base interface and fake runtime | done, PR #66 |
| S4 Runtime layer | #12 | MLX runtime with lazy import | done, PR #67 |
| S4 Runtime layer | #13 | llama.cpp runtime with stub-server tests | done, PR #69 |
| S5 Quantization ladder | #14 | E4B multimodal conversion spike and ADR | done, PR #72 |
| S5 Quantization ladder | #15 | MLX converter | done, PR #73 |
| S5 Quantization ladder | #16 | GGUF converter | done, PR #74 |
| S5 Quantization ladder | #17 | Ladder orchestrator | done, PR #76 |
| S5 Quantization ladder | #18 | AWQ and GPTQ exports with faked dependencies | done, PR #75 |
| S5 Quantization ladder | #19 | Build real E4B rungs | done, PR #77 |
| S5 Quantization ladder | #78 | Labelled mlx-community E4B 4-bit cross-check (added in S5) | done, PR #79 |
| S6 Bench + report + memory | #20 | Memory sampler and spill definition | done, PR #82 |
| S6 Bench + report + memory | #21 | Bench orchestration integration test | done, PR #83 |
| S6 Bench + report + memory | #22 | Fake-runtime e2e in CI | done, PR #84 |
| S6 Bench + report + memory | #23 | First real E4B INT4 result | done, PR #85 |
| S7 Concurrency, power, cost | #24 | Concurrency ramp | done, PR #88 |
| S7 Concurrency, power, cost | #25 | Power sampler and sudo decision | done, PR #89 |
| S7 Concurrency, power, cost | #26 | Cost crossover with real inputs | done, PR #90 |
| S7 Concurrency, power, cost | #27 | Real concurrency run | done, PR #91 |
| S8 Analysis + plots | #28 | when_local_wins verdict with golden files | done, PR #95 |
| S8 Analysis + plots | #29 | Plots with golden checks | done, PR #96 |
| S9 Full measured ladder | #30 | Full MLX ladder runs | todo |
| S9 Full measured ladder | #31 | Full GGUF ladder runs | todo |
| S9 Full measured ladder | #32 | Commit curated results/m6-32gb/ | todo |
| S9 Full measured ladder | #33 | Stretch variants (12B, 26B-A4B, 31B) | todo |
| S10 Docs, Docker, website | #34 | README with real M6 numbers | todo |
| S10 Docs, Docker, website | #35 | Docker path checked | todo |
| S10 Docs, Docker, website | #36 | Website updated with measured M6 results | todo |
| S11 Slide deck | #37 | Slidev deck (12-slide arc, SPEC section 3) | todo |
| S12 Book, Part I | #38 | Book Part I (chapters 1-4) | todo |
| S13 Book, Part II | #39 | Book Part II (chapters 5-12) | todo |
| S14 Book, Part III | #40 | Book Part III (chapters 13-17) | todo |
| S15 Book, Part IV | #41 | Book Part IV (chapters 18-22), build and reader check | todo |
| S16 Final review + release | #42 | Opus-high whole-repo review | todo |
| S16 Final review + release | #43 | Fix whole-repo review findings | todo |
| S16 Final review + release | #44 | Tag v1.0.0 | todo |
