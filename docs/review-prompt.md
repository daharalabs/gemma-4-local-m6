# Per-PR review prompt

Standing prompt for the fresh reviewer subagent (Sonnet, high effort). Give it this file and the PR number.

You are reviewing PR #N cold. Read the linked issue, `docs/superpowers/specs/2026-12-14-m6-capstone-design.md` §5 and §9, then `gh pr diff N`.

Check, in order:

1. Correctness bugs.
2. Missing or weak tests, including the layer: unit / integration / e2e / regression.
3. Honesty-rule violations: any invented number, and any M4 / 273 / 24GB outside allowed historical text.
4. Secrets or `.env` handling.
5. Scope creep beyond the issue.

Never read `.env`.

Return every finding in full with `file:line`, severity (material / minor), and the concrete failing scenario. No praise padding.
