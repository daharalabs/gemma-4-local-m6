#!/usr/bin/env bash
# A short sanity run that proves the harness works, without needing a large download.
#
# It checks the parts that do not require weights (the registry, the memory math, the
# roofline, the report envelope gate), and then, if you point SMOKE_MODEL at a built
# model, runs a tiny 16-token benchmark end to end. This is how you confirm the code
# path is healthy before committing to a full ladder run.
#
# Usage:
#   scripts/smoke.sh
#   SMOKE_MODEL=./models/build/E2B-mlx-int4 SMOKE_VARIANT=E2B scripts/smoke.sh
set -euo pipefail

echo ">> 1. registry + memory math + report-envelope tests"
python -m pytest -q

echo ">> 2. roofline worked example (FACTS §8)"
python -m harness.roofline

echo ">> 3. cost crossover arithmetic on synthetic smoke inputs (not a price, a rate or a measurement)"
python -m harness.cost --tokens-per-sec 40 --power-watts 25 --electricity-rate 0.10 \
    --machine-cost 1000 --currency USD --electricity-rate-source "smoke-test input" \
    --machine-cost-source "smoke-test input"

if [ -n "${SMOKE_MODEL:-}" ]; then
  VARIANT="${SMOKE_VARIANT:-E2B}"
  echo ">> 4. tiny end-to-end benchmark on $SMOKE_MODEL"
  python -m harness.bench \
    --model "$SMOKE_MODEL" --variant "$VARIANT" --runtime "${SMOKE_RUNTIME:-mlx}" \
    --quant four_bit --quant-detail "${SMOKE_DETAIL:-int4}" \
    --iters 2 --max-tokens 16 --force --out results/smoke.json
  echo ">> smoke results written to results/smoke.json"
else
  echo ">> 4. skipped end-to-end benchmark (set SMOKE_MODEL to a built model to run it)"
fi

echo ">> smoke ok"
