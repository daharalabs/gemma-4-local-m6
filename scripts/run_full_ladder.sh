#!/usr/bin/env bash
# Build every rung of one variant and benchmark each, end to end.
#
# Downloads the variant, builds full (bf16 / F16) -> eight_bit -> four_bit for the chosen target,
# then runs the harness on each rung and writes one results.json per rung. Every number
# it produces is measured on this machine; nothing is hardcoded.
#
# Usage:
#   scripts/run_full_ladder.sh E4B mlx
#   VARIANT=12B TARGET=gguf scripts/run_full_ladder.sh
set -euo pipefail

VARIANT="${1:-${VARIANT:-E4B}}"
TARGET="${2:-${TARGET:-mlx}}"
BUILD_DIR="${BUILD_DIR:-./models/build}"
RESULTS_DIR="${RESULTS_DIR:-./results/m6-32gb}"
ITERS="${ITERS:-5}"
MAX_TOKENS="${MAX_TOKENS:-128}"
COOLDOWN_S="${COOLDOWN_S:-60}"  # design §9: 60 s between rungs
FIRST_RUNG=1
FORCE_FLAG=""
[ "${FORCE:-0}" = "1" ] && FORCE_FLAG="--force"  # re-run over existing results

echo ">> variant=$VARIANT target=$TARGET"

# 1. Weights.
python -m models.download --variant "$VARIANT"

# 2. Build all three rungs for the target.
python -m quantize.ladder --variant "$VARIANT" --target "$TARGET" --rungs all --build-dir "$BUILD_DIR"

# 3. Benchmark each rung. The build path/quant-detail depends on the target.
mkdir -p "$RESULTS_DIR"
for RUNG in full eight_bit four_bit; do
  if [ "$TARGET" = "mlx" ]; then
    case "$RUNG" in
      full)       DETAIL="bf16"; MODEL="$BUILD_DIR/${VARIANT}-mlx-bf16" ;;
      eight_bit)  DETAIL="int8"; MODEL="$BUILD_DIR/${VARIANT}-mlx-int8" ;;
      four_bit)   DETAIL="int4"; MODEL="$BUILD_DIR/${VARIANT}-mlx-int4" ;;
    esac
    RUNTIME=mlx
  else
    case "$RUNG" in
      full)       DETAIL="F16";    MODEL="$BUILD_DIR/${VARIANT}-F16.gguf" ;;
      eight_bit)  DETAIL="Q8_0";   MODEL="$BUILD_DIR/${VARIANT}-Q8_0.gguf" ;;
      four_bit)   DETAIL="Q4_K_M"; MODEL="$BUILD_DIR/${VARIANT}-Q4_K_M.gguf" ;;
    esac
    RUNTIME=llamacpp
  fi

  if [ ! -e "$MODEL" ]; then
    # The ladder above stops with an error if a rung fails, so a missing rung is a bug in the
    # names this script expects (they must match quantize.ladder.rung_path), not something to skip.
    echo "!! $RUNG rung not found at $MODEL after the ladder ran" >&2
    exit 1
  fi

  if [ "$FIRST_RUNG" = "0" ]; then
    echo ">> cooling down ${COOLDOWN_S}s before the next rung"
    sleep "$COOLDOWN_S"
  fi
  FIRST_RUNG=0
  echo ">> benchmarking $VARIANT $RUNG ($DETAIL)"
  EXTRA=()
  [ "$RUNTIME" = "llamacpp" ] && EXTRA=(--spawn-server)
  python -m harness.bench \
    --model "$MODEL" --variant "$VARIANT" --runtime "$RUNTIME" \
    --quant "$RUNG" --quant-detail "$DETAIL" \
    --iters "$ITERS" --max-tokens "$MAX_TOKENS" --require-quiet ${FORCE_FLAG} \
    --out "$RESULTS_DIR/${VARIANT}-${RUNTIME}-${DETAIL}.json" ${EXTRA[@]+"${EXTRA[@]}"}
done

echo ">> done. Charts:  python -m analysis.plots '$RESULTS_DIR/${VARIANT}-*.json'"
echo ">> verdict:      python -m analysis.when_local_wins --results <one of the $RESULTS_DIR/${VARIANT}-*.json above>"
