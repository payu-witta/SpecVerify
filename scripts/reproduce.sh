#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SV_ENV_ROOT="${SV_ENV_ROOT:-$HOME/specverify-env}"
BUILD_DIR="${BUILD_DIR:-$HOME/specverify-builds/reproduce}"
CACHE_DIR="${SPECVERIFY_CACHE_DIR:-$REPO_ROOT/cache}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/results}"
SPLIT="${SPLIT:-confirm}"
PROTOCOL_SHA256="${PROTOCOL_SHA256:-}"
SEED="${SEED:-94201}"

source "$SV_ENV_ROOT/activate.sh"
export SPECVERIFY_CACHE_DIR="$CACHE_DIR"
export SPECVERIFY_SPEC_BENCH="$CACHE_DIR/spec_bench/question.jsonl"
export PYTHONPATH="$BUILD_DIR:$REPO_ROOT/python:${PYTHONPATH:-}"

cmake -S "$REPO_ROOT" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES:-75;89}" \
    -DSPECVERIFY_BUILD_TESTS=ON \
    -DSPECVERIFY_BUILD_BENCH=ON \
    -DSPECVERIFY_BUILD_PYTHON=ON
cmake --build "$BUILD_DIR" -j2

"$BUILD_DIR/specverify_tests"
python "$REPO_ROOT/tests/test_pilot_py.py"
pytest -v "$REPO_ROOT/tests/python"

if [ ! -f "$SPECVERIFY_SPEC_BENCH" ]; then
    mkdir -p "$(dirname "$SPECVERIFY_SPEC_BENCH")"
    curl -fsSL "https://raw.githubusercontent.com/hemingkx/Spec-Bench/6d56ad244a33674f6138b35a38fe3706166104a9/data/spec_bench/question.jsonl" -o "$SPECVERIFY_SPEC_BENCH"
fi

UNLOCK_FLAG=""
if [ "$SPLIT" = "confirm" ]; then
    UNLOCK_FLAG="--unlock-confirm"
fi

for PAIR in smollm2 qwen25; do
    if [ ! -d "$CACHE_DIR/traces/$SPLIT/$PAIR/W1" ]; then
        python "$REPO_ROOT/scripts/capture_traces.py" \
            --pair "$PAIR" --split "$SPLIT" $UNLOCK_FLAG \
            --spec-bench-path "$SPECVERIFY_SPEC_BENCH" \
            --out-root "$CACHE_DIR/traces" \
            --num-contexts 16 --draft-len 8 --seed "$SEED" --include-w0
    fi
done

python "$REPO_ROOT/scripts/run_evaluation.py" \
    --split "$SPLIT" $UNLOCK_FLAG \
    --protocol-version v1 \
    --protocol-sha256 "${PROTOCOL_SHA256:-unfrozen}" \
    --frozen-variant FusedTwoLaunchBlockPerPos \
    --threads-per-block 1024 \
    --traces-root "$CACHE_DIR/traces" \
    --spec-bench-path "$SPECVERIFY_SPEC_BENCH" \
    --out-dir "$OUT_DIR" \
    --seed "$SEED"
