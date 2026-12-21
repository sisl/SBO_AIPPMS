#!/usr/bin/env bash
# Headless Rover Exploration demo (Table II, sigma_s = 0.1): runs the authors' GP belief-MDP
# MCTS-DPW + raster trials and the POMCP / POMCP-GCB baselines, then compares the mean
# rewards with the paper.
#   BUDGET   resource budget (30, 60 or 100; default 100)
#   TRIALS   number of random maps per method (paper: 50; default 15)
#   FIRST    index of the first map (default 1; map i is seeded with 1234 + i as upstream)
#   JOBS     parallel Julia processes, each running a contiguous block of trials (default 3)
#   METHODS  "bmdp pomdp" (default) or one of them
#   OUT_DIR  where the logs go (default: a new temporary directory)
set -euo pipefail
BUDGET="${BUDGET:-100}"
TRIALS="${TRIALS:-15}"
JOBS="${JOBS:-3}"
FIRST="${FIRST:-1}"
METHODS="${METHODS:-bmdp pomdp}"
OUT_DIR="${OUT_DIR:-$(mktemp -d)}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT_DIR"
logs=()
for m in $METHODS; do
    echo "[demo] $m: budget=$BUDGET trials=$FIRST..$(( FIRST + TRIALS - 1 )) jobs=$JOBS (logs in $OUT_DIR)"
    start=$(date +%s)
    pids=()
    first=$FIRST
    for j in $(seq 1 "$JOBS"); do
        n=$(( TRIALS / JOBS + (j <= TRIALS % JOBS ? 1 : 0) ))
        [ "$n" -gt 0 ] || continue
        log="$OUT_DIR/${m}_b${BUDGET}_trials${first}-$(( first + n - 1 )).log"
        julia --project="$SBO_ENV" "$HERE/run_trials.jl" "$m" "$BUDGET" "$n" "$first" > "$log" 2>&1 &
        pids+=("$!")
        logs+=("$log")
        first=$(( first + n ))
    done
    failed=0
    for p in "${pids[@]}"; do
        wait "$p" || failed=1
    done
    echo "[demo] $m finished in $(( $(date +%s) - start )) s"
    if [ "$failed" -ne 0 ]; then
        for l in "${logs[@]}"; do grep -E "ERROR" -A 5 "$l" || true; done
        echo "[demo] RESULT: FAIL ($m did not complete)"
        exit 1
    fi
done
grep -h -E "reward = |average planning time: " "${logs[@]}" || true
julia --project="$SBO_ENV" "$HERE/summarize.jl" "$BUDGET" "${logs[@]}"
