#!/bin/bash
#
# test_qwen4_dual_recipes.sh - Offline checks for the two-Spark Qwen4 recipes.
#
# Covers recipes/qwen4-35b-a3b-nvfp4-cluster.yaml and
# recipes/qwen4-35b-a3b-hybrid-cluster.yaml plus the guidance in
# docs/QWEN4_DUAL_SPARK.md. Everything runs with --dry-run against a null
# config and a synthetic two-node list: no Docker, no network, no cluster.
#
# Usage:
#   ./tests/test_qwen4_dual_recipes.sh              # quiet
#   ./tests/test_qwen4_dual_recipes.sh -v           # dump generated scripts
#   PYTHON=/path/to/venv/bin/python ./tests/test_qwen4_dual_recipes.sh
#

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
PYTHON="${PYTHON:-python3}"
VERBOSE="${1:-}"

NODES="10.0.0.1,10.0.0.2"
HEAD_IP="10.0.0.1"
WORKER_IP="10.0.0.2"

TESTS_PASSED=0
TESTS_FAILED=0

pass() { echo "[PASS] $1"; TESTS_PASSED=$((TESTS_PASSED + 1)); }
fail() { echo "[FAIL] $1"; TESTS_FAILED=$((TESTS_FAILED + 1)); }

require() {
    local label="$1" haystack="$2" needle="$3"
    if grep -qF -- "$needle" <<<"$haystack"; then
        pass "$label: $needle"
    else
        fail "$label: missing '$needle'"
    fi
}

forbid() {
    local label="$1" haystack="$2" needle="$3"
    if grep -qF -- "$needle" <<<"$haystack"; then
        fail "$label: forbidden '$needle' present"
    else
        pass "$label: no '$needle'"
    fi
}

if ! command -v "$PYTHON" >/dev/null 2>&1 && [ ! -x "$PYTHON" ]; then
    echo "[FAIL] python interpreter not found: $PYTHON"
    exit 1
fi
if ! "$PYTHON" -c 'import yaml' >/dev/null 2>&1; then
    echo "[FAIL] $PYTHON has no PyYAML; run with PYTHON=<venv python> (see docs/AGENT_DEVELOPMENT.md)"
    exit 1
fi

# recipe name | served model | expected gpu memory utilization
CASES=(
    "qwen4-35b-a3b-nvfp4-cluster|local-inference-lab/Qwen4-35B-A3B-NVFP4|0.75"
    "qwen4-35b-a3b-hybrid-cluster|ChironCourseworks/Qwen4-35B-A3B-GB10Hybrid|0.7"
)

for entry in "${CASES[@]}"; do
    IFS='|' read -r recipe model gmu <<<"$entry"
    echo "--- $recipe ---"

    output=$("$PYTHON" "$PROJECT_DIR/run-recipe.py" "$recipe" --dry-run \
        --config /dev/null -n "$NODES" 2>&1)
    status=$?
    if [ "$status" -ne 0 ]; then
        fail "$recipe dry-run exited $status"
        echo "$output"
        continue
    fi
    pass "$recipe dry-run exits 0"
    [ -n "$VERBOSE" ] && printf '%s\n' "$output"

    # Recipe metadata.
    require "$recipe header" "$output" "Recipe: "
    require "$recipe metadata" "$output" "Cluster only: Yes"
    require "$recipe metadata" "$output" "Container: vllm-node"
    require "$recipe metadata" "$output" "Nodes: $HEAD_IP, $WORKER_IP"
    require "$recipe metadata" "$output" "Solo mode: False"
    require "$recipe metadata" "$output" "Ray mode: False"

    # The download gate must track the served checkpoint.
    require "$recipe model" "$output" "Model: $model"
    require "$recipe command" "$output" "vllm serve $model "

    # Qwen4 enablement supplied by mods/qwen4.
    require "$recipe launcher" "$output" "--apply-mod mods/qwen4"
    require "$recipe command" "$output" "--tokenizer-mode qwen4"
    require "$recipe command" "$output" "--reasoning-parser qwen4"
    require "$recipe command" "$output" "--tool-call-parser qwen4"
    require "$recipe command" "$output" "--enable-auto-tool-choice"

    # Two-node topology: TP=2 across head + one worker.
    require "$recipe parallelism" "$output" "--tensor-parallel-size 2"
    require "$recipe launcher" "$output" "-t vllm-node "
    require "$recipe launcher" "$output" "-n $NODES"
    forbid "$recipe orchestration" "$output" "--nnodes"
    forbid "$recipe orchestration" "$output" "--node-rank"
    forbid "$recipe orchestration" "$output" "--master-addr"
    forbid "$recipe orchestration" "$output" "--headless"
    forbid "$recipe orchestration" "$output" "--distributed-executor-backend"

    # Throughput settings this recipe exists to pin down.
    require "$recipe scheduling" "$output" "--enable-prefix-caching"
    require "$recipe scheduling" "$output" "--enable-chunked-prefill"
    require "$recipe scheduling" "$output" "--max-num-batched-tokens 8192"
    require "$recipe scheduling" "$output" "--max-num-seqs 16"
    require "$recipe memory" "$output" "--gpu-memory-utilization $gmu"
    require "$recipe memory" "$output" "--engram-config '{\"disk_offload\": true}'"
    require "$recipe kv" "$output" "--kv-cache-dtype fp8"
    require "$recipe kernels" "$output" "--no-enable-flashinfer-autotune"

    # Speculative decoding: index sharing plus a quantized draft head.
    require "$recipe spec" "$output" '"method":"mtp"'
    require "$recipe spec" "$output" '"num_speculative_tokens":2'
    require "$recipe spec" "$output" '"index_share_for_mtp_iteration":true'
    require "$recipe spec" "$output" '"draft_lm_head_quantization":"nvfp4"'

    # RoCE allreduce path for cross-node allreduce, as in the other dual recipes.
    require "$recipe env" "$output" "-e VLLM_ENABLE_ROCE_ALLREDUCE=1"
    require "$recipe env" "$output" "-e VLLM_ROCE_ALLREDUCE_MAX_SIZE=2MB"
    require "$recipe env" "$output" "-e VLLM_ENGINE_READY_TIMEOUT_S=1800"

    # vllm-project/vllm#72239: a global b12x MoE backend rejects the
    # unquantized MTP MoE layer and aborts engine startup.
    forbid "$recipe b12x guard" "$output" "--moe-backend b12x"

    # CPU pinning is host-topology specific, so it stays off unless requested.
    forbid "$recipe cpuset" "$output" "--cpuset-cpus"

    # cluster_only must refuse solo launches.
    solo_output=$("$PYTHON" "$PROJECT_DIR/run-recipe.py" "$recipe" --dry-run \
        --config /dev/null --solo 2>&1)
    solo_status=$?
    if [ "$solo_status" -eq 0 ]; then
        fail "$recipe accepted --solo although cluster_only is true"
    else
        pass "$recipe rejects --solo (exit $solo_status)"
    fi
    require "$recipe solo guard" "$solo_output" "requires cluster mode"

    # The documented model must be the one the recipe downloads and serves.
    declared=$("$PYTHON" - "$PROJECT_DIR/recipes/$recipe.yaml" "$model" <<'PY'
import sys, yaml
recipe = yaml.safe_load(open(sys.argv[1]))
print("OK" if recipe.get("model") == sys.argv[2] else "MISMATCH")
PY
)
    if [ "$declared" = "OK" ]; then
        pass "$recipe model field matches served model"
    else
        fail "$recipe model field does not match served model"
    fi
done

# CPU pinning must reach launch-cluster.sh when asked for, and only then
# (docs/QWEN4_DUAL_SPARK.md, optimization ladder Tier 2).
pin_output=$("$PYTHON" "$PROJECT_DIR/run-recipe.py" qwen4-35b-a3b-nvfp4-cluster \
    --dry-run --config /dev/null -n "$NODES" --cpuset-cpus "5-9,15-19" 2>&1)
require "cpuset passthrough" "$pin_output" "--cpuset-cpus 5-9,15-19"

# The guidance document the recipes point at must exist and stay usable.
doc="$PROJECT_DIR/docs/QWEN4_DUAL_SPARK.md"
if [ -f "$doc" ]; then
    pass "docs/QWEN4_DUAL_SPARK.md exists"
    for section in "Fastest model" "Two Sparks" "optimization ladder" "Gated experiments" "need your authority" \
        "Baseline comparison" "Review log" "Decision records" "Verification record" \
        "Resuming on a DGX Spark" "Results log template"; do
        if grep -qiF -- "$section" "$doc"; then
            pass "doc covers '$section'"
        else
            fail "doc missing section about '$section'"
        fi
    done
else
    fail "docs/QWEN4_DUAL_SPARK.md is missing"
fi

echo
echo "Passed: $TESTS_PASSED  Failed: $TESTS_FAILED"
[ "$TESTS_FAILED" -eq 0 ]
