#!/usr/bin/env bash
set -euo pipefail

# Verify 100% TLA+ <-> Rust synchronization:
# 1. Run structural Spec-to-Code Drift Guard + Live Refinement Trace Validators + all 6 Rust BFS
#    Safety & Temporal-Liveness model checkers.
# 2. If Java + tla2tools.jar are available (or TLA2TOOLS_JAR is set), run real TLA+ TLC across
#    all specs/*.tla + specs/*.cfg!

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== [1/2] Running Rust TLA+ BFS Model Checkers + Live Refinement Trace + Drift Guard ==="
cargo test --release --test tla_model_check --test tla_refinement_trace

TLA_JAR="${TLA2TOOLS_JAR:-/tmp/tla2tools.jar}"
if command -v java >/dev/null 2>&1 && [[ -f "$TLA_JAR" ]]; then
    echo "=== [2/2] Running real TLA+ TLC across all specs/*.tla ==="
    for cfg in specs/*.cfg; do
        spec="${cfg%.cfg}.tla"
        echo "--- TLC: $spec ($cfg) ---"
        java -XX:+UseParallelGC -cp "$TLA_JAR" tlc2.TLC \
            -deadlock -workers auto -config "$cfg" "$spec"
    done
    echo "ALL TLA+ TLC MODELS PASSED!"
else
    echo "=== [2/2] Skipping Java TLC (install Java 17+ and set TLA2TOOLS_JAR=/path/to/tla2tools.jar to run TLC) ==="
fi
