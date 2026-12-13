#!/usr/bin/env bash
set -euo pipefail

# Verify 100% TLA+ <-> Rust synchronization:
# 1. Run Un-Bypassable Model-Implementation Drift Guard + 7 Live Refinement Trace Validators +
#    all 7 Rust BFS Safety & Temporal-Liveness model checkers.
# 2. If Java + tla2tools.jar are available (or TLA2TOOLS_JAR is set), run real TLA+ TLC across
#    all specs/*.tla + specs/*.cfg!

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== [1/2] Running Drift Guard + 7 Live Refinement Traces + 7 Rust TLA+ BFS Model Checkers ==="
cargo test --release --test soundness_drift_guard --test tla_refinement_trace --test tla_model_check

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
