#!/usr/bin/env bash
set -euo pipefail

# Verify 100% TLA+ <-> Rust synchronization across ALL 9 specs / 11 TLC configs:
# 1. Run Drift Guards (root 15/15 + S0 5/5), Live Refinement Traces (10/10 + 3/3), and Rust BFS (9/9 + 3/3 M58).
# 2. Run real Java TLA+ TLC across all 9 specs / 11 .cfg files with isolated `-metadir` and exact
#    parsed state-count verification (NO `-cleanup`!). Fails closed unless `ALLOW_SKIP_TLC=1`.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== [1/2] Running Drift Guards + Live Refinement Traces + Rust TLA+ BFS Checkers ==="
cargo test --release --test soundness_drift_guard --test tla_refinement_trace --test tla_model_check
cargo test --locked --manifest-path soundness/Cargo.toml --release --test s0_drift_guard --test m58_bfs_liveness --test m58_refinement_trace

resolve_java() {
    local candidate="${JAVA_BIN:-java}"
    if command -v "$candidate" >/dev/null 2>&1; then
        command -v "$candidate"
        return 0
    fi
    if [[ -x "$candidate" ]]; then
        printf '%s\n' "$candidate"
        return 0
    fi
    local nix_java
    nix_java="$(ls -d /nix/store/*openjdk*21*/bin/java 2>/dev/null | head -n 1 || true)"
    if [[ -n "$nix_java" && -x "$nix_java" ]]; then
        printf '%s\n' "$nix_java"
        return 0
    fi
    nix_java="$(ls -d /nix/store/*jdk*/bin/java 2>/dev/null | head -n 1 || true)"
    if [[ -n "$nix_java" && -x "$nix_java" ]]; then
        printf '%s\n' "$nix_java"
        return 0
    fi
    return 1
}

resolve_tla_spec_for_cfg() {
    local cfg="$1"
    local direct="${cfg%.cfg}.tla"
    if [[ "$cfg" == "soundness/tla/M58BaseDeltaReorgAutoSeal.cfg" \
       || "$cfg" == "soundness/tla/M58BaseDeltaReorgRetireCap.cfg" ]]; then
        if [[ -e "$direct" ]]; then
            echo "ERROR: forbidden shadow TLA+ module $direct (must use soundness/tla/M58BaseDeltaReorg.tla)" >&2
            exit 1
        fi
        printf '%s\n' "soundness/tla/M58BaseDeltaReorg.tla"
    elif [[ -f "$direct" ]]; then
        printf '%s\n' "$direct"
    else
        echo "ERROR: cannot find matching .tla module for $cfg" >&2
        exit 1
    fi
}

expected_tlc_counts() {
    case "$1" in
        DoubleRootAndEpochAlloc)       echo "1624 306" ;;
        AsyncCheckpointAndReorg)       echo "1120 406" ;;
        CompactionAndTailTruncate)     echo "1301 349" ;;
        FormatV4DualTreeCommit)        echo "48641 8968" ;;
        StorageFilterAndWipeCoherence) echo "318833 93752" ;;
        CodeSlabCrashRecovery)         echo "24622 1667" ;;
        LeafDirAndHotBucketCoherence)  echo "2620226 376546" ;;
        BlockJournalCrashAndReorg)     echo "32179 8461" ;;
        M58BaseDeltaReorg)             echo "8138326 1576341" ;;
        M58BaseDeltaReorgAutoSeal)     echo "5094150 1072325" ;;
        M58BaseDeltaReorgRetireCap)    echo "7048358 1366229" ;;
        *)
            echo "ERROR: unregistered TLC config '$1'" >&2
            exit 1
            ;;
    esac
}

JAVA_EXE="$(resolve_java || true)"
TLA_JAR="${TLA2TOOLS_JAR:-}"
if [[ -z "$TLA_JAR" ]]; then
    TLA_JAR="$(ls -d /nix/store/*tlaplus*/share/java/tla2tools.jar 2>/dev/null | head -n 1 || true)"
fi
if [[ -z "$TLA_JAR" && -f /tmp/tla2tools.jar ]]; then
    TLA_JAR="/tmp/tla2tools.jar"
fi

if [[ -n "$JAVA_EXE" && -x "$JAVA_EXE" && -n "$TLA_JAR" && -f "$TLA_JAR" ]]; then
    echo "=== [2/2] Running real TLA+ TLC across all 9 specs / 11 .cfg files (exact state counts) ==="
    TLC_TMP="$(mktemp -d)"
    trap 'rm -rf "$TLC_TMP"' EXIT
    CFG_COUNT=0
    TOTAL_GEN=0
    TOTAL_DIST=0
    for cfg in specs/*.cfg soundness/tla/*.cfg; do
        spec="$(resolve_tla_spec_for_cfg "$cfg")"
        stem="$(basename "$cfg" .cfg)"
        read -r exp_gen exp_dist <<<"$(expected_tlc_counts "$stem")"
        CFG_COUNT=$((CFG_COUNT + 1))
        log_file="$TLC_TMP/${stem}.log"
        echo "--- TLC [$CFG_COUNT/11]: $spec ($cfg) ---"
        "$JAVA_EXE" -XX:+UseParallelGC -cp "$TLA_JAR" tlc2.TLC \
            -workers auto -metadir "$TLC_TMP/$stem" -config "$cfg" "$spec" | tee "$log_file"
        grep -q "Model checking completed. No error has been found." "$log_file"
        read -r got_gen got_dist <<<"$(grep -E '^[0-9]+ states generated, [0-9]+ distinct states found' "$log_file" | tail -n 1 | awk '{print $1, $4}')"
        if [[ "$got_gen" != "$exp_gen" || "$got_dist" != "$exp_dist" ]]; then
            echo "ERROR: TLC state-count drift on $stem: got ($got_gen / $got_dist), expected ($exp_gen / $exp_dist)!" >&2
            exit 1
        fi
        TOTAL_GEN=$((TOTAL_GEN + got_gen))
        TOTAL_DIST=$((TOTAL_DIST + got_dist))
    done
    if [[ "$CFG_COUNT" -ne 11 || "$TOTAL_GEN" -ne 23329380 || "$TOTAL_DIST" -ne 4505350 ]]; then
        echo "ERROR: TLC aggregate mismatch: cfgs=$CFG_COUNT gen=$TOTAL_GEN dist=$TOTAL_DIST" >&2
        exit 1
    fi
    echo "ALL 9/9 TLA+ TLC SPECS (11/11 .cfg RUNS: $TOTAL_GEN gen / $TOTAL_DIST distinct) PASSED!"
elif [[ "${ALLOW_SKIP_TLC:-0}" == "1" ]]; then
    echo "=== [2/2] PARTIAL: Skipped Java TLC (ALLOW_SKIP_TLC=1) ==="
else
    echo "ERROR: Java or tla2tools.jar not found (set JAVA_BIN / TLA2TOOLS_JAR, or ALLOW_SKIP_TLC=1)." >&2
    exit 1
fi
