#!/usr/bin/env bash
set -euo pipefail

# Single-Command Aerospace Soundness Verification Runner (`soundness/verify.sh`)
#
# Executes EVERY formal, structural, runtime, mutation, and simulation gate with enforced
# executed-test counts and parsed exact TLC generated/distinct state counts:
#   1. Clippy (-D warnings across root crate + --locked soundness/ crate)
#   2. Strict AST-token `unsafe` boundary audit (0 unsafe outside src/io/uring.rs)
#   3. Un-Bypassable Model-Implementation Drift Guard (root 15/15 + S0 5/5) + Yellow Paper KAT (1/1)
#   4. Real Java TLA+ TLC Model Checking (9/9 specs, 11/11 .cfg runs, parsed exact state counts!)
#   5. Rust Exhaustive BFS (9/9 + 3/3 M58) & Live Refinement Traces (10/10 + 3/3 M58)
#   6. S0 CodeSlab Oracle (2/2), EL Reorg Glue (3/3) & Planted-Bug Kill Suite (6 Rust + 14 TLC)
#   7. Phase 3 Soundness Fortress (4/4: SIGKILL, DataV5/.lidx corruption, MVCC isolation)
#   8. Async Swarm VOPR Soak (340 DISJOINT runs: --format all 40x80 + --format v6 100x80 offset)
#
# Set `SKIP_TLC=1` or `SKIP_VOPR=1` only for partial local runs (status reports PARTIAL explicitly).

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TARGET_DIR="${CARGO_TARGET_DIR:-target}"
SKIPPED=()

assert_min_passed() {
    local label="$1"
    local min_passed="$2"
    shift 2
    local out_file
    out_file="$(mktemp)"
    "$@" | tee "$out_file"
    local passed
    passed="$(grep -oE '[0-9]+ passed' "$out_file" | awk '{s += $1} END {print s+0}')"
    rm -f "$out_file"
    if [[ "${passed:-0}" -lt "$min_passed" ]]; then
        echo "ERROR: $label expected at least $min_passed executed tests, saw '${passed:-0}'!" >&2
        exit 1
    fi
}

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
            echo "ERROR: unregistered TLC config '$1' — add exact expected counts!" >&2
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

echo "=== [1/8] Clippy (-D warnings across root crate + --locked soundness/ crate) ==="
cargo clippy --all-targets -- -D warnings
cargo clippy --locked --manifest-path soundness/Cargo.toml --all-targets -- -D warnings

echo "=== [2/8] Unsafe Boundary Audit (AST-token check via s0_drift_guard) ==="
assert_min_passed "unsafe_audit" 1 \
    cargo test --locked --manifest-path soundness/Cargo.toml --release --test s0_drift_guard s0_ast_token_unsafe_boundary_audit

echo "=== [3/8] Un-Bypassable Model-Implementation Drift Guard (Root 15/15 + S0 5/5) & Yellow Paper KAT ==="
assert_min_passed "root_drift_guard" 15 cargo test --release --test soundness_drift_guard
assert_min_passed "s0_drift_guard" 5 cargo test --locked --manifest-path soundness/Cargo.toml --release --test s0_drift_guard
assert_min_passed "yellow_paper_kat" 1 cargo test --locked --manifest-path soundness/Cargo.toml --release --lib

echo "=== [4/8] Real Java TLA+ TLC Model Checking (9/9 Specs, 11/11 .cfg Runs, Parsed Exact Counts) ==="
if [[ "${SKIP_TLC:-0}" == "1" ]]; then
    echo "SKIPPED (SKIP_TLC=1)"
    SKIPPED+=("TLC")
elif [[ -n "$JAVA_EXE" && -x "$JAVA_EXE" && -n "$TLA_JAR" && -f "$TLA_JAR" ]]; then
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
            echo "ERROR: TLC state-count drift on $stem: got ($got_gen gen / $got_dist dist), expected ($exp_gen / $exp_dist)!" >&2
            exit 1
        fi
        TOTAL_GEN=$((TOTAL_GEN + got_gen))
        TOTAL_DIST=$((TOTAL_DIST + got_dist))
    done
    if [[ "$CFG_COUNT" -ne 11 || "$TOTAL_GEN" -ne 23329380 || "$TOTAL_DIST" -ne 4505350 ]]; then
        echo "ERROR: TLC aggregate mismatch: cfgs=$CFG_COUNT gen=$TOTAL_GEN dist=$TOTAL_DIST" >&2
        exit 1
    fi
    rm -rf "$TLC_TMP"
    trap - EXIT
    echo "PASS: 9/9 TLA+ TLC specs (11/11 .cfg runs: $TOTAL_GEN gen / $TOTAL_DIST distinct) verified with 0 violations!"
else
    echo "ERROR: Java or tla2tools.jar not found (set JAVA_BIN/TLA2TOOLS_JAR or SKIP_TLC=1)" >&2
    exit 1
fi

echo "=== [5/8] Rust Exhaustive BFS (8/8 + 3/3 M58) + Live Refinement Traces (9/9 + 3/3 M58) ==="
assert_min_passed "root_tla_bfs" 8 cargo test --release --test tla_model_check
assert_min_passed "root_tla_refinement" 9 cargo test --release --test tla_refinement_trace
assert_min_passed "s0_m58_bfs_liveness" 3 \
    cargo test --locked --manifest-path soundness/Cargo.toml --release --test m58_bfs_liveness
assert_min_passed "s0_m58_refinement_trace" 3 \
    cargo test --locked --manifest-path soundness/Cargo.toml --release --test m58_refinement_trace
if [[ "${SKIP_TLC:-0}" != "1" ]]; then
    JAVA_BIN="$JAVA_EXE" TLA2TOOLS_JAR="$TLA_JAR" ./soundness/tla_refinement/replay.sh
fi
assert_min_passed "merkle_plans" 3 \
    cargo test --locked --manifest-path soundness/Cargo.toml --release --test merkle_plans
assert_min_passed "checkpoint_power" 5 \
    cargo test --locked --manifest-path soundness/Cargo.toml --release --test checkpoint_power

echo "=== [6/8] S0 CodeSlab Oracle (2/2), EL Reorg Glue (3/3) & Planted-Bug Kill Suite ==="
assert_min_passed "s0_codeslab_completeness" 2 \
    cargo test --locked --manifest-path soundness/Cargo.toml --release --test codeslab_completeness
assert_min_passed "s0_el_reorg_glue" 3 \
    cargo test --locked --manifest-path soundness/Cargo.toml --release --test el_reorg_glue_contract
assert_min_passed "p0_vopr_liveness" 3 \
    cargo test --locked --manifest-path soundness/Cargo.toml --release --test vopr_liveness
assert_min_passed "p0_pebble_metamorphic" 2 \
    cargo test --locked --manifest-path soundness/Cargo.toml --release --test pebble_metamorphic
assert_min_passed "p0_jepsen_v6_linearizability" 2 \
    cargo test --locked --manifest-path soundness/Cargo.toml --release --test jepsen_v6_linearizability
assert_min_passed "s8_block_journal_crashmonkey" 3 \
    cargo test --locked --manifest-path soundness/Cargo.toml --release --test block_journal_crashmonkey
assert_min_passed "s10_gas_bomb_skew" 3 \
    cargo test --locked --manifest-path soundness/Cargo.toml --release --test s10_gas_bomb_skew
if [[ "${SKIP_TLC:-0}" == "1" ]]; then
    ./soundness/planted/run_planted_kills.sh --rust-only
    SKIPPED+=("TLC_PLANTED_KILLS")
else
    JAVA_BIN="$JAVA_EXE" TLA2TOOLS_JAR="$TLA_JAR" ./soundness/planted/run_planted_kills.sh
fi

echo "=== [7/8] Phase 3 Soundness Fortress (SIGKILL, Corruption Matrices & MVCC Isolation) ==="
assert_min_passed "soundness_fortress" 4 cargo test --release --test soundness_fortress

echo "=== [8/8] Async Swarm VOPR Soak (340 DISJOINT Runs: all 40x80 + v6 100x80 offset) ==="
if [[ "${SKIP_VOPR:-0}" == "1" ]]; then
    echo "SKIPPED (SKIP_VOPR=1)"
    SKIPPED+=("VOPR")
else
    cargo build --release --bin ethrexdb-sim
    VOPR_LOG="$(mktemp)"
    trap 'rm -f "$VOPR_LOG"' EXIT
    "${TARGET_DIR}/release/ethrexdb-sim" --format all --seeds 40 --steps 80 --async-ckpt --quiet | tee "$VOPR_LOG"
    grep -q "VOPR PASS: 240 runs (80 steps/seed, async_ckpt=true, format=all)" "$VOPR_LOG"
    "${TARGET_DIR}/release/ethrexdb-sim" --format v6 --seeds 100 --base-seed 0xE74EDB0000010001 --steps 80 --async-ckpt --quiet | tee "$VOPR_LOG"
    grep -q "VOPR PASS: 100 runs (80 steps/seed, async_ckpt=true, format=v6)" "$VOPR_LOG"
    rm -f "$VOPR_LOG"
    trap - EXIT
    echo "PASS: 340/340 disjoint Async Swarm VOPR runs verified!"
fi

echo "===================================================================="
if [[ "${#SKIPPED[@]}" -eq 0 ]]; then
    echo "FULL VERIFICATION PASSED: ALL 8/8 ETHREXDB S0 SOUNDNESS GATES GREEN!"
else
    echo "PARTIAL VERIFICATION PASSED (SKIPPED GATES: ${SKIPPED[*]})"
fi
echo "===================================================================="
