#!/usr/bin/env bash
set -euo pipefail

# Planted-Bug Mutation Harness (100% Kill-Rate Verification)
#
# Usage:
#   ./soundness/planted/run_planted_kills.sh              # Full (Rust + Real Java TLC kills)
#   ./soundness/planted/run_planted_kills.sh --rust-only  # Rust oracle planted-bug suite only
#   ./soundness/planted/run_planted_kills.sh --tlc-only   # Real Java TLC baseline + 9 mutants only
#
# Proves our soundness oracles actively CATCH injected bugs and never silently pass:
#   1. Rust oracle planted-bug suite in `soundness/tests/planted_bug_kills.rs` (7 suites covering
#      real shared Drift Guard core 1A-1K, decoded-field forged-CRC Merkle/proof 2A-2C, Reorg DB
#      + strict executable TLA+ trace 3A-3U, isolated reverse CodeSlab oracle 4A-4C, L2
#      BlockJournal protocol/spec/runtime kills 8A-8L, and source mutations of the CodeSlab write
#      path, its store and the proof path 6A-6O, and archive snapshot primitives 7A-7H).
#   2. Real Java TLC clean baselines + 14 planted-bug kills (5A-5I on M58BaseDeltaReorg + 5J-5N
#      on BlockJournalCrashAndReorg) on ephemeral copies in `mktemp -d` with isolated `-metadir`
#      (zero tracked edits, zero `./states` cleanup hazards!).

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

MODE="full"
case "${1:-}" in
    "") MODE="full" ;;
    "--rust-only") MODE="rust-only" ;;
    "--tlc-only") MODE="tlc-only" ;;
    *)
        echo "Usage: $0 [--rust-only | --tlc-only]" >&2
        exit 2
        ;;
esac

if [[ "$MODE" != "tlc-only" ]]; then
    echo "=== [Planted Rust] Running Rust Oracle Planted-Bug Mutation Suite (soundness/ crate) ==="
    OUT_FILE="$(mktemp)"
    trap 'rm -f "$OUT_FILE"' EXIT
    cargo test --locked --manifest-path soundness/Cargo.toml --release --test planted_bug_kills -- --nocapture | tee "$OUT_FILE"
    PASSED="$(grep -oE '[0-9]+ passed' "$OUT_FILE" | tail -n 1 | awk '{print $1}')"
    if [[ "${PASSED:-0}" -lt 7 ]]; then
        echo "ERROR: Expected at least 7 executed planted-bug Rust tests, saw '${PASSED:-0}'!" >&2
        exit 1
    fi
    echo "  [VERIFIED] Rust planted-bug suites executed & passed: $PASSED/7 (100% kill rate)"
    rm -f "$OUT_FILE"
    trap - EXIT
fi

if [[ "$MODE" == "rust-only" ]]; then
    echo "ALL RUST PLANTED-BUG MUTATION GATES KILLED ($PASSED/7 Rust suites = 100% KILL RATE)!"
    exit 0
fi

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

JAVA_EXE="$(resolve_java || true)"
TLA_JAR="${TLA2TOOLS_JAR:-}"
if [[ -z "$TLA_JAR" ]]; then
    TLA_JAR="$(ls -d /nix/store/*tlaplus*/share/java/tla2tools.jar 2>/dev/null | head -n 1 || true)"
fi
if [[ -z "$TLA_JAR" && -f /tmp/tla2tools.jar ]]; then
    TLA_JAR="/tmp/tla2tools.jar"
fi

if [[ -z "$JAVA_EXE" || ! -x "$JAVA_EXE" || -z "$TLA_JAR" || ! -f "$TLA_JAR" ]]; then
    echo "ERROR: Java or tla2tools.jar not found; cannot run TLC planted-bug kills (set JAVA_BIN / TLA2TOOLS_JAR)." >&2
    exit 1
fi

echo "=== [Planted TLC] Running Clean TLC Baselines + 13 Real Java TLC Planted-Bug Kills ==="
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

# Clean baseline FIRST: proves unmodified M58BaseDeltaReorg.tla has 0 violations before mutants run!
BASE_META="$TMP_DIR/meta_baseline"
BASE_LOG="$TMP_DIR/baseline.log"
"$JAVA_EXE" -XX:+UseParallelGC -cp "$TLA_JAR" tlc2.TLC \
    -workers auto -metadir "$BASE_META" \
    -config soundness/tla/M58BaseDeltaReorg.cfg \
    soundness/tla/M58BaseDeltaReorg.tla >"$BASE_LOG" 2>&1
if ! grep -q "Model checking completed. No error has been found." "$BASE_LOG"; then
    echo "ERROR: Clean TLC baseline did NOT pass cleanly!" >&2
    cat "$BASE_LOG" >&2
    exit 1
fi
echo "  [BASELINE PASS] Clean M58BaseDeltaReorg.tla -> $(grep 'states generated' "$BASE_LOG" | tail -n 1)"

run_tlc_expect_kill() {
    local label="$1"
    local spec_file="$2"
    local cfg_file="$3"
    local expected_pattern="$4"
    local meta_dir="$TMP_DIR/meta_${label}"
    local log_file="$TMP_DIR/${label}.log"

    set +e
    "$JAVA_EXE" -XX:+UseParallelGC -cp "$TLA_JAR" tlc2.TLC \
        -workers auto -metadir "$meta_dir" \
        -config "$cfg_file" "$spec_file" >"$log_file" 2>&1
    local rc=$?
    set -e

    if [[ $rc -eq 0 ]]; then
        echo "ERROR: Planted TLC bug '$label' SURVIVED (TLC exited 0)!" >&2
        cat "$log_file" >&2
        exit 1
    fi
    if ! grep -qE "$expected_pattern" "$log_file"; then
        echo "ERROR: Planted TLC bug '$label' failed unexpectedly (did not match /$expected_pattern/)!" >&2
        cat "$log_file" >&2
        exit 1
    fi
    echo "  [KILLED] $label -> $(grep -m1 -E "$expected_pattern" "$log_file")"
}

# Mutation 5A: Break ReorgRollback floor guard (allow rolling back past rollbackFloor!)
M5A_DIR="$TMP_DIR/m5a"
mkdir -p "$M5A_DIR"
cp soundness/tla/M58BaseDeltaReorg.cfg "$M5A_DIR/M58BaseDeltaReorg.cfg"
python3 - <<'PY' soundness/tla/M58BaseDeltaReorg.tla "$M5A_DIR/M58BaseDeltaReorg.tla"
import sys
src = open(sys.argv[1]).read()
old = """ReorgRollback(d) ==
    /\\ ~crashed
    /\\ Len(ring) > rollbackFloor
    /\\ d \\in 1..(Len(ring) - rollbackFloor)"""
new = """ReorgRollback(d) ==
    /\\ ~crashed
    /\\ Len(ring) > 0
    /\\ d \\in 1..Len(ring)"""
assert old in src, "mutation target 5A not found"
open(sys.argv[2], "w").write(src.replace(old, new, 1))
PY
run_tlc_expect_kill \
    "5A_rollback_past_floor" \
    "$M5A_DIR/M58BaseDeltaReorg.tla" \
    "$M5A_DIR/M58BaseDeltaReorg.cfg" \
    "Invariant ParentChainLinkageAndFloorSafety is violated"

# Mutation 5B: Break M58 DeltaLeafOverlay unconditional pruning of retired PIDs!
M5B_DIR="$TMP_DIR/m5b"
mkdir -p "$M5B_DIR"
cp soundness/tla/M58BaseDeltaReorg.cfg "$M5B_DIR/M58BaseDeltaReorg.cfg"
python3 - <<'PY' soundness/tla/M58BaseDeltaReorg.tla "$M5B_DIR/M58BaseDeltaReorg.tla"
import sys
src = open(sys.argv[1]).read()
old = "IF delta[b].present /\\ delta[b].pid \\notin newlyRetired"
new = "IF delta[b].present"
assert old in src, "mutation target 5B not found"
open(sys.argv[2], "w").write(src.replace(old, new, 1))
PY
run_tlc_expect_kill \
    "5B_stale_delta_without_prune" \
    "$M5B_DIR/M58BaseDeltaReorg.tla" \
    "$M5B_DIR/M58BaseDeltaReorg.cfg" \
    "Invariant (M58BaseDeltaLookupRefinement|M58DeltaDisjointAndBounded) is violated"

# Mutation 5C: Corrupt checkpointed physical value (`lastVal(1)` -> `2 - lastVal(1)`) while
# independent `logicalDurable` records the true committed value -> proves oracle is NON-CIRCULAR!
M5C_DIR="$TMP_DIR/m5c"
mkdir -p "$M5C_DIR"
cp soundness/tla/M58BaseDeltaReorg.cfg "$M5C_DIR/M58BaseDeltaReorg.cfg"
python3 - <<'PY' soundness/tla/M58BaseDeltaReorg.tla "$M5C_DIR/M58BaseDeltaReorg.tla"
import sys
src = open(sys.argv[1]).read()
old = "THEN [birthGen |-> newGen, val |-> lastVal(1)]"
new = "THEN [birthGen |-> newGen, val |-> 2 - lastVal(1)]"
assert old in src, "mutation target 5C not found"
open(sys.argv[2], "w").write(src.replace(old, new, 1))
PY
run_tlc_expect_kill \
    "5C_corrupt_checkpoint_value_vs_logical_oracle" \
    "$M5C_DIR/M58BaseDeltaReorg.tla" \
    "$M5C_DIR/M58BaseDeltaReorg.cfg" \
    "Invariant M58BaseDeltaLookupRefinement is violated"

# Mutation 5D: Reverse checkpoint fold order in `lastVal(b)` (pick OLDEST instead of NEWEST overlay)!
# Proves `logicalDurable' = ring[k].logicalAfter` is genuinely independent of `lastVal`!
M5D_DIR="$TMP_DIR/m5d"
mkdir -p "$M5D_DIR"
cp soundness/tla/M58BaseDeltaReorg.cfg "$M5D_DIR/M58BaseDeltaReorg.cfg"
python3 - <<'PY' soundness/tla/M58BaseDeltaReorg.tla "$M5D_DIR/M58BaseDeltaReorg.tla"
import sys
src = open(sys.argv[1]).read()
old = """                 lastVal(b) ==
                     LET idx == CHOOSE i \\in 1..k :
                                  ring[i].bucket = b /\\
                                  \\A j \\in 1..k : (ring[j].bucket = b => j <= i)"""
new = """                 lastVal(b) ==
                     LET idx == CHOOSE i \\in 1..k :
                                  ring[i].bucket = b /\\
                                  \\A j \\in 1..k : (ring[j].bucket = b => j >= i)"""
assert old in src, "mutation target 5D not found"
open(sys.argv[2], "w").write(src.replace(old, new, 1))
PY
run_tlc_expect_kill \
    "5D_reversed_checkpoint_fold_order" \
    "$M5D_DIR/M58BaseDeltaReorg.tla" \
    "$M5D_DIR/M58BaseDeltaReorg.cfg" \
    "Invariant M58BaseDeltaLookupRefinement is violated"

# Mutation 5E: Reverse live overlay read precedence in `OverlayLookupVal` (pick OLDEST instead of NEWEST)!
# Proves `HeadLogical` (`ring[Len(ring)].logicalAfter`) is genuinely independent of `OverlayLookupVal`!
M5E_DIR="$TMP_DIR/m5e"
mkdir -p "$M5E_DIR"
cp soundness/tla/M58BaseDeltaReorg.cfg "$M5E_DIR/M58BaseDeltaReorg.cfg"
python3 - <<'PY' soundness/tla/M58BaseDeltaReorg.tla "$M5E_DIR/M58BaseDeltaReorg.tla"
import sys
src = open(sys.argv[1]).read()
old = """OverlayLookupVal(ovSeq, b) ==
    LET lastIdx == CHOOSE i \\in 1..Len(ovSeq) :
                     ovSeq[i].bucket = b /\\
                     \\A j \\in 1..Len(ovSeq) : (ovSeq[j].bucket = b => j <= i)"""
new = """OverlayLookupVal(ovSeq, b) ==
    LET lastIdx == CHOOSE i \\in 1..Len(ovSeq) :
                     ovSeq[i].bucket = b /\\
                     \\A j \\in 1..Len(ovSeq) : (ovSeq[j].bucket = b => j >= i)"""
assert old in src, "mutation target 5E not found"
open(sys.argv[2], "w").write(src.replace(old, new, 1))
PY
run_tlc_expect_kill \
    "5E_reversed_overlay_lookup_order" \
    "$M5E_DIR/M58BaseDeltaReorg.tla" \
    "$M5E_DIR/M58BaseDeltaReorg.cfg" \
    "Invariant M58BaseDeltaLookupRefinement is violated"

# Mutation 5F: Promote the opposite fork's hash when checkpointing the entire ring (`k = Len(ring)`),
# a symmetry-preserving mutation that preserves aggregate state counts & parent linkage but violates
# exact checkpoint promotion (`Action property DurablePromotionExact is violated`)!
M5F_DIR="$TMP_DIR/m5f"
mkdir -p "$M5F_DIR"
cp soundness/tla/M58BaseDeltaReorg.cfg "$M5F_DIR/M58BaseDeltaReorg.cfg"
python3 - <<'PY' soundness/tla/M58BaseDeltaReorg.tla "$M5F_DIR/M58BaseDeltaReorg.tla"
import sys
src = open(sys.argv[1]).read()
old = "/\\ durableHash' = ring[k].hash"
new = "/\\ durableHash' = IF k = Len(ring) THEN [ring[k].hash EXCEPT !.fork = 3 - @] ELSE ring[k].hash"
assert old in src, "mutation target 5F not found"
open(sys.argv[2], "w").write(src.replace(old, new, 1))
PY
run_tlc_expect_kill \
    "5F_wrong_fork_durable_hash_promotion" \
    "$M5F_DIR/M58BaseDeltaReorg.tla" \
    "$M5F_DIR/M58BaseDeltaReorg.cfg" \
    "Action property DurablePromotionExact is violated"

# Mutation 5G: Mutate the retained sealed block's fork identity during `ReorgRollback(d)` when
# rolling back to `rollbackFloor > 0`! Preserves parent linkage, state counts, AND `DurablePromotionExact`,
# proving `SealedPrefixImmutable` independently closes the in-flight sealed-prefix gap!
M5G_DIR="$TMP_DIR/m5g"
mkdir -p "$M5G_DIR"
cp soundness/tla/M58BaseDeltaReorg.cfg "$M5G_DIR/M58BaseDeltaReorg.cfg"
python3 - <<'PY' soundness/tla/M58BaseDeltaReorg.tla "$M5G_DIR/M58BaseDeltaReorg.tla"
import sys
src = open(sys.argv[1]).read()
old = "/\\ ring' = SubSeq(ring, 1, Len(ring) - d)"
new = "/\\ ring' = IF rollbackFloor > 0 /\\ Len(ring) - d = rollbackFloor THEN [SubSeq(ring, 1, Len(ring) - d) EXCEPT ![rollbackFloor].hash.fork = 3 - @] ELSE SubSeq(ring, 1, Len(ring) - d)"
assert old in src, "mutation target 5G not found"
open(sys.argv[2], "w").write(src.replace(old, new, 1))
PY
run_tlc_expect_kill \
    "5G_rollback_mutates_sealed_fork" \
    "$M5G_DIR/M58BaseDeltaReorg.tla" \
    "$M5G_DIR/M58BaseDeltaReorg.cfg" \
    "Action property SealedPrefixImmutable is violated"

# Mutation 5H: Zero `rollbackFloor'` during `AsyncCkptComplete` instead of `rollbackFloor - k`!
# Unseals previously sealed blocks remaining in `ring'` (e.g., `rollbackFloor=2, k=1 -> 0` instead
# of `1`), proving `DurablePromotionExact` independently enforces exact floor subtraction!
M5H_DIR="$TMP_DIR/m5h"
mkdir -p "$M5H_DIR"
cp soundness/tla/M58BaseDeltaReorg.cfg "$M5H_DIR/M58BaseDeltaReorg.cfg"
python3 - <<'PY' soundness/tla/M58BaseDeltaReorg.tla "$M5H_DIR/M58BaseDeltaReorg.tla"
import sys
src = open(sys.argv[1]).read()
old = "/\\ rollbackFloor' = rollbackFloor - k"
new = "/\\ rollbackFloor' = 0"
assert old in src, "mutation target 5H not found"
open(sys.argv[2], "w").write(src.replace(old, new, 1))
PY
run_tlc_expect_kill \
    "5H_promotion_zeroes_rollback_floor" \
    "$M5H_DIR/M58BaseDeltaReorg.tla" \
    "$M5H_DIR/M58BaseDeltaReorg.cfg" \
    "Action property DurablePromotionExact is violated"

# Mutation 5I: Mutate the newly sealed block's fork identity during `ExplicitSeal(s)` when sealing
# the tip (`s = Len(ring)`)! Previously unsealed (`rollbackFloor < s`), so checking only
# `1..rollbackFloor` would miss it — proves `SealedPrefixImmutable` protects the entire common ring!
M5I_DIR="$TMP_DIR/m5i"
mkdir -p "$M5I_DIR"
cp soundness/tla/M58BaseDeltaReorg.cfg "$M5I_DIR/M58BaseDeltaReorg.cfg"
python3 - <<'PY' soundness/tla/M58BaseDeltaReorg.tla "$M5I_DIR/M58BaseDeltaReorg.tla"
import sys
src = open(sys.argv[1]).read()
old = """    /\\ rollbackFloor' = s
    /\\ UNCHANGED <<diskGen, durableNum, durableHash, logicalDurable,
                   diskPage, livePid,
                   ring, ckptInFlight, ckptSnapLidxGen,"""
new = """    /\\ rollbackFloor' = s
    /\\ ring' = IF s = Len(ring) THEN [ring EXCEPT ![s].hash.fork = 3 - @] ELSE ring
    /\\ UNCHANGED <<diskGen, durableNum, durableHash, logicalDurable,
                   diskPage, livePid,
                   ckptInFlight, ckptSnapLidxGen,"""
assert old in src, "mutation target 5I not found"
open(sys.argv[2], "w").write(src.replace(old, new, 1))
PY
run_tlc_expect_kill \
    "5I_explicit_seal_mutates_fork" \
    "$M5I_DIR/M58BaseDeltaReorg.tla" \
    "$M5I_DIR/M58BaseDeltaReorg.cfg" \
    "Action property SealedPrefixImmutable is violated"

# Clean BlockJournalCrashAndReorg baseline before 5J-5M mutants!
BJ_BASE_META="$TMP_DIR/meta_bj_baseline"
BJ_BASE_LOG="$TMP_DIR/bj_baseline.log"
"$JAVA_EXE" -XX:+UseParallelGC -cp "$TLA_JAR" tlc2.TLC \
    -workers auto -metadir "$BJ_BASE_META" \
    -config specs/BlockJournalCrashAndReorg.cfg \
    specs/BlockJournalCrashAndReorg.tla >"$BJ_BASE_LOG" 2>&1
if ! grep -q "Model checking completed. No error has been found." "$BJ_BASE_LOG"; then
    echo "ERROR: Clean BlockJournalCrashAndReorg TLC baseline did NOT pass cleanly!" >&2
    cat "$BJ_BASE_LOG" >&2
    exit 1
fi
echo "  [BASELINE PASS] Clean BlockJournalCrashAndReorg.tla -> $(grep 'states generated' "$BJ_BASE_LOG" | tail -n 1)"

# Mutation 5J: Drop `checkpoint_lag >= 1` guard in `AsyncCheckpoint`, allowing an in-flight
# un-journaled tip block to become durable before `FinishCommitL2` syncs the journal (H4)!
M5J_DIR="$TMP_DIR/m5j"
mkdir -p "$M5J_DIR"
cp specs/BlockJournalCrashAndReorg.cfg "$M5J_DIR/BlockJournalCrashAndReorg.cfg"
python3 - <<'PY' specs/BlockJournalCrashAndReorg.tla "$M5J_DIR/BlockJournalCrashAndReorg.tla"
import sys
src = open(sys.argv[1]).read()
old = '    /\\ ((pendingOp = "Commit" /\\ ~tainted) => Len(dbDurable) + 1 < Len(dbVisible))\n'
assert old in src, "mutation target 5J not found"
open(sys.argv[2], "w").write(src.replace(old, "", 1))
PY
run_tlc_expect_kill \
    "5J_bj_checkpoint_un_journaled_tip" \
    "$M5J_DIR/BlockJournalCrashAndReorg.tla" \
    "$M5J_DIR/BlockJournalCrashAndReorg.cfg" \
    "Invariant (PreconfirmedBlocksNeverLost|DurableJournalOverlapExact) is violated"

# Mutation 5K: Stage alternating superblock prune target past `Len(dbDurable)`!
M5K_DIR="$TMP_DIR/m5k"
mkdir -p "$M5K_DIR"
cp specs/BlockJournalCrashAndReorg.cfg "$M5K_DIR/BlockJournalCrashAndReorg.cfg"
python3 - <<'PY' specs/BlockJournalCrashAndReorg.tla "$M5K_DIR/BlockJournalCrashAndReorg.tla"
import sys
src = open(sys.argv[1]).read()
old = "    /\\ pendingSbBase' = Len(dbDurable)"
new = "    /\\ pendingSbBase' = Len(dbDurable) + 1"
assert old in src, "mutation target 5K not found"
open(sys.argv[2], "w").write(src.replace(old, new, 1))
PY
run_tlc_expect_kill \
    "5K_bj_prune_past_durable" \
    "$M5K_DIR/BlockJournalCrashAndReorg.tla" \
    "$M5K_DIR/BlockJournalCrashAndReorg.cfg" \
    "Invariant PruneNeverDropsUncheckpointedBlocks is violated"

# Mutation 5L: Allow `Attach` to reopen silently when `corruptIdx > 0` (mid-file bit-rot)!
M5L_DIR="$TMP_DIR/m5l"
mkdir -p "$M5L_DIR"
cp specs/BlockJournalCrashAndReorg.cfg "$M5L_DIR/BlockJournalCrashAndReorg.cfg"
python3 - <<'PY' specs/BlockJournalCrashAndReorg.tla "$M5L_DIR/BlockJournalCrashAndReorg.tla"
import sys
src = open(sys.argv[1]).read()
old = """Attach ==
    /\\ crashed
    /\\ corruptIdx = 0"""
new = """Attach ==
    /\\ crashed"""
assert old in src, "mutation target 5L not found"
open(sys.argv[2], "w").write(src.replace(old, new, 1))
PY
run_tlc_expect_kill \
    "5L_bj_attach_ignores_midfile_bitrot" \
    "$M5L_DIR/BlockJournalCrashAndReorg.tla" \
    "$M5L_DIR/BlockJournalCrashAndReorg.cfg" \
    "Invariant (VisibleStateMatchesAckChain|MidFileBitRotFailsClosed) is violated"

# Mutation 5M: Corrupt the replayed block's fork during `ReplayOne` (`3 - nextBlk`)!
M5M_DIR="$TMP_DIR/m5m"
mkdir -p "$M5M_DIR"
cp specs/BlockJournalCrashAndReorg.cfg "$M5M_DIR/BlockJournalCrashAndReorg.cfg"
python3 - <<'PY' specs/BlockJournalCrashAndReorg.tla "$M5M_DIR/BlockJournalCrashAndReorg.tla"
import sys
src = open(sys.argv[1]).read()
old = "IN /\\ dbVisible' = Append(dbVisible, nextBlk)"
new = "IN /\\ dbVisible' = Append(dbVisible, 3 - nextBlk)"
assert old in src, "mutation target 5M not found"
open(sys.argv[2], "w").write(src.replace(old, new, 1))
PY
run_tlc_expect_kill \
    "5M_bj_replay_corrupts_fork" \
    "$M5M_DIR/BlockJournalCrashAndReorg.tla" \
    "$M5M_DIR/BlockJournalCrashAndReorg.cfg" \
    "Invariant VisibleStateMatchesAckChain is violated"

# Mutation 5N: Drop guard-page check in `RingHasSpace`, allowing circular wrap to collide with
# live entries at `headSlot`!
M5N_DIR="$TMP_DIR/m5n"
mkdir -p "$M5N_DIR"
cp specs/BlockJournalCrashAndReorg.cfg "$M5N_DIR/BlockJournalCrashAndReorg.cfg"
python3 - <<'PY' specs/BlockJournalCrashAndReorg.tla "$M5N_DIR/BlockJournalCrashAndReorg.tla"
import sys
src = open(sys.argv[1]).read()
old = """RingHasSpace ==
    IF ~ringWrapped
    THEN IF writeSlot + 1 < RingSlots THEN TRUE ELSE (headSlot > 0)
    ELSE (writeSlot + 1 < headSlot)"""
new = "RingHasSpace == TRUE"
assert old in src, "mutation target 5N not found"
open(sys.argv[2], "w").write(src.replace(old, new, 1))
PY
run_tlc_expect_kill \
    "5N_bj_ring_overwrites_live_slot" \
    "$M5N_DIR/BlockJournalCrashAndReorg.tla" \
    "$M5N_DIR/BlockJournalCrashAndReorg.cfg" \
    "Invariant RingNeverOverwritesLiveEntries is violated"

if [[ "$MODE" == "tlc-only" ]]; then
    echo "ALL TLC PLANTED-BUG MUTATION GATES KILLED (Clean Baselines + 14/14 TLC Mutants 5A-5N = 100% KILL RATE)!"
else
    echo "ALL PLANTED-BUG MUTATION GATES KILLED (7/7 Rust Suites + Clean Baselines + 14/14 TLC Mutants 5A-5N = 100% KILL RATE)!"
fi
