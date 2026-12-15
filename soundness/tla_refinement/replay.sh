#!/usr/bin/env bash
# Generate observations from this checkout in a fresh directory. Never replay
# a leftover trace if Cargo ran zero tests or the exporter stopped working.
set -euo pipefail
cd "$(dirname "$0")/../.."
java_bin="$(command -v "${JAVA_BIN:-java}")"
jar="$(realpath "${TLA2TOOLS_JAR:-/tmp/tla2tools.jar}")"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cp soundness/tla/M58BaseDeltaReorg.tla soundness/tla_refinement/LiveTrace.{tla,cfg} "$work/"
ETHREXDB_TLC_OBSERVATIONS="$work/LiveData.tla" \
    cargo test --locked --release --manifest-path soundness/Cargo.toml \
    --test m58_refinement_trace refinement_trace_m58_base_delta_reorg_matches_tla_spec -- --exact
cd "$work"
test -s LiveData.tla

for mutation in 0 1 2 3; do
    sed "s/Mutation = 0/Mutation = $mutation/" LiveTrace.cfg > replay.cfg
    log="replay-$mutation.log"
    # A finite trace ends with no successor. Require a witness independently
    # of TLC's exit code, and never count a parser error as a rejected trace.
    if ! "$java_bin" -XX:+UseParallelGC -cp "$jar" tlc2.TLC -deadlock -workers 1 \
         -metadir "states-$mutation" -config replay.cfg LiveTrace.tla > "$log" 2>&1 \
       || ! grep -Fq 'Model checking completed. No error has been found.' "$log"; then
        cat "$log"
        exit 1
    fi
    if grep -Fq 'LIVE_TRACE_ACCEPTED' "$log"; then
        if [[ "$mutation" != 0 ]]; then
            echo "TLC accepted inconsistent trace $mutation" >&2
            exit 1
        fi
        echo "TLC matched all 25 observations and 24 transitions"
    elif [[ "$mutation" == 0 ]]; then
        cat "$log" LiveData.tla
        echo "No complete TLC witness for the real Rust trace" >&2
        exit 1
    else
        echo "TLC rejected inconsistent trace $mutation"
    fi
done
