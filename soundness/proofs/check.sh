#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
lean_bin="${LEAN_BIN:-lean}"
out="$("$lean_bin" -DwarningAsError=true Checkpoint.lean)" || { echo "$out" >&2; exit 1; }
echo "$out"
for theorem in permitted_of_disjoint during_publication published; do
    grep -Fxq "'Checkpoint.$theorem' does not depend on any axioms" <<<"$out"
done
