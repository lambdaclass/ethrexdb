#!/usr/bin/env bash
set -euo pipefail

# EthrexDB Milestone S7 — Code-Level Kani Rust MIR Formal Proofs Runner
#
# Usage:
#   ./scripts/verify_kani.sh                  # Run all Kani MIR proof harnesses (requires >= 39 PASS, 0 FAIL)
#   ./scripts/verify_kani.sh --planted-check  # Prove Kani kills 2 real planted arithmetic overflow bugs
#   ./scripts/verify_kani.sh --all            # Run full proof suite + planted-bug negative verification

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MIN_HARNESSES=39
MIN_COVER_PROPERTIES=8
KANI_JOBS="${KANI_JOBS:-4}"
KANI_HARNESS_TIMEOUT="${KANI_HARNESS_TIMEOUT:-300s}"

CLEANUP_PATHS=()
cleanup() {
  local p
  for p in "${CLEANUP_PATHS[@]:-}"; do
    if [[ -n "${p}" && -e "${p}" ]]; then
      rm -rf -- "${p}"
    fi
  done
}
trap cleanup EXIT

KANI_COMMON_ARGS=(
  -Z unstable-options
  -Z stubbing
  --ignore-global-asm
  --solver cadical
  --harness-timeout "${KANI_HARNESS_TIMEOUT}"
  --lib
  --output-format=terse
)

run_full_suite() {
  echo "=== [Kani S7] Running full EthrexDB Rust MIR proof suite (jobs=${KANI_JOBS}, timeout=${KANI_HARNESS_TIMEOUT}) ==="
  local out
  out="$(mktemp)"
  CLEANUP_PATHS+=("${out}")

  (
    cd "${REPO_ROOT}"
    cargo kani "${KANI_COMMON_ARGS[@]}" -j "${KANI_JOBS}"
  ) 2>&1 | tee "${out}"

  local summary
  summary="$(grep -E '^Complete - [0-9]+ successfully verified harnesses, [0-9]+ failures, [0-9]+ total\.$' "${out}" | tail -n 1 || true)"
  if [[ -z "${summary}" ]]; then
    echo "ERROR: Kani did not emit a final verification summary line" >&2
    exit 1
  fi

  local passed failed total
  read -r passed failed total <<<"$(echo "${summary}" | sed -E 's/^Complete - ([0-9]+) successfully verified harnesses, ([0-9]+) failures, ([0-9]+) total\.$/\1 \2 \3/')"

  if [[ "${failed}" -ne 0 ]]; then
    echo "ERROR: Kani reported ${failed} failed harness(es) (${summary})" >&2
    exit 1
  fi
  if [[ "${passed}" -lt "${MIN_HARNESSES}" || "${total}" -lt "${MIN_HARNESSES}" || "${passed}" -ne "${total}" ]]; then
    echo "ERROR: expected >= ${MIN_HARNESSES} verified harnesses with passed==total, got (${summary})" >&2
    exit 1
  fi

  # Enforce that every emitted Kani `cover!` property is satisfied (Kani 0.68.0 does not fail
  # the overall harness exit status on unsatisfied/unreachable cover properties).
  python3 - "${out}" "${MIN_COVER_PROPERTIES}" <<'PY'
import pathlib, re, sys
text = pathlib.Path(sys.argv[1]).read_text()
min_covers = int(sys.argv[2])
matches = re.findall(r"^\s*\*\*\s+(\d+)\s+of\s+(\d+)\s+cover properties satisfied\b", text, re.M)
sat = sum(int(a) for a, _ in matches)
tot = sum(int(b) for _, b in matches)
if tot < min_covers or sat != tot:
    raise SystemExit(
        f"ERROR: Kani cover property gate failed: satisfied={sat}, total={tot}, required>={min_covers} with 100% satisfied"
    )
print(f"=== [Kani S7] Cover properties verified: {sat}/{tot} satisfied ===")
PY

  echo "=== [Kani S7] PASS: ${passed}/${total} harnesses VERIFICATION:- SUCCESSFUL ==="
  rm -f -- "${out}"
}

run_single_planted_kill() {
  local label="$1"
  local rel_file="$2"
  local target_snippet="$3"
  local mutant_snippet="$4"
  local harness="$5"
  local expected_failure_regex="$6"
  local target_dir="$7"

  local tmp_repo
  tmp_repo="$(mktemp -d)"
  CLEANUP_PATHS+=("${tmp_repo}")

  cp "${REPO_ROOT}/Cargo.toml" "${REPO_ROOT}/Cargo.lock" "${tmp_repo}/"
  cp -R "${REPO_ROOT}/src" "${tmp_repo}/src"

  python3 - "${tmp_repo}/${rel_file}" "${target_snippet}" "${mutant_snippet}" <<'PY'
import pathlib, sys
path = pathlib.Path(sys.argv[1])
old = sys.argv[2]
new = sys.argv[3]
text = path.read_text()
count = text.count(old)
if count != 1:
    raise SystemExit(f"ERROR: expected exactly 1 occurrence of planted target in {path}, found {count}")
path.write_text(text.replace(old, new, 1))
PY

  local log_file="${tmp_repo}/kani.log"
  echo "--- [Kani Planted Kill] ${label}: harness=${harness} ---"
  set +e
  (
    cd "${tmp_repo}"
    cargo kani "${KANI_COMMON_ARGS[@]}" --target-dir "${target_dir}" --harness "${harness}"
  ) >"${log_file}" 2>&1
  local rc=$?
  set -e

  if [[ "${rc}" -eq 0 ]]; then
    echo "ERROR: planted bug '${label}' SURVIVED Kani verification!" >&2
    tail -n 40 "${log_file}" >&2
    exit 1
  fi
  if grep -q "CBMC timed out" "${log_file}"; then
    echo "ERROR: planted bug '${label}' hit CBMC timeout instead of failing the expected proof check!" >&2
    tail -n 40 "${log_file}" >&2
    exit 1
  fi
  if ! grep -q "VERIFICATION:- FAILED" "${log_file}" || ! grep -qE "${expected_failure_regex}" "${log_file}"; then
    echo "ERROR: planted bug '${label}' did not fail with expected pattern /${expected_failure_regex}/!" >&2
    tail -n 50 "${log_file}" >&2
    exit 1
  fi
  echo "    KILLED (${label}): Kani caught expected failure matching /${expected_failure_regex}/"
  rm -rf -- "${tmp_repo}"
}

run_planted_checks() {
  echo "=== [Kani S7] Running planted-bug negative verification checks ==="
  local planted_target="${KANI_PLANTED_TARGET_DIR:-${REPO_ROOT}/target/kani-planted}"

  # Planted Bug A: Re-introduce the real `compute_v5_layout` subtract-overflow caught by Kani
  # (`64 - prefix_len` when `owner_count in 1..=254` and `prefix_nibbles > 64`).
  run_single_planted_kill \
    "S7-A (page.rs compute_v5_layout underflow)" \
    "src/page.rs" \
    $'            if owner_count > 0 && prefix_len > 60 {\n                return Err(PageError::InvalidPrefixLen(header.prefix_nibbles));\n            }' \
    "            // PLANTED BUG: omitted owner_count > 0 && prefix_len > 60 guard" \
    "kani_ordinary_header_and_kv_view_malformed_never_panics" \
    "attempt to subtract with overflow" \
    "${planted_target}"

  # Planted Bug B: Re-introduce the real `rlp_split_item` add-overflow caught during S7
  # (`1 + len_of_len + str_len` when 8-byte length header decodes to `usize::MAX`).
  run_single_planted_kill \
    "S7-B (codec.rs rlp_split_item u64::MAX length overflow)" \
    "src/codec.rs" \
    $'        (1 + len_of_len)\n            .checked_add(str_len)\n            .ok_or(CodecError::MalformedRlp("RLP string length overflow"))?' \
    "        1 + len_of_len + str_len" \
    "kani_rlp_decode_primitives_malformed_never_panics" \
    "attempt to add with overflow" \
    "${planted_target}"

  echo "=== [Kani S7] PASS: 2/2 planted arithmetic bugs deterministically killed ==="
}

case "${1:-}" in
  "")
    run_full_suite
    ;;
  "--planted-check")
    run_planted_checks
    ;;
  "--all")
    run_full_suite
    run_planted_checks
    ;;
  *)
    echo "Usage: $0 [--planted-check | --all]" >&2
    exit 2
    ;;
esac
