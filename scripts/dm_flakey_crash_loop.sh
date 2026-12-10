#!/usr/bin/env bash
# Real Linux kernel power-loss chaos loop using device-mapper `dm-flakey` (`drop_writes`)
# over a loopback ext4/xfs filesystem beneath `ethrexdb-bench` + `ethrexdb-verify --uring`.
#
# Unlike `SIGKILL` (which preserves the OS page cache), `dm-flakey` drops all dirty kernel
# writes at the block-device layer on power cut, proving real `fdatasync`, directory `fsync`,
# and `fallocate` crash durability on real Linux filesystems!
#
# Requires: Linux host with root (`sudo`), `dmsetup`, `losetup`, `mkfs.ext4` (or `mkfs.xfs`).
# Usage:
#   sudo ./scripts/dm_flakey_crash_loop.sh [ITERATIONS=25] [FS=ext4] [BACKEND=uring-buffered]

set -euo pipefail

ITERATIONS="${1:-25}"
FS="${2:-ext4}"
BACKEND="${3:-uring-buffered}"
IMG_SIZE_MB="${IMG_SIZE_MB:-256}"

if [[ "${EUID}" -ne 0 ]]; then
  echo "ERROR: dm-flakey requires root (run with sudo on a Linux CI/VM host)." >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH_BIN="${REPO_ROOT}/target/release/ethrexdb-bench"
VERIFY_BIN="${REPO_ROOT}/target/release/ethrexdb-verify"

if [[ ! -x "${BENCH_BIN}" || ! -x "${VERIFY_BIN}" ]]; then
  echo "Building release binaries first..."
  cargo build --release --manifest-path "${REPO_ROOT}/Cargo.toml" --bins
fi

WORKDIR="$(mktemp -d /tmp/ethrexdb-dmflakey.XXXXXX)"
IMG="${WORKDIR}/disk.img"
MNT="${WORKDIR}/mnt"
DM_NAME="ethrexdb_flakey_$$"
LOOP_DEV=""

cleanup() {
  set +e
  umount -f "${MNT}" 2>/dev/null
  dmsetup remove -f "${DM_NAME}" 2>/dev/null
  if [[ -n "${LOOP_DEV}" ]]; then
    losetup -d "${LOOP_DEV}" 2>/dev/null
  fi
  rm -rf "${WORKDIR}"
}
trap cleanup EXIT

mkdir -p "${MNT}"
truncate -s "${IMG_SIZE_MB}M" "${IMG}"
LOOP_DEV="$(losetup --find --show "${IMG}")"
SECTORS="$(blockdev --getsz "${LOOP_DEV}")"

# Create healthy dm-flakey table (up=3600s, down=0s) and format filesystem.
dmsetup create "${DM_NAME}" --table "0 ${SECTORS} flakey ${LOOP_DEV} 0 3600 0"
if [[ "${FS}" == "xfs" ]]; then
  mkfs.xfs -q "/dev/mapper/${DM_NAME}"
else
  mkfs.ext4 -q -F "/dev/mapper/${DM_NAME}"
fi
mount "/dev/mapper/${DM_NAME}" "${MNT}"

DB_PATH="${MNT}/ethrexdb.dat"
echo "=== Starting dm-flakey power-loss chaos loop: ${ITERATIONS} cycles (${FS}, ${BACKEND}) ==="

for iter in $(seq 1 "${ITERATIONS}"); do
  # Launch live Format v2 workload in background against the dm-flakey mount.
  "${BENCH_BIN}" \
    --path "${DB_PATH}" \
    --backend "${BACKEND}" \
    --workload merkle-v2 \
    --accounts 5000 \
    --slots-per-account 4 \
    --blocks 15 \
    --ops-per-block 80 \
    --async-checkpoint \
    --keep-db >/dev/null 2>&1 &
  BENCH_PID=$!

  # Sleep 30..220ms then pull the virtual power cord via `dm-flakey drop_writes`!
  DELAY_MS=$(( 30 + (RANDOM % 190) ))
  sleep "$(awk "BEGIN {printf \"%.3f\", ${DELAY_MS}/1000}")"

  dmsetup suspend --nolockfs "${DM_NAME}"
  dmsetup load "${DM_NAME}" --table "0 ${SECTORS} flakey ${LOOP_DEV} 0 0 3600 1 drop_writes"
  dmsetup resume "${DM_NAME}"

  kill -9 "${BENCH_PID}" 2>/dev/null || true
  wait "${BENCH_PID}" 2>/dev/null || true

  # Force-unmount (dropping dirty kernel page cache) and bring device back online.
  umount -f "${MNT}"
  dmsetup suspend "${DM_NAME}"
  dmsetup load "${DM_NAME}" --table "0 ${SECTORS} flakey ${LOOP_DEV} 0 3600 0"
  dmsetup resume "${DM_NAME}"

  # Replay filesystem journal & remount.
  mount "/dev/mapper/${DM_NAME}" "${MNT}"

  if [[ -f "${DB_PATH}" ]]; then
    "${VERIFY_BIN}" "${DB_PATH}" --uring >/dev/null
    echo "[cycle ${iter}/${ITERATIONS}] power-cut after ${DELAY_MS}ms -> ethrexdb-verify PASS"
  else
    echo "[cycle ${iter}/${ITERATIONS}] power-cut before DB creation -> clean empty mount"
  fi
done

echo "=== ALL ${ITERATIONS} dm-flakey REAL KERNEL POWER-LOSS CYCLES PASSED ==="
