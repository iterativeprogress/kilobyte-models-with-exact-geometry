#!/usr/bin/env bash
set -euo pipefail

# Atomic remote-to-local pull with end-to-end SHA-256 verification.
# Shared contracts:
#   - <local-dir>/SYNC_SHA256SUMS.txt : standard shasum -a 256 format, relative paths
#   - <local-dir>/sync_manifest.json   : strict JSON (allow_nan=False)

DEFAULT_PORT="22"
DEFAULT_USER="root"
DEFAULT_REMOTE_DIR="/root/frontier_exp/raw"
DEFAULT_LOCAL_DIR="/Users/gavin/Desktop/deducing/experiments/raw"
DEFAULT_MIN_FREE_GIB="2.0"

HOST=""
PORT="$DEFAULT_PORT"
REMOTE_USER="$DEFAULT_USER"
IDENTITY=""
REMOTE_DIR="$DEFAULT_REMOTE_DIR"
LOCAL_DIR="$DEFAULT_LOCAL_DIR"
MANIFEST_JSON=""
MIN_FREE_GIB="$DEFAULT_MIN_FREE_GIB"
INCLUDE_DATASETS=0
EXTRA_EXCLUDES=()
VERIFY_ONLY=0
SELF_TEST=0

# Populated at runtime for safe EXIT cleanup.
STAGING_DIR=""
SCP_TMP_DIR=""
MANIFEST_TMP=""
MANIFEST_RAW_TMP=""
VERIFY_LOG=""
SELFTEST_ROOT=""
REMOTE_TRANSFER_BYTES="0"

usage() {
  cat <<'EOF'
Usage: orx_sync_pull.sh [OPTIONS]

Atomically pulls remote experiment artifacts into a staging directory, verifies
every file against a remote SHA-256 manifest, and only after 100% verification
promotes files into --local-dir and updates SYNC_SHA256SUMS.txt + sync_manifest.json.

By default, large regenerable `datasets/` directories are ALWAYS excluded (even
if --remote-dir points at a parent directory such as /root/frontier_exp), along
with `*.tmp`, `*.part`, `*.partial`, and `.sync_staging_*`.

Options:
  --host <host>             Remote SSH host (required unless --self-test or --verify-only)
  --port <port>             Remote SSH port (default: 22)
  --user <user>             Remote SSH user (default: root)
  --identity <path>         Optional SSH private key path
  --remote-dir <path>       Remote experiment directory (default: /root/frontier_exp/raw)
  --local-dir <path>        Local destination directory (default: /Users/gavin/Desktop/deducing/experiments/raw)
  --manifest-json <path>    Output manifest JSON path (default: <local-dir>/sync_manifest.json)
  --exclude <pattern>       Additional exclude glob pattern (repeatable)
  --include-datasets        Opt in to syncing `datasets/` directories (excluded by default)
  --min-free-gib <GiB>      Minimum local free headroom after 2x transfer bytes (default: 2.0)
  --verify-only             Re-verify local files against <local-dir>/SYNC_SHA256SUMS.txt
  --self-test               Run offline self-test suite in temp directories and clean up
  -h, --help                Show this help message
EOF
}

cleanup() {
  local rc=$?
  if [ -n "$VERIFY_LOG" ] && [ -f "$VERIFY_LOG" ]; then
    rm -f "$VERIFY_LOG" || true
  fi
  if [ -n "$MANIFEST_RAW_TMP" ] && [ -f "$MANIFEST_RAW_TMP" ]; then
    rm -f "$MANIFEST_RAW_TMP" || true
  fi
  if [ -n "$MANIFEST_TMP" ] && [ -f "$MANIFEST_TMP" ]; then
    rm -f "$MANIFEST_TMP" || true
  fi
  if [ -n "$SCP_TMP_DIR" ] && [ "$SCP_TMP_DIR" != "/" ] && [ -d "$SCP_TMP_DIR" ]; then
    rm -rf "$SCP_TMP_DIR" || true
  fi
  if [ -n "$STAGING_DIR" ] && [ "$STAGING_DIR" != "/" ] && [ -d "$STAGING_DIR" ]; then
    rm -rf "$STAGING_DIR" || true
  fi
  if [ -n "$SELFTEST_ROOT" ] && [ "$SELFTEST_ROOT" != "/" ] && [ -d "$SELFTEST_ROOT" ]; then
    rm -rf "$SELFTEST_ROOT" || true
  fi
  exit "$rc"
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

require_arg_value() {
  local flag="$1"
  if [ "$#" -lt 2 ] || [ -z "${2}" ]; then
    echo "ERROR: Missing value for ${flag}" >&2
    exit 1
  fi
}

parse_args() {
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --host)
        require_arg_value "$1" "${2-}"
        HOST="$2"
        shift 2
        ;;
      --port)
        require_arg_value "$1" "${2-}"
        PORT="$2"
        shift 2
        ;;
      --user)
        require_arg_value "$1" "${2-}"
        REMOTE_USER="$2"
        shift 2
        ;;
      --identity)
        require_arg_value "$1" "${2-}"
        IDENTITY="$2"
        shift 2
        ;;
      --remote-dir)
        require_arg_value "$1" "${2-}"
        REMOTE_DIR="$2"
        shift 2
        ;;
      --local-dir)
        require_arg_value "$1" "${2-}"
        LOCAL_DIR="$2"
        shift 2
        ;;
      --manifest-json)
        require_arg_value "$1" "${2-}"
        MANIFEST_JSON="$2"
        shift 2
        ;;
      --exclude)
        require_arg_value "$1" "${2-}"
        EXTRA_EXCLUDES+=("$2")
        shift 2
        ;;
      --include-datasets)
        INCLUDE_DATASETS=1
        shift
        ;;
      --min-free-gib)
        require_arg_value "$1" "${2-}"
        MIN_FREE_GIB="$2"
        shift 2
        ;;
      --verify-only)
        VERIFY_ONLY=1
        shift
        ;;
      --self-test)
        SELF_TEST=1
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        echo "ERROR: Unknown option: $1" >&2
        usage >&2
        exit 1
        ;;
    esac
  done
}

detect_local_tools() {
  if ! command -v python3 >/dev/null 2>&1; then
    echo "ERROR: python3 is required but not found in PATH" >&2
    exit 1
  fi

  if command -v shasum >/dev/null 2>&1; then
    LOCAL_HASH_BIN="shasum"
    LOCAL_HASH_ARGS=("-a" "256")
    LOCAL_CHECK_ARGS=("-a" "256" "-c")
  elif command -v sha256sum >/dev/null 2>&1; then
    LOCAL_HASH_BIN="sha256sum"
    LOCAL_HASH_ARGS=()
    LOCAL_CHECK_ARGS=("-c")
  else
    echo "ERROR: Neither shasum nor sha256sum is available locally" >&2
    exit 1
  fi
}

abs_path() {
  python3 - "$1" <<'PY'
import os, sys
print(os.path.abspath(sys.argv[1]))
PY
}

validate_port() {
  case "$PORT" in
    ''|*[!0-9]*)
      echo "ERROR: --port must be a positive integer (got: '$PORT')" >&2
      exit 1
      ;;
  esac
  if [ "$PORT" -lt 1 ] || [ "$PORT" -gt 65535 ]; then
    echo "ERROR: --port out of range 1..65535 (got: '$PORT')" >&2
    exit 1
  fi
}

validate_min_free_gib() {
  python3 - "$MIN_FREE_GIB" <<'PY'
import math, sys
raw = sys.argv[1]
try:
    val = float(raw)
except ValueError:
    print(f"ERROR: --min-free-gib must be a finite non-negative number (got: {raw!r})", file=sys.stderr)
    sys.exit(1)
if not math.isfinite(val) or val < 0.0:
    print(f"ERROR: --min-free-gib must be a finite non-negative number (got: {raw!r})", file=sys.stderr)
    sys.exit(1)
PY
}

# Pre-transfer local disk headroom guard (exit 5 before staging on insufficient space).
# Enforces: 2 * remote_transfer_bytes + min_free_gib * 1024^3 < local_free_bytes
check_local_disk_headroom() {
  local local_dir="$1"
  local remote_bytes="$2"
  local min_free_gib="$3"
  python3 - "$local_dir" "$remote_bytes" "$min_free_gib" <<'PY'
import math, shutil, sys

local_dir, remote_bytes_s, min_free_gib_s = sys.argv[1:4]
try:
    remote_bytes = int(remote_bytes_s)
    if remote_bytes < 0:
        raise ValueError("negative")
except ValueError:
    print(f"ERROR: Invalid remote_transfer_bytes: {remote_bytes_s!r}", file=sys.stderr)
    sys.exit(1)

min_free_gib = float(min_free_gib_s)
if not math.isfinite(min_free_gib) or min_free_gib < 0.0:
    print(f"ERROR: Invalid min_free_gib: {min_free_gib_s!r}", file=sys.stderr)
    sys.exit(1)

reserve_bytes = int(math.ceil(min_free_gib * (1024 ** 3)))
required_bytes = 2 * remote_bytes + reserve_bytes
free_bytes = shutil.disk_usage(local_dir).free

def fmt_gib(b: int) -> str:
    return f"{b / (1024 ** 3):.2f} GiB ({b} B)"

if not (required_bytes < free_bytes):
    shortfall = required_bytes - free_bytes + 1
    print(
        "ERROR: Insufficient local disk headroom for atomic staging sync (exit 5). "
        f"remote_transfer_bytes={fmt_gib(remote_bytes)}, "
        f"required(2x + {min_free_gib:.2f} GiB reserve)={fmt_gib(required_bytes)}, "
        f"local_free_bytes={fmt_gib(free_bytes)}, "
        f"shortfall>={fmt_gib(shortfall)}",
        file=sys.stderr,
    )
    sys.exit(5)

print(
    f"INFO: Disk headroom OK: remote={fmt_gib(remote_bytes)}, "
    f"required={fmt_gib(required_bytes)}, local_free={fmt_gib(free_bytes)}"
)
PY
}

# Match a normalized relative path against a single exclude glob (rsync-style).
matches_exclude_pattern() {
  local rel="$1"
  local pat="$2"
  local base="${rel##*/}"
  if [ -z "$pat" ]; then
    return 1
  fi
  case "$pat" in
    /*)
      local anchored="${pat#/}"
      local anchored_nt="${anchored%/}"
      if [ "${pat%/}" != "$pat" ]; then
        case "$rel" in
          ${anchored_nt}/*) return 0 ;;
        esac
      else
        case "$rel" in
          ${anchored}|${anchored_nt}/*) return 0 ;;
        esac
      fi
      ;;
    */)
      local nt="${pat%/}"
      case "$rel" in
        ${nt}/*|*/${nt}/*) return 0 ;;
      esac
      ;;
    */*)
      local nt="${pat%/}"
      case "$rel" in
        ${pat}|${nt}/*) return 0 ;;
      esac
      ;;
    *)
      case "$base" in
        ${pat}) return 0 ;;
      esac
      case "$rel" in
        ${pat}/*|*/${pat}/*) return 0 ;;
      esac
      ;;
  esac
  return 1
}

# Populates RSYNC_EXCLUDE_ARGS array (Bash 3.2 safe).
build_rsync_exclude_args() {
  RSYNC_EXCLUDE_ARGS=(
    "--exclude=*.tmp"
    "--exclude=*.part"
    "--exclude=*.partial"
    "--exclude=.sync_staging_*"
    "--exclude=/SYNC_SHA256SUMS.txt"
    "--exclude=/sync_manifest.json"
  )
  if [ "$INCLUDE_DATASETS" -eq 0 ]; then
    RSYNC_EXCLUDE_ARGS+=("--exclude=datasets/")
  fi
  if [ "${#EXTRA_EXCLUDES[@]}" -gt 0 ]; then
    local pat
    for pat in "${EXTRA_EXCLUDES[@]}"; do
      RSYNC_EXCLUDE_ARGS+=("--exclude=${pat}")
    done
  fi
}

# Splits `#ORX_TOTAL_BYTES=<n>` header from a raw manifest output file.
extract_manifest_and_bytes() {
  local raw_file="$1"
  local out_manifest="$2"
  local first_line
  IFS= read -r first_line < "$raw_file" || {
    echo "ERROR: Remote manifest stream was empty" >&2
    return 1
  }
  case "$first_line" in
    '#ORX_TOTAL_BYTES='*)
      local n="${first_line#\#ORX_TOTAL_BYTES=}"
      case "$n" in
        ''|*[!0-9]*)
          echo "ERROR: Malformed remote byte count header: ${first_line}" >&2
          return 1
          ;;
      esac
      REMOTE_TRANSFER_BYTES="$n"
      ;;
    *)
      echo "ERROR: Missing #ORX_TOTAL_BYTES header in remote manifest output" >&2
      return 1
      ;;
  esac
  tail -n +2 "$raw_file" > "$out_manifest"
}

# Build SSH & SCP option arrays (Bash 3.2 safe).
build_ssh_opts() {
  SSH_OPTS=(-p "$PORT" -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=accept-new)
  SCP_OPTS=(-P "$PORT" -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=accept-new)
  if [ -n "$IDENTITY" ]; then
    if [ ! -f "$IDENTITY" ]; then
      echo "ERROR: SSH identity file not found: $IDENTITY" >&2
      exit 1
    fi
    SSH_OPTS+=(-i "$IDENTITY")
    SCP_OPTS+=(-i "$IDENTITY")
  fi

  RSYNC_RSH="ssh"
  local part escaped
  for part in "${SSH_OPTS[@]}"; do
    printf -v escaped '%q' "$part"
    RSYNC_RSH="${RSYNC_RSH} ${escaped}"
  done
}

# Computes "#ORX_TOTAL_BYTES=<n>" + sorted "<64-hex>  <relpath>" manifest in a local directory (used by self-test).
generate_local_dir_manifest() {
  local dir="$1"
  local out_file="$2"
  local include_ds="${3:-$INCLUDE_DATASETS}"
  if [ "$#" -ge 3 ]; then
    shift 3
  else
    shift "$#"
  fi
  local raw_out="${out_file}.raw_$$"
  local err_rc=0
  (
    set -euo pipefail
    if [ ! -d "$dir" ]; then
      echo "ERROR: directory does not exist: $dir" >&2
      exit 1
    fi
    cd "$dir"
    if stat -c '%s' /dev/null >/dev/null 2>&1; then
      STAT_ARGS=(-c '%s')
    else
      STAT_ARGS=(-f '%z')
    fi
    local prune_expr=(-name '.sync_staging_*')
    if [ "$include_ds" -eq 0 ]; then
      prune_expr+=(-o -name 'datasets')
    fi
    local total_bytes=0
    local tmp_lines
    tmp_lines="$(mktemp "${TMPDIR:-/tmp}/orx_sync_lines.XXXXXX")"
    trap 'rm -f "$tmp_lines"' EXIT
    while IFS= read -r -d '' f; do
      local rel="${f#./}"
      local skip=0
      if [ "$#" -gt 0 ]; then
        local pat
        for pat in "$@"; do
          if matches_exclude_pattern "$rel" "$pat"; then
            skip=1
            break
          fi
        done
      fi
      if [ "$skip" -eq 1 ]; then
        continue
      fi
      local fsize hline hash
      fsize="$(stat "${STAT_ARGS[@]}" "$f")"
      total_bytes=$((total_bytes + fsize))
      hline="$("$LOCAL_HASH_BIN" ${LOCAL_HASH_ARGS[@]+"${LOCAL_HASH_ARGS[@]}"} "$f")"
      hash="${hline%% *}"
      printf '%s  %s\n' "$hash" "$rel" >> "$tmp_lines"
    done < <(
      find . \
        \( -type d \( "${prune_expr[@]}" \) -prune \) \
        -o \( -type f \
          ! -name '*.tmp' \
          ! -name '*.part' \
          ! -name '*.partial' \
          ! -path './SYNC_SHA256SUMS.txt' \
          ! -path './sync_manifest.json' \
          -print0 \)
    )
    printf '#ORX_TOTAL_BYTES=%s\n' "$total_bytes"
    if [ -s "$tmp_lines" ]; then
      LC_ALL=C sort -k2 "$tmp_lines"
    fi
  ) > "$raw_out" || err_rc=$?
  if [ "$err_rc" -ne 0 ]; then
    rm -f "$raw_out"
    return "$err_rc"
  fi
  extract_manifest_and_bytes "$raw_out" "$out_file" || {
    rm -f "$raw_out"
    return 1
  }
  rm -f "$raw_out"
}

# Runs remote find + byte-sum + sha256sum (with shasum fallback) inside --remote-dir.
# Honors default `datasets/` exclusion (unless --include-datasets) and repeatable --exclude globs.
fetch_remote_manifest() {
  local out_file="$1"
  local target="${REMOTE_USER}@${HOST}"
  MANIFEST_RAW_TMP="$(mktemp "${TMPDIR:-/tmp}/orx_sync_rawmanifest.XXXXXX")"

  local remote_cmd='
set -euo pipefail
rdir="$1"
include_ds="$2"
shift 2
if [ ! -d "$rdir" ]; then
  echo "ERROR: remote directory does not exist: $rdir" >&2
  exit 1
fi
cd "$rdir"
if command -v sha256sum >/dev/null 2>&1; then
  HASH_BIN="sha256sum"
  HASH_ARGS=()
elif command -v shasum >/dev/null 2>&1; then
  HASH_BIN="shasum"
  HASH_ARGS=("-a" "256")
else
  echo "ERROR: neither sha256sum nor shasum found on remote host" >&2
  exit 1
fi
if stat -c "%s" /dev/null >/dev/null 2>&1; then
  STAT_ARGS=(-c "%s")
else
  STAT_ARGS=(-f "%z")
fi

matches_exclude_pattern() {
  local rel="$1"
  local pat="$2"
  local base="${rel##*/}"
  if [ -z "$pat" ]; then
    return 1
  fi
  case "$pat" in
    /*)
      local anchored="${pat#/}"
      local anchored_nt="${anchored%/}"
      if [ "${pat%/}" != "$pat" ]; then
        case "$rel" in
          ${anchored_nt}/*) return 0 ;;
        esac
      else
        case "$rel" in
          ${anchored}|${anchored_nt}/*) return 0 ;;
        esac
      fi
      ;;
    */)
      local nt="${pat%/}"
      case "$rel" in
        ${nt}/*|*/${nt}/*) return 0 ;;
      esac
      ;;
    */*)
      local nt="${pat%/}"
      case "$rel" in
        ${pat}|${nt}/*) return 0 ;;
      esac
      ;;
    *)
      case "$base" in
        ${pat}) return 0 ;;
      esac
      case "$rel" in
        ${pat}/*|*/${pat}/*) return 0 ;;
      esac
      ;;
  esac
  return 1
}

prune_expr=(-name ".sync_staging_*")
if [ "$include_ds" -eq 0 ]; then
  prune_expr+=(-o -name "datasets")
fi

total_bytes=0
tmp_lines="$(mktemp "${TMPDIR:-/tmp}/orx_remote_manifest.XXXXXX")"
trap '\''rm -f "$tmp_lines"'\'' EXIT

while IFS= read -r -d "" f; do
  rel="${f#./}"
  skip=0
  if [ "$#" -gt 0 ]; then
    for pat in "$@"; do
      if matches_exclude_pattern "$rel" "$pat"; then
        skip=1
        break
      fi
    done
  fi
  if [ "$skip" -eq 1 ]; then
    continue
  fi
  fsize="$(stat "${STAT_ARGS[@]}" "$f")"
  total_bytes=$((total_bytes + fsize))
  hline="$("$HASH_BIN" ${HASH_ARGS[@]+"${HASH_ARGS[@]}"} "$f")"
  hash="${hline%% *}"
  printf "%s  %s\n" "$hash" "$rel" >> "$tmp_lines"
done < <(
  find . \
    \( -type d \( "${prune_expr[@]}" \) -prune \) \
    -o \( -type f \
      ! -name "*.tmp" \
      ! -name "*.part" \
      ! -name "*.partial" \
      ! -path "./SYNC_SHA256SUMS.txt" \
      ! -path "./sync_manifest.json" \
      -print0 \)
)
printf "#ORX_TOTAL_BYTES=%s\n" "$total_bytes"
if [ -s "$tmp_lines" ]; then
  LC_ALL=C sort -k2 "$tmp_lines"
fi
'

  # Safely shell-escape positional arguments so remote shell never glob-expands --exclude patterns.
  local remote_args_q=""
  local arg q
  for arg in "$REMOTE_DIR" "$INCLUDE_DATASETS"; do
    printf -v q '%q' "$arg"
    remote_args_q="${remote_args_q} ${q}"
  done
  if [ "${#EXTRA_EXCLUDES[@]}" -gt 0 ]; then
    for arg in "${EXTRA_EXCLUDES[@]}"; do
      printf -v q '%q' "$arg"
      remote_args_q="${remote_args_q} ${q}"
    done
  fi

  ssh "${SSH_OPTS[@]}" "$target" "bash -s --${remote_args_q}" <<< "$remote_cmd" > "$MANIFEST_RAW_TMP" || return 1
  extract_manifest_and_bytes "$MANIFEST_RAW_TMP" "$out_file" || return 1
  rm -f "$MANIFEST_RAW_TMP"
  MANIFEST_RAW_TMP=""
}

# Validates manifest format, normalizes ordering, rejects empty/traversal/duplicate entries.
normalize_and_validate_manifest() {
  local manifest_file="$1"
  python3 - "$manifest_file" <<'PY'
import os, re, sys

manifest_path = sys.argv[1]
line_re = re.compile(r"^([0-9a-f]{64})  ([^\r\n]+)$")

with open(manifest_path, "r", encoding="utf-8", errors="strict") as f:
    raw_lines = f.read().splitlines()

if not raw_lines:
    print("ERROR: SHA-256 manifest is empty (0 eligible files).", file=sys.stderr)
    sys.exit(1)

entries = {}
for lineno, line in enumerate(raw_lines, start=1):
    m = line_re.match(line)
    if not m:
        print(f"ERROR: Malformed manifest line {lineno}: {line!r}", file=sys.stderr)
        sys.exit(1)
    digest, relpath = m.group(1), m.group(2)
    if relpath.startswith("/") or "\x00" in relpath:
        print(f"ERROR: Unsafe absolute/null path at line {lineno}: {relpath!r}", file=sys.stderr)
        sys.exit(1)
    parts = relpath.split("/")
    if any(p in ("", ".", "..") for p in parts):
        print(f"ERROR: Unsafe relative path segment at line {lineno}: {relpath!r}", file=sys.stderr)
        sys.exit(1)
    if relpath in entries:
        print(f"ERROR: Duplicate path in manifest at line {lineno}: {relpath!r}", file=sys.stderr)
        sys.exit(1)
    entries[relpath] = digest

# Rewrite deterministically sorted by relative path (UTF-8 / C byte order).
tmp_path = f"{manifest_path}.norm"
with open(tmp_path, "w", encoding="utf-8", newline="\n") as out:
    for relpath in sorted(entries.keys(), key=lambda s: s.encode("utf-8")):
        out.write(f"{entries[relpath]}  {relpath}\n")
    out.flush()
    os.fsync(out.fileno())
os.replace(tmp_path, manifest_path)
PY
}

# Copies manifest-listed regular files from an extracted scp tree into staging_dir.
populate_staging_from_extracted_tree() {
  local extracted_root="$1"
  local staging_dir="$2"
  local manifest_file="$3"
  python3 - "$extracted_root" "$staging_dir" "$manifest_file" <<'PY'
import os, re, shutil, sys

extracted_root, staging_dir, manifest_path = sys.argv[1:4]
line_re = re.compile(r"^([0-9a-f]{64})  ([^\r\n]+)$")

if not os.path.isdir(extracted_root):
    print(f"ERROR: Extracted scp directory not found: {extracted_root}", file=sys.stderr)
    sys.exit(1)

with open(manifest_path, "r", encoding="utf-8") as f:
    lines = f.read().splitlines()

root_real = os.path.realpath(extracted_root)
for line in lines:
    m = line_re.match(line)
    if not m:
        print(f"ERROR: Malformed manifest line: {line!r}", file=sys.stderr)
        sys.exit(1)
    relpath = m.group(2)
    src = os.path.join(extracted_root, relpath)
    if os.path.islink(src) or not os.path.isfile(src):
        print(f"ERROR: Missing or non-regular file in scp transfer: {relpath}", file=sys.stderr)
        sys.exit(1)
    src_real = os.path.realpath(src)
    if os.path.commonpath([root_real, src_real]) != root_real:
        print(f"ERROR: Path escapes extracted directory: {relpath}", file=sys.stderr)
        sys.exit(1)
    dst = os.path.join(staging_dir, relpath)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
PY
}

# Transfers remote_dir contents into staging_dir using rsync -az --partial with scp -r fallback.
transfer_remote_to_staging() {
  local staging_dir="$1"
  local manifest_file="$2"
  local target="${REMOTE_USER}@${HOST}"
  local remote_src="${REMOTE_DIR%/}"
  if [ -z "$remote_src" ]; then
    remote_src="/"
  fi

  local use_rsync=0
  if command -v rsync >/dev/null 2>&1; then
    if ssh "${SSH_OPTS[@]}" "$target" "command -v rsync >/dev/null 2>&1"; then
      use_rsync=1
    else
      echo "WARN: rsync unavailable on remote host; falling back to scp -r" >&2
    fi
  else
    echo "WARN: rsync unavailable locally; falling back to scp -r" >&2
  fi

  if [ "$use_rsync" -eq 1 ]; then
    build_rsync_exclude_args
    local rsync_src
    if [ "$remote_src" = "/" ]; then
      rsync_src="${target}:/"
    else
      rsync_src="${target}:${remote_src}/"
    fi
    set +e
    rsync -az --partial \
      "${RSYNC_EXCLUDE_ARGS[@]}" \
      -e "$RSYNC_RSH" \
      "$rsync_src" "${staging_dir}/"
    local rsync_rc=$?
    set -e
    if [ "$rsync_rc" -eq 0 ]; then
      return 0
    fi
    if [ "$rsync_rc" -eq 127 ]; then
      echo "WARN: rsync returned 127 (unavailable on remote); falling back to scp -r" >&2
    else
      echo "ERROR: rsync failed with exit code ${rsync_rc}" >&2
      exit "$rsync_rc"
    fi
  fi

  # Safety guard before unfiltered scp -r: refuse to blindly download excluded datasets/ directories.
  if [ "$INCLUDE_DATASETS" -eq 0 ]; then
    local remote_src_q
    printf -v remote_src_q '%q' "$remote_src"
    if ssh "${SSH_OPTS[@]}" "$target" "find ${remote_src_q} -type d -name datasets -print -quit 2>/dev/null | grep -q ."; then
      echo "ERROR: rsync is unavailable and ${remote_src} contains a datasets/ directory; refusing unfiltered scp -r to protect local disk (exit 5). Pass --remote-dir ${remote_src%/}/raw or install rsync." >&2
      exit 5
    fi
  fi

  # Verify unfiltered remote directory size fits local headroom before scp -r.
  local remote_src_q raw_kib raw_bytes
  printf -v remote_src_q '%q' "$remote_src"
  raw_kib="$(ssh "${SSH_OPTS[@]}" "$target" "du -sk ${remote_src_q}" | awk '{print $1}')"
  case "$raw_kib" in
    ''|*[!0-9]*)
      echo "ERROR: Unable to determine unfiltered remote size prior to scp -r fallback" >&2
      exit 1
      ;;
  esac
  raw_bytes=$((raw_kib * 1024))
  check_local_disk_headroom "$LOCAL_DIR" "$raw_bytes" "$MIN_FREE_GIB" || exit $?

  # Automatic scp -r fallback into an isolated temp directory on the same filesystem.
  SCP_TMP_DIR="${LOCAL_DIR}/.sync_scp_$$"
  rm -rf "$SCP_TMP_DIR"
  mkdir -p "$SCP_TMP_DIR"

  if [ "$remote_src" = "/" ]; then
    scp -r -p "${SCP_OPTS[@]}" "${target}:/." "${SCP_TMP_DIR}/"
    populate_staging_from_extracted_tree "$SCP_TMP_DIR" "$staging_dir" "$manifest_file"
  else
    local base_name
    base_name="$(basename "$remote_src")"
    scp -r -p "${SCP_OPTS[@]}" "${target}:${remote_src}" "${SCP_TMP_DIR}/"
    populate_staging_from_extracted_tree "${SCP_TMP_DIR}/${base_name}" "$staging_dir" "$manifest_file"
  fi
  rm -rf "$SCP_TMP_DIR"
  SCP_TMP_DIR=""
}

# Verifies native shasum/sha256sum -c inside target_dir against checksum_file.
run_checksum_check() {
  local target_dir="$1"
  local checksum_file="$2"
  local abs_checksum
  abs_checksum="$(abs_path "$checksum_file")"
  VERIFY_LOG="$(mktemp "${TMPDIR:-/tmp}/orx_sync_verify.XXXXXX")"
  if ! (cd "$target_dir" && "$LOCAL_HASH_BIN" "${LOCAL_CHECK_ARGS[@]}" "$abs_checksum") >"$VERIFY_LOG" 2>&1; then
    echo "ERROR: SHA-256 verification failed in ${target_dir}:" >&2
    cat "$VERIFY_LOG" >&2
    rm -f "$VERIFY_LOG"
    VERIFY_LOG=""
    return 1
  fi
  rm -f "$VERIFY_LOG"
  VERIFY_LOG=""
  return 0
}

# Verifies every manifest entry in staging_dir (strict regular-file + SHA-256 check),
# and ONLY after 100% pass atomically promotes verified files + SYNC_SHA256SUMS.txt + sync_manifest.json.
verify_and_promote_staging() {
  local staging_dir="$1"
  local local_dir="$2"
  local remote_dir="$3"
  local manifest_file="$4"
  local manifest_json="$5"

  # Double-check with native shasum -a 256 -c (or sha256sum -c) before promoting anything.
  # Explicit `|| return 1` ensures fail-fast behavior even when called in a conditional context.
  run_checksum_check "$staging_dir" "$manifest_file" || return 1

  python3 - "$staging_dir" "$local_dir" "$remote_dir" "$manifest_file" "$manifest_json" "$$" <<'PY' || return 1
import datetime, hashlib, json, os, re, shutil, sys

staging_dir, local_dir, remote_dir, manifest_path, manifest_json_path, pid = sys.argv[1:7]
local_dir = os.path.abspath(local_dir)
manifest_json_path = os.path.abspath(manifest_json_path)
checksum_dest = os.path.join(local_dir, "SYNC_SHA256SUMS.txt")
line_re = re.compile(r"^([0-9a-f]{64})  ([^\r\n]+)$")

with open(manifest_path, "r", encoding="utf-8", errors="strict") as f:
    raw_lines = f.read().splitlines()

if not raw_lines:
    print("ERROR: Refusing to promote empty manifest.", file=sys.stderr)
    sys.exit(1)

staging_real = os.path.realpath(staging_dir)
entries = []
seen = set()

# Phase 1: Full verification of every staged file prior to touching local_dir.
for lineno, line in enumerate(raw_lines, start=1):
    m = line_re.match(line)
    if not m:
        print(f"ERROR: Malformed manifest line {lineno}: {line!r}", file=sys.stderr)
        sys.exit(1)
    expected_sha, relpath = m.group(1), m.group(2)
    parts = relpath.split("/")
    if relpath.startswith("/") or "\x00" in relpath or any(p in ("", ".", "..") for p in parts):
        print(f"ERROR: Unsafe path at line {lineno}: {relpath!r}", file=sys.stderr)
        sys.exit(1)
    if relpath in seen:
        print(f"ERROR: Duplicate path at line {lineno}: {relpath!r}", file=sys.stderr)
        sys.exit(1)
    seen.add(relpath)

    src = os.path.join(staging_dir, relpath)
    if os.path.islink(src) or not os.path.isfile(src):
        print(f"ERROR: Staged file missing or not a regular file: {relpath}", file=sys.stderr)
        sys.exit(1)
    src_real = os.path.realpath(src)
    if os.path.commonpath([staging_real, src_real]) != staging_real:
        print(f"ERROR: Staged path escapes staging directory: {relpath}", file=sys.stderr)
        sys.exit(1)

    dst = os.path.join(local_dir, relpath)
    if os.path.isdir(dst) and not os.path.islink(dst):
        print(f"ERROR: Destination path is already a directory: {dst}", file=sys.stderr)
        sys.exit(1)

    # Verify intermediate parent paths in local_dir are not conflicting regular files.
    cur = local_dir
    for part in parts[:-1]:
        cur = os.path.join(cur, part)
        if os.path.exists(cur) and not os.path.isdir(cur):
            print(f"ERROR: Destination parent exists as non-directory: {cur}", file=sys.stderr)
            sys.exit(1)

    h = hashlib.sha256()
    size_bytes = 0
    with open(src, "rb") as rf:
        while True:
            chunk = rf.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            size_bytes += len(chunk)
    actual_sha = h.hexdigest()
    if actual_sha != expected_sha:
        print(
            f"ERROR: SHA-256 mismatch for {relpath}: expected {expected_sha}, got {actual_sha}",
            file=sys.stderr,
        )
        sys.exit(1)

    entries.append({
        "path": relpath,
        "sha256": actual_sha,
        "bytes": int(size_bytes),
    })

entries.sort(key=lambda item: item["path"].encode("utf-8"))
total_bytes = sum(item["bytes"] for item in entries)
synced_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

# Phase 2: Atomic promotion into local_dir (same filesystem rename).
for item in entries:
    relpath = item["path"]
    src = os.path.join(staging_dir, relpath)
    dst = os.path.join(local_dir, relpath)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    os.replace(src, dst)

# Phase 3: Atomically write SYNC_SHA256SUMS.txt.
checksum_tmp = os.path.join(local_dir, f".SYNC_SHA256SUMS.txt.tmp_{pid}")
with open(checksum_tmp, "w", encoding="utf-8", newline="\n") as cf:
    for item in entries:
        cf.write(f"{item['sha256']}  {item['path']}\n")
    cf.flush()
    os.fsync(cf.fileno())
os.replace(checksum_tmp, checksum_dest)

# Phase 4: Atomically write strict sync_manifest.json (allow_nan=False).
payload = {
    "synced_utc": synced_utc,
    "remote_dir": remote_dir,
    "local_dir": local_dir,
    "file_count": len(entries),
    "total_bytes": int(total_bytes),
    "sha256_verified": True,
    "checksum_file": checksum_dest,
    "files": entries,
}
serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
# Round-trip strict check.
json.loads(serialized, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-JSON constant: {c}")))

manifest_parent = os.path.dirname(manifest_json_path) or "."
os.makedirs(manifest_parent, exist_ok=True)
manifest_tmp_out = os.path.join(manifest_parent, f".{os.path.basename(manifest_json_path)}.tmp_{pid}")
with open(manifest_tmp_out, "w", encoding="utf-8", newline="\n") as mf:
    mf.write(serialized)
    mf.flush()
    os.fsync(mf.fileno())
os.replace(manifest_tmp_out, manifest_json_path)
PY

  # Final sanity check directly on promoted local_dir.
  run_checksum_check "$local_dir" "${local_dir}/SYNC_SHA256SUMS.txt" || return 1
}

verify_only_local() {
  local local_dir="$1"
  if [ ! -d "$local_dir" ]; then
    echo "ERROR: Local directory does not exist: $local_dir" >&2
    exit 1
  fi
  local checksum_file="${local_dir}/SYNC_SHA256SUMS.txt"
  if [ ! -f "$checksum_file" ]; then
    echo "ERROR: Checksum file not found: $checksum_file" >&2
    exit 1
  fi
  if [ ! -s "$checksum_file" ]; then
    echo "ERROR: Checksum file is empty: $checksum_file" >&2
    exit 1
  fi

  # Validate format & relative path safety without mutating the checksum file.
  local file_count
  file_count="$(python3 - "$checksum_file" <<'PY'
import re, sys
line_re = re.compile(r"^([0-9a-f]{64})  ([^\r\n]+)$")
with open(sys.argv[1], "r", encoding="utf-8", errors="strict") as f:
    lines = f.read().splitlines()
if not lines:
    print("ERROR: Checksum file contains no entries.", file=sys.stderr)
    sys.exit(1)
seen = set()
for lineno, line in enumerate(lines, start=1):
    m = line_re.match(line)
    if not m:
        print(f"ERROR: Malformed checksum line {lineno}: {line!r}", file=sys.stderr)
        sys.exit(1)
    rel = m.group(2)
    parts = rel.split("/")
    if rel.startswith("/") or "\x00" in rel or any(p in ("", ".", "..") for p in parts):
        print(f"ERROR: Unsafe path in checksum file at line {lineno}: {rel!r}", file=sys.stderr)
        sys.exit(1)
    if rel in seen:
        print(f"ERROR: Duplicate path in checksum file at line {lineno}: {rel!r}", file=sys.stderr)
        sys.exit(1)
    seen.add(rel)
print(len(lines))
PY
)" || return 1
  run_checksum_check "$local_dir" "$checksum_file" || return 1
  echo "OK: Verified ${file_count} files against ${checksum_file}"
}

run_self_test() {
  local self_script
  self_script="$(abs_path "$0")"
  SELFTEST_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/orx_sync_selftest.XXXXXX")"

  local mock_remote="${SELFTEST_ROOT}/remote_exp"
  local mock_local="${SELFTEST_ROOT}/local_raw"
  local mock_local_scp="${SELFTEST_ROOT}/local_raw_scp"
  local mock_local_custom="${SELFTEST_ROOT}/local_raw_custom"
  local mock_local_incds="${SELFTEST_ROOT}/local_raw_incds"
  local mock_local_nospace="${SELFTEST_ROOT}/local_raw_nospace"
  local mock_manifest="${SELFTEST_ROOT}/remote.sha256"
  local custom_manifest="${SELFTEST_ROOT}/custom.sha256"
  local incds_manifest="${SELFTEST_ROOT}/incds.sha256"
  local bad_manifest="${SELFTEST_ROOT}/bad.sha256"
  local traversal_manifest="${SELFTEST_ROOT}/traversal.sha256"
  local empty_dir="${SELFTEST_ROOT}/empty_remote"
  local empty_manifest="${SELFTEST_ROOT}/empty.sha256"
  local scp_extract="${SELFTEST_ROOT}/scp_extract"

  # Assert default --remote-dir matches R2-B01 contract.
  if [ "$DEFAULT_REMOTE_DIR" != "/root/frontier_exp/raw" ]; then
    echo "ERROR: self-test failed: DEFAULT_REMOTE_DIR must be /root/frontier_exp/raw (got ${DEFAULT_REMOTE_DIR})" >&2
    exit 1
  fi

  mkdir -p \
    "${mock_remote}/raw" \
    "${mock_remote}/checkpoints" \
    "${mock_remote}/logs" \
    "${mock_remote}/scratch" \
    "${mock_remote}/datasets" \
    "${mock_remote}/sub/datasets" \
    "${mock_remote}/.sync_staging_old" \
    "$mock_local" \
    "$mock_local_scp" \
    "$mock_local_custom" \
    "$mock_local_incds" \
    "$mock_local_nospace" \
    "$empty_dir" \
    "$scp_extract"

  python3 - "$mock_remote" <<'PY'
import json, os, sys
root = sys.argv[1]
with open(os.path.join(root, "env_fingerprint.json"), "w", encoding="utf-8") as f:
    json.dump({"gpu": "H100_SXM", "driver": "self-test"}, f)
with open(os.path.join(root, "raw", "metrics_seed0.json"), "w", encoding="utf-8") as f:
    json.dump({"loss": 0.0123, "seed": 0}, f)
with open(os.path.join(root, "checkpoints", "ckpt with spaces.npz"), "wb") as f:
    f.write(b"\x00\x01\x02ORX_BINARY_TEST\xff\xfe\n")
with open(os.path.join(root, "logs", "train.log"), "w", encoding="utf-8") as f:
    f.write("step=1 loss=0.5\nstep=2 loss=0.0123\n")
with open(os.path.join(root, "checkpoints", "skip_me.pt"), "wb") as f:
    f.write(b"CUSTOM_EXCLUDE_PT")
with open(os.path.join(root, "scratch", "debug.txt"), "w", encoding="utf-8") as f:
    f.write("CUSTOM_EXCLUDE_DIR")
# Default-excluded datasets/ directories (both root and nested):
with open(os.path.join(root, "datasets", "huge_dns.npy"), "wb") as f:
    f.write(b"REGENERABLE_DNS_ARRAY" * 64)
with open(os.path.join(root, "sub", "datasets", "nested.npy"), "wb") as f:
    f.write(b"NESTED_DNS_ARRAY" * 16)
# Excluded temp/partial/staging files:
with open(os.path.join(root, "partial_write.tmp"), "w", encoding="utf-8") as f:
    f.write("SHOULD_NOT_SYNC")
with open(os.path.join(root, "inflight.part"), "w", encoding="utf-8") as f:
    f.write("SHOULD_NOT_SYNC")
with open(os.path.join(root, "other.partial"), "w", encoding="utf-8") as f:
    f.write("SHOULD_NOT_SYNC")
with open(os.path.join(root, ".sync_staging_old", "stale.json"), "w", encoding="utf-8") as f:
    f.write("{}")
PY

  # Test 1: Clean rsync sync (default excludes datasets/ even when syncing parent root) + manifest validation.
  INCLUDE_DATASETS=0
  EXTRA_EXCLUDES=()
  generate_local_dir_manifest "$mock_remote" "$mock_manifest" 0
  normalize_and_validate_manifest "$mock_manifest"
  local default_bytes="$REMOTE_TRANSFER_BYTES"
  check_local_disk_headroom "$mock_local" "$default_bytes" "0.01" >/dev/null

  build_rsync_exclude_args
  STAGING_DIR="${mock_local}/.sync_staging_$$"
  rm -rf "$STAGING_DIR"
  mkdir -p "$STAGING_DIR"
  rsync -az --partial \
    "${RSYNC_EXCLUDE_ARGS[@]}" \
    "${mock_remote}/" "${STAGING_DIR}/"
  verify_and_promote_staging "$STAGING_DIR" "$mock_local" "$mock_remote" "$mock_manifest" "${mock_local}/sync_manifest.json"
  rm -rf "$STAGING_DIR"
  STAGING_DIR=""

  # Verify excluded files (incl. datasets/ and sub/datasets/) absent, no staging leftovers, strict JSON & exact hashes/bytes.
  python3 - "$mock_local" "$mock_remote" "$default_bytes" <<'PY'
import hashlib, json, os, sys

local_dir, remote_dir, expected_default_bytes = sys.argv[1], sys.argv[2], int(sys.argv[3])
excluded = [
    "partial_write.tmp",
    "inflight.part",
    "other.partial",
    os.path.join(".sync_staging_old", "stale.json"),
    os.path.join("datasets", "huge_dns.npy"),
    os.path.join("sub", "datasets", "nested.npy"),
]
for rel in excluded:
    p = os.path.join(local_dir, rel)
    assert not os.path.exists(p), f"Excluded file leaked into local_dir: {rel}"

for name in os.listdir(local_dir):
    assert not name.startswith(".sync_staging_"), f"Leftover staging dir: {name}"

sums_path = os.path.join(local_dir, "SYNC_SHA256SUMS.txt")
assert os.path.isfile(sums_path), "SYNC_SHA256SUMS.txt missing"
with open(sums_path, "r", encoding="utf-8") as f:
    sum_lines = f.read().splitlines()
assert len(sum_lines) == 6, f"Expected 6 entries (datasets/ excluded), got {len(sum_lines)}: {sum_lines}"
for line in sum_lines:
    _, rel = line.split("  ", 1)
    assert not rel.startswith("/") and not rel.startswith("./"), f"Non-relative path: {rel}"

manifest_path = os.path.join(local_dir, "sync_manifest.json")
with open(manifest_path, "r", encoding="utf-8") as f:
    data = json.loads(
        f.read(),
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-JSON constant {c}")),
    )

required = {
    "synced_utc",
    "remote_dir",
    "local_dir",
    "file_count",
    "total_bytes",
    "sha256_verified",
    "checksum_file",
    "files",
}
missing = required - set(data.keys())
assert not missing, f"Missing manifest keys: {missing}"
assert data["sha256_verified"] is True
assert data["file_count"] == 6
assert data["remote_dir"] == remote_dir
assert data["local_dir"] == os.path.abspath(local_dir)
assert data["checksum_file"] == os.path.abspath(sums_path)
assert len(data["files"]) == 6

byte_sum = 0
for item in data["files"]:
    assert set(item.keys()) == {"path", "sha256", "bytes"}
    fp = os.path.join(local_dir, item["path"])
    raw = open(fp, "rb").read()
    assert item["bytes"] == len(raw)
    assert item["sha256"] == hashlib.sha256(raw).hexdigest()
    byte_sum += len(raw)
assert data["total_bytes"] == byte_sum
assert expected_default_bytes == byte_sum, f"remote_transfer_bytes mismatch: {expected_default_bytes} != {byte_sum}"
PY

  # Test 1b: Repeatable custom --exclude works for both manifest and rsync.
  INCLUDE_DATASETS=0
  EXTRA_EXCLUDES=("*.pt" "scratch/")
  generate_local_dir_manifest "$mock_remote" "$custom_manifest" 0 "${EXTRA_EXCLUDES[@]}"
  normalize_and_validate_manifest "$custom_manifest"
  build_rsync_exclude_args
  STAGING_DIR="${mock_local_custom}/.sync_staging_$$"
  rm -rf "$STAGING_DIR"
  mkdir -p "$STAGING_DIR"
  rsync -az --partial \
    "${RSYNC_EXCLUDE_ARGS[@]}" \
    "${mock_remote}/" "${STAGING_DIR}/"
  verify_and_promote_staging "$STAGING_DIR" "$mock_local_custom" "$mock_remote" "$custom_manifest" "${mock_local_custom}/sync_manifest.json"
  rm -rf "$STAGING_DIR"
  STAGING_DIR=""
  python3 - "$mock_local_custom" <<'PY'
import json, os, sys
d = sys.argv[1]
for rel in ("checkpoints/skip_me.pt", "scratch/debug.txt", "datasets/huge_dns.npy", "sub/datasets/nested.npy"):
    assert not os.path.exists(os.path.join(d, rel)), f"Custom/default exclude leaked: {rel}"
data = json.load(open(os.path.join(d, "sync_manifest.json"), "r", encoding="utf-8"))
assert data["file_count"] == 4, f"Expected 4 files after custom excludes, got {data['file_count']}"
PY

  # Test 1c: --include-datasets opts datasets/ back in cleanly.
  INCLUDE_DATASETS=1
  EXTRA_EXCLUDES=()
  generate_local_dir_manifest "$mock_remote" "$incds_manifest" 1
  normalize_and_validate_manifest "$incds_manifest"
  local incds_bytes="$REMOTE_TRANSFER_BYTES"
  if [ "$incds_bytes" -le "$default_bytes" ]; then
    echo "ERROR: self-test failed: --include-datasets byte count did not exceed default (${incds_bytes} <= ${default_bytes})" >&2
    exit 1
  fi
  build_rsync_exclude_args
  STAGING_DIR="${mock_local_incds}/.sync_staging_$$"
  rm -rf "$STAGING_DIR"
  mkdir -p "$STAGING_DIR"
  rsync -az --partial \
    "${RSYNC_EXCLUDE_ARGS[@]}" \
    "${mock_remote}/" "${STAGING_DIR}/"
  verify_and_promote_staging "$STAGING_DIR" "$mock_local_incds" "$mock_remote" "$incds_manifest" "${mock_local_incds}/sync_manifest.json"
  rm -rf "$STAGING_DIR"
  STAGING_DIR=""
  test -f "${mock_local_incds}/datasets/huge_dns.npy"
  test -f "${mock_local_incds}/sub/datasets/nested.npy"
  INCLUDE_DATASETS=0
  EXTRA_EXCLUDES=()

  # Test 1d: Pre-transfer local df headroom guard aborts cleanly with exit code 5 BEFORE staging.
  local df_rc=0
  (check_local_disk_headroom "$mock_local_nospace" "1125899906842624" "2.0") >/dev/null 2>&1 || df_rc=$?
  if [ "$df_rc" -ne 5 ]; then
    echo "ERROR: self-test failed: df guard expected exit 5 for huge transfer, got ${df_rc}" >&2
    exit 1
  fi
  df_rc=0
  (check_local_disk_headroom "$mock_local_nospace" "$default_bytes" "999999.0") >/dev/null 2>&1 || df_rc=$?
  if [ "$df_rc" -ne 5 ]; then
    echo "ERROR: self-test failed: df guard expected exit 5 for huge min-free-gib, got ${df_rc}" >&2
    exit 1
  fi
  python3 - "$mock_local_nospace" <<'PY'
import os, sys
left = [n for n in os.listdir(sys.argv[1]) if n.startswith(".sync_staging_")]
assert not left, f"Staging directory was created despite df guard abort: {left}"
PY

  # Test 1e: CLI flag validation rejects invalid --min-free-gib.
  if "$self_script" --min-free-gib nan --verify-only --local-dir "$mock_local" >/dev/null 2>&1; then
    echo "ERROR: self-test failed: --min-free-gib nan was accepted" >&2
    exit 1
  fi
  if "$self_script" --min-free-gib -1 --verify-only --local-dir "$mock_local" >/dev/null 2>&1; then
    echo "ERROR: self-test failed: --min-free-gib -1 was accepted" >&2
    exit 1
  fi

  # Independent standard shasum -a 256 -c check (exact contract consumed by orx-clean).
  (cd "$mock_local" && shasum -a 256 -c SYNC_SHA256SUMS.txt >/dev/null)
  if command -v sha256sum >/dev/null 2>&1; then
    (cd "$mock_local" && sha256sum -c SYNC_SHA256SUMS.txt >/dev/null)
  fi

  # Test 2: --verify-only succeeds on clean pulled dir.
  "$self_script" --verify-only --local-dir "$mock_local" >/dev/null

  # Test 3: Tampering with a pulled file causes --verify-only to fail nonzero.
  local orig_backup="${SELFTEST_ROOT}/metrics_seed0.json.bak"
  cp -p "${mock_local}/raw/metrics_seed0.json" "$orig_backup"
  printf '{"loss": 9.9999, "seed": 0}\n' > "${mock_local}/raw/metrics_seed0.json"
  if "$self_script" --verify-only --local-dir "$mock_local" >/dev/null 2>&1; then
    echo "ERROR: self-test failed: tampered file passed --verify-only" >&2
    exit 1
  fi
  cp -p "$orig_backup" "${mock_local}/raw/metrics_seed0.json"
  "$self_script" --verify-only --local-dir "$mock_local" >/dev/null

  # Test 4: Missing pulled file causes --verify-only to fail nonzero.
  rm -f "${mock_local}/logs/train.log"
  if "$self_script" --verify-only --local-dir "$mock_local" >/dev/null 2>&1; then
    echo "ERROR: self-test failed: missing file passed --verify-only" >&2
    exit 1
  fi
  cp -p "${mock_remote}/logs/train.log" "${mock_local}/logs/train.log"
  "$self_script" --verify-only --local-dir "$mock_local" >/dev/null

  # Test 5: Corrupted staging transfer must fail and leave existing local_dir intact.
  local saved_manifest="${SELFTEST_ROOT}/saved_manifest.json"
  local saved_sums="${SELFTEST_ROOT}/saved_sums.txt"
  cp -p "${mock_local}/sync_manifest.json" "$saved_manifest"
  cp -p "${mock_local}/SYNC_SHA256SUMS.txt" "$saved_sums"
  sed '1s/^[0-9a-f]/0/' "$mock_manifest" > "$bad_manifest"
  if cmp -s "$mock_manifest" "$bad_manifest"; then
    sed '1s/^[0-9a-f]/1/' "$mock_manifest" > "$bad_manifest"
  fi
  build_rsync_exclude_args
  STAGING_DIR="${mock_local}/.sync_staging_$$"
  rm -rf "$STAGING_DIR"
  mkdir -p "$STAGING_DIR"
  rsync -az --partial \
    "${RSYNC_EXCLUDE_ARGS[@]}" \
    "${mock_remote}/" "${STAGING_DIR}/"
  if (verify_and_promote_staging "$STAGING_DIR" "$mock_local" "$mock_remote" "$bad_manifest" "${mock_local}/sync_manifest.json") >/dev/null 2>&1; then
    echo "ERROR: self-test failed: mismatched manifest promoted into local_dir" >&2
    exit 1
  fi
  rm -rf "$STAGING_DIR"
  STAGING_DIR=""
  cmp -s "${mock_local}/sync_manifest.json" "$saved_manifest"
  cmp -s "${mock_local}/SYNC_SHA256SUMS.txt" "$saved_sums"
  "$self_script" --verify-only --local-dir "$mock_local" >/dev/null

  # Test 6: scp fallback extraction helper path produces identical verified result.
  cp -R -p "${mock_remote}" "${scp_extract}/remote_exp"
  STAGING_DIR="${mock_local_scp}/.sync_staging_$$"
  rm -rf "$STAGING_DIR"
  mkdir -p "$STAGING_DIR"
  populate_staging_from_extracted_tree "${scp_extract}/remote_exp" "$STAGING_DIR" "$mock_manifest"
  verify_and_promote_staging "$STAGING_DIR" "$mock_local_scp" "$mock_remote" "$mock_manifest" "${mock_local_scp}/sync_manifest.json"
  rm -rf "$STAGING_DIR"
  STAGING_DIR=""
  "$self_script" --verify-only --local-dir "$mock_local_scp" >/dev/null
  cmp -s "${mock_local}/SYNC_SHA256SUMS.txt" "${mock_local_scp}/SYNC_SHA256SUMS.txt"

  # Test 7: Path traversal manifest entry is rejected.
  printf '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef  ../escape.txt\n' > "$traversal_manifest"
  if (normalize_and_validate_manifest "$traversal_manifest") >/dev/null 2>&1; then
    echo "ERROR: self-test failed: traversal path accepted" >&2
    exit 1
  fi

  # Test 8: Empty remote directory manifest fails cleanly.
  generate_local_dir_manifest "$empty_dir" "$empty_manifest"
  if (normalize_and_validate_manifest "$empty_manifest") >/dev/null 2>&1; then
    echo "ERROR: self-test failed: empty manifest accepted" >&2
    exit 1
  fi

  echo "SELF-TEST PASS: default /root/frontier_exp/raw, datasets/ auto-exclude & --include-datasets opt-in, custom --exclude, df headroom guard (exit 5 before staging), clean rsync sync, SYNC_SHA256SUMS.txt, sync_manifest.json (strict JSON), verify-only tamper & missing detection, staging rollback, scp fallback extraction, traversal rejection, empty-dir rejection."
}

main() {
  parse_args "$@"
  detect_local_tools
  validate_min_free_gib

  if [ "$SELF_TEST" -eq 1 ]; then
    run_self_test
    exit 0
  fi

  mkdir -p "$LOCAL_DIR"
  LOCAL_DIR="$(abs_path "$LOCAL_DIR")"

  if [ "$VERIFY_ONLY" -eq 1 ]; then
    verify_only_local "$LOCAL_DIR"
    exit 0
  fi

  if [ -z "$HOST" ]; then
    echo "ERROR: --host is required unless --self-test or --verify-only is specified" >&2
    usage >&2
    exit 1
  fi

  validate_port
  build_ssh_opts

  if [ -z "$MANIFEST_JSON" ]; then
    MANIFEST_JSON="${LOCAL_DIR}/sync_manifest.json"
  fi
  MANIFEST_JSON="$(abs_path "$MANIFEST_JSON")"
  mkdir -p "$(dirname "$MANIFEST_JSON")"

  MANIFEST_TMP="$(mktemp "${TMPDIR:-/tmp}/orx_sync_manifest.XXXXXX")"
  echo "INFO: Computing remote SHA-256 manifest & transfer size in ${REMOTE_USER}@${HOST}:${REMOTE_DIR} ..."
  fetch_remote_manifest "$MANIFEST_TMP"
  normalize_and_validate_manifest "$MANIFEST_TMP"

  # Pre-transfer local disk headroom guard BEFORE creating staging directory.
  check_local_disk_headroom "$LOCAL_DIR" "$REMOTE_TRANSFER_BYTES" "$MIN_FREE_GIB" || exit $?

  STAGING_DIR="${LOCAL_DIR}/.sync_staging_$$"
  rm -rf "$STAGING_DIR"
  mkdir -p "$STAGING_DIR"

  echo "INFO: Pulling artifacts into staging directory ${STAGING_DIR} ..."
  transfer_remote_to_staging "$STAGING_DIR" "$MANIFEST_TMP"

  echo "INFO: Verifying SHA-256 digests in staging and promoting atomically to ${LOCAL_DIR} ..."
  verify_and_promote_staging "$STAGING_DIR" "$LOCAL_DIR" "$REMOTE_DIR" "$MANIFEST_TMP" "$MANIFEST_JSON"

  rm -rf "$STAGING_DIR"
  STAGING_DIR=""
  rm -f "$MANIFEST_TMP"
  MANIFEST_TMP=""

  local count
  count="$(wc -l < "${LOCAL_DIR}/SYNC_SHA256SUMS.txt" | tr -d ' ')"
  echo "OK: Atomically synced and SHA-256 verified ${count} files -> ${LOCAL_DIR}"
  echo "OK: Checksums: ${LOCAL_DIR}/SYNC_SHA256SUMS.txt"
  echo "OK: Manifest : ${MANIFEST_JSON}"
}

main "$@"
