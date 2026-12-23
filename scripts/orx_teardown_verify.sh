#!/usr/bin/env bash
set -euo pipefail

# orx_teardown_verify.sh
# Safe, checksum-gated teardown & final compute receipt generator for ORX instances.
#
# Guarantees:
#   1. Verifies every file listed in SYNC_SHA256SUMS.txt (relative to --local-dir)
#      using `shasum -a 256 -c` (with `sha256sum -c` fallback) BEFORE any delete.
#      Requires non-empty verified checksums unless --allow-empty-artifacts is passed
#      (or --emergency-skip-checksum for hard-stop fallback, which NEVER skips Step 2).
#   2. Parses --manifest and aborts (exit 2) if ANY owned sandbox_id overlaps
#      untouchable_preexisting_ids (or if org_id mismatches / duplicate IDs exist).
#   3. Terminates ONLY active owned instances via `orx instance delete <sandbox_id>`,
#      recording exact UTC timestamps and atomically updating --manifest.
#   4. Polls `orx instance list <org_id>` (up to 6 attempts, 5s apart) to verify
#      ZERO owned sandbox IDs remain active/running and captures raw output.
#   5. Computes exact elapsed hours and dollar cost per owned instance and total,
#      checks total_cost_usd <= --policy-cap-usd (default 50.00), and atomically writes --receipt-json
#      (strict allow_nan=False) and --receipt-md.

DEFAULT_ORG_ID="01a19e77-33f5-7a11-9ae9-984cff718ca5"
DEFAULT_MANIFEST="/Users/gavin/Desktop/deducing/audits/orx_active_instances.json"
DEFAULT_LOCAL_DIR="/Users/gavin/Desktop/deducing/experiments/raw"
DEFAULT_RECEIPT_MD="/Users/gavin/Desktop/deducing/audits/ORX_COMPUTE_RECEIPT.md"
DEFAULT_RECEIPT_JSON="/Users/gavin/Desktop/deducing/audits/orx_receipt.json"
POLICY_HARD_CAP_USD="50.0"

ORG_ID="$DEFAULT_ORG_ID"
MANIFEST="$DEFAULT_MANIFEST"
LOCAL_DIR="$DEFAULT_LOCAL_DIR"
CHECKSUM_FILE=""
CHECKSUM_FILE_EXPLICIT=0
RECEIPT_MD="$DEFAULT_RECEIPT_MD"
RECEIPT_JSON="$DEFAULT_RECEIPT_JSON"
DRY_RUN=0
ALLOW_EMPTY_ARTIFACTS=0
EMERGENCY_SKIP_CHECKSUM=0
SELF_TEST=0

usage() {
  cat <<'EOF'
Usage: orx_teardown_verify.sh [OPTIONS]

Options:
  --org-id <id>              ORX organization ID (default: 01a19e77-33f5-7a11-9ae9-984cff718ca5)
  --manifest <path>          Active instances manifest JSON
                             (default: /Users/gavin/Desktop/deducing/audits/orx_active_instances.json)
  --local-dir <path>         Local raw artifacts directory
                             (default: /Users/gavin/Desktop/deducing/experiments/raw)
  --checksum-file <path>     SHA-256 checksums file (default: <local-dir>/SYNC_SHA256SUMS.txt)
  --receipt-md <path>        Output Markdown receipt path
                             (default: /Users/gavin/Desktop/deducing/audits/ORX_COMPUTE_RECEIPT.md)
  --receipt-json <path>      Output JSON receipt path
                             (default: /Users/gavin/Desktop/deducing/audits/orx_receipt.json)
  --dry-run                  Skip live `orx instance delete` / `orx instance list` calls;
                             still runs checksum verification, untouchable-ID guard, and
                             writes receipt files without mutating --manifest.
  --policy-cap-usd <float>   Budget policy hard cap in USD (default: 50.0; used for receipt
                             compliance check and exit-4 threshold).
  --allow-empty-artifacts    Allow missing or empty SYNC_SHA256SUMS.txt (emergency abort
                             before any run produces artifacts). If non-empty, checksums
                             are still strictly verified.
  --emergency-skip-checksum  EMERGENCY hard-stop fallback only (disabled by default; used by
                             orx_budget_watch.py at >= $49.50 or after sync failure/timeout).
                             Skips Step 1 checksum verification and records
                             "checksum_skipped_emergency": true in both receipts.
                             NEVER bypasses the Step 2 untouchable-ID safety guard!
  --self-test                Run full offline self-test suite in a temporary directory.
  -h, --help                 Show this help message and exit.

Exit codes:
  0  Success (or dry-run pass)
  1  Usage, runtime, delete, or list verification error
  2  Manifest guard failure (untouchable ID overlap, org_id mismatch, duplicate ID, bad schema)
  3  Artifact checksum verification failure (missing/empty/invalid/mismatched)
  4  Budget policy hard cap exceeded (total_cost_usd > --policy-cap-usd, default $50.00)
EOF
}

require_arg() {
  local flag="$1"
  if [[ $# -lt 2 || -z "${2:-}" ]]; then
    echo "ERROR: $flag requires a non-empty value." >&2
    exit 1
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --org-id)
      require_arg "$1" "${2:-}"
      ORG_ID="$2"
      shift 2
      ;;
    --manifest)
      require_arg "$1" "${2:-}"
      MANIFEST="$2"
      shift 2
      ;;
    --local-dir)
      require_arg "$1" "${2:-}"
      LOCAL_DIR="$2"
      shift 2
      ;;
    --checksum-file)
      require_arg "$1" "${2:-}"
      CHECKSUM_FILE="$2"
      CHECKSUM_FILE_EXPLICIT=1
      shift 2
      ;;
    --receipt-md)
      require_arg "$1" "${2:-}"
      RECEIPT_MD="$2"
      shift 2
      ;;
    --receipt-json)
      require_arg "$1" "${2:-}"
      RECEIPT_JSON="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --policy-cap-usd)
      require_arg "$1" "${2:-}"
      POLICY_HARD_CAP_USD="$2"
      shift 2
      ;;
    --allow-empty-artifacts)
      ALLOW_EMPTY_ARTIFACTS=1
      shift
      ;;
    --emergency-skip-checksum)
      EMERGENCY_SKIP_CHECKSUM=1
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
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

abs_path() {
  python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$1"
}

run_self_test() {
  local script_path
  script_path="$(abs_path "$0")"
  local tmp_root
  tmp_root="$(mktemp -d "${TMPDIR:-/tmp}/orx_teardown_selftest.XXXXXX")"
  trap 'rm -rf "$tmp_root"' RETURN

  echo "[self-test] workspace: $tmp_root"

  mkdir -p "$tmp_root/bin" "$tmp_root/raw/sub" "$tmp_root/audits" "$tmp_root/empty_raw"

  # Create deterministic mock `orx` CLI (never touches real cloud!).
  cat > "$tmp_root/bin/orx" <<'MOCK_EOF'
#!/usr/bin/env bash
set -euo pipefail
LOG_FILE="${MOCK_ORX_LOG:?}"
STATE_FILE="${MOCK_ORX_STATE:?}"
echo "$*" >> "$LOG_FILE"

if [[ "${1:-}" != "instance" ]]; then
  echo "mock orx: unsupported command: $*" >&2
  exit 1
fi
sub="${2:-}"
case "$sub" in
  delete)
    sid="${3:-}"
    if [[ -z "$sid" ]]; then
      echo "mock orx delete: missing sandbox_id" >&2
      exit 1
    fi
    python3 - "$STATE_FILE" "$sid" <<'PY'
import json, sys
state_path, sid = sys.argv[1], sys.argv[2]
with open(state_path, "r", encoding="utf-8") as fh:
    state = json.load(fh)
if sid in state.get("untouchable", []):
    raise SystemExit(f"FATAL MOCK GUARD: attempted delete of untouchable {sid}")
for inst in state["instances"]:
    if inst["sandbox_id"] == sid:
        inst["status"] = "deleting"
        inst["delete_polls_seen"] = 0
with open(state_path, "w", encoding="utf-8") as fh:
    json.dump(state, fh, indent=2)
PY
    echo "Deleting instance $sid"
    ;;
  list)
    org="${3:-}"
    python3 - "$STATE_FILE" "$org" <<'PY'
import json, sys
state_path, org = sys.argv[1], sys.argv[2]
with open(state_path, "r", encoding="utf-8") as fh:
    state = json.load(fh)
print(f"Instances for org {org}:")
print(f"{'ID':<22} {'GPU':<10} {'STATUS':<12} {'RATE'}")
keep = []
for inst in state["instances"]:
    if inst["status"] == "deleting":
        seen = inst.get("delete_polls_seen", 0)
        if seen == 0:
            inst["delete_polls_seen"] = 1
            print(f"{inst['sandbox_id']:<22} {inst['gpu']:<10} {'deleting':<12} {inst['rate']}")
            keep.append(inst)
        # On second poll, simulate complete removal.
    else:
        print(f"{inst['sandbox_id']:<22} {inst['gpu']:<10} {inst['status']:<12} {inst['rate']}")
        keep.append(inst)
state["instances"] = keep
with open(state_path, "w", encoding="utf-8") as fh:
    json.dump(state, fh, indent=2)
PY
    ;;
  *)
    echo "mock orx instance: unsupported subcommand: $sub" >&2
    exit 1
    ;;
esac
MOCK_EOF
  chmod +x "$tmp_root/bin/orx"

  # Create valid local artifacts + SYNC_SHA256SUMS.txt (with nested path).
  printf '{"metric": 0.991, "seed": 42}\n' > "$tmp_root/raw/results.json"
  printf 'seed,loss\n42,0.012\n' > "$tmp_root/raw/sub/metrics.csv"
  if command -v shasum >/dev/null 2>&1; then
    (cd "$tmp_root/raw" && shasum -a 256 results.json sub/metrics.csv > "$tmp_root/raw/SYNC_SHA256SUMS.txt")
  else
    (cd "$tmp_root/raw" && sha256sum results.json sub/metrics.csv > "$tmp_root/raw/SYNC_SHA256SUMS.txt")
  fi

  local now_iso two_h_ago one_h_ago thirty_h_ago
  read -r now_iso two_h_ago one_h_ago thirty_h_ago < <(python3 - <<'PY'
from datetime import datetime, timedelta, timezone
now = datetime.now(timezone.utc).replace(microsecond=0)
fmt = lambda dt: dt.isoformat().replace("+00:00", "Z")
print(fmt(now), fmt(now - timedelta(hours=2)), fmt(now - timedelta(hours=1)), fmt(now - timedelta(hours=30)))
PY
  )

  local test_org="01a19e77-33f5-7a11-9ae9-984cff718ca5"

  # (a) Untouchable ID rejection -> must exit 2 and never call `orx instance delete`.
  cat > "$tmp_root/audits/manifest_untouchable.json" <<EOF
{
  "org_id": "$test_org",
  "budget_warn_usd": 35.0,
  "budget_hard_cap_usd": 50.0,
  "untouchable_preexisting_ids": ["untouch-001", "untouch-002"],
  "owned_instances": [
    {
      "sandbox_id": "untouch-001",
      "gpu": "H100_SXM",
      "count": 1,
      "provider": "mock-cloud",
      "hourly_rate_usd": 2.0,
      "created_utc": "$one_h_ago",
      "deleted_utc": null,
      "status": "active",
      "ssh_host": "127.0.0.1",
      "ssh_port": 22,
      "ssh_user": "root"
    }
  ]
}
EOF
  : > "$tmp_root/orx_a.log"
  printf '{"untouchable":["untouch-001"],"instances":[]}\n' > "$tmp_root/state_a.json"
  local rc=0
  PATH="$tmp_root/bin:$PATH" MOCK_ORX_LOG="$tmp_root/orx_a.log" MOCK_ORX_STATE="$tmp_root/state_a.json" \
    "$script_path" \
      --org-id "$test_org" \
      --manifest "$tmp_root/audits/manifest_untouchable.json" \
      --local-dir "$tmp_root/raw" \
      --receipt-md "$tmp_root/out_a/ORX_COMPUTE_RECEIPT.md" \
      --receipt-json "$tmp_root/out_a/orx_receipt.json" \
      >"$tmp_root/a.out" 2>"$tmp_root/a.err" || rc=$?
  if [[ "$rc" -ne 2 ]]; then
    echo "FAIL [a]: expected exit 2 for untouchable ID overlap, got $rc" >&2
    cat "$tmp_root/a.err" >&2
    return 1
  fi
  if grep -q "delete" "$tmp_root/orx_a.log"; then
    echo "FAIL [a]: orx instance delete was called despite untouchable ID!" >&2
    return 1
  fi
  echo "[self-test] PASS (a): untouchable ID overlap rejected (exit 2, zero delete calls)"

  # (b) Corrupted local artifact checksum -> must abort (exit 3) before delete.
  cp -R "$tmp_root/raw" "$tmp_root/raw_corrupt"
  printf '{"metric": 0.000, "seed": 42}\n' > "$tmp_root/raw_corrupt/results.json"
  cat > "$tmp_root/audits/manifest_valid.json" <<EOF
{
  "org_id": "$test_org",
  "budget_warn_usd": 35.0,
  "budget_hard_cap_usd": 50.0,
  "untouchable_preexisting_ids": ["untouch-001", "untouch-002"],
  "owned_instances": [
    {
      "sandbox_id": "owned-done-1",
      "gpu": "H100_SXM",
      "count": 1,
      "provider": "mock-cloud",
      "hourly_rate_usd": 2.0,
      "created_utc": "$two_h_ago",
      "deleted_utc": "$one_h_ago",
      "status": "deleted",
      "ssh_host": "127.0.0.1",
      "ssh_port": 2201,
      "ssh_user": "root"
    },
    {
      "sandbox_id": "owned-active-1",
      "gpu": "H100_SXM",
      "count": 2,
      "provider": "mock-cloud",
      "hourly_rate_usd": 4.0,
      "created_utc": "$one_h_ago",
      "deleted_utc": null,
      "status": "active",
      "ssh_host": "127.0.0.1",
      "ssh_port": 2202,
      "ssh_user": "root"
    }
  ]
}
EOF
  : > "$tmp_root/orx_b.log"
  printf '{"untouchable":["untouch-001","untouch-002"],"instances":[]}\n' > "$tmp_root/state_b.json"
  rc=0
  PATH="$tmp_root/bin:$PATH" MOCK_ORX_LOG="$tmp_root/orx_b.log" MOCK_ORX_STATE="$tmp_root/state_b.json" \
    "$script_path" \
      --org-id "$test_org" \
      --manifest "$tmp_root/audits/manifest_valid.json" \
      --local-dir "$tmp_root/raw_corrupt" \
      --receipt-md "$tmp_root/out_b/ORX_COMPUTE_RECEIPT.md" \
      --receipt-json "$tmp_root/out_b/orx_receipt.json" \
      >"$tmp_root/b.out" 2>"$tmp_root/b.err" || rc=$?
  if [[ "$rc" -ne 3 ]]; then
    echo "FAIL [b]: expected exit 3 for corrupted checksum, got $rc" >&2
    cat "$tmp_root/b.err" >&2
    return 1
  fi
  if [[ -s "$tmp_root/orx_b.log" ]]; then
    echo "FAIL [b]: orx CLI was called despite checksum mismatch!" >&2
    return 1
  fi
  echo "[self-test] PASS (b): corrupted checksum aborted before delete (exit 3, zero orx calls)"

  # (c) Missing/empty checksum file rejected by default, allowed with --allow-empty-artifacts.
  rc=0
  PATH="$tmp_root/bin:$PATH" MOCK_ORX_LOG="$tmp_root/orx_b.log" MOCK_ORX_STATE="$tmp_root/state_b.json" \
    "$script_path" \
      --org-id "$test_org" \
      --manifest "$tmp_root/audits/manifest_valid.json" \
      --local-dir "$tmp_root/empty_raw" \
      --dry-run \
      --receipt-md "$tmp_root/out_c1/ORX_COMPUTE_RECEIPT.md" \
      --receipt-json "$tmp_root/out_c1/orx_receipt.json" \
      >"$tmp_root/c1.out" 2>"$tmp_root/c1.err" || rc=$?
  if [[ "$rc" -ne 3 ]]; then
    echo "FAIL [c1]: expected exit 3 for missing checksum file without --allow-empty-artifacts, got $rc" >&2
    return 1
  fi
  PATH="$tmp_root/bin:$PATH" MOCK_ORX_LOG="$tmp_root/orx_b.log" MOCK_ORX_STATE="$tmp_root/state_b.json" \
    "$script_path" \
      --org-id "$test_org" \
      --manifest "$tmp_root/audits/manifest_valid.json" \
      --local-dir "$tmp_root/empty_raw" \
      --dry-run \
      --allow-empty-artifacts \
      --receipt-md "$tmp_root/out_c2/ORX_COMPUTE_RECEIPT.md" \
      --receipt-json "$tmp_root/out_c2/orx_receipt.json" \
      >"$tmp_root/c2.out" 2>"$tmp_root/c2.err"
  echo "[self-test] PASS (c): missing checksum rejected by default; --allow-empty-artifacts permitted"

  # (d) Clean --dry-run teardown emits valid strict JSON & Markdown receipt without mutating manifest.
  cp "$tmp_root/audits/manifest_valid.json" "$tmp_root/audits/manifest_dryrun.json"
  cp "$tmp_root/audits/manifest_dryrun.json" "$tmp_root/audits/manifest_dryrun.orig.json"
  : > "$tmp_root/orx_d.log"
  printf '{"untouchable":["untouch-001","untouch-002"],"instances":[]}\n' > "$tmp_root/state_d.json"
  PATH="$tmp_root/bin:$PATH" MOCK_ORX_LOG="$tmp_root/orx_d.log" MOCK_ORX_STATE="$tmp_root/state_d.json" \
    "$script_path" \
      --org-id "$test_org" \
      --manifest "$tmp_root/audits/manifest_dryrun.json" \
      --local-dir "$tmp_root/raw" \
      --dry-run \
      --receipt-md "$tmp_root/out_d/ORX_COMPUTE_RECEIPT.md" \
      --receipt-json "$tmp_root/out_d/orx_receipt.json" \
      >"$tmp_root/d.out" 2>"$tmp_root/d.err"
  if [[ -s "$tmp_root/orx_d.log" ]]; then
    echo "FAIL [d]: dry-run invoked orx CLI!" >&2
    return 1
  fi
  cmp -s "$tmp_root/audits/manifest_dryrun.json" "$tmp_root/audits/manifest_dryrun.orig.json"
  python3 - "$tmp_root/out_d/orx_receipt.json" "$tmp_root/out_d/ORX_COMPUTE_RECEIPT.md" "$two_h_ago" "$one_h_ago" <<'PY'
import json, math, sys
jpath, mpath, two_h, one_h = sys.argv[1:5]
def reject_nonfinite(tok):
    raise ValueError(f"Non-finite JSON constant rejected: {tok}")
with open(jpath, "r", encoding="utf-8") as fh:
    data = json.load(fh, parse_constant=reject_nonfinite)
# Re-serialize strictly with allow_nan=False
json.dumps(data, allow_nan=False)
assert data["mode"] == "dry-run", data["mode"]
assert data["overall_status"] == "DRY_RUN_PASS", data["overall_status"]
assert data["artifact_verification"]["verified_file_count"] == 2
assert data["artifact_verification"]["status"] == "verified"
assert data["untouchable_guard"]["overlap_detected"] is False
assert data["untouchable_guard"]["untouchable_ids_targeted_for_delete"] == []
assert data["budget"]["policy_hard_cap_usd"] == 50.0
assert data["budget"]["budget_compliant"] is True
assert 5.9 <= data["budget"]["total_cost_usd"] <= 6.2, data["budget"]["total_cost_usd"]
assert math.isfinite(data["budget"]["total_cost_usd"])
by_id = {x["sandbox_id"]: x for x in data["instances"]}
assert by_id["owned-done-1"]["created_utc"] == two_h
assert by_id["owned-done-1"]["deleted_utc"] == one_h
assert abs(by_id["owned-done-1"]["cost_usd"] - 2.0) < 1e-6
assert by_id["owned-active-1"]["deleted_utc"] is None
assert by_id["owned-active-1"]["cost_end_utc"].endswith("Z")
with open(mpath, "r", encoding="utf-8") as fh:
    md = fh.read()
for needle in ["$50.00", "owned-done-1", "owned-active-1", "untouch-001", "untouch-002", two_h, one_h, "DRY_RUN_PASS"]:
    assert needle in md, f"Missing {needle!r} in receipt markdown"
PY
  echo "[self-test] PASS (d): clean --dry-run receipt JSON (allow_nan=False) & Markdown verified"

  # (e) Simulated live teardown using mock `orx` with 1-poll deleting delay.
  cp "$tmp_root/audits/manifest_valid.json" "$tmp_root/audits/manifest_live.json"
  : > "$tmp_root/orx_e.log"
  cat > "$tmp_root/state_e.json" <<'EOF'
{
  "untouchable": ["untouch-001", "untouch-002"],
  "instances": [
    {"sandbox_id": "untouch-001", "gpu": "H100_SXM", "status": "running", "rate": "$1.99/hr"},
    {"sandbox_id": "untouch-002", "gpu": "A100_SXM", "status": "running", "rate": "$1.10/hr"},
    {"sandbox_id": "owned-active-1", "gpu": "H100_SXM", "status": "running", "rate": "$4.00/hr"}
  ]
}
EOF
  PATH="$tmp_root/bin:$PATH" MOCK_ORX_LOG="$tmp_root/orx_e.log" MOCK_ORX_STATE="$tmp_root/state_e.json" \
    ORX_POLL_INTERVAL_SECONDS=0 \
    "$script_path" \
      --org-id "$test_org" \
      --manifest "$tmp_root/audits/manifest_live.json" \
      --local-dir "$tmp_root/raw" \
      --receipt-md "$tmp_root/out_e/ORX_COMPUTE_RECEIPT.md" \
      --receipt-json "$tmp_root/out_e/orx_receipt.json" \
      >"$tmp_root/e.out" 2>"$tmp_root/e.err"
  python3 - "$tmp_root/orx_e.log" "$tmp_root/audits/manifest_live.json" "$tmp_root/out_e/orx_receipt.json" "$tmp_root/out_e/ORX_COMPUTE_RECEIPT.md" <<'PY'
import json, sys
log_path, man_path, jpath, mpath = sys.argv[1:5]
with open(log_path, "r", encoding="utf-8") as fh:
    calls = [line.strip() for line in fh if line.strip()]
deletes = [c for c in calls if c.startswith("instance delete")]
assert deletes == ["instance delete owned-active-1"], f"Unexpected deletes: {deletes}"
with open(man_path, "r", encoding="utf-8") as fh:
    man = json.load(fh)
by_id = {x["sandbox_id"]: x for x in man["owned_instances"]}
assert by_id["owned-active-1"]["status"] == "deleted"
assert by_id["owned-active-1"]["deleted_utc"] and by_id["owned-active-1"]["deleted_utc"].endswith("Z")
with open(jpath, "r", encoding="utf-8") as fh:
    rec = json.load(fh, parse_constant=lambda t: (_ for _ in ()).throw(ValueError(t)))
json.dumps(rec, allow_nan=False)
assert rec["mode"] == "live"
assert rec["overall_status"] == "PASS"
assert rec["teardown_verification"]["polls_used"] == 2
assert rec["teardown_verification"]["verified_zero_owned_active"] is True
assert rec["teardown_verification"]["remaining_owned_ids"] == []
pres = rec["untouchable_guard"]["post_teardown_presence"]
assert pres["untouch-001"] == "present_active"
assert pres["untouch-002"] == "present_active"
with open(mpath, "r", encoding="utf-8") as fh:
    md = fh.read()
assert "untouch-001" in md and "owned-active-1" in md and "VERIFIED_ABSENT" in md
PY
  echo "[self-test] PASS (e): simulated live teardown deleted ONLY owned-active-1, polled 2x, updated manifest"

  # (f) Over-budget check (> $50.00) must exit 4 and still emit receipt with budget_compliant=False.
  cat > "$tmp_root/audits/manifest_over.json" <<EOF
{
  "org_id": "$test_org",
  "budget_warn_usd": 35.0,
  "budget_hard_cap_usd": 50.0,
  "untouchable_preexisting_ids": ["untouch-001"],
  "owned_instances": [
    {
      "sandbox_id": "owned-expensive-1",
      "gpu": "H100_SXM",
      "count": 1,
      "provider": "mock-cloud",
      "hourly_rate_usd": 2.0,
      "created_utc": "$thirty_h_ago",
      "deleted_utc": "$now_iso",
      "status": "deleted",
      "ssh_host": "127.0.0.1",
      "ssh_port": 22,
      "ssh_user": "root"
    }
  ]
}
EOF
  rc=0
  "$script_path" \
    --org-id "$test_org" \
    --manifest "$tmp_root/audits/manifest_over.json" \
    --local-dir "$tmp_root/raw" \
    --dry-run \
    --receipt-md "$tmp_root/out_f/ORX_COMPUTE_RECEIPT.md" \
    --receipt-json "$tmp_root/out_f/orx_receipt.json" \
    >"$tmp_root/f.out" 2>"$tmp_root/f.err" || rc=$?
  if [[ "$rc" -ne 4 ]]; then
    echo "FAIL [f]: expected exit 4 for >$50 cost, got $rc" >&2
    return 1
  fi
  python3 - "$tmp_root/out_f/orx_receipt.json" <<'PY'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    rec = json.load(fh, parse_constant=lambda t: (_ for _ in ()).throw(ValueError(t)))
assert rec["budget"]["budget_compliant"] is False
assert abs(rec["budget"]["total_cost_usd"] - 60.0) < 1e-6
PY
  echo "[self-test] PASS (f): over-budget (> \$50.00) flagged in receipt and exited 4"

  # (g) Path traversal entry in checksum file rejected before delete.
  cp -R "$tmp_root/raw" "$tmp_root/raw_trav"
  printf '0000000000000000000000000000000000000000000000000000000000000000  ../escape.txt\n' > "$tmp_root/raw_trav/SYNC_SHA256SUMS.txt"
  : > "$tmp_root/orx_g.log"
  rc=0
  PATH="$tmp_root/bin:$PATH" MOCK_ORX_LOG="$tmp_root/orx_g.log" MOCK_ORX_STATE="$tmp_root/state_b.json" \
    "$script_path" \
      --org-id "$test_org" \
      --manifest "$tmp_root/audits/manifest_valid.json" \
      --local-dir "$tmp_root/raw_trav" \
      --receipt-md "$tmp_root/out_g/ORX_COMPUTE_RECEIPT.md" \
      --receipt-json "$tmp_root/out_g/orx_receipt.json" \
      >"$tmp_root/g.out" 2>"$tmp_root/g.err" || rc=$?
  if [[ "$rc" -ne 3 ]]; then
    echo "FAIL [g]: expected exit 3 for path traversal checksum line, got $rc" >&2
    return 1
  fi
  if [[ -s "$tmp_root/orx_g.log" ]]; then
    echo "FAIL [g]: orx CLI was called despite invalid checksum path!" >&2
    return 1
  fi
  echo "[self-test] PASS (g): checksum path traversal rejected (exit 3, zero orx calls)"

  # (h) --emergency-skip-checksum:
  #     (h1) MUST STILL reject untouchable ID overlap (exit 2, zero delete calls).
  #     (h2) Allows emergency teardown of owned-only IDs when checksums are corrupt/missing,
  #          and records checksum_skipped_emergency=true in both JSON and Markdown receipts.
  : > "$tmp_root/orx_h1.log"
  printf '{"untouchable":["untouch-001"],"instances":[]}\n' > "$tmp_root/state_h1.json"
  rc=0
  PATH="$tmp_root/bin:$PATH" MOCK_ORX_LOG="$tmp_root/orx_h1.log" MOCK_ORX_STATE="$tmp_root/state_h1.json" \
    "$script_path" \
      --org-id "$test_org" \
      --manifest "$tmp_root/audits/manifest_untouchable.json" \
      --local-dir "$tmp_root/raw_corrupt" \
      --allow-empty-artifacts \
      --emergency-skip-checksum \
      --receipt-md "$tmp_root/out_h1/ORX_COMPUTE_RECEIPT.md" \
      --receipt-json "$tmp_root/out_h1/orx_receipt.json" \
      >"$tmp_root/h1.out" 2>"$tmp_root/h1.err" || rc=$?
  if [[ "$rc" -ne 2 ]]; then
    echo "FAIL [h1]: expected exit 2 for untouchable overlap with --emergency-skip-checksum, got $rc" >&2
    cat "$tmp_root/h1.err" >&2
    return 1
  fi
  if grep -q "delete" "$tmp_root/orx_h1.log"; then
    echo "FAIL [h1]: orx instance delete was called on untouchable ID under --emergency-skip-checksum!" >&2
    return 1
  fi

  cp "$tmp_root/audits/manifest_valid.json" "$tmp_root/audits/manifest_emerg.json"
  : > "$tmp_root/orx_h2.log"
  cat > "$tmp_root/state_h2.json" <<'EOF'
{
  "untouchable": ["untouch-001", "untouch-002"],
  "instances": [
    {"sandbox_id": "untouch-001", "gpu": "H100_SXM", "status": "running", "rate": "$1.99/hr"},
    {"sandbox_id": "untouch-002", "gpu": "A100_SXM", "status": "running", "rate": "$1.10/hr"},
    {"sandbox_id": "owned-active-1", "gpu": "H100_SXM", "status": "running", "rate": "$4.00/hr"}
  ]
}
EOF
  PATH="$tmp_root/bin:$PATH" MOCK_ORX_LOG="$tmp_root/orx_h2.log" MOCK_ORX_STATE="$tmp_root/state_h2.json" \
    ORX_POLL_INTERVAL_SECONDS=0 \
    "$script_path" \
      --org-id "$test_org" \
      --manifest "$tmp_root/audits/manifest_emerg.json" \
      --local-dir "$tmp_root/raw_corrupt" \
      --emergency-skip-checksum \
      --receipt-md "$tmp_root/out_h2/ORX_COMPUTE_RECEIPT.md" \
      --receipt-json "$tmp_root/out_h2/orx_receipt.json" \
      >"$tmp_root/h2.out" 2>"$tmp_root/h2.err"
  python3 - "$tmp_root/orx_h2.log" "$tmp_root/audits/manifest_emerg.json" "$tmp_root/out_h2/orx_receipt.json" "$tmp_root/out_h2/ORX_COMPUTE_RECEIPT.md" <<'PY'
import json, sys
log_path, man_path, jpath, mpath = sys.argv[1:5]
with open(log_path, "r", encoding="utf-8") as fh:
    calls = [line.strip() for line in fh if line.strip()]
deletes = [c for c in calls if c.startswith("instance delete")]
assert deletes == ["instance delete owned-active-1"], f"Unexpected emergency deletes: {deletes}"
with open(man_path, "r", encoding="utf-8") as fh:
    man = json.load(fh)
by_id = {x["sandbox_id"]: x for x in man["owned_instances"]}
assert by_id["owned-active-1"]["status"] == "deleted"
with open(jpath, "r", encoding="utf-8") as fh:
    rec = json.load(fh, parse_constant=lambda t: (_ for _ in ()).throw(ValueError(t)))
json.dumps(rec, allow_nan=False)
assert rec["overall_status"] == "PASS"
assert rec["checksum_skipped_emergency"] is True
assert rec["artifact_verification"]["checksum_skipped_emergency"] is True
assert rec["artifact_verification"]["status"] == "skipped_emergency"
assert rec["artifact_verification"]["verified_file_count"] == 0
assert rec["teardown_verification"]["verified_zero_owned_active"] is True
with open(mpath, "r", encoding="utf-8") as fh:
    md = fh.read()
assert "checksum_skipped_emergency" in md and "true" in md and "EMERGENCY" in md
PY
  echo "[self-test] PASS (h): --emergency-skip-checksum kept untouchable guard (exit 2) & allowed owned-only emergency teardown with receipt flag"

  # (i) --policy-cap-usd override (e.g. 120.0) passes $60.00 manifest with exit 0 & updated cap label.
  cat > "$tmp_root/audits/manifest_120.json" <<EOF
{
  "org_id": "$test_org",
  "budget_warn_usd": 90.0,
  "budget_hard_cap_usd": 120.0,
  "untouchable_preexisting_ids": ["untouch-001"],
  "owned_instances": [
    {
      "sandbox_id": "owned-8x-1",
      "gpu": "H200_NVL",
      "count": 8,
      "provider": "mock-cloud",
      "hourly_rate_usd": 2.0,
      "created_utc": "$thirty_h_ago",
      "deleted_utc": "$now_iso",
      "status": "deleted",
      "ssh_host": "127.0.0.1",
      "ssh_port": 22,
      "ssh_user": "root"
    }
  ]
}
EOF
  "$script_path" \
    --org-id "$test_org" \
    --manifest "$tmp_root/audits/manifest_120.json" \
    --local-dir "$tmp_root/raw" \
    --policy-cap-usd 120.0 \
    --dry-run \
    --receipt-md "$tmp_root/out_i/ORX_COMPUTE_RECEIPT.md" \
    --receipt-json "$tmp_root/out_i/orx_receipt.json" \
    >"$tmp_root/i.out" 2>"$tmp_root/i.err"
  python3 - "$tmp_root/out_i/orx_receipt.json" "$tmp_root/out_i/ORX_COMPUTE_RECEIPT.md" <<'PY'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    rec = json.load(fh, parse_constant=lambda t: (_ for _ in ()).throw(ValueError(t)))
json.dumps(rec, allow_nan=False)
assert rec["overall_status"] == "DRY_RUN_PASS"
assert rec["budget"]["policy_hard_cap_usd"] == 120.0
assert rec["budget"]["budget_compliant"] is True
assert abs(rec["budget"]["total_cost_usd"] - 60.0) < 1e-6
assert abs(rec["budget"]["margin_under_cap_usd"] - 60.0) < 1e-6
assert abs(rec["budget"]["margin_under_50_usd"] - (-10.0)) < 1e-6
with open(sys.argv[2], "r", encoding="utf-8") as fh:
    md = fh.read()
assert "Compliant (`<= $120.00`) | `YES`" in md
assert "Margin Under `$120.00` | `$60.0000`" in md
PY
  echo "[self-test] PASS (i): --policy-cap-usd 120.0 passed \$60.00 run with updated receipt cap labels"

  echo "[self-test] ALL 9 CHECKS PASSED"
}

if [[ "$SELF_TEST" -eq 1 ]]; then
  run_self_test
  exit 0
fi

LOCAL_DIR="$(abs_path "$LOCAL_DIR")"
if [[ "$CHECKSUM_FILE_EXPLICIT" -eq 0 ]]; then
  CHECKSUM_FILE="$LOCAL_DIR/SYNC_SHA256SUMS.txt"
else
  CHECKSUM_FILE="$(abs_path "$CHECKSUM_FILE")"
fi
MANIFEST="$(abs_path "$MANIFEST")"
RECEIPT_MD="$(abs_path "$RECEIPT_MD")"
RECEIPT_JSON="$(abs_path "$RECEIPT_JSON")"

mkdir -p "$(dirname "$RECEIPT_MD")" "$(dirname "$RECEIPT_JSON")"

# ---------------------------------------------------------------------------
# Step 1: Verify local artifact SHA-256 checksums BEFORE any teardown action
# ---------------------------------------------------------------------------
HASH_TOOL=""
HASH_CMD_DISPLAY=""
if command -v shasum >/dev/null 2>&1; then
  HASH_TOOL="shasum"
  HASH_CMD_DISPLAY="shasum -a 256 -c"
elif command -v sha256sum >/dev/null 2>&1; then
  HASH_TOOL="sha256sum"
  HASH_CMD_DISPLAY="sha256sum -c"
elif [[ "$EMERGENCY_SKIP_CHECKSUM" -eq 1 ]]; then
  HASH_TOOL="unavailable"
  HASH_CMD_DISPLAY="skipped (--emergency-skip-checksum)"
else
  echo "ERROR: Neither 'shasum' nor 'sha256sum' is available." >&2
  exit 3
fi

CHECKSUM_STATUS=""
VERIFIED_FILE_COUNT=0
CHECKSUM_CHECKED_UTC="$(python3 -c 'from datetime import datetime, timezone; print(datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"))')"

if [[ "$EMERGENCY_SKIP_CHECKSUM" -eq 1 ]]; then
  CHECKSUM_STATUS="skipped_emergency"
  HASH_CMD_DISPLAY="skipped (--emergency-skip-checksum)"
  echo "[Step 1/5] EMERGENCY WARN: --emergency-skip-checksum active; bypassing SHA-256 verification to prevent budget overrun. Step 2 untouchable-ID guard remains STRICTLY ENFORCED." >&2
elif [[ ! -f "$CHECKSUM_FILE" ]]; then
  if [[ "$ALLOW_EMPTY_ARTIFACTS" -eq 1 ]]; then
    CHECKSUM_STATUS="skipped_missing_allow_empty"
    echo "[Step 1/5] WARN: checksum file missing ($CHECKSUM_FILE); permitted by --allow-empty-artifacts." >&2
  else
    echo "ERROR: Checksum file missing: $CHECKSUM_FILE (aborting teardown before delete; pass --allow-empty-artifacts only for emergency abort before any run produces files)." >&2
    exit 3
  fi
else
  set +e
  ENTRY_COUNT="$(python3 - "$CHECKSUM_FILE" <<'PY'
import posixpath, re, sys
path = sys.argv[1]
line_re = re.compile(r'^[0-9a-fA-F]{64}[ \t]+[* ]?(.+)$')
count = 0
with open(path, "r", encoding="utf-8") as fh:
    for lineno, raw in enumerate(fh, start=1):
        line = raw.rstrip("\r\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = line_re.match(line)
        if not m:
            print(f"ERROR: Malformed checksum line {lineno} in {path}: {line!r}", file=sys.stderr)
            raise SystemExit(3)
        rel = m.group(1)
        if rel.startswith("/") or "\x00" in rel:
            print(f"ERROR: Disallowed absolute/NUL path on line {lineno}: {rel!r}", file=sys.stderr)
            raise SystemExit(3)
        norm = posixpath.normpath(rel)
        if norm == ".." or norm.startswith("../"):
            print(f"ERROR: Path traversal disallowed on line {lineno}: {rel!r}", file=sys.stderr)
            raise SystemExit(3)
        count += 1
print(count)
PY
)"
  PARSE_RC=$?
  set -e
  if [[ "$PARSE_RC" -ne 0 ]]; then
    exit 3
  fi

  if [[ "$ENTRY_COUNT" -eq 0 ]]; then
    if [[ "$ALLOW_EMPTY_ARTIFACTS" -eq 1 ]]; then
      CHECKSUM_STATUS="empty_allow_empty"
      echo "[Step 1/5] WARN: checksum file is empty ($CHECKSUM_FILE); permitted by --allow-empty-artifacts." >&2
    else
      echo "ERROR: Checksum file is empty: $CHECKSUM_FILE (aborting teardown before delete; default requires non-empty verified SYNC_SHA256SUMS.txt)." >&2
      exit 3
    fi
  else
    if [[ ! -d "$LOCAL_DIR" ]]; then
      echo "ERROR: Local artifact directory does not exist: $LOCAL_DIR" >&2
      exit 3
    fi
    echo "[Step 1/5] Verifying $ENTRY_COUNT artifact(s) in $LOCAL_DIR via $HASH_CMD_DISPLAY $CHECKSUM_FILE"
    if [[ "$HASH_TOOL" == "shasum" ]]; then
      if ! (cd "$LOCAL_DIR" && shasum -a 256 -c "$CHECKSUM_FILE"); then
        echo "ERROR: Local artifact SHA-256 verification FAILED! Aborting teardown before delete." >&2
        exit 3
      fi
    else
      if ! (cd "$LOCAL_DIR" && sha256sum -c "$CHECKSUM_FILE"); then
        echo "ERROR: Local artifact SHA-256 verification FAILED! Aborting teardown before delete." >&2
        exit 3
      fi
    fi
    CHECKSUM_STATUS="verified"
    VERIFIED_FILE_COUNT="$ENTRY_COUNT"
    echo "[Step 1/5] PASS: $VERIFIED_FILE_COUNT artifact(s) verified."
  fi
fi

# ---------------------------------------------------------------------------
# Steps 2-5: Untouchable guard, owned-only delete, list verification, receipt
# ---------------------------------------------------------------------------
python3 - \
  "$ORG_ID" \
  "$MANIFEST" \
  "$LOCAL_DIR" \
  "$CHECKSUM_FILE" \
  "$RECEIPT_MD" \
  "$RECEIPT_JSON" \
  "$DRY_RUN" \
  "$ALLOW_EMPTY_ARTIFACTS" \
  "$EMERGENCY_SKIP_CHECKSUM" \
  "$HASH_TOOL" \
  "$HASH_CMD_DISPLAY" \
  "$CHECKSUM_STATUS" \
  "$VERIFIED_FILE_COUNT" \
  "$CHECKSUM_CHECKED_UTC" \
  "$POLICY_HARD_CAP_USD" <<'PY'
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

(
    org_id,
    manifest_path,
    local_dir,
    checksum_file,
    receipt_md_path,
    receipt_json_path,
    dry_run_str,
    allow_empty_str,
    emergency_skip_str,
    hash_tool,
    hash_cmd_display,
    checksum_status,
    verified_file_count_str,
    checksum_checked_utc,
    policy_cap_str,
) = sys.argv[1:16]

dry_run = dry_run_str == "1"
allow_empty_artifacts = allow_empty_str == "1"
checksum_skipped_emergency = emergency_skip_str == "1"
verified_file_count = int(verified_file_count_str)
try:
    policy_hard_cap_usd = float(policy_cap_str)
    if not math.isfinite(policy_hard_cap_usd) or policy_hard_cap_usd <= 0.0:
        raise ValueError("must be finite and > 0")
except ValueError:
    print(f"ERROR: Invalid --policy-cap-usd={policy_cap_str!r} (must be finite float > 0).", file=sys.stderr)
    raise SystemExit(1)
credit_pool_usd = 150.0
max_polls = 6
poll_interval_raw = os.environ.get("ORX_POLL_INTERVAL_SECONDS", "5")
try:
    poll_interval_seconds = float(poll_interval_raw)
    if not math.isfinite(poll_interval_seconds) or poll_interval_seconds < 0:
        raise ValueError("negative or non-finite")
except ValueError:
    print(f"ERROR: Invalid ORX_POLL_INTERVAL_SECONDS={poll_interval_raw!r}", file=sys.stderr)
    raise SystemExit(1)

TERMINAL_STATUSES = {"deleted", "terminated", "destroyed"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_utc(ts: str, field: str, sid: str) -> datetime:
    if not isinstance(ts, str) or not ts.strip():
        raise ValueError(f"Instance {sid!r} missing valid UTC timestamp for {field}")
    s = ts.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        raise ValueError(f"Instance {sid!r} field {field}={ts!r} lacks timezone info")
    return dt.astimezone(timezone.utc)


def atomic_write_text(path: str, content: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_orx_", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def atomic_write_json(path: str, payload: dict) -> None:
    rendered = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    atomic_write_text(path, rendered)


def id_pattern(sid: str) -> re.Pattern:
    return re.compile(r"(?<![A-Za-z0-9_.-])" + re.escape(sid) + r"(?![A-Za-z0-9_.-])")


def classify_id_in_output(sid: str, output: str) -> str:
    pat = id_pattern(sid)
    term_re = re.compile(r"\b(deleted|terminated|destroyed)\b", re.IGNORECASE)
    found_terminal = False
    for line in output.splitlines():
        if pat.search(line):
            if term_re.search(line):
                found_terminal = True
            else:
                return "present_active"
    return "present_terminal" if found_terminal else "absent"


# ---------------------------------------------------------------------------
# Step 2: Parse manifest & strictly guard against untouchable ID overlap
# ---------------------------------------------------------------------------
if not os.path.isfile(manifest_path):
    print(f"ERROR: Manifest file not found: {manifest_path}", file=sys.stderr)
    raise SystemExit(2)

try:
    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
except Exception as exc:
    print(f"ERROR: Failed to parse manifest {manifest_path}: {exc}", file=sys.stderr)
    raise SystemExit(2)

if not isinstance(manifest, dict):
    print("ERROR: Manifest root must be a JSON object.", file=sys.stderr)
    raise SystemExit(2)

manifest_org = manifest.get("org_id")
if manifest_org is not None and str(manifest_org).strip() and str(manifest_org).strip() != org_id:
    print(
        f"ERROR: Manifest org_id ({manifest_org!r}) does not match --org-id ({org_id!r}).",
        file=sys.stderr,
    )
    raise SystemExit(2)

untouchable_raw = manifest.get("untouchable_preexisting_ids", [])
owned_raw = manifest.get("owned_instances", [])
if not isinstance(untouchable_raw, list) or not all(isinstance(x, str) and x.strip() for x in untouchable_raw):
    print("ERROR: Manifest 'untouchable_preexisting_ids' must be a list of non-empty strings.", file=sys.stderr)
    raise SystemExit(2)
if not isinstance(owned_raw, list):
    print("ERROR: Manifest 'owned_instances' must be a list.", file=sys.stderr)
    raise SystemExit(2)

untouchable_ids = [x.strip() for x in untouchable_raw]
untouchable_set = set(untouchable_ids)

try:
    manifest_warn_usd = float(manifest.get("budget_warn_usd", 35.0))
    manifest_hard_cap_usd = float(manifest.get("budget_hard_cap_usd", 50.0))
    if not (math.isfinite(manifest_warn_usd) and math.isfinite(manifest_hard_cap_usd)):
        raise ValueError("non-finite budget threshold")
except Exception as exc:
    print(f"ERROR: Invalid budget thresholds in manifest: {exc}", file=sys.stderr)
    raise SystemExit(2)

seen_owned = set()
overlap_ids = []
for idx, entry in enumerate(owned_raw):
    if not isinstance(entry, dict):
        print(f"ERROR: owned_instances[{idx}] must be an object.", file=sys.stderr)
        raise SystemExit(2)
    sid = entry.get("sandbox_id")
    if not isinstance(sid, str) or not sid.strip():
        print(f"ERROR: owned_instances[{idx}].sandbox_id must be a non-empty string.", file=sys.stderr)
        raise SystemExit(2)
    sid = sid.strip()
    if sid in untouchable_set:
        overlap_ids.append(sid)
    if sid in seen_owned:
        print(f"ERROR: Duplicate sandbox_id {sid!r} in owned_instances.", file=sys.stderr)
        raise SystemExit(2)
    seen_owned.add(sid)

    try:
        rate = float(entry.get("hourly_rate_usd"))
        if not math.isfinite(rate) or rate < 0:
            raise ValueError(f"hourly_rate_usd must be finite and >= 0, got {rate!r}")
        created_dt = parse_utc(entry.get("created_utc"), "created_utc", sid)
        deleted_val = entry.get("deleted_utc")
        if deleted_val is not None and str(deleted_val).strip():
            deleted_dt = parse_utc(str(deleted_val), "deleted_utc", sid)
            if deleted_dt < created_dt:
                raise ValueError(f"deleted_utc ({deleted_val}) precedes created_utc ({entry.get('created_utc')})")
        else:
            status_val = str(entry.get("status", "")).strip().lower()
            if status_val in TERMINAL_STATUSES:
                raise ValueError(f"terminal instance {sid!r} (status={status_val!r}) is missing deleted_utc")
    except Exception as exc:
        print(f"ERROR: Invalid entry owned_instances[{idx}] ({sid}): {exc}", file=sys.stderr)
        raise SystemExit(2)

if overlap_ids:
    print(
        f"ERROR: SAFETY ABORT — owned_instances overlaps untouchable_preexisting_ids: {overlap_ids}",
        file=sys.stderr,
    )
    raise SystemExit(2)

print(
    f"[Step 2/5] PASS: {len(owned_raw)} owned instance(s) verified disjoint from "
    f"{len(untouchable_ids)} untouchable pre-existing ID(s)."
)

# ---------------------------------------------------------------------------
# Step 3: Delete active owned instances (live mode only) & update manifest
# ---------------------------------------------------------------------------
errors = []
delete_results = {}
targeted_for_delete = []

if dry_run:
    print("[Step 3/5] DRY-RUN: skipping live `orx instance delete` calls and manifest mutation.")
else:
    for entry in owned_raw:
        sid = entry["sandbox_id"].strip()
        status_lower = str(entry.get("status", "active")).strip().lower()
        already_deleted = status_lower in TERMINAL_STATUSES and bool(entry.get("deleted_utc"))
        if already_deleted:
            delete_results[sid] = {
                "attempted": False,
                "exit_code": None,
                "output": "already terminated in manifest",
            }
            continue

        # Defense-in-depth check immediately prior to delete.
        if sid in untouchable_set:
            msg = f"CRITICAL GUARD BLOCKED delete of untouchable ID {sid!r}"
            print(f"ERROR: {msg}", file=sys.stderr)
            raise SystemExit(2)

        targeted_for_delete.append(sid)
        print(f"[Step 3/5] Deleting owned instance: orx instance delete {sid}")
        try:
            proc = subprocess.run(
                ["orx", "instance", "delete", sid],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=120,
                check=False,
            )
            rc = proc.returncode
            out = (proc.stdout or "").strip()
        except Exception as exc:
            rc = 1
            out = f"exception invoking orx instance delete: {exc}"

        delete_results[sid] = {"attempted": True, "exit_code": rc, "output": out}
        if rc == 0:
            deleted_ts = utc_now_iso()
            entry["status"] = "deleted"
            entry["deleted_utc"] = deleted_ts
            atomic_write_json(manifest_path, manifest)
            print(f"[Step 3/5] Deleted {sid} at {deleted_ts}")
        else:
            msg = f"orx instance delete {sid} failed (exit {rc}): {out}"
            errors.append(msg)
            print(f"ERROR: {msg}", file=sys.stderr)

# ---------------------------------------------------------------------------
# Step 4: Verify ZERO owned IDs remain active via `orx instance list <org_id>`
# ---------------------------------------------------------------------------
list_cmd_display = f"orx instance list {org_id}"
list_checked_utc = utc_now_iso()
polls_used = 0
list_exit_code = None
raw_list_output = ""
remaining_owned_ids = []
untouchable_presence = {uid: "not_checked_dry_run" for uid in untouchable_ids}
verified_zero_owned_active = False

if dry_run:
    raw_list_output = "[dry-run] skipped live `orx instance list`"
    print("[Step 4/5] DRY-RUN: skipping live `orx instance list`.")
else:
    owned_ids = [entry["sandbox_id"].strip() for entry in owned_raw]
    for attempt in range(1, max_polls + 1):
        polls_used = attempt
        list_checked_utc = utc_now_iso()
        try:
            proc = subprocess.run(
                ["orx", "instance", "list", org_id],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=60,
                check=False,
            )
            list_exit_code = proc.returncode
            raw_list_output = proc.stdout or ""
        except Exception as exc:
            list_exit_code = 1
            raw_list_output = f"exception invoking orx instance list: {exc}"

        if list_exit_code == 0:
            remaining_owned_ids = [
                sid for sid in owned_ids if classify_id_in_output(sid, raw_list_output) == "present_active"
            ]
            untouchable_presence = {
                uid: classify_id_in_output(uid, raw_list_output) for uid in untouchable_ids
            }
            if not remaining_owned_ids:
                verified_zero_owned_active = True
                print(
                    f"[Step 4/5] PASS (poll {attempt}/{max_polls}): ZERO owned sandbox IDs active."
                )
                break
            print(
                f"[Step 4/5] Poll {attempt}/{max_polls}: still active owned IDs: {remaining_owned_ids}"
            )
        else:
            print(
                f"[Step 4/5] Poll {attempt}/{max_polls}: orx instance list exited {list_exit_code}"
            )

        if attempt < max_polls and poll_interval_seconds > 0:
            time.sleep(poll_interval_seconds)

    if list_exit_code != 0:
        errors.append(f"orx instance list {org_id} failed (exit {list_exit_code})")
    elif not verified_zero_owned_active:
        errors.append(
            f"Owned sandbox IDs still active after {max_polls} polls: {remaining_owned_ids}"
        )

# ---------------------------------------------------------------------------
# Step 5: Cost computation & receipt generation (JSON + Markdown)
# ---------------------------------------------------------------------------
generated_utc = utc_now_iso()
receipt_instances = []
total_elapsed_seconds = 0.0
total_cost_usd = 0.0

for entry in owned_raw:
    sid = entry["sandbox_id"].strip()
    created_utc = entry["created_utc"].strip()
    created_dt = parse_utc(created_utc, "created_utc", sid)
    deleted_utc_val = entry.get("deleted_utc")
    deleted_utc = str(deleted_utc_val).strip() if deleted_utc_val else None

    if deleted_utc:
        end_dt = parse_utc(deleted_utc, "deleted_utc", sid)
        cost_end_utc = deleted_utc
    else:
        end_dt = parse_utc(generated_utc, "generated_utc", sid)
        cost_end_utc = generated_utc

    elapsed_seconds = max(0.0, (end_dt - created_dt).total_seconds())
    elapsed_hours = elapsed_seconds / 3600.0
    hourly_rate_usd = float(entry["hourly_rate_usd"])
    cost_usd = elapsed_hours * hourly_rate_usd
    if not (math.isfinite(elapsed_hours) and math.isfinite(cost_usd)):
        raise SystemExit(f"ERROR: Non-finite cost calculation for {sid}")

    total_elapsed_seconds += elapsed_seconds
    total_cost_usd += cost_usd

    del_info = delete_results.get(sid, {"attempted": False, "exit_code": None, "output": ""})
    active_in_final = sid in remaining_owned_ids
    final_status = str(entry.get("status", "unknown")).strip()
    if dry_run and final_status.lower() not in TERMINAL_STATUSES:
        final_status = f"{final_status} (dry-run)"

    receipt_instances.append(
        {
            "sandbox_id": sid,
            "gpu": str(entry.get("gpu", "unknown")),
            "count": entry.get("count", 1),
            "provider": str(entry.get("provider", "unknown")),
            "hourly_rate_usd": round(hourly_rate_usd, 6),
            "created_utc": created_utc,
            "deleted_utc": deleted_utc,
            "cost_end_utc": cost_end_utc,
            "elapsed_seconds": round(elapsed_seconds, 3),
            "elapsed_hours": round(elapsed_hours, 6),
            "cost_usd": round(cost_usd, 6),
            "final_status": final_status,
            "delete_attempted": del_info["attempted"],
            "delete_exit_code": del_info["exit_code"],
            "delete_output": del_info["output"],
            "active_in_final_list": active_in_final,
        }
    )

total_elapsed_hours = total_elapsed_seconds / 3600.0
budget_compliant = total_cost_usd <= policy_hard_cap_usd
within_manifest_cap = total_cost_usd <= manifest_hard_cap_usd
margin_under_cap_usd = policy_hard_cap_usd - total_cost_usd
margin_under_50_usd = 50.0 - total_cost_usd

if not budget_compliant:
    errors.append(
        f"Total compute cost ${total_cost_usd:.4f} exceeds policy hard cap ${policy_hard_cap_usd:.2f}"
    )

if errors:
    overall_status = "FAIL"
elif dry_run:
    overall_status = "DRY_RUN_PASS"
else:
    overall_status = "PASS"

receipt_payload = {
    "schema_version": "1.0",
    "generated_utc": generated_utc,
    "org_id": org_id,
    "mode": "dry-run" if dry_run else "live",
    "overall_status": overall_status,
    "manifest_path": manifest_path,
    "local_dir": local_dir,
    "checksum_file": checksum_file,
    "receipt_md_path": receipt_md_path,
    "receipt_json_path": receipt_json_path,
    "checksum_skipped_emergency": checksum_skipped_emergency,
    "artifact_verification": {
        "status": checksum_status,
        "checksum_skipped_emergency": checksum_skipped_emergency,
        "allow_empty_artifacts": allow_empty_artifacts,
        "hash_tool": hash_tool,
        "command": hash_cmd_display,
        "verified_file_count": verified_file_count,
        "checked_utc": checksum_checked_utc,
    },
    "untouchable_guard": {
        "untouchable_preexisting_ids": untouchable_ids,
        "overlap_detected": False,
        "untouchable_ids_targeted_for_delete": [],
        "post_teardown_presence": untouchable_presence,
    },
    "budget": {
        "policy_hard_cap_usd": policy_hard_cap_usd,
        "manifest_warn_usd": manifest_warn_usd,
        "manifest_hard_cap_usd": manifest_hard_cap_usd,
        "credit_pool_usd": credit_pool_usd,
        "total_elapsed_seconds": round(total_elapsed_seconds, 3),
        "total_elapsed_hours": round(total_elapsed_hours, 6),
        "total_cost_usd": round(total_cost_usd, 6),
        "budget_compliant": budget_compliant,
        "within_manifest_cap": within_manifest_cap,
        "margin_under_cap_usd": round(margin_under_cap_usd, 6),
        "margin_under_50_usd": round(margin_under_50_usd, 6),
    },
    "instances": receipt_instances,
    "teardown_verification": {
        "performed": not dry_run,
        "targeted_for_delete": targeted_for_delete,
        "polls_used": polls_used,
        "max_polls": max_polls,
        "poll_interval_seconds": poll_interval_seconds,
        "list_command": list_cmd_display,
        "list_exit_code": list_exit_code,
        "list_checked_utc": list_checked_utc,
        "remaining_owned_ids": remaining_owned_ids,
        "verified_zero_owned_active": verified_zero_owned_active,
        "raw_list_output": raw_list_output,
    },
    "errors": errors,
}

atomic_write_json(receipt_json_path, receipt_payload)


def md_cell(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


md_lines = [
    "# ORX Compute Teardown & Cost Receipt",
    "",
    f"- **Overall Status**: `{overall_status}`",
    f"- **Mode**: `{'dry-run' if dry_run else 'live'}`",
    f"- **Org ID**: `{org_id}`",
    f"- **Generated (UTC)**: `{generated_utc}`",
    f"- **Manifest**: `{manifest_path}`",
    f"- **JSON Receipt**: `{receipt_json_path}`",
    "",
]

if checksum_skipped_emergency:
    md_lines.extend(
        [
            "> **[EMERGENCY]** Checksum verification was bypassed via `--emergency-skip-checksum` "
            "(`\"checksum_skipped_emergency\": true`). Step 2 untouchable-ID guard remained strictly enforced.",
            "",
        ]
    )

md_lines.extend(
    [
        "## 1. Local Artifact SHA-256 Verification",
        "",
        f"- **Status**: `{checksum_status}`",
        f"- **Verified File Count**: `{verified_file_count}`",
        f"- **Local Directory**: `{local_dir}`",
        f"- **Checksum File**: `{checksum_file}`",
        f"- **Hash Command**: `{hash_cmd_display}`",
        f"- **Checked (UTC)**: `{checksum_checked_utc}`",
        f"- **Allow Empty Artifacts**: `{str(allow_empty_artifacts).lower()}`",
        f"- **Emergency Skip Checksum (`checksum_skipped_emergency`)**: `{str(checksum_skipped_emergency).lower()}`",
        "",
        "## 2. Owned Instances & Cost Breakdown",
        "",
        "Hourly rate reflects the full instance price (USD/hr, already accounting for GPU count).",
        "",
        "| Sandbox ID | GPU | Count | Provider | Rate ($/hr, inst) | Created (UTC) | Deleted / End (UTC) | Elapsed (h) | Cost ($) | Final Status |",
        "| --- | --- | ---: | --- | ---: | --- | --- | ---: | ---: | --- |",
    ]
)

if receipt_instances:
    for item in receipt_instances:
        end_label = item["deleted_utc"] if item["deleted_utc"] else f"{item['cost_end_utc']} (est.)"
        md_lines.append(
            f"| `{md_cell(item['sandbox_id'])}` "
            f"| `{md_cell(item['gpu'])}` "
            f"| {md_cell(item['count'])} "
            f"| `{md_cell(item['provider'])}` "
            f"| {item['hourly_rate_usd']:.4f} "
            f"| `{item['created_utc']}` "
            f"| `{end_label}` "
            f"| {item['elapsed_hours']:.4f} "
            f"| {item['cost_usd']:.4f} "
            f"| `{md_cell(item['final_status'])}` |"
        )
else:
    md_lines.append("| *(none)* | - | 0 | - | 0.0000 | - | - | 0.0000 | 0.0000 | - |")

md_lines.extend(
    [
        f"| **TOTAL** | - | - | - | - | - | - | **{total_elapsed_hours:.4f}** | **{total_cost_usd:.4f}** | - |",
        "",
        "## 3. Budget Compliance",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Total Elapsed Hours | `{total_elapsed_hours:.4f} h` |",
        f"| Total Compute Cost | `${total_cost_usd:.4f}` |",
        f"| Policy Hard Cap | `${policy_hard_cap_usd:.2f}` |",
        f"| Compliant (`<= ${policy_hard_cap_usd:.2f}`) | `{'YES' if budget_compliant else 'NO'}` |",
        f"| Margin Under `${policy_hard_cap_usd:.2f}` | `${margin_under_cap_usd:.4f}` |",
        f"| Manifest Warn Threshold | `${manifest_warn_usd:.2f}` |",
        f"| Manifest Hard Cap | `${manifest_hard_cap_usd:.2f}` (`{'PASS' if within_manifest_cap else 'EXCEEDED'}`) |",
        f"| Credit Pool Context | `${credit_pool_usd:.2f}` |",
        "",
        "## 4. Untouchable Pre-Existing IDs Guard",
        "",
        "- **Overlap Detected**: `false`",
        "- **Untouchable IDs Targeted For Delete**: `[]`",
        "",
        "| Pre-Existing Untouchable ID | Targeted For Delete | Post-Teardown List Status |",
        "| --- | --- | --- |",
    ]
)

if untouchable_ids:
    for uid in untouchable_ids:
        md_lines.append(f"| `{md_cell(uid)}` | `NO` | `{untouchable_presence.get(uid, 'unknown')}` |")
else:
    md_lines.append("| *(none)* | `NO` | - |")

verif_badge = (
    "DRY_RUN_SKIPPED"
    if dry_run
    else ("VERIFIED_ABSENT" if verified_zero_owned_active else "FAILED_OR_ACTIVE_REMAINING")
)
md_lines.extend(
    [
        "",
        "## 5. Live `orx instance list` Verification Evidence",
        "",
        f"- **Verification Status**: `{verif_badge}`",
        f"- **Command**: `{list_cmd_display}`",
        f"- **Polls Used**: `{polls_used} / {max_polls}` (interval: `{poll_interval_seconds:g}s`)",
        f"- **Checked (UTC)**: `{list_checked_utc}`",
        f"- **Exit Code**: `{list_exit_code}`",
        f"- **Remaining Active Owned IDs**: `{remaining_owned_ids}`",
        "",
        "```text",
        raw_list_output.rstrip("\n") if raw_list_output.strip() else "(empty output)",
        "```",
    ]
)

if errors:
    md_lines.extend(["", "## 6. Errors", ""])
    for err in errors:
        md_lines.append(f"- {err}")

atomic_write_text(receipt_md_path, "\n".join(md_lines) + "\n")

print(
    f"[Step 5/5] Receipt written: status={overall_status} "
    f"total_cost=${total_cost_usd:.4f} (cap=${policy_hard_cap_usd:.2f}, compliant={budget_compliant}) "
    f"json={receipt_json_path} md={receipt_md_path}"
)

if not budget_compliant and len(errors) == 1:
    raise SystemExit(4)
if errors:
    raise SystemExit(1)
raise SystemExit(0)
PY
