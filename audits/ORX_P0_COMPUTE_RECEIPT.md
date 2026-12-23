# ORX Compute Teardown & Cost Receipt

- **Overall Status**: `PASS`
- **Mode**: `live`
- **Org ID**: `01a19e77-33f5-7a11-9ae9-984cff718ca5`
- **Generated (UTC)**: `2026-12-22T10:11:03Z`
- **Manifest**: `/Users/gavin/Desktop/deducing/audits/orx_active_instances.json`
- **JSON Receipt**: `/Users/gavin/Desktop/deducing/audits/orx_p0_receipt.json`

## 1. Local Artifact SHA-256 Verification

- **Status**: `verified`
- **Verified File Count**: `22`
- **Local Directory**: `/Users/gavin/Desktop/deducing/experiments/raw`
- **Checksum File**: `/Users/gavin/Desktop/deducing/experiments/raw/SYNC_SHA256SUMS.txt`
- **Hash Command**: `shasum -a 256 -c`
- **Checked (UTC)**: `2026-12-22T10:10:57Z`
- **Allow Empty Artifacts**: `false`
- **Emergency Skip Checksum (`checksum_skipped_emergency`)**: `false`

## 2. Owned Instances & Cost Breakdown

Hourly rate reflects the full instance price (USD/hr, already accounting for GPU count).

| Sandbox ID | GPU | Count | Provider | Rate ($/hr, inst) | Created (UTC) | Deleted / End (UTC) | Elapsed (h) | Cost ($) | Final Status |
| --- | --- | ---: | --- | ---: | --- | --- | ---: | ---: | --- |
| `01a29c7d-c5ea-7b57-aa34-45803364c98d` | `H100_SXM` | 2 | `vast` | 3.2578 | `2026-12-22T06:43:35Z` | `2026-12-22T10:10:58Z` | 3.4564 | 11.2602 | `deleted` |
| **TOTAL** | - | - | - | - | - | - | **3.4564** | **11.2602** | - |

## 3. Budget Compliance

| Metric | Value |
| --- | --- |
| Total Elapsed Hours | `3.4564 h` |
| Total Compute Cost | `$11.2602` |
| Policy Hard Cap | `$50.00` |
| Compliant (`<= $50.00`) | `YES` |
| Margin Under `$50.00` | `$38.7398` |
| Manifest Warn Threshold | `$35.00` |
| Manifest Hard Cap | `$48.00` (`PASS`) |
| Credit Pool Context | `$150.00` |

## 4. Untouchable Pre-Existing IDs Guard

- **Overlap Detected**: `false`
- **Untouchable IDs Targeted For Delete**: `[]`

| Pre-Existing Untouchable ID | Targeted For Delete | Post-Teardown List Status |
| --- | --- | --- |
| *(none)* | `NO` | - |

## 5. Live `orx instance list` Verification Evidence

- **Verification Status**: `VERIFIED_ABSENT`
- **Command**: `orx instance list 01a19e77-33f5-7a11-9ae9-984cff718ca5`
- **Polls Used**: `2 / 6` (interval: `5s`)
- **Checked (UTC)**: `2026-12-22T10:11:03Z`
- **Exit Code**: `0`
- **Remaining Active Owned IDs**: `[]`

```text
No instances in org 01a19e77-33f5-7a11-9ae9-984cff718ca5.
```
