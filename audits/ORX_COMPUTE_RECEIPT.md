# ORX Compute Teardown & Cost Receipt

- **Overall Status**: `PASS`
- **Mode**: `live`
- **Org ID**: `01a19e77-33f5-7a11-9ae9-984cff718ca5`
- **Generated (UTC)**: `2026-12-22T14:57:06Z`
- **Manifest**: `/Users/gavin/Desktop/deducing/audits/orx_active_instances.json`
- **JSON Receipt**: `/Users/gavin/Desktop/deducing/audits/orx_receipt.json`

## 1. Local Artifact SHA-256 Verification

- **Status**: `verified`
- **Verified File Count**: `147`
- **Local Directory**: `/Users/gavin/Desktop/deducing/experiments/raw`
- **Checksum File**: `/Users/gavin/Desktop/deducing/experiments/raw/SYNC_SHA256SUMS.txt`
- **Hash Command**: `shasum -a 256 -c`
- **Checked (UTC)**: `2026-12-22T14:57:05Z`
- **Allow Empty Artifacts**: `false`
- **Emergency Skip Checksum (`checksum_skipped_emergency`)**: `false`

## 2. Owned Instances & Cost Breakdown

Hourly rate reflects the full instance price (USD/hr, already accounting for GPU count).

| Sandbox ID | GPU | Count | Provider | Rate ($/hr, inst) | Created (UTC) | Deleted / End (UTC) | Elapsed (h) | Cost ($) | Final Status |
| --- | --- | ---: | --- | ---: | --- | --- | ---: | ---: | --- |
| `01a29c7d-c5ea-7b57-aa34-45803364c98d` | `H100_SXM` | 2 | `vast` | 3.2578 | `2026-12-22T06:43:35Z` | `2026-12-22T10:10:58Z` | 3.4564 | 11.2602 | `deleted` |
| `01a29d3c-2607-793c-b2eb-8df2f65b4a31` | `H100_SXM` | 4 | `vast` | 7.0050 | `2026-12-22T10:11:33Z` | `2026-12-22T10:24:14Z` | 0.2114 | 1.4808 | `deleted` |
| `01a29d43-9df2-7232-af3f-82785bf844f3` | `H200_NVL` | 8 | `vast` | 29.0341 | `2026-12-22T10:19:42Z` | `2026-12-22T14:56:43Z` | 4.6169 | 134.0488 | `deleted` |
| **TOTAL** | - | - | - | - | - | - | **8.2847** | **146.7898** | - |

## 3. Budget Compliance

| Metric | Value |
| --- | --- |
| Total Elapsed Hours | `8.2847 h` |
| Total Compute Cost | `$146.7898` |
| Policy Hard Cap | `$150.00` |
| Compliant (`<= $150.00`) | `YES` |
| Margin Under `$150.00` | `$3.2102` |
| Manifest Warn Threshold | `$142.00` |
| Manifest Hard Cap | `$146.50` (`EXCEEDED`) |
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
- **Polls Used**: `1 / 6` (interval: `5s`)
- **Checked (UTC)**: `2026-12-22T14:57:06Z`
- **Exit Code**: `0`
- **Remaining Active Owned IDs**: `[]`

```text
No instances in org 01a19e77-33f5-7a11-9ae9-984cff718ca5.
```

<!-- WAVE2_SECTION_START -->
---

# Wave-2 Compute Session: Full 256³ OOD & 100 τ₀ Evaluation

- **Wave-2 Status**: `PASS`
- **Mode**: `live`
- **Org ID**: `01a19e77-33f5-7a11-9ae9-984cff718ca5`
- **Updated (UTC)**: `2026-12-23T00:17:29.450424Z`
- **Wave-2 Manifest**: `/Users/gavin/Desktop/deducing/audits/orx_wave2_instances.json`
- **Wave-2 Telemetry**: `/Users/gavin/Desktop/deducing/audits/orx_wave2_telemetry.json`
- **Wave-2 Checksum File**: `/Users/gavin/Desktop/deducing/experiments/raw/OOD256_WAVE2_SHA256SUMS.txt`
- **Wave-1 `SYNC_SHA256SUMS.txt` SHA-256**: `d78dd0c1ddf276747b32c61476d213622ae4d31ee75ef2d1f3984633d310c7cd` (untouched)

## W2.1. Local Wave-2 Artifact SHA-256 Verification

- **Status**: `verified`
- **Verified File Count**: `43`
- **Checksum File**: `/Users/gavin/Desktop/deducing/experiments/raw/OOD256_WAVE2_SHA256SUMS.txt`
- **Hash Command**: `shasum -a 256 -c`
- **Checked (UTC)**: `2026-12-23T00:17:29.144618Z`
- **Emergency Skip Checksum (`checksum_skipped_emergency`)**: `false`

## W2.2. Wave-2 Owned Instances & Cost Breakdown

Hourly rate reflects the full instance price (USD/hr, GPU + disk).

| Sandbox ID | GPU | Count | Provider | Rate ($/hr, inst) | Created (UTC) | Deleted / End (UTC) | Elapsed (h) | Cost ($) | Final Status |
| --- | --- | ---: | --- | ---: | --- | --- | ---: | ---: | --- |
| `01a29fc0-6d44-7e7c-bed1-8920c718b10b` | `H100_SXM` | 4 | `vast` | 7.0400 | `2026-12-22T21:55:10Z` | `2026-12-22T22:31:28Z` | 0.6050 | 4.2592 | `deleted` |
| `01a29fdf-9631-7546-bc9e-5c013d2fcaab` | `H200_NVL` | 8 | `vast` | 28.9434 | `2026-12-22T22:29:18Z` | `2026-12-23T00:15:46.048117Z` | 1.7745 | 51.3588 | `deleted` |
| `01a29fdf-efba-7397-bfc4-074d04e005fd` | `H200_NVL` | 8 | `vast` | 34.0706 | `2026-12-22T22:29:41Z` | `2026-12-22T23:45:36.608811Z` | 1.2654 | 43.1145 | `deleted` |
| **WAVE-2 TOTAL** | - | - | - | - | - | - | **3.6449** | **98.7326** | - |

## W2.3. Wave-2 Budget Compliance

| Metric | Value |
| --- | --- |
| Wave-2 Elapsed Hours | `3.6449 h` |
| Wave-2 Compute Cost | `$98.7326` |
| Wave-2 Warn Threshold | `$150.00` |
| Wave-2 Hard Cap | `$200.00` |
| Wave-2 Emergency Cap | `$250.00` |
| Compliant (`<= hard cap`) | `YES` |
| Margin Under Wave-2 Hard Cap | `$101.2674` |

## W2.4. Watchdog Termination & Untouchable IDs Guard

- **Wave-2 Watchdog PIDs Terminated**: `[]`
- **Untouchable Overlap Detected**: `false`
- **Wave-1 Instance Overlap Detected**: `false`

## W2.5. Live `orx instance list` Verification Evidence (Wave-2 Teardown)

- **Verification Status**: `VERIFIED_ABSENT`
- **Command**: `orx --no-telemetry instance list 01a19e77-33f5-7a11-9ae9-984cff718ca5`
- **Polls Used**: `1 / 6` (interval: `5.0s`)
- **Checked (UTC)**: `2026-12-23T00:17:29.450338Z`
- **Exit Code**: `0`
- **Remaining Active Org Instance IDs**: `[]`

```text
No instances in org 01a19e77-33f5-7a11-9ae9-984cff718ca5.
```

## W2.6. Cumulative Wave-1 + Wave-2 Compute Summary

| Session | Instances | Elapsed (h) | Cost ($) | Remaining Active |
| --- | ---: | ---: | ---: | ---: |
| Wave-1 (`2x H100`, `4x H100`, `8x H200`) | 3 | 8.2847 | 146.7898 | 0 |
| Wave-2 (OOD256 & 100 τ₀) | 3 | 3.6449 | 98.7326 | 0 |
| **COMBINED TOTAL** | **6** | **11.9296** | **245.5224** | **0** |
<!-- WAVE2_SECTION_END -->
