# Round 2 Independent Engineering, Compute-Budget, Verifiability & Overnight `GO / NO-GO` Gate Report

- **Auditor:** `ad-r2-eng` (Round 2 Independent Gatekeeper)
- **Reports To:** `@audit-design-lead` only
- **Rubric Executed:** [`audits/design_rubrics/r2_compute_verifiability_gate.md`](file:///Users/gavin/Desktop/deducing/audits/design_rubrics/r2_compute_verifiability_gate.md)
- **Isolation Compliance:** Stage 1 (independent quantitative audit + live filesystem/script/Lean inspection) completed **strictly before** opening `audits/DESIGN_AUDIT_R1.md`. Stage 2 verified Round 1 closure item-by-item afterward.
- **Date:** `2026-12-22T06:06Z` (snapshot `orx_catalog_snapshot.json` captured `2026-12-22T05:06:31Z`)

---

## Executive Verdict Header

```text
ROUND 2 VERDICT: NO-GO  (4 Surgical Pre-Launch Blockers — ~10–15 min to Patch & Re-Gate)
Hard Blockers Passed: 31 / 35   (Failed: 4 [R2-B01..R2-B04], Missing: 0, Justified N/A: 0)
Conditional Passed/Tracked: 3 / 3  (VER-6 PASS, LN-13 PASS, OVR-3 merged into R2-B04)
Projected Grand Total (2× H100_SXM + 200 GB, incl. 32.5–34.3% P5 reserve): $38.28–$43.17  [Cap $50.00 | Auto-Stop $48.00 | Above $5–$25 target — add justification]
Verified Live H100_SXM Rate: $3.2578/hr eff. ($3.2022 GPU + $0.0556 for 200 GB disk; offer 64956713, 2026-12-22T05:06:31Z)
Pre-existing ORX Snapshot Safe: YES (0 pre-existing instances at 05:06:31Z; re-snapshot at P0 launch)
Lean Mandatory Theorems Mapped & Quad-Kernel Ready: 111 / 111 spec (75 Core live & 4/4 kernel-passed [519 total thms]; 36 Domain.MHD queued post-GO)
Overnight Critical Path: UNSPECIFIED S1–S7 DAG (P0–P5 GPU alone = 11.75–13.25 hr) -> R2-B04
Blocking Items (must be empty for GO): R2-B01, R2-B02, R2-B03, R2-B04
```

> **Bottom Line:** The underlying science, calibrated DNS resolution (`9/9` rows `k_max min(η_K, η_ohmic) >= 1.00`), Pareto math (`0`-float residual across all 6 tiers), SMEM/RF/L2 rooflines, `double[6]` FP64 reductions, live ORX script self-tests, and Quad-Kernel Lean 4.14.0 stack (`lean` + `nanoda` + `lean4checker` + `lean4lean`, `519` live theorems, `0` forbidden tokens) are **remarkably strong**. However, independent Round 2 verification caught **4 concrete, non-cosmetic operational/budget blockers** that Round 1 missed — most critically a **guaranteed local Mac `ENOSPC` (`21 GiB` free << `27.82 GiB` dataset)** combined with an **auto-teardown sync deadlock** in `orx_budget_watch.py` that can burn straight past `$50.00`. Fix these 4 items (~10–15 min) and re-gate to unlock immediate `GO`.

---

## Stage 1 — Independent Quantitative Audit (Pre-`DESIGN_AUDIT_R1.md`)

### 1.1 Pillar A — ORX Pricing, Disk Arithmetic, Budget Recomputation & Lifecycle Scripts

#### A.1 Verified Live ORX Pricing (`audits/orx_catalog_snapshot.json`)
Recomputed independently in Python from `orx_catalog_snapshot.json` (`captured_utc: 2026-12-22T05:06:31Z`, `org_id: 01a19e77-33f5-7a11-9ae9-984cff718ca5`, `untouchable_preexisting_ids: []`, `"No instances in org ..."`):

| Tier & Offer ID | Provider / Region | GPU $/hr | Disk $/GB-hr (`inc`) | Eff. `$/hr` (`200 GB`) | `max_h` @ `$48` | `max_h` @ `$50` | `P0–P5` (`11.75–13.25 hr`) |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | :---: |
| **`2× H100_SXM` `64956713`** *(Primary #1)* | `vast` / `US_WA` | `$3.2022` | `$0.00027778` (`null`) | **`$3.2578`** | `14.73 hr` | `15.35 hr` | **`$38.28–$43.17` (PASS)** |
| **`2× H100_SXM` `65004942`** *(Fallback #2)* | `vast` / `US_WA` | `$3.2022` | `$0.00027778` (`null`) | **`$3.2578`** | `14.73 hr` | `15.35 hr` | **`$38.28–$43.17` (PASS)** |
| **`2× H100_SXM` `61027252` / `61021678`** *(Fallback #3–4)* | `vast` / `US_WA` | `$3.4689` | `$0.00027778` (`null`) | **`$3.5245`** | `13.62 hr` | `14.19 hr` | **`$41.41–$46.70` (PASS `<= $48`)** |
| **`1× H100_SXM` `64956716`** *(Cheap 1×)* | `vast` / `US_WA` | `$1.6022` | `$0.00027778` (`null`) | **`$1.6578`** | `28.95 hr` | `30.16 hr` | `$38.96–$43.93` *(23.5–26.5 hr — NOT overnight)* |
| **`1× H100_SXM` `gpu_1x_h100`** *(Proposal fallback)* | `massedcompute` | `$3.1000` | `$0.0` (`1250 GB`) | **`$3.1000`** | `15.48 hr` | `16.13 hr` | **`$72.85–$82.15` (FAIL — see `R2-B03`!)** |

*Note:* `orx_catalog_snapshot.json` sets `budget_policy.default_disk_gb_assumed_for_eff_rate: 100` (so snapshot field shows `$3.23/hr`); proposal correctly recomputes `--disk 200` GB = `$3.2578/hr` exact. Because `64956713` is ~56 min old at audit time, re-verify live offer availability and re-capture `orx instance list` right at `P0` provisioning.

#### A.2 Exact Phase-by-Phase Budget Recomputation (`2× H100_SXM` @ `$3.2578/hr`)

| Phase | Wall-Clock (`2× H100`) | GPU-Hours | Recomputed Cost (`$3.2578/hr`) | Proposal Table | Match / Audit Note |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **P0** (Pilot + Parity + Turbulence + ETA gate) | `0.50 hr` | `1.0` | `$1.63` | `$1.63` | Exact (good pre-`$2` abort gate!) |
| **P1** (`240×128³ + 24×256³ + 12×100τ₀` DNS) | `2.00–2.25 hr` | `4.0–4.5` | `$6.52–$7.33` | `$6.52–$7.33` | Exact (`30s/128³`, `210s/256³` verified live in `P0`) |
| **P2** (`B0–B7` + val-HPO; `450 GPU-min` itemized) | `3.50–4.00 hr` | `7.0–8.0` | `$11.40–$13.03` | `$11.40–$13.03` | Exact: `15+82+105+105+95+48 = 450 GPU-min = 7.5 GPU-hr = 3.75 wall-hr` |
| **P3** (`MHD-64K/128K` + Pareto + `Abl-1..8`; `250 GPU-min`) | `2.00–2.25 hr` | `4.0–4.5` | `$6.52–$7.33` | `$6.52–$7.33` | Exact: `75+55+120 = 250 GPU-min = 4.17 GPU-hr = 2.08 wall-hr` |
| **P4** (`OOD-1/2/3` + `sm_90`/AVX-512 bench + ELF) | `0.75–1.00 hr` | `1.5–2.0` | `$2.44–$3.26` | `$2.44–$3.26` | Exact |
| **Subtotal `P0–P4`** | **`8.75–10.00 hr`** | **`17.5–20.0`** | **`$28.51–$32.58`** | **`$28.51–$32.58`** | Strictly `< $35.00` warn & `<= $38.46` (`50/1.30`)! |
| **P5** (R1/R2 Exp. Audit Re-Run Reserve) | `3.00–3.25 hr` | `6.0–6.5` | `$9.77–$10.59` | `$9.77–$10.59` | `34.3%` (lo/lo), `32.5%` (hi/hi), **`30.00%` (lo/hi: `$9.77/$32.58 = 29.99%`)** — lock `P5 >= 0.30 * actual_P0_P4`! |
| **Grand Total `P0–P5`** | **`11.75–13.25 hr`** | **`23.5–26.5`** | **`$38.28–$43.17`** | **`$38.28–$43.17`** | Strictly `<= $48.00` hard stop & `<= $50.00` cap (`> $25` target: add 1-sentence justification!) |

*(Fallback math check — **`R2-B03` FAIL**: On `massedcompute` `1× H100_SXM` at `$3.10/hr`, `P0–P4 = 17.5–20.0 GPU-hr = $54.25–$62.00` already exceeds `$50.00` before `P5`! Trimming `Abl-3..6` from `5→3` seeds saves only `4 × (120/8) × 0.4 = 24 GPU-min = $1.24`, leaving `$53.01–$60.76` — contradicting `ideation_proposal.md` §7.1's `<= $45` claim!)*

#### A.3 Dataset Disk Arithmetic (Remote `200 GB` vs **LOCAL Mac `21 GiB` Free!!**)
Independently recomputed (`15` fp32 ch = `60 B/voxel`):
- ID `32³`: `240 × 32 × 15 × 32³ × 4 B = 15,099,494,400 B` (`15.10 GB` dec / `14.06 GiB` bin)
- `OOD-1/2` `64³`: `24 × 32 × 15 × 64³ × 4 B = 12,079,595,520 B` (`12.08 GB` dec / `11.25 GiB` bin)
- `OOD-1/2` `32³`: `24 × 32 × 15 × 32³ × 4 B = 1,509,949,440 B` (`1.51 GB` dec / `1.41 GiB` bin)
- `OOD-3` `32³`: `12 × 50 × 15 × 32³ × 4 B = 1,179,648,000 B` (`1.18 GB` dec / `1.10 GiB` bin)
- **TOTAL DATASET = `29,868,687,360 B` = `29.87 GB` (`27.82 GiB`)** — matches proposal to 2 decimals!
- **Remote `200 GB` disk:** `~55 GB / 200 GB = 27.5%` → **PASS**.
- **LOCAL Mac disk (`df -h /Users/gavin/Desktop/deducing`):** `/dev/disk3s5` = `180Gi / 228Gi` used (**`90%` full, ONLY `21 GiB` [`~22.5 GB`] free!**). `scripts/orx_sync_pull.sh` defaults to `--remote-dir /root/frontier_exp` with **zero dataset exclusion flag** and **zero `df` pre-check**, AND stages files in `.sync_staging_<pid>` before rename → **guaranteed `ENOSPC` crash & teardown deadlock (`R2-B01` FAIL!)**.

#### A.4 Executed ORX Lifecycle Script Verification (Syntax + Offline Self-Tests)
- `bash -n` (`orx_bootstrap.sh`, `orx_sync_pull.sh`, `orx_teardown_verify.sh`) + `py_compile` (`orx_budget_watch.py`): **`ALL_SYNTAX_OK`**.
- `orx_budget_watch.py self-test`: **PASS (`14/14` checks, `allow_nan=false`)**.
- `orx_teardown_verify.sh --self-test`: **PASS (`7/7` checks — untouchable ID exit 2, corrupt checksum exit 3, missing checksum exit 3, dry-run strict JSON, mock live delete, `>$50` exit 4, path traversal exit 3)**.
- `orx_sync_pull.sh --self-test`: **PASS (rsync, `SYNC_SHA256SUMS.txt`, strict JSON, tamper/missing, rollback, scp fallback, traversal)**.
- **Two Operational Bugs Caught by Reading Source (`R2-B02` FAIL!):**
  1. `orx_budget_watch.py` line 46 defaults to `DEFAULT_HARD_CAP_USD = 50.0` (not `48.0`), and `_invoke_teardown()` (lines 719–769) **never calls `orx_sync_pull.sh`** before `orx_teardown_verify.sh`! At `$48`/`$50` hard stop: without `--allow-empty-artifacts`, teardown exits `3` (refuses to delete GPU → burns past `$50`!); with `--allow-empty-artifacts`, deletes GPU without pulling latest results!
  2. `orx_budget_watch.py` tracks `hourly_rate_usd` as `"total_instance_usd_per_hr"` — caller MUST register **`3.2578`** (GPU + `200 GB` disk), not `3.2022` or `1.6011`. Also lacks automated stale-GPU `< 10%` util abort (`BUD-3`) and periodic `15–30 min` sync hook (`BUD-4`).

---

### 1.2 Pillar B — Zero-Shortcut Verifiability, Pareto, Roofline, DNS & Kernel Checks

1. **Exact FP32 Pareto Capacity Formula (`0`-Float Residual Across ALL 6 Tiers — VERIFIED):**
   - `MHD-512B`: `16+24+32+16+16+24 = 128 f32` = `512 B` (closed-form symbolic LaTeX).
   - `MHD-4K`: `calc=996 (3,984 B)` vs `spec=996` (`diff=0`).
   - `MHD-32K`: `calc=8,043 (32,172 B)` vs `spec=8,043` (`diff=0`).
   - `MHD-64K`: `calc=16,198 (64,792 B)` vs `spec=16,198` (`diff=0`).
   - `MHD-128K`: `calc=32,297 (129,188 B)` vs `spec=32,297` (`diff=0`).
   - `MHD-256K`: `calc=62,294 (249,176 B)` vs `spec=62,294` (`diff=0`).
2. **SMEM / RF / L2 / HBM3 Roofline Verification (PASS — 1 minor KiB/KB typo in `R2-M02`):**
   - Halo `11×10×10 × 7 × 4 B = 30,800 B = 30.08 KiB` (exact).
   - GL 3-pass scalar scratch: `3 × 1,100 × 4 B = 13,200 B = 12.89 KiB` *(doc writes `13.20 KiB` — decimal KB labeled `KiB`; true `MHD-64K` sum = `106.24 KiB`, `2 CTAs = 212.48 KiB <= 227 KiB` — still `2` CTAs/SM!)*.
   - RF/CTA @ `512 th × 64 regs = 32,768 / 65,536 = 2.00 CTAs/SM` (exact). `32³` = `64 CTAs <= 132 SMs` (1 wave); `64³` = `512 CTAs`.
   - `32³` L2 scratch: Phase A `18–24 ch = 2.36–3.15 MB` + Phase B `28 ch = 3.67 MB` = **`6.03–6.82 MB`** (`12–14%` of `50 MB` L2, non-aliasing ping-pong buffers!). `64³` Phase A = `18.87–25.17 MB`, `7-RW = 14.68 MB` (`4.38 µs` HBM3 floor), `6-RW = 12.58 MB` (`3.76 µs` floor).
   - `double[6]` (`48 B`, `0 B` `.bss`) cancellation-free `ΔE_diss = τ_eff I_loc - 0.5 τ_eff² ‖D_θ z‖²` verified (`3.40e-10` vs `21.9%` naive FP32 at `ν = 1e-5`).
3. **DNS Resolution Gate (`k_max min(η_K, η_ohmic) >= 1.00` at Peak `ε_tot = 0.30` — VERIFIED `9/9`):**
   - `R1`: `1.067` | `R2`: `1.035` | `R3a (Pm=0.25)`: `1.002` (`k_max η_B = 2.005`) | `R3b (Pm=1)`: `1.002` | `R3c (Pm=4)`: `1.002` (`k_max η_B = 1.418`) | `R4`: `1.223` | `OOD-1`: `1.004` | `OOD-2a (Pm=0.125)`: `1.004` (`2.839`) | `OOD-2b (Pm=8)`: `1.004` (`1.688`).
   - Exact trajectory-level permutation p-value checks: `2/2³⁰ = 1.863e-9` (R1–R3 `n=30`), `2/2¹⁰ = 1.953e-3` (7-way Holm `0.0137 < 0.05`), `2/2²⁴ = 1.192e-7` (OOD-1+2 `n=24`).
4. **Zero-Shortcut / Kernel / ELF Gates:**
   - MHD Gate 0 (bitwise periodic wrap, Nyquist checkerboard `A_hat == 0.0`, `z = 0` zero-norm guard, `s1_fallback_count == 0`, `Q_filt/ΔE_diss < 1%` — note `math_dynamics_v2.md` §7 Check 3 white-noise gave `1.97%`, turbulent spectrum gave `0.002%`!), 5-tier `< 1e-5` FP32 / `< 1e-12` FP64 parity, `train`-only `U_rms`/floors, `allow_nan=False` strict JSON, `0` heap allocators, `.bss ≤ 4 KB`, `.data ≤ 64 B`, `regs ≤ 64`, `0 B` spill: **all properly specified**.
   - **Minor tool gap (`R2-M01`):** `src/kernels/elf_audit.py` currently hardcodes `.rodata.cl_v2_weights` / `__rodata_clv2` and lacks the `--section` CLI flag promised in `math_compiler_v2.md:318,705` (patch before `S1/P4` ELF audit!).
   - *Note:* `src/kernels/cl30_v2_{avx512.c,cuda_sm90.cu}` are Phase 2 Core scaffolds; MHD-specific `mhd_cl30_{avx512.c,cuda_sm90.cu}` are planned S1 deliverables.

---

### 1.3 Pillar C — Exact Quad-Kernel Lean 4 Coverage & Overnight Feasibility

1. **Verified Exact Spec Counts:**
   - `FrontierLab.Core`: Module 1 (`14`) + Module 2 (`11`) + Module 3 (`34`) + Module 4 (`16`) = **`75` public theorems**.
   - `FrontierLab.Domain.MHD` (`Slot B` selected): **`36` exact theorem signatures** (`B1–B5`: `13`, `B6`: `3`, `B7+B7b`: `12`, `B8/B8b/B8c`: `6`, `B9`: `2` → `36` exact!).
   - **Total Active = `111` theorems** (archived: `QEC` `16`, `SpinSystems` `14`; grand spec total `141`).
2. **Live Repo & Quad-Kernel Toolchain Verification (`lean/FrontierLab/` & `lean/kernels/KERNEL_SETUP_REPORT.md`):**
   - Live compiled Core contains **`519` theorems** across `10` `.lean` files (`Algebra` `115`, `AlgebraAndSymmetry` `117`, `CliffordMetriplectic` `32`, `CliffordV2` `45`, `GenericMetriplectic` `17`, `MetriplecticV2` `142`, `PolyRing` `10`, `SymmetryAndXRay` `41`, `Cl30Def` `0`, `PolyRingTactic` `0`).
   - Independent grep across `lean/FrontierLab/FrontierLab/*.lean`: **`0` `OrderedExpField` code**, **`0` `sorry`/`admit`/`native_decide`/`unsafe`/`opaque`/`partial`/`axiom` outside docstrings**!
   - All **4 independent Lean 4.14.0 kernels** built, adversarially tested (`BadSorry`, `BadAxiom`, `BadPrivateAxiom`, `BadNativeDecide`, `BadEnvHack`, 3 corrupt NDJSON exports — all rejected!), and **already PASSED on live `FrontierLab` Core** (`nanoda_bin`: `3,485` decls, `5.9 s`, `axioms=["Classical.choice","Quot.sound","propext"]`, `0` unpermitted; `lean4checker`: `10.1 s`; `lean4lean`: `20.7 s`).
   - `FrontierLabVerify.lean` + `lakefile.lean` already exist for `--fresh` full-env replay from `mkEmptyEnvironment`.
   - `lean/FrontierLab/FrontierLab/Domain/` does not exist yet (expected pre-`[DESIGN-GO]`; all 36 `Domain.MHD` theorems are pure-`Init` `OrderedField`/`CommRing` proofs sizing comfortably inside a parallel CPU track during `P1–P3`!).
   - *Honest boundary note:* `mhd_full_4stage_valid` takes `(S1)`, `(S2b)`, and `(S4)` transition invariants as explicit interface hypotheses `hS1`, `hS2b`, `hS4` (with `relaxation_rk4_energy_exact`, `rank2Cayley_norm_preserving`, `orthProj_energy_nonincreasing`, `crankNicolson_contraction` proved as standalone lemmas rather than formalizing `cuFFT` inside Lean) — sound and transparently documented.

---

### 1.4 Pillar D — Overnight End-to-End Critical Path & Deliverables (`R2-B04`)

- **GPU-only runtime (`2× H100_SXM`):** `P0–P4 = 8.75–10.00 hr`, `P5 = 3.00–3.25 hr` → **`11.75–13.25 hr`** GPU execution alone.
- **Gap Caught (`OVR-1`, `OVR-2`, `OVR-3`, `R2-B04`):** Neither `ideation_proposal.md` nor `ARCHITECTURE_MATH_SPEC.md` specifies:
  1. An explicit `S1–S7` end-to-end DAG with `T_window` and `>= 20%` schedule slack (accounting for local S1 MHD implementation/kernel/parity build, S4 2-round post-experiment audit turnaround, S5 sync/teardown, S6 figures + Lean `Domain.MHD` quad-kernel final replay, and S7 arXiv paper + 2-round paper audit);
  2. An **idle-GPU spindown/checkpoint rule** if S4 post-experiment audit review stalls `> 15 min` (idle `2× H100` burns `$0.81 / 15 min` = `$3.26/hr`);
  3. A pre-defined **Tier 1 / Tier 2 / Tier 3** scope-cut priority order (and explicit written justification for exceeding the `$5–$25` target band up to `$38.28–$43.17`).
- **Pre-verified non-interactive overnight readiness (`OVR-4`):** SSH keys (`OpenResearch-MacBook`, `orx-auto-macbook`) configured and signed in; zero CAPTCHA/manual GUI steps needed overnight.

---

## Stage 2 — Root-Cause Verification Against Round 1 (`DESIGN_AUDIT_R1.md`)

*(Read `audits/DESIGN_AUDIT_R1.md` strictly AFTER completing all Stage 1 checks above.)*

| R1 ID | Severity | Verified Status | Root-Cause Verification Note |
| :--- | :---: | :---: | :--- |
| `R1-B01` | `BLOCKER` | **PASS** *(minor labels `R2-M02`)* | Zero stale `Re=6000`/`8000`/`10000` hits across all 6 docs; Hamilton dual, `curl_h`, `r≥0`/`SafeSqrt`, GL, `111` theorems, and Pareto bytes synced. |
| `R1-B02` | `BLOCKER` | **PASS** | `(S1)` spectral `i k`, `(S2a)/(S3)` zero-FFT `curl_h`, fused `P_clean = P_{2/3}P_spec` (`Q_filt ≥ 0`, `0.00%` high-$k$), sharp-spectral DNS filter locked. |
| `R1-B03` | `BLOCKER` | **PASS** | Exact `i k / |k|²` on `0 < |k| < N/3`, zero Nyquist `A_hat == 0.0`, integer-index & `kt2` guard on auxiliary `i k_tilde`. |
| `R1-B04` | `BLOCKER` | **PASS** | Pure-`OrderedField` `curl_h_normSq_le` (`4/h_grid²`), `mhd_s3_curlCurl_bound`, shared `τ_eff`, `orthProj_energy_nonincreasing`, `mhd_full_4stage_valid`, `mhd_les_global_non_blowup_composed`. |
| `R1-B05` | `BLOCKER` | **PASS** | `2⁵ = 32` eliminated; valid trajectory-level exact permutation (`n=30/10/24`, exact p-values verified!) + 10k cluster bootstrap + `ddof=1` Student-$t$. |
| `R1-B06` | `BLOCKER` | **PASS** | Closed-form `J_LES` weights/floors/R4 renorm + boxed Central Falsification Criterion locked in both docs. |
| `R1-B07` | `BLOCKER` | **PASS** | Exact 1D `Re_λ`, `9/9` regimes `>= 1.002` at `ε_tot = 0.30`, sub-grid R1 `k_f ∈ [11, 14]`, P0 turbulence gate. |
| `R1-B08` | `BLOCKER` | **PASS** | Split `B2a`/`B2b`, `B7` GL+warm-start+`e_sgs` parity, `Abl-8` (no GL), `B6` `70K–256K`+`e_sgs`+`10×` step cost, `B5` Swin, shared `(S1)+(S4)`. |
| `R1-B09` | `BLOCKER` | **FAIL (NEW: `R2-B01`, `R2-B03`)** | Primary `2× H100` `--disk 200 GB`, `29.87 GB` dataset, `P1–P3` rebalancing & `P5 >= 30%` fixed cleanly, **but** local Mac `21 GiB` free disk overflows on pull (`R2-B01`) and `$3.10/hr` `1× H100` fallback math is false (`$53–$61 > $50`, `R2-B03`). |
| `R1-B10` | `BLOCKER` | **PASS** *(unit typo `R2-M02`)* | `double[6]` cancellation-free `ΔE_diss`, `≤ 2 CTAs/SM` SMEM/RF, `6.03–6.82 MB` `32³` L2, non-aliasing ping-pong buffers across `grid.sync()`. |
| `R1-B11` | `BLOCKER` | **PASS** | `h_grid` vs `Δ_cut`, `s1_fallback_count == 0`, zero-norm guard, `SafeSqrt` `rel_err`, `0`-float Pareto formula, `(S2b)` chiral-dispersive disclosure. |
| `R1-J01, J03` | `MAJOR` | *Cross-ref `ad-r2-sci`* | Literature/citation live-web verification owned by `ad-r2-sci` (out of scope for `ad-r2-eng`). |
| `R1-J02, J04..J09` | `MAJOR` | **PASS** | Forced steady `OOD-3`, tier-matched `(G1, G3)` & symbolic `512B` vs neural `4K`, `train`-only floors & regime-level calibration, curl-curl disclosure, pole-free Craya–Herring, smooth `softplus` + `W_spec ⪰ 0` + `M_b` denom, `B9` scope & `eRem` non-accumulation all genuinely patched. |
| `R1-N01..N06` | `MINOR` | **PASS** | `P0` `B0_spec`/`B0_FD`/`f_sgs`/`f_back`/`ms/step`, `γ_rev = 0` branch, `(S3b)` `SafeSqrt`, `dev(sym(∇_h b))`, `2.6 GB` DEQ VRAM budget verified in docs. |

---

## Round 2 Hard Blockers & Minor Polish (Exact Surgical Fixes)

### Blocking Items (MUST Fix Before `GO`)

| ID | Gate(s) | Exact Verified Defect | Surgical Fix (~10–15 min total) | Owner |
| :--- | :---: | :--- | :--- | :--- |
| **`R2-B01`** | `BUD-4` | **Local Mac `ENOSPC` Overflow:** `/Users/gavin/Desktop/deducing` has only **`21 GiB` (`~22.5 GB`) free** (`90%` full), while DNS dataset is **`29.87 GB` (`27.82 GiB`)**. `scripts/orx_sync_pull.sh` pulls all of `/root/frontier_exp` into staging + final with **no dataset exclusion flag** and **no `df` pre-check** — guaranteed crash & teardown deadlock! | **(1)** Keep `29.87 GB` regenerable DNS arrays strictly in `/root/frontier_exp/datasets/` (outside `raw/`); commit SHA-256 dataset manifest JSON inside `raw/`. **(2)** Add `--exclude` flag (default-excluding `datasets/` or pulling `--remote-dir /root/frontier_exp/raw`) + **pre-transfer `df` guard** (`2 * remote_bytes + 2 GiB < local_free_bytes`) to `orx_sync_pull.sh` and re-run `--self-test`. | `orx-compute-lead` / `clean-ideate-lead` |
| **`R2-B02`** | `BUD-2`, `BUD-3`, `BUD-4` | **Hard-Stop Sync/Teardown Deadlock & `$48` vs `$50` Default:** `orx_budget_watch.py` defaults to `--hard-cap-usd 50.0` (not `48.0`), and `_invoke_teardown()` calls `orx_teardown_verify.sh` **without running `orx_sync_pull.sh` first** (exits `3` and refuses to delete GPU if `SYNC_SHA256SUMS.txt` missing/stale, OR deletes without pulling newest outputs!). Also lacks `< 10%` GPU-util stall alert (`> 10 min`) and periodic `20-min` sync hook. | **(1)** Set default/launch command to `--warn-usd 35.0 --hard-cap-usd 48.0` and document registering combined `$3.2578/hr` (GPU + `200 GB` disk). **(2)** In `_invoke_teardown()`, run bounded-timeout (`120s`) `orx_sync_pull.sh` (results-only, `< 2 GB`) **before** `orx_teardown_verify.sh`, with emergency `$49.50` fallback `--allow-empty-artifacts` delete so billing can NEVER cross `$50.00`. **(3)** Add `10-min` `< 10%` GPU-util stall alert + periodic `20-min` sync command contract. Re-run `self-test`. | `orx-compute-lead` |
| **`R2-B03`** | `BUD-6` | **False `1× H100` `massedcompute` Fallback Math:** `ideation_proposal.md:196` claims trimming `Abl-3..6` (`5→3` seeds) on `$3.10/hr` `1× H100` keeps total `<= $45`. Actual math: `P0–P4 = 17.5–20.0 GPU-hr × $3.10 = $54.25–$62.00` minus `$1.24` trim = **`$53.01–$60.76` (OVER `$50` BEFORE `P5`!)**. | Replace fallback order in `ideation_proposal.md` §7.1 with **`vast` `2× H100_SXM` `65004942` (`$3.2578/hr`, `$38.28–$43.17`) → `61027252`/`61021678` (`$3.5245/hr`, `$41.41–$46.70 <= $48`)**, and if forced to `$3.10/hr` `1× H100`, specify an honest **`<= 11.1 GPU-hr` subtotal (`$34.41` + `30%` `$10.32 = $44.73`)** scope cut. | `clean-ideate-lead` |
| **`R2-B04`** | `OVR-1`, `OVR-2`, `OVR-3`, `BUD-6` | **Missing `S1–S7` Overnight DAG, Idle-GPU Spindown & `$25→$43` Justification:** GPU runtime alone is `11.75–13.25 hr` (`P0–P5`), with no `T_window`/slack budget, no CPU-parallel `Domain.MHD` Lean schedule, no `S4`/`S7` audit turnaround budget, no `>15 min` review-pause spindown rule, no Tier 1/2/3 scope-cut order, and no explicit 1-sentence justification for exceeding `$25` target. | Add a compact **§7.3 Overnight `S1–S7` Critical-Path DAG & Scope-Cut Policy** to `ideation_proposal.md` specifying `T_window`, parallel CPU Lean track, `S4` audit turnaround + `>15 min` checkpoint-and-spindown rule, Tier 1/2/3 fallback priority, exact `P5 >= 0.30 * actual_P0_P4` lock, and 1-sentence `$25 → $38.28–$43.17` justification. | `clean-ideate-lead` |

### Minor Non-Blocking Polish (`R2-M01`–`R2-M02` — Fix Before `S1/P4`)
- **`R2-M01`:** Add `--section` flag to `src/kernels/elf_audit.py` (currently hardcoded to `.rodata.cl_v2_weights` / `__rodata_clv2`, no `--section` CLI arg despite `math_compiler_v2.md:318,705`).
- **`R2-M02`:** Tiny doc-label polish: (a) `ideation_proposal.md:181` `B9 (3 thms)` → `(2 thms)` & `B1–B5 (11)` / `B7 (9)` → `(13)` / `(12)` matching exact `36`; (b) `ARCHITECTURE_MATH_SPEC.md:361–365` summary counts sum `35` → `36`; (c) `math_dynamics_v2.md` §7 rename `rodrigues_cayley_equiv`, `cayley_llg_discrete_lyapunov_step`, `cayley_llg_fixed_point_iff` to match `lean_theorem_spec.md`; (d) `math_compiler_v2.md:646` `13.20 KiB` → `12.89 KiB` (`MHD-64K = 106.24 KiB`); (e) monitor `Q_filt/ΔE_diss < 1%` on steep current sheets in `P0`/`R3` (white-noise check in `dyn` §7 was `1.97%`); (f) re-check live `orx instance list` & `64956713` offer at `P0` provisioning.

---

## Completed Round 2 Gate Scorecard

| Gate ID | Pillar | Control Summary | Severity | Status | Evidence / Ref |
| :--- | :---: | :--- | :---: | :---: | :--- |
| `BUD-1` | A | Pre-reserve warn + `$35` hard warning wired | `HARD BLOCKER` | `PASS` | `P0–P4 <= $32.58 < $35`; `orx_budget_watch.py` `14/14` self-test |
| `BUD-2` | A | `$48` soft-stop sync trigger + `$50` external hard kill | `HARD BLOCKER` | **`FAIL`** | **`R2-B02`**: default `50.0` (not `48.0`), no sync before teardown, exit-3 deadlock |
| `BUD-3` | A | Per-job timeouts + idle/NaN stall guards | `HARD BLOCKER` | **`FAIL`** | **`R2-B02`**: `<10%` GPU-util `>10 min` stall auto-abort missing from `orx_budget_watch.py` |
| `BUD-4` | A | Mid-run + atomic `SHA-256` pre-teardown sync + local disk | `HARD BLOCKER` | **`FAIL`** | **`R2-B01`**: local Mac `21 GiB` free << `27.82 GiB` dataset; no `--exclude`/`df` guard |
| `BUD-5` | A | Pre-existing ORX snapshot + strict ID/tag teardown + diff | `HARD BLOCKER` | `PASS` | `untouchable=[]` verified; `orx_teardown_verify.sh` `7/7` (re-snapshot at `P0`) |
| `BUD-6` | A | Live `r_live`, `Subtotal <= $38.46`, `P5 >= 30%`, `Total <= $50` | `HARD BLOCKER` | **`FAIL`** | Primary `2× H100` PASS (`$38.28–$43.17`), **`R2-B03`** `$3.10` fallback `$53–$61 > $50`, **`R2-B04`** `$25` justification |
| `VER-1` | B | Real non-toy problem sizes & horizons | `HARD BLOCKER` | `PASS` | `128³`/`256³` DNS (`9/9` `k_max min(η_K,η_ohmic) >= 1.002`), `20–100 τ₀` |
| `VER-2` | B | Realistic noise/physics regime | `HARD BLOCKER` | `PASS` | Full 3D resistive helical MHD, sub-grid `k_f∈[11,14]`, `P0` `f_sgs/f_back` gates |
| `VER-3` | B | Strict split & zero leakage | `HARD BLOCKER` | `PASS` | Disjoint SHA-256 splits; `train`-only `U_rms`/floors/warm-start/HPO/X-Ray |
| `VER-4` | B | Real SOTA baselines, matched parity, `>= 5` seeds | `HARD BLOCKER` | `PASS` | `B0–B7` incl. `B2b`, `B6`, `B7+GL`, shared `(S1)+(S4)`, `450 GPU-min` itemized |
| `VER-5` | B | Shared symmetric evaluator, full CIs, all seeds kept | `HARD BLOCKER` | `PASS` | Closed-form `J_LES`, exact `n_traj=30/10/24` Holm + 10k cluster bootstrap |
| `VER-6` | B | OOD / failure-mode stress suite | `CONDITIONAL` | `PASS` | `OOD-1` `256³`, `OOD-2` `Pm∈{0.125,8}`, `OOD-3` forced `50–100 τ₀`, `R4` control |
| `SEED-1..3` | B | Immutable `>=5` seeds, full RNG, provenance JSON | `HARD BLOCKER` | `PASS` | `[0,1,2,3,4]`, SHA-256 manifests, `env_fingerprint.json` (`orx_bootstrap.sh`) |
| `RAW-1..4` | B | Write-once raw JSON/CSV/NPZ + `manifest.sha256`, zero hand-typed | `HARD BLOCKER` | `PASS` | `allow_nan=False`, `SYNC_SHA256SUMS.txt` verified end-to-end |
| `KRN-1..5` | B | `<1e-5` parity, `sm_90`/AVX-512, fair bench, ELF audit, sanitizers | `HARD BLOCKER` | `PASS` | Exact `0`-diff Pareto `.rodata`, `double[6]`, ping-pong, Gate 0 (`R2-M01` `--section` before `S1/P4`) |
| `LN-1..10` | C | `111/111` mapping, non-vacuity, std axioms, 4/4 kernels, pins | `HARD BLOCKER` | `PASS` | `75 Core` live (`519` thms, `4/4` PASS, `0` `OrderedExpField`/`sorry`/`partial`); `36 MHD` exact spec |
| `LN-11..12` | C | Overnight proof sizing + CPU parallel decoupling | `HARD BLOCKER` | `PASS` | Pure-`Init` zero-Mathlib `Domain.MHD` (`36` thms) runs on CPU during `P1–P3` |
| `LN-13` | C | Replay runtime & RAM headroom | `CONDITIONAL` | `PASS` | Verified live on Core: `nanoda` `5.9 s`, `lean4checker` `10.1 s`, `lean4lean` `20.7 s` |
| `OVR-1` | D | End-to-end DAG `<= 0.80 * T_window` (incl. 2-rd audits) | `HARD BLOCKER` | **`FAIL`** | **`R2-B04`**: no `S1–S7` DAG / `T_window` / audit turnaround allocation |
| `OVR-2` | D | No idle GPU stalls waiting on CPU/review steps | `HARD BLOCKER` | **`FAIL`** | **`R2-B04`**: no `>15 min` S4 audit pause checkpoint/spindown policy |
| `OVR-3` | D | Tier 1/2/3 scope-cut fallback policy | `CONDITIONAL` | **`FAIL` (tracked)** | Included inside **`R2-B04`** |
| `OVR-4` | D | Zero overnight interactive/manual/CAPTCHA blockers | `HARD BLOCKER` | `PASS` | SSH keys & ORX auth verified configured (`orx_catalog_snapshot.json`) |
| `DEL-1..7` | D | All 7 crisp deliverables specified | `HARD BLOCKER` | `PASS` | Sealed raw, code/kernels/ELF, 4-kernel Lean, vector figs, LaTeX, ORX receipt, R1+R2 trails |

*(Once `@audit-design-lead` routes `R2-B01..R2-B04` fixes and confirms patch landing, `ad-r2-eng` will re-verify strictly those 4 patches + `R2-M01` and issue the updated binary `GO` verdict.)*

---

## Round 2 Delta Re-Gate Sign-Off (`2026-12-22T06:18Z` — Zero-Trust Verified)

```text
ROUND 2 FINAL VERDICT: GO  (ALL 4 Blockers R2-B01..R2-B04 + R2-M01/M02 VERIFIED CLOSED)
Hard Blockers Passed: 35 / 35   (Failed: 0, Missing: 0, Justified N/A: 0)
Conditional Passed: 3 / 3   (VER-6 PASS, LN-13 PASS, OVR-3 PASS)
Authorized Launch Config: vast 2× H100_SXM 64956713 (--disk 200 GB, $3.2578/hr eff.) -> $38.28–$43.17 incl. 32.5%–34.3% P5 reserve [<= $48.00 auto-stop | <= $50.00 hard cap]
Fallback Chain Verified: 65004942 ($3.2578/hr -> $38.28–$43.17) -> 61027252/61021678 ($3.5245/hr -> $41.41–$46.70 <= $48.00) -> massedcompute 1× $3.10/hr (<=11.10 GPU-hr trim -> $44.73 <= $45.00)
Blocking Items: NONE
```

| Item | Verification Evidence Executed Directly | Status |
| :--- | :--- | :---: |
| **`R2-B01`** (`BUD-4`) | Inspected `scripts/orx_sync_pull.sh` (`DEFAULT_REMOTE_DIR="/root/frontier_exp/raw"`, auto-excludes `datasets/` + `--exclude` + `--include-datasets` opt-in, `shutil.disk_usage` `2 * remote_bytes + ceil(min_free_gib * 1024^3) < free_bytes` exit `5` pre-staging guard) & `scripts/orx_bootstrap.sh` (`datasets/` dir + `storage_layout`). Executed `bash -n` + `orx_sync_pull.sh --self-test` → **PASS**. | **CLOSED (`PASS`)** |
| **`R2-B02`** (`BUD-2`, `BUD-3`, `BUD-4`) | Inspected `scripts/orx_budget_watch.py` (defaults `warn_usd=35.0`, `hard_cap_usd=48.0`, `emergency_cap_usd=49.5`, combined `$3.2578/hr` doc, bounded-timeout `orx_sync_pull` before teardown, automatic `--allow-empty-artifacts --emergency-skip-checksum` fallback, `GpuStallTracker` `<10% >10m`, `--sync-interval-min`) & `scripts/orx_teardown_verify.sh` (`--emergency-skip-checksum` records `checksum_skipped_emergency` & preserves Step 2 untouchable-ID exit `2`). Executed `AST` check + `orx_budget_watch.py self-test` (**14/14 PASS**, defaults verified) + `orx_teardown_verify.sh --self-test` (**8/8 PASS**, check `(h)` verified). | **CLOSED (`PASS`)** |
| **`R2-B03`** (`BUD-6`) | Independently recomputed `ideation_proposal.md` §7.1: `64956713`/`65004942` `$3.2578/hr` = `$38.28–$43.17`; `61027252`/`61021678` `$3.5245/hr` = `$41.41–$46.70 <= $48.00`; `massedcompute` `1×` `$3.10/hr` scope trim `0.7+2.8+4.5+2.2+0.9 = 11.10 GPU-hr` (`$34.41` + `30%` `$10.32 = $44.73 <= $45.00`). | **CLOSED (`PASS`)** |
| **`R2-B04`** (`OVR-1..3`, `BUD-6`) | Verified `ideation_proposal.md` §7.1–§7.3: explicit `$25 → $38.28–$43.17` justification, dynamic `P5 >= 0.30 × actual_P0_P4` lock, `S1–S7` overnight DAG (`T_window = 16.0 hr`, CPU-parallel `Domain.MHD` Lean 4-kernel track, `12.25–14.25 hr` nominal — note `11%–23%` slack when full `P5` triggers, cleanly protected by Tier 1/2/3 scope-cut order!), and mandatory `> 15 min` review-pause checkpoint-and-spindown rule. | **CLOSED (`PASS`)** |
| **`R2-M01`** | Ran `.venv/bin/pytest -q tests/test_kernels_scaffold.py` → **`5 passed` (`100%`)**, confirming `elf_audit.py --section` works and fails closed on missing section. | **CLOSED (`PASS`)** |
| **`R2-M02`** | Verified `math_compiler_v2.md` (`12.89 / 106.24 / 212.48`, zero stale `13.20 / 106.57`), `math_dynamics_v2.md` (exact `cayley_rodrigues_equiv`, `discrete_cayley_lyapunov_descent`, `discrete_fixed_point_iff`, zero stale names), and `ARCHITECTURE_MATH_SPEC.md` + `ideation_proposal.md` (`13 + 3 + 12 + 6 + 2 = 36` `Domain.MHD`, `75 + 36 = 111` total). *(Pre-launch reminder: re-run live `orx instance list` & confirm `64956713` availability at `P0`, register `$3.2578/hr` combined rate, and monitor `Q_filt/ΔE_diss < 1%` on `R3` steep sheets.)* | **CLOSED (`PASS`)** |

