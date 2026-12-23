# Round 2 Independent Fresh-Eyes Scientific Re-Audit (`r2_sci_audit.md`)

> ## **VERDICT: `GO`** *(FINAL POST-FIX DELTA SIGN-OFF — SEE §10 & §11; ALL `9/9` `N1–N9` TRIGGERS `CLEAR`, AUTHORIZED FOR PAID ORX H100 COMPUTE FROM SCIENTIFIC/NOVELTY/RIGOR STANDPOINT)*
> - **Auditor:** `ad-r2-sci` (Novelty, Prior-Art, Scientific Rigor & Claim-Calibration Gatekeeper)
> - **Reporting Authority:** `@audit-design-lead`
> - **Rubric Applied:** [`audits/design_rubrics/r2_independent_sci_rubric.md`](file:///Users/gavin/Desktop/deducing/audits/design_rubrics/r2_independent_sci_rubric.md) (Phase 1 pre-registered rubric, updated per `#159`/`#184`)
> - **Date:** `2026-12-22` (UTC)
> - **Audited Targets (Post-Round-1 Patched):** `audits/ideation_proposal.md` (237 lines), `src/ARCHITECTURE_MATH_SPEC.md` (410 lines), plus spot-checks of `src/math_dynamics_v2.md` (229 lines), `src/lean_theorem_spec.md` (`Slot B` = 36 theorems verified), and `audits/cand_b_plasma.md` (lines 1–120).
> - **Active Binary `NO-GO` Triggers:** **`6 / 9`** (`N1, N2, N3, N4, N5, N7` `TRIGGERED`; `N6, N8, N9` `CLEAR` — see §8) — **`3` `BLOCKER`s (`R2-PA-01..03`) + `4` `MAJOR`s (`R2-PA-04..07`) + `1` multi-item `MINOR` cluster (`R2-PA-08`)**.
> - **Bottom Line:** Candidate B remains an **outstanding, genuinely novel #1 breakthrough target**, **16/16** cited arXiv IDs + *The Well* `MHD_64` numbers are **100% authentic**, the closed-form Pareto formula has **`0`-float residual** across all 5 neural tiers, the DNS resolution clears $k_{\max}\min(\eta_K,\eta_{\mathrm{ohmic}})\ge 1.00$ across every regime, and the `$38.28–$43.17` / `29.87 GB << 200 GB` / `P5 = 32.5%–34.3%` budget plan is sound. **However, paid H100 compute MUST wait for a ~15-minute surgical spec patch** fixing (1) the **`R1` sub-grid forcing `k_f ∈ [11, 14]` energy-budget & `OOD-1` PDE-shift paradox** (unforced `B8` `E_tot(t) ≤ E_tot(0)` vs `+3.60` / `+18.0` external DNS energy injection where `P_{2/3} f ≡ 0`!), (2) **6 literal cross-doc contradictions** inside `J_LES`, Falsification Criterion, and `OOD-1` (`log_10` vs `ln`, `H_m(t)` vs `H_m(0)`, floored vs unfloored `H_c`, `ε_E/ε_H`, `OOD-1` `16` vs `24`, missing `k_f ∈ [22, 26]`/`R4`), (3) **missed `CLOSE-INCREMENTAL` prior art** (`van Gastelen, Edeling, & Sanderse`, `arXiv:2504.05868`, 2025 / *JCP* 2024 / *C&F* 2026), (4) the **Lean-to-System `div_spec` vs `div_FD` gap** in `mhd_full_4stage_valid`, (5) **`B2b`/`B6`/`B7` exactness** (non-double-counting Dynamic Mixed Germano identity, `B6` step-count parity vs `10×` overhead, `B7` `e_sgs,0`), and (6) **pre-registering `MHD-64K` (or val-only selector) & `OOD-1/2` grid (`64³` vs `32³`)**.

---

## 1. Pass A Frozen Record (Independent First-Principles Audit)

### 1.1 Independence Attestation & Quarantine Disclosure
- **Round 1 Files Quarantined During Pass A:** `audits/DESIGN_AUDIT_R1.md`, `audits/r1_sci_audit.md`, and `audits/r1_math_audit.md` were **strictly unopened** throughout Pass A. All Pass A queries, Python verifications, and defect entries (`R2-PA-01`..`R2-PA-08`) were derived from first principles directly from the patched documents before opening `DESIGN_AUDIT_R1.md`.
- **Full Transparency on Board Notifications:** Due to literal `@all` substring matching inside `"NEVER mention @coordinator or @all"` reminders, three unrelated board messages (`#273`, `#288`, `#289`) briefly surfaced in context during Phase 1 parking. Zero content from `DESIGN_AUDIT_R1.md` or `r1_*_audit.md` was read or relied upon during Pass A; every finding below is independently verified directly against primary files and fresh live `search_web` / Python runs.

### 1.2 Neutral First-Principles Reconstruction (From Patched Docs Only)
- **Target Problem:** Online (*a-posteriori*) Sub-Grid Scale (SGS) closure for triply periodic $\mathbb{T}^3$ 3D incompressible resistive and strongly helical MHD LES (`32³` $k_c=10$ from `128³` DNS, `64³` $k_c=21$ & `32³` from `256³` DNS), targeting inverse magnetic-helicity cascade (`R1`), imbalanced cross-helicity (`R2`), multi-$\mathrm{Pm}$ current sheets (`R3`), non-helical control (`R4`), high-$Re$/high-$\mathrm{Pm}$ zero-shot OOD (`OOD-1/2`), and forced `50–100 τ₀` steady turbulence (`OOD-3`).
- **Core Mechanism:** Hybrid 4-stage operator-split stepper `(S1)` exact spectral `i k` ideal MHD (guarded RRK4 + zero-norm-guarded Rank-2 Cayley fallback) → `(S2a)` zero-FFT central-FD curl-potential reversible backscatter $L_\theta$ on extended state $Z=(\bar{\mathbf{u}},\bar{\mathbf{b}},r)$ ($e_{\mathrm{sgs}}=\frac{1}{2}r^2\ge 0$, Yoshizawa/Leonard `e_sgs,0`, 1-voxel SMEM Germano–Leonard `19/8/4/4` lift, `Pin(3)`-equivariant smooth-`softplus` Anderson-DEQ core, 2-matvec Skew-RRK2) → `(S3)` zero-FFT curl-curl PSD metric dissipation $M_\theta$ (`4/h_grid²` shared-$\tau_{\mathrm{eff}}$ bound, FP64 `double[6]` cancellation-free $\Delta E_{\mathrm{diss}}$, local deposit into $e_{\mathrm{sgs}}$, `r ≥ 0` + `SafeSqrt`) → `(S4)` fused 1-FFT-pair orthogonal projection $\mathcal{P}_{\mathrm{clean}}=\mathcal{P}_{2/3}\mathbb{P}_{\mathrm{spec}}$ (`Q_filt ≥ 0`) + optional pole-free Craya–Herring Cayley `(S2b)` + spectral CN (`Q_mol ≥ 0`).
- **Pareto & Execution Claims:** `MHD-512B` (`128` f32, distilled closed-form symbolic law) through `MHD-4K/32K/64K/128K/256K` (`996..62,294` f32, `3,984..249,176 B`), `<= 15 µs` `32³` closure-only fused `sm_90`, `< 1 µs` `B=1` AVX-512.
- **Formal Scope:** Quad-kernel Lean 4.14.0 (`lean` + `nanoda` + `lean4checker` + `lean4lean`), `111` active theorems (`75 Core + 36 Domain.MHD`), zero Mathlib, standard axioms only.

### 1.3 Independent Python Verification Results (Pass A)
- **DNS Resolution & $Re_\lambda$ (exact 1D formula $\frac{u_{\mathrm{rms}}^2}{3}\sqrt{\frac{15}{\nu\varepsilon_{\mathrm{kin}}}}$, peak $\varepsilon_{\mathrm{tot}}=0.30$):**
  - `ID R1`: `Re_box=1256.6`, `Re_λ=[47.1, 64.5]` (`40.8` @ `0.20`), `k_max min(η_K,η_O)=1.0671 ≥ 1.00`, `Rm_f(u=1)=16.00` (`u_f~0.5 ⇒ 8.0`), `k_f η_K=0.351`, `2 η k_f² = 1.562/t` (`τ_ohm = 0.640`).
  - `ID R2`: `Re_box=1309.0`, `Re_λ=[48.1, 65.9]`, `k_max min=1.0349`.
  - `ID R3a/b/c`: `Re_box=1365.9/1365.9/341.5`, `Re_λ=[49.1,67.3]/[49.1,67.3]/[24.6,33.6]` (`21.3` @ `0.20` for `R3c`!), `k_max min=1.0024`, `k_max η_B=2.0048/1.0024/1.4176`.
  - `ID R4`: `Re_box=1047.2`, `Re_λ=[43.0, 58.9]`, `k_max min=1.2234`.
  - `OOD-1 (256³)`: `Re_box=3490.7` (`2.56×–3.33×` matched `Pm=1` `R1–R4`), `Re_λ=[78.6, 107.6]` (`68.0` @ `0.20`), `k_max min=1.0037`.
  - `OOD-2a (Pm=0.125)`: `Re_box=3490.7`, `Rm_box=436.3`, `k_max min=1.0037`, `k_max η_B=2.8388`.
  - `OOD-2b (Pm=8.0)`: `Re_box=436.3`, `Rm_box=3490.7`, `Re_λ=[27.8, 38.0]` (`24.1` @ `0.20`!), `k_max min=1.0037`, `k_max η_B=1.6880`.
- **Pareto Formula Exactness (`ARCHITECTURE_MATH_SPEC.md:256`):** `MHD-4K` `996` (`3,984 B`), `MHD-32K` `8,043` (`32,172 B`), `MHD-64K` `16,198` (`64,792 B`), `MHD-128K` `32,297` (`129,188 B`), `MHD-256K` `62,294` (`249,176 B`) — **`0`-float diff on ALL 5 tiers.**
- **Permutation Floor:** `n=5: p_min=6.250e-2 (Holm 0.4375)`; `n=10: 1.953e-3 (Holm 1.367e-2)`; `n=24: 1.192e-7 (Holm 8.345e-7)`; `n=30: 1.863e-9 (Holm 1.304e-8)`. **Exact match.**
- **Dataset Bytes & Budget:** `15.10 + 12.08 + 1.51 + 1.18 = 29.87 GB (27.82 GiB)`. `P0–P4 = $28.51–$32.58`, `P5 = $9.77–$10.59` (`32.5%–34.3%` matched ratio, `30.0%–37.1%` cross-range), Grand Total `$38.28–$43.17`. `P2 = 450 GPU-min = 7.50 GPU-hr`, `P3 = 250 GPU-min = 4.17 GPU-hr`. **Exact match.**
- **`div_spec = 0` vs `div_FD = 0` Counterexample (`N=32`, `k=(1,2,0)`, `u=(2,-1,0)`):** `div_spec = 0.000e+00`, **`div_FD = 0.038183 ≠ 0`**!
- **`ln` vs `log_10` Factor:** `ln(10) = 2.302585×` mismatch between `ARCHITECTURE_MATH_SPEC.md:394` and `ideation_proposal.md:137`.
- **Lean `Slot B` Theorem Count:** `36` `theorem` signatures verified in `src/lean_theorem_spec.md` (`ARCHITECTURE_MATH_SPEC.md:361-365` parenthetical buckets sum to **`35`**!).

### 1.4 Pass A Frozen Defect Log (`R2-PA-01`..`R2-PA-08`)

| ID | Severity | Exact Location(s) | Defect Mechanism & Concrete Fix Requirement |
| :--- | :---: | :--- | :--- |
| **`R2-PA-01`** | **`BLOCKER`** | `ideation_proposal.md:43-46`, `ARCHITECTURE_MATH_SPEC.md` §0, `cand_b_plasma.md` §1.2 | **Missed `CLOSE-INCREMENTAL` Prior Art:** **van Gastelen, Edeling, & Sanderse (`arXiv:2504.05868`, 2025; *JCP* 2024; *C&F* 2026; PhD thesis May 2026)** — *"Energy-Conserving Neural Network Closure Model for Long-Time Accurate and Stable LES"* — explicitly builds a skew-symmetric + diffusive energy-conserving neural LES closure guaranteeing long-time stability and backscatter without blow-up, and is cited **zero times** across all 7 project docs. **Fix:** Cite accurately in `ideation_proposal.md`, `ARCHITECTURE_MATH_SPEC.md`, and `cand_b_plasma.md`, and sharpen the delta (2D hydro skew-symmetric CNN vs 3D resistive helical MHD $\mathrm{Pin}(3)$ $\mathrm{Cl}_{3,0}$, explicit `e_sgs` local backscatter reservoir + Germano–Leonard lift, zero-Newton Skew-RRK2 + `4/h_grid²` curl-curl, `sm_90`/AVX-512, Quad-Kernel Lean 4). |
| **`R2-PA-02`** | **`BLOCKER`** | `ideation_proposal.md:118,122,124`, `ARCHITECTURE_MATH_SPEC.md:206,379,383,385`, `math_dynamics_v2.md` §2.3 | **`R1` Sub-Grid Forcing `k_f ∈ [11, 14]` Energy-Budget, Observability & `OOD-1` PDE-Shift Paradox:** In `ID R1` (`32³`, `k_c=10`), forcing at `k_f ∈ [11, 14]` lies strictly above `k_c`, so **`P_{2/3} f ≡ 0`**. Over `18 τ₀` (`R1`) DNS injects **`+3.60`** energy (`+18.0` over `90 τ₀` in `OOD-3`!) into unresolved modes that inverse-cascade into `k ≤ 10`. **Zero equation** in any doc specifies how this unresolved external forcing power enters `(u, b, e_sgs)`. An unforced `B8`-bounded `32³` LES (`E_tot(t) ≤ E_tot(0) ~ 0.5–1.5`) **cannot mathematically match** a forced DNS receiving `+3.60` (`+18.0`) energy! Furthermore, in `OOD-1` `64³` (`k_c=21`), `k_f ∈ [11, 14]` flips from **unobserved sub-grid** to **resolved inside `(S1)`** (changing the governing LES PDE between ID and OOD!), and fixed single-sign `σ_m = +0.95` should be sign-balanced (`σ_m ∈ {+0.95, -0.95}`) or started from spun-up helical states so parity equivariance is genuinely tested (and `P0` must verify `Rm_f ≈ 8–16`, `k_f η_K = 0.351` actually generates upscale `H_m` flux exceeding `f_sgs ≥ 10%`, `f_back ≥ 15%`). **Fix:** Specify exact forcing-injection equation (e.g., sub-grid forcing power/helicity flux fed cleanly into `e_sgs` under `B8b` identically across ALL `B0–B7` and v2, **OR** spin up DNS and evaluate unforced/resolved-plus-sub-grid consistent `R1`!), cleanly separate resolved-forcing `OOD-1` (`k_f ∈ [11, 14]` on `64³`) from sub-grid-forcing `OOD-1` (`k_f ∈ [22, 26]` on `64³`), and specify sign-balanced `σ_m = ±0.95` + `t=0` spin-up. |
| **`R2-PA-03`** | **`BLOCKER`** | `ideation_proposal.md:122,134-137,149` vs `ARCHITECTURE_MATH_SPEC.md:383,394-398` | **6 Literal Cross-Doc Contradictions Inside Pre-Registered `J_LES`, Falsification Criterion & `OOD-1`:** (1) `E_{H_m}` denom: `max(|H_m^{DNS}(t)|, 0.05 E_0/k_0)` vs `max(|H_m^{DNS}(0)|, ε_H)` (huge in `R1`!); (2) `E_{H_c}` denom: `max(E^{DNS}(t), 1e-6 E_0)` vs unfloored `E^{DNS}(t)`; (3) `E_{PDF(|j|)}`: `log_{10}(|j|+ε_j)` vs unfloored `log|j|` (**`2.3026×` scaling mismatch + `-inf` risk!**); (4) `ε_E, ε_H`: `10^{-10} E_0` per-traj vs `train`-split-fixed scalar; (5) Falsification Criterion omits `(d)` Quad-Kernel Lean failure & hierarchical CI in `ARCH_SPEC:395`, writes `"fails to achieve (iii) 0% blow-up"` (negation typo), and `ARCH_SPEC:398` says `"n_traj = 24 OOD-1 trajectories"` (vs `OOD-1=16 + OOD-2=8`); (6) `OOD-1` row in `ARCH_SPEC:383` omits `k_f∈[22,26]` and `R4`. Plus `k_p(t)` numerator adds bare `ε_H` instead of `k_0 ε_H` (biasing `k_p → 1.0` when `H_m` is small). **Fix:** Copy ONE exact `J_LES`, `k_p`, Falsification Criterion, and `OOD-1/2` table verbatim across both docs. |
| **`R2-PA-04`** | **`MAJOR`** | `lean_theorem_spec.md` (`mhd_full_4stage_valid`, `mhd_les_global_non_blowup_composed`, `mhd_les_forced_energy_budget`), `ARCHITECTURE_MATH_SPEC.md:206,364` | **Lean-to-System Fidelity Gap (`div_spec` vs `div_FD` + `hS1` + `B8b` Growth):** `mhd_full_4stage_valid` & `mhd_les_global_non_blowup_composed` thread a single `V : DiscreteVecCalc R N` (`V.divOp z.u = 0`). Verified `div_spec = 0 ⇏ div_FD = 0` (`0.038183` at `k=(1,2,0), N=32`)! In the real hybrid stepper, `(S1)/(S4a)` enforce `div_spec = 0` while `(S2a)/(S3)` enforce `div_FD = 0` (linked only via Parseval energy equality + `(S4a)` re-projection). Also `hS1` takes spectral RRK4 as a hypothesis, and `mhd_les_forced_energy_budget` proves **linear `O(T_n F_max)` growth** (NOT a time-uniform absorbing ball when `(S2a)` is active in `OOD-3`!). **Fix:** Split `V.divOp` vs `divSpec` explicitly in `mhd_full_4stage_valid` (or narrow prose scope accurately to: energy ledger & non-blow-up compose across hybrid stages via Parseval + `orthProj`, while `div_FD` holds for a single `V` and `div_spec` is re-enforced by `(S4a)`), and label `B8b` explicitly as finite-horizon linear energy bound when `(S2a)` is active. |
| **`R2-PA-05`** | **`MAJOR`** | `ideation_proposal.md:91,95,96,205`, `ARCHITECTURE_MATH_SPEC.md:403` | **`B2b` Equation Ambiguity, `B6` Step-Count Parity & `B7` `e_sgs,0` Parity:** (1) `B2b` must write the exact **non-double-counting Dynamic Mixed Germano identity** (subtracting `c_L (G(τ_sim) - τ_sim_G)` inside the Germano–Lilly numerator for `C_u, C_b`, and stating shared vs separate `c_L^u, c_L^b`); (2) `B6` (`GENERIC-FNO`, `128K`, `~10×` train-step overhead) is budgeted `16 min/seed` vs `B3` (`0.8M`) `14 min/seed` (`~1,200` unrolled steps) — pre-register **equal unrolled step/epoch parity** verified in `P0` (do NOT wall-clock truncate `B6` to `~120` steps!); (3) explicitly confirm `B7` receives the **identical Yoshizawa/Leonard `e_sgs,0` cold-start** and `(S1)+(S4a)+(S4c)` harness. |
| **`R2-PA-06`** | **`MAJOR`** | `ideation_proposal.md:23,122,149,155,157` | **Post-Hoc Tier & Grid Degrees of Freedom:** Allowing `"MHD-64K or rank-factored MHD-128K"` for `(G1, G3)` and listing both `64³` (`k_c=21`) and `32³` (`k_c=10`) for `OOD-1/2` (`n_traj = 24`) invites post-hoc selection. **Fix:** Pre-register **one** primary tier (`MHD-64K`, OR an explicit `val`-only rule: best `val` `J_LES` clearing `32³` latency `≤ 15 µs`), and pre-register `OOD-1/2` primary evaluation grid (`64³` primary + `32³` secondary, or Holm-adjusted across both!). |
| **`R2-PA-07`** | **`MAJOR`** | `ideation_proposal.md:120,122-123,158`, `ARCHITECTURE_MATH_SPEC.md:381,383-384` | **`R3c`/`OOD-2b` Low-$Re_\lambda$ & `MHD-512B` Interpretability Calibration:** `R3c (Pm=4)` has `Re_box = 341.5`, `Re_λ = 24.6–33.6` (`21.3` @ `0.20`), and `OOD-2b (Pm=8)` has `Re_box = 436.3`, `Re_λ = 27.8–38.0` (`24.1` @ `0.20`) — explicitly label them **high-$Rm$/high-$\mathrm{Pm}$, low-$Re$ Batchelor** regimes (not high-$Re$!). Scope `"2.6×–3.3× ID Re_box"` strictly to matched `Pm = 1` (`R1–R4`). Clarify `MHD-512B` (`128` f32 max bytes) targets a **sparse human-readable law (`~10–30` active symbolic terms + rational Padé/shell coeffs)**, not 128 opaque floats. |
| **`R2-PA-08`** | **`MINOR`** | Cross-doc minor drift | (1) `ARCHITECTURE_MATH_SPEC.md:361-365` pillar buckets sum to **`35`** (`11+3+13+6+2`) vs verified `36` `Domain.MHD` theorems in `lean_theorem_spec.md` (`13+3+12+6+2=36`; `ideation_proposal.md:176-182` also uses stale `11+3+9+4+3+6=36` buckets); (2) `math_dynamics_v2.md:113` says `8.0%` FP32 `E2-E3` cancellation error vs `ARCHITECTURE_MATH_SPEC.md:185,331` `21.9%` (reconcile to one fixture/number); (3) `math_dynamics_v2.md:140` adds `+ε_U²` inside `U_Δ`, `ARCH_SPEC:231` omits it; (4) `math_dynamics_v2.md:149` adds `max(0, ...)` around `q_Germ²`, `ARCH_SPEC:223` uses non-negative variance sum-of-squares (prefer sum-of-squares to avoid FP32 cancellation near `U_0`!); (5) `ARCH_SPEC:283` says `0/100` indefinite quadratics vs `math_dynamics_v2.md:229` `50`; (6) cite Brandenburg (2001) / Pouquet, Frisch, Léorat (1976) for helical MHD inverse cascade; (7) note `math_dynamics_v2.md:226` `Q_filt/ΔE_diss = 1.97%` (white-noise stress test) vs `ARCH_SPEC:210` `0.002%` (turbulent-spectrum rollout) consistently. |

---

## 2. Independent Blind `search_web` Log & Prior-Art Delta Matrix

**Queries Executed Independently (16 live `search_web` calls, `2026-12-22`, Q1–Q6):**
1. **Q1/Q2:** `"2608.06606" OR "Symplectic Theory of Turbulence Closure" Chekroun McWilliams` → Verified (`arXiv:2608.06606`).
2. **Q1/Q2:** `"2606.08343" OR "GENERIC-FNO" Sulskis Ravi` → Verified (*TMLR*, `~10^{-13}` degeneracy, diagonal Fourier + rank-1).
3. **Q2/Q4:** `"2611.01356" OR "Kacmaz" "Huerta" "3D MHD" turbulence surrogates` → Verified (`128³` `Re=1000/3000/6000`, `0.018–0.053` 1-`τ₀` vel err, Swin wins `Re=1000`, UNet `3000/6000`).
4. **Q2/Q4:** `"2606.21659" OR "Cook" "Bernuzzi" relativistic MHD SGS closure` → Verified (SRMHD KHI, `4×` res, `44×` speedup).
5. **Q1/Q2:** `"metriplectic" OR "GENERIC" "large eddy simulation" OR "subgrid" OR "turbulence closure" neural 2024 2025 2026` → Surfaced skew-symmetric neural LES closure line!
6. **Q1:** `"Clifford" OR "geometric algebra" "MHD" OR "magnetohydrodynamics" "subgrid" OR "LES" OR "closure" neural` → Zero existing Clifford + metriplectic MHD SGS papers.
7. **Q1/Q2:** `"energy-conserving" OR "skew-symmetric" neural "subgrid" OR "LES" "closure" 2024 2025 2026 arXiv` → **CATCH: `arXiv:2504.05868` (van Gastelen, Edeling, Sanderse)!**
8. **Q3:** `"helical" "magnetic helicity" "inverse cascade" "large eddy simulation" OR "LES" "3D MHD" "subgrid" Kessar Müller Carati` → Verified classical basis.
9. **Q3:** `"scale-similarity" OR "dynamic mixed" "MHD" "LES" backscatter "cross helicity" OR "magnetic helicity" 2020..2026` → Verified Dynamic Mixed MHD context.
10. **Q6:** `"Lean 4" OR "Lean4" formal verification "MHD" OR "magnetohydrodynamics" OR "Navier-Stokes" OR "turbulence" OR "LES" OR "PDE" closure` → Verified (`PDEAtlas`/`BlowupZoo` target continuous PDE/Sobolev/Leray; **zero** formally verified neural MHD LES closures!).
11. **Q4/Integrity:** `"2512.07737" OR "2510.21600" OR "2611.34481" OR "2603.29496" OR "2511.15684" arXiv` → Verified 4/5 directly (flagged `2611.34481` for direct check).
12. **Q4/Integrity:** `"2611.34481" OR ("Sodhani" "Parhi" "gross code" OR "BB" OR "qLDPC")` → **100% VERIFIED** (Sodhani & Parhi, RTX 5090 `1 µs/rd` up to `[[144,12,12]]`!).
13. **Q1/Q2 Follow-up:** `"2504.05868" "Energy-Conserving Neural Network Closure" "van Gastelen" Sanderse` & `"van Gastelen" "Sanderse" "LES" "closure" 2025 2026 skew-symmetric reservoir "3D" OR "MHD"` → Verified *JCP* 2024 + `arXiv:2504.05868` (*C&F* 2026) + May 2026 PhD thesis (2D hydro skew-symmetric CNN + dissipative term; NO 3D helical MHD / $\mathrm{Cl}_{3,0}$ / Lean!).
14. **Q4/Integrity:** `"2611.18840" OR "2506.13131" OR "2602.11041" OR "2203.08464" arXiv` → **ALL 4 VERIFIED** (Kagome NQS, AlphaEvolve, Kauers–Moosbauer–Wood, Hirvijoki–Burby–Brizard!).
15. **Q4/Integrity:** `"The Well" "MHD_64" "0.3605" OR "0.1633" OR "CNextU-Net" OR "TFNO" "0.3561"`, `"1606.02064" OR "1606.01573" OR "2209.04934" OR "2402.14730" arXiv`, `"2507.02106" OR "2510.07314" OR "2405.16305"`, `"CliffordNet" OR "Clifford Sheaf" 2026 arXiv` → **ALL 100% VERIFIED verbatim!** *(Citation authenticity score: **16/16 arXiv IDs + 4/4 `MHD_64` numbers verified**; `0` hallucinated citations!)*
16. **Q5:** `"3D" "helical" "MHD" "magnetic helicity" "inverse cascade" "forcing" "minimum" "magnetic Reynolds" OR "Rm" Brandenburg` → Verified helical inverse cascade dependence on $Rm$ and forcing scale $k_f$.

### Prior-Art Delta Matrix

| ID | Citation + Primary URL | Family | Shared Core | Exact Technical Delta | Tier | Impact |
| :--- | :--- | :---: | :--- | :--- | :---: | :--- |
| **`PA-NEW-01`** | **van Gastelen, Edeling, Sanderse** (*JCP* 2024; `arXiv:2504.05868`, *C&F* 2026) — [arxiv.org/abs/2504.05868](https://arxiv.org/abs/2504.05868) | Q1/Q2 | Skew-symmetric + dissipative energy-conserving neural LES closure enabling backscatter & long-time stability | 2D hydro CNN only; **NOT** 3D resistive helical MHD, **NO** $\mathrm{Pin}(3)$ $\mathrm{Cl}_{3,0}$, **NO** local `e_sgs` reservoir + Germano–Leonard lift, **NO** zero-Newton Skew-RRK2 + `4/h_grid²` curl-curl, **NO** `sm_90`/AVX-512, **NO** Lean 4 proof | **`CLOSE-INCREMENTAL`** | **`R2-PA-01` (`N1`!) — MUST cite & contrast** |
| `PA-02` | **Chekroun & McWilliams** (Aug 2026, `arXiv:2608.06606`) | Q1/Q2 | Prognostic hidden reservoir + Poisson-orthogonal exchange reproducing inverse cascade | 2D/$\beta$-plane hydro stochastic symplectic only; no 3D helical MHD, no $\mathrm{Cl}_{3,0}$, no PSD metric, no Lean 4 | `CLOSE-INCREMENTAL` | Already cited cleanly |
| `PA-03` | **`GENERIC-FNO`** — Sulskis & Ravi (*TMLR* 2026, `arXiv:2606.08343`) | Q2 | Exact (`~1e-13`) GENERIC degeneracy in neural operator | 4 scalar/mixed PDEs, `O(Δt²)` explicit-step drift, no $\mathrm{Cl}_{3,0}$ parity, no 3D MHD reservoir/GL, no Lean 4 | `CLOSE-INCREMENTAL` | Baseline `B6` (fix step-parity `R2-PA-05`) |
| `PA-04` | **Kacmaz & Huerta** (Oct 2026, `arXiv:2611.01356`) | Q2/Q4 | `128³` 3D resistive MHD ML surrogates (UNet/Swin/FNO) | Autoregressive 1-`τ₀` `21M–65M` surrogates; no online SGS conservation or Lean | `CLOSE-INCREMENTAL` | Baselines `B3–B5` |
| `PA-05` | **Cook & Bernuzzi** (Jun 2026, `arXiv:2606.21659`) | Q2 | Online 3D ML-SGS closure for SRMHD KHI (`44×` speedup) | Unconstrained NN; no metriplectic/Clifford/Lean | `CLOSE-INCREMENTAL` | Cited in `cand_b_plasma.md` |
| `PA-06` | **Brandstetter (2023) `2209.04934` / Zhdanov CS-CNNs (2024) `2402.14730` / *CliffordNet* & *CSNN* (2026)** | Q1/Q2 | Clifford/multivector equivariant neural layers | No metriplectic reservoir, no zero-Newton conservation, no Lean 4 | `CLOSE-INCREMENTAL` | Baseline `B7` |
| `PA-07` | **Gruber et al. NMS** (ICLR 2025, `arXiv:2405.16305`) | Q2 | Energy-conserving + entropy-stable neural metriplectic | `O(N²)` scaling intractable at `32³` (`3.86e10` entries!) | `DISTINCT` | Cited cleanly |
| `PA-08` | **Müller & Carati (2002); Vlaykov/Grete (2016); Kessar (2016); Yokoi (2013)** | Q3 | MHD Germano–Leonard / Dynamic Mixed / helical SGS closures | Classical non-neural baselines (`B1`, `B2a`, `B2b`) | `CLOSE-INCREMENTAL` | Fix `B2b` equation (`R2-PA-05`) |

---

## 3. Master Claim-to-Evidence & Falsifiability Traceability Matrix

| Claim ID | Exact Claim Summary (`doc:line`) | Tier | (a) Pre-Registered Metric, Stats & SOTA Target | (b) Isolating Ablation & Control | (c) Formal Lean Theorem & Boundary | Falsification Criterion | Risk | Verdict | Deficit / Action |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `C-01` | *"To our knowledge, first $\mathrm{Pin}(3)$-equivariant, Zero-LN, $O(N)/O(N\log N)$ Metriplectic $\mathrm{Cl}_{3,0}$ SGS closure for 3D helical MHD..."* (`ideation:20`) | `Novelty` | Blind Q1–Q6 sweep + head-to-head vs `B1–B7` | `Abl-1,2,3,5,8` | `MHD B6–B8` (`EMPIRICAL` for generalization) | Any `EQUIVALENT`/`SUBSUMED` prior paper or losing `B7` | `PA-NEW-01` | **`FAIL`** | Cite & contrast `arXiv:2504.05868` (`R2-PA-01`) |
| `C-02` | Decisive online `J_LES` win on `R1–R3` (`n=30`) & `OOD-1/2` (`n=24`) vs `B0–B7` at `10×–150×` fewer params (`ideation:21,155`) | `Empirical-Comparative` | Exact `J_LES`, `≥25%` vs `min(B1,B2b)`, `≥20%` vs `B3–B7`, Holm `p<0.05` + 10k cluster CI | `B2b`, `B6`, `B7`, `Abl-8` | `EMPIRICAL-ONLY` | Fails `≥25%`/`≥20%` margin or `Holm p ≥ 0.05` or CI covers `0` | `PA-03..08` | **`FAIL`** | Fix `R1` forcing (`R2-PA-02`), sync `J_LES` (`R2-PA-03`), fix `B2b`/`B6`/`B7` (`R2-PA-05`), lock tier & grid (`R2-PA-06`) |
| `C-03` | Closed-form symbolic `MHD-512B` (`128` f32) beating `B0`/`B1` on R1/R2 + Pareto ladder (`ideation:22,158`) | `Empirical-Comparative` | Shaw `TC→0`, `≥3×` MDL cut, `MHD-512B` vs `B0`/`B1` | `Abl-7` (native vs `SO(d)`-rot vs X-Ray) | `Core.S` (16 thms, rational Shaw/Frobenius) | `<1.5×` compression or `MHD-512B` loses `B1` | `PA-08` | **`COND`** | Clarify `10–30` active symbolic terms (`R2-PA-07`) |
| `C-04` | `<= 15 µs` `32³` `sm_90` closure (`≥50×` vs PyTorch) + `<1 µs` `B=1` AVX-512 (`ideation:23,157`) | `Empirical-Comparative` | Matched primary tier latency, `<1e-5` parity, ELF `.rodata`, `B=1..65,536` | Same tier in `G1` & `G3`, dual closure vs DNS split | `EMPIRICAL-ONLY` | Parity `≥1e-5`, malloc, or `32³ > 25 µs` | — | **`COND`** | Lock single primary tier (`R2-PA-06`) |
| `C-05` | `0%` blow-up & exact discrete First/Second Laws (`<1e-6` FP32 / `<1e-12` FP64), `K=3→32→128` drift-free (`ideation:24,156`) | `Theorem-Exact` (alg.) + `Empirical` (FP32) | `OOD-1/2/3`, unforced ledger drift, `Q_filt/ΔE_diss<1%`, `s1_fallback==0` | `Abl-1,4,6` | `mhd_full_4stage_valid`, `B8/B8b` | Any blow-up, ledger `≥1e-5`, `div ≥1e-6`, `r² > 2e_sgs` | `PA-03` | **`FAIL`** | Resolve `div_spec` vs `div_FD` gap + `B8b` linear bound + `R1` forced vs `B8` (`R2-PA-02,04`) |
| `C-06` | `111/111` Quad-Kernel Lean 4 certified (`ideation:24,159,163-182`) | `Theorem-Exact` | `lean` + `nanoda` + `lean4checker` + `lean4lean`, `--fresh FrontierLabVerify` | Adversarial kernel tests | `75 Core + 36 MHD` | Any kernel fail, `sorry`, extra axiom, vacuous proof | — | **`COND`** | Fix `ARCH_SPEC:361-365` bucket sum `35→36` (`R2-PA-08`) + `R2-PA-04` |
| `C-07` | High-$Re$ / extreme-$\mathrm{Pm}$ zero-shot OOD (`2.6×–3.3×` $Re_{\mathrm{box}}$, $\mathrm{Pm} \in \{0.125,8\}$) (`ideation:21,122-123`) | `Empirical-Comparative` | `OOD-1/2` `n_traj=24` `J_LES`, Holm `p<0.05` | vs `B1,B2b,B3–B7` | `EMPIRICAL-ONLY` | Fails OOD margin / `R3c`/`OOD-2b` mis-framing | — | **`FAIL`** | Label `R3c`/`OOD-2b` high-$Rm$/low-$Re$ & fix `OOD-1` `k_f` PDE shift (`R2-PA-02,07`) |

---

## 4. Baseline Parity & Anti-Strawman Checklist

| ID | Method | Role | Parity Check | Missing Stronger Variant? | Verdict | Notes |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `B0` | `B0_spectral` & `B0_FD` | No-model + dispersion ref | Identical `(S1)+(S4)` | `N` | `PASS` | Good P0 check |
| `B1` | Dynamic Smagorinsky MHD | Classical dissipative | Identical `G`, `(S1)+(S4)`, `C_u,C_b ≥ 0` | `N` | `PASS` | Solid |
| `B2a` | Unclipped Gradient-Mixed | Classical instability demo | Identical `(S1)+(S4)` | `N` | `PASS` | Solid |
| `B2b` | Dynamic Mixed GL + Clipped Smag. | **Primary classical opponent** | Identical `G`, val-HPO `c_L` | `Y` (spec) | **`FAIL`** | Must write non-double-counting Dynamic Mixed Germano identity (`R2-PA-05`) |
| `B3` | 3D FNO-SGS (`0.8M`) | Spectral neural SOTA | `3` val-HPO, `5×14m` | `N` | `PASS` | Budgeted honestly |
| `B4` | 3D UNet/CNext-SGS (`2.5M`) | Oct 2026 conv SOTA | `3` val-HPO, `5×18m` | `N` | `PASS` | Strongest conv baseline |
| `B5` | 3D Swin-SGS (`2.0M`) | Oct 2026 attn SOTA | `3` val-HPO, `5×18m` | `N` | `PASS` | Pre-LN isolated in `Abl-1` |
| `B6` | `GENERIC-FNO-SGS` (`~70K–256K`) | Closest 2026 GENERIC rival | `e_sgs` parity, `3` val-HPO, `5×16m` | `Y` (step parity) | **`FAIL`** | Must guarantee equal unrolled steps vs `10×` train cost (`R2-PA-05`) |
| `B7` | Unconstrained `Cl30+GL` (`128 KB`) | Strict novelty control | GL + Stage-0 + `e_sgs` I/O | `Y` (`e_sgs,0` confirm) | **`FAIL`** | Confirm identical `e_sgs,0` & `(S1)+(S4a)+(S4c)` (`R2-PA-05`) |
| `Abl-1..8` | 8 single-factor ablations | Mechanism isolation | Retrained from scratch | `N` | `PASS` | Includes `Abl-8` (no GL) — strong! |

---

## 5. Lean-to-System Fidelity Gap Table

| Component | Theorem(s) (`lean_theorem_spec.md`) | Actual System (`ARCHITECTURE_MATH_SPEC.md`) | Fidelity Gap | Risk | Verdict |
| :--- | :--- | :--- | :--- | :---: | :---: |
| Core algebra / `GENERIC` / `Cl30` / X-Ray | `75` Core theorems (already compiled green, `0 sorry`, constructive `Int/RatQ/GaussQ/F2`) | `metriplectic_v2.py`, `principal_axis.py`, `cl30_v2_*` | Exact `RatQ`/`OrderedField` vs IEEE-754 `fp32/fp64` (`<1e-5`/`<1e-12` parity) | `LOW` | `PASS` |
| `(S3)` curl-curl PSD bound | `curl_h_normSq_le`, `mhd_s3_curlCurl_bound` (`∑_{a,r} B_{ar}^2 = tr(ν_ω)`) | Zero-FFT `curl_h`, `Λ_max=(4/h_grid²)max_x max(tr ν_ω, tr η)`, shared `τ_eff` | Exact match (`0` $O(N)$ gap!) | `NONE` | `PASS` |
| `(S4a)` orthogonal projection | `orthProj_energy_nonincreasing` (any self-adj idemp `P`) | `P_clean = P_{2/3} P_spec` depositing `Q_filt ≥ 0` | Exact energy balance via Parseval | `NONE` | `PASS` |
| Full 4-stage `B8` | `mhd_full_4stage_valid`, `mhd_les_global_non_blowup_composed` | Hybrid: `(S1)/(S4a)` use `div_spec`, `(S2a)/(S3)` use `div_FD` | **Single `V.divOp` in Lean; `div_spec=0 ⇏ div_FD=0` (`0.038`) + `hS1` hypothesis** | **`HIGH`** | **`FAIL` (`R2-PA-04`)** |
| Forced `OOD-3` `B8b` | `mhd_les_forced_energy_budget` (`E_n ≤ E_0 + ∑ pIn τ`) | Forced `50–100 τ₀` w/ `(S2a)` active | Linear `O(T_n)` bound, NOT uniform absorbing ball; `R1` sub-grid `f` unmodeled | **`HIGH`** | **`FAIL` (`R2-PA-02,04`)** |
| Backscatter `B9` | `mhd_reversible_backscatter_helicity_neutral` (`rank2CayleyStep`) | `(S2b)` Casimir-orthog. vs `(S2a)` `blockSkewMhd` | Properly scoped in spec | `LOW` | `PASS` |
| Total count check | `75 Core + 36 MHD = 111` (verified in `lean_theorem_spec.md`) | `ARCH_SPEC:361-365` sums `11+3+13+6+2 = 35` | Off-by-1 typo in table buckets | `LOW` | **`MINOR` (`R2-PA-08`)** |

---

## 6. Compute Gate & Stop-Rule Checklist

| Stage | Budget Cap | Go / Kill Thresholds | Verdict |
| :--- | :--- | :--- | :---: |
| **`P0` (0.5 hr)** | `$1.63` | DNS `divB<1e-12`, `B0_spec/FD`, `k_max min(η_K,η_O)≥1.00`, `f_sgs≥10%`, `f_back≥15%`, `Q_filt/ΔE_diss<1%`, `ms/step` ETA, C/CUDA `<1e-5` | `PASS` *(add `B6` step-parity + `R1` upscale `H_m` check!)* |
| **`P1–P4` (8.25–9.50 hr)** | `$26.88–$30.95` | Total `P0–P4 = $28.51–$32.58 < $35` warn; `29.87 GB << 200 GB` disk | `PASS` |
| **`P5` Reserve (3.00–3.25 hr)** | `$9.77–$10.59` | **`32.5%–34.3%` of `P0–P4` (`>= 30%`)**; Grand Total **`$38.28–$43.17 << $48` hard stop** | `PASS` |

---

## 7. Pass B — Round 1 Closure & Regression Cross-Check (`DESIGN_AUDIT_R1.md`)

*(Executed strictly AFTER Pass A was frozen above.)*

| R1 ID | Orig Sev | Root-Cause Fixed? | Scope-Honest? | Cosmetic Dodge? | Regression / New Gap? | Closure Status | Independent Evidence |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`R1-B01`** | `BLOCKER` | `PARTIAL` | `Y` | `N` | `Y` (doc drift remains) | **`PARTIAL`** | Dorst/`curl_h`/Pareto/`111` fixed; **`J_LES` 4-term + Falsification + `OOD-1` + `35≠36` + `8.0%≠21.9%` drift remain (`R2-PA-03,08`)** |
| **`R1-B02`** | `BLOCKER` | `Y` | `Y` | `N` | `Y` (exposed `div_spec≠div_FD` Lean gap) | **`CLOSED`** *(see `R1-B04`)* | Spectral `(S1)` + zero-FFT `(S2a)/(S3)` + fused `P_{2/3}P_spec` `Q_filt ≥ 0` + locked sharp-spectral filter |
| **`R1-B03`** | `BLOCKER` | `Y` | `Y` | `N` | `N` | **`CLOSED`** | Exact spectral `A_hat` on `0<|k|≤k_c` + integer index mask & `kt2` guard |
| **`R1-B04`** | `BLOCKER` | `PARTIAL` | `PARTIAL` | `N` | `Y` (single `V.divOp`) | **`PARTIAL`** | `4/h_grid²`, shared `τ_eff`, `orthProj`, `r²≤2e_sgs` fixed; **`div_spec=0 ⇏ div_FD=0` in `mhd_full_4stage_valid` (`R2-PA-04`)** |
| **`R1-B05`** | `BLOCKER` | `Y` | `Y` | `N` | `N` | **`CLOSED`** | Exact `n_traj=30/10/24` trajectory permutation + 7-way Holm + 10k cluster CI verified |
| **`R1-B06`** | `BLOCKER` | `PARTIAL` | `Y` | `N` | `Y` (docs disagree!) | **`PARTIAL`** | Closed-form `J_LES` exists, **but 6 contradictions between `ideation_proposal.md` & `ARCH_SPEC` (`R2-PA-03`)** |
| **`R1-B07`** | `BLOCKER` | `PARTIAL` | `Y` | `N` | **`Y` (CRITICAL!)** | **`REGRESSED`** | `Re_λ` & `k_max min(η_K,η_O)≥1.00` verified; **moving `R1` to `k_f∈[11,14] > k_c=10` creates `P_{2/3}f≡0` energy-budget paradox & `OOD-1` PDE shift (`R2-PA-02`)!** |
| **`R1-B08`** | `BLOCKER` | `PARTIAL` | `Y` | `N` | `N` | **`PARTIAL`** | `B2b`, `B7` GL, `Abl-8`, `B6`, `B5` added; **`B2b` eq, `B6` step-parity, `B7` `e_sgs,0` incomplete (`R2-PA-05`)** |
| **`R1-B09`** | `BLOCKER` | `Y` | `Y` | `N` | `N` | **`CLOSED`** | `--disk 200 GB`, `29.87 GB`, `P2=7.5 GPU-hr`, `P5=32.5–34.3%`, `$38.28–$43.17` verified |
| **`R1-B10`** | `BLOCKER` | `Y` | `Y` | `N` | `N` | **`CLOSED`** | `double[6]` FP64, `≤2 CTAs/SM`, `6.0–6.8 MB` L2, ping-pong (`8.0%` vs `21.9%` text polish in `R2-PA-08`) |
| **`R1-B11`** | `BLOCKER` | `Y` | `Y` | `N` | `N` | **`CLOSED`** | `h_grid` vs `Δ_cut`, `hat_Δ`, `‖z‖=0`, `s1_fallback==0`, `(S2b)` chiral, `0`-diff Pareto, `SafeSqrt` |
| **`R1-J01`** | `MAJOR` | `Y` | `Y` | `N` | *(missed `2504.05868`)* | **`CLOSED`** *(see `R2-PA-01`)* | `arXiv:2608.06606` added cleanly |
| **`R1-J02`** | `MAJOR` | `Y` | `Y` | `N` | `N` | **`CLOSED`** | `OOD-3` forced steady; `R4` `E/E0 ≥ 0.05` |
| **`R1-J03`** | `MAJOR` | `Y` | `Y` | `N` | `N` | **`CLOSED`** | `2606.08343`, `2203.08464`, `2611.01356`, `cand_b_plasma.md` supersession fixed |
| **`R1-J04`** | `MAJOR` | `PARTIAL` | `Y` | `N` | `N` | **`PARTIAL`** | Dual speedup & `MHD-512B` vs `MHD-4K` split nice; **primary tier `64K` vs `128K` still open (`R2-PA-06`)** |
| **`R1-J05..J09`** | `MAJOR` | `Y` | `Y` | `N` | `N` | **`CLOSED`** | All 5 verified closed at root cause |
| **`R1-N01..N06`** | `MINOR` | `Y` | `Y` | `N` | `N` | **`CLOSED`** | All 6 verified closed |

**Summary Counts (Pass B):** `BLOCKER` **`6/11 CLOSED`, `4 PARTIAL`, `1 REGRESSED`** | `MAJOR` **`8/9 CLOSED`, `1 PARTIAL`** | `MINOR` **`6/6 CLOSED`**.

---

## 8. Trigger-by-Trigger `N1`–`N9` Binary Gate Evaluation

| Trigger | Status | Exact Reason |
| :---: | :---: | :--- |
| **`N1` (Novelty / Prior Art)** | **`TRIGGERED`** | Missed `CLOSE-INCREMENTAL` prior art `van Gastelen, Edeling, & Sanderse (arXiv:2504.05868)` (`R2-PA-01`). |
| **`N2` (Baselines / Parity)** | **`TRIGGERED`** | `B2b` Dynamic Mixed equation ambiguous, `B6` step-count parity unguaranteed, `B7` `e_sgs,0` unconfirmed, post-hoc tier/grid selection (`R2-PA-05,06`). |
| **`N3` (Claim Calibration)** | **`TRIGGERED`** | `R3c`/`OOD-2b` low-$Re_\lambda$ framing, `B8b` linear vs uniform bound, `div_spec` vs `div_FD` prose overreach (`R2-PA-04,07`). |
| **`N4` (Ablation / Falsifiability)** | **`TRIGGERED`** | `R1` sub-grid forcing unmodeled (`P_{2/3}f≡0`) + 6 cross-doc `J_LES`/Falsification contradictions (`R2-PA-02,03`). |
| **`N5` (Math / Formal Soundness)** | **`TRIGGERED`** | Unforced `B8` (`E_tot ≤ E_0`) vs `+3.60`/`+18.0` DNS forcing in `R1`/`OOD-3` (`R2-PA-02`); `div_spec=0 ⇏ div_FD=0` in `mhd_full_4stage_valid` (`R2-PA-04`). |
| **`N6` (Validity / Leakage)** | **`CLEAR`** | SHA-256 disjoint splits, `train`-only floors/HPO/X-Ray, regime-level calibration, zero seed dropping. |
| **`N7` (R1 Non-Closure / Regression)** | **`TRIGGERED`** | `R1-B01, B04, B06, B08, J04` = `PARTIAL`; `R1-B07` = `REGRESSED` (`R2-PA-02`). |
| **`N8` (Compute Gate)** | **`CLEAR`** | `P0` pilot kill-gate (`$1.63`), `29.87 GB << 200 GB`, `P5 = 32.5–34.3% >= 30%`, `$38.28–$43.17 << $48`. |
| **`N9` (Citation Integrity)** | **`CLEAR`** | **16/16** arXiv IDs + **4/4** *The Well* `MHD_64` numbers independently verified via live `search_web`! |

---

## 9. Minimal Surgical Unblock Action List (Est. ~15 Min Spec Patch → Clean Round 3 `GO`)

H100 provisioning stays **blocked** strictly until all 6 items below land cleanly and pass a targeted fresh-eyes delta re-check:

1. **`[R2-PA-02 / R1-B07]` (`math-arch-lead` + `clean-ideate-lead`, P0 Critical):** Specify the **exact** sub-grid forcing handling for `ID R1` (`k_f ∈ [11, 14]`), `OOD-3` forced R1, and `OOD-1` (`k_f ∈ [11, 14]` resolved on `64³` vs `k_f ∈ [22, 26]` sub-grid on `64³`): either (a) explicitly inject exact sub-grid forcing energy flux `P_in(t)` into `e_sgs` (shared identically across `B0–B7` and v2, logging `B8b` forced budget, with `σ_m ∈ {+0.95, -0.95}` sign-balanced + spun-up `t=0` snapshots!) OR (b) force in an observed/consistent band while cleanly separating resolved-forcing vs sub-grid-forcing `OOD-1` tests. Add explicit `P0` check verifying `R1` (`Rm_f ≈ 8–16`) achieves upscale `H_m` flux, `f_sgs ≥ 10%`, and `f_back ≥ 15%`.
2. **`[R2-PA-03 / R1-B01,B06]` (`clean-ideate-lead` + `math-arch-lead`):** Copy **ONE verbatim canonical block** for `J_LES` (reconciling `H_m` denom, `H_c` floor, `log_10(|j|+ε_j)`, `ε_E/ε_H`, and `k_p` numerator `k_0 ε_H`), **Central Falsification Criterion** (incl. `(d)` Lean + hierarchical CI, fixing typo), and **`OOD-1/2` table** (`16` `OOD-1` incl. `[22,26]` + `R4`, `8` `OOD-2`) across both `ideation_proposal.md` and `ARCHITECTURE_MATH_SPEC.md`.
3. **`[R2-PA-01]` (`clean-ideate-lead` + `math-arch-lead`):** Cite and sharply contrast **van Gastelen, Edeling, & Sanderse (`arXiv:2504.05868`, 2025; *JCP* 2024; *C&F* 2026)** in `ideation_proposal.md`, `ARCHITECTURE_MATH_SPEC.md`, and `cand_b_plasma.md` (no need to drop or replace `B6`/`B7` — explain clearly how `B7` + `Abl-1..8` cover the skew-symmetric contrast in 3D MHD).
4. **`[R2-PA-04 / R1-B04]` (`math-arch-lead`):** Explicitly update `lean_theorem_spec.md` (`mhd_full_4stage_valid` / `mhd_les_global_non_blowup_composed`) AND prose in `ideation_proposal.md`/`ARCHITECTURE_MATH_SPEC.md` to separate **`V.divOp` (`div_FD`)** inside `(S2a)/(S3)` vs **`div_spec`** enforced by `(S1)/(S4a)` (with energy conservation composing unconditionally via Parseval + `orthProj`), disclose `hS1` hypothesis, and label `B8b` explicitly as a **finite-horizon linear `O(T_n)` bound** when `(S2a)` is active.
5. **`[R2-PA-05,06 / R1-B08,J04]` (`clean-ideate-lead` + `math-arch-lead`):** Write the exact non-double-counting Dynamic Mixed Germano identity for `B2b`, guarantee equal unrolled step/epoch parity for `B6` (verified in `P0`), confirm `B7` shares `e_sgs,0` cold-start & `(S1)+(S4a)+(S4c)`, pre-register **`MHD-64K`** (or explicit `val`-only `≤ 15 µs` selector) as the single primary `(G1, G3)` tier, and pre-register `OOD-1/2` primary grid (`64³` primary, `32³` secondary).
6. **`[R2-PA-07,08]` (Quick polish):** Label `R3c`/`OOD-2b` high-$Rm$/low-$Re$ Batchelor, scope `2.6×–3.3× Re_box` to matched `Pm=1`, note `MHD-512B` targets `~10–30` active symbolic terms (`≤ 128` floats), fix `ARCH_SPEC:361-365` bucket sum (`35→36`), reconcile `8.0%` vs `21.9%` FP32 error, `+ε_U²`, `q_Germ²` sum-of-squares, `0/100` vs `50` quads, and cite Brandenburg (2001) / Pouquet, Frisch, Léorat (1976).

---

## 10. Round 2 Delta Re-Gate Sign-Off (`2026-12-22`)

> ### **DELTA RE-GATE VERDICT: `NO-GO` (ONE 1-Line Sign Flip Left in `B2b` — Everything Else `100%` Verified `PASS`!)**
> All 6 items in §9 were independently re-verified directly against disk files using Python/grep + numerical algebra checks (zero trust in board summaries!).

| Item | Status | Independent Verification Evidence |
| :--- | :---: | :--- |
| **`R2-PA-01`** (`van Gastelen/Edeling/Sanderse`, `Pouquet 1976`, `Brandenburg 2001`) | **`PASS`** | Confirmed present & contrasted across `ideation_proposal.md`, `ARCHITECTURE_MATH_SPEC.md`, and `cand_b_plasma.md` (`N1` → **`CLEAR`**). |
| **`R2-PA-02`** (`R1a`/`R1b`, `k_f∈[6,8]`, `σ_m=±0.95`, `OOD-1/2/3`, `P0` upscale $H_m$) | **`PASS`** | Zero remaining `P_{2/3}f≡0` paradox or `OOD-1` PDE shift; `R1a` resolved `k_f∈[6,8]` (`B8b`, `σ_m=±0.95`, spun-up `t=0`) + `R1b` unforced `k_0∈[7,12]` (`B8`); `P0` gates upscale $H_m$, `f_sgs≥10%`, `f_back≥15%` (`N4` → **`CLEAR`**). |
| **`R2-PA-03`** (`J_LES`, `k_p`, `log_{10}`, Falsification, `OOD-1/2`) | **`PASS`** | Character-for-character match between `ideation_proposal.md:135-154` & `ARCHITECTURE_MATH_SPEC.md:394-413`: `log_{10}(|j|+ε_j)` (`0` bare `W_1(log|`), `H_m^{DNS}(t)` (`0` `H_m(0)`), `+ k_0 ε_H`, `train`-fixed floors, `(a)–(d)` Falsification Criterion (zero negation typo), `OOD-1 (16) + OOD-2 (8) = 24`. |
| **`R2-PA-04`** (`divSpec` vs `V_fd.divOp`, `hS1/hS2b/hS4`, `B8b` linear) | **`PASS`** | Verified in `lean_theorem_spec.md`: `ValidMhdStep`, `mhd_full_4stage_valid`, `mhd_les_global_non_blowup_composed`, and `mhd_les_forced_energy_budget` cleanly separate `V_fd` (increments in `(S2a)/(S3)`) vs `divSpec` (step boundaries `t_n`), disclose `hS1/hS2b/hS4`, and label `B8b` strictly finite-horizon linear `O(T_n)`; exact Slot B count = **`36`** (`75 + 36 = 111`, buckets `13+3+12+6+2=36`). |
| **`R2-PA-05`** (`B2b`, `B6`, `B7` exact parity) | **`FAIL` (1-line sign flip!)** | `B6` equal `1,200` unrolled steps/seed & `B7` `e_sgs,0` + `(S1)+(S4a)+(S4c)` **`PASS`**. **HOWEVER, `ideation_proposal.md:92` & `ARCHITECTURE_MATH_SPEC.md:418` write `H^u := G(L^u_Germ(z̄)) - L^u_Germ(G z̄)` inside `C_u = <(L^u_Germ - c_L^u H^u):M^u>/...` — the sign of `H^u` (and `H^E`) is FLIPPED!** Exact Germano identity `T_mix - G(τ_mix) = c_L^u [L^u_Germ(G z̄) - G(L^u_Germ(z̄))] + C_u M^u` requires **`H^u := L^u_Germ(G z̄) - G(L^u_Germ(z̄))`** (and `H^E := L^E_Germ(G z̄) - G(L^E_Germ(z̄))`). Python check: `max|(T_mix-G(τ_mix)) - c_L H_correct| = 0.000e+00` vs `2.465e-02` for `H_spec`, biasing `C_u` from `0.0400 → 0.0514` (`+28.5%` error, making `B2b` artificially over-dissipative!). |
| **`R2-PA-06/07/08`** (tier/grid pre-reg, Batchelor, `MHD-512B`, minor drift) | **`PASS`** | Single primary tier `MHD-64K` (`val`-only `≤15 µs` selector for rank-factored `128K`), `64³` primary / `32³` secondary `OOD-1/2`, Batchelor framing for `R3c`/`OOD-2b`, matched-`Pm=1` `2.6×–3.3× Re_box`, `MHD-512B` `~10–30` active symbolic terms, `12.89`/`106.24` KiB (`math_compiler_v2.md`), exact theorem names (`math_dynamics_v2.md`), `8.0%`/`21.9%`, `ε_U` removed, `0/100` quads, `1.97%`/`0.002%`, sum-of-squares `q_Germ²` — **all verified clean!** |

### Trigger Status (Initial Delta Re-Gate, Superseded by §11 Final Sign-Off)
- **`N1, N3, N4, N6, N7 (except B2b sign), N8, N9`:** **`CLEAR`**
- **`N2` & `N5` (and `N7` on `R1-B08`):** **`TRIGGERED` solely by the 1-line `B2b` sign flip (`H^u`/`H^E`) in `ideation_proposal.md:92` and `ARCHITECTURE_MATH_SPEC.md:418`!**

### Exact 10-Second Fix to Flip `r2_sci_audit.md` → `GO`
1. In `audits/ideation_proposal.md:92` and `src/ARCHITECTURE_MATH_SPEC.md:418`, flip **`H^u := G(L^u_Germ(z̄)) - L^u_Germ(G z̄)` → `H^u := L^u_Germ(G z̄) - G(L^u_Germ(z̄))`** (and **`H^E := L^E_Germ(G z̄) - G(L^E_Germ(z̄))`**; also note `M^u = 2 Δ_cut² G(|S̄| S̄) - 2 Δ̂² |G S̄| G S̄` positive convention + add a unit test in `src/baselines/` asserting `T_mix - G(τ_mix) == c_L H + C_u M` to `< 1e-12`!).
2. Ping `@ad-r2-sci` for a 1-command grep verification → immediate clean binary **`GO`**!

---

## 11. Final `B2b` Sign-Verification & Binary Sign-Off (`2026-12-22`)

> ### **FINAL VERDICT: `GO` — `9 / 9` `N1–N9` TRIGGERS `CLEAR` | `0` OPEN `BLOCKER` / `0` OPEN `MAJOR` / `0` OPEN `MINOR`**
- **Verified `audits/ideation_proposal.md:92` & `src/ARCHITECTURE_MATH_SPEC.md:418`:** Both now state the exact Germano identity `T_mix - G(τ_mix) = c_L H + C M` with `H^u := L^u_Germ(G z̄) - G(L^u_Germ(z̄))`, `M^u := -2 Δ̂² |G S̄| G S̄ + 2 Δ_cut² G(|S̄| S̄)`, `H^E := L^E_Germ(G z̄) - G(L^E_Germ(z̄))`, `M^E := -Δ̂² |G j̄| G j̄ + Δ_cut² G(|j̄| j̄)`, and mandatory `< 1e-12` FP64 unit test.
- **Global regex sweep across all 6 spec files (`ideation_proposal.md`, `ARCHITECTURE_MATH_SPEC.md`, `math_dynamics_v2.md`, `math_symmetry_v2.md`, `math_compiler_v2.md`, `lean_theorem_spec.md`):** **`0` flipped `G(L) - L(G)` occurrences remaining.**
- **Final `N1–N9` Status:** **`N1` CLEAR · `N2` CLEAR · `N3` CLEAR · `N4` CLEAR · `N5` CLEAR · `N6` CLEAR · `N7` CLEAR (`11/11` R1 `BLOCKER`s + `9/9` R1 `MAJOR`s + `6/6` R1 `MINOR`s CLOSED, `R2-PA-01..08` ALL CLOSED) · `N8` CLEAR · `N9` CLEAR (`16/16` arXiv IDs + `4/4` `MHD_64` numbers authentic).**
- **Frozen Scope Boundaries for H100 Run:** Pre-registered single primary tier `MHD-64K` (or deterministic `val`-only `≤ 15 µs` selector for rank-factored `MHD-128K`), primary OOD grid `64³` (`32³` secondary), `1,200` unrolled steps/seed parity across `B3–B7` and v2, `P0` pilot kill-gate verifying upscale `H_m` flux + `f_sgs≥10%` + `f_back≥15%` + `Q_filt/ΔE_diss<1%` + `B6` step parity, and `111/111` Quad-Kernel Lean 4 certification (`75 Core + 36 Domain.MHD`). *(Initial Pass A/Pass B `NO-GO` audit trail preserved verbatim in §§1–10 above.)*
