# Round 1 Scientific Novelty, Impact & SOTA Baseline Audit — Candidate B (3D Helical/Resistive MHD Online LES SGS)

- **Auditor:** `ad-r1-sci` -> `@audit-design-lead`
- **Rubric Applied:** [`audits/design_rubrics/r1_scientific_novelty_rubric.md`](file:///Users/gavin/Desktop/deducing/audits/design_rubrics/r1_scientific_novelty_rubric.md)
- **Target Files Audited:**
  - [`audits/ideation_proposal.md`](file:///Users/gavin/Desktop/deducing/audits/ideation_proposal.md) (193 lines)
  - [`src/ARCHITECTURE_MATH_SPEC.md`](file:///Users/gavin/Desktop/deducing/src/ARCHITECTURE_MATH_SPEC.md) (386 lines)
  - [`audits/cand_b_plasma.md`](file:///Users/gavin/Desktop/deducing/audits/cand_b_plasma.md) (230 lines)
  - Sanity-check of rejections: [`audits/cand_a_qec.md`](file:///Users/gavin/Desktop/deducing/audits/cand_a_qec.md) (lines 1–120), [`audits/cand_c_quantum.md`](file:///Users/gavin/Desktop/deducing/audits/cand_c_quantum.md) (lines 1–120)
  - Pricing verification: [`audits/orx_catalog_snapshot.json`](file:///Users/gavin/Desktop/deducing/audits/orx_catalog_snapshot.json) (`2026-12-22T05:06:31Z`)
- **Date / Search Cutoff:** `2026-12-22` (UTC)
- **Verdict:** **`FAIL — REVISE BEFORE ROUND 2`** *(Target selection = **CONFIRMED**, no domain pivot needed — all 7 `BLOCKER`s are concretely fixable in pre-compute design BEFORE spending `$0.01`!)*
- **Weighted Score:** **`2.96 / 5.00`** | **Counts:** **`7 BLOCKER` / `7 MAJOR` / `4 MINOR`**

---

## A. Rubric Scorecard

| Axis | Weight | Score (/5) | Weighted | Key Reason |
| :--- | :---: | :---: | :---: | :--- |
| **1. True Novelty vs 2024–2026 SOTA** | 25% | `4.0` | `1.00` | Genuine open gap (no prior work unites $\mathrm{Cl}_{3,0}$ $\mathrm{Pin}(3)$-equivariant metriplectic reservoir + zero-Newton Skew-RRK2 + Germano–Leonard + quad-kernel Lean 4 for 3D MHD LES). Deductions: missed adjacent 2026 hidden-reservoir paper (`arXiv:2608.06606`) and missing `Abl-8` isolating Germano–Leonard lift vs Metriplectic $\mathrm{Cl}_{3,0}$. |
| **2. Zero-Strawman SOTA Baselines** | 25% | `2.0` | `0.50` | `B2` omits Dynamic Mixed Germano–Leonard (`B2b`), `B7` lacks Germano–Leonard input parity, `B6` (`GENERIC-FNO`) mis-states param range (`2M–4M` vs `17K–1.1M` plateauing `~70K`) and ignores `~10×` training-step overhead & reservoir parity, and `B3–B7` training budgets (`5.3–13.4 min/run`) risk undertrained strawmen. |
| **3. Scientific Impact & Anti-Toy Scale** | 15% | `3.0` | `0.45` | 3D resistive helical MHD is a strong venue-grade problem, **but** calibrated `128³` `Re_λ` is overstated by `3×` (`23–47`, NOT `90–145`!), `k_f ∈ [6,8] < k_c = 10` puts R1 forcing inside the resolved grid, and `100 τ₀` *decaying* rollouts degenerate into linear viscous decay. |
| **4. Engine-to-Domain Fit & Ablations** | 15% | `4.2` | `0.63` | Strongest natural domain fit across all 4 candidates (all 6 v2 pillars load-bearing). Deductions for missing `Abl-8` (no Germano–Leonard), `53%–57%` central-FD `k_tilde` dispersion error polluting `(S1)`, and filter mismatch (`sharp` vs `Gaussian` vs binomial $\mathcal{G}$). |
| **5. Objective Verifiability & Falsifiability** | 10% | `2.0` | `0.20` | Primary gate `G1` has **zero formula, weights, normalization, or averaging window**; severe cross-document drift between `ideation_proposal.md` and `ARCHITECTURE_MATH_SPEC.md`; ambiguous `G3` timing boundary & `G4` closed-form tier (`MHD-512B` vs neural `MHD-4K`). |
| **6. Budget & Scope Realism (`<= $50` H100)** | 10% | `1.8` | `0.18` | ORX offer rates verify cleanly (`$3.2022 + $0.0278 = $3.23/hr`), **but** storage estimate `14–18 GB` is off by `3×–20×` (`47.2 GB` `32³` + `37.8 GB` `64³` OOD = `85 GB`, or `425 GB` if `64³` saved on ID!), `20 τ₀` DNS is `3.90 GPU-hr` (vs `2.4–3.6`), `B3–B7` severely under-budgeted, and `P5` is `22.7–25%` of total (not `>= 30%`). |

---

## B. Candidate Comparison Sanity Check

| Candidate | Novelty Collision Risk | Tier-1 SOTA Gap Realism (`<= $50`) | Engine Fit (pillars/6) | Anti-Toy Venue Fit | Rejection Sanity Check |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **B. 3D Helical/Resistive MHD Online LES** | Low–Med *(cite `2608.06606`!)* | **High** *(once budget/Re/filter fixed)* | **6 / 6** | **High** *(once `Re_λ`/forcing fixed)* | **CONFIRMED #1 (`GO` after R1 fixes)** |
| **A. QEC (Surface / IBM BB qLDPC)** | High (`Relay-BP` `2506.01779`, `2510.21600`, `AQ2-RT` `2512.07737`, `2611.34481`) | Low–Med (CPU `<1µs` mathematically blocked) | 3 / 6 | High | **Rejection CONFIRMED** *(note minor `[[72,12,6]]` `0.0048` check in `R1-SCI-016`)* |
| **C. Frustrated Spin / $\text{Fe}_4\text{S}_4$ NQS** | High (`ViT-NQS`, `MinSR`, `2611.18840` verified) | Very Low (`3,317 s/sweep` A100; `5e-5` margin) | 2 / 6 | High | **Rejection CONFIRMED** *(note `E_ext=-327.2471 Ha` ID still unverified `[R1-SCI-016]`)* |
| **D. Exact Matmul Tensor Rank** | High (`AlphaEvolve` `2506.13131`, `2506.13242`, `2602.11041`, `2608.16884`) | Negligible (`~1–5%` overnight) | 1 / 6 | High (if hit) | **Rejection CONFIRMED** |

---

## C. Live `search_web` Prior-Art & Citation Verification Log (17 Queries Executed)

| # | Exact Query String (abbreviated) | Verified Key Hits (Author, Year, Venue / arXiv ID) | Verified Claim / Fact | Overlap Verdict |
| :-: | :--- | :--- | :--- | :---: |
| 1 | `"2611.01356" OR "Kacmaz" "Huerta" "3D MHD"` | Kacmaz & Huerta, `arXiv:2611.01356` (posted Oct 31, 2026) | Exists; *"Learned Surrogates of Three-Dimensional Magnetohydrodynamic Turbulence"*. | `ADJACENT` |
| 2 | `"2611.01356" "0.018" OR "0.053" "Swin" "UNet" "Walrus" "6000"` | `arXiv:2611.01356` | Verified `0.018–0.053` rel. velocity error over ~1 $\tau_0$, `128³` `Re=1000,3000,6000`, UNet/Swin vs `1.3B` `Walrus`. | `ADJACENT` |
| 3 | `"2611.01356" "incompressible" "compressible" "21M" "65M" "FactFormer"` | `arXiv:2611.01356` | Note: tests **3D resistive MHD** + **compressible MHD** from *The Well* (`FactFormer` reference); clarify PDE distinction vs our incompressible LES! | `ADJACENT` |
| 4 | `"2606.08343" OR "GENERIC-FNO" "Sulskis" "Ravi"` | Sulskis & Ravi, *TMLR* Nov 2026, `arXiv:2606.08343` | Exists; diagonal Fourier multipliers + rank-1 projections, `~1e-13` continuous degeneracy. | `PARTIAL` (closest!) |
| 5 | `"2606.08343" "1e-6" "drift" "explicit"` | `arXiv:2606.08343` | Verified `~1e-6`/step `O(Δt²)` drift solely from explicit time-stepping. | `PARTIAL` |
| 6 | `"2606.08343" PDEs parameters` | `arXiv:2606.08343` | **CRITICAL CHECK:** Evaluates **4 scalar/mixed PDEs** (Advection, Heat, Burgers, Damped Wave; zero-shot 3D); parameter sweep **`17K–1.1M` (plateaus `~70K`)**, **`~4.4×` inference / `~10×` training-step overhead** vs standard FNO! | `PARTIAL` |
| 7 | `"2611.34481" "Sodhani" "Parhi"` | Sodhani & Parhi, `arXiv:2611.34481` (Nov 2026) | Exists; parallel-window GPU BB decoder with `Relay-BP` recovery, `1 µs/rd` RTX 5090. | `NONE` (Cand A) |
| 8 | `"2510.21600" OR "2511.15684" OR "2507.02106" OR "2510.07314"` | Maurer `2510.21600`; McCabe `2511.15684` (`Walrus` 1.3B); Kacmaz `2507.02106`; Paischer `2510.07314` (`GyroSwin`) | All 4 IDs, authors, titles verified exact. | `ADJACENT` |
| 9 | `"2606.21659" "Cook" "Bernuzzi" OR "2405.16305" "Gruber"` | Cook & Bernuzzi, `arXiv:2606.21659` (`44×` speedup, 3D SR-MHD KHI); Gruber et al., `arXiv:2405.16305` (NMS) | Both verified exact (confirmed coauthor **Bernuzzi**, NOT Fernández). | `ADJACENT` |
| 10 | `"2209.04934" "2402.14730" "1606.02064" "1606.01573"` | Brandstetter `2209.04934`; Zhdanov `2402.14730`; Vlaykov/Grete `1606.02064`, `1606.01573` | All 4 verified exact. | `ADJACENT` |
| 11 | `"Kessar" "Balarac" "Plunian" "Müller" "Carati" 2002` | Müller & Carati (2002); Kessar, Balarac & Plunian (*PoP* 2016) | Verified exact; classical MHD LES dynamic/mixed/helical foundations. | `ADJACENT` |
| 12 | `"MHD" "SGS" "neural" "equivariant" "Clifford" "backscatter" 2024–2026` | Cook & Bernuzzi `2606.21659`; Clifford Sheaf NNs (late 2026) | No prior $\mathrm{Cl}_{3,0}$ metriplectic 3D incompressible MHD SGS closure found. | `NONE` |
| 13 | `"scale-similarity" "Germano" "skew-symmetric" "metriplectic" "reservoir" 2023–2026` | **Chekroun & McWilliams, `arXiv:2608.06606` (Aug 2026)** | **MISSED PRIOR ART HIT!** *"A Symplectic Theory of Turbulence Closure: Hidden Reservoir Dynamics, Endogenous Stochastic Transport, and Kraichnan Dual Cascades"* — prognostic hidden reservoir + Poisson-orthogonal constrained Hamiltonian exchange reproducing inverse cascades in **2D / $\beta$-plane** turbulence! | **`PARTIAL` (MUST CITE!)** |
| 14 | `"2608.06606" authors` | Mickaël D. Chekroun & James C. McWilliams (Aug 2026) | Confirmed 2D / $\beta$-plane hydro (NOT 3D resistive helical MHD, NOT $\mathrm{Cl}_{3,0}$, NOT metriplectic PSD irreversible bracket, NOT Germano–Leonard, NOT Lean 4). | `PARTIAL` |
| 15 | `"The Well" "MHD_64" "0.3605" "0.1633"` | Polymathic AI *The Well* `MHD_64` | Exact VRMSE verified (`FNO = 0.3605`, `CNextU-Net = 0.1633`). | `ADJACENT` |
| 16 | `"Lean 4" "MHD" "metriplectic" "GENERIC" "SGS" 2024–2026` | No matching formalization found (only nascent cascade-flux algebra sketches) | Confirms Lean 4 formal certification of coupled neural MHD LES non-blow-up is **genuinely open**. | `NONE` |
| 17 | `"2611.18840" "2602.11041" "2405.13232" "2509.11576"` + follow-ups (`2503.11090`, `2504.13313`, `2308.07915`, `2310.05715`, `2302.01941`, `2401.05972`, `Brizard 2025`) | `2611.18840` confirmed Raikos et al. Kagome 768-site *(note: 1 unrelated search snippet collided, 2nd search confirmed exact title/authors!)*; `2602.11041`, `2405.13232`, `2509.11576`, `2503.11090`, `2504.13313`, `2308.07915`, `2310.05715`, `2302.01941`, `2401.05972` all verified exact; **`Brizard, Hirvijoki, Burby (2025)` NOT verified** (verified `arXiv:2203.08464` / 2020 instead!). | 1 unverified 2025 citation in `cand_b_plasma.md` line 46. | `NONE` (citation fix) |

*Cross-cutting Engine Anchor:* `Metriplector` (Oprisa & Toth, `arXiv:2603.29496`), `Relay-BP` (`arXiv:2506.01779`), `AlphaQubit 2` (`arXiv:2512.07737`), `AlphaEvolve` (`arXiv:2506.13131`, `2506.13242`, `2608.16884`) all verified exact in live searches during rubric construction.

---

## D. Zero-Strawman Baseline Parity Audit Table (`B0–B7`)

| Baseline | Tier | Present? | Params Matched? | Budget Matched? | Tuning Fair? | Eval/HW Parity? | Status / Gap |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| **B0** No-Model Coarse LES | Floor | Yes | N/A | N/A | N/A | **GAP** (`[R1-SCI-006]`, `[017]`) | Add BOTH `B0_spectral` (`i k`) and `B0_centralFD` (`i k_tilde`) so `(S1)` dispersion is never masked! |
| **B1** Dynamic Smagorinsky MHD | T1 | Yes | N/A | N/A | **GAP** (`[R1-SCI-012]`) | **GAP** (`[R1-SCI-006]`, `[007]`) | Must lock exact Germano–Lilly averaging (planar/global), `C_s ≥ 0` clipping, and magnetic/cross-helicity variant. |
| **B2a** Unclipped Structural / Gradient-Mixed | T1 | Yes (`B2`) | N/A | N/A | — | — | Expected to blow up *a posteriori* — **cannot stand alone as `B2`!** |
| **B2b** **Dynamic Mixed Germano–Leonard + Clipped Dyn. Smag.** | **T1** | **NO** | N/A | N/A | **MISSING** | **MISSING** | **`BLOCKER` `[R1-SCI-004]`:** Required now that our model embeds Germano–Leonard (`#264`)! |
| **B3** 3D FNO-SGS (`2M–8M`) | T1 | Yes | Frontier (`32×–125×`) | **GAP** (`[R1-SCI-005]`) | **GAP** (budget too tight) | **GAP** (`[R1-SCI-006]`, `[011]`) | Budget allocates ~5–13 min/run incl. HPO — risk of undertrained strawman! |
| **B4** 3D UNet / CNextU-Net-SGS (`5M–20M`) | T1 | Yes | Frontier (`80×–320×`) | **GAP** (`[R1-SCI-005]`) | **GAP** | **GAP** | Same under-budgeting risk; clarify `CNextU-Net` vs `2611.01356` UNet. |
| **B5** 3D Swin / Looped Pre-LN (`5M–15M`) | T1 | Yes | Frontier | **GAP** (`[R1-SCI-005]`) | **GAP** | **GAP** | Separate Swin-SGS vs Looped Pre-LN (currently conflated in 1 row!). |
| **B6** `GENERIC-FNO-SGS` (`arXiv:2606.08343`) | T1 | Yes | **WRONG** (`2–4M` vs `70K` plateau!) | **SEVERE GAP** (`10×` train step!) | **GAP** | **GAP** (reservoir?) | **`BLOCKER` `[R1-SCI-004]`:** Give `B6` `e_sgs` reservoir access (or document why not), match sweep width (`~70K–512K`), and budget `10×` step cost! |
| **B7** Unconstrained $\mathrm{Cl}_{3,0}$ Neural Layer SGS | T1 Control | Yes | Matched | **GAP** | **GAP** | **MISSING GL PARITY!** | **`BLOCKER` `[R1-SCI-004]`:** Must receive identical `19/8/4/4` Germano–Leonard inputs + Stage-0 warm-start! Add `Abl-8` (v2 w/o GL). |

---

## E. Itemized Findings & Fix Directives (Ordered: `BLOCKER` -> `MAJOR` -> `MINOR`)

### [R1-SCI-001] Synchronize `ideation_proposal.md` With Authoritative `ARCHITECTURE_MATH_SPEC.md` (`#264`–`#265` Drift)
- **Severity:** `BLOCKER`
- **Category:** `CITATION / CONSISTENCY`
- **Owner:** `clean-ideate-lead`
- **Location:** `audits/ideation_proposal.md` §§1, 3.1, 3.2, 5.1, 5.2, 6, 7.2
- **Quoted Claim:** `Re = Rm ∈ {1000, 3000, 6000}` on `128³` (§5.1 line 109), `Re = 8000–10000` on `256³` (§5.1 line 112), `OOD Re = 10⁴` (§5.2 G2 line 122), `−∇·τ^u` & `ℙ(...)` & `B = I b` & `B⌋j` (§3.1 lines 52–62), **`90/90+` theorems (`75 Core + 15 Domain.MHD`) & "Triple-Kernel"** (§5.2 G5, §6).
- **Evidence:** Direct cross-read against `src/ARCHITECTURE_MATH_SPEC.md`:
  - `§0.2(1)–(2)`: Hamilton dual basis `B = -I b` (`(B₁,B₂,B₃)=(e₃₂,e₁₃,e₂₁)`), left contraction `j⌋B` (because `B⌋j ≡ 0` under Dorst convention!).
  - `§2.1–2.3`: Zero-FFT curl-potential `(S2a)` `curl_h(r Ψ_rev)` & curl-curl PSD `(S3)` `curl_h(ν_ω curl_h)`, canonical `r ≥ 0` gauge + `SafeSqrt`, Yoshizawa/Leonard cold-start `e_sgs,0`, and Germano–Leonard scale-similarity lift (`§3.1`).
  - `§6`: **`105` active theorems (`75 Core + 30 Domain.MHD` `B1–B9`/`B8b`)** across **Quad-Kernel** (`lean` + `nanoda` + `lean4checker` + `lean4lean`).
  - `§7.1`: Calibrated `Re_box = 413–1,653` (`128³`) and `3,142–4,189` (`256³`) — **stale `Re=6000` on `128³` has `k_max η_K = 0.35–0.39` (severe under-resolved thermalization!) and stale `Re=10000` on `256³` has `k_max η_K = 0.48–0.54`!**
- **Failure Mode:** Downstream `impl-exp-lead`, `triple-lean-lead`, and Round 2 auditors receive two contradictory design contracts (`Re=6000` vs `1257`, `B⌋j ≡ 0` vs `j⌋B`, `-∇·τ` vs `curl_h(rΨ)`, `90` vs `105` theorems, Triple vs Quad kernel).
- **Exact Fix Directive:** Update `audits/ideation_proposal.md` to mirror `ARCHITECTURE_MATH_SPEC.md` line-for-line on: (1) Hamilton dual basis & Dorst contraction `j⌋B`, (2) zero-FFT curl-potential `(S2a)/(S3)` + Germano–Leonard lift + `e_sgs,0` + `r ≥ 0`/`SafeSqrt` + Stage-0 warm-start, (3) calibrated DNS table (post-`R1-SCI-002`!), and (4) `105` theorems + Quad-Kernel wording.
- **Re-Verification Test:** Zero occurrences of `Re = 6000`/`8000–10000`/`10^4` for `128³`/`256³` DNS, zero occurrences of `B⌋j` as nonzero Lorentz force, and matching `105` active theorem count + `B1–B9`/`B8b` across both docs.

### [R1-SCI-002] Fix `3×`-Overstated `Re_λ`, Sub-Unity `k_max η_K`, and Resolved-Band R1 Forcing (`k_f ∈ [6,8] < k_c = 10`)
- **Severity:** `BLOCKER`
- **Category:** `ANTI-TOY / PHYSICS`
- **Owner:** `math-arch-lead` + `clean-ideate-lead`
- **Location:** `src/ARCHITECTURE_MATH_SPEC.md` §7.1 lines 360–369
- **Quoted Claim:** `u_rms ≈ 1.0, ε ≈ 0.15–0.25`; R1 `ν=η=5.0e-3` -> `Re_λ (~110)`, `k_max η_K = 1.20–1.45`; R3 `Pm=0.25` -> `Re_λ (90–145)`, `≥ 1.00`; OOD-1 `ν=1.5e-3` -> `Re_λ (~200–250)`, `1.01–1.35`; R1 `k_f ∈ [6,8]`, `k_c = 10`.
- **Evidence (Python exact check, `ε ∈ [0.15, 0.25]`):**
  1. **`Re_λ` formula bug (`3×` overstatement!):** In 3D isotropic turbulence with `|u|_rms = 1.0`, the 1D RMS velocity is `u' = u_rms / √3`, so `Re_λ = u'² √(15/(ν ε)) = (1/3) √(15/(ν ε))`:
     - ID R1: **`Re_λ = 41`** (not `110`) | ID R2: **`43`** (not `120`) | ID R3 `Pm=0.25`: **`47`**, `Pm=4`: **`23`** (not `90–145`!) | ID R4: **`37`** (not `95`).
     - OOD-1 (`256³`): **`Re_λ = 65–75`** (not `200–250`!) | OOD-2 `Pm=8`: **`32`**.
     *(The table accidentally plugged `u' = 1.0` = `|u|_rms = √3 = 1.73`, which would increase `ε ~ u³` by `5.2×` and collapse `k_max η_K` below `0.85`!)*
  2. **Borderline/failing `k_max η_K` at `ε = 0.25`:**
     - `R3 (Pm=0.25, ν=3.8e-3)`: **`k_max η_K = 0.91 < 1.0`** (`[0.91, 1.03]`).
     - `OOD-1 (ν=1.5e-3)`: **`k_max η_K = 0.92 < 1.0`** (`[0.92, 1.04]`).
     - `OOD-2 (Pm=0.125, ν=1.6e-3)`: **`k_max η_K = 0.96 < 1.0`** (`[0.96, 1.09]`).
  3. **R1 inverse-cascade forcing trap:** With `k_c = 10` on `32³` and `k_f ∈ [6, 8]`, **the helical forcing itself sits inside the resolved LES band**, NOT sub-grid — letting even purely dissipative `B1` see the injected `H_m` directly and muting the inverse-cascade SGS gap!
- **Failure Mode:** Reviewers in *PoP*/*JCP*/*PRF* spot the `3×` `Re_λ` error instantly; `Re_λ = 23–41` looks barely turbulent (low sub-grid energy fraction); and R1 fails to test true *unresolved→resolved* helical inverse cascade!
- **Exact Fix Directive:**
  1. Fix `Re_λ` definition explicitly (`u_rms` vs `u' = u_rms/√3`) and re-verify exact `k_max min(η_K, η_mag) ≥ 1.0` at worst-case `ε = 0.25` (bump `ν = 4.3e-3` for R3 `Pm=0.25`, `ν = 1.75e-3` for OOD-1 low-`ν`, `ν = 1.75e-3` for OOD-2 `Pm=0.125`; report exact `Re_λ` honestly — OR use `256³ → 32³` for higher-`Re_λ` ID/test runs if budget permits!).
  2. In **R1**, add an explicit **sub-grid/straddling helical forcing regime** (e.g., `k_f ∈ [11, 14]` on `128³→32³` or `256³→32³`, keeping `>2` octaves of inverse-cascade room `k ∈ [2, 10]`, plus exact `(ε_f, μ_1, σ_m, τ_f)` numbers!). Keep `k_f ∈ [6, 8]` only if labeled *transitional* forcing.
  3. Add a **P0 empirical turbulence gate**: verify `Re_λ`, `k_max min(η_K, η_mag) ≥ 1.0`, resolved→subgrid energy fraction **`f_sgs = ⟨E_sgs⟩/⟨E_tot⟩ ≥ 10%`**, and true DNS backscatter voxel fraction **`f_back ≥ 15%`** before launching full P1!
- **Re-Verification Test:** Recomputed Python table shows exact `u' = u_rms/√3` `Re_λ`, `k_max min(η_K, η_mag) ≥ 1.00` at `ε = 0.25` on ALL rows, and exact R1 forcing `(k_f, ε_f, μ_1)` with `k_f` forcing sub-grid inverse cascade.

### [R1-SCI-003] Define Exact `G1` Composite Formula, Weights, Normalization & Chaotic-vs-Phase Horizons
- **Severity:** `BLOCKER`
- **Category:** `FALSIFIABILITY`
- **Owner:** `clean-ideate-lead` + `math-arch-lead`
- **Location:** `audits/ideation_proposal.md` §5.2 line 121 (`G1`)
- **Quoted Claim:** *"Beats Dynamic Smagorinsky (B1) by `>= 25%` on composite spectral + $H_m$ inverse-cascade + $H_c$ flux error AND beats ALL neural baselines (B3–B7) by `>= 20%` (or `0%` blow-up where baselines diverge)"*
- **Evidence:** Zero mathematical equation, zero weights `w_i`, zero normalization/denominator, zero time-averaging window, and zero separation between short-horizon chaotic phase (`1–5 τ₀`) vs long-horizon statistical invariants (`20–100 τ₀`).
- **Failure Mode:** Un-auditable primary endpoint violating Rubric §3.1 — reviewers reject arbitrary post-hoc composite weighting, and pointwise velocity MSE after `~5–10 τ₀` is dominated by Lyapunov chaos rather than closure quality!
- **Exact Fix Directive:** Lock ONE exact pre-registered mathematical formula for `G1` inside `ideation_proposal.md` §5.2 and `ARCHITECTURE_MATH_SPEC.md` §7.2:
  1. **Primary chaotic-robust composite score `J_LES` (lower is better, evaluated over `t ∈ [2, 20] τ₀` on R1, R2, R3 and OOD-1/2):**
     $$J_{\mathrm{LES}} = w_E\, \mathcal{E}_{\log E_u} + w_B\, \mathcal{E}_{\log E_B} + w_{H_m}\, \mathcal{E}_{H_m} + w_{H_c}\, \mathcal{E}_{H_c} + w_j\, \mathcal{E}_{\mathrm{PDF}(|\mathbf{j}|)}$$
     with explicit equal or physics-motivated weights summing to `1` (e.g., `0.20, 0.20, 0.25, 0.20, 0.15`), exact formulas for each term:
     - $\mathcal{E}_{\log E_u} = \operatorname{mean}_{t, k \in [1, k_c]} |\log_{10}(E_u^{\mathrm{LES}}(k,t)/E_u^{\mathrm{DNS}}(k,t))|$ (plus $E_B$ analog; epsilon-floored at `1e-10 E_0`),
     - $\mathcal{E}_{H_m} = \operatorname{mean}_t |H_m^{\mathrm{LES}}(t) - H_m^{\mathrm{DNS}}(t)| / \max(|H_m^{\mathrm{DNS}}(0)|, \epsilon_H) + |\log_2(k_p^{\mathrm{LES}}(t)/k_p^{\mathrm{DNS}}(t))|$ (signed $H_m(k)$ + inverse-cascade spectral peak $k_p(t) = \sum k |H_m(k)| / \sum |H_m(k)|$),
     - $\mathcal{E}_{H_c} = \operatorname{mean}_t |H_c^{\mathrm{LES}}(t) - H_c^{\mathrm{DNS}}(t)| / E^{\mathrm{DNS}}(t)$ (normalized cross-helicity / Alfvénic alignment error),
     - $\mathcal{E}_{\mathrm{PDF}(|\mathbf{j}|)} = W_1(\log|\mathbf{j}|^{\mathrm{LES}}, \log|\mathbf{j}|^{\mathrm{DNS}}) + |\kappa_j^{\mathrm{LES}} - \kappa_j^{\mathrm{DNS}}| / \max(\kappa_j^{\mathrm{DNS}}, 3)$ (current-sheet intermittency & kurtosis!).
  2. **Mandatory Secondary Endpoints (reported separately, never blended into `J_LES`):** `1–5 τ₀` short-horizon phase-resolved relative $L^2$ velocity/magnetic error; **baseline survival rate** (`# non-diverged seeds / 5`); inverse-cascade flux $\Pi_{H_m}(k)$; and exact discrete conservation (`G2`).
  3. **Exact statistical win rule:** Beats `B1`, `B2b` by `>= 25%` (`J_LES^v2 ≤ 0.75 J_LES^best_classical`) AND beats every surviving `B3–B7` by `>= 20%` (or achieves `0/5` blow-ups where baseline suffers `>= 3/5` blow-ups), with paired two-sided `2^5` exact sign-flip permutation `p` (Holm–Bonferroni adjusted, noting minimum achievable exact 2-sided `p = 2/32 = 0.0625` for `n = 5`! **AHA — catch!** With `n = 5`, two-sided `2^5 = 32` exact sign-flip permutation can NEVER hit `p < 0.05` (`min p = 0.0625`)! Either switch to **`n = 6` seeds (`min p = 2/64 = 0.03125`)** or pre-register exact Student-$t$ / **one-sided** `p = 1/32 = 0.03125` + non-overlapping 95% CI — specify explicitly!).
- **Re-Verification Test:** Explicit closed-form `J_LES` equation + exact weights + `n = 5` one-sided vs `n = 6` two-sided permutation test math present identically in both docs.

### [R1-SCI-004] Eliminate Strawman Risk in `B2`, `B6`, and `B7` (Add `B2b` Dynamic Mixed, `B7` GL Parity, `Abl-8`, `B6` Scaling/Reservoir)
- **Severity:** `BLOCKER`
- **Category:** `BASELINE / PARITY`
- **Owner:** `clean-ideate-lead` + `math-arch-lead`
- **Location:** `audits/ideation_proposal.md` §4 lines 83, 87–88, 90–97; `src/ARCHITECTURE_MATH_SPEC.md` §7.2 line 379
- **Quoted Claim:** `B2` = `"Cross-Helicity & Gradient-Mixed Structural Closure"` (role: `"without B2's a-posteriori finite-time blow-up"`); `B6` = `"GENERIC-FNO-SGS (~2M–4M params)"`; `B7` = `"Unconstrained Clifford Cl_{3,0} Neural Layer SGS (matched params to our v2!)"`.
- **Evidence:**
  1. **Germano–Leonard confounding (`#264`):** Our model embeds exact Germano–Leonard scale-similarity `L^u_Germ, L^E_Germ` inside `(S2a)` AND warm-starts from it. Comparing against an unclipped exploding `B2` (no **clipped Dynamic Mixed Germano–Leonard + Dynamic Smagorinsky `B2b`**!) and a **`B7`** that does NOT receive the exact same `19/8/4/4` Germano–Leonard inputs + Stage-0 warm-start confounds the headline claim!
  2. **`GENERIC-FNO` (`arXiv:2606.08343`) verified mismatch:** The published paper sweeps `17K–1.1M` params (**plateauing `~70K`** — NOT `2M–4M`!) and explicitly reports **`~4.4×` inference / `~10×` training-step overhead** due to exact variational derivatives. Also, without an `e_sgs` reservoir channel, `B6` cannot conserve total energy while dissipating resolved turbulent energy!
- **Failure Mode:** Top-venue reviewers instantly dismiss a win over unclipped exploding `B2`, a feature-starved `B7`, or an over-parameterized/under-trained/reservoir-less `B6` as rigged baselines.
- **Exact Fix Directive:**
  1. Split `B2` into **`B2a`** (pure unclipped structural/gradient/scale-similarity — demonstrating expected instability) AND **`B2b`** (**Dynamic Mixed Germano–Leonard + Clipped Dynamic Smagorinsky**, Müller–Carati 2002 / Kessar et al. 2016 — our true classical opponent in `G1`!).
  2. Give **`B7`** (`Unconstrained Cl_{3,0}`) the **exact same `19/8/4/4` Germano–Leonard input tensor**, same Stage-0 backscatter warm-start, same `K_unroll`, and same `e_sgs` input/output signature (also confirm whether `B3–B5` optionally receive `L^u_Germ, L^E_Germ` or explain strictly raw-field vs lifted feature parity!).
  3. Add **`Abl-8` (Metriplectic $\mathrm{Cl}_{3,0}$ v2 WITHOUT Germano–Leonard lift)** to cleanly decompose total gain into `[Germano–Leonard feature lift]` vs `[Metriplectic Cl_{3,0} reservoir + Skew-RRK2]`.
  4. Align **`B6`** (`GENERIC-FNO-SGS`) to **`~70K–512K` params** (matching the paper's plateau + our `64–256 KB` tier!), give `B6` the identical `e_sgs` reservoir state so decaying/forced MHD is thermodynamically fair, and explicitly budget its `~10×` training-step overhead!
  5. Separate `B5` into **3D Swin-SGS** vs **Looped Pre-LN** (or pick one as `B5` and keep `+LayerNorm` as `Abl-1`, avoiding ambiguity).
- **Re-Verification Test:** `B2a`, `B2b`, `B6` (`70K–512K` + `e_sgs` + budgeted step cost), `B7` (GL parity), and `Abl-8` explicitly specified in both docs.

### [R1-SCI-005] Fix Severe Disk-Storage & Wall-Clock Compute Underestimates (`47–425 GB` Disk; `B3–B7` Undertraining Risk)
- **Severity:** `BLOCKER`
- **Category:** `BUDGET`
- **Owner:** `clean-ideate-lead`
- **Location:** `audits/ideation_proposal.md` §7.2 lines 168–173, §8 line 183
- **Quoted Claim:** `~14–18 GB total disk`; `P1` DNS = `1.2–1.8 hr` (`2.4–3.6 GPU-hr`) for `240×128³ + 24×256³ + 12×100τ₀`; `P2` Baselines = `2.0–2.8 hr` (`4.0–5.6 GPU-hr`) for ALL 8 baselines × `5` seeds + val-only HPO.
- **Evidence (Exact Python Arithmetic):**
  1. **Disk Overflow on `100 GB` `vast` disk:**
     - `240 traj × 100 snaps × 15 fp32 fields (u, b, τ^u_sym, E) × 32³ × 4 B =` **`47.19 GB`** (even `12` fields = `37.75 GB`, NOT `14–18 GB`!).
     - `24 OOD traj × 100 snaps × 15 fp32 × 64³ × 4 B =` **`37.75 GB`** → subtotal **`84.9 GB`** (+ OS/PyTorch/checkpoints/logs ≈ **`105–115 GB` > `100 GB` disk!!**).
     - And if `240` ID trajectories also saved `64³`, that's **`377.5 GB` (`4.2×` over `100 GB`!)**.
  2. **DNS GPU-Hr Underestimate (`cand_b` used `10 τ₀`, proposal doubled to `20 τ₀` without doubling time!):**
     - `240 × 128³ × 20 τ₀ @ 30 s/traj = 2.00 GPU-hr`
     - `24 × 256³ × 20 τ₀ @ 210 s/traj = 1.40 GPU-hr` (**`4.67 GPU-hr` if 3/2-padded!**)
     - `12 × 128³ × 100 τ₀ @ 150 s/traj = 0.50 GPU-hr`
     - **Total = `3.90 GPU-hr` FP32** (exceeds `2.4–3.6` upper bound with zero retry/margin; **`7.2 GPU-hr`** if 3/2-padded!).
  3. **Severe `B3–B7` Undertraining / Budget Trap:**
     - `5` heavy unrolled 3D neural baselines (`B3–B7`) × `5` seeds = **`25` runs** (`45` runs with just 4 HPO trials each!).
     - At `4.0–5.6 GPU-hr`, that allows only **`9.6–13.4 min/run` (0 HPO)** or **`5.3–7.5 min/run` (4 HPO trials)** — including `K_unroll = 8–16` through a 3D pseudospectral solver AND `B6`'s verified **`~10×` training-step overhead**!
- **Failure Mode:** Either `100 GB` disk fills mid-P1 (killing the box & wasting budget), OR `B3–B7` get starved to ~5 min/run (instant strawman rejection!), OR P1+P2 blows straight past `$50`!
- **Exact Fix Directive:**
  1. Provision **`--disk 200` GB** (`+$0.028/hr`, `$0.30` total for 11h!) **AND** store `float16`/`bfloat16` or **`32` snapshots/traj** (instead of `100` — still `Δt_snap ≈ 0.6 τ₀`, plenty for `K_unroll` + `20 τ₀` stats!) or compute SGS targets on-the-fly from `64³` `u, b` where possible — bringing total dataset cleanly to **`15–28 GB`**, keeping `240` ID strictly at `32³` (`64³` ONLY for `24` OOD + e.g. `10` ID cross-check!). Print exact `bytes = N_traj × N_snaps × N_ch × N³ × b` arithmetic in §7.2!
  2. Recompute P1 DNS using **exact `20 τ₀` (and forced/decaying horizon from `R1-SCI-009`)**, locking `2/3`-rule (no 3/2-pad) -> **`~4.0–4.5 GPU-hr`**, plus P0 micro-benchmark measuring real `ms/step` on H100!
  3. **Rebalance P2 budget honestly** (e.g., trim `B3–B5` to realistic matched H100 budgets: `B3` FNO `0.5–1.5M`, `B4` UNet `1–4M`, `B5` Swin/Pre-LN `1–3M`, `B6` `GENERIC-FNO` `70K–256K` w/ verified step cost, OR allocate `6–8 GPU-hr` = `3–4 hr` wall on `2× H100` = **`$10–$13`** and explicitly keep `n = 5` seeds on primary runs + `3` val-only HPO trials per baseline using `1×` short-horizon pilot budget, verified to stay strictly **`<= $45` total** incl. `>= 30%` reserve!).
- **Re-Verification Test:** Explicit byte-count formula `< 0.5 × disk_GB`; exact `GPU-hr × $/GPU-hr` arithmetic for P0–P5; per-run `min/run`, `epochs`, `K_unroll`, and `steps` listed for every baseline `B3–B7` and staying strictly `<= $48` hard stop (`<= $38` nominal).

### [R1-SCI-006] Unknown-Unknown #1: Central-FD `i k_tilde` Causes `53%–57%` Dispersion Error at `k_c` Between `(S1)` and Spectral DNS Ground Truth
- **Severity:** `BLOCKER`
- **Category:** `PHYSICS / PARITY`
- **Owner:** `math-arch-lead`
- **Location:** `src/ARCHITECTURE_MATH_SPEC.md` §2.1 lines 133–139
- **Quoted Claim:** *"every stage `(S1)–(S4)` uses the EXACT SAME discrete periodic central-difference operator... `k_tilde_a = sin(k_a Δ)/Δ`"*
- **Evidence (Python Exact Calculation):**
  - On `32³` (`k_c = 10`, `Δ = 2π/32`): **`k_tilde / k = sin(10·2π/32)/(10·2π/32) = 0.471` (`-52.9%` wavenumber/phase-speed distortion!)**
  - On `64³` (`k_c = 21`, `Δ = 2π/64`): **`k_tilde / k = 0.428` (`-57.2%` distortion!)**
  - Meanwhile, the high-resolution `128³`/`256³` DNS ground truth uses **exact spectral `i k`** (where `k_max = 42` means at `k = 10`, `sin(10·2π/128)/(10·2π/128) = 0.960`, only `4%` error vs `53%` on `32³`!).
- **Failure Mode:** `(S1)`'s resolved ideal MHD dynamics on `32³` & `64³` suffer huge **53%–57% Alfvén-wave & advection phase-speed lag** across `k ∈ [5, k_c]`. The SGS closure wastes capacity correcting finite-difference discretization error instead of true sub-grid physics — and if `B0`/`B1` use spectral `i k` while v2 uses `i k_tilde` (or vice versa), it breaks apples-to-apples comparison!
- **Exact Fix Directive:** Choose ONE of two clean fixes and document explicitly:
  - **(Preferred — Cleanest Physics):** Use **exact spectral `i k`** in `(S1)` (and `(S2b)`/`(S4)`) AND compare `P0` `div_h` vs exact spectral `div`: keep **unified `curl_h`** inside `(S2a)/(S3)` ONLY if projected cleanly **OR** use exact spectral `curl` in `(S1)/(S2b)/(S4)` + a `4th/6th`-order compact/skew periodic FD stencil (`k_tilde/k = (8/6)sin(kΔ) - (1/6)sin(2kΔ)`! Let's note: at `k_c = 10/32` a 4th-order skew central FD jumps from `0.471` to **`0.768`**, 6th-order to **`0.886`**, while remaining **100% skew-symmetric, 0-FFT, `div_h(curl_h f) ≡ 0` exact over `Int`/`RatQ` in Lean `B1–B8`**, needing only a `2–3`-voxel SMEM halo!).
  - **(Alternative if keeping 2nd-order `D_a`):** Force **ALL** `B0–B7` baselines onto identical `i k_tilde` `(S1)`, explicitly train against the filtered-DNS effective residual, AND add a **`B0_spectral` (`i k`)** reference curve so reviewers see exact discretization dispersion vs true SGS physics!
- **Re-Verification Test:** Documented `(S1)` stencil order + exact `k_tilde(k_c)/k_c` ratio (`≥ 0.85` if upgraded, or explicit `B0_spectral` vs `B0_FD` ablation & matching baseline operator locked across `B0–B7`).

### [R1-SCI-007] Unknown-Unknown #2: Ambiguous DNS→LES Filter vs Anisotropic Binomial $\mathcal{G}$ & Un-dealiased `(S2a)/(S3)` Products
- **Severity:** `BLOCKER`
- **Category:** `PHYSICS / PARITY`
- **Owner:** `math-arch-lead` + `clean-ideate-lead`
- **Location:** `audits/ideation_proposal.md` §3.1 line 61; `src/ARCHITECTURE_MATH_SPEC.md` §2.3 lines 169–176, §3.1 line 209
- **Quoted Claim:** `"explicit sharp spectral / Gaussian low-pass LES filter"` (`ideation_proposal.md`); binomial `G = (1/4, 1/2, 1/4)^⊗3` (`ARCHITECTURE_MATH_SPEC.md`).
- **Evidence (Python Exact Calculation):**
  - `G(k_c=10)` on `32³`: **`0.309` (axis) vs `0.360` (diagonal)** — `16.5%` cubic anisotropy! On `64³` (`k_c=21`): **`0.264` (axis) vs `0.322` (diagonal)** — `14.6%` attenuation shift from `32³` to `64³`!
  - If DNS→LES uses a **sharp spectral** cutoff (`k_c = 10`), the composition `sharp ∘ binomial` breaks the exact Germano–Leonard identity (`L = T - G(τ)` assumes commuting filters) AND `r·Ψ_rev` / `curl_h(ν_ω curl_h u)` in physical space (`(S2a)/(S3)`) generate aliased modes at `k > k_c = 10` (up to `k_Nyq = 16`, where `i k_tilde` vanishes at exact Nyquist `16`!).
- **Failure Mode:** Aliasing pile-up at `k ∈ [11, 16]` contaminates `E(k)` spectra & `J_LES`, subtle `32³→64³` test-filter drift breaks zero-shot claims, and `B2b` (Dynamic Mixed) sees an inconsistent Germano identity!
- **Exact Fix Directive:**
  1. Lock **ONE explicit DNS→LES filter** across both docs (e.g., `2/3`-dealiased sharp spectral truncation `k_c = 10` on `32³` / `k_c = 21` on `64³`, OR Gaussian `exp(-k²Δ²/24)` truncated at `k_c` — and state explicitly that $\mathcal{G}$ is a *discrete test filter* approximating Gaussian width $\hat{\Delta}=\sqrt{2}\Delta$, NOT identical to sharp `k_c`, matching `B2b` identically!).
  2. Specify exact post-step `2/3`-ball dealiasing policy for `(S2a)/(S3)` (either apply `P_{2/3}` inside `(S4)` or verify Nyquist/super-`k_c` energy fraction `< 1%` in `P0` and prove `div_h` + `E_tot` invariance under `P_{2/3}` — note `P_{2/3}` is an orthogonal projection so it commutes with `D_a`, preserves `div_h = 0`, and never increases `E`, though exact `ΔE` must be logged or kept strictly in `S4`!).
- **Re-Verification Test:** Single unambiguous DNS→LES filter formula + exact super-`k_c` aliasing policy synchronized across both docs.

---

### [R1-SCI-008] Missed Adjacent 2026 Prior Art: Chekroun & McWilliams (`arXiv:2608.06606`)
- **Severity:** `MAJOR`
- **Category:** `NOVELTY / CITATION`
- **Owner:** `clean-ideate-lead`
- **Location:** `audits/ideation_proposal.md` §2 line 35; `audits/cand_b_plasma.md` §1.2
- **Quoted Claim:** *"Zero prior work combines ... reversible-backscatter ⊥ PSD-dissipation reservoir ... for 3D MHD LES!"*
- **Evidence (Verified Live `search_web`):** **Chekroun & McWilliams (Aug 2026), [`arXiv:2608.06606`](https://arxiv.org/abs/2608.06606)** — *"A Symplectic Theory of Turbulence Closure: Hidden Reservoir Dynamics, Endogenous Stochastic Transport, and Kraichnan Dual Cascades"* couples resolved flow fields to a **prognostic hidden reservoir** with **Poisson-orthogonal constrained Hamiltonian exchange** reproducing **inverse cascades** with online stability (2D / $\beta$-plane turbulence).
- **Failure Mode:** It is NOT a direct collision (`NK-1` does not fire: 2D hydro vs 3D resistive helical MHD $\mathrm{Cl}_{3,0}$ metriplectic PSD bracket + Skew-RRK2 + Germano–Leonard + Lean 4), **but** omitting it makes reviewers think we skipped 2026 literature on "reservoir + skew-symmetric inverse-cascade closures"!
- **Exact Fix Directive:** Cite `arXiv:2608.06606` explicitly in `ideation_proposal.md` §2/§3.2 and `cand_b_plasma.md` §1.2, adding a 1-sentence sharp contrast table row (2D hydro symplectic stochastic reservoir vs 3D resistive helical MHD $\mathrm{Cl}_{3,0}$ $\mathrm{Pin}(3)$-equivariant metriplectic reversible+PSD split + deterministic zero-Newton Skew-RRK2 + quad-kernel Lean 4 non-blow-up).
- **Re-Verification Test:** `arXiv:2608.06606` cited and contrasted accurately in `ideation_proposal.md`.

### [R1-SCI-009] Unknown-Unknown #3: `50–100 τ₀` *Decaying* MHD Rollouts Test Linear Viscous Decay, Not Nonlinear Turbulence
- **Severity:** `MAJOR`
- **Category:** `ANTI-TOY / PHYSICS`
- **Owner:** `clean-ideate-lead` + `math-arch-lead`
- **Location:** `audits/ideation_proposal.md` §5.1 line 114, §5.2 G2
- **Quoted Claim:** `OOD-3: 12 trajectories (3 per regime) rolled out online to 50×–100× τ₀` (applied across decaying regimes R3, R4 and possibly R1/R2).
- **Evidence:** At `E(0) ≈ 1.0`, `ε ≈ 0.15–0.25`, and `ν = 4.5–6.0e-3`, unforced decaying MHD exhausts its turbulent energy by **`t ≈ 10–15 τ₀`**. From `t = 20–100 τ₀`, `Re(t) → 0` and fields undergo simple linear Stokes/Ohmic decay — meaning `0%` blow-up on `OOD-3` decaying runs is trivially easy!
- **Failure Mode:** Reviewers note that `100 τ₀` decaying stability proves very little about sustained nonlinear turbulence closure stability.
- **Exact Fix Directive:** Make `OOD-3` **`50–100 τ₀` FORCED statistically steady turbulence** (for R1, R2, R3 — specifying exact forcing power `P_in` and tracking Lean `B8b` forced energy budget!), while evaluating **decaying R4 (and decaying R1/R3)** strictly over the active turbulent window **`E(t)/E(0) ≥ 0.05` (~`8–15 τ₀`)**!
- **Re-Verification Test:** `OOD-3` distinguishes forced steady `50–100 τ₀` (active `Re_λ`) vs decaying active window `E(t)/E(0) ≥ 0.05`.

### [R1-SCI-010] Imprecise Competitor & Specialist Citations (`GENERIC-FNO`, `Brizard 2025`, `Kacmaz & Huerta`, `cand_b` Seeds)
- **Severity:** `MAJOR`
- **Category:** `CITATION`
- **Owner:** `clean-ideate-lead`
- **Location:** `audits/ideation_proposal.md` §2 line 44, §4 lines 85–87; `audits/cand_b_plasma.md` §1.2 line 46, §3.3 lines 159–160
- **Evidence (Verified Live `search_web`):**
  1. `GENERIC-FNO` (`arXiv:2606.08343`): proposal writes `"~2M–4M params"` — actual paper sweeps **`17K–1.1M` (plateaus `~70K`)** across 4 scalar/mixed PDEs, at **`~4.4×` inference / `~10×` training-step overhead**!
  2. `cand_b_plasma.md` line 46: `"Brizard, Hirvijoki, Burby (2025)"` — **UNVERIFIED** (verified their 2020/`arXiv:2203.08464` collisional gyrokinetic metriplectic work instead!). Remove or replace with verified `arXiv:2203.08464`!
  3. `Kacmaz & Huerta` (`arXiv:2611.01356`): posted **Oct 31, 2026** (note exact date); explicitly clarify their `128³` dataset (**3D resistive MHD**) vs *The Well* **compressible** MHD comparison.
  4. `cand_b_plasma.md` §3.3 uses `"300 × 128³ + 20 × 256³"` and `"×3 seeds each"` for baselines, contradicting `ideation_proposal.md`'s `"240 × 128³ + 24 × 256³ + 12 × 100 τ₀"` and `"n=5 seeds"`.
- **Failure Mode:** Any factual error on our closest 2026 competitor (`GENERIC-FNO`) or an unverified citation damages credibility immediately.
- **Exact Fix Directive:** Correct all 4 items cleanly and mark `cand_b_plasma.md` superseded where `ideation_proposal.md` is authoritative.
- **Re-Verification Test:** Zero unverified citations; exact `GENERIC-FNO` specs (`17K–1.1M`, plateau `~70K`, `4.4×/10×` overhead) reflected in §4.

### [R1-SCI-011] Clarify `G3` Timing Boundary (`128K/256K` Dense `16–32 µs`) & `G4` Closed-Form Tier (`MHD-512B` vs `MHD-4K`)
- **Severity:** `MAJOR`
- **Category:** `PARITY / HYPE`
- **Owner:** `clean-ideate-lead` + `math-arch-lead`
- **Location:** `audits/ideation_proposal.md` §1 lines 22–23, §5.2 `G3`/`G4` lines 123–124; `src/ARCHITECTURE_MATH_SPEC.md` §5.2 line 319
- **Evidence:**
  1. `ARCHITECTURE_MATH_SPEC.md` §5.2 states dense FP32 `MHD-128K/256K` takes **`16–32 µs`**, exceeding `G3`'s **`≤ 15 µs`** gate (only `MHD-512B..64K` or rank-factored `r ≤ 16` hits `3–15 µs`!).
  2. `G3` compares **closure-only `(S2a)+(S3)`** `sm_90` (`≤ 15 µs`) against `"PyTorch UNet/FNO/Swin"` (`50×–2,000×`) and `"DNS"` (`≥ 10×`) — must distinguish **(a)** *closure-only* speedup vs PyTorch closures (same `32³` boundary!), **(b)** *full LES step* (incl. `(S1)`/`(S2b)`/`(S4)` FFTs!) vs *full DNS step* speedup (`128³`/`256³`)!
  3. `G4` says `"explicit closed-form <= 4 KB anisotropic closure beating B1"` — yet `MHD-4K` (`3,984 B`) is a **neural weight tier**, while **`MHD-512B` (`128` floats)** is the **closed-form symbolic formula**!
- **Failure Mode:** Conflicting gate math lets `G3` appear "passed" on `MHD-64K` while quoting `MHD-256K` accuracy, or exaggerates closure-only speedup as end-to-end LES speedup!
- **Exact Fix Directive:** Lock `G3` to the **exact same model tier** used in `G1` (either rank-factored `≤ 15 µs` OR report exact Pareto `(G1_score, latency_µs)` per tier), report **both** closure-only AND end-to-end step speedups, and specify `G4` closed-form symbolic test on `MHD-512B` (exact `LaTeX` equations emitted by Stage 3 on `train`/`val` only — zero test leakage!).
- **Re-Verification Test:** Single tier-matched `(G1, G3)` reporting rule + separate end-to-end LES-vs-DNS speedup row + `MHD-512B` symbolic vs `MHD-4K` neural clearly distinguished.

### [R1-SCI-012] Add Explicit Falsification Sentence & Lock Exact `B1`/`B2b` Classical Algorithms
- **Severity:** `MAJOR`
- **Category:** `FALSIFIABILITY / BASELINE`
- **Owner:** `clean-ideate-lead`
- **Location:** `audits/ideation_proposal.md` §4 lines 82–83, §5.2
- **Evidence:** Proposal lacks a single explicit Rubric §3.1 kill sentence (*"Our central claim is FALSIFIED if..."*) and leaves `B1` (`Dynamic Smagorinsky`) and `B2b` (`Dynamic Mixed`) averaging/clipping/magnetic-EMF details unspecified (e.g., global volume vs planar Germano–Lilly least-squares; exact Yokoi/Müller–Carati cross-helicity magnetic diffusivity term).
- **Failure Mode:** Ambiguous classical baselines create tuning/reporting wiggle room; missing kill sentence violates Rubric §3.1.
- **Exact Fix Directive:** Add a boxed **"Pre-Registered Central Falsification Criterion"** in §5.2 (citing `J_LES`, `B1`/`B2b`/`B3–B7`, exact `n`, `p`-threshold, and CI rule) and specify exact Germano–Lilly volume-averaged + clipped `C_s ≥ 0` equations for `B1` and `B2b` (plus `B2b`'s exact scale-similarity blend!).
- **Re-Verification Test:** Explicit falsification sentence + exact `B1`/`B2b` equations present in §4/§5.2.

### [R1-SCI-013] Unknown-Unknown #4: IC-Level DNS Rejection Bias & Train-Only Normalization Check
- **Severity:** `MAJOR`
- **Category:** `PARITY / LEAKAGE`
- **Owner:** `math-arch-lead` + `clean-ideate-lead`
- **Location:** `src/ARCHITECTURE_MATH_SPEC.md` §7.1 line 371, §2.3 line 185
- **Quoted Claim:** *"any candidate trajectory whose measured `min_t k_max min(η_K, η_mag) < 1.0` is automatically rejected and re-calibrated with slightly larger `(ν, η)`"*; `ε_r = 1e-6 U_rms`.
- **Evidence:** Dropping individual trajectories that exhibit extreme current-sheet dissipation spikes (`ε` peaks) selectively removes the **hardest intermittent ICs** from R3/OOD-1, biasing the test set!
- **Failure Mode:** Subtle survivorship bias on intermittent turbulence; `U_rms` undefined (`train` vs per-snapshot vs `test`).
- **Exact Fix Directive:** Calibrate `(ν, η)` at the **regime level** (never drop/filter individual test ICs; if a regime fails in P0, bump `(ν, η)` for the *entire* regime and regenerate all ICs cleanly!). Lock `U_rms` in `ε_r` (and any `ε_Δ, ε_ν, ε_η` floors) strictly to fixed constants or `train`-split-only scalars logged in the split manifest.
- **Re-Verification Test:** Regime-level-only calibration rule + `train`-only `U_rms` floor written in §7.1/§2.3.

### [R1-SCI-014] `P5` Reserve Math Error (`22.7–25%` < Claimed `>= 30%`) & Missing Stage-0 Warm-Start / HPO Accounting
- **Severity:** `MAJOR`
- **Category:** `BUDGET`
- **Owner:** `clean-ideate-lead`
- **Location:** `audits/ideation_proposal.md` §7.2 line 172
- **Quoted Claim:** `"P5. Audit R1→R2 Fix & Re-Run Reserve (>= 30% buffer): 2.0–2.5 hr / 8.0–11.0 hr total"`.
- **Evidence:** `2.0 / 8.0 = 25.0%` and `2.5 / 11.0 = 22.7%` of total budget (even relative to `P0–P4`: `2.5 / 8.5 = 29.4% < 30%`!). Stage-0 backscatter warm-start + validation-only HPO trial counts are also uncosted.
- **Exact Fix Directive:** Fix percentage labeling cleanly to match actual arithmetic (`>= 30%` of `P0–P4` compute = `>= 23.1%` of total, OR raise `P5` explicitly) and itemize Stage-0 warm-start + HPO trial costs inside `P2`/`P3`!
- **Re-Verification Test:** Exact `P5 / (P0..P4)` and `P5 / Total` percentages match the table numbers strictly.

---

### [R1-SCI-015] Add Missing Canonical Cross-Helicity & 2026 Clifford Sheaf Citations
- **Severity:** `MINOR`
- **Category:** `CITATION`
- **Owner:** `clean-ideate-lead`
- **Location:** `audits/ideation_proposal.md` §4, `audits/cand_b_plasma.md` §§1.1, 1.4
- **Exact Fix Directive:** Cite **Nobumitsu Yokoi / Akira Yoshizawa** cross-helicity MHD closure theory (directly foundational to R2 & `γ_emf`), and briefly note 2026 Clifford Sheaf NNs alongside `Brandstetter 2023` / `Zhdanov 2024` as mainstream geometric-algebra baselines.
- **Re-Verification Test:** Added in references / §1.1 & §4.

### [R1-SCI-016] Minor Cleanup Notes on Rejected Candidates A & C
- **Severity:** `MINOR`
- **Category:** `CITATION`
- **Owner:** `clean-ideate-lead`
- **Location:** `audits/cand_a_qec.md` line 49/61; `audits/cand_c_quantum.md` line 88
- **Exact Fix Directive:** Keep `cand_a` footnote warning on `[[72,12,6]]` `0.0048` (6-round vs per-cycle); leave `cand_c` `E_ext = -327.2471 Ha` tagged `[VERIFY EXACT ID]` (never copy it into the final paper unless verified!). Note `arXiv:2611.18840` *did* verify as Raikos et al. Kagome 768-site (`tachys`) on cross-check.
- **Re-Verification Test:** No unverified rejected-candidate numbers leaked into `ideation_proposal.md` or manuscript.

### [R1-SCI-017] Add `B0_spectral` vs `B0_centralFD` Control & P0 Sub-Grid/Backscatter Fraction Gate
- **Severity:** `MINOR`
- **Category:** `PHYSICS / PARITY`
- **Owner:** `math-arch-lead` + `clean-ideate-lead`
- **Location:** `audits/ideation_proposal.md` §7.2 `P0`
- **Exact Fix Directive:** In `P0`, log (i) `B0_spectral` vs `B0_centralFD` error separation, (ii) `f_sgs = ⟨E_sgs⟩/⟨E_tot⟩`, (iii) exact DNS backscatter voxel fraction `f_back = P(Π_sgs < 0)`, and (iv) exact H100 `ms/step` of DNS, `B3–B7`, and v2 so P1–P4 ETAs are empirically calibrated before spending `> $2`!
- **Re-Verification Test:** Added as explicit `P0` exit criteria.

### [R1-SCI-018] Zero-Hype & Consistency Wording Tightening
- **Severity:** `MINOR`
- **Category:** `HYPE / CONSISTENCY`
- **Owner:** `clean-ideate-lead`
- **Location:** `audits/ideation_proposal.md` §§1, 2, 5.2, 6
- **Exact Fix Directive:** Apply Section F rewrite table below.
- **Re-Verification Test:** Zero unmatched superlatives or Triple/Quad mismatches in `ideation_proposal.md`.

---

## F. Mandatory Claim-Tightening / Rewrite Table

| Original Wording (`ideation_proposal.md`) | Problem | Approved Scoped Replacement |
| :--- | :--- | :--- |
| `"first ... Metriplectic Cl_{3,0} Neural Sub-Grid Closure"` (§1) | Unhedged `"first"` | `"to our knowledge, the first ..."` (scoped to 3D incompressible resistive MHD online LES, contrasting `GENERIC-FNO` `arXiv:2606.08343` & Chekroun–McWilliams `arXiv:2608.06606`) |
| `"50×–2,000× faster than PyTorch 3D UNet/FNO/Swin, >= 10× faster than DNS"` (§1) | Conflates closure-only vs full end-to-end LES-step speedup! | `"50×–2,000× faster closure-only evaluation than uncompiled PyTorch 3D UNet/FNO/Swin on 32³ (with full end-to-end LES-step vs DNS speedup reported separately)"` |
| `"Triple-Kernel Lean 4 ... 90/90+ theorems"` (§1, §5.2, §6) | Stale vs `ARCHITECTURE_MATH_SPEC.md` (`105` active, 4 kernels!) | `"Quad-Kernel Lean 4 (lean 4.14.0 + nanoda + lean4checker + lean4lean), 105 active theorems (75 Core + 30 Domain.MHD B1–B9/B8b)"` |
| `"Re = 6000 on 128³"`, `"Re = 8000–10000 on 256³"`, `"Re_λ = 90–145 / 200–250"` | Under-resolved DNS + `3×` `Re_λ` formula bug! | Replace with post-`R1-SCI-002` calibrated values (`k_max min(η_K, η_mag) ≥ 1.0` at `ε = 0.25`) and exact `u' = u_rms/√3` `Re_λ`. |
| `"SOTA victory ... >= 10× fewer params"` (§1, §5.2) | Vague `"victory"` without `J_LES` formula | Reference exact pre-registered `J_LES` formula (`R1-SCI-003`) & exact `(G1, G3)` tier parity (`R1-SCI-011`). |
