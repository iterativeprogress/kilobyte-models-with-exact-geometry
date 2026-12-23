# Round 1 Mathematical Soundness, Experimental Rigor & Quad-Kernel Lean 4 Audit Report

- **Auditor:** `ad-r1-math` (Round 1 Mathematical Soundness, Experimental Rigor & Trap-Bank Auditor)
- **Reports To:** `@audit-design-lead`
- **Audited Artifacts (`#251`, `#267`, `#271`, `#274`):**
  - `/Users/gavin/Desktop/deducing/src/ARCHITECTURE_MATH_SPEC.md` (`386` lines, master spec)
  - `/Users/gavin/Desktop/deducing/src/lean_theorem_spec.md` (`1,649` lines, `105` active Core + MHD signatures)
  - `/Users/gavin/Desktop/deducing/audits/ideation_proposal.md` (`193` lines)
  - Cross-checked: `/Users/gavin/Desktop/deducing/src/math_dynamics_v2.md` (`368` lines), `/Users/gavin/Desktop/deducing/src/math_symmetry_v2.md` (`595` lines), `/Users/gavin/Desktop/deducing/src/math_compiler_v2.md` (`689` lines)
- **Numerical Verification Scripts (Scratch, Read-Only):**
  - [verify_r1_math.py](file:///Users/gavin/.gemini/antigravity/brain/e8409ca0-60a1-4a72-836f-67ca4ef2d348/scratch/verify_r1_math.py)
  - [verify_r1_math_part2.py](file:///Users/gavin/.gemini/antigravity/brain/e8409ca0-60a1-4a72-836f-67ca4ef2d348/scratch/verify_r1_math_part2.py)
  - [verify_r1_math_part3.py](file:///Users/gavin/.gemini/antigravity/brain/e8409ca0-60a1-4a72-836f-67ca4ef2d348/scratch/verify_r1_math_part3.py)
- **Verdict:** **`REVISE — 9 BLOCKERs, 5 MAJORs, 4 MINORs`** *(Hard stop before `[DESIGN-GO]`; every BLOCKER has an exact drop-in fix so 0 compute is wasted.)*
- **Counts:** **`BLOCKER: 9`** | **`MAJOR: 5`** | **`MINOR: 4`**

---

## 1. Gate Scorecard (`G1`–`G6`)

| Gate | Status | Blocking / Major IDs | One-Line Justification |
| :--- | :---: | :--- | :--- |
| **G1: $\mathrm{Cl}_{3,0}$ Algebra & Representations** | **`PARTIAL`** | `R1-M-02` (`BLOCKER`), `R1-J-04` (`MAJOR`) | Master spec Table 1.1/1.2 & Lean 8D `Cl30` pass `100%` (0 mismatches), **but** `math_dynamics_v2.md:33` flips `j = -∇⌋B` and `ideation_proposal.md:54–55` writes zero-valued Dorst `B⌋j`/`B⌋u`. |
| **G2: Metriplectic / GENERIC, Operator Split & Drift Fix** | **`FAIL`** | `R1-M-02`, `R1-M-03`, `R1-M-08` (`BLOCKER`); `R1-J-01`, `R1-J-03` (`MAJOR`) | Unified `i k_tilde` in `(S1)` gives `52.9%–57.2%` phase-speed error at `k_c`, `O(1)` `div_FD` mismatch vs spectral DNS (`1.334`), and `5.7%` silent `[N/3, N/2]` pile-up (`3.0%` dead Nyquist); `Δ` contradicts `1.60×` across docs. |
| **G3: Cayley / Boris / Reduction Well-Posedness** | **`FAIL`** | `R1-M-04`, `R1-M-07`, `R1-M-08` (`BLOCKER`); `R1-J-02` (`MAJOR`) | Floating-point $\sin(\pi)/\Delta$ gives **`1.6×10¹⁵` (`fp64`) / `2.2×10⁶` (`fp32`)** blow-up in `A_k` at Nyquist; `(S1)` fallback divides by `0` at `‖z‖=0`; FP32 `E2-E3` loses `8.0%` err in quiet regions; Craya–Herring pole `k ∥ ẑ` unguarded. |
| **G4: Symmetry, Pareto Table, X-Ray & `sm_90` Contract** | **`FAIL`** | `R1-M-02`, `R1-M-07`, `R1-M-09` (`BLOCKER`) | `Table 3.3` omits its param-count formula & conflicts with `math_compiler_v2.md` §8.3; `MHD-64K` SMEM omits adding weights (`64 KB`) + halo (`43.3 KB` = **`107.3 KB` → max `2` CTAs/SM**, not `5`); L2 scratch under-counted (`6.0–6.8 MB` on `32³`, `25 MB` on `64³`). |
| **G5: Statistical Power, DNS Resolution, Splits & Ablations** | **`FAIL`** | `R1-M-01`, `R1-M-06`, `R1-M-09` (`BLOCKER`) | **`2⁵ = 32` sign-flip test has `p_min = 0.0625 > 0.05` (`0.4375` after 7-way Holm!)** — mathematically impossible to reject `H_0`; 3 DNS regimes in Table 7.1 fail `k_max η_K ≥ 1.0` at `ε = 0.25`; `G1` formula/weights & Germano ablation missing. |
| **G6: Quad-Kernel Lean 4 Spec & Non-Vacuity** | **`FAIL`** | `R1-M-02`, `R1-M-05` (`BLOCKER`); `R1-J-05` (`MAJOR`) | Lean `factoredPSDBound` is **`~32,768×` larger** than code's `max_x` bound; separate `τ_eff_u ≠ τ_eff_b` violates `ρ_diss ∈ [½τ_eff, τ_eff]`; `ValidMhdStep` uninstantiated (no 4-stage composition theorem) & missing `div_h u = 0`. Witnesses verified `100%` exact. |

---

## 2. Equation-by-Equation Verification Log (Python-Checked)

| Spec Ref (`file:line`) | Check ID | Claim Verified | Verification Method | Result |
| :--- | :--- | :--- | :--- | :---: |
| `ARCHITECTURE_MATH_SPEC.md:78–87` | `ALG-02` | Full 8×8 $\mathrm{Cl}_{3,0}$ table, $(B_1,B_2,B_3)=(e_{32},e_{13},e_{21})$ | Exact bitmask product sweep over 64 entries | **PASS** (`0/64` mismatches) |
| `lean_theorem_spec.md:369–376` | `ALG-02` | Lean 8D `Cl30.mul` formula | Exact integer comparison vs bitmask basis (20 trials) | **PASS** (`0/20` mismatches) |
| `ARCHITECTURE_MATH_SPEC.md:95–104` | `ALG-02` | MHD contractions, η sign, Lamb vector, helicities | Exact algebraic + random integer verification | **PASS** |
| `math_dynamics_v2.md:33` | `ALG-02` | `j = -∇⌋B` | Cross-check vs `B = -Ib` & `ARCH_SPEC:98` | **FAIL (`R1-M-02`)** |
| `ideation_proposal.md:54–55` | `ALG-02` | Dorst `B⌋j`, `B⌋u` | Grade check (`2 > 1 ⇒ B⌋j ≡ 0`) | **FAIL (`R1-M-02`)** |
| `ARCHITECTURE_MATH_SPEC.md:135, 219` | `CAY-01` | `k_tilde != 0` guard on `A_k`, `P_h` | IEEE-754 `sin(π)/Δ` sweep (`N=16,32,64`) | **FAIL (`R1-M-04`)** |
| `ARCHITECTURE_MATH_SPEC.md:134–139` | `MET-02` | Central-FD `i k_tilde` in `(S1)` & non-dealiased `(S2a)/(S3)` | Dispersion test + 100-step `N=16` rollout + `div_FD(b_spec)` | **FAIL (`R1-M-03`)** |
| `ARCHITECTURE_MATH_SPEC.md:159–161` | `CAY-01` | `(S1)` RRK4 & Cayley-Ideal fallback | `H_c, H_m` distortion + `‖z‖=0` guard check | **PARTIAL (`R1-M-08`, `R1-M-09`)** |
| `ARCHITECTURE_MATH_SPEC.md:171, 235` | `SYM-01` | Craya–Herring reality, parity, & `H_c`/`H_m` | Complex mode test + `k ∥ ẑ` pole check | **PASS parity / MAJOR (`R1-J-02`)** |
| `ARCHITECTURE_MATH_SPEC.md:176–178` | `MET-01` | `Λ_max = (3/Δ²) max_x max(tr ν, tr η) ≥ λ_max(D_θ)` | Power iteration, 5 random spatially varying PSD `3×3` fields | **PASS** (`max ratio = 0.3544 ≤ 1.0`) |
| `ARCHITECTURE_MATH_SPEC.md:176` | `MET-01` | `curl_h(ν curl_h u)` vs `-P∇·(2νS)` | `N=16` const & 90%-mod `ν(x)` check | **PASS const (`2.47e-16`) / MAJOR var (`25.3%`, `750%` ptwise)** |
| `ARCHITECTURE_MATH_SPEC.md:184–185` | `MET-03` | `SafeSqrt` backward error `< 1e-11` | Direct sweep `e ∈ [0, 1.0]`, `ε_r = 1e-6` | **FAIL prose (`R1-M-08`)** |
| `ARCHITECTURE_MATH_SPEC.md:209–216` | `ALG-05` | Germano–Leonard bounds `≤ 1`, `≤ 0.5`, Clark `Δ²/2` | 500 trials incl. Nyquist checkerboard + Taylor check | **PASS bounds (`0.7071`, `0.5000`) / FAIL `hat_Δ/Δ` & `Δ` (`R1-M-08`)** |
| `ARCHITECTURE_MATH_SPEC.md:242–252` | `SYM-02` | Table 3.3 exact FP32 counts vs `math_compiler_v2.md:599–606` | Arithmetic cross-check of both tables | **FAIL (`R1-M-02`, `R1-M-09`)** |
| `ARCHITECTURE_MATH_SPEC.md:266–269` | `MET-03` | Theorem 4.1 per-spin `h_max,i` Lyapunov descent | 100 random indefinite symmetric `J` (`S=6`) | **PASS** (`0/100` violations) |
| `ARCHITECTURE_MATH_SPEC.md:314–318` | `STAT-06` | `sm_90` SMEM/L2/CTAs per SM & FP32 reductions | Exact byte sums + `32³` FP32 vs FP64 `E2 - E3` | **FAIL (`R1-M-07`)** |
| `ARCHITECTURE_MATH_SPEC.md:362–370` | `SPLIT-05` | Table 7.1 `k_max min(η_K, η_mag) ≥ 1.0` & `Re_λ` | Exact formula sweep `ε ∈ [0.15, 0.25]` | **FAIL (`R1-M-06`)** |
| `ideation_proposal.md:103`, `ARCH_SPEC:378` | `STAT-03` | `2⁵` sign-flip permutation + 7-way Holm (`α=0.05`) | Exact `2 / 2^n` and `7 * 2 / 2^n` | **FAIL (`R1-M-01`)** |
| `lean_theorem_spec.md:1139–1141` | `LEAN-04` | `mhd_cl30_grade_parity_equivariance` `nr` scaling | Degree check (`sandwich` linear in `nr = normSq r`) | **PASS** |
| `lean_theorem_spec.md:1288–1398` | `LEAN-04` | `factoredPSDBound`, separate `τ_eff`, `ValidMhdStep` | `32³` scale ratio + `check D` sep. `τ_eff` test | **FAIL (`R1-M-05`)** |
| `lean_theorem_spec.md:1414–1436, 1613–1614` | `LEAN-01` | Concrete `RatQ` witnesses (`B9a/b`, `M3b`, `M4`) | Exact `fractions.Fraction` evaluation | **PASS** (`100%` exact) |

---

## 3. Itemized Findings & Surgical Fix List

### A. `BLOCKER` Findings (Hard Stop — Must Fix Before `[DESIGN-GO]`)

#### **`[BLOCKER | R1-M-01]` (`STAT-03` / `STAT-05` — Mathematically Impossible `2⁵` Permutation + 7-Way Holm Test)**
- **Owner:** `clean-ideate-lead` (`ideation_proposal.md:103`) & `math-arch-lead` (`ARCHITECTURE_MATH_SPEC.md:378`)
- **Defect (Python-verified):** Both documents pre-register *"exact paired two-sided $2^5$ sign-flip permutation p-values + Holm–Bonferroni correction"* for `n = 5` seeds.
  ```text
  n= 5: 2^n=    32, min two-sided p = 0.062500, min 7-way Holm p = 0.437500
  n= 6: 2^n=    64, min two-sided p = 0.031250, min 7-way Holm p = 0.218750
  n= 8: 2^n=   256, min two-sided p = 0.007813, min 7-way Holm p = 0.054688
  n=10: 2^n=  1024, min two-sided p = 0.001953, min 7-way Holm p = 0.013672
  n=40: 2^n= 1.1e12, min two-sided p = 1.82e-12, min 7-way Holm p = 1.27e-11
  ```
  Even if our model beats every baseline on `5/5` seeds by `100×`, **`p_min = 0.0625 > 0.05` (`0.4375` after 7-way Holm)**!
- **Exact Required Fix:** Pre-register a **two-level valid inference protocol**:
  1. **Primary hypothesis tests (trajectory-level independent units, averaged over the 5 seeds per trajectory):** Paired two-sided exact sign-flip permutation (or Wilcoxon signed-rank) across **`n_traj = 40` ID-test** (`10` per regime: `n=10 ⇒ p_min = 1.95e-3`, 7-way Holm `0.0137 < 0.05`!) and **`n_traj = 24` OOD-1** trajectories (`p_min = 1.19e-7`), with Holm–Bonferroni across the compared baselines on the single pre-registered primary metric `G1`.
  2. **Uncertainty quantification:** Hierarchical **`(seed, trajectory)` cluster bootstrap 95% CIs** (`10,000` resamples) alongside descriptive **5-seed mean ± `ddof=1` sample SD + Student-$t$ 95% CI** (`df = 4`). State explicitly that seed-only exact permutation at `n = 5` is descriptive (never claim `p < 0.05` from `2⁵ = 32`!).
- **Acceptance Test:** Verify zero remaining claims of `p < 0.05` from `2^5` permutation tests; verify `n_traj` gives `p_adj_min < 0.015` under 7-way Holm.

---

#### **`[BLOCKER | R1-M-02]` (Cross-Document Drift — `#264–#265` Not Synchronized Across All 5 Companion Docs)**
- **Owner:** `math-arch-lead` (`math_dynamics_v2.md`, `math_compiler_v2.md`, `lean_theorem_spec.md`) & `clean-ideate-lead` (`ideation_proposal.md`)
- **Defect:** Six material contradictions exist between `ARCHITECTURE_MATH_SPEC.md` (`#267`) and its linked specifications:
  1. **Old spectral-$\mathbb{P}_h$ divergence operators still live:** `math_dynamics_v2.md:141,156,308,313`, `math_compiler_v2.md:576,581`, `lean_theorem_spec.md:985`, and `ideation_proposal.md:62` still write $\mathcal{B}_u r = \mathbb{P}_h(-\nabla_h\cdot(r\hat{\boldsymbol{\tau}}))$ and $D_u = -\mathbb{P}_h\nabla_h\cdot(2\boldsymbol{\nu}\bar{\mathbf{S}})$, contradicting `ARCHITECTURE_MATH_SPEC.md` `#265(1)` zero-FFT curl-potential $\nabla_h\times(r\hat{\boldsymbol{\Psi}})$ and curl-curl $D_u = \nabla_h\times(\boldsymbol{\nu}_\omega\nabla_h\times)$.
  2. **Wrong $\mathrm{Cl}_{3,0}$ signs:** `math_dynamics_v2.md:33` writes $\bar{\mathbf{j}} = -\nabla_h\rfloor\bar{B}$ (**exact verified sign is $+\nabla_h\rfloor\bar{B} = -\bar{B}\lfloor\nabla_h$**!). `ideation_proposal.md:54–55` writes Dorst $B\rfloor\mathbf{j}$ / $B\rfloor\mathbf{u}$ (**identically `0`**, since $\operatorname{grade}(B)=2 > 1$!).
  3. **Old `sgn(r)` gauge & missing Germano–Leonard / `e_sgs,0`:** `math_dynamics_v2.md:171,321` still uses `sgn(r)*sqrt(2 e_sgs3)` instead of canonical $r \ge 0$ + `SafeSqrt`; `math_dynamics_v2.md`, `math_compiler_v2.md`, and `lean_theorem_spec.md` omit the Germano–Leonard SMEM lift (`#264`) and Yoshizawa/Leonard `e_sgs,0` (`#265(2)`).
  4. **Conflicting FP32 byte/parameter tables:** `ARCHITECTURE_MATH_SPEC.md` Table 3.3 lists `(3,984; 32,172; 64,792; 129,188; 249,176 B)` vs `math_compiler_v2.md` §8.3 `(4,096; 32,768; 65,536; 131,072; 262,144 B)` with incompatible struct layouts.
  5. **Stale DNS $Re$ numbers:** `ideation_proposal.md:109,112,122` and `math_compiler_v2.md:556` still quote `Re = 6000` on `128³` (`k_max η_K ≈ 0.37`!) and `Re = 8000–10000` on `256³`.
  6. **Stale Lean theorem / kernel counts:** `ideation_proposal.md:125,139–149` quotes `90+` theorems / `15` MHD theorems / `3` kernels, missing `B8b`, `105` active count, and 4th kernel `lean4lean`.
- **Exact Required Fix:** Synchronize all 5 documents to one single canonical truth (`curl_h` potentials, `j = +∇⌋B`, `j⌋B`/`B⌊j`, `r ≥ 0` + `SafeSqrt`, Germano–Leonard + `e_sgs,0`, single Pareto byte table, calibrated DNS `Re`, quad-kernel `105`-theorem count).
- **Acceptance Test:** Grep audit confirms **0** stale `-\nabla\rfloor B`, `B\rfloor j`, `sgn(r)`, `Re=6000` on `128³`, or conflicting byte/theorem counts across all 6 documents.

---

#### **`[BLOCKER | R1-M-03]` (`MET-02` / `SPLIT-05` — Central-FD `i k_tilde` in `(S1)` Causes `53%–57%` Phase-Speed Error, `O(1)` `div_FD` Mismatch vs Spectral DNS, & `5.7%` Silent High-$k$ Pile-Up)**
- **Owner:** `math-arch-lead` (`ARCHITECTURE_MATH_SPEC.md:133–139, 169, 175–178, 189–190`)
- **Defect (Python-verified!):**
  1. **Severe resolved-scale dispersion corruption in `(S1)`:** Replacing exact spectral $i\mathbf{k}$ with 2nd-order central-FD $i\tilde{\mathbf{k}}$ ($\tilde{k}_a = \sin(k_a\Delta)/\Delta$) gives:
     - **`32³` (`k_c=10`):** axis $|\tilde{k}|/|k| = \mathbf{0.471}$ (**`52.9%` slower** Alfvén/advection speed at `k_c`; `15.3%` slower already at `k=5`; **non-monotonic** $|\tilde{k}_a|$ across $k_a = 8, 9, 10$: `5.09 → 5.00 → 4.71`!).
     - **`64³` (`k_c=21`):** axis $|\tilde{k}|/|k| = \mathbf{0.428}$ (**`57.2%` slower** at `k_c`!).
     - **Near-Nyquist curl-curl collapse (`N=32, k_x=15`):** $|\tilde{k}_x| = 0.994$ vs $k_x = 15$ → **`227.9×` weaker** `(S3)` curl-curl dissipation (`0×` at $k_x = 16$!).
  2. **`O(1)` divergence mismatch vs spectral DNS:** A genuine spectral div-free DNS field (`i k · b̂ = 0` on `2/3` ball, `N=16`) has **`‖div_spec(b)‖_∞ = 2.69e-15`**, **but `‖div_FD(b)‖_∞ = 1.334`**!
  3. **Silent `[N/3, N/2]` high-$k$ energy pile-up invisible to `dE` & `div_h` checks:** Because `(S2a)` and `(S3)` multiply in physical space without $\mathcal{P}_{2/3}$, `curl_h(r * psi)` injects **`61.7%`** of its energy into `|k_a| ≥ N/3` on random fields. In a 100-step `N=16` rollout (`verify_r1_math_part3.py`), `dE = -4.55e-13` and `div_h = 1.42e-14` looked spotless while **high-$k$ energy climbed monotonically `0.01% → 1.07% → 4.19% → 5.75%` (`u`) and `0.03% → 2.25% → 7.04% → 5.67%` (`b`), with `3.02%` sitting in the dead Nyquist band (`|k_a| ≥ N/2 - 1`)** — completely decoupled from `(S1)` advection (`u23 = P_2/3(u)`)!
- **Exact Required Fix:** Keep **`(S1)` spectral (`i k`)** (zero phase error, exact match to spectral DNS & baselines `B0–B7`!), run `(S2a)/(S3)` zero-FFT `curl_h` inside the cooperative kernel, and apply **one post-`(S3)` spectral `P_{2/3} P_spec` projection** fused into `(S4)`'s existing FFT pair (**`0` extra FFTs!**) — depositing any tiny projected high-$k$ energy `ΔE_proj ≥ 0` into `Q_filt` (monotone, energy-non-increasing!). Explicitly separate the two exact divergence invariants: `div_FD = 0` after zero-FFT `(S2a)/(S3)`, and `div_spec = 0` after `(S1)`/`(S4)`+`P_spec` (removing `|k_a| ∈ [N/3, N/2]` pile-up identically!). *(If keeping `div_FD` globally instead, you MUST upgrade to 4th/6th-order compact commuting skew FD, apply identical `i k_tilde` to ALL baselines `B0–B7`, AND apply `P_{2/3}` after `(S3)`!)* Also log high-$k$ energy fraction `< 0.5%` pre-filter as a mandatory P0/P1 diagnostic.
- **Acceptance Test:** Python test shows `≤ 1%` phase-speed error at `k_c` (spectral `S1`), `high-k` fraction `0.00%` post-`(S4)`, `‖div_spec‖_∞ < 1e-12` (`fp64`), and `ΔE_tot + Q_mol + Q_filt = 0` (`< 1e-12`).

---

#### **`[BLOCKER | R1-M-04]` (`CAY-01` — Floating-Point Nyquist `sin(π)/Δ ≈ 10⁻¹⁶` Overflow in $\hat{\bar{\mathbf{A}}}_{\mathbf{k}}$ & $\tilde{\mathbb{P}}_h$)**
- **Owner:** `math-arch-lead` (`ARCHITECTURE_MATH_SPEC.md:135, 219`)
- **Defect (Python-verified!):** Spec guards only `k_tilde != 0`. In IEEE-754 arithmetic, $\sin(\pi) \neq 0$, leaving **`7` of `8` modes in `{0, N/2}³` strictly nonzero**:
  - `N = 32`: `fp64 min_nz = 3.890e-31` (**`1/|k_tilde| = 1.603e+15`**); `fp32 min_nz = 1.982e-13` (**`2.246e+06`**)!
  - `N = 64`: `fp64 min_nz = 1.556e-30` (**`8.017e+14`**); `fp32 min_nz = 7.930e-13` (**`1.123e+06`**)!
- **Exact Required Fix:** Explicitly mask by **exact integer wavenumber indices** (`(k_a == 0) || (abs(k_a) == N/2)` zeroed identically in both `A_hat` and `P_tilde_h`) AND enforce threshold `kt2 > 1e-6` (`fp32`) / `1e-12` (`fp64`) AND restrict `A_hat` to `P_{2/3}`. (Automatically eliminated for `(S1)`/`A_hat` if `(S1)` uses spectral `i k` per `R1-M-03`, still required for any `i k_tilde` helper!)
- **Acceptance Test:** Parity fixture explicitly feeds a Nyquist checkerboard `(N/2, 0, 0)` and `(N/2, N/2, N/2)` → `0` `NaN`/`Inf`, exact `0.0` output in `A_hat`.

---

#### **`[BLOCKER | R1-M-05]` (`LEAN-04` / `LEAN-06` — `factoredPSDBound` `32,768×` Gap, Separate `τ_eff_u ≠ τ_eff_b`, Uninstantiated `ValidMhdStep` & Missing `div_h u = 0`)**
- **Owner:** `math-arch-lead` (`lean_theorem_spec.md:987, 1187–1195, 1288–1398` & `ARCHITECTURE_MATH_SPEC.md:178–197`)
- **Defect (4 verified Lean↔Code breaks):**
  1. **`32,768×` `O(N)` spectral-bound gap:** `lean_theorem_spec.md:1187,1294` uses `factoredPSDBound = ∑_{x=1}^N λ_x ‖C_x‖²`, which for `32³` (`N = 32,768`, `‖C_{x,a}‖² = 1/Δ²`) is **`~32,768×` larger** than `ARCHITECTURE_MATH_SPEC.md:178`'s `(3/Δ²) max_x max(tr ν, tr η)`! Code implementing Lean's literal bound freezes `(S3)` dissipation (`τ_eff ≈ 10⁻⁵ τ`); code implementing `max_x` is **not** certified by `factoredPSD_cauchy_schwarz`.
  2. **Separate `τ_eff_u ≠ τ_eff_b` mismatch (Python-verified):** `mhdS3LocalDissStep:1294–1295` computes `τ_eff_u` and `τ_eff_b` separately, while `ARCHITECTURE_MATH_SPEC.md:179` uses one shared `τ_eff`. With `Λ_u = 1, Λ_b = 100, τ = 1`, `τ_eff_u = 0.5, τ_eff_b = 0.0099` yields **`ρ_diss = 0.1900 ∉ [0.25, 0.50]`**, contradicting the joint `mhd_s3_rho_diss_bounds` statement!
  3. **Uninstantiated `ValidMhdStep`:** `mhd_les_global_non_blowup:1374` takes `hstep : ∀ n, ValidMhdStep ...` as an abstract hypothesis, and `B7` (`1314`) composes only `S2a → S3`. **Missing:** a concrete end-to-end theorem `mhd_full_4stage_valid` chaining `(S1) → (S2a) → (S2b) → (S3) → (S4)` directly into `ValidMhdStep`!
  4. **Missing `V.divOp z.u = 0` & column hypotheses:** Neither `B7`, `ValidMhdStep`, `B8`, nor `B8b` tracks `V.divOp z.u = 0` (contradicting `ARCHITECTURE_MATH_SPEC.md:26`), and `B7` omits `hSolBu` / `hSolCu` for velocity columns! Also `B8` must thread `hr : r_n² ≤ 2 e_sgs,n` inductively (setting `r_{n+1} = r_n'` from `S2a` or canonical gauge).
- **Exact Required Fix:**
  1. Add pure-`OrderedField`, `N`-independent 6-line theorem `curl_h_normSq_le`: `‖curl_h f‖² ≤ (4/Δ²) ‖f‖²` (from `(a-b)² ≤ 2(a²+b²)` and periodic shift summation — `0` FFTs, `0` `sqrt`, `8,192×` tighter than `factoredPSDBound`!) yielding `Λ_bound_tight = (4/Δ²) max_x max(tr ν_ω, tr η)` (or keep Fourier `3/Δ²` if adding spectral Parseval witness; align runtime & Lean identically!).
  2. Use **one shared `τ_eff = τ / (1 + τ max(Λ_u, Λ_b))`** in BOTH Lean `mhdS3LocalDissStep` and runtime CUDA/PyTorch!
  3. Add `V.divOp z'.u = 0` to `ValidMhdStep` (+ `hSolBu`, `hSolCu` to `B7`) and add concrete `mhd_full_4stage_valid` proving `(S1) → (S2a) → (S2b) → (S3) → (S4)` satisfies `ValidMhdStep` (explicitly parameterized by `h_r` for `fp32` `√` rounding slack) and invoke it to instantiate `mhd_les_global_non_blowup`!
- **Acceptance Test:** All 4 Lean signatures updated 1-to-1 in `lean_theorem_spec.md` §4.4 `LEAN-06`, confirming `max_x` bound matches runtime kernel identically (`ratio ≤ 1.0`, zero `O(N)` freeze).

---

#### **`[BLOCKER | R1-M-06]` (`STAT-05` / `SPLIT-05` — Table 7.1 DNS Calibration Violates Its Own `k_max η_K ≥ 1.0` Gate in 3 Regimes + `R3 Pm=4` `Re_λ` & `R1 k_c/k_f` Squeeze)**
- **Owner:** `math-arch-lead` (`ARCHITECTURE_MATH_SPEC.md:362–370`) & `clean-ideate-lead` (`ideation_proposal.md:109–113`)
- **Defect (Python-verified using the spec's own $\varepsilon \in [0.15, 0.25], u_{\mathrm{rms}} = 1.0$):**
  - **`ID R3` (`ν = 3.8e-3`, `k_max = 42`):** at $\varepsilon = 0.25$, **`k_max η_K = 0.91 < 1.0`** (needs `ν ≥ 4.31e-3`, or `≥ 4.52e-3` for `ε_max = 0.30`).
  - **`OOD-1` (`ν = 1.5e-3`, `k_max = 85`):** at $\varepsilon = 0.25$, **`k_max η_K = 0.92 < 1.0`** (needs `ν ≥ 1.68e-3`, or `≥ 1.76e-3` for `ε_max = 0.30`).
  - **`OOD-2 Pm=0.125` (`ν = 1.6e-3`, `k_max = 85`):** at $\varepsilon = 0.25$, **`k_max η_K = 0.96 < 1.0`** (needs `ν ≥ 1.68e-3`).
  - **`ID R3 Pm=4.0` (`ν = 1.52e-2`):** actual $Re_\lambda = \sqrt{15/(\nu\varepsilon)} = \mathbf{62.8\text{–}81.1}$, NOT `[90, 145]`!
  - **`OOD-2 Pm=8.0` (`ν=8e-3, η=1e-3`):** actual `k_max η_B = 1.14–1.29` (not `1.20–4.80`) and `k_max η_K = 3.22–3.65`.
  - **`ID R1` spectral-separation squeeze:** `k_f ∈ [6, 8]` vs `32³` LES cutoff `k_c = 10` leaves **`k_c / k_f = 1.25–1.67`** — forcing leaks directly into the LES cutoff neighborhood!
- **Exact Required Fix:** Recalibrate $(\nu, \eta)$ with margin for peak $\varepsilon_{\max} = 0.30$ (`128³`: `ν ≥ 4.6e-3`, `η ≥ 4.6e-3`; `256³`: `ν ≥ 1.8e-3`, `η ≥ 1.8e-3` for `Pm=1`, matching `Pm` ratios cleanly), fix `Re_λ` table entries (and state exact formula $\sqrt{15 u_{\mathrm{rms}}^4/(\nu\varepsilon)}$ vs total vs kinetic $\varepsilon$), and lower `R1` forcing to **`k_f ∈ [5, 6]`** (or evaluate `R1` at `64³` `k_c = 21` as co-primary) so inverse cascade `[1, 5]`, forcing `[5, 6]`, and forward SGS transfer `[6, k_c..k_max]` stay cleanly separated.
- **Acceptance Test:** Python sweep verifies `min_{t,regime} k_max min(η_K, η_mag) ≥ 1.00` even at $\varepsilon = 0.30$, and every `Re_λ` entry matches formula to `±5%`.

---

#### **`[BLOCKER | R1-M-07]` (`STAT-06` / `MET-02` — `sm_90` Cooperative Kernel SMEM Double-Booking, FP32 Reduction Cancellation & Halo Race Risk)**
- **Owner:** `math-arch-lead` (`ARCHITECTURE_MATH_SPEC.md:249, 314–318`, `math_compiler_v2.md:633–640`)
- **Defect (Python-verified!):**
  1. **SMEM double-booking & occupancy error:** `ARCHITECTURE_MATH_SPEC.md:249` puts `MHD-64K` weights in **`64 KB` Dyn. SMEM**, while line 314 allocates **`34.5–43.3 KB` halo + Germano scratch** and claims **`5` CTAs/SM**. Actual total: **`MHD-64K = 98.5–107.3 KB/CTA → max `2` CTAs/SM`** (`MHD-32K = 75.3 KB → 3 CTAs/SM`; `15` Germano scalars + `7` base ch = `94.5 KB → 2 CTAs/SM`). Furthermore, `__launch_bounds__(512, 2)` with `64 regs/thread` uses `32,768 regs/CTA` (`65,536 regs/SM` = 100% RF), capping occupancy at **`2` CTAs/SM** regardless of SMEM!
  2. **L2 scratch under-count:** Phase A→B outputs (`Ψ_rev[3], E_rev[3], ν_ω[6], η[6]` = `18` f32/cell, `24` if full `3×3`) = **`2.36–3.15 MB`** at `32³` (`18.9–25.2 MB` at `64³`, half of H100's `50 MB` L2!), plus Phase B ping-pong (`z1, z2, v1, v2` = `3.67 MB`) → **`6.0–6.8 MB`** total on `32³` (NOT `1.8 MB`!).
  3. **FP32 global reduction cancellation (Python-verified `Check C`!):** Computing `ΔE_diss = E(z2) - E(z3)` via `float[4]` reduction on `32³` gives **`9.46e-4` relative error** in active (`ν=1e-4, τ_eff=1e-2`) and **`8.01%` relative error** in quiet (`ν=1e-5, τ_eff=1e-3`) regimes (risking **negative** `ΔE_diss`!).
  4. **In-place neighbor halo race:** Phase B reads `±1` neighbors across 64 CTAs; in-place writes corrupt halo reads without explicit ping-pong buffers separated by `grid.sync()`.
- **Exact Required Fix:**
  1. Perform **all** cooperative global scalar reductions (`n1, n2, I_loc, diss, Du_sq`) in **`double[6]` (FP64 — `33.5 TFLOP/s` native on H100 SXM!)** and compute `ΔE_diss` via the cancellation-free identity **`τ_eff * I_loc - 0.5 * τ_eff² * ‖D_θ z2‖²`** (guarding `max(0.0, ...)` only for `1e-15` rounding).
  2. Correct SMEM/L2/occupancy tables explicitly (`≤ 2 CTAs/SM` at `64` regs/thread; `6.0–6.8 MB` L2 on `32³`; `18.9–25.2 MB` L2 scratch on `64³`), check `cudaOccupancyMaxActiveBlocksPerMultiprocessor` at runtime (handling non-SXM H100 SM counts cleanly), and mandate explicit **ping-pong buffers** (`z_in` → `v1` → `v2` → `z_out`) between every `grid.sync()`.
- **Acceptance Test:** Verified SMEM sum + register-file cap + L2 byte table match math, and `32³` FP32-state/FP64-reduction test keeps `|ΔE_diss_rel_err| < 1e-5` even at `ν = 1e-5`.

---

#### **`[BLOCKER | R1-M-08]` (`CAY-01` / `ALG-05` / `MET-03` — Filter-Scale `Δ` Contradiction (`1.60×`), Wrong `hat_Δ/Δ = √2`, `(S1)` `‖z‖=0` Div-by-Zero, & `SafeSqrt` Claim)**
- **Owner:** `math-arch-lead` (`ARCHITECTURE_MATH_SPEC.md:124, 159–161, 170, 185, 209, 220`)
- **Defects (Python-verified!):**
  1. **`1.600×` `Δ` contradiction (`2.56×` on `Δ²`!):** `ARCHITECTURE_MATH_SPEC.md:124` defines `Δ := 2π/N` (`0.1963` on `32³`), while `math_dynamics_v2.md:201` and `math_compiler_v2.md:559` define `Δ := π/k_c` (`0.3142` on `32³`). All `Π_Re, Π_Rm, ω_Δ, ν_ω, η` differ by `2.56×`!
  2. **Invalid `hat_Δ/Δ = √2` derivation (`ARCH_SPEC:209`):** `σ_G² = 0.5 h_grid²` gives Gaussian width `√12 h_grid` (top-hat width `√6 h_grid`). That gives ratio `√2` **only for `G ∘ G` relative to `G`** — **NOT** relative to a sharp-spectral LES cutoff `k_c` or a top-hat grid filter of width `h_grid` (where variance adds as `1/12 + 1/2 = 7/12 ⇒ √7 = 2.646`!). Clark coefficient `h_grid²/2` IS exact.
  3. **`(S1)` zero-norm fallback `0/0 = NaN`:** Line 161 divides by `‖z^n‖_h²` without guarding `‖z^n‖_h² == 0`.
  4. **`SafeSqrt` backward claim overstatement (Python-verified `Check 8`):** Line 185 claims `< 1e-11` agreement with `1/√(2e)` *"in active turbulence"* (`ε_r = 1e-6`). Actual relative error is `< 1e-11` **only for `e ≥ 2.5e-2`** (`2.5e-9` at `1e-4`, `2.5e-7` at `1e-6`, `2.49e-3` at `1e-10`, **`86%` at `1e-14`**!).
  5. **`r = 0` transfer wording:** Line 170 says quiet voxels `r(x)=0` inject zero backscatter flux — true at **`O(τ)`** (`v1_u = 0`), **NOT** at `O(τ²)` (`Check 5`: `v1_r = -ω·Ψ ≠ 0 ⇒ v2_u = -curl_h((ω·Ψ)Ψ) ≠ 0`, `max|Δu| = 7.07e-3`, `max|r'| = 0.220` — conservative forward cascade out of `(u,b)` into `r`, safe and physical, just state `O(τ)` precisely!).
- **Exact Required Fix:** Lock **`h_grid := 2π/N`** vs **`Δ_cut := π/k_c`** as two distinct symbols across ALL docs (`G` uses `h_grid`, Buckingham-$\Pi$ uses `Δ_cut`), fix `hat_Δ/Δ` math, add `if ‖z^n‖_h² == 0: return 0, τ` in `(S1)`, correct `SafeSqrt` error table (`rel_err ≈ ε_r²/(4e)`), and state `O(τ)` vs `O(τ²)` at `r = 0`.
- **Acceptance Test:** Consistent symbols across all 5 docs; `0` `NaN` on `z = 0` unit test; `rel_err` matches `ε_r²/(4e)`.

---

#### **`[BLOCKER | R1-M-09]` (`SYM-02` / `SPLIT-03` / `SPLIT-04` — Unauditable Table 3.3 Params, Missing `G1` Formula, Missing Germano Ablation, & `(S1)/(S2b)` Helicity Caveats)**
- **Owner:** `math-arch-lead` (`ARCHITECTURE_MATH_SPEC.md:242–252`) & `clean-ideate-lead` (`ideation_proposal.md:77–98, 121`)
- **Defects:**
  1. `ARCHITECTURE_MATH_SPEC.md:242` omits the exact parameter-count formula behind `(996; 8,043; 16,198; 32,297; 62,294)`, making the table impossible to verify independently, while conflicting with `math_compiler_v2.md` §8.3 (`1,024..65,536`).
  2. `ideation_proposal.md:121` leaves Gate **`G1`** (*"composite spectral + $H_m$ inverse-cascade + $H_c$ flux error"*) without an exact equation, weights, or normalization (invites post-hoc metric tuning!).
  3. **Missing `Abl-8` (Germano–Leonard ablation):** Without retraining our v2 model **minus** `(L^u_Germ, L^E_Germ, q_Germ^2)` AND giving **`B7`** (and `B2b`) the exact same Germano–Leonard input features as a clean control, we cannot attribute gains honestly to Metriplectic `Cl(3,0)` vs classical Germano–Leonard scale-similarity!
  4. **Missing shared `(S1)+(S4)` baseline harness contract:** Confirm `B0–B7` share the **exact same** resolved ideal-MHD stepper `(S1)` and molecular CN `(S4)` as our model.
  5. **Undisclosed helicity distortion in `(S1)` fallback & `(S2b)` (Python-verified `Check 3d & 3e`!):**
     - `RRK4` (`100` steps, `τ=0.05`): `|ΔH_c/H_c0| = 3.56e-6`, `|ΔH_m/H_m0| = 2.93e-7` (good!).
     - **`Cayley-Ideal fallback` (`1` step, `τ=1.0`):** `|ΔE/E0| = 0.00`, **BUT `|ΔH_c/H_c0| = 42.6%`, `|ΔH_m/H_m0| = 17.9%`!**
     - **`(S2b)` Craya–Herring rotation (`a_+=0.35, a_-=-0.15`):** `ΔE = -4.44e-16`, **BUT `ΔH_c = -9.9%`, `Δ(H_m k) = +0.9172 (+1147%!)`, `Δ(H_k/k) = -0.9172`!**
- **Exact Required Fix:** Publish the exact closed-form Python-verified parameter formula in Table 3.3 (reconciled identically with `math_compiler_v2.md` §8.3), lock the exact scalar `G1` equation + weights before compute starts, add `Abl-8` (no Germano–Leonard) + shared `(S1)+(S4)` rule + `B7` Germano control, add hard runtime assertion `s1_fallback_count == 0` in all headline `R1–R4` runs, and explicitly disclose `(S2b)` is energy-conserving and chiral-dispersive (NOT `H_m`/`H_c`-conserving!).
- **Acceptance Test:** Exact parameter formula reproduces all 6 tiers to `0` floats; `G1` formula is deterministic and unambiguous; `Abl-8` appears in ablation matrix.

---

### B. `MAJOR` Findings (Must Fix or Explicitly Document Before Compute)

- **`[MAJOR | R1-J-01]` (`MET-01` — Curl-Curl `D_u` vs Strain-Rate `-P∇·(2νS)` Local Redistribution):** Python-verified identical for constant `ν` (`2.47e-16`), **but** for 90%-modulated `ν(x)` pointwise force differs by **`25.3%`**, and pointwise `2|S|²` vs `|ω|²` differs by **`750%` of mean `|ω|²`** (global integral identical: `30,766.57`). Document honestly in §2.3 & §5.1 that curl-curl concentrates `δe_sgs(x)` in vortex cores rather than irrotational strain stagnation points (and note this limitation in paper §6). *Owner: `math-arch-lead`.*
- **`[MAJOR | R1-J-02]` (`SYM-01` — Craya–Herring Pole `k ∥ ẑ` & State-Dependent Jacobi):** `ARCHITECTURE_MATH_SPEC.md:235` omits explicit pole handling for `e_1(k) = (k × ẑ)/|k × ẑ|` at `k_x = k_y = 0` (`0/0 = NaN`!) and antipodal pairing `e_1(-k) = -e_1(k), e_2(-k) = +e_2(k)` (needed to keep `u_s(-k) = -conj(u_s(k))` exact on the `z`-axis!). Also clarify `(S2b)` satisfies exact Jacobi **only when `a_s(ξ)` is state-independent** (almost-Poisson if depending on `ω_Δ`). *Owner: `math-arch-lead`.*
- **`[MAJOR | R1-J-03]` (`MET-03` — `h_max,i` Kink, `W_spec` PSD Parameterization & `JT_err` Scope):** `max(0, ⟨m_i, h_i⟩)` in Theorem 4.1 has a derivative kink at `0` (replace with smooth upper bound `softplus(x; β) ≥ max(0, x)` for cleaner DEQ adjoints!). Recommend parameterizing `W_spec(ξ) = U(ξ)^⊤ U(ξ) ⪰ 0` (`L^+_spec = 0` identically, eliminating `λ_min` estimation error!). Note explicitly that `JT_err = 9.96e-10` was measured on a Phase 1 quadratic test, not yet the full MHD spectral+local coupling. *Owner: `math-arch-lead`.*
- **`[MAJOR | R1-J-04]` (`ALG-04` — `B_0` Guide-Field Scope & `M_b` Denominator Drift):** Clarify that the *full closure* is Galilean (`U_0`) invariant and `Pin(3)` equivariant, while **only** Germano–Leonard features & `(S_h, ω_h, j_h)` are `B_0`-shift invariant (raw `b_bar` is intentional for Alfvén waves; explicitly enforce `⟨b⟩ = 0` on $\mathbb{T}^3$ so Coulomb `h_m` is gauge-invariant!). Reconcile `M_b` denominator: `ARCHITECTURE_MATH_SPEC.md:231` uses `U_Δ²` while `math_compiler_v2.md:592` uses `Δ² ω_Δ²`. *Owner: `math-arch-lead`.*
- **`[MAJOR | R1-J-05]` (`LEAN-03` / `LEAN-04` — `B9` Scope & `eRem` Tracking Across Steps):** `lean_theorem_spec.md:1408` (`B9`) proves helicity neutrality **only** for `rank2CayleyStep` (`S2b`), NOT `blockSkewMhd` (`S2a`) — update prose/table so `S2a` is never claimed identically helicity-neutral. Also specify in runtime/Lean `B7` that `eRem = e_sgs - ½ r² ≥ 0` from `fp32` `√` round-down is re-absorbed (re-setting `r = √(2 e_sgs)` at step start, never accumulating stale `eRem`!). Confirm `tl-kernels` verified `Lean.Omega` refs in `packMhdLocal`/`blockSkewMhd` pass `nanoda`/`lean4checker`/`lean4lean`. *Owner: `math-arch-lead`.*

---

### C. `MINOR` Findings (Editorial / Tightness — Non-Blocking)

- **`[MINOR | R1-N-01]`:** Tag `3.68×` Anderson-DEQ speedup (`87` vs `320`, `ARCH_SPEC:277`) explicitly as *Phase 1 benchmark; re-measure on MHD DEQ in P0/P3*.
- **`[MINOR | R1-N-02]`:** Align `γ_rev` zero-branch (`‖v1‖² = 0`) to `0` across `math_dynamics_v2.md:109` (currently `1`), `ARCH_SPEC:146` (`0`), and `math_compiler_v2.md:579` (`0`).
- **`[MINOR | R1-N-03]`:** Optional `(S3b)` `r ← |r|` is non-smooth at `r = 0` — pair with `SafeSqrt(r²)` during training. Note `‖L^u_Germ‖_F / q²` tight empirical max is `0.7071` (`≤ 1.0` safe; `‖L^E_Germ‖_2 / q²` attains `0.5000` tightly).
- **`[MINOR | R1-N-04]`:** Write `dev(sym(∇_h b))/ω_Δ` (instead of `sym(∇_h b)/ω_Δ`) in `ARCH_SPEC:231` so floating-point divergence noise cannot enter a trace. Add explicit H100 training VRAM budget (`B=4, C=40, K_unroll=16`: `DEQ+ckpt ≈ 2.6 GB` vs naive BPTT `8–16 GB`, safe on `80 GB`).

---

## 4. Confirmed Clean / Verified Items (Do Not Regress)

- **Full 8×8 $\mathrm{Cl}_{3,0}$ multiplication table (`ARCH_SPEC` Table 1.1) & Lean 8D `Cl30.mul` (`lean_theorem_spec.md:369–376`):** `0/64` and `0/20` mismatches against exact bitmask Clifford basis in Hamilton dual coordinates $(B_1,B_2,B_3)=(e_{32},e_{13},e_{21})$.
- **Master spec MHD contraction table (`ARCH_SPEC` Table 1.2) & `mhd_cl30_grade_parity_equivariance` `nr` scaling:** All signs (`j = +∇⌋B`, `u⌋B = u×b`, `u∧B = -(u·b)I`, `I*B = +b`, `η` sign in induction eq., Lamb vector, linear `nr` in `sandwich`) verified exact.
- **Unified damping scalar map** $\tilde{\alpha} = \alpha_{\mathrm{lean}} = 2\alpha_{\mathrm{avx}} = 4\alpha_{\mathrm{cl}}$: exact.
- **`(S3)` curl-curl spectral upper bound** $\Lambda_{\max} = \frac{3}{\Delta^2}\max_{\mathbf{x}}\max(\operatorname{tr}\boldsymbol{\nu}_{\omega,\theta}, \operatorname{tr}\boldsymbol{\eta}_\theta)$: mathematically sound and power-iteration verified across 5 random spatially varying PSD `3×3` tensor fields (`max ratio = 0.3544 ≤ 1.0`).
- **Germano–Leonard bounds & Clark expansion:** Verified over 500 random trials + Nyquist checkerboard (`max ||L^u_Germ||_F / q² = 0.7071 ≤ 1.0`, `max ||L^E_Germ||_2 / q² = 0.5000 ≤ 0.5`, Clark coeff `h_grid²/2` exact).
- **Theorem 4.1 per-spin `h_max,i` discrete Lyapunov descent:** `0/100` violations across random symmetric indefinite `J` (`S = 6`).
- **Lean 4 constructive `RatQ` witnesses:** `mhd_backscatter_witness_ratQ` (`S2a`: `Z'=(5/3,0,2/3,-4/3)`, `γ=2/3`, `E_res: 1/2→25/18`; `S2b`: `zR'=(11/5,0,0,2/5)`, `zC'=(6/5,-8/5,1)`), `clifford_v2_witness_ratQ` (`m'=(18/103,99/103,22/103)`, `ΔF=-2420/10609`), and `symmetry_xray_witness_ratQ` (`697/625 > 1`, `5 ≤ 8`) all verified exact via `fractions.Fraction`.
- **`(S2b)` parity equivariance** (`u err = 0.00, b err = 0.00`), **`(S2b)` reality** (`u_s(-k) = -conj(u_s(k))` away from `k ∥ ẑ`), and **`(S4)` Crank–Nicolson** (`c_k² ≤ 1` for all `τ, ν, k² ≥ 0`).
