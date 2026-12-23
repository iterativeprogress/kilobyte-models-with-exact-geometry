# 03 — Exhaustive Architectural Ablations, OOD Stress Tests & Failure-Mode Boundary Runbook

> **Status:** Phase 1 Pre-Registration Template (`PRE_REGISTERED_TEMPLATE_PHASE1`) — **DO NOT launch GPU jobs until `@coordinator` posts `[IMPL-AND-GPU-READY]`.**
> **Machine-Readable Companion:** [`ablation_matrix_template.json`](./ablation_matrix_template.json) (must be SHA-256 locked before the first Phase 2 ablation run executes).
> **Owner:** `ri-ablations` (reporting to `@run-iterate-lead`).
> **Scope:** Single-component knockout ablation ladder (`A0`–`A6` + optional `P1` factorial controls), extreme OOD & scaling stress suite (`O1`–`O5`), and honest failure-mode / scope-boundary probing (`B1`–`B6`) feeding §6 (Limitations) of the paper.

---

## 0. Pre-Registration, Fairness & Invariant-Control Contract

All ablation, OOD, and failure-boundary experiments obey the following non-negotiable rules so every reported number is reproducible, causal, and zero-HARKing:

1. **Zero-HARKing Pre-Registration:**
   - Every expected-direction hypothesis and falsification criterion in Section 1–3 and `ablation_matrix_template.json` is frozen **before** inspecting any ablation or OOD test output.
   - Any post-hoc hypothesis added during Phase 2 analysis must be tagged `EXPLORATORY_POST_HOC` and kept strictly separate from pre-registered confirmatory tests.
2. **Matched Multi-Seed Protocol (`n >= 5`):**
   - Required seed set: `[42, 137, 256, 512, 1024]` (`n = 5` minimum per arm and per OOD/boundary grid point).
   - Optional boundary-refinement expansion seeds (for marginal effects or non-parametric power): `[2048, 4096, 8192, 16384, 32768]` (total `n = 10`).
   - **Zero post-hoc seed selection:** Never drop a "bad" seed; if a seed diverges to `NaN`/`Inf`, record `diverged = true`, log the exact step/horizon of divergence, and include it in the divergence-rate count and raw artifact dump.
3. **Strict Data-Split & Training-Budget Parity:**
   - Every arm (`A0`–`A6`) receives bit-identical `train`, `val`, `id_test`, and `ood_test` splits (verified by recording dataset SHA-256 in the run manifest).
   - Identical optimizer family, LR schedule, weight decay, batch size, step/epoch budget, early-stopping rule (selected on `val` ONLY), and primary training precision (`fp32`, `allow_tf32=False` for conservation-sensitive audits unless explicitly noted).
   - Structural replacements (`A4_no_clifford`, `A5_no_nonlocal`) must be **parameter-matched to `A0_full` within `±2.0%`**; record exact `param_count`, `flops_per_step`, `peak_vram_mb`, `rodata_bytes`, `bss_bytes`, and wall-clock training time. If FLOPs diverge by `> 10%`, flag the arm and optionally run a FLOP-matched companion control.
4. **Statistical Reporting Standard:**
   - Report per-seed raw values plus `mean`, unbiased sample `std` (`ddof=1`), `sem`, and 95% Student-$t$ CI ($t_{0.975, 4} = 2.7764$ for `n = 5`).
   - For paired arm comparisons (`A_i` vs `A0_full` across identical seeds): report mean paired difference, Cohen's $d_z$, paired Student-$t$ p-value, and exact two-sided sign-flip permutation p-value.
   - **Explicit $n=5$ permutation floor disclosure:** For `n = 5` paired seeds, the smallest attainable exact two-sided sign-flip permutation p-value is $2 / 2^5 = 0.0625$. Never claim $p < 0.05$ from an exact sign-flip test with `n = 5`; expand to `n >= 6` ($p_{\min} = 0.03125$) or `n = 10` ($p_{\min} = 0.00195$) when non-parametric $\alpha = 0.05$ resolution is needed. Apply **Holm–Bonferroni** adjustment across the 6 primary knockouts (`A1`–`A6` vs `A0_full`).
5. **Serialization, Invariant & Anti-Suppression Rules:**
   - Strict JSON serialization with `allow_nan=False` everywhere (encode non-finite failure telemetry as explicit sentinel objects such as `{"status": "NON_FINITE", "kind": "nan", "at_step": 1420}` rather than raw JSON `NaN`/`Infinity`).
   - Hard module-tree AST assertions: `A0_full` and `A2`–`A6` MUST contain **zero** `LayerNorm`, `RMSNorm`, `BatchNorm`, `GroupNorm`, or hidden lookup tables; `A1_add_preln` MUST assert Pre-LN **is** active.
   - **Anti-suppression rule:** Null, unexpected, or negative ablation findings and failure-mode boundaries are scientific results, NOT bugs to hide. Log every raw output verbatim under `/Users/gavin/Desktop/deducing/experiments/raw/`.
6. **Domain-Target Instantiation Slots (fill at `[IMPL-AND-GPU-READY]`):**

| Hook Slot | Candidate: `QEC` | Candidate: `Plasma-MHD` | Candidate: `Quantum-NQS` |
|---|---|---|---|
| `[PRIMARY_METRIC]` | Logical error rate `LER` (↓) / threshold $p_{\text{th}}$ (↑) | Rollout normalized RMSE / energy-spectrum error (↓) | Relative ground-state energy error $\Delta E / |E_0|$ (↓) & V-score (↓) |
| `[INVARIANT_ERROR]` | Syndrome/stabilizer parity violation & Pauli commutation error | $\max \|\nabla \cdot \mathbf{B}\|$, total energy/helicity/cross-helicity drift | Total spin $S^2$, magnetization $S_z$, lattice-symmetry & normalization error |
| `[NORM_OBJECT]` | State/belief multivector $S^2$/unit-sphere or Clifford rotor norm | Conserved Casimir / state-manifold norm | Normalized wavefunction / rotor-spin state norm |
| `[LYAPUNOV_FN]` | Free-energy / syndrome-decoder Lyapunov functional $\mathcal{V}(s_k)$ | Entropy/dissipation-compatible METRIPL functional $\mathcal{V}(s_k)$ | Variational energy / metriplectic free-energy functional $\mathcal{V}(s_k)$ |
| `[K_TRAIN]` | `[PILOT_FILL]` | `[PILOT_FILL]` | `[PILOT_FILL]` |
| `[DOMAIN_OOD_AXES]` | Code distance $d$, error rate $p$, correlated/biased noise | $Re, Rm, Pm$, grid resolution $N$, rollout eddy turnovers | Lattice size $L \times L$, frustration $J_2/J_1$, OBC vs PBC |

> **Reference Spec Alignment:** Exact mathematical definitions for the Clifford algebra (`Cl+(3,0)` / `Cl(3,0)` / `Cl(3,0,1)`), de Groote 8-mult factorization, rational Cayley rotor update, adaptive Gilbert damping $\alpha(k)$, non-local coupling / irrep block structure, Lyapunov functional $\mathcal{V}$, and Principal-Axis X-Ray SVD/Schur rotation MUST be bound verbatim to `/Users/gavin/Desktop/deducing/src/ARCHITECTURE_MATH_SPEC.md` when `[IMPL-AND-GPU-READY]` fires.

---

## 1. Single-Component Knockout Ablation Ladder (`A0`–`A6`)

All arms share the exact data split, seed list `[42, 137, 256, 512, 1024]`, optimizer, learning-rate schedule, batch size, and step budget of `A0_full`. Only the single named component is modified per arm.

### Required Metrics Logged for EVERY Arm (and Every Seed)

| Metric Key | Definition | Direction / Target |
|---|---|---|
| `primary_metric` | Domain-specific task error on `id_test` and `ood_test` (`[PRIMARY_METRIC]`) | Domain-defined (record exact direction) |
| `norm_drift_max` | $\max_{k \in [0, K],\, b} \frac{\| \|s_{b,k}\| - \|s_{b,0}\| \|}{\|s_{b,0}\|}$ across rollout | Lower is better; `A0_full` target `< 1e-6` (`fp32`) / `< 1e-12` (`fp64`) |
| `lyapunov_monotone_frac` | Fraction of loop transitions $k \to k+1$ across eval batch satisfying $\mathcal{V}(s_{k+1}) - \mathcal{V}(s_k) \le \tau$ (log BOTH strict $\tau = 0$ and tolerance-adjusted $\tau_{\text{fp32}} = 10^{-6}$ / $\tau_{\text{fp64}} = 10^{-12}$) | Higher is better; `A0_full` target `1.000` (at $\tau$) |
| `invariant_error` | Max/mean domain Casimir / commutation / conservation residual (`[INVARIANT_ERROR]`) | Lower is better |
| `param_count` | Exact trainable scalar parameter count (plus non-trainable buffer count logged separately) | Matched within `±2.0%` for `A4`, `A5` |
| `rodata_bytes` | Compiled ELF `.rodata` section bytes via `size -A` / `objdump` (verifying zero hidden LUTs) | Lower is better (flag any hidden constant expansion) |
| `latency_us` | Steady-state median (`p50`), `p95`, `p99` inference latency in microseconds at canonical batch size `B_ref` (plus crossover sweep hooks) | Lower is better |

**Extended Diagnostics (logged alongside required metrics):**
`readout_drift_vs_k3`, `equilibrium_residual` ($\|[M_K, H_{\text{eff}}(M_K)]\|$), `equivariance_error`, `shaw_mdl_bits` (MDL bits / active coefficients to hit extraction parity `< 1e-5`), `compression_ratio`, `flops_per_step`, `peak_vram_mb`, `bss_bytes`, `nan_inf_count`, `diverged_at_k`, `wall_clock_s`, `train_steps`, `best_val_step`, `grad_norm_p99`.

### 1.1 Primary Required Ablation Matrix (`P0_REQUIRED`)

| Arm ID | Single Change vs `A0_full` | Control / Assertion Contract | Core Causal Hypothesis (Pre-Registered) | Expected Direction vs `A0_full` | Falsification Criterion |
|---|---|---|---|---|---|
| `A0_full` | **None** — Full Metriplectic Clifford v2 + Principal-Axis X-Ray compiler | Assert ZERO `LayerNorm`/`RMSNorm`/`BatchNorm`/`GroupNorm`; exact Clifford product + de Groote 8-mult; rational Cayley rotor; $\alpha(k) > 0$ (`softplus + eps`); non-local coupling; multi-horizon + equilibrium loss; Principal-Axis SVD/Schur rotation | Anchor reference preserving exact manifold norm, monotonic Lyapunov decay, invariance, low MDL, and OOD stability across deep loops | Reference (`0` delta) | Pilot/main fails `norm_drift_max < 1e-6`, `lyapunov_monotone_frac < 1.0`, or parity `< 1e-5` |
| `A1_add_preln` | Re-introduce **Pre-LN (`LayerNorm`)** before each block / recurrent update | Assert `LayerNorm` module count `> 0`; log tiny extra affine params (`2d` per LN layer) separately; keep every other component identical to `A0_full` | Re-introducing `LayerNorm` breaks rotational/metric homogeneity, disrupts conserved norms and Casimir invariants, induces deep-loop norm/gradient distortion, and degrades Lyapunov monotonicity & OOD horizon extrapolation | `norm_drift_max` **worse (↑, `>> 1e-6`)**; `lyapunov_monotone_frac` **worse (↓, `< 1.0`)**; `invariant_error` **worse (↑)**; `primary_metric` **worse on deep/OOD** (may tie or slightly improve on short ID `K=3` — log honestly!) | `A1_add_preln` preserves `norm_drift_max < 1e-6`, `lyapunov_monotone_frac == 1.0`, and matches/beats `A0_full` on `K >= 32` OOD without conservation loss |
| `A2_no_cayley` | Replace **rational Cayley rotor** with unconstrained explicit Euler / residual update $s_{k+1} = s_k + \Delta t \, f(s_k)$ (no Cayley map, no post-hoc renormalization) | Exact param match (same Lie-algebra / generator weights); assert Cayley map call count `== 0`; keep $\alpha(k)$ and zero `LayerNorm` | Removing the exact rational Cayley retraction destroys algebraic $S^2$ / unitary / orthogonal preservation, producing secular norm & Casimir drift proportional to $K \cdot \Delta t^2$ that compounds across deep rollouts | `norm_drift_max` **much worse (↑, `>> 1e-6`, growing with `K`)**; `invariant_error` **worse (↑)**; `lyapunov_monotone_frac` **worse (↓)**; `primary_metric` **worse on deep `K >= 16` / OOD** (possible NaN/blowup at `K=64, 100`) | `A2_no_cayley` achieves `norm_drift_max < 1e-6` and matches `A0_full` across `K = 3..100` without blowup |
| `A3_no_damping_eq` | Remove **adaptive Gilbert damping** ($\alpha(k) \equiv 0$, pure conservative gyro) **AND** remove **multi-horizon / equilibrium fixed-point supervision** (train with single-horizon short readout loss at `K_short` only) | Assert $\alpha(k) \equiv 0$ everywhere and equilibrium/multi-horizon loss weights `== 0`; keep Cayley rotor, Clifford product, non-local coupling, zero `LayerNorm` | Removing dissipative Gilbert damping and equilibrium supervision eliminates contraction toward fixed points, leaving undamped oscillations/limit cycles, breaking monotonic Lyapunov descent, and causing severe `K=3 -> 32+` readout drift even if norm remains bounded | `lyapunov_monotone_frac` **much worse (↓)**; `readout_drift_vs_k3` **much worse (↑)**; `equilibrium_residual` **much worse (↑)**; `norm_drift_max` **stays `< 1e-6`** (Cayley still active — crucial diagnostic sanity check!); `primary_metric` **worse at `K >= 16`** | `A3_no_damping_eq` keeps `lyapunov_monotone_frac >= 0.99` and zero `K=3 -> 32` readout drift |
| `A4_no_clifford` | Replace **exact Clifford geometric product / de Groote 8-mult** bilinear operator with a standard **dense / MLP mixing** layer at matched params | `param_count` within `±2.0%` of `A0_full`; keep zero `LayerNorm`, Cayley/norm wrapper where mathematically well-defined (document exact interface adaptation), damping, and non-local topology; log `flops_per_step` and `rodata_bytes` | Replacing exact Clifford geometric mixing with generic dense/MLP layers breaks intrinsic grade/equivariance structure, degrades OOD generalization & sample efficiency, increases multiplier/register cost relative to de Groote 8-mult, and inflates `rodata_bytes` / MDL | `primary_metric` **worse (esp. OOD)**; `equivariance_error` **worse (↑)**; `invariant_error` **worse (↑)**; `latency_us` **worse (↑)** at matched expressive rank (or lower efficiency per FLOP); `rodata_bytes` **>= `A0_full`** | `A4_no_clifford` matches or beats `A0_full` on `id_test`, `ood_test`, `equivariance_error`, and `latency_us` at matched params |
| `A5_no_nonlocal` | Remove **non-local coupling / symmetry-equivariant irrep factorization** (replace with purely local / token-wise or unfactorized local mixing at matched params) | `param_count` within `±2.0%` of `A0_full`; keep Clifford product, Cayley rotor, Gilbert damping, zero `LayerNorm`, and X-Ray pipeline | Removing non-local coupling and irrep factorization blinds the state update to long-range algebraic correlations (frustration loops, non-local syndromes, global MHD modes), causing severe degradation on large-scale/OOD instances | `primary_metric` **worse (mild on small ID, severe ↑ on OOD scale)**; `invariant_error` **worse (↑)** on global invariants; `rodata_bytes` **neutral or worse**; `latency_us` **slightly better or neutral** (honestly record if faster!) | `A5_no_nonlocal` matches or beats `A0_full` across both ID and large-scale OOD (`O2`) |
| `A6_no_xray_rot` | Skip **Principal-Axis SVD/Schur rotation** prior to rank truncation, compression, and closed-form extraction (compress directly in raw training coordinates) | Identical trained checkpoint weights as `A0_full` (`diff == 0` pre-extraction — **exact paired causal test!**); sweep retention ratios `r ∈ {100%, 50%, 25%, 12.5%, 6.25%}` (plus top-`m` modes) | Raw training coordinates smear low-rank coupled dynamics across dense off-diagonal entries (**Shaw rotation-cliff**); skipping SVD/Schur principal-axis alignment causes catastrophic MDL inflation, severe post-compression error cliff, larger `.rodata`, and extraction/optimization collapse at equal rank | `shaw_mdl_bits` **much worse (↑)**; `compression_ratio` **much worse (↓)**; `primary_metric` **much worse after equal-rank compression (↑ cliff)**; `rodata_bytes` **much worse (↑)**; `norm_drift_max`/`invariant_error` **neutral at `r=100%`, worse at `r < 100%`** | Raw-coordinate extraction achieves equal or lower MDL bits, `.rodata` bytes, and post-compression error across `r <= 25%` |

> **Special note on `A6_no_xray_rot`:** Because `A6` operates on the **exact same trained seed checkpoints** as `A0_full`, it adds near-zero GPU training cost while yielding the cleanest possible paired causal measurement of the Shaw rotation-cliff MDL gap. Also log the **compression-ratio vs error curve** (full Pareto frontier) across retention fractions `r`, not just a single point.

### 1.2 Optional Diagnostic Sub-Ablations (`P1_DIAGNOSTIC` — Run Only If Budget Allows or Reviewer Needs Disentanglement)

| Sub-Arm ID | Change | Purpose |
|---|---|---|
| `A1b_add_preln_noaffine` | `LayerNorm(elementwise_affine=False)` | Separates pure sphere-projection distortion from learned $\gamma, \beta$ rescaling |
| `A2b_renorm_euler` | Explicit Euler + post-hoc `s / ||s||` renormalization | Separates crude norm projection from exact Cayley symplectic/group-manifold geometry |
| `A3a_no_damping_only` | $\alpha(k) \equiv 0$, **keep** multi-horizon + equilibrium loss | Isolates Gilbert damping necessity from loss supervision |
| `A3b_no_eq_sup_only` | Keep $\alpha(k) > 0$, **remove** equilibrium/multi-horizon loss | Isolates equilibrium supervision necessity from architectural damping |
| `A4b_dense_bilinear` | Matched-param unconstrained bilinear map (no Clifford relations) | Separates bilinear interaction capacity from Clifford algebra & de Groote structure |
| `A6b_random_orth_rot` | Apply random Haar orthogonal rotation instead of SVD/Schur | Confirms gains come from **principal-axis alignment**, not arbitrary orthogonal rotation |

---

## 2. Extreme OOD & Scaling Stress Suite (`O1`–`O5`)

All OOD stress tests run **zero-shot** (no test-time retraining or test-time hyperparameter retuning) on the trained checkpoints of `A0_full` plus key comparator arms (`A1_add_preln`, `A2_no_cayley`, `A3_no_damping_eq`, and the strongest real SOTA baseline from `02_main_multiseed_plan.md`).

### `O1` — Loop / Rollout Horizon Extrapolation
- **Sweep:** `K ∈ [3, 8, 16, 32, 64, 100]` (append `K = 256, 1000` ONLY as an optional extreme sanity probe if latency permits).
- **Checks at every `K`:**
  - `norm_drift_max` (hard target: `< 1e-6` in `fp32`, `< 1e-12` in `fp64` across ALL `K` up to `100`!).
  - `lyapunov_monotone_frac` (hard target: `1.000` within machine-epsilon tolerance $\tau$; also report strict $\Delta\mathcal{V}_k \le 0$ rate alongside worst positive excursion $\max_k (\mathcal{V}_{k+1} - \mathcal{V}_k)$).
  - `readout_drift_vs_k3`: $|y_K - y_3|$ (and $|y_K - y_{K_{\text{train}}}|$) to confirm asymptotic fixed-point stability.
  - `equilibrium_residual`: $\|[M_K, H_{\text{eff}}(M_K)]\|$ decay profile vs $K$.
  - `tail_oscillation_amp`: peak-to-peak fluctuation over final 20% of loop steps.
  - `diverged_at_k`: earliest $K$ where non-finite value or norm $> 10^3$ occurs (or `null` if stable).
  - `primary_metric`, `invariant_error`, and `latency_us`.
- **Expected Failure Separation:** `A0_full` remains flat/improving with bounded norm drift `< 1e-6` and `100%` Lyapunov monotonicity through `K = 100`; `A1_add_preln` loses conservation immediately; `A2_no_cayley` accumulates secular drift/blowup; `A3_no_damping_eq` drifts or limit-cycles.

### `O2` — Domain-Parameter OOD Scaling (Cleanly Templated Hooks)
Instantiate the winning breakthrough block immediately upon `[IMPL-AND-GPU-READY]`, leaving unused hooks marked `NOT_APPLICABLE`:

1. **`QEC` Decoder Hook**
   - Code distance scaling: `d ∈ [3, 5, 7, 9, 11]` (plus `13` if memory allows); evaluate zero-shot transfer from training distance(s) `d_train` to larger unseen distances.
   - Physical error rate sweep: `p ∈ [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15]` (spanning deep sub-threshold through above-threshold $p > p_{\text{th}}$).
   - Noise-model OOD shift: standard depolarizing (ID) → biased $Z/X$ noise ($\eta \in \{10, 100\}$), correlated two-qubit/space-time bursts, phenomenological measurement error, and erasure faults.
   - Check exact stabilizer/syndrome parity consistency (`invariant_error == 0` for valid corrections), logical failure curve scaling slope, and threshold crossing.
2. **`Plasma-MHD` Closure Hook**
   - Reynolds / magnetic Reynolds sweep: `(Re, Rm) ∈ [(1e2, 1e2), (5e2, 5e2), (1e3, 1e3), (5e3, 5e3), (1e4, 1e4), (5e4, 5e4)]` plus mismatched magnetic Prandtl numbers `Pm = Rm / Re ∈ [0.1, 1.0, 10.0, 100.0]`.
   - Grid resolution / super-resolution OOD: `N ∈ [32, 64, 128, 256]` (2D) or `[16, 32, 64]` (3D) relative to `N_train`.
   - Temporal rollout extrapolation: `T / T_eddy ∈ [1, 2, 5, 10, 20]`.
   - Check $\max \|\nabla \cdot \mathbf{B}\|$, total energy $E(t)$ balance (exact dissipation rate vs SGS flux), cross-helicity $H_c$, magnetic helicity $H_m$, and inertial-range spectral slope recovery.
3. **`Quantum-NQS` Frustrated Spin Hook**
   - Lattice size scaling: `L × L` with `L ∈ [4, 6, 8, 10]` (plus 1D chain length if applicable), zero-shot transfer where architecture is size-equivariant.
   - Frustration ratio sweep: `J_2 / J_1 ∈ [0.0, 0.2, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 1.0]` spanning Néel phase, maximally frustrated QSL window (`0.45–0.60`), and striped/collinear phase.
   - Boundary-condition shift: periodic (PBC) ↔ open (OBC) / twisted boundaries.
   - Check relative energy error vs ED/DMRG/QMC oracle, V-score variance metric, magnetization/spin-$S^2$ conservation, and lattice-symmetry equivariance error.

### `O3` — Input Perturbation, Corruption & Symmetry-Equivariance Stress
- **Additive noise sweep:** Gaussian / domain-native noise levels `σ ∈ [0.0, 1e-4, 1e-3, 1e-2, 5e-2, 1e-1, 2.5e-1, 5e-1, 1.0]` (report exact SNR or flip-rate equivalent).
- **Input scale shift:** multiply input amplitude by `[0.5, 1.0, 2.0, 5.0, 10.0]` (verifying bounded stability of Cayley rotor and invariance of normalized state manifolds).
- **Missing / masked observations:** random feature/syndrome/sensor masking fractions `[0.0, 0.05, 0.10, 0.25, 0.50]`.
- **Symmetry-group equivariance audit:** apply random exact group actions $g \in G$ (e.g., $SO(3)$/$O(3)$ rotations, $SU(2)$ spin rotations, lattice $C_{4v}$/translations, or Pauli gauge swaps as appropriate for the domain) and measure `equivariance_error = ||g · f(x) - f(g · x)|| / ||f(x)||` across `100` random group elements per seed.

### `O4` — Numerical Precision Conservation Audit (`fp64` vs `fp32` vs `tf32` vs `bf16`)
Evaluate `A0_full` (and `A2_no_cayley` as contrast) on identical eval inputs & horizons `K ∈ {3, 16, 32, 100}` across:

| Precision Mode | Unit Roundoff $u$ | Rotor Accumulation | Expected `norm_drift_max` Scaling | Audit Purpose |
|---|---|---|---|---|
| `fp64` | `1.11e-16` | `fp64` | `O(K · 1e-15)` (target `< 1e-12`) | Exact algebraic ground-truth oracle; isolates discretization/model error from rounding |
| `fp32_strict` | `5.96e-8` | `fp32` (`allow_tf32=False`) | `O(K · 1e-7)` (target `< 1e-6`) | Primary paper conservation mode |
| `fp32_tf32` | `4.88e-4` | `tf32` matmul + `fp32` add | `O(K · 1e-4)`–`1e-3` | Flags silent TF32 precision loss on H100! |
| `bf16_pure` | `3.91e-3` | `bf16` everywhere | `O(K · 1e-2)` (expected breach!) | Exposes exact conservation failure of naive `bf16` recurrence |
| `bf16_fp32_rotor` | `3.91e-3` / `5.96e-8` | `bf16` lift + `fp32` Cayley rotor | Target `< 1e-6` | Practical high-throughput mixed-precision contract |
| `fp16_diagnostic` | `4.88e-4` | `fp16` (optional) | Watch for underflow/overflow NaNs | Optional completeness check on narrow exponent range |

Check `max_abs_err` vs `fp64` oracle, `norm_drift_max`, `lyapunov_monotone_frac`, Cayley denominator min value $\min(1 + \|\omega\|^2)$, overflow/underflow counts, and `latency_us` throughput tradeoff.

### `O5` — Cross-Kernel / Compiler Parity Under OOD Stress
Confirm compiled AVX-512 C and fused `sm_90` CUDA kernels maintain `max_abs_err < 1e-5` (and `max_rel_err < 1e-4`) vs PyTorch `fp32_strict` not just on ID inputs, but also at **OOD corners**: `K = 100`, max noise `σ = 1.0`, scale `10×`, and largest `O2` domain size. Flag any `fma` contraction, fast-math reciprocal (`__frcp_rn` vs approx), or denormal discrepancy immediately to `@ri-fixrerun`.

---

## 3. Honest Failure-Mode & Scope-Boundary Probing (`B1`–`B6` → §6 Limitations)

The goal of this section is **actively finding where Metriplectic Clifford v2 breaks or loses its advantage** — establishing crisp, quantitative scope boundaries rather than cherry-picking only favorable regimes.

### 3.1 Systematic Boundary-Bracketing Protocol
For every probe `B1`–`B6`:
1. Run a **coarse sweep** (5–8 points on a log or domain-natural grid, 3 pilot seeds) spanning an expected-winning regime to an expected-failing regime.
2. Identify the **transition bracket** `[x_pass, x_fail]` where either:
   - `A0_full` degrades below the matched unstructured baseline (MLP/Transformer/LUT) beyond 1 SE, OR
   - `norm_drift_max > 1e-6`, OR
   - `lyapunov_monotone_frac < 0.99`, OR
   - `primary_metric` exceeds a pre-registered failure tolerance (e.g., `2×` ID error or physical threshold breach).
3. Perform **3 steps of midpoint / bisection refinement** inside `[x_pass, x_fail]` to estimate the exact breakdown threshold $x^*$.
4. Re-evaluate the final bracket (`x_below`, `x*`, `x_above`) with **`n >= 5` matched seeds** (use `n = 10` if close to the boundary).
5. Record the exact breakdown threshold $x^* \pm \text{SE}$, failure signature, and root-cause class verbatim for **Section 6 (Limitations & Scope Boundaries)** of the paper.

### 3.2 Six Mandatory Failure-Mode Probes

| Probe ID | Failure Regime Targeted | Swept Knob | Expected Failure Signature & Root Cause | Baseline Comparator |
|---|---|---|---|---|
| `B1_memory_dominated` | **High-entropy / memory-dominated regime (`Operator ⊥ Memory`)** | Unstructured associative lookup cardinality / non-Markovian memory entropy / arbitrary table rank `H` (synthetic controlled companion + hardest high-entropy domain slice) | Geometric/algebraic operators cannot beat the pigeonhole / MDL lower bound for incompressible lookup tables: error rises sharply past $H^*$, approaching random/majority guessing while dense LUT/Transformer memorizes capacity-bound facts | Matched-param / matched-byte LUT, MLP, or Transformer |
| `B2_strong_coupling_nonintegrable` | **Extreme strong-coupling / chaotic / non-integrable boundary** | Stiffness / Lyapunov exponent $\lambda_{\max}$; domain knob: $p > p_{\text{th}}$ (`QEC`), extreme $Re, Rm$ (`MHD`), or $J_2/J_1 \in [0.45, 0.60]$ frustrated critical window (`NQS`) | Chaos-amplified trajectory divergence, spectral ill-conditioning, nodal/sign-structure complexity, or phase-transition critical slowing causes prediction error & optimization variance to explode past $x^*$ (even while norm stays `< 1e-6` — report this distinction honestly!) | Best real SOTA baseline |
| `B3_capacity_saturation` | **Capacity saturation & X-Ray rank inflation** | Model width / multivector channels / coupled mode rank (from severe underparameterization to `4×`–`8×` nominal size) | Beyond task intrinsic dimension, OOD plateaus or overfits slightly, AND Principal-Axis SVD singular-value spectrum fattens (compression ratio drops, `rodata_bytes` grows), marking the loss of compact closed-form interpretability | `A0_full` across width sweep + `A4_no_clifford` |
| `B4_broken_symmetry_dissipation` | **Symmetry-breaking / open driven non-GENERIC boundary** | Controlled mixing coefficient $\eta \in [0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]$ injecting symmetry-breaking terms or active external energy pumping (violating closed conservation / $\alpha > 0$) | Hard geometric & dissipative inductive bias becomes misspecified beyond $\eta^*$; unbiased unconstrained baseline overtakes `A0_full` once real dynamics genuinely violate conservation/symmetry | Unconstrained dense/Transformer baseline (`A4_no_clifford`) |
| `B5_precision_cliff` | **Low-precision rotor collapse frontier** | Joint `(precision, K, stiffness)` frontier (`bf16_pure`, `tf32`, `fp32_strict` across `K = 3..100`) | Maps the exact horizon $K^*(\text{prec})$ where rounding error breaks `norm_drift_max < 1e-6` or `lyapunov_monotone_frac == 1.0`, giving practitioners concrete deployment guidance | `A0_full` in `fp64` |
| `B6_clifford_overhead_crossover` | **Algebraic overhead on non-geometric / tiny tasks** | Dimension/task structure (non-geometric permutation/tabular control vs geometric task; batch sizes `B = 1..65,536`) | Identifies small-batch or non-geometric regimes where Clifford product / Cayley solve overhead loses latency or accuracy vs plain linear/dense layers — honest statement of when *not* to use Metriplectic Clifford v2 | Matched-param MLP / plain linear kernel |

### 3.3 Section 6 (Limitations) Reporting Table Template

Every completed probe fills one row of this table before submission to `figures-paper-lead`:

| Probe ID | Regime Tested | Breakdown Threshold $x^* \pm \text{SE}$ (`n >= 5`) | Failure Metric & Signature | First-Line Root Cause | Honest Paper Statement / Mitigation |
|---|---|---|---|---|---|
| `B1_memory_dominated` | `[FILL]` | `[FILL]` | `[FILL]` | `Operator ⊥ Memory` / MDL lower bound | `[FILL]` |
| `B2_strong_coupling_nonintegrable` | `[FILL]` | `[FILL]` | `[FILL]` | Chaos / stiffness / phase transition | `[FILL]` |
| `B3_capacity_saturation` | `[FILL]` | `[FILL]` | `[FILL]` | Intrinsic-rank exhaustion / spectrum flattening | `[FILL]` |
| `B4_broken_symmetry_dissipation` | `[FILL]` | `[FILL]` | `[FILL]` | Inductive-bias misspecification ($\eta > \eta^*$) | `[FILL]` |
| `B5_precision_cliff` | `[FILL]` | `[FILL]` | `[FILL]` | Finite-precision unit roundoff accumulation | `[FILL]` |
| `B6_clifford_overhead_crossover` | `[FILL]` | `[FILL]` | `[FILL]` | Algebraic overhead without geometric symmetry | `[FILL]` |

---

## 4. Execution Order, Budget Guardrails & Raw Artifact Contract

### 4.1 Phased Wave Execution (Under `$35` Warn / `$50` Hard ORX Cap)

1. **Wave 1 — Core Knockouts (`P0_REQUIRED`, 5 seeds each):**
   - Reuse already-verified `A0_full` checkpoints from `ri-main` (zero wasted re-compute; verify SHA-256 match!).
   - Run `A1_add_preln`, `A2_no_cayley`, `A3_no_damping_eq`, `A4_no_clifford`, `A5_no_nonlocal` training + eval (`5` seeds each).
   - Run `A6_no_xray_rot` extraction & retention sweep directly on `A0_full` checkpoints (minutes, near-zero GPU cost).
2. **Wave 2 — Extreme OOD & Precision Stress (`O1`–`O5`, inference-dominant):**
   - Run `O1` (`K=3..100`), `O2` (domain scaling), `O3` (perturbation/equivariance), `O4` (`fp64`/`fp32`/`tf32`/`bf16`), and `O5` (cross-kernel OOD parity) on Wave 1 checkpoints.
3. **Wave 3 — Failure-Mode Boundary Probing (`B1`–`B6`) & Optional `P1_DIAGNOSTIC` Sub-Ablations:**
   - Gate Wave 3 on remaining ORX dollar headroom (`projected_total_usd <= 35.0` green; `35–50` requires explicit `@run-iterate-lead` sign-off; `> 50.0` HARD STOP).
   - Execute `B1`–`B6` bracketing first (`P0_BOUNDARY` for §6 honesty!), then `A1b/A2b/A3a/A3b/A4b/A6b` if budget remains and disambiguation is needed.

### 4.2 Expected Output Layout & SHA-256 Contract

```text
/Users/gavin/Desktop/deducing/experiments/raw/
├── ablations/
│   ├── A0_full/seed_{42,137,256,512,1024}/metrics.json
│   ├── A1_add_preln/seed_*/metrics.json
│   ├── A2_no_cayley/seed_*/metrics.json
│   ├── A3_no_damping_eq/seed_*/metrics.json
│   ├── A4_no_clifford/seed_*/metrics.json
│   ├── A5_no_nonlocal/seed_*/metrics.json
│   ├── A6_no_xray_rot/seed_*/extraction_curve.json
│   └── ablation_summary.json          # Aggregated ddof=1, 95% t-CI, exact p, Holm-Bonferroni
├── ood/
│   ├── O1_horizon_extrapolation/raw.json
│   ├── O2_domain_scaling/raw.json
│   ├── O3_perturbation_equivariance/raw.json
│   ├── O4_precision_audit/raw.json
│   └── O5_cross_kernel_ood_parity/raw.json
└── boundaries/
    ├── B1_memory_dominated/sweep.json
    ├── B2_strong_coupling_nonintegrable/sweep.json
    ├── B3_capacity_saturation/sweep.json
    ├── B4_broken_symmetry_dissipation/sweep.json
    ├── B5_precision_cliff/sweep.json
    ├── B6_clifford_overhead_crossover/sweep.json
    └── limitations_summary.json       # Feeds Section 6 verbatim
```

Every JSON artifact MUST:
- Pass `json.loads(..., allow_nan=False)` (Wait: `json.loads` uses `parse_constant` in Python stdlib and `json.dumps(..., allow_nan=False)` rejects `NaN`/`Infinity` — validate with a custom `parse_constant` raising `ValueError` on read AND `allow_nan=False` on write!).
- Record `git_or_src_sha256`, `dataset_split_sha256`, `matrix_sha256` (of locked `ablation_matrix_template.json`), `seed`, `hardware_info`, `precision_mode`, and `elf_audit_rodata_bytes` where compiled.
- Include atomic `.sha256` manifest entries so `audit-exp-lead` Round 1 & Round 2 and `figures-paper-lead` ingest verified raw files ONLY.

### 4.3 Unexpected-Result Triage Protocol

- **If `A1_add_preln` or `A2_no_cayley` does NOT break conservation:** Do NOT delete or alter the run; first inspect module-tree assertions and verify `LayerNorm` / Euler step actually executed (not bypassed by a dead branch!). If legitimately bypassed = implementation bug → escalate to `@run-iterate-lead` + `@ri-fixrerun`, fix, re-run with versioned manifest. If genuinely active and still stable = genuine finding → report honestly and explain why (e.g., short horizon or tiny step size `dt`).
- **If `A4_no_clifford` or `A5_no_nonlocal` ties/beats `A0_full`:** First verify parameter/FLOP fairness and ensure no hidden data leak or bug in `A0_full`; if real, log honestly as either a real architectural insight (triggering v2.x iteration via `@run-iterate-lead`) or an explicit §6 limitation.
- **If `A6_no_xray_rot` fails to show a Shaw rotation-cliff gap:** Inspect whether the SVD/Schur rotation is actually changing basis (check orthogonality & off-diagonal energy ratio before vs after) and test across tighter rank budgets `r ∈ {25%, 12.5%, 6.25%}`; report flat spectrum honestly if intrinsic rank is isotropic.

### 4.4 Pre-Run Matrix Validation Command

```bash
python3 -c '
import json, pathlib
p = pathlib.Path("/Users/gavin/Desktop/deducing/experiments/run_plans/ablation_matrix_template.json")
def forbid_const(c): raise ValueError(f"Non-standard JSON constant: {c}")
raw = p.read_text(encoding="utf-8")
data = json.loads(raw, parse_constant=forbid_const)
json.dumps(data, allow_nan=False)
assert len(data["execution_contract"]["required_seeds"]) >= 5
assert set(a["arm_id"] for a in data["ablation_arms"]) == {
    "A0_full","A1_add_preln","A2_no_cayley","A3_no_damping_eq",
    "A4_no_clifford","A5_no_nonlocal","A6_no_xray_rot"
}
print("PASS:", p.name, "arms=", len(data["ablation_arms"]), "ood_axes=", len(data["ood_stress_axes"]), "probes=", len(data["failure_mode_boundary_probes"]))
'
```
