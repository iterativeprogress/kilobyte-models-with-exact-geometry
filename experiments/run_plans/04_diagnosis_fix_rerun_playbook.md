# 04 — Rapid Diagnosis, Dialing-In, Bug Fixing & Audit-Driven H100 Re-Run Playbook

**Owner:** `ri-fixrerun` (under `@run-iterate-lead`)  
**Status:** Phase 1 template — ready for immediate activation at `[IMPL-AND-GPU-READY]` (domain hooks parameterized; zero GPU jobs launched in Phase 1).  
**Companion Artifacts:**
- `01_pilot_parity_gate.md` / `pilot_gate_checker.py` (Pilot Gate trigger source)
- `02_main_multiseed_plan.md` / `manifest_schema.py` (Multi-seed execution & SHA-256 manifest contract)
- `03_ablations_ood_plan.md` / `ablation_matrix_template.json` (Ablation & OOD failure boundary checks)
- `audit_triage_template.json` (Append-only structured tracker for Pilot defects, Iterative Tuning rounds, and Audit R1/R2 findings)

---

## 0. Scope, Golden Rules & SLA Matrix

### 0.1 Trigger Sources
Activate this playbook immediately whenever any of the following fires **before `orx-compute-lead` tears down the H100**:
1. **Pilot Gate FAIL** (`ri-pilot` / `pilot_gate_checker.py` exit non-zero).
2. **Runtime / Metric Anomaly** during `ri-main` or `ri-ablations` (NaN/Inf, norm drift `>= 1e-6`, deep-loop readout drift, throughput sawtooth, baseline mismatch, underperformance vs SOTA).
3. **`audit-exp-lead` Round 1 Findings** (any `CRITICAL`, `MAJOR`, or `MINOR` defect).
4. **`audit-exp-lead` Round 2 Findings** (any residual or regression defect prior to final teardown).

### 0.2 Non-Negotiable Golden Rules
1. **Fix locally before spending H100 seconds:** Reproduce the failure on CPU / 1-seed micro-batch and pass a deterministic regression test before launching any GPU re-run.
2. **Never destructively overwrite prior evidence:** Failed or superseded outputs stay archived (e.g., `experiments/raw/superseded_r1/` or immutable `<exp>_r1/` tags). New re-runs write ONLY to cleanly versioned paths (`*_r2/`, `*.r2.json`) via atomic write + `fsync` + `os.replace`.
3. **Zero cherry-picking / zero silent tuning:** Every defect, architecture iteration, hyperparameter probe, and rejected/negative run MUST be appended to the active copy of `audit_triage_template.json` (`experiments/raw/audit_triage.json` once live).
4. **Hard ORX budget discipline:** `$35.00` warning cap, **`$50.00` hard cap** (out of `$150.00` account limit). Reserve `>= $12.00` (`>= 24%`–`30%`) for Audit R1/R2 fixes and re-runs. Never launch a re-run if `spent_usd + est_rerun_usd > 50.00` without escalating to `@run-iterate-lead`.
5. **Strict teardown lock:** `orx-compute-lead` MUST NOT tear down the H100 until (a) all `CRITICAL`/`MAJOR` triage items are `VERIFIED_PASS`, (b) `orx-sync` confirms 100% local == remote SHA-256 parity, and (c) `audit-exp-lead` Round 2 issues formal `PASS`.

### 0.3 Turnaround SLA & Escalation Matrix

| Severity | Trigger Examples | Diagnosis SLA | Re-Run Scope | Budget Gate | Sign-Off Required |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`CRITICAL`** | NaN/Inf, parity `>= 1e-5`, norm drift `>= 1e-6`, data leak, broken/unfair baseline altering headline claim, hidden `.rodata` LUT, `< 5` seeds on headline, SHA-256 mismatch, spend risk `> $50` | `<= 15 min` | Full dependent arm(s) + all matched seeds if shared code changes | Escalate immediately if est. cost `> $5` | `ri-fixrerun` → `@run-iterate-lead` → `audit-exp-lead` R2 |
| **`MAJOR`** | Deep-loop `K=3 -> 32+` drift, sustained NVML sawtooth invalidating throughput claim, missing OOD/ablation cell, `ddof=1`/CI mismatch, missing `p95`/`p99` latency, unlogged tuning tweak | `<= 25 min` | Affected arm/sweep/seed(s) or full recompute if stats-only | Proceed if within reserve (`<= $35` total or approved slice) | `ri-fixrerun` → `@run-iterate-lead` → `audit-exp-lead` R2 |
| **`MINOR`** | Schema typo, missing env metadata field, formatting mismatch, non-load-bearing doc/label omission (raw metrics unchanged) | `<= 10 min` | Metadata patch + JSON/SHA-256 refresh (zero GPU if code/data unchanged) | `$0.00` target | `ri-fixrerun` → `audit-exp-lead` R2 |

### 0.4 End-to-End Triage Flow

```mermaid
flowchart TD
    A["Failure / Audit Finding"] --> B["Log TRIAGE-XXX + sha256_before"]
    B --> C{"Classify Defect"}
    C -->|"NaN / drift >= 1e-6"| D["(a) Numerical Stability Triage"]
    C -->|"K=3 -> 32+ drift"| E["(b) Deep-Loop Readout Triage"]
    C -->|"AVX-512 / sm_90 >= 1e-5"| F["(c) Kernel Parity Binary Search"]
    C -->|"NVML Sawtooth"| G["(d) Host-Starvation & Fusion Triage"]
    C -->|"Weak Baseline / < SOTA"| H["(e) Anti-Strawman & Arch Iteration"]
    C -->|"Audit R1 / R2 Defect"| I["(f) Atomic Fix & Re-Run Protocol"]
    D --> J["Minimal Surgical Fix + Local Regression Test"]
    E --> J
    F --> J
    G --> J
    H --> J
    I --> J
    J --> K{"Budget <= $50 & Test PASS?"}
    K -->|"No"| L["Stop & Escalate to @run-iterate-lead"]
    K -->|"Yes"| M["Targeted H100 Re-Run -> Versioned Path"]
    M --> N["Update SHA-256 + Manifest + audit_triage.json"]
    N --> O["Full orx-sync & Local/Remote SHA-256 Parity"]
    O --> P{"All R1/R2 Items Closed?"}
    P -->|"Yes"| Q["Signal audit-exp-lead Round 2 -> Teardown ONLY After PASS"]
    P -->|"No"| A
```

---

## 1. (a) Numerical Instability / NaN / Norm Drift (`>= 1e-6`)

**Pass Targets:** Zero NaN/Inf in forward outputs, losses, and gradients; invariant/norm drift `< 1e-6` (`fp32`) and `< 1e-12` (`fp64`) across full loop horizon `K`; strict Gilbert damping positivity `alpha(k) > 0`; zero `LayerNorm` inside Metriplectic Clifford v2 blocks.

### 1.1 Exact Ordered Triage Protocol (Stop at First Root Cause)

1. **Pinpoint First Divergent Step, Op & Pass (Forward vs Backward)**
   - Run a **1-seed, small-batch (`B <= 4`), short-horizon (`K <= 16`) deterministic repro** with `torch.autograd.set_detect_anomaly(True)` (diagnostic run only — disable afterward for throughput).
   - Register per-step diagnostics at every Clifford loop iteration `k = 0 .. K`: `is_finite`, `min/max`, `||M_k||`, `||M_k|| - ||M_0||`, `||omega_k||`, `alpha_k`, `||H_eff(M_k)||_2`, `E_lyap(k)`, and per-parameter gradient norms.
   - Distinguish: **(i)** forward blowup (`M_k` diverges before `.backward()`), **(ii)** backward-only NaN (finite forward, `0/0` or overflow in `sqrt`, `div`, `log`, `softplus`, or Cayley adjoint), or **(iii)** slow secular norm drift (`O(K * eps_mach)` crossing `1e-6` only at high `K`).

2. **Check Step Size `dt` vs Spectral Norm of Effective Field `||H_eff||_2`**
   - Compute the dimensionless stiffness number `sigma_k = dt * ||H_eff(M_k)||_2` (estimate top singular value via 5–10 steps of power iteration or exact eigendecomposition for small matrix dimension).
   - **Rule of thumb:** If `sigma_k > 0.5` (oscillatory stiffness) or `dt * alpha_k * ||H_eff||_2 >= 1.0` (explicit damping overshoot flipping Lyapunov sign), halve `dt` (`dt -> dt/2, dt/4`) or insert bounded adaptive sub-stepping `n_sub = ceil(sigma_k / 0.25)` inside the discrete rotor update.
   - Verify whether `dt` is a learnable parameter escaping positivity/bounds; reparameterize as `dt = dt_max * sigmoid(u)` or `clamp(softplus(u), dt_min, dt_max)`.

3. **Check Cayley Rotor Denominator Conditioning (`1 + ||omega||^2 > 0`)**
   - For vector/bivector Cayley map with generator `omega` (or skew-symmetric matrix `Omega = -Omega^T`):
     - Check **overflow before squaring**: if `||omega|| > 1e18` in `fp32` (`> 1e150` in `fp64`), `1 + ||omega||^2` overflows to `+inf`, producing `inf / inf = NaN`. Scale/clamp generator tangent norm or use `hypot`-style rescaling `s = max_i |omega_i|; denom = s^2 * ((1/s)^2 + ||omega/s||^2)` in diagnostics and guard `s` via tangent-space clipping.
     - Check **catastrophic cancellation** in numerator `(1 - ||omega||^2)` when `||omega|| ≈ 1`: verify rational Cayley form preserves `||q|| = 1` identically in exact arithmetic; inspect `||R^T R - I||_F` and `|det(R) - 1|` on the exact matrix/rotor.
     - Check **skew-symmetry defect** for matrix Cayley `(I - (dt/2) Omega)^{-1} (I + (dt/2) Omega)`: enforce `Omega = 0.5 * (A - A^T)` explicitly; assert `||Omega + Omega^T||_F <= 1e-6 * (1 + ||Omega||_F)`. Verify condition number `kappa(I - (dt/2) Omega)` stays well below `1 / sqrt(eps_mach)`.
     - Confirm **zero `bf16` / `tf32`** truncation inside the Cayley solve.

4. **Enforce Strict Gilbert / Metriplectic Damping Positivity (`alpha > 0`)**
   - Never use raw linear output, `ReLU` (`alpha = 0` dead zone), or unguarded `exp` (overflow) for `alpha`.
   - Enforce: `alpha(k) = F.softplus(z_k, beta=1.0, threshold=20.0) + eps_alpha` with `eps_alpha` in `[1e-6, 1e-4]`, optionally upper-clamped (`min(alpha, alpha_max)`) if `dt * alpha * ||H_eff||` breaks monotonic discrete Lyapunov descent.
   - Check `z_k` histogram for runaway saturation (`z_k < -30` collapses to floor; `z_k > 30` triggers overdamped stiffness) and inspect sign of `dL/dz_k`.
   - Confirm **zero `LayerNorm` / `RMSNorm` / `BatchNorm`** accidentally exists inside any Metriplectic Clifford v2 module (grep + module-tree assertion).

5. **Promote Rotor Inner Accumulation to `fp64`**
   - Promote ONLY the inner rotor/Cayley arithmetic, norm/invariant reductions, and Clifford geometric-product accumulation (`de Groote` 8-mult or bivector commutator) to `torch.float64` (double in C/CUDA) while keeping outer feature tensors in `fp32` if memory/bandwidth matters.
   - Re-test norm drift across `K = 3, 8, 16, 32, 64, 100`:
     - If `fp32` gave `3e-6` at `K=64` and `fp64` inner rotor gives `< 1e-12` (or `< 1e-7` after final cast back to `fp32`), root cause is confirmed as rounding accumulation, NOT broken Lie–Poisson algebra.
     - Note any throughput impact of `fp64` rotor inner accumulation in `audit_triage.json` and re-benchmark parity/latency.

6. **Apply Gradient Clipping in Lie Algebra Tangent Space**
   - Replace naive global Euclidean clipping *after* retraction or arbitrary weight clamping with **tangent-space clipping** on generator/bivector gradients BEFORE updating the Lie algebra element:
     - Project gradient onto tangent space (e.g., `G_skew = 0.5 * (G - G^T)` for `so(n)` / bivector grade mask for `spin(p,q)`).
     - Clip norm strictly in the tangent metric: `if ||G_tan|| > c: G_tan *= c / (||G_tan|| + 1e-12)`.
   - Verify LR warmup (`5%–10%` of total steps), AdamW `eps` (`1e-8` standard in `fp32`, never `0.0`), and weight decay **excluded** from `dt`, `alpha` bias, and Cayley scaling scalars.

7. **Regression Test & Exit Criterion**
   - Pin a minimal unit test feeding synthetic stiff inputs (`||H_eff||` at `10x` nominal, `omega = 0`, `||omega|| = 1e4`, `z_alpha = -50`) asserting: finite forward + backward, `||Omega + Omega^T||_F < 1e-12` (`fp64`), `alpha >= eps_alpha`, `max_abs_norm_drift < 1e-6` (`fp32`) / `< 1e-12` (`fp64`), and `lyapunov_monotone_frac == 1.0`.

### 1.2 Minimal Diagnostic Hook Snippet (PyTorch)

```python
import torch

def check_rotor_step(k: int, m: torch.Tensor, m0_norm: torch.Tensor,
                     omega: torch.Tensor, alpha: torch.Tensor,
                     h_eff: torch.Tensor, dt: float) -> dict:
    assert torch.isfinite(m).all(), f"Non-finite state at k={k}"
    assert torch.isfinite(omega).all(), f"Non-finite omega at k={k}"
    assert torch.isfinite(alpha).all() and (alpha > 0).all(), f"Bad alpha at k={k}"
    norm_drift = (m.norm(dim=-1) - m0_norm).abs().max().item()
    omega_max = omega.norm(dim=-1).max().item()
    stiffness = dt * h_eff.norm(dim=-1).max().item()
    cayley_den_min = (1.0 + omega.pow(2).sum(dim=-1)).min().item()
    return {
        "k": k, "norm_drift": norm_drift, "omega_max": omega_max,
        "stiffness_est": stiffness, "cayley_den_min": cayley_den_min,
        "alpha_min": alpha.min().item(), "alpha_max": alpha.max().item(),
    }
```

---

## 2. (b) Deep-Loop Readout Drift (`K = 3 -> 32+`)

**Symptom:** Accuracy/loss looks strong at training depth `K_train` (e.g., `K=3`–`8`), then degrades, oscillates, or diverges when unrolled to `K = 16, 32, 64, 100`.

### 2.1 Diagnostic Discriminator Matrix

Run an **eval-only horizon sweep** `K in {1, 2, 3, 4, 8, 12, 16, 24, 32, 48, 64, 100}` logging `(task_loss(K), delta_state = ||M_K - M_{K-1}||, comm_res = ||[M_K, H_eff(M_K)]||, E_lyap(K), max_delta_E(K), max_norm_drift(K), jacobian_rho(K))`.

| Observed Signature (`K = 3 -> 32+`) | Root Cause Diagnosis | First Fix to Apply |
| :--- | :--- | :--- |
| `max_norm_drift >= 1e-6` or `delta_E > 0` | Numerical / manifold drift masquerading as loop drift | Go to **Section 1 (a)** FIRST; do not tune loss until conservation holds |
| `task_loss` oscillates; `comm_res` decays slowly; `E_lyap` decreases monotonically | **Transient non-equilibrium decay** (under-damped gyroscopic ringing) | Multi-horizon trajectory loss + increase/learn `alpha(k)` damping schedule |
| `delta_state` plateaus `> 0` or grows; `comm_res` stays high; `jacobian_rho >= 1.0` | **Limit cycle / non-contractive map / bad equilibrium** | Add equilibrium residual penalty `||[M_K, H_eff(M_K)]||^2` + Jacobian spectral penalty |
| `delta_state -> 0` and `comm_res -> 0`, YET `task_loss` worsens steadily | **Over-damped trivial-attractor collapse** (`M_K` drifts toward energy-minimum ignoring task/syndrome) | Verify `H_eff` conditioning on input/syndrome; lower `alpha_max`; weight task loss at large `K` |
| Loss fine at `K <= 16` under BPTT, NaN/high-variance gradients at `K >= 32` | **Exploding/vanishing unrolled gradient path** | Switch to phantom-gradient truncation or implicit differentiation with spectral check |

### 2.2 Ordered Fixes (One Change Per Logged Iteration)

1. **Multi-Horizon Trajectory Loss (Replace Final-Step-Only Loss)**
   - Supervise multiple loop depths simultaneously:
     `L_traj = sum_{k in H} w_k * L_task(readout(M_k), y)` with e.g. `H = {3, 8, 16, 32}` (or random sample per batch from `[K_min, K_max]` to prevent overfitting to one integer depth).
   - Keep tail weights non-zero (e.g., uniform or mildly increasing `w_k` toward `K_max`), optionally adding a hinge monotonicity term `lambda_mono * sum relu(L_task(M_{k+1}) - L_task(M_k))` so deeper iterations cannot degrade accuracy.

2. **Equilibrium Residual Penalty (`||[M_K, H_eff(M_K)]||^2`)**
   - Add conservative stationary-point regularization at late step(s) `K`:
     `L_eq = lambda_eq * mean( || [M_K, H_eff(M_K)] ||_F^2 )`.
   - **Cheat-guard:** Verify the optimizer is NOT minimizing `L_eq` by collapsing `M_K -> 0` or `H_eff -> 0`. Always monitor `(||M_K||, ||H_eff(M_K)||, L_task(M_K))` jointly alongside `L_eq`! Start small (`lambda_eq in {1e-4, 1e-3, 1e-2}`).

3. **Two-Phase / Adaptive Gilbert Damping Schedule**
   - Allow `alpha(k)` to remain small during early steps (gyroscopic exploration / escaping frustrated trapping sets) and rise smoothly at later steps (guaranteed convergence into basin). Ensure `alpha(k) >= eps_alpha > 0` for all `k`.

4. **Phantom-Gradient / Implicit-Differentiation Stabilization**
   - When full BPTT to `K = 32+` is unstable or memory-bound:
     - **Option A — Phantom Gradient (recommended first):** Run `K_fwd - m` steps under `torch.no_grad()` (or detached state), then differentiate through the final `m in {3, 5, 8}` steps (optionally with damped step factor `gamma in [0.5, 1.0]` inside the backward surrogate). Verify empirically that gradient cosine similarity vs exact BPTT at `K=16` is positive (`> 0.5`).
     - **Option B — Implicit Differentiation at Fixed Point:** Only enable once `||M_K - M_{K-1}|| < 1e-4` AND estimated spectral radius `rho(J_f(M_K)) < 0.98` (otherwise `(I - J_f^T)^{-1}` diverges!). Solve `(I - J_f^T) v = dL/dM_K` via fixed-count damped fixed-point / Anderson / GMRES iterations with residual check and fallback to phantom gradient if residual fails to shrink.

### 2.3 Acceptance Gate
- Zero readout blowup across `K = 3, 8, 16, 32, 64` (report exact `K=100` extrapolation honestly, even if capped).
- Equilibrium residual `||[M_K, H_eff(M_K)]||` decreases by `>= 10x` from `K=3` to `K=32`.
- `max_norm_drift < 1e-6` (`fp32`) / `< 1e-12` (`fp64`) and `lyapunov_monotone_frac == 1.0`.
- Task metric at `K_eval` does not regress beyond seed noise relative to prior checkpoint.

---

## 3. (c) C/AVX-512 or Fused `sm_90` CUDA Parity Failure (`>= 1e-5`)

**Pass Targets:** `max_abs_err < 1e-5` AND `max_rel_err < 1e-4` vs exact `fp32` PyTorch reference (no TF32) across ALL tested batch sizes including odd tails (`B = 1, 7, 16, 17, 64, 257, 1024`), zero sanitizer faults, and verified `.rodata`/`.bss` footprint.

### 3.1 Step 0 — Lock Precision Flags BEFORE Debugging Math
Disable every silent reduced-precision / contraction optimization in the parity harness first:
```python
import torch
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
```
Diagnostic compile flags (compare directly against production `-O3 -march=native` / `--use_fast_math` builds):
- **CPU C/AVX-512:** `-O2 -ffp-contract=off -fno-fast-math -fno-unsafe-math-optimizations -Wall -Wextra -Werror`
- **GPU `sm_90` CUDA:** `-arch=sm_90 -O2 --fmad=false --prec-div=true --prec-sqrt=true` (strictly NO `--use_fast_math` during diagnostic isolation!)

### 3.2 Exact 6-Step Binary-Search Parity Protocol

1. **Isolated Layer-by-Layer & Step-by-Step Tensor Dump Diff**
   - Freeze one deterministic input (`seed=0`, fixed model weights; test both normal `N(0,1)` and extremal/zero edge inputs).
   - Dump raw contiguous `float32` (and `float64` if inner rotor promoted) binary blobs at EVERY op boundary:
     `input -> multivector_lift -> nonlocal_couple -> generator_omega -> damping_alpha -> cayley_num -> cayley_den -> rotor_apply -> loop_k -> readout`.
   - Diff elementwise (`abs_err`, `rel_err`, `ulp_diff`, `argmax_flat_idx`, `(batch, channel, blade)` coordinate). Pinpoint the **exact FIRST op** where `max_abs_err >= 1e-5` (ignore downstream cascades until op #1 matches!).

2. **FMA Contraction & Elementary Function Diff**
   - Compare `-ffp-contract=off` (CPU) / `--fmad=false` (CUDA) against production build.
   - Check `rcp.approx` / `rsqrt.approx` / `__expf` / `__logf` / `tanhf` vs IEEE `1.0f / d`, `sqrtf`, `expf`, `log1pf`.
   - **High-risk spot:** Cayley denominator inversion (`1 / (1 + ||omega||^2)`) and `softplus(z)` (`log(1+exp(z))` vs `z + log1p(exp(-z))` overflow at `z > 20`). Always use stable piecewise `softplus` and IEEE division in the rotor path unless proven `< 1e-5` end-to-end across worst-case inputs.
   - If production FMA improves error vs `fp64` oracle (fewer roundings than PyTorch non-FMA!), verify BOTH implementations against an `fp64` reference and document that explicitly in the audit record — never relax the `< 1e-5` gate blindly!

3. **Layout, Stride, Padding & SIMD/Warp Masking**
   - Verify Row-Major vs Column-Major indexing, `(B, C, G)` vs `(B, G, C)` strides, and **exact Clifford basis blade order + Cayley sign table** (`e_i e_j = -e_j e_i`, metric signature `(p, q, r)`!) between Python, C, and CUDA.
   - Verify **de Groote 8-mult** / principal-axis packing permutation order (a single swapped sign or transposed `2x2` Schur block yields `O(1)` error immediately).
   - **AVX-512 tail & alignment:** Assert `64`-byte pointer alignment (`alignas(64)` / `posix_memalign(&p, 64, nbytes)`), confirm tail mask `__mmask16` uses `_mm512_maskz_loadu_ps` (zeroing masked lanes!) so padded lanes never enter horizontal norm reductions.
   - **`sm_90` CUDA shared memory & reductions:** Check padded row strides (`dim + 1` bank-conflict pad) are excluded from reductions; verify `__syncthreads()` precedes every shared-memory read-after-write and warp shuffles (`__shfl_down_sync(0xffffffff, ...)`) handle partial warps cleanly.

4. **`fp32` vs `tf32` vs `bf16` & Tensor-Core Audit**
   - Verify no cuBLAS / cuDNN / `wgmma` / `mma.sync` path silently truncates `fp32` inputs to `tf32` (10-bit mantissa → `~5e-4` error, immediately violating `1e-5`!).
   - Verify inner rotor accumulation dtype matches the reference (`fp64` vs `fp32`) in C (`__m512d`) and CUDA (`double`).

5. **Exact `.rodata`, `.data`, `.bss` Alignment & Zero-LUT Audit (Linux H100 ELF)**
   - Run on the compiled `.o` / `.so` / executable:
     ```bash
     readelf -S -W <binary> | egrep 'rodata|data|bss|Name'
     size -A <binary>
     objdump -h <binary>
     nm -S --size-sort -n <binary> | tail -n 40
     objdump -s -j .rodata <binary> | head -n 80
     ```
   - Verify:
     1. Every vectorized constant table in `.rodata` has `Align >= 0x40` (64 bytes for AVX-512 aligned loads `_mm512_load_ps`). Misaligned `.rodata` triggers SIGSEGV or compiler fallback mismatch.
     2. Total `.rodata` bytes equal the exact mathematical constant footprint (principal-axis coefficients + Clifford signs) with **zero hidden lookup tables or precomputed answer banks**.
     3. Zero persistent mutable state in `.data` / `.bss` leaking across batch-1 calls. Confirm by scrubbing scratch buffers with `0xDEADBEEF` / `NaN` between consecutive calls and running `-fsanitize=address,undefined` (CPU).

6. **CUDA Memory, Race & Init Sanitizer Check**
   ```bash
   compute-sanitizer --tool memcheck  <cuda_parity_bin>
   compute-sanitizer --tool racecheck <cuda_parity_bin>
   compute-sanitizer --tool initcheck <cuda_parity_bin>
   ```
   Zero errors required before benchmarking or trusting latency/accuracy.

### 3.3 Acceptance Gate
- `max_abs_err < 1e-5` and `max_rel_err < 1e-4` across random, zero, extremal, and real eval inputs for ALL `B in {1, 7, 16, 17, 64, 257, 1024}`.
- Clean `ASan/UBSan` (CPU), clean `compute-sanitizer` (GPU), clean `.rodata`/`.bss` alignment & size report saved under versioned raw artifact path.

---

## 4. (d) H100 Throughput / Host-Starvation Sawtooth

**Symptom:** Periodic drops in GPU utilization (`0%`–`30%` valleys alternating with `80%`–`100%` spikes), lower-than-projected throughput, or blown wall-clock ETA threatening the `$35`/`$50` budget.

### 4.1 High-Resolution NVML `10 ms` Diagnostic Capture
Capture a 5–15 second trace **during steady-state training/eval** (after warmup!):
```bash
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,power.draw,clocks.sm,clocks.mem,clocks_throttle_reasons.active,temperature.gpu,memory.used \
  --format=csv -lms 10 -f nvml_10ms_diag.csv &
NVML_PID=$!
# Run steady-state loop for 10s, then:
kill $NVML_PID; wait $NVML_PID 2>/dev/null || true
```
*(Caveat: NVML driver sampling interval can quantize slightly coarser than 10 ms; if sawtooth period is `< 50 ms`, confirm with Nsight Systems `nsys profile --trace=cuda,nvtx,osrt --stats=true -o sawtooth_trace`.)*

Compute summary health metrics on `nvml_10ms_diag.csv`:
- `util_mean`, `util_p10`, `util_p50`, `util_p90`, `util_std`
- `duty_below_20pct` (fraction of samples `< 20%` GPU util)
- `power_mean_w` vs TDP & `clocks_throttle_reasons.active` (non-zero indicates thermal/power/SW cap!)
- **Sawtooth signature:** `util_p90 >= 75%` AND (`util_p10 <= 25%` OR `duty_below_20pct >= 0.15` OR periodic autocorrelation peak matching step/epoch time).

### 4.2 Ordered Root-Cause Triage & Fix Ladder (Highest ROI First)

1. **Eliminate Python DataLoader & Host-Sync Bottlenecks**
   - Hunt for hidden syncs inside the inner step: `.item()`, `.cpu()`, `.numpy()`, `if tensor:`, `print(loss)`, `torch.cuda.synchronize()`, per-step dynamic list construction, or Python `for` loops over batch/qubits/modes. Move scalar logging to detached GPU accumulator buffers; read `.item()` only once every `N` steps (e.g., `N = 50`–`100`).
   - For external CPU datasets: set `pin_memory=True`, `non_blocking=True` on `.to(device)`, `persistent_workers=True`, `num_workers=4..8`, `prefetch_factor=4`, and eliminate per-sample Python transform overhead (vectorize or move online noise/physics generation to GPU!).

2. **Pin Entire Dataset as GPU-Resident Tensors**
   - An H100 SXM has `80 GB` HBM3. Whenever train/val/eval splits (or rolling generation buffers) fit comfortably (leaving headroom for activations + optimizer), **move the entire tensor set onto GPU once** and sample minibatches via GPU-side permutation indices (`torch.randperm(N, device="cuda")`). Zero PCIe transfers inside the training loop!

3. **Fuse Loops via `sm_90` CUDA Kernel and/or CUDA Graphs**
   - Small-batch / high-`K` looped operators are often **kernel-launch bound**, not FLOP-bound (`~3–8 µs` launch latency × `K * ops` starves the GPU between steps).
   - **Fix A:** Capture the static inner loop (+ optionally optimizer step, with fixed shapes and zero host syncs) inside **`torch.cuda.CUDAGraph`**. Keep inputs copied into static graph input buffers via `.copy_()`.
   - **Fix B:** Replace Python-dispatched loop steps with the **fused `sm_90` CUDA kernel** (register-resident state across `k = 0 .. K`, zero global-memory round-trips per step). Re-run **Section 3 (c)** parity check after any kernel modification!

4. **Raise Micro-Batch Size (with Matched Effective Batch Accounting)**
   - Sweep micro-batch `B` (`2x` increments) until memory reaches ~75–85% of VRAM or throughput plateaus (compute/bandwidth roofline).
   - If raising micro-batch changes gradient accumulation vs effective batch size: **preserve effective batch size** via accumulation where needed, or explicitly log effective-batch + LR scaling change in `audit_triage.json` (never silently alter training dynamics to game throughput!).

5. **Check Hardware / Contention / Clock Issues**
   - Run `nvidia-smi pmon -c 3` and `nvidia-smi -q -d ECC,PERFORMANCE` to rule out rogue co-tenant processes, MIG partition, uncorrectable ECC errors, or power/thermal throttling.

6. **Verify & Re-Forecast**
   - Re-capture `nvml_10ms_diag_after.csv` (save alongside `before`!). Confirm sawtooth eliminated (or quantitatively explain small-`B` launch/latency bound via roofline numbers), re-run ETA & ORX dollar forecast, and record speedup factor in `audit_triage.json`.

---

## 5. (e) Baseline Unfairness or Underperformance vs Real SOTA

### 5.1 Strict Anti-Strawman Rule (Tune the Baseline FIRST!)
Whenever a baseline looks suspiciously weak — or lags published literature anchors — **assume the baseline setup is broken until proven otherwise**.

1. **Red-Flag Triggers (Pause Headline Claims Immediately!):**
   - Baseline metric materially worse than published reference (`> 10%` error gap or wrong asymptotic scaling exponent under matched regime).
   - Missing standard components (warmup, cosine decay, normalization, early stopping, decoder iterations, OSD/LSD order, etc.).
   - Mismatched wall-clock / training-sample / parameter / hardware budget favoring our model.
   - Subtle train/test leakage, mismatched noise model, or unfair evaluation rounding/post-processing.

2. **Mandatory Baseline Audit & Fix Steps:**
   - Reproduce a known published anchor point on the exact baseline code and configuration (within expected seed variance).
   - Tune baseline hyperparameters strictly on the **validation split** (never peek at ID/OOD test!). Record exact search grid, selected config, wall-clock, FLOPs, parameter count, and cost USD.
   - Verify our Metriplectic Clifford v2 model and every baseline share identical `(train, val, ID-test, OOD-test)` splits, identical RNG seed sets (`>= 5` seeds), and identical independent verifier/scorer code.
   - Only AFTER every baseline is verified honest and strong may we compare head-to-head.

### 5.2 Structured Architectural Iteration Protocol (When v2 Loses to Honest SOTA)
Execute **one controlled axis at a time**, screening first on 1–2 fixed dev seeds (`<= $0.50–$1.50` per probe) on **validation split ONLY**, promoting to `>= 5`-seed confirmation ONLY if validation gain clears noise floor (`>= 2 × SE` or meaningful latency/conservation gain).

| Iteration Axis | Concrete Levers to Test | Key Risk / Watch Metric |
| :--- | :--- | :--- |
| **1. Capacity & Multivector Rank** | Channel width `C`, multi-grade Clifford signature (`Cl+(3,0)`, `Cl(3,0)`, `Cl(3,0,1)`, `Cl(1,3)`, `Cl(4,1)`), bivector/low-rank generator rank `r`, capacity tier (`4 KB`–`2 MB`, no artificial `548 B` handcuff!) | Parameter blowup vs L1/L2/smem residency & latency target |
| **2. Non-Local Coupling & Topology** | Multi-hop graph/stencil coupling, spectral/FFT global mode coupling, syndrome-conditioned sparse message passing | Global memory traffic breaking register residency |
| **3. Symmetry Irrep Richness** | Add/un-tie scalar, vector, bivector, trivector, pseudoscalar channels; context-conditioned equivariant gating | Over-constraining expressive power vs losing Lean invariance theorem |
| **4. Loop Depth, Solver & Schedule** | `K_train`, adaptive `alpha(k)`, multi-horizon + `L_eq` weights, adaptive 2nd-order Cayley–Boris / Anderson-accelerated DEQ / implicit midpoint vs 1st-order Cayley, LR/warmup/weight-decay/optimizer (`AdamW` vs cosine/curriculum over stiffness or noise `p`) | Deep-loop drift (check Section 2b) & NaN/stiffness (check Section 1a) |
| **5. X-Ray Extraction Fidelity** | Pre-rotation vs Shaw rotation-cliff alignment, principal-axis truncation rank, post-rotation fine-tune before symbolic/closed-form extraction | Pre- vs post-compiled parity `< 1e-5` & ELF `.rodata` size |

### 5.3 Zero Cherry-Picking & Budget Hard-Stop Protocol
- **Every single iteration** (wins, ties, regressions, diverged runs!) MUST be logged in `audit_triage.json` (`source: "iterative_tuning"`, `cherry_pick_guard.keep_in_full_log: true`) with exact config, cost USD, val metric, and honest reason for promotion or rejection.
- **No test-set fishing:** Do NOT select architectures on test metrics. Evaluate final test metrics on the frozen val-selected configuration across all `>= 5` seeds (with optional separate clearly-labeled sensitivity table if exploring boundaries).
- **Budget Gate:** Stop exploratory tuning at **`$35.00` cumulative campaign spend** (keeping `>= $12–$15` headroom for Audit R1/R2!).
- **Honest Pareto Reporting:** If after disciplined iteration Metriplectic Clifford v2 genuinely loses to a SOTA baseline on one axis (e.g., raw accuracy/LER) while dominating on another (e.g., sub-`µs` latency, exact conservation, compact multi-tier `sub-KB`–`2 MB` compiled footprint, triple-kernel Lean proof), report the exact Pareto trade-off honestly and escalate scope framing to `@run-iterate-lead`. Never bury a losing baseline comparison!

---

## 6. (f) Round 1 & Round 2 `audit-exp-lead` Defect Triage & Atomic Re-Run Protocol

### 6.1 Severity Classification
- **`CRITICAL`** — invalidates results, safety, conservation, parity, budget, or integrity (blocks Round 2 PASS and teardown unconditionally).
- **`MAJOR`** — material gap in completeness, statistical rigor, latency/hardware characterization, or reproducibility (must be resolved before Round 2 PASS).
- **`MINOR`** — non-load-bearing documentation, schema naming, or cosmetic metadata defect (fix cleanly; avoid unnecessary GPU spend).

### 6.2 Atomic 8-Step Fix → Test → Re-Run → Sync → Round 2 Protocol

1. **Freeze & Snapshot (`sha256_before`)**
   - Compute and record SHA-256 checksums of every implicated code file and raw output artifact in `audit_triage.json` (`sha256_before`).
   - Do NOT delete Round 1 outputs! Keep them intact under immutable tag/directory (e.g., `experiments/raw/superseded_r1/`), updating status metadata rather than destroying audit trail.

2. **Intake & Assign `TRIAGE-XXX`**
   - Create one JSON entry per distinct finding (`source: "audit_r1"` or `"audit_r2"`), quoting the exact `audit-exp-lead` evidence pointer (file path, line/key, observed vs expected value) and assigned `severity`.
   - Group root causes cleanly: if 4 symptoms share 1 bug, cross-reference them cleanly instead of firing redundant GPU runs.

3. **Apply Minimal Surgical Fix**
   - Make the **smallest change** eliminating the root cause — zero opportunistic refactors of working code.
   - Verify whether any Lean 4 theorem assumption, C/AVX-512 kernel, or fused `sm_90` CUDA kernel is affected; if so, note cross-team impact immediately to `@run-iterate-lead`.
   - Record modified files / diff digest in `fix_commit_or_files`.

4. **Reproduce & Verify with Local Regression Test**
   - Write/run a targeted check that **FAILS before the fix** and **PASSES after the fix** (unit test, parity test, `allow_nan=False` schema check, `ddof=1` stats check, ELF audit, etc.). Log exact command & result in `regression_test`.

5. **Budget & Dependency Scope Check**
   - Determine minimal valid re-run scope:
     - *Metadata/stats-only fix* (raw model outputs untouched): `$0.00` local recompute + schema validation.
     - *Isolated single-arm / single-seed fix* (e.g., corrupted output or missing OOD cell): re-run ONLY that arm/seed/cell.
     - *Shared code/data/kernel/objective fix*: re-run **ALL dependent arms + baselines** sharing the changed contract so head-to-head comparability remains airtight!
   - Confirm `cumulative_campaign_cost_usd + est_rerun_usd <= 50.00` (escalate above `$35.00`!).

6. **Execute Targeted H100 Re-Run to Versioned Output Paths**
   - Write ONLY to cleanly versioned paths (e.g., `experiments/raw/<exp_name>_r2/` or `<file>.r2.json`).
   - Use atomic writes: write `<target>.tmp` → flush + `fsync` → `os.replace(<target>.tmp, <target>)`.
   - Validate outputs immediately: `json.loads(..., allow_nan=False)`, `manifest_schema.py --validate`, parity/drift thresholds, and recompute exact `sha256_after`.
   - Record exact `rerun_commands`, `rerun_cost_usd`, `wall_clock_seconds`, `metrics_before`, `metrics_after`.

7. **Full `orx-sync` & Checksum Verification**
   - Run `orx-sync` to pull ALL updated versioned raw artifacts, manifests, ELF reports, NVML traces, and `audit_triage.json` from the H100 host to `/Users/gavin/Desktop/deducing/experiments/raw/`.
   - Verify **100% SHA-256 match** between remote manifest and local files (`shasum -a 256 -c` or Python hashlib verifier). Set `orx_synced: true` ONLY after zero mismatches!

8. **Signal `audit-exp-lead` Round 2 (Hard Pre-Teardown Gate)**
   - Confirm: zero `OPEN`/`IN_PROGRESS`/`FAILED_REVERTED` `CRITICAL` or `MAJOR` entries; all `MINOR` resolved or justified; `audit_triage.json` passes strict `allow_nan=False` JSON check; total spend `<= $50.00` reported transparently.
   - Notify `@run-iterate-lead` (with exact changed SHA-256 summary, `audit_triage.json` path, and cumulative spend) to trigger `audit-exp-lead` Round 2.
   - **DO NOT permit `orx-compute-lead` to tear down the H100** until `audit-exp-lead` Round 2 explicitly returns `PASS` AND final `orx-sync` checksums match!

---

## 7. Domain-Specific Triage Hook Matrix (Lock at `[IMPL-AND-GPU-READY]`)

| Failure Mode | Candidate A: QEC Decoder (`Surface` / `BB qLDPC`) | Candidate B: Plasma-MHD Closure | Candidate C: Frustrated Quantum Spin NQS |
| :--- | :--- | :--- | :--- |
| **(a) Instability / Drift** | Syndrome-spin norm `||s_k||`, Cayley rotor norm, `alpha` preventing frozen spin flips | Energy/enstrophy/helicity/divergence-free `div B = 0` drift, CFL `dt * k_max * u_max` | Wavefunction normalization / unitarity, local energy `E_loc` variance spikes, phase NaN |
| **(b) Deep-Loop Drift** | 4-cycle / trapping-set limit cycles on `[[144,12,12]]` Gross code; `K=3->32` syndrome parity satisfaction | Long-rollout energy cascade pileup at high wavenumber `k`; viscous damping equilibrium | Imaginary-time / SR convergence plateau, sign-structure oscillation at high `J2/J1` |
| **(c) Kernel Parity** | Bit-packed syndrome packing, GF(2) parity check extraction, exact LLR scaling | 2D/3D FFT/spectral layout, ghost-cell / periodic boundary padding, `fp64` vorticity ops | Complex-valued Clifford blades (`re/im` interleaved vs split), log-amp `log|psi|` cancellation |
| **(d) NVML Sawtooth** | CPU `Stim` detector sampling starving H100 → pre-generate or GPU-batch syndrome tensors | CPU DNS forcing / spectral solver host-sync → fuse timestepping in CUDA Graph | Sequential MCMC chain burn-in / Python walker loops → vectorized GPU walkers |
| **(e) Honest SOTA Anchor** | `PyMatching v2` (MWPM), `BP+OSD`, `Relay-BP` (`ldpc` lib, tuned iter/OSD order) | Tuned Smagorinsky/dynamic-Smagorinsky, FNO/U-Net/CNN closure under matched DNS data & CFL | Tuned ViT/CNN/RBM-NQS + exact SR/MinSR (`VMC`) on matched lattice & sample budget |

---

## 8. Fast Copy-Paste Verification & Pre-Teardown Checklist

### 8.1 Strict JSON / Zero-NaN / Triage Validator (stdlib only)
```bash
python3 - <<'PY'
import json, math, sys
path = "/Users/gavin/Desktop/deducing/experiments/run_plans/audit_triage_template.json"
def no_nan(c): raise ValueError(f"Disallowed JSON constant: {c}")
def walk(x, p="$"):
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        raise ValueError(f"NaN/Inf at {p}: {x}")
    elif isinstance(x, dict):
        for k, v in x.items(): walk(v, f"{p}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x): walk(v, f"{p}[{i}]")
with open(path, "r", encoding="utf-8") as f:
    data = json.load(f, parse_constant=no_nan)
walk(data)
print(f"OK: {path} | entries={len(data['entries'])}")
PY
```

### 8.2 Binary Tensor Dump Parity Snippet (`fp32` / `fp64`)
```bash
python3 - <<'PY'
import numpy as np, sys
a = np.fromfile(sys.argv[1], dtype=np.float32)
b = np.fromfile(sys.argv[2], dtype=np.float32)
assert a.shape == b.shape, f"Shape mismatch: {a.shape} vs {b.shape}"
assert np.isfinite(a).all() and np.isfinite(b).all(), "Non-finite value detected"
abs_err = np.abs(a - b)
rel_err = abs_err / np.maximum(np.abs(a), 1e-8)
i = int(np.argmax(abs_err))
print(f"max_abs_err={abs_err[i]:.3e} max_rel_err={rel_err.max():.3e} worst_idx={i} a={a[i]:.7e} b={b[i]:.7e}")
assert abs_err[i] < 1e-5 and rel_err.max() < 1e-4, "PARITY FAIL"
PY
```

### 8.3 Pre-Teardown Gate Checklist (Must ALL Be `[x]` Before H100 Teardown)
- [ ] Every Pilot Gate, Iteration, Audit R1, and Audit R2 issue logged in active `audit_triage.json` (`allow_nan=False` PASS).
- [ ] Zero `OPEN` / `IN_PROGRESS` / `FAILED_REVERTED` `CRITICAL` or `MAJOR` items remain.
- [ ] All negative / rejected tuning iterations preserved honestly in `audit_triage.json` (zero cherry-picking).
- [ ] Every re-run output written to cleanly versioned paths; Round 1 artifacts retained in `superseded_r1/` or immutable tags.
- [ ] `orx-sync` completed cleanly AND 100% SHA-256 parity verified locally against remote manifest.
- [ ] Total cumulative ORX spend verified `<= $50.00` (warned if `> $35.00`) and logged in `audit_triage.json`.
- [ ] `audit-exp-lead` Round 2 returned formal **`PASS`** — ONLY then authorize `orx-compute-lead` to tear down H100.
