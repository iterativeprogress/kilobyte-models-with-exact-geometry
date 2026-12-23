# 02 — Main Multi-Seed Overnight Campaign Run-Control & Checkpoint-Manifest Plan

> **Phase Status:** Phase 1 template ready (no GPU jobs launched). Wait for `@run-iterate-lead` `[IMPL-AND-GPU-READY]` signal and a **PASS** from [01_pilot_parity_gate.md](file:///Users/gavin/Desktop/deducing/experiments/run_plans/01_pilot_parity_gate.md) before launching any H100 job.  
> **Companion Validator & Aggregator:** [manifest_schema.py](file:///Users/gavin/Desktop/deducing/experiments/run_plans/manifest_schema.py) (`--validate`, `--aggregate`, `--self-test`).  
> **Related Run Plans:** [01_pilot_parity_gate.md](file:///Users/gavin/Desktop/deducing/experiments/run_plans/01_pilot_parity_gate.md) (gatekeeper) · [03_ablations_ood_plan.md](file:///Users/gavin/Desktop/deducing/experiments/run_plans/03_ablations_ood_plan.md) (ablations & OOD) · [04_diagnosis_fix_rerun_playbook.md](file:///Users/gavin/Desktop/deducing/experiments/run_plans/04_diagnosis_fix_rerun_playbook.md) (defects & R1/R2 re-runs).  
> **Hard Budget Envelope:** ORX `H100_SXM` — amber warning at **`$35`**, hard kill at **`$50`** (out of `$150` total credit). Never touch pre-existing ORX instances.

---

## 0. Parameterized Domain Hooks (Fill at `[IMPL-AND-GPU-READY]`)

Replace all `{{...}}` tokens once the winning domain and architecture specification (`src/ARCHITECTURE_MATH_SPEC.md`, `src/lean_theorem_spec.md`) are frozen and committed.

| Hook Token | Description | QEC Decoder Candidate | Plasma-MHD / Vlasov Closure Candidate | Frustrated Quantum Spin NQS Candidate |
| :--- | :--- | :--- | :--- | :--- |
| `{{DOMAIN_ID}}` | Canonical slug in `run_manifest.json` | `qec` | `plasma_mhd` | `quantum_spin_nqs` |
| `{{CAMPAIGN_ID}}` | Unique run identifier (`YYYYMMDD_<domain>_v2`) | `{{DATE}}_qec_v2` | `{{DATE}}_plasma_mhd_v2` | `{{DATE}}_spin_nqs_v2` |
| `{{MODEL_FAMILY}}` | Proposed architecture under test | Metriplectic Clifford v2 QEC Decoder | Metriplectic Clifford v2 Subgrid Closure | Metriplectic Clifford v2 Equivariant NQS |
| `{{PRIMARY_METRIC}}` | Primary evaluation metric + direction | Logical Error Rate `ler` (`lower_is_better`) | Rollout normalized RMSE `rollout_nrmse` (`lower_is_better`) | Variational energy error `rel_energy_err` / `v_score` (`lower_is_better`) |
| `{{INVARIANT_NAME}}` | Conserved / exact mathematical invariant | Syndrome parity `‖H·e ⊕ s‖₀ == 0` | Energy, helicity/Casimirs, `∇·B = 0`, momentum | Wavefunction norm, `SU(2)` / lattice irrep symmetry |
| `{{DATA_GEN_TOOL}}` | Ground-truth dataset / verifier source | `Stim` circuit-level & correlated noise | High-res spectral DNS solver | Exact `ED` / `DMRG` reference energies |
| `{{ID_TEST_REGIME}}` | In-distribution held-out test split | Code distance `d`, nominal physical `p` | Nominal `(Re, Rm)`, trained horizon `K_id` | Lattice `L×L`, nominal frustration `J₂/J₁` |
| `{{OOD_TEST_REGIME}}` | Out-of-distribution stress split | Larger `d`, elevated/correlated `p` | Higher `(Re, Rm)`, long horizon `K_ood` | Larger `L×L`, shifted `J₂/J₁` near phase boundary |
| `{{SOTA_BASELINES}}` | Published zero-strawman baselines | `PyMatching` (MWPM), `BP+OSD`, `Relay-BP`, neural decoder | `FNO`, `Clifford Neural Layers`, `Dynamic Smagorinsky`, `GENERIC/Metriplector`, Landau-fluid | `ViT-NQS`, `GCNN`, `MinSR` (`ED`/`DMRG` as oracle ref) |
| `{{TARGET_EPS_PARITY}}` | Pre- vs post-compile / kernel parity bound | `max_abs_err < 1e-5` (`rel < 1e-4`) | `max_abs_err < 1e-5` (`rel < 1e-4`) | `max_abs_err < 1e-5` (`rel < 1e-4`) |
| `{{SEEDS}}` | Pre-registered independent seeds (`n >= 5`) | `[42, 137, 256, 512, 1024]` | `[42, 137, 256, 512, 1024]` | `[42, 137, 256, 512, 1024]` |

---

## 1. Entry Preconditions & Freeze Checklist

Do **not** start any main multi-seed sweep until every item below is verified and logged:

1. **Pilot Gate PASS**: `01_pilot_parity_gate.md` reports green/amber projected cost (`<= $50` hard cap including `>= 30%` reserve for ablations + R1/R2 audit re-runs), zero NaN/Inf, invariant drift `< 1e-6` (`fp32`) / `< 1e-12` (`fp64`), zero `LayerNorm` in Metriplectic Clifford v2 modules, monotonic Lyapunov descent, and C/CUDA parity `< 1e-5`.
2. **Code & Config Freeze**: Working tree clean (`git_dirty: false`) or explicit snapshot tar hashed into `code_sha256`. Frozen config written to `config_frozen.json` and hashed into `config_sha256`.
3. **Split Freeze**: Immutable `train`, `val`, `id_test`, `ood_test` files created once with pairwise distinct SHA-256 digests recorded in `split_manifest.json`.
4. **Pre-Registered Metrics & Direction**: Primary metric, secondary metrics, invariant thresholds, and statistical alpha (`α = 0.05`, Holm-Bonferroni across baseline family) recorded in `run_manifest.json` **before** running test evaluation.
5. **Verifier Self-Test PASS**: Domain verifier passes both known-good synthetic ground truth and adversarial bad-input rejection checks.

---

## 2. (a) Multi-Seed Execution Protocol (`>= 5` Seeds)

### 2.1 Canonical Seed Set & Zero Post-Hoc Selection
- **Mandatory minimum**: `n >= 5` independent seeds. Canonical default set:
  ```json
  [42, 137, 256, 512, 1024]
  ```
- **Optional pre-declared expansion** (only if higher permutation-test resolution is required — see §3.3):
  ```json
  [42, 137, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
  ```
  Decision to expand from `n=5` to `n=10` **must** append the 5 new seeds without removing or altering the original 5.
- **Strict prohibition on seed cherry-picking**:
  - Every pre-registered seed in `seeds` must be executed for the proposed model and every baseline.
  - Never drop the worst seed, never replace a low-performing seed `s` with a lucky seed `s'`, and never report only the best seed as the headline result.
  - If an infra fault (OOM kill, spot eviction, transient ECC error) aborts seed `s`, log the event in `audit_triage.json` and resume or re-run with the **exact same seed `s`**.
  - If a seed genuinely diverges algorithmically (e.g., NaN loss after deterministic execution), mark it honestly and route to `04_diagnosis_fix_rerun_playbook.md`; any fix applies uniformly to **all** `>= 5` seeds.

### 2.2 Deterministic Seeding Across Every RNG Stack
Every training and evaluation entrypoint must run this initialization **before** dataset construction, model instantiation, or CUDA allocations:

| Layer | Setting | Notes |
| :--- | :--- | :--- |
| Process hash | `PYTHONHASHSEED=<seed>` | Set in process environment before launching `python3`. |
| cuBLAS determinism | `CUBLAS_WORKSPACE_CONFIG=:4096:8` | Set before importing `torch` / CUDA context creation. |
| Python stdlib | `random.seed(seed)` | Also store `random.getstate()` in checkpoint. |
| NumPy | `np.random.seed(seed)` + `rng = np.random.default_rng(np.random.PCG64(seed))` | Pass explicit `rng` to data/sampler routines. |
| PyTorch CPU & CUDA | `torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)` | Verify same init weights hash on two consecutive dry-runs. |
| cuDNN / algorithms | `cudnn.deterministic = True; cudnn.benchmark = False; torch.use_deterministic_algorithms(True)` | If a specific CUDA kernel lacks deterministic mode, use `warn_only=True`, log the exact op name in `env_snapshot.json`, and measure variance. |
| DataLoader workers | `worker_init_fn` seeds `random`, `np.random`, `torch` with `base_seed + worker_id`; explicit `torch.Generator().manual_seed(seed)` | Zero shared unseeded worker RNG state. |
| Precision flags | Parity & invariant eval: `allow_tf32 = False` (`matmul` & `cudnn`) | If `bf16`/`tf32` is enabled during training for throughput, log explicitly in `config_frozen.json`; always run final parity & invariant audits in strict `fp32` (and `fp64` spot-check). |

### 2.3 Strict Split Separation & Zero-Leakage Contract
- **Four disjoint, immutable splits**: `train`, `val`, `id_test`, `ood_test`.
  - Pairwise disjointness verified by dataset index/ID hashes and **pairwise distinct file SHA-256** (enforced automatically by `manifest_schema.py`).
  - For temporal/rollout physics (Plasma-MHD), split by independent initial condition / trajectory ID (and disjoint horizon blocks), never random overlapping frames.
  - For QEC, generate `id_test` and `ood_test` shots using disjoint RNG seeds and disjoint circuit-noise streams from `train`/`val`.
  - For NQS/spin clusters, use disjoint lattice/coupling parameter points for `ood_test` (and note variational optimization is unsupervised w.r.t. `ED`/`DMRG` ground-truth energies — `ED`/`DMRG` is touched **only** inside the independent evaluator after variational sampling finishes!).
- **Preprocessing statistics** (mean, std, scale factors, principal-axis transforms) are fitted **strictly on `train`**. Never fit on `val`, `id_test`, or `ood_test`.
- **Single-shot locked test evaluation**: checkpoint selection, early stopping, HPO, and X-Ray pruning threshold selection read **only `val`**. `id_test` and `ood_test` are evaluated once per frozen val-selected checkpoint (or logged as immutable `eval_events` if a bug fix triggers a full versioned re-run).

### 2.4 Per-Seed Atomic Checkpointing & Resumability
Each `(method, seed)` writes exclusively to its own directory (zero shared mutable files across seeds):
- Checkpoint contents: `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `ema_state_dict` (if used), `epoch`, `global_step`, `elapsed_wall_s`, `best_val_metric`, `rng_states` (`python`, `numpy`, `torch_cpu`, `torch_cuda_all`), `seed`, `code_sha256`, `config_sha256`, `split_manifest_sha256`.
- **Atomic write pattern**:
  1. Serialize to `<ckpt_name>.pt.tmp`.
  2. Flush & `os.fsync(fd)`.
  3. Compute SHA-256 sidecar `<ckpt_name>.pt.sha256.tmp` -> `fsync` -> `os.replace`.
  4. Atomically rename `<ckpt_name>.pt.tmp` -> `<ckpt_name>.pt`.
  5. Retain `best_val.pt` (selected strictly on `val`) and `last.pt` (for crash recovery).
- **Safe resume validation**: on restart with `--resume`, verify that `seed`, `code_sha256`, `config_sha256`, and `split_manifest_sha256` in `last.pt` exactly match the current run. **Abort** on mismatch rather than silently mixing runs from two code versions.
- **Completion marker**: write `COMPLETE.json` (with `metrics.json` SHA-256, exit status, total wall time, peak VRAM) only after `val`, `id_test`, `ood_test`, and invariant checks all finish with zero NaN/Inf.

---

## 3. (b) Fair SOTA Baseline Head-to-Head Protocol

### 3.1 Matched Compute, Parameter & FLOP Budget Logging
Every method (`proposed` and every `baseline`) logs identical accounting fields in `metrics.json` and `run_manifest.json`:

- **Model footprint**: `param_count_trainable`, `param_count_buffers`, `model_bytes_fp32`, compiled `.rodata`/`.bss` bytes (where applicable).
- **Compute per sample**: analytical `flops_per_sample` / `macs_per_sample` (documented counting convention, counting multiply-adds consistently as 2 FLOPs across all methods; zero omissions of attention/FFT/conv/sparse ops).
- **Training cost**: `train_wall_clock_s`, `gpu_hours`, `est_usd`, `peak_vram_allocated_mb`, `peak_vram_reserved_mb`, `num_train_steps`, `total_samples_seen`.
- **Inference cost**: matched hardware, batch size, and precision (cross-referenced to §5).
- **Fairness pairings**: When a strong published SOTA baseline naturally differs in size, report:
  1. **Native / Published-Spec SOTA**: exact architecture/config from its reference paper or official library.
  2. **Budget-Matched SOTA** (if >2× parameter/FLOP mismatch exists): scaled baseline matching either `param_count` or `flops_per_sample` / wall-clock training budget.

### 3.2 Validation-Only Hyperparameter Tuning
- Pre-register identical HPO trial budget (e.g., max trials or GPU-minute cap) and search space per baseline in `baselines/<name>/hpo_config.json`.
- Evaluate all HPO trials strictly on **`val`**. Record every trial (including poor ones) in `baselines/<name>/hpo_val_log.csv`.
- **Anti-strawman check**: compare tuned baseline `val`/`id_test` score against published literature reference values (accounting for any dataset/noise difference). If a baseline performs suspiciously worse than literature, stop and debug the baseline implementation (`04_diagnosis_fix_rerun_playbook.md` §5) before running headline claims.
- Freeze the winning `val` hyperparameters and run all `>= 5` seeds identically on `train` -> `val` -> locked `id_test` / `ood_test`.

### 3.3 Paired Statistical Comparison Specification
For every `(proposed, baseline, metric, split)` pair matched on the exact same `seed` set `{s_1, ..., s_n}` (`n >= 5`):

1. Raw paired difference: $d_i = m_{\text{ours}}(s_i) - m_{\text{base}}(s_i)$, plus signed improvement $\Delta_i = +d_i$ (`higher_is_better`) or $-d_i$ (`lower_is_better`).
2. Per-method summary (computed strictly by `manifest_schema.py`):
   - `n`, `mean`, unbiased sample `std` (**`ddof=1`**), `var` (`ddof=1`), `sem = std / sqrt(n)`, `median`, `q1`, `q3`, `iqr`, `min`, `max`.
   - 95% Student-$t$ confidence interval: $\bar{x} \pm t_{0.975,\, n-1} \cdot \mathrm{SEM}$ (exact $t$-quantile via regularized incomplete beta function, verified for $n = 5\ldots30$).
3. Paired comparison statistics:
   - Mean, `std` (`ddof=1`), `sem`, and 95% Student-$t$ CI of $d_i$.
   - **Exact two-sided paired sign-flip permutation $p$-value**: exact enumeration over all $2^n$ sign assignments for $n \le 16$ (Monte Carlo with fixed seed + Phipson-Smyth `(k+1)/(M+1)` for $n > 16$).
   - **Two-sided paired Student-$t$ test** ($t = \bar{d} / (\mathrm{std}(d)/\sqrt{n})$, `df = n - 1`, exact $p$-value).
   - **Two-sided Wilcoxon signed-rank test** (zero differences excluded; ties averaged; exact distribution for $n_{\text{nz}} \le 20$).
   - **Effect size**: paired Cohen's $d_z = \bar{d} / \mathrm{std}(d, \mathrm{ddof}=1)$ and Hedges' small-sample bias-corrected $g_z = J(n-1)\,d_z$.
   - **Multiple-comparison control**: Holm-Bonferroni FWER-adjusted $p$-values across the baseline family per `(proposed, metric)`.

> **Statistical Resolution Note (`n = 5`):** For any two-sided nonparametric sign-flip permutation test or exact Wilcoxon signed-rank test with $n = 5$ paired seeds, the minimum mathematically achievable $p$-value is $2 / 2^5 = 0.0625 > 0.05$. Therefore, with $n = 5$:
> - Report exact $p$-values verbatim (e.g., `p_perm = 0.0625`) — **never** round or write `p < 0.05` from permutation/Wilcoxon at $n=5$.
> - Parametric paired-$t$ tests can attain $p < 0.05$ at $n=5$ only under approximate normality of $d_i$ (disclose this explicitly!).
> - If strict nonparametric `p_perm < 0.05` significance is required for a headline claim, pre-declare `n >= 6` (min $2/64 = 0.03125$) or preferably `n = 10` (min $2/1024 \approx 0.00195$).

---

## 4. (c) Principal-Axis X-Ray Closed-Form Extraction & Compilation Protocol

Run this pipeline on **every trained seed** (all `>= 5` seeds — never extract from only one hand-picked seed).

### 4.1 Extraction Stages (Per Seed)
1. **Operator Snapshot & Conditioning Audit**: dump effective learned linear/bilinear/rotor operators per layer (in `fp64`). Record singular value spectrum, spectral norm, condition number, and effective numerical rank.
2. **Principal-Axis SVD / Real Schur Block-Diagonalization**:
   - Symmetric/skew-symmetric or normal operators: orthogonal eigendecomposition / SVD into canonical principal axes.
   - General non-normal operators: real Schur decomposition `A = Q T Q^T` yielding `1×1` real and `2×2` conjugate rotation blocks.
   - Verify reconstruction error of orthogonal basis (`‖Q^T Q - I‖_F < 1e-12` in `fp64`) and similarity residual (`‖Q T Q^T - A‖_F / ‖A‖_F < 1e-12`).
   - Record Shaw rotation-cliff MDL (description length in bits) **before** vs **after** principal-axis rotation.
3. **Symbolic / Rational-Cayley Closed-Form Projection**:
   - Project onto minimal Clifford / de Groote 8-mult / irrep basis; select any rank/sparsity pruning threshold strictly on **`val`** (never `id_test`/`ood_test`).
   - Express rotational updates in exact rational Cayley form $R(\omega) = (I + [\omega]_\times)(I - [\omega]_\times)^{-1}$ (or Clifford rotor equivalent), checking denominator conditioning ($1 + \|\omega\|^2 \ge 1 > 0$) and absence of division-by-zero traps.
   - Emit standalone, dependency-free C99/C11 (`compiled_kernel.c`) and fused CUDA (`compiled_kernel.cu`) source files containing only explicit algebraic operations and scalar parameters.

### 4.2 Pre- vs Post-Compilation Parity Gate (Per Seed)
Evaluate original PyTorch model (`allow_tf32 = False`, `fp32` and `fp64` spot-check) vs extracted symbolic Python vs compiled AVX-512 C vs compiled `sm_90` CUDA on:
- Held-out `val` subset, full `id_test`, full `ood_test`, and adversarial stress inputs (zero input, large-norm input, boundary symmetries, high-iteration `K = 32, 64`).

| Gate | Threshold | Failure Action |
| :--- | :--- | :--- |
| Max absolute output error | `< 1e-5` (`fp32`), `< 1e-11` (`fp64`) | Halt; run layer-by-layer diff (`04_diagnosis_fix_rerun_playbook.md` §3). |
| Max relative output error | `< 1e-4` (with floor `1e-6` near zero) | Halt; check `-ffp-contract=off` and TF32 flags. |
| Primary task metric delta | Reported verbatim; must not silently degrade significance | Log exact delta; adjust pruning threshold on `val` if needed. |
| Invariant / norm drift delta | `< 1e-6` (`fp32`), `< 1e-12` (`fp64`) | Verify rational Cayley denominator & rotor accumulation precision. |

### 4.3 Parameter / Byte Compression & ELF Zero-LUT Binary Audit
For every compiled kernel object/shared library (`compiled_kernel.o` / `libkernel.so`):
1. **Compression accounting**:
   - `orig_param_count`, `orig_bytes_fp32`
   - `extracted_scalar_count`, `extracted_mdl_bits`
   - `param_compression_ratio = orig_param_count / extracted_scalar_count`
   - `byte_compression_ratio = orig_bytes_fp32 / (rodata_bytes + data_bytes + bss_bytes)`
2. **ELF Binary Verification (Linux H100 host; use `otool -l` / `size -m` / `nm` only for local macOS dry-runs)**:
   ```bash
   gcc -O3 -ffp-contract=off -march=native -c compiled_kernel.c -o compiled_kernel.o
   size -A compiled_kernel.o          > xray/seed_${S}/elf_size_A.txt
   readelf -S -W compiled_kernel.o    > xray/seed_${S}/elf_sections.txt
   nm -S --size-sort compiled_kernel.o > xray/seed_${S}/elf_symbols.txt
   objdump -h -s -j .rodata -j .data compiled_kernel.o > xray/seed_${S}/elf_rodata_dump.txt
   objdump -d compiled_kernel.o       > xray/seed_${S}/elf_disasm.txt
   ```
3. **Zero-Hidden-LUT Assertions** (stored in `xray/seed_${S}/kernel_size_sections.json`):
   - Total `.rodata` bytes consistent with declared extracted scalar constants (+ tiny IEEE-754 literals). Flag any unexplained block `> 4 KiB` or exceeding `declared_const_bytes + 512`.
   - `.data` and `.bss` bytes `== 0` (or explicitly bounded tiny constant scratch strictly justified — zero memoization tables or mutable caches!).
   - Zero calls to `fopen`, `open`, `mmap`, `malloc`, `calloc`, `rand`, or external BLAS/cuBLAS hidden LUTs inside the hot kernel symbol (verified via `nm -u`).
   - Record exact compiler version, flags, and SHA-256 of both `.c`/`.cu` source and compiled `.o`/`.so`. If `-ffast-math` or FMA contraction is tested for speed, benchmark it as a **separate** build variant and require parity `< 1e-5` independently.

---

## 5. (d) Bare-Metal Hardware Crossover Benchmark Protocol

### 5.1 Sweep Grid & Backends
- **Exact batch sizes (`14` points)**:
  ```text
  B = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384, 65536]
  ```
  (If memory limits forbid `B = 65536` for a specific heavy baseline, record `status: "oom"` honestly with `peak_vram_mb` — never extrapolate or fabricate a latency!)
- **Five backend tracks**:
  1. `avx512_c_1t`: Bare-metal C with `-O3 -mavx512f -mavx512dq` (verify CPU flags from `lscpu`), single physical core (`taskset -c 0 numactl --membind=0`, `OMP_NUM_THREADS=1`).
  2. `avx512_c_mt`: Same binary with OpenMP pinned to physical cores (`OMP_PROC_BIND=close OMP_PLACES=cores OMP_NUM_THREADS=<phys_cores>`; record exact thread count and whether SMT is excluded).
  3. `h100_pytorch_eager`: PyTorch eager mode on H100 (`fp32` primary; optional separately tagged `bf16` / `tf32` track).
  4. `h100_pytorch_cudagraph`: PyTorch CUDA Graph replay with static pre-allocated I/O buffers (note explicitly that buffer copy H2D/D2H is measured in `host_e2e_us` and excluded from `device_event_us`).
  5. `h100_fused_sm90_cuda`: Hand-fused `sm_90` CUDA C++ kernel (`nvcc -O3 -arch=sm_90`), reporting **both**:
     - `device_event_us`: `cudaEventElapsedTime` across the kernel launch on the active stream (device-side pure kernel execution).
     - `host_e2e_us`: `clock_gettime(CLOCK_MONOTONIC)` spanning H2D copy + kernel launch + D2H copy + `cudaStreamSynchronize` (real end-to-end serving latency).
- **Optional precision label**: keep `fp32` as the apples-to-apples primary crossover benchmark; never compare `bf16` GPU against `fp32` CPU without explicit dual labeling.

### 5.2 Measurement Hygiene, Warmups & Timing Metrics
- **Environment lock & disclosure**: GPU persistence mode (`nvidia-smi -pm 1`) if permitted; record locked/actual SM & memory clocks, ECC state, CPU governor, NUMA topology, and confirm zero competing processes on the GPU.
- **Cache state**: explicitly execute and label **warm-cache** (repeated working buffer) mode; optionally add **cold-L2** sweep (`>= 2× L2` flush buffer between iterations) for production-realistic `B = 1..64` reporting.
- **Warmup & sample counts**:
  - `B <= 1024`: `>= 200` warmup iterations (and `>= 0.5 s` stabilization), `N = 2000` timed iterations.
  - `B >= 4096`: `>= 30` warmup iterations, `N = 300` timed iterations.
- **Per-`(backend, B, metric_kind)` outputs**:
  - Store raw per-iteration timings in `benchmarks/crossover_raw_samples.npz`.
  - Compute `median_us` (`p50`), `p95_us`, `p99_us`, `min_us`, `max_us`, `mean_us`, `std_us` (`ddof=1`).
  - Compute throughput `samples_per_sec = B * 1e6 / median_us`, achieved `gflops_per_sec`, achieved `gb_per_sec` (analytic minimal memory traffic), and roofline efficiency fraction.
- **Exact crossover batch size `B*`**:
  - Compute `B*` separately for every `(cpu_backend, gpu_backend, timing_kind)` pair (e.g., `avx512_c_1t` vs `h100_fused_sm90_cuda [host_e2e_us]`, `avx512_c_mt` vs `h100_fused_sm90_cuda [host_e2e_us]`, and vs `device_event_us`).
  - Report **both**:
    1. `b_star_discrete`: smallest tested `B` where GPU `median_us < CPU median_us` (and remains faster for all larger tested `B`; flag any non-monotonic anomaly!).
    2. `b_star_interp`: log-log linear interpolation of `median_us(B)` crossing point between the bracketing pair `(B_lo, B_hi)`, plus a 95% bootstrap band from raw iteration samples.

### 5.3 NVML Power, Clock & Utilization Logging
Run an asynchronous NVML sampler (`pynvml` at `50 ms` cadence, or `10 ms` diagnostic burst if utilization sawtooth appears) synchronized via monotonic timestamps alongside the entire sweep, writing `benchmarks/nvml_telemetry.csv`:
- Columns: `ts_monotonic_s`, `backend`, `batch_size`, `phase` (`warmup|measure|idle`), `power_draw_w`, `power_limit_w`, `sm_clock_mhz`, `mem_clock_mhz`, `gpu_util_pct`, `mem_util_pct`, `vram_used_mb`, `temp_c`, `throttle_reasons_hex`, `ecc_uncorrected`.
- Compute per-`(backend, B)` energy efficiency: `uj_per_sample = (mean_power_w * 1e6) / samples_per_sec` (and note idle baseline subtraction separately if reported).
- Flag any sweep point with thermal/power throttling (`throttle_reasons_hex != 0x0`) or `ecc_uncorrected > 0`.

---

## 6. (e) Atomic Sync & Raw Artifact Manifest Contract

All downstream audits (`audit-exp-lead`) and plotting/paper scripts (`figures-paper-lead`) MUST ingest **only** verified raw artifacts under `/Users/gavin/Desktop/deducing/experiments/raw/{{CAMPAIGN_ID}}/` accompanied by a valid `run_manifest.json` and `SHA256SUMS.txt`. Zero hand-typed numbers anywhere.

### 6.1 Canonical Directory Layout
```text
/Users/gavin/Desktop/deducing/experiments/raw/{{CAMPAIGN_ID}}/
├── run_manifest.json                    # Validated by manifest_schema.py --validate --verify-files
├── SHA256SUMS.txt                       # Generated on H100, re-verified on local Mac post-sync
├── env_snapshot.json                    # Hardware, OS, driver, CUDA, nvcc, gcc, torch, lscpu, pip freeze
├── config_frozen.json                   # Exact frozen hyperparameters & precision flags
├── split_manifest.json                  # train/val/id_test/ood_test paths, counts, distinct SHA-256s
├── seeds/
│   └── {{MODEL_FAMILY}}/
│       └── seed_<S>/                    # S in {42, 137, 256, 512, 1024} (or expanded set)
│           ├── metrics.json             # Strict allow_nan=False per-seed metrics & accounting
│           ├── history.csv              # Per-epoch/step train/val loss, metric, norm drift, Lyapunov V
│           ├── predictions_id.npz       # Raw ID test predictions / sampled outputs
│           ├── predictions_ood.npz      # Raw OOD test predictions / sampled outputs
│           ├── invariant_audit.json     # Max/mean drift, Lyapunov monotonicity fraction, precision mode
│           ├── checkpoint_meta.json     # Checkpoint SHA-256, best_val epoch, wall-clock, resume log
│           └── COMPLETE.json            # Atomic completion sentinel
├── baselines/
│   └── <baseline_name>/
│       ├── hpo_config.json              # Pre-registered search space & trial budget
│       ├── hpo_val_log.csv              # All HPO trials evaluated on val ONLY
│       └── seed_<S>/
│           ├── metrics.json             # Same schema as proposed model
│           ├── history.csv
│           ├── predictions_id.npz
│           ├── predictions_ood.npz
│           └── COMPLETE.json
├── xray/
│   └── seed_<S>/                        # Every trained seed extracted independently
│       ├── svd_schur_report.json        # Spectrum, rank, Schur residual, Shaw MDL bits pre/post
│       ├── parity_check.json            # PyTorch vs symbolic vs C vs CUDA (< 1e-5)
│       ├── kernel_size_sections.json    # .text/.rodata/.data/.bss bytes, compression ratios, zero-LUT bool
│       ├── elf_size_A.txt
│       ├── elf_sections.txt
│       ├── elf_symbols.txt
│       ├── elf_rodata_dump.txt
│       ├── elf_disasm.txt
│       └── compiled_kernel.{c,cu}       # Clean source artifact (binary .so hashed separately)
├── benchmarks/
│   ├── crossover_sweep.csv              # Summary table across all 14 B × 5 backends × timing kinds
│   ├── crossover_raw_samples.npz        # Raw per-iteration timing arrays (µs)
│   ├── crossover_summary.json           # Exact B* (discrete & interpolated), roofline, energy/sample
│   └── nvml_telemetry.csv               # Power, clocks, util, VRAM, throttle flags, ECC
└── aggregated/
    └── summary_tables.json              # Generated ONLY by manifest_schema.py --aggregate
```

### 6.2 Per-Seed `metrics.json` Required Contract
```json
{
  "schema_version": "1.0.0",
  "campaign_id": "{{CAMPAIGN_ID}}",
  "method": "{{MODEL_FAMILY}}",
  "role": "proposed",
  "seed": 42,
  "split_metrics": {
    "val": { "{{PRIMARY_METRIC}}": 0.0 },
    "id_test": { "{{PRIMARY_METRIC}}": 0.0 },
    "ood_test": { "{{PRIMARY_METRIC}}": 0.0 }
  },
  "metrics": {
    "{{PRIMARY_METRIC}}": 0.0,
    "norm_drift_max": 0.0,
    "lyapunov_monotone_frac": 1.0,
    "invariant_error_max": 0.0
  },
  "accounting": {
    "param_count": 0,
    "flops_per_sample": 0,
    "train_wall_clock_s": 0.0,
    "peak_vram_mb": 0.0,
    "gpu_hours": 0.0,
    "est_usd": 0.0
  },
  "nonfinite_detected": false
}
```
> Every JSON file must serialize with `allow_nan=False`. `manifest_schema.py --validate --verify-files` and `--aggregate` reject `NaN`, `Infinity`, and `-Infinity` strictly at parse time.

### 6.3 Atomic Sync & Local Verification Procedure (Before Any Teardown!)
1. On H100 remote host, generate checksums and validate manifest:
   ```bash
   cd "${REMOTE_RAW_DIR}"
   python3 "${RUN_PLANS_DIR}/manifest_schema.py" --validate run_manifest.json --base-dir . --verify-files
   python3 "${RUN_PLANS_DIR}/manifest_schema.py" --aggregate . --verify-files --output aggregated/summary_tables.json
   find . -type f ! -name SHA256SUMS.txt | LC_ALL=C sort | xargs sha256sum > SHA256SUMS.txt
   ```
2. Atomic pull to local Mac (staged to `.sync_tmp/`, then verified and atomically promoted):
   ```bash
   rsync -az --partial --delay-updates --checksum \
     "${REMOTE_HOST}:${REMOTE_RAW_DIR}/" \
     "/Users/gavin/Desktop/deducing/experiments/raw/{{CAMPAIGN_ID}}.sync_tmp/"
   (cd "/Users/gavin/Desktop/deducing/experiments/raw/{{CAMPAIGN_ID}}.sync_tmp" && shasum -a 256 -c SHA256SUMS.txt)
   mv "/Users/gavin/Desktop/deducing/experiments/raw/{{CAMPAIGN_ID}}.sync_tmp" \
      "/Users/gavin/Desktop/deducing/experiments/raw/{{CAMPAIGN_ID}}"
   python3 /Users/gavin/Desktop/deducing/experiments/run_plans/manifest_schema.py \
     --validate "/Users/gavin/Desktop/deducing/experiments/raw/{{CAMPAIGN_ID}}/run_manifest.json" \
     --base-dir "/Users/gavin/Desktop/deducing/experiments/raw/{{CAMPAIGN_ID}}" \
     --verify-files
   ```
3. **Never overwrite a synced campaign directory in place** during Audit R1/R2 fixes: version the campaign/sub-run (`<campaign_id>_r1fix`, or versioned artifact paths recorded in `audit_triage.json` with `sha256_before` / `sha256_after`).
4. **Teardown gate**: H100 instance teardown is strictly forbidden until local `shasum -a 256 -c SHA256SUMS.txt` AND `manifest_schema.py --validate --verify-files` both exit `0`.

---

## 7. Operational Execution Sequence

1. **Confirm** `01_pilot_parity_gate.md` PASS and freeze `run_manifest.json` draft (`status: "planned"`).
2. **Execute** main proposed model across all `>= 5` seeds (checkpointed atomically per seed).
3. **Execute** validation-only HPO and frozen `>= 5`-seed sweeps for every SOTA baseline.
4. **Execute** Principal-Axis X-Ray extraction, parity verification, and ELF zero-LUT audit on **every** trained seed.
5. **Execute** bare-metal crossover benchmark sweep (`14` batch sizes × `5` backends + NVML telemetry) and compute `B*`.
6. **Run** `manifest_schema.py --validate --verify-files` and `--aggregate` on remote host; generate `SHA256SUMS.txt`.
7. **Sync** atomically to `/Users/gavin/Desktop/deducing/experiments/raw/{{CAMPAIGN_ID}}/`; re-verify SHA-256 locally.
8. **Hand off** verified raw directory (plus exact cost/GPU-hour totals) to `@run-iterate-lead` -> `03_ablations_ood_plan.md` / `audit-exp-lead` Round 1.
