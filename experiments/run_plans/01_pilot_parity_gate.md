# 01 — Mandatory 5-Minute H100 Pilot & Parity Gate Checklist

> **Status:** Phase 1 Template — **DO NOT launch GPU jobs until `@coordinator` posts `[IMPL-AND-GPU-READY]`.**  
> **Owner:** `ri-pilot` (reporting to `@run-iterate-lead`)  
> **Target Wall-Clock Budget:** `<= 5:00` (`300 s`) on a single allocated `H100_SXM` node  
> **ORX Spend Gate:** `<= $35.00` **GREEN** (`PASS`) · `$35.00–$50.00` **AMBER** (`WARN`, requires review) · `> $50.00` **RED** (`FAIL`, hard stop)  
> **Automated Gate Evaluator:** [`pilot_gate_checker.py`](file:///Users/gavin/Desktop/deducing/experiments/run_plans/pilot_gate_checker.py)

---

## Hard-Stop Rule

**No full multi-seed run (`02_main_multiseed_plan.md`) or ablation sweep (`03_ablations_ood_plan.md`) may launch until ALL five gates (a)–(e) below pass via `pilot_gate_checker.py` with exit code `0`.**

- Any **FAIL** (`exit 2`) → stop immediately, preserve the failing pilot telemetry JSON and stderr log, do **not** burn GPU hours launching full jobs, and escalate to `@run-iterate-lead` to dispatch `ri-fixrerun` (code/hyperparameter/kernel issue), `impl-exp-lead` (core v2/baseline/verifier bug), or `orx-compute-lead` (hardware/ECC/environment defect).
- Any **AMBER / WARN** (e.g., `$35–$50` projected total or host-starvation sawtooth) → resolve or obtain explicit `@run-iterate-lead` sign-off before launching full sweeps; run with `--strict-warn` in unattended mode.

---

## Domain-Specific Hook Slots (Fill at `[IMPL-AND-GPU-READY]`)

Fill **only** the column/row corresponding to the winning breakthrough target selected at `[DESIGN-GO]` before running Step 0.

| Hook Slot | Placeholder | Option A: QEC Decoder | Option B: MHD-Plasma Closure | Option C: Frustrated Quantum Spin NQS |
|---|---|---|---|---|
| `TARGET_DOMAIN` | `<DOMAIN>` | `qec_decoder` | `mhd_plasma_closure` | `quantum_spin_nqs` |
| `PILOT_SLICE` | `<PILOT_CONFIG>` | e.g., distance `d = 5` (or smallest non-trivial code), `p = 0.005`, short shot batch | e.g., `Re, Rm` pilot grid, short DNS rollout window `T_pilot` | e.g., `L x L = 4x4` (ED-exact) or small `6x6` `J2/J1 = 0.5`, few VMC steps |
| `INVARIANT_SPEC` | `<INVARIANTS>` | Multivector norm + stabilizer commutation / syndrome parity | Multivector norm + `div(B) = 0` + energy / cross- & magnetic-helicity drift | Multivector norm / unitarity + `S^z`, spin-parity, lattice symmetry |
| `VERIFIER_POS` | `<POS_TEST>` | Known low-error Stim shots decoded to exact logical observable | Exact analytical / DNS reference residual below tolerance | Exact ED/DMRG ground-state energy & symmetry eigenstate (`E >= E_0`) |
| `VERIFIER_NEG` | `<NEG_TEST>` | Corrupted syndrome / flipped logical label / unphysical noise | Injected `div(B) != 0` / energy-creating residual / NaN field | Unnormalized `psi` / `E < E_0` cheat / symmetry-violating state |
| `SOTA_BASELINES` | `<BASELINES>` | e.g., PyMatching (MWPM), BP-OSD, published neural QEC baseline(s) | e.g., Smagorinsky/dynamic closure, FNO, CNN/ResNet closure | e.g., RBM, GCNN/ViT/RNN-NQS, DMRG/ED reference |
| `OOD_PILOT_HOOK` | `<OOD_PROBE>` | 1 step up in distance `d` or elevated error rate `p` | 1 step up in `Re, Rm` or longer rollout horizon `K` | 1 step up in `L` or frustration ratio `J2/J1` |
| `HORIZON_STEPS` | `<K_PILOT>` | `K = 3 -> 16` short equilibrium loop probe | `K = 3 -> 16` rollout / equilibrium probe | `K = 3 -> 16` imaginary-time / equilibrium loop probe |

Fill these concrete pointers at `[IMPL-AND-GPU-READY]`:
- `REPO_COMMIT_SHA`: `<FILL>`
- `MANIFEST_SHA256_FILE`: `<FILL>`
- `MODEL_ENTRYPOINT`: `<FILL>` (Metriplectic Clifford v2 module path)
- `C_KERNEL_BIN`: `<FILL>` (compiled AVX-512 `.so` / executable)
- `CUDA_KERNEL_BIN`: `<FILL>` (compiled `sm_90` fused CUDA `.so` / executable)
- `VERIFIER_CMD`: `<FILL>`
- `PILOT_TELEMETRY_OUT`: `/Users/gavin/Desktop/deducing/experiments/raw/pilot_telemetry.json`
- `PILOT_REPORT_OUT`: `/Users/gavin/Desktop/deducing/experiments/raw/pilot_gate_report.json`

---

## Step-by-Step 5-Minute Gate Protocol

### Gate (a) — Environment, Hardware Sanity & Artifact Sync (`0:00–0:45`)

- [ ] **GPU identity & health (`nvidia-smi`):** Confirm `H100` SXM (`sm_90`), persistence mode enabled, nominal boost clocks, zero throttling flags, and sufficient free VRAM (`>= 70 GiB` on 80 GB H100 SXM).
- [ ] **ECC cleanliness:** Verify volatile and aggregate **uncorrectable** ECC error counters are strictly `0`.
- [ ] **Zero pre-existing rogue processes:** Confirm `nvidia-smi --query-compute-apps` lists `0` unrelated compute PIDs (never kill pre-existing processes you do not own; alert `orx-compute-lead` immediately).
- [ ] **CPU AVX-512 capability (`lscpu`):** Confirm flags `avx512f`, `avx512dq`, `avx512bw`, `avx512vl` are present (record optional `avx512_vnni`, `avx512_fp16`).
- [ ] **Compiler & runtime stack:** Record exact `nvcc --version`, `gcc --version`, `python3 --version`, `torch.__version__`, `torch.version.cuda`, and confirm `torch.cuda.is_available() == True` and `get_device_capability(0) == (9, 0)`.
- [ ] **Exact code/data sync verification:** Verify local vs remote file tree SHA-256 manifest matches byte-for-byte (`sha256_mismatches == 0`, `sha256_sync_verified == true`), and confirm zero stray modified files.

```bash
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.free,clocks.sm,clocks.mem,ecc.errors.uncorrected.volatile.total,ecc.errors.uncorrected.aggregate.total,clocks_throttle_reasons.active --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
lscpu | grep -iE "model name|flags" | head -n 4
nvcc --version | tail -n 2 && gcc --version | head -n 1
python3 -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_capability(0))"
sha256sum -c "<MANIFEST_SHA256_FILE>"
```

**Hard PASS Criteria:** `H100` SXM (`9.0`), `ecc_uncorrectable_errors == 0`, `rogue_processes_count == 0`, all 4 core AVX-512 flags present, `torch_cuda_available == true`, `sha256_sync_verified == true`, `sha256_mismatches == 0`.

---

### Gate (b) — Zero-NaN / Zero-Inf, Architecture Hygiene & Conservation Smoke Test (`0:45–2:00`)

Run **1 deterministic seed** (e.g., `seed = 42`) on `<PILOT_CONFIG>` for a short horizon (forward + backward train steps plus `<K_PILOT>` rollout/equilibrium steps).

- [ ] **Strict finiteness:** Confirm forward activations/outputs, loss, rollout states, and ALL parameter gradients after `loss.backward()` contain **zero `NaN` and zero `Inf`** (`forward_finite == true`, `backward_finite == true`, `zero_nan_inf == true`). Verify telemetry JSON itself contains no literal `NaN`/`Infinity`/`-Infinity`.
- [ ] **Zero-`LayerNorm` invariant:** Statically AND dynamically inspect the instantiated Metriplectic Clifford v2 module tree for `torch.nn.LayerNorm`, `F.layer_norm`, or hidden RMSNorm/Pre-LN normalization layers. Must be strictly `layer_norm_count == 0`.
- [ ] **Norm & invariant conservation drift:**
  - `fp32` mode: `norm_drift_fp32 < 1e-6` and (when applicable) `invariant_drift_fp32 < 1e-6`.
  - `fp64` mode: `norm_drift_fp64 < 1e-12` and (when applicable) `invariant_drift_fp64 < 1e-12`.
  - If the pilot runs both `fp32` and `fp64` smoke checks, record and enforce **both**.
- [ ] **Monotonic Lyapunov descent:** Log the discrete Lyapunov functional sequence $V(z_0), V(z_1), \dots, V(z_K)$ across rollout/equilibrium steps and verify $V(z_{k+1}) \le V(z_k) + \epsilon_{\text{fp}}$ at every step (`\epsilon_fp = 1e-6` in `fp32`, `1e-12` in `fp64`), confirming `100%` monotone descent (`lyapunov_monotone == true`).

**Hard PASS Criteria:** Zero non-finite values anywhere (recursive JSON scan + runtime), `layer_norm_count == 0`, drift strictly below `1e-6` (`fp32`) / `1e-12` (`fp64`), 100% monotonic Lyapunov descent.

---

### Gate (c) — Bare-Metal C/AVX-512 & Fused `sm_90` CUDA Parity + ELF Audit (`2:00–3:15`)

Compare **both** compiled kernels (`c_avx512` and `cuda_sm90_fused`, plus `xray_compiled` if ready) against the reference PyTorch eager forward pass on identical deterministic tensors (test at least `B = 1`, an odd unaligned batch e.g. `B = 7` or `33`, and a vectorized batch e.g. `B = 256` or `1024`, including extreme-norm edge inputs).

- [ ] **Numerical parity (`c_avx512` vs PyTorch):** `max_abs_err < 1e-5` AND `max_rel_err < 1e-4` (relative error computed with documented safe denominator, e.g. `max(|ref|, 1e-8)`).
- [ ] **Numerical parity (`cuda_sm90_fused` vs PyTorch):** `max_abs_err < 1e-5` AND `max_rel_err < 1e-4`.
- [ ] **ELF `.rodata` / `.bss` audit (zero hidden LUTs):** Inspect both compiled artifacts with `size -A` / `objdump -h` / `nm --size-sort`. Confirm zero hidden lookup tables, zero unbudgeted static constant arrays, and section sizes strictly inside the declared parameter/workspace budget.

```bash
size -A "<C_KERNEL_BIN>" | grep -E "section|\.rodata|\.bss|\.data|\.text"
objdump -h "<CUDA_KERNEL_BIN>" | grep -E "Idx|\.rodata|\.bss|\.data|\.nv_constant"
nm --size-sort --radix=d "<C_KERNEL_BIN>" | tail -n 20
```

**Hard PASS Criteria:** Every required backend passes `max_abs_err < 1e-5`, `max_rel_err < 1e-4`, `elf_audit_passed == true`, `hidden_lut_detected == false`, and `.rodata`/`.bss` sizes within declared budgets.

---

### Gate (d) — Independent Domain Verifier & Real SOTA Baseline Sanity (`3:15–4:15`)

- [ ] **Verifier positive self-test:** Run `<VERIFIER_CMD>` on `<POS_TEST>` (exact synthetic ground truth); confirm exact PASS (`positive_selftest_passed == true`).
- [ ] **Verifier negative / adversarial self-test:** Run `<VERIFIER_CMD>` on `<NEG_TEST>` (at least 1 — prefer 3+ — corrupted/cheating/unphysical inputs, including NaN injection and symmetry/conservation breaks); confirm verifier **rejects every single adversarial input** (`negative_selftest_passed == true`, `adversarial_cases_tested >= 1`).
- [ ] **Every real SOTA baseline executes cleanly:** Run a short smoke pass for each baseline in `<BASELINES>` confirming:
  - clean exit without OOM/error (`executed_cleanly == true`),
  - matched compute logging (`params`, `flops` — `compute_logged == true`),
  - matched memory logging (`peak_vram_mb` / host RAM — `memory_logged == true`),
  - zero data leakage (`data_leakage_detected == false`),
  - disjoint train/val/ID-test/OOD-test split hashes verified (`split_disjoint_verified == true`),
  - hyperparameter tuning restricted to validation split only (`val_only_tuning_verified == true`).

**Hard PASS Criteria:** Verifier catches all adversarial inputs and accepts ground truth; every real SOTA baseline executes cleanly with full compute/memory logging and verified zero leakage.

---

### Gate (e) — ETA, NVML GPU Utilization & ORX Dollar-Cost Forecast (`4:15–5:00`)

Sample NVML utilization at `1 Hz` throughout the steady-state pilot GPU step(s) (exclude initial compile/import warmup from the utilization samples, or tag warmup separately so sawtooth detection reflects real execution):

```bash
nvidia-smi dmon -s pucmt -d 1 -c 60 > /tmp/pilot_dmon.log
```

- [ ] **Steady-state throughput & per-step timing:** Record `measured_sec_per_step`, `steps_per_seed`, and planned `n_seeds` (`>= 5`) for Main, Baselines, Ablations/OOD, and R1/R2 Fix/Re-run contingency reserve (`>= 30%` recommended; checker warns below `25%`).
- [ ] **NVML utilization & host-starvation sawtooth check:**
  - Flag **host-starvation sawtooth** immediately if utilization swings sharply between near-idle and high load (e.g., `p90 - p10 >= 35%` with repeated direction reversals) — usually indicates synchronous Python data loading, excessive `.item()` / `.cpu()` syncs, or unbatched host-to-device transfers. Fix *before* launching multi-seed sweeps!
  - Hard fail if mean GPU utilization `< 20%` or `thermal_throttle_detected == true`.
  - Warn if mean GPU utilization `< 60%` or sawtooth detected.
- [ ] **Exact wall-clock & ORX dollar-cost projection:** Compute `projected_total_usd = prior_spend_usd + pilot_cost_usd + base_campaign_usd + rerun_headroom_usd` using the live ORX `H100_SXM` hourly rate (verify live rate via `orx` CLI before running!).
  - **`<= $35.00`**: **GREEN (`PASS`)** — cleared to launch full campaign.
  - **`$35.00 < total <= $50.00`**: **AMBER (`WARN`)** — pause and review pruning/optimization options with `@run-iterate-lead`.
  - **`> $50.00`**: **RED (`FAIL`)** — hard stop; do NOT launch full campaign until cost fits comfortably under `$50.00` (with contingency headroom).
- [ ] **Pilot duration check:** Target `pilot_wall_seconds <= 300.0` (`WARN` if `300–900 s`, `FAIL` if `> 900 s`).

---

## Expected Telemetry JSON Schema

Generate `/Users/gavin/Desktop/deducing/experiments/raw/pilot_telemetry.json` matching the canonical schema emitted by:

```bash
python3 /Users/gavin/Desktop/deducing/experiments/run_plans/pilot_gate_checker.py --print-template
```

Required top-level sections:
1. `meta`: `run_id`, `domain`, `precision` (`"fp32"` or `"fp64"`), `seed`, `pilot_wall_seconds`, `timestamp_utc`
2. `env_hardware_sync`: GPU model, compute capability, ECC uncorrectable count, rogue PID count, AVX-512 flags, `nvcc_version`, `gcc_version`, `torch_cuda_available`, `sha256_sync_verified`, `sha256_mismatches`
3. `smoke_numerics_conservation`: `forward_finite`, `backward_finite`, `zero_nan_inf`, `layer_norm_count`, `norm_drift_fp32` / `norm_drift_fp64`, optional `invariant_drift_fp32` / `invariant_drift_fp64`, `lyapunov_values` (list of step floats) and/or `lyapunov_monotone`
4. `parity_and_elf`: `backends` dict (`c_avx512`, `cuda_sm90_fused`, optional `xray_compiled`) with `max_abs_err`, `max_rel_err`, `rodata_bytes`, `bss_bytes`, `rodata_budget_bytes`, `bss_budget_bytes`, `hidden_lut_detected`, `elf_audit_passed`
5. `verifier_and_baselines`: `verifier` (`positive_selftest_passed`, `negative_selftest_passed`, `adversarial_cases_tested`) and `baselines` (per-baseline execution, compute/memory logging, zero-leakage & split-disjoint flags)
6. `utilization_eta_cost`: `gpu_util_samples_pct` (optional `1 Hz` array), `mean_util_pct` (optional if array supplied), `thermal_throttle_detected`, `orx_hourly_rate_usd`, `prior_spend_usd`, `pilot_included_in_prior`, `pilot_cost_usd` (optional; computed from `pilot_wall_seconds` if omitted), and `campaign_buckets` (`main`, `baselines`, `ablations_ood`, `rerun_headroom` — each accepting `estimated_hours` and/or `measured_sec_per_step` + `steps_per_seed` + `n_seeds`).

---

## Automated Gate Execution & Sign-Off Commands

```bash
# 1. Run pilot telemetry check (standard mode: exit 0 = PASS/WARN, exit 2 = FAIL, exit 1 = IO/CLI error)
python3 /Users/gavin/Desktop/deducing/experiments/run_plans/pilot_gate_checker.py \
  --input /Users/gavin/Desktop/deducing/experiments/raw/pilot_telemetry.json \
  --output /Users/gavin/Desktop/deducing/experiments/raw/pilot_gate_report.json

# 2. Optional strict unattended mode (treats AMBER / utilization WARN as exit 2)
python3 /Users/gavin/Desktop/deducing/experiments/run_plans/pilot_gate_checker.py \
  --input /Users/gavin/Desktop/deducing/experiments/raw/pilot_telemetry.json \
  --output /Users/gavin/Desktop/deducing/experiments/raw/pilot_gate_report.json \
  --strict-warn
```

### Pilot Gate Sign-Off Record (Complete Live at `[IMPL-AND-GPU-READY]`)

| Field | Value |
|---|---|
| Run ID / Git SHA | `<FILL>` |
| Domain / Pilot Slice | `<FILL>` |
| Gate (a) Env / Sync | `PENDING` |
| Gate (b) Numerics / Conservation / Zero-LN / Lyapunov | `PENDING` |
| Gate (c) C/AVX-512 & CUDA `sm_90` Parity + ELF | `PENDING` |
| Gate (d) Verifier (+/-) & Baselines Zero-Leakage | `PENDING` |
| Gate (e) Util / ETA / Budget Band | `PENDING` (`$__ / $35 warn / $50 cap`) |
| `pilot_gate_checker.py` Exit Code & Report SHA-256 | `<FILL>` |
| Decision | `BLOCKED — AWAITING [IMPL-AND-GPU-READY]` |
