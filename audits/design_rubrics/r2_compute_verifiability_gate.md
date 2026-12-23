# Round 2 Independent Audit Rubric: Compute Budget, Zero-Shortcut Verifiability, Triple-Kernel Lean 4 Coverage & Overnight `GO / NO-GO` Gate

- **Auditor Role:** `ad-r2-eng` (Round 2 Independent Gatekeeper)
- **Reports To:** `@audit-design-lead` only
- **Independence Status:** Strictly Round 2 — authored prior to inspecting Round 1 critiques or patched design drafts. No edits permitted to `inputs/`, `analysis/`, `exp/`, or any non-rubric files during Phase 1.
- **Decision Type:** Binary **`GO` / `NO-GO`** launch gate. Any single **`HARD BLOCKER = FAIL`** forces **`NO-GO`**. No conditional waivers for budget caps, cheating loopholes, axiom leaks, or pre-existing instance safety.

---

## 0. Audit Scope & Required Round 2 Input Artifacts

Before scoring this rubric in Round 2, the design package submitted for audit MUST provide concrete, version-pinned artifacts covering all items below. Missing artifacts automatically trigger `FAIL` on the corresponding gate.

| ID | Required Input | Purpose |
|---|---|---|
| `IN-1` | Architecture v2 design doc + headline claim list | Source of truth for method, invariants, problem sizes, baselines, and claims |
| `IN-2` | Compute & ORX execution plan (with live `H100_SXM` quote/CLI rate) | Cost worksheet, wall-clock estimates, watchdog specs, teardown rules |
| `IN-3` | Experiment, seeding, raw-artifact & plotting pipeline spec | Reproducibility, anti-cheating, evaluation symmetry |
| `IN-4` | Bare-metal CPU (AVX-512) / fused GPU (`sm_90`) kernel spec (or signed N/A justification) | Parity harness, benchmarking fairness, ELF memory audit plan |
| `IN-5` | `src/lean_theorem_spec.md` + `lean-toolchain` / Mathlib / checker pins | 1-to-1 theorem coverage, non-vacuity, triple-kernel replay, overnight feasibility |
| `IN-6` | End-to-end overnight schedule DAG + final deliverable checklist | Critical path, concurrency, post-experiment & paper audit loops, crisp deliverables |

---

## 1. Pillar A — Exact H100 Wall-Clock & Dollar Budget Audit Model (`<= $50` Hard Cap of `$150`, Target `$5–$25`)

### 1.1 Hard Financial Envelope

| Parameter | Limit / Formula | Rule |
|---|---|---|
| Account Balance | `$150.00` (nominal total) | `>= $100.00` MUST remain untouched after full completion |
| **Hard Cap (Grand Total)** | **`$50.00`** | Includes **all** phases, reserve, storage, egress, startup/teardown rounding |
| **Target Band (Grand Total)** | **`$5.00–$25.00`** | Exceeding `$25.00` (up to `$50.00`) requires explicit written justification of why smaller/cheaper configs would invalidate claims |
| **Contingency Reserve** | **`>= 30%` of Pre-Reserve Subtotal** | Explicitly reserved for Round 1 / Round 2 **post-experiment audit re-runs**; forbidden for speculative sweeps |
| **Max Pre-Reserve Subtotal (Hard Cap)** | **`$50.00 / 1.30 = $38.46`** | With `Reserve >= $11.54` (`>= 30.0%` of `$38.46`), `Subtotal + Reserve <= $50.00` |
| **Max Pre-Reserve Subtotal (Target High)** | **`$25.00 / 1.30 = $19.23`** | With `Reserve >= $5.77` (`>= 30.0%` of `$19.23`), `Subtotal + Reserve <= $25.00` |
| **Min Pre-Reserve Subtotal (Target Low)** | **`$3.84` + `$1.16` reserve = `$5.00`** | `1.16 / 3.84 = 30.21%` |

### 1.2 Live Pricing Verification & GPU-Hour Ceiling Reference

The design MUST quote the **live** ORX `H100_SXM` hourly rate (`r_live`, USD/GPU-hr) captured from the ORX CLI/API/billing page with a UTC timestamp, billing granularity (per-second vs per-minute vs per-hour minimum), plus any persistent volume, snapshot, IP, or egress fees (`F_aux`). Unverified hardcoded rates are an automatic **`FAIL`**.

Sensitivity table (floored to 2 decimals so `hrs * rate` never exceeds cap; assumes `F_aux = $0` — subtract `F_aux` from subtotal first if non-zero):

| Assumed `r_live` ($/GPU-hr) | Max GPU-hrs for `$25` Target (`$19.23` subtotal) | Max GPU-hrs for `$50` Hard Cap (`$38.46` subtotal) | Reserve Floor @ `$50` Cap |
|---:|---:|---:|---:|
| `$2.00` | `9.61` | `19.23` | `$11.54` |
| `$2.50` | `7.69` | `15.38` | `$11.55` |
| `$3.00` | `6.41` | `12.82` | `$11.54` |
| `$3.50` | `5.49` | `10.98` | `$11.57` |
| `$4.00` | `4.80` | `9.61` | `$11.56` |
| `$4.50` | `4.27` | `8.54` | `$11.57` |

### 1.3 Mandatory Quantitative Budget Audit Worksheet

Every line item below MUST be filled with concrete numbers derived from either measured pilot throughput or explicit conservative analytical estimates (with safety margin `>= 1.25x` on unmeasured ops). Zero blank cells, zero "TBD", zero unpriced phases.

```text
Formula per phase i:
  Cost_i = N_gpu_i * t_hr_i * r_live * (1 + m_safety_i) + F_storage_egress_i
  Subtotal = sum(Cost_i for i in {P0, P1, P2, P3, P4, P5, P7})
  Reserve_P6 >= 0.30 * Subtotal
  Grand_Total = Subtotal + Reserve_P6
  Check: Grand_Total <= $50.00  AND  (Grand_Total <= $25.00 OR justified <= $50.00)
```

| Phase | Workload Description | Hardware (`CPU` / `N x H100_SXM`) | Basis (`measured` / `FLOPs-bound` / `est`) | Safety Mult (`>=1.25x` if est) | Wall-Clock (hrs) | GPU-hrs | Est. Cost ($) | Audit Gate |
|---|---|---|---:|---:|---:|---:|---:|---|
| **P0** | Remote bootstrap: clone, pin env, CUDA/Triton/compiler check, `nvidia-smi`/ECC check, pre-existing ORX snapshot | `1 x H100_SXM` (or CPU stage first) | Explicit | `>= 1.25x` | `<= 0.25` | | | `HARD`: includes pre-run ORX snapshot & smoke check |
| **P1** | **Mandatory 5-minute pilot gate**: throughput (`steps/s`, `samples/s`, `shots/s`), peak VRAM, GPU util, extrapolated full cost vs `$38.46` subtotal | `1 x H100_SXM` | **Measured live** | `1.0x` (gate itself) | `0.083–0.17` | | | `HARD`: Go/No-Go abort before P2–P5 if extrapolated Grand Total `> $50.00` |
| **P2** | Dataset / DNS / Stim / benchmark instance generation + SHA-256 manifest (justify GPU vs cheaper CPU/local) | Specified | Explicit | `>= 1.25x` | | | | `HARD`: no paying H100 idle rates for single-core CPU generation |
| **P3** | Full **`>= 5`-seed** main training & eval (proposed method, real non-toy sizes/regimes) | Specified | Pilot-extrapolated | `>= 1.25x` | | | | `HARD`: `seeds >= 5`, full horizon, zero truncated toy runs |
| **P4** | **All real SOTA baselines** (matched compute/hyperparam parity, `>= 5` seeds each where stochastic) | Specified | Pilot-extrapolated | `>= 1.25x` | | | | `HARD`: every named baseline priced; no unbudgeted "maybe later" baseline |
| **P5** | Exhaustive ablations, hyperparameter/noise sensitivity & OOD sweeps (`>= 3` seeds minor, **`>= 5` seeds headline**) | Specified | Pilot-extrapolated | `>= 1.25x` | | | | `HARD`: every paper figure/table column maps to a priced run here |
| **P7** | Startup/billing rounding, periodic mid-run sync, final atomic SHA-256 sync & teardown buffer | Specified | Explicit | `>= 1.25x` | `<= 0.25` total | | | `HARD`: bounded idle overhead `<= 15 min` total |
| **Subtotal** | `P0 + P1 + P2 + P3 + P4 + P5 + P7` | — | — | — | | | | `HARD`: **`<= $38.46`** |
| **P6** | **Post-experiment Round 1 / Round 2 audit re-run contingency reserve** | Reserved | `>= 0.30 * Subtotal` | — | — | | | `HARD`: **`>= 30%` of Subtotal**, locked until audit trigger |
| **Aux** | Persistent disks, snapshots, egress, minimum-billing penalty (if any) | — | Live quote | — | — | — | | `HARD`: explicitly priced even if `$0.00` |
| **TOTAL** | **`Subtotal + P6 + Aux`** | — | — | — | | | | `HARD`: **`<= $50.00`** (Target **`$5–$25`**) |

**Mandatory Pilot Gate Extrapolation Rule (`P1`):**
Before launching `P2`–`P5`, `P1` runs for `5 minutes` on **real target problem size** (not a shrunk surrogate) and computes:
$$\text{Projected\_Grand\_Total} = 1.30 \times \left(\text{Cost}_{\text{spent}} + \sum_{k \in \{P2..P5,P7\}} \frac{\text{TotalWork}_k}{\text{MeasuredRate}_k} \times r_{\text{live}} \times N_{\text{gpu},k} \times 1.15\right) + F_{\text{aux}}$$
If `Projected_Grand_Total > $50.00`, the harness MUST **automatically halt** after `P1`, sync pilot logs, teardown, and return to redesign (no silent overrun into `P6`!).

### 1.4 Automated Spend Guards, Atomic Sync & Non-Interference Controls

| Control ID | Requirement | Severity | Pass Evidence Required in Design |
|---|---|---|---|
| `BUD-1` | **Pre-reserve warning** at `min($30.00, 0.85 * Subtotal)` AND **mandatory hard warning** at **`$35.00`** cumulative spend (70% of cap) | `HARD BLOCKER` | Exact watchdog script spec, alert sink, automatic freeze of non-critical sweeps at `$35.00` |
| `BUD-2` | **Graceful soft-stop / drain / atomic sync trigger** at `min($48.00, $50.00 - max(0.33 * burn_rate_hr, $1.50))` AND **unconditional hard kill** at **`$50.00`** | `HARD BLOCKER` | Independent external watchdog (NOT inside training loop), monotonic wall-clock timer cross-checked with ORX billing API, dead-man switch surviving SSH drop so billing lag never exceeds `$50.00` |
| `BUD-3` | **Per-job timeout & stall/NaN guard**: hard wall-clock cap per job; abort if GPU util `< 10%` for `> 10 min`, no checkpoint advance, or NaN/Inf loss | `HARD BLOCKER` | Exact timeout & monitor thresholds specified per phase; avoids silent runaway burn |
| `BUD-4` | **Periodic mid-run sync + pre-teardown atomic `SHA-256` artifact sync**: generate `manifest.sha256` over raw outputs, configs, logs, checkpoints, ELF binaries, git SHA, env snapshot; sync to temp path -> verify byte counts & full `SHA-256` on destination -> atomic rename; **verify local disk headroom** beforehand; periodic checkpoint sync every `15–30 min` | `HARD BLOCKER` | Exact command/script contract enforcing `SYNC_VERIFIED=OK` prior to normal teardown (emergency `$50` cap bounds sync retry to e.g. `120s` relying on periodic syncs) |
| `BUD-5` | **Explicit non-interference with pre-existing ORX instances**: read-only snapshot of ALL pre-existing instance IDs, names, tags, IPs, regions, and states at `P0`; unique `run_id` tag on every new instance; teardown filters STRICTLY by exact created `instance_id` AND `run_id` tag (never bulk/wildcard/image/GPU-type kill); pre-run dry-run intersection assertion (`created ∩ preexisting == ∅`); post-teardown diff proving pre-existing instances unchanged and zero orphan new instances | `HARD BLOCKER` | Concrete snapshot file path, tag scheme, exact teardown filter logic, and post-teardown reconciliation step |
| `BUD-6` | **Clean cost-rate source & reserve lock**: `r_live` timestamped from ORX API/CLI; `P6 >= 30%` cannot be consumed during `P0–P5` | `HARD BLOCKER` | Timestamped rate source + hard gate separating `P0–P5` cap (`<= $38.46`) from `P6` unlock |

---

## 2. Pillar B — Zero-Shortcut & Anti-Cheating Verification Gate

### 2.1 Real Problem Sizes, Regimes & Fair Baseline Parity

| Control ID | Check | Automatic `FAIL` / Red Flag | Severity |
|---|---|---|---|
| `VER-1` | **Non-toy problem scale**: problem dimensions, grid/graph/circuit/sequence sizes, horizons, and sample counts match domain-standard literature benchmarks | Tiny toy grids/circuits (`N` reduced orders of magnitude), single-instance eval, early-stopped horizons that hide late-time/asymptotic failure | `HARD BLOCKER` |
| `VER-2` | **Realistic noise / physics / stochasticity**: full physical/noise/measurement model enabled; no silently dropped terms, linearized surrogates presented as nonlinear systems, or noiseless-only claims | Zero-noise or unphysically small-noise headline results; simplified 1D surrogate claiming general 2D/3D physics; synthetic-only data when real/standard benchmark exists | `HARD BLOCKER` |
| `VER-3` | **Strict split & zero leakage**: explicit train/val/test separation (temporal, spatial, parameter-regime, instance, or graph-disjoint); normalization/scaler/PCA/feature stats fit on train only; hyperparams tuned on val only | Overlapping trajectories/seeds/graphs across splits; test-set early stopping or hyperparameter selection; fitting preprocessing on full dataset | `HARD BLOCKER` |
| `VER-4` | **Real SOTA baselines with matched parity**: upstream reference implementations (exact repo URL + commit SHA + cited paper config) run at **matched hardware, matched training/wall-clock or tuning budget, and `>= 5` seeds** where stochastic | Hand-coded weakened baseline; omitting strongest current SOTA; giving proposed method more tuning/epochs/precision advantage without disclosure; comparing GPU custom kernel vs eager Python loop | `HARD BLOCKER` |
| `VER-5` | **Shared symmetric evaluator & statistical rigor**: single shared evaluator module computes every metric identically across proposed + baselines; report mean, std, median, IQR or 95% bootstrap CI over `>= 5` seeds; **all** failed/diverged seeds stay in denominator and are reported | Different loss/metric codepaths per method; unit/normalization mismatch; cherry-picked best seed; dropping diverged runs silently; omitting uncertainty bars | `HARD BLOCKER` |
| `VER-6` | **OOD & failure-mode stress suite**: pre-registered OOD shifts (size extrapolation, noise escalation, parameter shift, boundary stress) explicitly designed to expose breakdown limits | Only in-distribution reporting; no negative/boundary test designed to falsify the method | `CONDITIONAL` (escalates to `HARD BLOCKER` if paper makes generalization/robustness claims) |

### 2.2 Deterministic Seed Logging & Provenance

| Control ID | Check | Required Specification | Severity |
|---|---|---|---|
| `SEED-1` | **Pre-registered immutable master seed list** | Exact `>= 5` seeds committed in config/repo **before** `P3` starts; zero post-hoc replacement | `HARD BLOCKER` |
| `SEED-2` | **Complete RNG stream seeding** | Explicit seeding of Python `random`, `numpy`, `torch`, `torch.cuda`, DataLoader workers, simulator/env/Stim/DNS generators; deterministic flags (`torch.use_deterministic_algorithms`, `cudnn.deterministic`, `cudnn.benchmark=False`) documented, or any unavoidable non-deterministic op explicitly disclosed with empirical variance bound | `HARD BLOCKER` |
| `SEED-3` | **Immutable per-run provenance record** | Every run writes sidecar JSON with: `git_sha`, `git_dirty_diff_sha256`, `config_sha256`, `dataset_sha256`, `split_sha256`, Python/CUDA/cuDNN/PyTorch/Triton/compiler versions, GPU model/UUID/driver/ECC/power-limit, UTC start/end, wall-clock sec, peak VRAM (`max_memory_allocated` & `max_memory_reserved`) & host `max_rss` | `HARD BLOCKER` |

### 2.3 Immutable Raw Artifacts -> Zero Hand-Typed Plots/Tables

| Control ID | Check | Verification Procedure | Severity |
|---|---|---|---|
| `RAW-1` | **Sealed raw output layout** | Every training/eval/ablation/baseline writes raw JSON/CSV/NPZ directly (per-seed, unaggregated, unrounded full precision) into write-once dir + `manifest.sha256` | `HARD BLOCKER` |
| `RAW-2` | **Direct raw ingestion by all plotting & table scripts** | Static audit + code grep confirming plotting/LaTeX-table scripts contain **zero hand-typed metric literals/arrays**, zero spreadsheet/notebook copy-paste, and read strictly from sealed raw paths | `HARD BLOCKER` |
| `RAW-3` | **Deterministic regeneration test** | Scripted rebuild (`figures` + `tables` + prose macro file e.g. `metrics.tex`) verifies `manifest.sha256` before reading, fails non-zero on missing/tampered file, and reproduces outputs cleanly from raw artifacts alone | `HARD BLOCKER` |
| `RAW-4` | **No hidden post-hoc smoothing / truncation** | Any smoothing, outlier clipping, or log-axis floor in plots is parameterized visibly in script and accompanied by unsmoothed raw points/bands or raw CSV reference | `HARD BLOCKER` |

### 2.4 Bare-Metal AVX-512 / Fused `sm_90` CUDA Kernel Parity & ELF Memory Audit

> **Applicability Rule:** If Architecture v2 proposes **any** custom C/C++/AVX-512 CPU kernel or fused Triton/CUDA `sm_90` kernel — OR makes any wall-clock speedup / memory-complexity / bare-metal claim — ALL `KRN-*` checks below are `HARD BLOCKER`. Only if the design makes zero custom-kernel / bare-metal claims may these be marked `N/A` with an explicit written attestation.

| Control ID | Check | Exact Threshold / Command Evidence | Severity |
|---|---|---|---|
| `KRN-1` | **Numerical parity vs reference PyTorch/FP64** | Max absolute error **`< 1e-5`** (AND relative error `<= 1e-5` where magnitude `>= 1`, using explicit FP32 reference; if mixed precision FP16/BF16/TF32 is claimed for training, accumulation/kernel-internal math parity against FP32 PyTorch **still `< 1e-5`** and separate BF16/FP16 tolerance explicitly justified). Test battery MUST cover: non-power-of-2 shapes, prime dimensions, unaligned strides/offsets, boundary elements, `batch=1` & max batch, zero/tiny/large magnitudes, randomized fuzz shapes/seeds, and non-injection of `NaN`/`Inf`. | `HARD BLOCKER` |
| `KRN-2` | **No silent fallback & target ISA verified** | Verify compiled CPU binary uses AVX-512 instructions when claimed (`objdump -d <bin> \| grep -E 'zmm|evex'` non-empty + explicit flag audit; runtime dispatch logged); verify GPU kernel compiles for Hopper `sm_90` / `sm_90a` (`cuobjdump --dump-elf-stats` / `ptxas -v` reporting register count, local memory spills **`= 0`** or explicitly justified, shared mem bytes, warp occupancy). Runtime assertion fails loudly if fallback path activates during benchmarks. | `HARD BLOCKER` |
| `KRN-3` | **Fair end-to-end & kernel benchmarking** | Compare custom kernel against **real optimized baselines** (`torch.compile(mode="max-autotune")`, cuBLAS/cuDNN/FlashAttention/optimized C++ `-O3` as applicable — never eager Python loops). Report **both** isolated kernel time (CUDA events, warmup excluded, device synced, `>= 100` timed reps, median/IQR) AND **end-to-end wall-clock** (including layout transposes, H2D/D2H, allocator overhead). | `HARD BLOCKER` |
| `KRN-4` | **ELF `size -A` / `objdump` / `nm` memory audit (zero hidden buffers/LUTs)** | Run `size -A <so/bin>`, `nm -S --size-sort <so/bin>`, `objdump -h <so/bin>` (and `cuobjdump --dump-resource-usage` + `.nv.constant*` / static device symbol dump for `.cubin`/`.so`). **Hard rules:** (a) **zero** hidden precomputed lookup tables, answer caches, or hardcoded data arrays; (b) every static `.data`/`.rodata`/`.bss`/`.nv.constant*` symbol **`> 64 KiB`** MUST be itemized and justified by exact formula (unexplained `> 64 KiB` = `FAIL`); (c) static footprint scales **`O(1)`** with problem size `N` (cannot bake instance-specific tables into the binary); (d) zero hidden startup-time heap allocation caching problem solutions (`max_rss` and `cuda.max_memory_allocated` audited against theoretical `O(...)` footprint). | `HARD BLOCKER` |
| `KRN-5` | **Sanitizer / memory-safety check** | CPU kernels run under `-fsanitize=address,undefined` on test suite (zero UB/OOB/alignment faults); GPU kernels run under `compute-sanitizer --tool memcheck` and `--tool racecheck` (zero out-of-bounds, uninitialized shared mem, or race errors) before `P3` launch. | `HARD BLOCKER` |

---

## 3. Pillar C — Exact Triple-Kernel Lean 4 Coverage & Overnight Feasibility Gate

Audit targets: `src/lean_theorem_spec.md`, pinned `lean-toolchain`, `lake-manifest.json`, Mathlib commit SHA, and kernel-verification scripts.

### 3.1 1-to-1 Coverage & Statement Fidelity

| Control ID | Check | Automatic `FAIL` / Red Flag | Severity |
|---|---|---|---|
| `LN-1` | **Complete core-invariant & breakthrough mapping** | Build an explicit table mapping **every** core Architecture v2 invariant (structural, conservation, contraction/stability, error/approximation bound, complexity/memory bound, termination/soundness) AND **every** domain-specific breakthrough theorem claimed in prose to a named Lean 4 module, namespace, and theorem signature. Any headline math claim lacking a Lean theorem (or downgraded silently) = `FAIL`. | `HARD BLOCKER` |
| `LN-2` | **English <-> Lean semantic fidelity** | Lean statement proves a strictly weaker special case (e.g., `dim = 1`, fixed constant, linear-only, `∀ ε, ∃ δ` instead of claimed explicit rate, asymptotic instead of finite-sample) while prose claims the stronger general theorem. | `HARD BLOCKER` |
| `LN-3` | **TCB bridge explicitly disclosed** | Continuous/exact math theorems over `ℝ`/`ℂ`/exact tensors vs discrete FP32/BF16 GPU code: every gap (rounding error, finite sampling, discretization, hardware arithmetic, unverified library code) MUST be listed in an explicit Trusted Computing Base table rather than implied proved. | `HARD BLOCKER` |

### 3.2 Concreteness, Non-Vacuity & Anti-Trivialization

| Control ID | Check | Required Evidence | Severity |
|---|---|---|---|
| `LN-4` | **Non-vacuity witnesses** | Every theorem with compound hypotheses `h₁ ... hₖ` MUST specify an accompanying **concrete witness lemma** (`example : ∃ x, P x` or explicit instantiation at realistic algorithm parameters) proving hypotheses are jointly satisfiable and non-contradictory. | `HARD BLOCKER` |
| `LN-5` | **Anti-trivialization & canonical Mathlib definitions** | Reject `True`, `0 = 0`, `rfl` tautologies over rigged definitions, conclusion copied into hypothesis, or ad-hoc disconnected stub types bypassing standard Mathlib objects (`Matrix`, `MeasureTheory`, `Filter`, `NormedSpace`, `ZMod`, etc.). Check boundary cases (`n = 0`, zero vector, degenerate spectrum, edge indices) are handled honestly. | `HARD BLOCKER` |
| `LN-6` | **Zero uninterpreted axioms / escapes** | Spec forbids custom `axiom`, `opaque`/`constant` hiding claimed behavior, `unsafe`, `partial` inside theorem statements/proofs, `implemented_by` / `extern` tainting proof definitions, `sorry`, `admit`, and `native_decide`. | `HARD BLOCKER` |

### 3.3 Axiom Hygiene & Triple-Kernel Independent Verification Plan

| Control ID | Check | Exact Verification Requirement | Severity |
|---|---|---|---|
| `LN-7` | **Standard axioms only** | Automated Lean verification driver invokes `#print axioms <thm>` on **every** listed theorem (and fails CI if any axiom outside **`{propext, Classical.choice, Quot.sound}`** appears). Specifically blocks `sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler` (`native_decide`), and any user-defined `axiom`. | `HARD BLOCKER` |
| `LN-8` | **Triple-kernel independent replay** | Exact tool versions and invocation commands pinned for **all 3** kernels on clean exported artifacts (zero cached build trust):<br>1. **Official `lean` kernel** (`lake build` + fresh `#print axioms` driver)<br>2. **`nanoda`** (independent Rust Lean 4 kernel over exported environment — verify export-format & `lean-toolchain` compatibility!)<br>3. **`lean4lean`** (independent Lean-based kernel) **and/or `lean4checker`** (fresh C++ `.olean` replay kernel).<br>*Preference rule:* `lean` + `nanoda` + `lean4lean` gives maximum implementation diversity; if `lean4lean` lacks compatibility for the pinned toolchain, substituting `lean4checker` requires explicit version-incompatibility evidence — **silently dropping the 3rd checker is `FAIL`.** | `HARD BLOCKER` |
| `LN-9` | **Statement-hash / anti-weakening lock & zero-skip assertion** | Checkers MUST exit `0`, report **`0` skipped declarations**, confirm every target theorem name exists in the verified environment export, and compare a canonical hash/diff of each theorem's **type signature** against the frozen `src/lean_theorem_spec.md` signatures so proofs cannot silently weaken statements. | `HARD BLOCKER` |
| `LN-10` | **Reproducible pinned toolchain** | `lean-toolchain`, `lakefile.{toml,lean}`, `lake-manifest.json`, Mathlib commit SHA, and exact versions/commits of `nanoda` + `lean4checker`/`lean4lean` pinned in repo. | `HARD BLOCKER` |

### 3.4 Overnight Feasibility & Critical-Path Decoupling

| Control ID | Check | Criterion | Severity |
|---|---|---|---|
| `LN-11` | **Realistic proof-effort sizing** | Every theorem in `src/lean_theorem_spec.md` includes: (a) existing Mathlib lemmas cited vs greenfield infra needed, (b) estimated LOC, (c) wall-clock / agent-hour estimate, (d) risk tier (`Low` / `Medium` / `High` / `Speculative`). Total critical-chain Lean effort fits cleanly inside the overnight window (including Mathlib cache download, build, and triple-kernel replay runtime + RAM budget!). | `HARD BLOCKER` |
| `LN-12` | **Parallel decoupling & mandatory/stretch partition** | Lean formalization runs on CPU **in parallel** with H100 experiments (does NOT stall GPU wait-time unless an unproved algebraic identity is needed to write the code itself — if so, flag immediately as a `HARD BLOCKER`!). Clear partition between **Core Overnight Mandatory** theorems (realistic, low/medium risk) and **Stretch** theorems, with explicit rule that **no headline paper claim may rely on an unproven Stretch theorem** (prose downgrades cleanly or stays `NO-GO`). | `HARD BLOCKER` |
| `LN-13` | **Replay runtime & memory headroom** | Estimated wall-clock and peak RAM for full `lake build` + `lean4export` + `nanoda` + `lean4lean`/`lean4checker` replay verified to fit local/CPU host limits within overnight window (hard timeout defined; no OOM-loop surprise at hour 9). | `CONDITIONAL` (escalates to `HARD BLOCKER` if large Mathlib transitive imports lack cached oleans or host RAM `< 16 GB`) |

---

## 4. Pillar D — Overnight End-to-End Critical Path & Crisp Deliverable Spec Gate

### 4.1 End-to-End Overnight Pipeline & Critical Path Audit

The design MUST present a concrete stage-by-stage DAG with **Owner, Start Dependency, Parallel Tracks, Wall-Clock Estimate, Hard Timeout, Entry Gate, Exit Gate, and Artifact Contract**. Total critical-path duration MUST fit within the stated overnight window (`T_window`) with **`>= 20%` schedule slack** (e.g., if `T_window = 10 hrs`, critical path `<= 8.0 hrs` + `>= 2.0 hrs` slack).

| Stage | Pipeline Step | Runs In Parallel With | Mandatory Entry Gate | Mandatory Exit Gate |
|---|---|---|---|---|
| **S1** | Implementation + unit tests + kernel parity (`< 1e-5`) + sanitizers + ELF audit + `src/lean_theorem_spec.md` freeze | Lean scaffold setup | Round 2 Design `GO` | Parity PASS, ELF clean, zero sanitizer errors, frozen seed list & spec |
| **S2** | Remote H100 bootstrap + pre-existing ORX snapshot + **5-min pilot gate (`P1`)** | Lean Core proofs (CPU) | `S1` green + `r_live` recorded + watchdog armed | Pilot extrapolation Grand Total **`<= $50.00`** + zero ORX ID overlap |
| **S3** | Full H100 runs (`P2` data/DNS/Stim + `P3 >= 5`-seed main + `P4` SOTA baselines + `P5` ablations/OOD) + periodic mid-run sync | Lean Core proofs + triple-kernel test harness (CPU) | `S2` pilot `GO` | All raw JSON/CSV/NPZ written + `manifest.sha256` sealed |
| **S4** | **2-round post-experiment audit** + contingency re-runs (funded strictly by `P6 >= 30%` reserve) | Figure/schematic template drafting | `S3` sealed artifacts synced | R1 & R2 experiment audits PASS; any delta re-runs sealed |
| **S5** | Final atomic `SHA-256` sync + verified teardown + **ORX non-interference reconciliation diff** | Draft paper prose (no hardcoded numbers!) | `S4` PASS (or `$48` soft-stop / `$50` hard kill) | Destination hashes match remote; zero orphan GPUs; pre-existing instances intact |
| **S6** | Crisp publication figures & architectural schematics (raw-ingested only) + **Lean triple-kernel replay & axiom log freeze** | Paper LaTeX assembly | `S5` sealed raw dir | All figs regenerated cleanly from raw + visually inspected; `lean`+`nanoda`+`lean4lean`/`lean4checker` exit `0` |
| **S7** | **arXiv-ready LaTeX paper** + **2-round paper/repo audit** + clean artifact release package | None (final convergence) | `S6` figs + Lean logs + LaTeX macros frozen | R1 & R2 paper/repo audits PASS; PDF compiles cleanly; zero prose/table/raw mismatches |

**Timeline & Bottleneck Audit Checks:**

| Control ID | Check | Severity |
|---|---|---|
| `OVR-1` | **Realistic wall-clock & `>= 20%` slack**: every stage sum along the longest DAG path fits `<= 0.80 * T_window` (explicit human/agent turnaround accounted for in S4 two-round experiment audit and S7 two-round paper/repo audit — never assumed zero-minute!). | `HARD BLOCKER` |
| `OVR-2` | **No hidden serialization or GPU-blocking dependency**: CPU tasks (Lean proofs, data prep if CPU-only, paper drafting, schematic layout) do NOT idle a live H100. H100 is spun down promptly if S4 audit delay exceeds e.g. `15 min` (checkpointed + synced) instead of burning idle dollars waiting for review! | `HARD BLOCKER` |
| `OVR-3` | **Explicit crisp fallback / scope-cut policy**: pre-defined priority ordering (Tier 1 headline + SOTA baselines + core Lean mandatory -> Tier 2 ablations/OOD -> Tier 3 stretch Lean/extras) so if a stage hits hard timeout, the deliverable degrades cleanly without missing overnight delivery or violating integrity. | `CONDITIONAL` (escalates to `HARD BLOCKER` if `T_window` slack `< 25%`) |
| `OVR-4` | **No human-in-the-loop stall overnight**: zero steps assume interactive user login, manual GUI clicks, or manual CAPTCHA/credential entry overnight; all tokens/env/ORX credentials pre-verified non-interactively before S1 launch. | `HARD BLOCKER` |

### 4.2 Crisp Deliverable Specification Checklist

| Control ID | Required Final Deliverable | Quality Bar | Severity |
|---|---|---|---|
| `DEL-1` | **Sealed Raw Artifact Bundle** | Per-seed JSON/CSV/NPZ + configs + logs + git/env provenance + `manifest.sha256` (locally verified post-sync) | `HARD BLOCKER` |
| `DEL-2` | **Reproducible Code & Kernel Package** | Clean runnable scripts for data, train, eval, baselines, ablations, plotting/tables; parity test + ELF `size -A`/`objdump` reports if custom kernels | `HARD BLOCKER` |
| `DEL-3` | **Triple-Kernel Lean 4 Verification Package** | Pinned repo + proofs + `#print axioms` logs (only `{propext, Classical.choice, Quot.sound}`) + full `lean` / `nanoda` / `lean4lean` (or justified `lean4checker`) exit-`0` logs + signature-hash check | `HARD BLOCKER` |
| `DEL-4` | **Crisp Publication Figures & Architectural Schematics** | Vector PDF/SVG (+ raster PNG preview `>= 300 DPI`), legible fonts at print column width, colorblind-safe palette, error bars (`>= 5` seeds) with explicit metric/unit/legend labels, zero overlaps/clipping, **100% raw-ingested**, visual inspection PASS | `HARD BLOCKER` |
| `DEL-5` | **arXiv-Ready LaTeX Paper + Compiled PDF** | Complete bibliography, zero undefined refs/citations (`??`), zero broken floats/overflow hboxes of consequence, LaTeX number macros synced from raw CSV/JSON, reproducible appendix + honest limitations/TCB section | `HARD BLOCKER` |
| `DEL-6` | **ORX Cost Ledger & Teardown Proof** | Final settled invoice/meter `<= $50.00` (target `$5–$25`), `P0–P7` actual vs projected table, pre-run vs post-teardown ORX instance diff proving zero orphans and zero interference | `HARD BLOCKER` |
| `DEL-7` | **2-Round Audit Sign-Off Trail** | Experiment audit (R1+R2) + paper/repo audit (R1+R2) findings, fixes, re-run hashes, final `PASS` records | `HARD BLOCKER` |

---

## 5. Unambiguous Binary `GO / NO-GO` Decision Matrix & Round 2 Scorecard

### 5.1 Gate Rule (Zero Ambiguity)

1. Every row below receives strictly **`PASS`**, **`FAIL`**, or **`N/A`** (only where expressly allowed with written justification, e.g. `KRN-*` when zero custom kernels/bare-metal claims exist).
2. **`GO`** iff **100% of `HARD BLOCKER` rows = `PASS` (or justified `N/A`)** AND every `CONDITIONAL` row is either `PASS` or has a named owner, non-blocking fallback, and deadline recorded before launch.
3. **`NO-GO`** if **even ONE `HARD BLOCKER` row = `FAIL` or `MISSING`**. H100 launch and spending are **strictly blocked** until patched and re-audited by Round 2.

### 5.2 Round 2 Gate Execution Scorecard (Template)

> Populated ONLY during Round 2 audit after Round 1 patches land.

| Gate ID | Pillar | Control Summary | Severity | Status (`PASS`/`FAIL`/`N/A`) | Exact Evidence / Line Ref | Remediation Required (if `FAIL`) |
|---|---|---|---|---|---|---|
| `BUD-1` | A | Pre-reserve warn + `$35` hard warning wired | `HARD BLOCKER` | _pending_ | | |
| `BUD-2` | A | Soft-stop sync trigger + `$50` external hard kill | `HARD BLOCKER` | _pending_ | | |
| `BUD-3` | A | Per-job timeouts + idle/NaN stall guards | `HARD BLOCKER` | _pending_ | | |
| `BUD-4` | A | Mid-run + atomic `SHA-256` pre-teardown sync | `HARD BLOCKER` | _pending_ | | |
| `BUD-5` | A | Pre-existing ORX snapshot + strict ID/tag teardown + diff | `HARD BLOCKER` | _pending_ | | |
| `BUD-6` | A | Timestamped live `r_live`, `Subtotal <= $38.46`, `P6 >= 30%`, `Total <= $50` (Target `$5–$25`) | `HARD BLOCKER` | _pending_ | | |
| `VER-1` | B | Real non-toy problem sizes & horizons | `HARD BLOCKER` | _pending_ | | |
| `VER-2` | B | Realistic noise/physics regime (no fake simplification) | `HARD BLOCKER` | _pending_ | | |
| `VER-3` | B | Strict split & zero leakage | `HARD BLOCKER` | _pending_ | | |
| `VER-4` | B | Real SOTA baselines, upstream pins, matched parity, `>= 5` seeds | `HARD BLOCKER` | _pending_ | | |
| `VER-5` | B | Shared symmetric evaluator, full CIs/error bars, all seeds kept | `HARD BLOCKER` | _pending_ | | |
| `VER-6` | B | OOD / failure-mode stress suite | `CONDITIONAL`* | _pending_ | | |
| `SEED-1` | B | Pre-registered immutable `>= 5` master seed list | `HARD BLOCKER` | _pending_ | | |
| `SEED-2` | B | Full RNG seeding & determinism disclosure | `HARD BLOCKER` | _pending_ | | |
| `SEED-3` | B | Full per-run provenance JSON sidecar | `HARD BLOCKER` | _pending_ | | |
| `RAW-1` | B | Write-once raw JSON/CSV/NPZ + `manifest.sha256` | `HARD BLOCKER` | _pending_ | | |
| `RAW-2` | B | Zero hand-typed metrics in plots/tables | `HARD BLOCKER` | _pending_ | | |
| `RAW-3` | B | Reproducible raw-to-fig/table/macro rebuild check | `HARD BLOCKER` | _pending_ | | |
| `RAW-4` | B | No hidden smoothing / truncation | `HARD BLOCKER` | _pending_ | | |
| `KRN-1` | B | `< 1e-5` kernel parity vs PyTorch + fuzz/edge suite | `HARD BLOCKER`† | _pending_ | | |
| `KRN-2` | B | No silent fallback; AVX-512 / `sm_90` ISA & spills verified | `HARD BLOCKER`† | _pending_ | | |
| `KRN-3` | B | Fair kernel + end-to-end vs optimized baselines | `HARD BLOCKER`† | _pending_ | | |
| `KRN-4` | B | ELF `size -A`/`objdump`/`nm` memory audit (zero hidden LUTs/buffers, `>64 KiB` itemized) | `HARD BLOCKER`† | _pending_ | | |
| `KRN-5` | B | ASan/UBSan + `compute-sanitizer` memcheck/racecheck | `HARD BLOCKER`† | _pending_ | | |
| `LN-1` | C | 1-to-1 coverage of core invariants + breakthrough theorems | `HARD BLOCKER` | _pending_ | | |
| `LN-2` | C | English <-> Lean statement semantic fidelity | `HARD BLOCKER` | _pending_ | | |
| `LN-3` | C | Explicit TCB bridge assumptions (exact vs FP32/code) | `HARD BLOCKER` | _pending_ | | |
| `LN-4` | C | Concrete non-vacuity witnesses for hypothesis bundles | `HARD BLOCKER` | _pending_ | | |
| `LN-5` | C | Anti-trivialization & canonical Mathlib definitions | `HARD BLOCKER` | _pending_ | | |
| `LN-6` | C | Zero custom `axiom`/`opaque`/`unsafe`/`partial`/`sorry`/`native_decide` | `HARD BLOCKER` | _pending_ | | |
| `LN-7` | C | `#print axioms` subset of `{propext, Classical.choice, Quot.sound}` | `HARD BLOCKER` | _pending_ | | |
| `LN-8` | C | Triple-kernel replay (`lean` + `nanoda` + `lean4lean`/`lean4checker`) | `HARD BLOCKER` | _pending_ | | |
| `LN-9` | C | Exit `0`, `0` skipped, signature-hash anti-weakening lock | `HARD BLOCKER` | _pending_ | | |
| `LN-10` | C | Pinned `lean-toolchain`, Mathlib SHA & checker versions | `HARD BLOCKER` | _pending_ | | |
| `LN-11` | C | Realistic proof-effort sizing inside overnight window | `HARD BLOCKER` | _pending_ | | |
| `LN-12` | C | CPU parallel decoupling + Mandatory/Stretch split | `HARD BLOCKER` | _pending_ | | |
| `LN-13` | C | Replay runtime & RAM headroom | `CONDITIONAL`* | _pending_ | | |
| `OVR-1` | D | End-to-end DAG critical path `<= 0.80 * T_window` (incl. 2-round audits) | `HARD BLOCKER` | _pending_ | | |
| `OVR-2` | D | No idle GPU stalls waiting on CPU/review steps | `HARD BLOCKER` | _pending_ | | |
| `OVR-3` | D | Pre-defined Tier 1/2/3 scope-cut fallback policy | `CONDITIONAL`* | _pending_ | | |
| `OVR-4` | D | Zero overnight interactive/manual/CAPTCHA blockers | `HARD BLOCKER` | _pending_ | | |
| `DEL-1..7` | D | All 7 crisp deliverables specified with acceptance bars | `HARD BLOCKER` | _pending_ | | |

_\* Escalates to `HARD BLOCKER` under the condition noted in its section._  
_† `N/A` permitted only with signed attestation that zero custom kernels / bare-metal / speedup claims are made._

### 5.3 Final Verdict Header Format (For Round 2 Output)

```text
ROUND 2 VERDICT: [GO | NO-GO]
Hard Blockers Passed: X / Y   (Failed: Z, Missing: W, Justified N/A: V)
Projected Grand Total (incl. >=30% P6 reserve): $XX.XX  [Target $5-$25 | Cap $50.00]
Verified Live H100_SXM Rate: $X.XX/GPU-hr (timestamped source: <ref>)
Pre-existing ORX Snapshot Safe: [YES | NO]
Lean Mandatory Theorems Mapped & Triple-Kernel Ready: X / Y
Overnight Critical Path: X.X hrs / T_window Y.Y hrs (Slack: ZZ%)
Blocking Items (must be empty for GO): <list or NONE>
```
