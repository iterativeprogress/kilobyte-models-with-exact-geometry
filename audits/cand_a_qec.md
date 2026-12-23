# Candidate A — Fault-Tolerant Quantum Error Correction (QEC) Audit

**Analyst:** `ci-qec` (`gemini-helium-xhigh`)  
**Date:** 2026-12-22  
**Target Under Review:** Zero-LayerNorm Metriplectic Clifford / Geometric-Algebra Looped Operator (+ Principal-Axis X-Ray Compiler + Register-Resident AVX-512 / Fused `sm_90` CUDA + Triple-Kernel Lean 4 Certification) for real-time decoding of **Rotated Surface Codes** ($d = 3, 5, 7, 9, 11$) and **IBM Bivariate Bicycle (BB) qLDPC Codes** (`[[72,12,6]]`, `[[144,12,12]]` Gross code) under circuit-level noise (`Stim`).  
**Compute Budget Cap:** Overnight ORX H100, **hard cap $\le \$50$** (target $5–$20).  
**Architectural Scope Note:** Evaluated against *both* the original register-resident `< 1 µs` AVX-512 brief *and* the updated v2 directive (board #159, lifting the `548 B` cap to `4 KB–2 MB` with richer Clifford grades, GENERIC brackets, and sparse-routing hybrids).

---

## Executive Verdict

- **Overall Verdict:** **`CONDITIONAL` — Score: `5.5 / 10`**
  - **Rotated Surface Codes ($d=3..11$):** **`NO-GO` (`2.5 / 10`)**. Both matching (`PyMatching v2` `< 1 µs/round` at $d=17$ on 1 CPU core; `Helios` FPGA `23.7 ns/round` at $d=17$; `Beyond Blossom` `< 0.59 µs/round` at $d=13,15,17$) *and* neural real-time decoding (`AlphaQubit 2 / AQ2-RT`, Dec 2025, `< 1 µs/cycle` up to $d=11$ on TPU v6e) have already closed the exact accuracy × latency window we wanted to exploit.
  - **CPU Batch-1 `< 1 µs` Full-Clifford AVX-512 on `[[144,12,12]]`:** **`NO-GO` (`3.0 / 10`)**. Mathematically infeasible on 1 CPU core (see §3 exact FLOPs, bytes, and `zmm` register math — full `Cl+(3,0)` multivector flow over 12-round circuit-level DEM needs `~10–25 MFLOPs/shot`, vs `~0.1 MFLOP` peak budget per µs on 1 core). Sub-KB linear Principal-Axis compilation fails catastrophically on $\mathbb{F}_2$ parity constraints.
  - **IBM BB qLDPC (`[[72,12,6]]`, `[[144,12,12]]`) on Fused `sm_90` CUDA (Unleashed v2, Joint X/Y/Z Depolarizing):** **`CONDITIONAL` (`6.0 / 10`)**. Genuine math hook exists ($\mathbb{H} \cong \mathrm{Cl}^+_{3,0}$ Pauli quaternion algebra + spin-glass Ising frustration + Lie–Poisson gyroscopic precession to break 4-cycle trapping sets, mirroring IBM `Relay-BP`), Lean 4 proof depth is outstanding (`8.5 / 10`), and H100 compute cost is cheap (`$8–$20`). **However, the 2025–2026 SOTA bar moved violently upward:** IBM's `Relay-BP` (`arXiv:2506.01779`, `arXiv:2510.21600`) already hits **`24 ns/iter` and `< 1 µs/cycle` avg on FPGA** with `10×` lower LER than `BP+OSD-CS10`, and **Sodhani & Parhi (`arXiv:2611.34481`, Nov 2026)** already hit **`1 µs/round` throughput on a single RTX 5090 GPU** (`63–144 µs` median commit, `7.58e-6` failures/round at $p=0.002$). Overnight risk of failing to beat *joint X/Y/Z `Relay-BP`* **and** proving the Clifford lift beats a plain scalar/2D oscillator ablation is **7.5 / 10**.

---

## 1. Verified 2025–2026 Published SOTA Benchmarks

> Every citation below distinguishes exact numbers reported in papers/repositories from inferred unit conversions or benchmark caveats. Unverified exact table entries (e.g., per-distance `PyMatching v2` exact microsecond decimals not printed in the retrieved abstract/text) are flagged rather than extrapolated.

### 1.1 Rotated Surface Codes ($d = 3, 5, 7, 9, 11+$) — Circuit-Level Noise / SI1000

| Decoder | Venue / Citation | Noise Model & Distances | Accuracy / LER / Threshold | Latency / Round | Hardware |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`PyMatching v2` (Sparse Blossom)** | Higgott & Gidney, *Quantum* 9, 1600 (2025), [`arXiv:2303.15933`](https://arxiv.org/abs/2303.15933) | Circuit-level depolarizing ($p=0.1\%$, $d=5$–$17$) | $p_{\text{th}} \approx 0.9\%\text{–}1.1\%$ (standard MWPM); `100×–1000×` faster than v0.7/NetworkX | **`< 1 µs/round` at $d=17$** (X & Z bases combined); scales roughly linearly for $d=3$–$11$ (deep sub-µs) | 1 CPU core (Apple M1 Max) |
| **`Beyond Blossom` (Streaming MWPM)** | Reported late 2026 (exact fusion + sliding window; arXiv ID not retrieved in search) | Surface code $d=13, 15, 17$ at $p=0.1\%$ | Exact MWPM matching accuracy | **`< 0.590 µs/round`** avg | 1 CPU core |
| **`Fusion Blossom` (Parallel MWPM)** | Wu & Zhong (2023; repo `wuyuepku/fusion-blossom`) | Surface code up to $d=21\text{–}33$ | Exact MWPM | `1M rounds/s` batch up to $d=33$; **`~0.7 ms`** streaming latency at $d=21$ | 64-core CPU |
| **`Micro Blossom`** | 2025 HW-accelerated exact MWPM (arXiv ID not retrieved in search) | Surface code $d=13$ | Exact MWPM | **`0.8 µs`** avg ($d=13$) | SW + $\mathcal{O}(d^3)$ parallel HW |
| **`Helios` (Distributed Union-Find)** | *IEEE Trans. Quantum Eng.* (2024) | $d=17$ circuit-level; $d=21$ phenom ($0.1\%$); $d=51$ | UF accuracy (slightly below MWPM) | **`23.7 ns/round`** ($d=17$ circuit); **`11.5 ns/round`** ($d=21$ phenom); `544 ns` ($d=51$) | FPGA |
| **`Local Clustering Decoder (LCD)`** | Ziad et al. (Riverlane), [`arXiv:2411.10343`](https://arxiv.org/abs/2411.10343) | Surface code + heralded leakage ($d=17$–$33$) | Leakage adaptivity halves required distance ($d=33 \to 17$, **75% fewer qubits**) | **`< 1 µs/round`** (`< 10%` of Xilinx FPGA at $d=17$) | FPGA (Xilinx) |
| **`AlphaQubit`** | Bausch et al., *Nature* **635**, 834–840 (2024) | Sycamore exp ($d=3, 5$); pretrained on `SI1000`, sim up to $d=11$ | **30% fewer** logical errors than correlated matching; **6% fewer** than tensor network | **Too slow for real-time** (recurrent transformer Bottleneck; for context, Google's earlier buffered real-time $d=5$ demo logged `~63 µs` end-to-end) | TPU/GPU (offline) |
| **`AlphaQubit 2` (`AQ2-RT`)** | Google DeepMind & Quantum AI, [`arXiv:2512.07737`](https://arxiv.org/abs/2512.07737) (Dec 2025) | Surface code up to **$d=11$**; Color code up to **$d=9$**; `SI1000` (incl. `0.15%` benchmark) | Near-optimal LER; **exceeds leading real-time decoders** on $d=11$ surface code; first RT color code at $d=9$ | **`< 1 µs/cycle`** (`AQ2-RT` compact variant) | Commercial accelerator (Google Trillium TPU v6e) |
| **`Sparse Mamba Decoder (SMD)`** | Sayedsalehi et al. (UC Irvine), [`arXiv:2605.17156`](https://arxiv.org/abs/2605.17156) (May 2026) | `SI1000`, $d=3$–$9$, $\mathcal{O}(k)$ defect-centric SSM | Up to **49% lower LER than MWPM** on `SI1000` ($d \le 5$) | **`24–57 µs`** per shot (nearly flat across $d=3$–$9$) | Commodity NVIDIA GPU |
| **`Astra` (GNN Message Passing)** | Maan & Paler, [`arXiv:2408.07038`](https://arxiv.org/abs/2408.07038) | Surface codes trained up to $d=11$, extrapolated to **$d=25$**; BB codes up to $d=34$ | Higher threshold & lower LER than `BP+OSD` *without* post-processing | Dramatically reduces OSD calls when used as `Astra+OSD` | GPU |

**Note on `d=3, 5, 7, 9, 11` exact per-round `PyMatching v2` numbers:** In [`arXiv:2303.15933`](https://arxiv.org/abs/2303.15933), the paper plots per-round timing curves (Fig. 10) on log-log axes rather than pasting a raw CSV table in the abstract/text, with the headline result `< 1 µs/round` at $d=17$ ($p=0.1\%$ circuit-level depolarizing, single Apple M1 Max core). Exact numbers for $d=3,5,7,9,11$ are reproducible directly in seconds from `stim` + `sinter` + `pymatching` (`benchmarks/surface_codes/`). Notice we do **not** fabricate exact decimal numbers from Fig. 10.

**Takeaway on Surface Codes:** The surface-code space is **completely saturated** on both axes. A neural decoder beating `PyMatching v2` in LER *and* hitting `< 1 µs/cycle` up to $d=11$ on commercial accelerators **already exists** (`AlphaQubit 2 / AQ2-RT`, Dec 2025). An overnight `$50` H100 run cannot produce a credible SOTA breakthrough here.

---

### 1.2 IBM Bivariate Bicycle (BB) qLDPC Codes (`[[72,12,6]]`, `[[144,12,12]]` Gross Code) — Circuit-Level Noise

| Decoder | Venue / Citation | Code(s) & Noise ($p$) | Logical Error Rate ($p_L$) / Accuracy | Latency (Software vs HW) | Hardware |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`BP+OSD` (Baseline)** | Bravyi et al., *Nature* **627**, 778–782 (2024), [`arXiv:2308.07915`](https://arxiv.org/abs/2308.07915); Roffe `ldpc` | `[[144,12,12]]` ($d_{\text{circ}} \le 10$, $p_0 \approx 0.0065$); `[[72,12,6]]` | `[[144,12,12]]`: **`2 × 10⁻⁷`** at $p=0.001$ (Table 1, per cycle); `[[72,12,6]]`: **`0.0048`** at $p=0.001$* (`7 × 10⁻⁵` at $10^{-4}$) | **`~3.6 ms/round` CPU** inferred from AC's 27× speedup at `135 µs/round` ($p=0.003$); ~`43 ms` per 12-round shot; $\mathcal{O}(n^3)$ worst-case OSD tail | CPU (`ldpc` C++/Py) |
| **`Relay-BP` (`Relay-BP-S` / `0`)** | Müller et al. (IBM Quantum), [`arXiv:2506.01779`](https://arxiv.org/abs/2506.01779) (Jun 2025) | `[[144,12,12]]` & BB family; circuit-level noise | **~`10×` accuracy gain over `BP+OSD-CS10`**; open-source `trmue/relay` example (`[[144,12,12]]`, $p=0.003$, 12 rds, 10k shots): **13/10,000 = `1.3 × 10⁻³` shot LER** | Lightweight message passing (no Gaussian elimination); hardware-friendly parallelizable | CPU / ASIC-ready |
| **`Relay-BP` FPGA** | Maurer et al. (IBM Quantum), [`arXiv:2510.21600`](https://arxiv.org/abs/2510.21600) (Oct 2025) | `[[144,12,12]]` Gross code, `12+1` cycles, $p \le 0.003$ | Matches float32 LER using **4-bit quantized** arithmetic (split X/Z) | **`24 ns` per BP iteration**; **`< 1 µs/cycle` avg** (meets superconducting RT budget!) | AMD/Xilinx **VU19P** FPGA |
| **Parallel-Window GPU BB (`Relay-BP` + Min-Sum)** | Sodhani & Parhi (U. Minnesota), [`arXiv:2611.34481`](https://arxiv.org/abs/2611.34481) (Nov 2026) | BB codes up to `[[144,12,12]]`, circuit-level noise ($p=0.002$) | `[[144,12,12]]` at $p=0.002$: **`7.58 × 10⁻⁶` failures/round** (36% lower than `BP-SF`; boundary checks cut failures up to 65%) | Keeps pace with **`1 µs/round`** syndrome rate; median commit delay **`63–144 µs`**; **`120×` throughput** vs sequential sliding window | **1× NVIDIA RTX 5090** |
| **`Ambiguity Clustering (AC)`** | Wolanski & Barber (Riverlane), [`arXiv:2406.14527`](https://arxiv.org/abs/2406.14527) | `[[144,12,12]]`, $p=0.003$ circuit-level depolarizing | Matches `BP+OSD` accuracy | **`135 µs/round`** (up to **`27×` faster** than `BP+OSD` at $p=0.003$) | Apple M2 CPU |
| **`BP+LSD`** | Hillmann et al., *Nature Comm.* (2025), [`arXiv:2406.18655`](https://arxiv.org/abs/2406.18655) | `[[144,12,12]]` & qLDPC family | Matches `BP+OSD` LER | Parallel on-the-fly elimination: **$\mathcal{O}(n \alpha(n))$** parallel complexity (sub-µs target on HW) | CPU proto / HW-amenable |
| **`BP+OTF` (`BP+BP+OTF`)** | deMarti iOlius et al., *npj Quantum Info*, [`arXiv:2409.01440`](https://arxiv.org/abs/2409.01440) | `[[72,12,6]]`, `[[108,8,10]]`, `[[144,12,12]]` | Competitive (within ~1 order of magnitude of `BP+OSD`) | Almost-linear **$\mathcal{O}(n \log n)$** across all stages via Kruskal tree reduction | CPU |
| **`BP+GDG` (Sliding Window)** | Gong, Cammerer, Renes, [`arXiv:2403.18901`](https://arxiv.org/abs/2403.18901) | `[[144,12,12]]`, 3-cycle window | Matches `BP+OSD-CS10` | **`3 ms` worst-case per window** | Multi-threaded CPU |
| **`Tesseract` ($A^*$ MLE Search)** | Aghababaie Beni, Higgott, Shutty (Google), [`arXiv:2503.10988`](https://arxiv.org/abs/2503.10988) | `[[144,12,12]]` vs surface codes | Near-MLE: `[[144,12,12]]` is **`14×–19×` more space-efficient** vs surface code (vs `10×` for `BP+OSD`; drops to `4×` vs `2×` with 10× noisier long-range couplers) | Heavy $A^*$ search tail (up to seconds unassisted; mitigated by BP-informed follow-ups) | CPU |
| **Recurrent Transformer BB** | Blue, Avlani, He, Ziyin, Chuang (MIT/NTT), [`arXiv:2504.13043`](https://arxiv.org/abs/2504.13043) (Apr 2025) | `[[72,12,6]]`, `[[144,12,12]]`, circuit-level ($p=0.1\%$) | Outperforms standard `BP+OSD` at $p=0.1\%$ | Fixed, outlier-free runtime (unlike `BP+OSD` tail) | GPU |
| **Diffusion qLDPC Decoder** | Liu, Gong, Clark, [`arXiv:2509.22347`](https://arxiv.org/abs/2509.22347) (Sep 2025) | `[[72,12,6]]`, `[[144,12,12]]`, circuit-level | Masked diffusion outperforms `BP+OSD` & autoregressive decoders | Faster avg & worst-case runtime than `BP+OSD` | NVIDIA A100 GPU |

*\*Caveat on `[[72,12,6]]` `p_L(0.001) = 0.0048`:* That exact number appeared in the retrieved Table 1 / PMC summary of [`arXiv:2308.07915`](https://arxiv.org/abs/2308.07915) — note that in Bravyi et al. Table 1, check whether the `[[72,12,6]]` entry is **per 6 rounds (total shot)** vs **per cycle** directly from the paper PDF / Stim simulation before putting it in a paper table! (`0.0048` for 6 rounds = `8 × 10⁻⁴/round`, which makes far more physical sense than `4.8 × 10⁻³/round` at $p=0.001$!) Also note Bravyi et al. report pseudo-threshold `0.0065` specifically for `[[144,12,12]]` Table 1 and `~0.7%–0.8%` across BB codes under standard circuit-level depolarizing noise.

**Takeaway on BB qLDPC:** The real-time barrier has **already been cracked in hardware and on a consumer GPU** (`Relay-BP` FPGA `24 ns/iter` / `< 1 µs/cycle`; Sodhani & Parhi RTX 5090 `1 µs/round`, `63–144 µs` commit delay, `7.58e-6/round` at $p=0.002$). However, **two narrow real gaps remain open:**
1. **Joint X/Y/Z non-CSS-split decoding on circuit-level depolarizing noise** (IBM's `Relay-BP` FPGA splits X and Z independently, discarding `Y = iXZ` correlations inside two-qubit depolarizing faults!).
2. **Tighter commit latency (`< 50 µs`) + lower LER than `7.58e-6/round` ($p=0.002$) / `1.3e-3` shot LER ($p=0.003$)** on a single H100 (`sm_90`) **with formal Lean 4 certification of the dynamical operator invariants** (something neither `Relay-BP` nor neural decoders have).

---

## 2. Exact Hardware Math: Can AVX-512 Actually Hit `< 1 µs` Batch-1?

Let's test the `< 1 µs` register-resident AVX-512 hypothesis against ironclad silicon limits.

### Single AVX-512 Core Budget in `1 µs` (Sapphire Rapids / Genoa / Zen 4–5, ~3.0–3.5 GHz)
- **Architectural vector registers:** `32 × zmm` × `64 B` = **`2,048 B` (`2 KB`) total!**
- **L1d cache:** `32–48 KB` (~4–5 cycles). **L2 cache:** `1–2 MB` (~14 cycles).
- **Compute ceiling in `1 µs` (`3,000–3,500` cycles):**
  - 2× 512-bit FMA units = `32 FP32 FLOPs/cycle` → **`~96k–112k` peak FP32 FLOPs** (`~50k–70k` sustained realistic dense; **only `~10k–25k` effective on irregular sparse Tanner-graph gathers/scatters** due to cache-line/permute stalls!).

### Problem Dimensions & Exact Footprints

| Benchmark (Circuit-Level, Single CSS Basis) | Detectors ($m$) | Fault Mechanisms ($n$)* | Tanner Graph Edges (`nnz`)* | State Bytes (Scalar FP32) | State Bytes (`Cl+(3,0)` 8-float) | vs `2 KB` AVX-512 Regs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Surface Code $d=11$** ($11$ rds, 1 basis) | `660` (`1,320` X+Z) | `~2,500–3,500` | `~4,000–5,500` | `10–14 KB` (L1d) | `80–112 KB` (L2) | **`5×–55×` overflow** |
| **BB `[[72,12,6]]`** ($6$ rds, 1 basis) | `216` (`432` X+Z) | `~1,800–2,600` | `~8,000–12,000` | `7–10 KB` (L1d) | `58–83 KB` (L2) | **`4×–40×` overflow** |
| **BB `[[144,12,12]]`** ($12$ rds, 1 basis) | `864–936` (`1,728–1,872` X+Z) | `~7,000–10,000` | `~30,000–50,000` | `28–40 KB` (edge of L1d) | **`224–320 KB` (L2!)** | **`14×–160×` overflow** |

*\*Analytical estimates from gate counts: `[[144,12,12]]` has 144 data + 144 ancilla qubits, 6 CNOT layers = 864 CNOTs/round, ~144 resets + 144 meas/round; merging identical DEM detector signatures yields ~600–900 columns/round (exact `nnz` depends on `Stim` noise model & `decompose_errors` flag). Joint X+Z doubles $m$ and nearly doubles $n$ and `nnz`.*

### FLOPs & Latency Per Shot (`[[144,12,12]]`, 12 rds, Single Basis, `K = 15` Loop Iterations)

1. **Full `Cl+(3,0)` Metriplectic Multivector Loop (`8` floats/node, de Groote 8-mult + Cayley rotor):**
   - Message-passing / graph coupling: `~24–64 FLOPs/edge` × `40,000 edges` = `~0.96–2.56 MFLOPs/iter`.
   - Over `K = 15` iterations: **`~14–38 MFLOPs/shot`** (double for joint X+Z!).
   - On **1 AVX-512 core** (`~50 GFLOP/s` optimistic dense, `~10–25 GFLOP/s` sparse/circulant): **`~560 µs – 3.8 ms` per shot (`47–317 µs/round`)**.
   - **Verdict:** Misses `< 1 µs` batch-1 by **`500×–3,800×`**, AND misses `< 1 µs/round` amortized by **`47×–317×`!** Even exploiting BB circulant block-72 SIMD helps data locality/eliminates gathers, NOT the `14–38 MFLOPs` floor!
2. **Scalar Fixed-Point Circulant BP (NO Clifford lift, `int8/int16`):**
   - `40,000 edges × 4 ops` = `160k ops/iter` × `15 iters` = `2.4M ops/shot`.
   - With perfect circulant-72 SIMD across `12` rounds: `~20–80 µs/shot` = **`~1.7–6.7 µs/round`** on 1 CPU core. Barely within striking distance of `1 µs/round`, *but throws away our entire Clifford/Metriplectic identity* and still loses to FPGA `Relay-BP` (`24 ns/iter`)!
3. **Sub-KB Principal-Axis X-Ray Closed-Form Operator:**
   - **Mathematical impossibility trap.** Decoding `H e = s (mod 2)` for arbitrary weight-5 error patterns is a **strongly nonlinear, discrete $\mathbb{F}_2$ inverse problem**. Any linear or low-rank closed-form operator of size `< 1 KB` (rank $r \ll m = 936$) cannot satisfy `H e = s mod 2` across 12 rounds — code distance collapses immediately. You *must* keep the exact parity-check topology `H` (minimum `~1.5 KB` compressed via BB cyclic polynomials, or `~40 KB` explicit sparse DEM) in the loop!
4. **Fused `sm_90` CUDA (H100 — 132 SMs, 50 MB L2, 228 KB SMEM/SM, 3.35 TB/s HBM3):**
   - **Completely different story!** Single-basis `[[144,12,12]]` state (`28–40 KB` scalar, `224 KB` 8-float) fits in **L2 cache** (or **1 SM's shared memory** for scalar/fp16/bivector state!).
   - With persistent-SMEM workers (analogous to `arXiv:2611.34481`), **amortized `< 1 µs/round` throughput is genuinely achievable on H100**, and targeting **commit latency `< 50 µs`** (beating `63–144 µs` on RTX 5090) is physically realistic!

---

## 3. Ruthless Assessment: Architecture Fit, Traps & Failure Modes

### 3.1 Where Metriplectic Clifford Geometry *Genuinely* Fits QEC
1. **Exact Ising Spin-Glass Reformulation:** Mapping $e_j \in \{0,1\} \mapsto \sigma_j = (-1)^{e_j} \in \{-1,+1\}$ and $s_i \mapsto S_i = (-1)^{s_i}$ turns `H e = s (mod 2)` into the exact ground state of the frustrated $k$-spin Ising Hamiltonian:
   $$\mathcal{H}(\sigma) = \sum_{i=1}^m \lambda_i \left(1 - S_i \prod_{j \in \partial i} \sigma_j\right) + \sum_{j=1}^n \ell_j \frac{1 - \sigma_j}{2}, \qquad \ell_j = \log\frac{1-p_j}{p_j}.$$
2. **Exact $\mathrm{Cl}^+_{3,0} \cong \mathbb{H}$ Pauli Algebra (Only Genuine Reason for Clifford!):**
   The single-qubit Pauli group mod phase maps onto the unit quaternions / even Clifford subalgebra $\mathrm{Cl}^+_{3,0}$ ($iX, iY, iZ \leftrightarrow e_{23}, e_{31}, e_{12}$). Encoding a qubit/fault belief as a **unit rotor / spinor $q_j \in S^3 \subset \mathrm{Cl}^+_{3,0}$** (Born probabilities $p_a = c_a^2$, exact $\sum p_a = 1$ via rational Cayley update!) directly models **joint X/Y/Z correlated depolarizing noise** — capturing `Y = iXZ` correlations that split X/Z `Relay-BP` FPGA (`arXiv:2510.21600`) drops!
3. **Why Lie–Poisson Gyroscopic Precession + Gilbert Damping Breaks Trapping Sets:**
   BB codes are riddled with **4-cycles** (from commuting bivariate polynomials $A, B$) and **weight-6 degenerate stabilizers**. Standard BP hits period-2 limit cycles and trapping sets. Pure Lyapunov gradient descent $\dot{H} = -(\nabla H)^T M (\nabla H) \le 0$ gets **stuck in local minima**. Adding a **skew-symmetric Hamiltonian/Lie–Poisson gyroscopic term** $L(x) \nabla H(x)$ ($\langle \nabla H, L \nabla H \rangle = 0$) lets trajectories precess around saddle barriers while Gilbert damping drains energy — closely analogous to how **IBM `Relay-BP`'s disordered memory strengths (including negative values)** unlock trapping sets!

### 3.2 Lethal Traps & Failure Modes (Be Brutal!)
1. **Discrete `mod 2` Rounding Gap & Error-Floor Cliff:**
   Continuous relaxation produces soft states; **a single flipped bit upon rounding violates 3–6 parity checks**. If the dynamical system hits `H e_hat ≠ s` on even `0.1%` of shots at $p=0.002$, you get an ugly **error floor at `10⁻³`**, completely destroying the `10⁻⁶–10⁻⁷` waterfall! Fixing it requires either Relay-style disordered restarts *or* an `OSD/LSD` fallback — which hands reviewers a devastating critique: *"Your fallback/restart is doing the actual decoding!"*
2. **MLE vs MLD (Coset Free Energy):**
   Pure energy minimization finds the single lowest-weight error (MLE), *not* the maximum-likelihood logical coset (MLD, which sums over degenerate stabilizer loops $e + H_X^T \alpha$, i.e., finite-temperature Nishimori **free energy** $F = E - T S$).
3. **Scalar / 2D Oscillator Ablation Risk (Thesis-Killer):**
   In `[[144,12,12]]` circuit-level DEMs, most fault mechanisms are pure-X or pure-Z (only a fraction are Y-correlated). **Quaternary (GF(4)) `Relay-BP`** handles X/Y/Z correlations directly *without* quaternion rotors or geometric products. An honest Round 1 ablation replacing `Cl+(3,0)` with a **1D/2D coupled oscillator or quaternary `Relay-BP`** carries a high probability of **matching LER at `4×–8×` fewer FLOPs!**
4. **Rare-Event Measurement Wall at $p=0.001$:**
   At $p=0.001$ on `[[144,12,12]]`, $p_L \approx 2 \times 10^{-7}$. Estimating that to $\pm 30\%$ ($\sim 10$ logical failures) requires **`5 × 10⁷` (50 MILLION) shots**! Measuring `BP+OSD` (`~43 ms/shot`) on 50M shots is impossible (`~2.15M` CPU-seconds = **25 CPU-core-days**!). Overnight you are restricted to $p \in [0.002, 0.005]$ (`[[144,12,12]]`: `~10⁵–10⁶` shots) and $p \in [0.001, 0.005]$ (`[[72,12,6]]`), leaving the key $p=0.001$ error-floor regime unverified against `BP+OSD`!
5. **Hard-Example Training Starvation:**
   At $p=0.001\text{–}0.002$, `99.9%+` of `Stim` samples are trivially solved by plain BP in 2 iterations, giving near-zero training gradient on the rare trapping-set failures that dominate LER. You must engineer curriculum training ($p=0.003\text{–}0.006$) or hard-example mining — adding substantial overnight tuning risk.
6. **Novelty Squeeze vs Nov 2026 Prior Art:**
   Between `Relay-BP` (`2506.01779`), `Relay-BP FPGA` (`2510.21600`), `Blue et al. Transformer` (`2504.13043`), `Liu/Gong/Clark Diffusion` (`2509.22347`), and **`Sodhani & Parhi` GPU BB (`2611.34481`, Nov 2026)**, reviewers will instantly ask why a learned metriplectic Clifford decoder beats an untrained 24 ns/iter FPGA / 1 µs/round GPU algorithm.

---

## 4. Triple-Kernel Lean 4 Formal Certification Depth

**Score: `8.5 / 10` — Strongest pillar of Candidate A.**  
All theorems below are genuinely non-trivial, cleanly formalizable in Lean 4 (no `sorry`, triple-checked with `lean` + `nanoda` + `lean4checker`/`lean4lean`), and directly tied to the decoder:

1. **CSS Orthogonality & Stabilizer Gauge Invariance:** Given finite matrices $H_X, H_Z$ over $\mathbb{F}_2$ with $H_X H_Z^T = 0$, prove $H_Z (e \oplus H_X^T \alpha) = H_Z e$ and that the Ising spin-glass Hamiltonian $\mathcal{H}(\sigma)$ is strictly invariant under stabilizer-generated local gauge flips (with explicit finite instantiation for a BB code construction).
2. **Exact Rational Cayley Rotor Isometry on $\mathrm{Cl}^+_{3,0}$:** For any pure bivector $B \in \Lambda^2(\mathbb{R}^3)$, prove $1 - B$ is invertible ($1 + \|B\|^2 > 0$), $R(B) = (1+B)(1-B)^{-1}$ satisfies $\|R(B)\|^2 = 1$ exactly over $\mathbb{Q}/\mathbb{R}$, and quaternion/rotor conjugation preserves Born Pauli probabilities $\sum_{a \in \{I,X,Y,Z\}} c_a^2 = 1$.
3. **Exact Metriplectic Energy Identity & Discrete Lyapunov Monotonicity:** Prove skew-symmetry orthogonality $\langle \nabla \mathcal{H}, L(x) \nabla \mathcal{H} \rangle = 0$ (the Lie–Poisson gyroscopic term injects zero energy!) and derive an exact Lipschitz step-size bound $\eta \le \eta_{\max}$ guaranteeing $\mathcal{H}(x_{t+1}) \le \mathcal{H}(x_t)$ for the Cayley-projected damped step (strictly decreasing when $M \nabla \mathcal{H} \neq 0$).
4. **Zero-Frustration Syndrome Consistency & Bounded-Distance Correctness:** Prove that if $\mathcal{H}(\sigma)$ drops below the minimum single-check violation gap ($\mathcal{H}(\sigma) < 2\lambda_{\min} - \sum \ell_j$), hard rounding $\hat{e}_j = \mathbf{1}[\sigma_{j,z} < 0]$ **strictly satisfies $H \hat{e} = s \pmod 2$**; combined with code distance $d$, prove $\mathrm{wt}(e^* \oplus \hat{e}) < d \implies$ zero logical error (error lies in stabilizer / exact syndrome coset).
5. **Canonical 4-Cycle Trapping-Set Limit-Cycle Instability:** On an explicit 4-cycle frustrated Tanner gadget (the exact motif endemic to BB codes), prove synchronous pure-dissipative/BP fixed-point iteration admits a period-2 limit cycle that the gyroscopic skew-symmetric operator strictly destabilizes.

**Honest Gap:** Lean 4 certifies *algebraic invariants, energy monotonicity, and bounded-distance soundness* — it **cannot** prove empirical LER superiority over `Relay-BP` on noisy `[[144,12,12]]` shots.

---

## 5. Overnight H100 (`<= $50`) Feasibility, Cost & Risk Assessment

| Phase | Resource | Est. Wall Time | Est. Cost (`H100_SXM` @$2.50/hr) | Key Bottleneck / Failure Mode |
| :--- | :--- | :---: | :---: | :--- |
| Env + BB `Stim` circuits + `ldpc`/`relay-bp` install | CPU + 1× H100 | `0.5 hr` | `$1.25` | Verifying exact Bravyi `[[72,12,6]]`, `[[144,12,12]]` DEM parity |
| `Stim` dataset gen (2M train + 1.5M eval at $p=0.002$–$0.005$) | Multi-core CPU | `0.25 hr` | `$0.65` | Cannot reach `50M` shots needed for $p=0.001$ ($2\times10^{-7}$) |
| Fair baselines (`BP+OSD-CS10`, `BP+LSD`, `Relay-BP` split + joint) | Multi-core CPU | `0.75 hr` | `$1.90` | `BP+OSD` at `~43 ms/shot` on 100k shots = `1.2` core-hrs (~3 min on 32 cores) |
| Training + Curriculum + 5-seed runs (`Cl+(3,0)` Metriplectic v2) | 1× H100 | `1.5–2.5 hr` | `$3.75–$6.25` | **HIGH RISK:** trapping-set rounding floor & sparse tuning instability |
| Full ablations (no-Clifford scalar/2D, no-gyroscopic, no-Y-corr, OOD) | 1× H100 | `1.0 hr` | `$2.50` | **HIGH RISK:** scalar/quaternary `Relay-BP` ablation tying our model |
| Fused `sm_90` persistent-SMEM CUDA kernel + parity + benchmarks | 1× H100 | `1.0 hr` | `$2.50` | Matching/beating RTX 5090 `63–144 µs` commit delay (`arXiv:2611.34481`) |
| **Total Overnight Campaign** | **1× H100_SXM** | **`5–6 hr`** | **`~$12.50–$15.00`** | **Comfortably inside `$50` cap — risk is *scientific*, NOT financial!** |

**Overnight Risk of Failing to Beat Real SOTA:** **`7.5 / 10` (HIGH).**
- Odds of beating split X/Z `BP+OSD-CS10` in LER & latency at $p=0.002\text{–}0.003$: `~65%`.
- Odds of beating split X/Z `Relay-BP` (`arXiv:2506.01779`) in LER *and* hitting `< 1 µs/round` amortized on H100: `~35–40%`.
- Odds of beating **joint X/Y/Z `Relay-BP`** + **`Sodhani & Parhi` (`arXiv:2611.34481`)** *and* proving `Cl+(3,0)` beats a plain scalar/2D oscillator ablation overnight: **`~20–30%`**.

---

## 6. Final Scorecard & Recommendation

| Criterion | Score (`/10`) | Rationale |
| :--- | :---: | :--- |
| Genuine SOTA Gap & Opportunity | `5.0` | Surface codes closed (`AQ2-RT`, `PyMatching v2`). BB qLDPC RT cracked by `Relay-BP` FPGA & `arXiv:2611.34481` GPU; only joint X/Y/Z + `< 50 µs` commit remains. |
| Architectural Fit (Metriplectic Clifford) | `6.0` | Elegant $\mathbb{H} \cong \mathrm{Cl}^+_{3,0}$ Pauli lift + Ising spin-glass + gyroscopic trap escape, *but* hurt by discrete `mod 2` rounding floor & high risk of scalar ablation parity. |
| `< 1 µs` Hardware Feasibility | `3.5` (CPU) / `8.0` (H100) | Impossible as batch-1 AVX-512 full-Clifford (`14–38 MFLOPs` vs `~0.1 MFLOP` budget). Realistic only as persistent-SMEM H100 amortized `< 1 µs/round`. |
| Triple-Kernel Lean 4 Proof Depth | `8.5` | Deep CSS gauge invariance, exact rational Cayley unitarity, Lyapunov descent + skew orthogonality, bounded-distance decoding, 4-cycle trap escape. |
| Overnight H100 (`<= $50`) Achievability | `5.0` | Cost is trivial (`~$13–$15`), *but* convergence/ablation/rare-event scientific risk is `7.5/10`. |
| Novelty vs 2025–2026 Prior Art | `5.5` | Crowded field (`Relay-BP`, `AQ2-RT`, `SMD`, `Astra`, `Blue et al.`, `Diffusion`, `Sodhani & Parhi`). |
| **Composite Verdict** | **`5.5 / 10` — `CONDITIONAL`** | **Deprioritize if any competing candidate offers a native continuous physical domain + unambiguous SOTA-crushing gap + clean sub-µs AVX-512/CUDA win.** |

### If Selected Anyway — Mandatory Narrow Pivot & 20-Min Pilot Kill-Gate
1. **Drop** surface-code SOTA claims and **drop** CPU batch-1 `< 1 µs` AVX-512 Clifford claims immediately.
2. **Focus 100%** on **joint X/Y/Z depolarizing circuit-level decoding** of `[[72,12,6]]`, `[[108,8,10]]`, and `[[144,12,12]]` BB qLDPC codes (plus **Y-biased / correlated-error OOD**!) using shift-equivariant `Cl+(3,0)` quaternion spinors (`64–512 KB`) on **persistent-SMEM `sm_90` CUDA** targeting `< 1 µs/round` throughput, `< 50 µs` commit delay, and `< 7.58e-6` failures/round at $p=0.002$ (`< 1.3e-3` shot LER at $p=0.003$).
3. **Mandatory Zero-Strawman Baselines:** `BP+OSD-CS10`, `BP+LSD`, `Relay-BP` (split **AND** quaternary/joint), `Ambiguity Clustering`, plus **scalar/2D oscillator** and **pure Lyapunov (no Lie–Poisson)** ablations.
4. **Hard 20-Minute Pilot Kill-Gate:** On `[[144,12,12]]` at $p=0.003$, the pilot must achieve `>= 99.8%` exact syndrome satisfaction without OSD fallback AND show measurable LER reduction from *both* the `Cl+(3,0)` lift and the gyroscopic term — otherwise abort immediately and pivot.

---

## Sources & Verified Identifiers
- Higgott & Gidney, *Quantum* 9, 1600 (2025) — [`arXiv:2303.15933`](https://arxiv.org/abs/2303.15933) (PyMatching v2 / Sparse Blossom)
- Bravyi et al., *Nature* 627, 778–782 (2024) — [`arXiv:2308.07915`](https://arxiv.org/abs/2308.07915) (Bivariate Bicycle codes, `BP+OSD`)
- Gong, Cammerer, Renes (2024) — [`arXiv:2403.18901`](https://arxiv.org/abs/2403.18901) (`BP+GDG` sliding window)
- Wolanski & Barber, Riverlane (2024) — [`arXiv:2406.14527`](https://arxiv.org/abs/2406.14527) (Ambiguity Clustering)
- Hillmann et al., *Nature Communications* (2025) — [`arXiv:2406.18655`](https://arxiv.org/abs/2406.18655) (`BP+LSD`)
- Maan & Paler (2024) — [`arXiv:2408.07038`](https://arxiv.org/abs/2408.07038) (`Astra` GNN)
- deMarti iOlius et al., *npj Quantum Information* — [`arXiv:2409.01440`](https://arxiv.org/abs/2409.01440) (`BP+OTF`)
- Ziad et al., Riverlane (2024) — [`arXiv:2411.10343`](https://arxiv.org/abs/2411.10343) (Local Clustering Decoder FPGA)
- Bausch et al., *Nature* 635, 834–840 (2024) — AlphaQubit (DOI/issue citation)
- Aghababaie Beni, Higgott, Shutty, Google (2025) — [`arXiv:2503.10988`](https://arxiv.org/abs/2503.10988) (`Tesseract`)
- Blue, Avlani, He, Ziyin, Chuang, MIT/NTT (2025) — [`arXiv:2504.13043`](https://arxiv.org/abs/2504.13043) (Transformer BB decoder)
- Müller et al., IBM Quantum (2025) — [`arXiv:2506.01779`](https://arxiv.org/abs/2506.01779) (`Relay-BP`; repo `trmue/relay`)
- Liu, Gong, Clark (2025) — [`arXiv:2509.22347`](https://arxiv.org/abs/2509.22347) (Diffusion qLDPC decoder)
- Maurer et al., IBM Quantum (2025) — [`arXiv:2510.21600`](https://arxiv.org/abs/2510.21600) (`Relay-BP` VU19P FPGA)
- Google DeepMind & Quantum AI (Dec 2025) — [`arXiv:2512.07737`](https://arxiv.org/abs/2512.07737) (`AlphaQubit 2 / AQ2-RT`)
- Sayedsalehi et al., UC Irvine (May 2026) — [`arXiv:2605.17156`](https://arxiv.org/abs/2605.17156) (`Sparse Mamba Decoder`)
- Sodhani & Parhi, U. Minnesota (Nov 2026) — [`arXiv:2611.34481`](https://arxiv.org/abs/2611.34481) (High-Throughput GPU BB Decoder, RTX 5090)
- Helios FPGA UF (*IEEE Trans. Quantum Eng.*, 2024), Fusion Blossom (Wu & Zhong), Micro Blossom (2025), Beyond Blossom (2026) — reported benchmark summaries (arXiv IDs omitted where not directly verified in search output).
