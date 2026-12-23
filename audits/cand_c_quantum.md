# Audit Report: Candidate C — Frustrated Quantum Many-Body Magnetism & Strongly Correlated Spin Clusters (plus Brief Check on Candidate D)

- **Analyst:** `ci-quantum` (`gemini-helium-xhigh`)
- **Reporting to:** `@clean-ideate-lead`
- **Date:** 2026-12-22
- **Compute Budget:** Overnight ORX H100, HARD cap **≤ $50** (~1–2× H100 for 2–5 hours total including training, baselines, ablations, multi-seed runs)
- **Architecture Context (post-#159 directive):** Zero-LN **Metriplectic Clifford v2** (unleashed beyond Phase 1's 548 B prototype — e.g., 4 KB–2 MB, `Cl+(3,0)` / `Cl(3,0)` / `Cl(3,0,1)` / `Cl(1,3)` / `Cl(4,1)`, exact GENERIC brackets, Anderson-accelerated DEQ / adaptive Cayley–Boris integrators), **Principal-Axis / Schur-Irrep X-Ray Analytical Compiler**, **Register-Resident AVX-512 / Fused `sm_90` CUDA Engine**, and **Triple-Kernel Lean 4 Certification** (`lean` + `nanoda` + `lean4checker`/`lean4lean`).

---

## Executive Verdict

| Candidate | Verdict | Score | Bottom Line |
| :--- | :---: | :---: | :--- |
| **Candidate C — Head-to-head NQS SOTA on 2D $J_1\text{–}J_2$ Heisenberg $10\times 10$ ($J_2/J_1=0.5$)** | **NO-GO** | **3.0 / 10** | Brutally crowded field (2024–2026 ViT-NQS, MinSR, SPRING, Generalized Lanczos, PWO, FNQS, `tachys`). Single full-symmetry A100 evaluation sweep alone took **3,317 s** (`nqs-models/j1j2_square_10x10_05`); training from scratch in 2–5 H100-hrs will almost certainly miss published SOTA (`-0.497629` to `-0.49769+`) by $10^{-3}$–$10^{-4}$ and waste half our engine. |
| **Candidate C (Scoped Pivot) — Exact Spin-Cluster / Real-Time Metriplectic Dynamics / Downfolded Effective Spin Hamiltonians** | **CONDITIONAL (weak)** | **4.5 / 10** | Only defensible if repositioned *away* from beating $10\times 10$ $J_1\text{–}J_2$ ground-state $E/N$ and *toward* (i) compact analytical effective spin downfolding (X-Ray) + exact energy/norm-preserving real-time/imaginary-time spin dynamics, or (ii) small frustrated spin clusters ($N \le 24\text{–}36$, exact ED reference). Even then, QEC/Plasma likely showcase all four pillars far more naturally. |
| **Candidate D — Exact Bilinear Matrix Multiplication Tensor Rank** | **NO-GO (Moonshot)** | **2.0 / 10** | Binary jackpot problem dominated by massive LLM+flip-graph search (AlphaEvolve 2025, Moosbauer–Poole 2025, Kauers–Moosbauer–Wood 2026). Almost zero synergy with Metriplectic Clifford / X-Ray / AVX-512 engine; high probability of $0 breakthrough overnight. |

> **One-sentence verdict:** Do **NOT** pick Candidate C as a ground-state $E/N$ SOTA chase on 2D $J_1\text{–}J_2$ Heisenberg ($10\times 10$) or Kagome or $\text{Fe}_4\text{S}_4$, and do **NOT** pick Candidate D overnight. The 2024–2026 NQS field is an industrial-scale JAX/multi-GPU arms race where our Metriplectic Clifford spinor lift hits a fundamental computational-basis $SU(2)$ obstacle and our `< 1 µs` AVX-512 inversion + X-Ray Analytical Compiler are largely idle.

---

## 1. Verified 2024–2026 SOTA Benchmarks (Literature Audit)

> **Evidence hygiene note:** Only verbatim-verified digits returned from primary arXiv, publisher, or HuggingFace model-card snippets are quoted as exact. Where a search snippet showed conflicting attribution or lacked verbatim table digits (e.g., exact $4\times 4$ / $8\times 8$ $J_1\text{–}J_2$ ED cells, exact per-instance Varbench V-score decimals, or exact `arXiv:2603.xxxxx` suffix), it is explicitly flagged as **`[VERIFY PDF]`** rather than guessed.

### 1.1 2D Frustrated $J_1\text{–}J_2$ Heisenberg Model on the Square Lattice (PBC)

$$\hat{H} = J_1 \sum_{\langle i,j \rangle} \mathbf{S}_i \cdot \mathbf{S}_j + J_2 \sum_{\langle\langle i,j \rangle\rangle} \mathbf{S}_i \cdot \mathbf{S}_j$$

#### Reference Exact Diagonalization — $6 \times 6$ ($N = 36$, PBC)
Cross-cited standard ED benchmarks (originating from Schulz, Ziman, & Poilblanc, *J. Phys. I France* **6**, 675 (1996); reproduced across modern NQS tables):

| $J_2 / J_1$ | Exact $E/N$ ($6 \times 6$) | Verification |
| :---: | :---: | :--- |
| $0.00$ | `-0.678872` | Verified (ED benchmark tables) |
| $0.20$ | `-0.599046` | Verified |
| $0.40$ | `-0.529745` | Verified |
| **$0.50$** | **`-0.503810`** | Verified (gold standard at maximal frustration) |
| **$0.55$** | **`-0.495178`** | Verified |
| $0.60$ | `-0.493239` | Verified |

- **$4 \times 4$ ($N=16$) and $8 \times 8$ ($N=64$) at $J_2/J_1 = 0.5, 0.55$:** Exact/benchmark cells `[VERIFY PDF]` directly from `arXiv:2005.14142`, `arXiv:2302.01941`, or `qmbl.org` JSON before putting in any comparison table (do not rely on secondary summaries).

#### State-of-the-Art — $10 \times 10$ ($N = 100$, PBC, $J_2/J_1 = 0.5$ and $0.55$)

| Year | Method / Architecture | Params | $E/N$ ($J_2/J_1 = 0.5$) | $E/N$ ($J_2/J_1 = 0.55$) | Compute / Note | Primary Source |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| — | DMRG | — | `-0.49521(1)` | `-0.48335(1)` | Reference cited in Table 4 | `arXiv:2502.01264` Table 4 |
| — | Bare RBM | — | `-0.49516(1)` | `-0.48277(1)` | Baseline NQS | `arXiv:2502.01264` Table 4 |
| 2021 | **RBM + PP** (pair-product) | — | **`-0.497629(1)`** | — | Historic PRX benchmark; heavily optimized | Nomura & Imada, *PRX* **11**, 031034 (`arXiv:2005.14142`, DOI `10.1103/PhysRevX.11.031034`) |
| 2024 | **ViT-NQS** (`main`, patch-trans) | $\sim 3\times 10^5$ | `≈ -0.497505103` | — | **41 s / sweep** (1× A100-40GB); multi-A100 days to train | Rende et al., *Commun. Phys.* **7**, 260 (`arXiv:2310.05715`, DOI `10.1038/s42005-024-01732-4`); HF `nqs-models/j1j2_square_10x10_05` |
| 2024 | **ViT-NQS** (`symm_t`, trans) | $\sim 3\times 10^5$ | `≈ -0.49760546` | — | **166 s / sweep** (1× A100-40GB) | Same HF repo (`symm_t` revision) |
| 2024 | **ViT-NQS** (`symm_trxy_ising`, trans + $C_{4v}$ + $S_z$ flip) | $\sim 3\times 10^5$ | **`≈ -0.497676335`** | — | **3,317 s / sweep** (~55 min for ONE evaluation sweep on 1× A100-40GB!) | Same HF repo (`symm_trxy_ising` revision) |
| 2024 | **Deep ResNet / CNN + MinSR** | up to $\sim 10^6$ | $\approx -0.49769$ `[VERIFY PDF]` | `[VERIFY PDF]` | MinSR shifts bottleneck from $O(N_p^3)$ to $O(N_s^3)$ | Chen & Heyl, *Nature Physics* **20**, 1476–1481 (`arXiv:2302.01941`, DOI `10.1038/s41567-024-02566-1`) |
| 2024/26 | **Zero-variance extrapolated** *(attribution conflict!)* | — | **`-0.497715(9)`** *(extrapolated, NOT variational!)* | — | **Flag:** snippet sources attributed `-0.497715(9)` both to Chen & Heyl zero-variance extrapolation and to `arXiv:2502.01264` `[VERIFY PDF]` | Chen & Heyl (2024) / Wang et al. (2026) |
| 2025/26 | **RBM + Generalized Lanczos ($p=1$)** | — | `-0.4968(4)` | `-0.4859(5)` | Systematic Krylov/SLL boost over bare RBM | Wang, He, & Lu, *PRB* (Feb 2026), `arXiv:2502.01264` |

**Other Major 2024–2026 NQS Algorithms Raising the Bar:**
- **ViT original ansatz:** Viteritti, Rende, & Becca, *PRL* **130**, 236401 (2023), `arXiv:2211.05504`.
- **SPRING** (Kaczmarz-inspired subsampled projected-increment natural gradient): Goldshlager, Abrahamsen, & Lin, *J. Comput. Phys.* **516**, 113351 (2024), `arXiv:2401.10190`.
- **Foundation NQS (FNQS):** Rende, Viteritti, Becca, Scardicchio, Laio, & Carleo, *Nature Commun.* **16**, 7213 (Aug 2025), `arXiv:2502.09488` — single multimodal model conditioned on Hamiltonian couplings across entire phase diagrams. Follow-ups in Sep 2026: inverse materials design (`arXiv:2609.40209`, Sinibaldi et al.) and molecular FNQS (`arXiv:2609.37733`, Fu, Wei et al.).
- **Non-stabilizerness ("magic") in $J_1\text{–}J_2$ NQS:** Sinibaldi, Mello, Collura, & Carleo, *Phys. Rev. Research*, `arXiv:2502.09725` — already connects Clifford/SRE diagnostics to 1D Majumdar–Ghosh and 2D $J_1\text{–}J_2$ Heisenberg ($J_2/J_1 \approx 0.6$ dip)!
- **Proximal Wavefunction Optimization (PWO):** Duque et al. (Jul 2026), `arXiv:2607.02292` — PPO-style dual-channel (clipped amplitude ratio + wrapped phase) first-order trust-region optimizer eliminating matrix inversion, reusing samples, scaling NQS up to **1.5B parameters** and stabilizing frustrated $J_1\text{–}J_2$ where Adam/MinSR/SPRING struggle.
- **Tachys (`tachys.org`):** Simons Foundation-backed open-source JAX multi-GPU VMC library targeting up to ~1,000 electrons and Foundation NQS across GPU clusters.
- **Neural Pfaffian / GPS / Fermionic-Transformer / Autoregressive NQS & QMBL:** Live tracking at [qmbl.org](https://qmbl.org) (Quantum Many-Body Leaderboard) makes incremental $10^{-5}$ improvements instantly visible and intensely contested.

> **Reality check on the $10\times 10$ margin:** The gap between *bare RBM* (`-0.49516`) and *published SOTA* (`-0.497676` ViT full-symm / `-0.49769` ResNet+MinSR) is only `0.0025` ($0.5\%$), and the frontier separating the top 4 papers (RBM+PP vs ViT-symm vs MinSR-ResNet) is **`0.00005`–`0.00007` ($5\text{–}7 \times 10^{-5}$)!** Even **removing symmetry projection** from ViT (`symm_trxy_ising` → `main`) *loses* **`0.00017`**, dropping *below* 2021 RBM+PP (`-0.497629`).

---

### 1.2 V-Score Benchmark & Other 2D Frustrated Spin Models (Kagome, Triangular, Kitaev–Heisenberg)

- **V-score Benchmark (Wu, Carleo et al., *Science* 386, 6719, 296–301, Oct 2024; `arXiv:2302.04919`, DOI `10.1126/science.adg9774`):**
  - Dimensionless accuracy metric combining variational energy and variance: $\text{V-score} = N \sigma^2 / (E_\theta - E_\infty)^2$ (where $E_\infty$ is the problem-specific reference zero point; exact states approach $10^{-16}$).
  - Unfrustrated 1D/2D models sit at tiny V-scores; **frustrated 2D magnets (square $J_1\text{–}J_2$, triangular $J_1\text{–}J_2$, kagome, pyrochlore)** form the high-V-score frontier ($\sim 10^{-4}$ to $\ge 10^{-2}$). `[VERIFY PDF/CSV]` Pull exact per-instance decimals from the official `Varbench` / `Ketbook` dataset before quoting any single model's V-score.
- **Spin-1/2 Kagome Heisenberg Antiferromagnet (KHAF):**
  - Prior DMRG landmark (Depenbrock, McCulloch, & Schollwöck, 2012): thermodynamic-limit `E/N = -0.4386(5)`.
  - **2026 NQS SOTA — Raikos, Sinibaldi, Rende, Carleo, Becca, & Viteritti (`arXiv:2611.18840`, Nov 13, 2026):** Time-reversal symmetric Transformer NQS run via `tachys` on fully periodic clusters up to **768 sites**, thermodynamic limit **`E/N = -0.43873(12)`**, strongly supporting a gapless $U(1)$ Dirac spin liquid. *(Impossible to touch on ≤ $50 overnight.)*
- **Triangular $J_1\text{–}J_2$ Heisenberg Model:** Heavily benchmarked in 2024–2026 by ViT-NQS scaling-law papers (power-law V-score decay with compute) and MinSR-CNN/ResNet targeting the putative spin-liquid window ($J_2/J_1 \approx 0.08\text{–}0.125$). Exact `E/N` values were not returned verbatim (`[VERIFY PDF]`, check `qmbl.org`).
- **Honeycomb Kitaev–Heisenberg ($\pm \Gamma, \Gamma'$):** Active 2025–2026 NQS frontier (e.g., neural importance resampling for MCMC slow-mixing, FNQS, and neutral-atom quantum simulator benchmarks). Less picked-over than square $J_1\text{–}J_2$, *but* anisotropic non-$SU(2)$ Kitaev terms ($S_i^\gamma S_j^\gamma$) explicitly break $SU(2)$ rotation symmetry — neutralizing a spinor-$SU(2)$ inductive bias!

---

### 1.3 Iron–Sulfur Spin Clusters ($\text{Fe}_2\text{S}_2$, $\text{Fe}_4\text{S}_4$)

- **Classic Ab Initio Landmark:** Sharma, Sivalingam, Neese, & Chan, *Nature Chemistry* **6**, 927–933 (2014), DOI `10.1038/nchem.2041` — first ab initio DMRG spectra of `[2Fe–2S]` and `[4Fe–4S]` beyond phenomenological Heisenberg–double-exchange models.
- **2026 GPU-DMRG SOTA for $\text{Fe}_4\text{S}_4$ `CAS(54,36)`:** Mixed-precision spin-adapted ab initio DMRG interfaced with `ORCA` on **NVIDIA Blackwell / DGX B200** nodes ($D_{\mathrm{SU(2)}} > 12{,}000$) yields extrapolated **`E_ext = -327.2471 Ha`** with sub-milliHartree uncertainty, directly challenging quantum-advantage entries in the IBM/RIKEN Quantum Advantage Tracker (`arXiv:2603.xxxxx` `[VERIFY EXACT ID]`).
- **2025–2026 NQS for $\text{Fe}_2\text{S}_2$ `CAS(30e, 20o)`:** **PyNQS** (Wu, Zhang, Fang et al., Jul 2025, `arXiv:2507.19276`) introduces hybrid tensor-neural architectures (bounded-degree graph RNN + RBM correlators + semi-stochastic local energy) achieving chemical accuracy on $[\text{Fe}_2\text{S}_2(\text{SCH}_3)_4]^{2-}$ `CAS(30e,20o)`, paired with large-scale parallelization (`QChem-Trainer` on Fugaku).
- **Brutal reality:** Those are **second-quantized electronic-structure Hamiltonians** with $O(N_{\text{orb}}^4)$ two-electron integrals ($>10^5\text{–}10^6$ terms in `CAS(54,36)`), *not* tiny spin-1/2 lattice models. A pure spinor NQS cannot even operate on `CAS(54,36)` without rewriting the full fermionic Jordan–Wigner / Slater-determinant / HCI-pretraining stack, which dwarfs a 1-night sprint. Only downfolded Heisenberg–double-exchange effective spin Hamiltonians fit our engine — and those are *approximate* models already solved cheaply by ED (4 Fe ions!).

---

## 2. Brief Check: Candidate D — Exact Bilinear Matrix Multiplication Tensor Rank

| Format | Field | Best Known Rank / Record | Method & Year | Citation |
| :---: | :---: | :---: | :--- | :--- |
| $\langle 3,3,3 \rangle$ | $\mathbb{Z}, \mathbb{R}, \mathbb{C}$ (and $\mathbb{F}_2$) | **23** (still unbeaten non-commutatively since Laderman 1976!) | Human construction (1976); 50 years of computer/RL searches stalled | Classic benchmark |
| $\langle 4,4,4 \rangle$ | $\mathbb{F}_2$ (mod 2) | **47** (beat Strassen 49) | **AlphaTensor** (RL + MCTS, massive TPU compute) | Fawzi et al., *Nature* **610**, 47–53 (2022) |
| $\langle 4,4,4 \rangle$ | $\mathbb{C}$ | **48** (beat Strassen 49 after 56 yrs!) | **AlphaEvolve** (Gemini evolutionary coding agent) | Google DeepMind, `arXiv:2506.13131` (Jun 2025) |
| $\langle 5,5,5 \rangle$ | Arbitrary field ($\mathbb{Z}$ lift) | **93** | **Flip graphs with symmetry** | Moosbauer & Poole, `arXiv:2502.04514` (Feb 2025) |
| $\langle 6,6,6 \rangle$ | Arbitrary field ($\mathbb{Z}$ lift) | **153** ("atomic" scheme) | **Flip graphs with symmetry** (used for $\omega$-style bounds ~2.8016/2.8019) | Moosbauer & Poole (`arXiv:2502.04514`); Kauers & Wood (`arXiv:2505.05896`); Kauers, Moosbauer & Wood (`arXiv:2602.11041`, Feb 2026) |
| Asymptotic $\omega$ | $\mathbb{C}$ | `< 2.371177` `[VERIFY ARXIV]` | AlphaEvolve + modern continuous optimization (reported Aug 2026) | Secondary summary `[VERIFY PDF]` |

**Ruthless Assessment of Candidate D (`NO-GO`, 2.0 / 10):**
- **All-or-nothing discrete jackpot:** Finding `<3,3,3>` rank 22 or `<4,4,4>` rank 47 over $\mathbb{C}/\mathbb{R}$ or `<5,5,5>` rank 92 has stood against **DeepMind's AlphaTensor, AlphaEvolve, and Kauers–Moosbauer's specialized C++ symmetry-reduced flip-graph engines** running vast CPU/TPU budgets. Overnight odds on ≤ $50 H100 are negligible (~1–5%).
- **Zero engine alignment:** Continuous Metriplectic Clifford rotors, Gilbert damping, X-Ray analytical distillation, and AVX-512 `< 1 µs` hardware inversion play **zero** natural role in discrete algebraic tensor-rank discovery over $\mathbb{Z}/\mathbb{F}_2/\mathbb{C}$. The only pillar used is Lean 4 (verifying a discovered factorization is trivially easy via `ring` / polynomial identity — deep formal proof novelty is minimal).
- **Verdict:** Strictly worse risk-adjusted bet than Candidates A, B, and even scoped C.

---

## 3. Ruthless Engineering & Physics Assessment of Candidate C

### 3.1 Can We Actually Beat 2025–2026 SOTA on $10\times 10$ $J_1\text{–}J_2$ ($J_2/J_1=0.5$) in 2–5 H100-hrs (≤ $50)?
**NO — almost certainly not.**
1. **Brutal compute disparity:** Reaching `-0.497676` with ViT-NQS (`nqs-models/j1j2_square_10x10_05`) required **multi-A100 days** of training, and even a *single* full-symmetry evaluation sweep took **3,317 s** on an A100-40GB. Even accounting for H100's ~2–3× speedup and our custom fused `sm_90` CUDA kernel (say 5–10× faster than generic JAX/NetKet on a *custom* ansatz), writing, debugging, tuning MinSR/SPRING/PWO hyperparameters, running ablations, **and** training multi-seed runs to convergence inside **2–5 total H100-hours** leaves maybe **15–40 minutes per training run** — ~10×–50× *below* SOTA training compute.
2. **Embarrassing-loss failure mode:** On $10\times 10$ $J_2/J_1=0.5$, missing SOTA by just `0.001` (`-0.4966`) puts us **behind a 2021 RBM+PP by `0.001`**, **behind 2024 ViT/ResNet by `0.0011`**, and **barely ahead of bare DMRG (`-0.49521`)**! On a leaderboard where the state of the art advances by `0.00005` per Nature/PRL paper, a `0.001` deficit reads as "failed to reproduce baseline."
3. **Unleashing capacity (#159) doesn't fix the bottleneck:** Scaling Metriplectic Clifford v2 from 548 B up to 64 KB–2 MB eliminates parameter starvation, *but* `10×10` $J_1\text{–}J_2$ isn't bottlenecked on weight count alone — it is bottlenecked on **sign-structure optimization stability**, **MCMC mixing/autocorrelation**, **$O(N_s^3)$ MinSR linear solves or PWO tuning**, and **exact lattice symmetry projection** (whose naive $8\times 100 \times 2 = 1{,}600\times$ forward-eval factor explodes cost unless built natively into group convolutions/patches!).

### 3.2 Fatal Mathematical Catch: Does `Cl+(3,0) ⊃ SU(2)` Actually Give Free $S=0$ Singlet Invariance?
**Watch out for a classic NQS trap!**
- Global $SU(2)$ spin-rotation invariance of a *quantum many-body state* $|\psi\rangle = \sum_{\boldsymbol{\sigma}} \psi(\boldsymbol{\sigma}) |\sigma_1 \cdots \sigma_N\rangle$ is a constraint on the **complex scalar amplitude function** $\psi : \{\uparrow, \downarrow\}^N \to \mathbb{C}$ — specifically $\hat{\mathbf{S}}_{\mathrm{tot}}^2 |\psi\rangle = 0$ (i.e., $U^{\otimes N} |\psi\rangle = |\psi\rangle$ for all $U \in SU(2)$).
- Lifting local spin configurations into `Cl+(3,0)` quaternionic spinors and running `SU(2)`-equivariant Clifford/Lie–Poisson layers inside the network **does NOT automatically enforce $\hat{\mathbf{S}}_{\mathrm{tot}}^2 |\psi\rangle = 0$** when sampling in the standard computational $S^z$ basis, because any basis choice $|\sigma_1 \cdots \sigma_N\rangle$ breaks manifest $SU(2)$ symmetry under rotations mixing $\uparrow$ and $\downarrow$!
- **All known ways to make $\psi$ *strictly* $SU(2)$-singlet have heavy tradeoffs (and prior art!):**
  1. **Irrep / Clebsch–Gordan fusion-tree basis** — **Already published!** Vieijra et al., *PRL* **124**, 097201 (2020), `arXiv:1905.06034` (plus Vieijra & Nys, *PRB* 2021). Breaks local computational-basis sparsity, requires $6j$-symbol recoupling on every off-diagonal bond flip, and gets *painfully slow* on 2D lattices ($N=100$).
  2. **Continuous $SU(2)$ Haar-measure projection** $\int_{SU(2)} dU\, \psi(U^{\otimes N} \boldsymbol{\sigma})$ — turns one spin configuration into a dense continuous superposition over $2^N$ basis states unless evaluated by nested MC quadrature (massive variance & cost).
  3. **Invariant pairwise contractions / spin-singlet valence-bond / Pfaffian / PP states** — mathematically valid, *already standard* as RBM+PP (Nomura & Imada 2021) or RVB/Pfaffian!
  4. **Clifford-equivariant spinor neural networks** — CGENNs already exist in geometric ML (Ruhe et al., *NeurIPS* 2023). Note: a *genuinely novel* angle would be using `Cl+(3,0)` rotor dynamics to parameterize **continuous $SU(2)$ coherent-state wavefunctions / classical-quantum spin dynamics**, NOT discrete $S^z$-basis NQS!
- **Bottom line:** A naive claim of "free $S=0$ singlet enforcement via `Cl+(3,0)` hidden layers" would be **instantly destroyed by Round 1 reviewers** (`BLOCKER`).

### 3.3 Engine-Pillar Utilization Matrix (Honest Fit Check)

| Core Engine Pillar | Fit to Candidate C ($J_1\text{–}J_2$ / Spin-Cluster NQS) | Honest Grade |
| :--- | :--- | :---: |
| **Zero-LN Metriplectic Clifford / GENERIC Looped Operator** | Natural for **real-time / imaginary-time TDVP / Landau–Lifshitz–Gilbert** spin dynamics and norm-preserving Cayley rotors (`< 1e-6` drift!). Awkward & unproven for discrete $S^z$-basis ground-state *amplitudes* $\log \psi(\boldsymbol{\sigma})$ (where real-valued sign+log-amp is non-unitary and lacks Lie–Poisson structure unless phrased in Hilbert-space Hamiltonian flow!). | **Mixed (Strong for dynamics, Weak for static NQS)** |
| **Principal-Axis / Schur-Irrep X-Ray Analytical Compiler** | **Mostly unused** in ground-state VMC/NQS! You don't deploy a `1 µs` compiled NQS weights blob to an edge device; you want exact ground-state energies & correlators. Only relevant if pivoting to **downfolding** ab initio / large-lattice data into compact analytical effective spin Hamiltonians (e.g., $J_1, J_2, J_3, K_{\text{ring}}$ ring-exchange terms). | **Poor (Unless pivoted to downfolding)** |
| **Register-Resident AVX-512 / Fused `sm_90` CUDA** | Fused `sm_90` CUDA **helps** batched local-energy ($E_{\text{loc}}$) & MCMC forward/backward passes (though JAX/XLA + `tachys` are already fiercely optimized!). Register-resident **`< 1 µs` AVX-512 CPU inference** is **essentially useless** in VMC/NQS (throughput of $10^5$–$10^6$ GPU samples dominates, not single-shot sub-µs CPU latency!). | **Partial (CUDA useful; AVX-512 idle)** |
| **Triple-Kernel Lean 4 Formal Certification** | Strong **theoretical** theorem set possible (see Section 4), *except* Lean 4 CANNOT formally certify a stochastic VMC energy estimate `-0.497xx ± 0.0001` as a rigorous upper bound (MC sampling error is statistical, not exact!). Only exact finite sums ($N \le 16$) or operator-level algebraic identities get true formal proof guarantees. | **Moderate (Algebraic only, NOT MC energy)** |

---

## 4. Triple-Kernel Lean 4 Formal Certification Depth

If Candidate C were chosen, what **non-trivial** Lean 4 theorems could be triple-kernel certified (`lean` + `nanoda` + `lean4checker`/`lean4lean`)?

1. **Exact `Spin(3) ⊂ Cl+(3,0) ≅ ℍ` Double-Cover Homomorphism & Norm Preservation:**
   - Rational Cayley rotor $R(v) = (1 + v)(1 - v)^{-1}$ (for pure bivector/imaginary quaternion $v \in \mathrm{Im}(\mathbb{H})$) satisfies $R(v)\overline{R(v)} = 1$ exactly (algebraic identity over $\mathbb{Q}$/$\mathbb{R}$), and sandwich action $x \mapsto R x \overline{R}$ preserves inner products, cross products, and $SO(3)$ rotation composition (with kernel $\{+1, -1\}$). *High elegance, clean Mathlib fit.*
2. **Exact Variational (Rayleigh–Ritz) Principle:**
   - For finite-dimensional Hermitian $H$ and nonzero $|\psi\rangle$, $\langle \psi | H | \psi \rangle / \langle \psi | \psi \rangle \ge \lambda_{\min}(H)$, plus equality $\iff H|\psi\rangle = \lambda_{\min}|\psi\rangle$. *(Standard finite spectral theorem — solid, though textbook.)*
3. **Marshall–Peierls Sign Rule on Bipartite Limit ($J_2 = 0$):**
   - For bipartite connected graphs with antiferromagnetic Heisenberg coupling ($J_1 > 0, J_2 = 0$), after the sublattice rotation $U_A = \prod_{i \in A} e^{i\pi S_i^z}$, all off-diagonal matrix elements in the $S^z$ basis are $\le 0$; by Perron–Frobenius, the unique ground state has strictly positive amplitudes in the rotated basis. *(Genuinely non-trivial Lean 4 proof! Would be a crown jewel if proved cleanly — requires Perron–Frobenius + irreducibility of $S^z=0$ exchange graph.)*
4. **Metriplectic / GENERIC Imaginary-Time Energy Monotonicity & Casimir Conservation:**
   - Along $\dot{x} = L(x)\nabla S(x) - M(x)\nabla E(x)$ with skew $L = -L^\top$, PSD $M \succeq 0$, degeneracy $L\nabla E = 0, M\nabla S = 0$: prove $\frac{d}{dt} E \le 0$ and $\frac{d}{dt} S = 0$ (and discrete rational Cayley–Boris / midpoint step invariant preservation). *(Re-usable across domains — actually stronger in Plasma/MHD!)*
5. **Key Caveat (Formal Verification Gap):**
   - None of Theorems 1–4 formally certifies a **Monte Carlo variational energy** $E_{\text{VMC}} \pm \sigma$ on $10\times 10$ ($2^{100}$-dimensional Hilbert space!). In exact-sum contrast, QEC decoding proofs (e.g., exact syndrome-distance / weight bounds) or plasma Hamiltonian/Casimir/dispersion invariants couple *directly* to the evaluated benchmark artifact.

---

## 5. Overnight H100 (`≤ $50`) Feasibility, Risk & Failure Modes

### 5.1 Realistic H100 Compute Budget Estimate (Candidate C)
Assuming ~`$2.50–$4.00/hr` per H100 SXM (roughly 12–20 H100-hours ceiling under `$50`, or **2–5 hrs wall-clock on 1–2× H100** including overhead):

| Phase | Realistic H100-hrs | Risk |
| :--- | :---: | :--- |
| Fused `sm_90` CUDA Hamiltonian + MCMC kernel + unit tests vs ED ($4\times 4$, $6\times 6$) | 0.5–1.0 hr (plus heavy dev time) | Medium–High (sign bugs, autocorrelation, numerical NaN in `log ψ`) |
| Optimizer setup (MinSR / SPRING / PWO) + sign/phase schedule tuning on $6\times 6$ | 1.5–3.0 hrs | High (sign frustration traps amplitudes in Néel/stripe local minima) |
| $10\times 10$ $J_1\text{–}J_2$ ($J_2/J_1=0.5, 0.55$) training + full-symmetry projection | **8–40+ hrs (OVER BUDGET!)** | **Critical** (likely misses `-0.497629` by $5\times 10^{-4}$–$2\times 10^{-3}$) |
| Multi-seed ablations (Cayley vs LayerNorm, Metriplectic vs ViT vs ResNet, $J_2$ sweep) | **6–15 hrs (OVER BUDGET!)** | **Critical** |
| **Total for credible publication-grade $10\times 10$ study** | **~16–60+ H100-hrs** | **Exceeds ≤ $50 overnight cap** |

*(By contrast, exact $4\times 4$ & $6\times 6$ $J_1\text{–}J_2$ or small spin-cluster dynamics fit in 1–3 H100-hrs, **but** $4\times 4$ and $6\times 6$ are completely solved by ED in seconds — zero community impact for beating them!)*

### 5.2 Top 5 Failure Modes
1. **Losing by `10^{-3}` to 2021–2024 published SOTA on $10\times 10$ $J_1\text{–}J_2$:** Instant desk-reject / embarrassment against Nomura–Imada (2021), Chen–Heyl (2024), Rende–Viteritti–Becca (2024), and Wang–He–Lu (2026).
2. **Sign-structure collapse & MCMC ergodicity traps:** At $J_2/J_1 = 0.5$, standard single-exchange Metropolis gets trapped in metastable phase domains; NQS sign learning famously stalls without separate phase/amplitude schedules (or PWO) and symmetry projection.
3. **$SU(2)$ Equivariance Red-Team Kill:** Claiming `Cl+(3,0)` hidden layers enforce total spin $S=0$ in the $S^z$ basis is mathematically false; fixing it via Vieijra's irrep basis loses 2D scalability and kills novelty.
4. **Idle Engine Pillars:** `< 1 µs` AVX-512 register-resident hardware inversion and Principal-Axis X-Ray analytical distillation have no natural buyer/metric in static ground-state VMC.
5. **Statistical-vs-Formal Verification Disconnect:** Lean 4 certifies algebraic toy properties while the headline benchmark result (`E/N` on $10\times 10$) remains an uncertified stochastic Monte Carlo estimate.

---

## 6. Pros, Cons & Only Defensible Pivot

### Pros of Candidate C
- Prestigious physics venue appeal (*PRL*, *PRX*, *Nature Physics*, *Commun. Phys.*) with universally recognized metrics ($E/N$, V-score, QMBL).
- Exact Marshall sign rule + `Spin(3) ⊂ Cl+(3,0)` double-cover + Rayleigh–Ritz make genuinely elegant Lean 4 theorems.
- Metriplectic/GENERIC Lie–Poisson + Gilbert damping *is* mathematically identical to **Landau–Lifshitz–Gilbert (LLG)** / real-time spin dynamics (though that's semiclassical/mean-field magnetism, not quantum $J_1\text{–}J_2$ NQS!).

### Cons of Candidate C
- **Fiercely over-competed** by elite JAX/multi-GPU groups (EPFL/Carleo, Trieste/Becca–Viteritti–Rende, Augsburg/Heyl, Berkeley/Lin, Simons `tachys`).
- **Compute mismatch:** Serious $10\times 10$ / kagome runs demand tens to hundreds of GPU-hours.
- **Architectural mismatch** for static $S^z$-basis NQS, X-Ray analytical compiler, and `< 1 µs` AVX-512 CPU inference.
- **No free $SU(2)$ singlet guarantee** without costly irrep basis / projection (already pioneered by Vieijra et al. 2020).
- **Attribution/verification risk:** Even published tables mix variational vs zero-variance-extrapolated numbers (`-0.497676` vs `-0.497715(9)`).

### Only Defensible Way to Keep Candidate C Alive (`CONDITIONAL`, 4.5 / 10)
If `@clean-ideate-lead` still considers Candidate C for backup/ablation, **pivot completely away from $10\times 10$ $J_1\text{–}J_2$ NQS $E/N$**, and instead target:
- **Exact Metriplectic Real-Time Quantum/Semiclassical Spin Dynamics / Landau–Lifshitz–Gilbert (LLG) Neural Integrators + X-Ray Analytical Effective Spin Hamiltonian Downfolding** (e.g., recovering exact $J_1, J_2, J_3$, Dzyaloshinskii–Moriya, and chiral ring-exchange couplings from ab initio / ED trajectories with exact norm & energy/Casimir conservation `< 1e-6`, Lean-certified Cayley–Boris step, and `< 1 µs` AVX-512 rollout for large spin-lattice MD / magnonics!).
- That pivot actually uses *all four* engine pillars honestly — though Candidate A (QEC) and Candidate B (Plasma/MHD) should be scored directly against it before choosing.

---

## 7. Sources & Identifiers

1. **Nomura & Imada (2021)** — *Dirac-type nodal spin liquid revealed by refined quantum many-body solver...*, *Phys. Rev. X* **11**, 031034. `arXiv:2005.14142`, DOI: [10.1103/PhysRevX.11.031034](https://doi.org/10.1103/PhysRevX.11.031034).
2. **Viteritti, Rende, & Becca (2023)** — *Transformer variational wave functions for frustrated quantum spin systems*, *Phys. Rev. Lett.* **130**, 236401. `arXiv:2211.05504`.
3. **Chen & Heyl (2024)** — *Empowering deep neural quantum states through efficient optimization* (**MinSR**), *Nature Physics* **20**, 1476–1481. `arXiv:2302.01941`, DOI: [10.1038/s41567-024-02566-1](https://doi.org/10.1038/s41567-024-02566-1).
4. **Rende, Viteritti, Bardone, Becca, & Goldt (2024)** — *A simple linear algebra identity to optimize large-scale neural network quantum states*, *Commun. Phys.* **7**, 260. `arXiv:2310.05715`, DOI: [10.1038/s42005-024-01732-4](https://doi.org/10.1038/s42005-024-01732-4). Pretrained weights & sweep timings: [huggingface.co/nqs-models/j1j2_square_10x10_05](https://huggingface.co/nqs-models/j1j2_square_10x10_05).
5. **Goldshlager, Abrahamsen, & Lin (2024)** — *A Kaczmarz-inspired approach to accelerate the optimization of neural network wavefunctions* (**SPRING**), *J. Comput. Phys.* **516**, 113351. `arXiv:2401.10190`.
6. **Wu, Carleo et al. (2024)** — *Variational benchmarks for quantum many-body problems* (**V-score**), *Science* **386**(6719), 296–301. `arXiv:2302.04919`, DOI: [10.1126/science.adg9774](https://doi.org/10.1126/science.adg9774).
7. **Wang, He, & Lu (2025/2026)** — *Generalized Lanczos method for systematic optimization of neural-network quantum states*, *Phys. Rev. B* (Feb 2026). `arXiv:2502.01264`.
8. **Rende, Viteritti, Becca, Scardicchio, Laio, & Carleo (2025)** — *Foundation Neural-Networks Quantum States as a Unified Ansatz for Multiple Hamiltonians*, *Nature Commun.* **16**, 7213. `arXiv:2502.09488`. Follow-ups: `arXiv:2609.40209`, `arXiv:2609.37733`.
9. **Sinibaldi, Mello, Collura, & Carleo (2025)** — *Non-stabilizerness of Neural Quantum States*, *Phys. Rev. Research*. `arXiv:2502.09725`.
10. **Duque et al. (2026)** — *One More Time: Revisiting Neural Quantum States from a Reinforcement Learning Perspective* (**PWO**), `arXiv:2607.02292`.
11. **Raikos, Sinibaldi, Rende, Carleo, Becca, & Viteritti (2026)** — *Gapless Nature of Spin Liquid in the $S=1/2$ Kagome Heisenberg Antiferromagnet with Neural-Network Quantum States*, `arXiv:2611.18840` (Nov 13, 2026). Software: [tachys.org](https://tachys.org).
12. **Quantum Many-Body Leaderboard (QMBL):** [qmbl.org](https://qmbl.org).
13. **Vieijra et al. (2020)** — *Restricted Boltzmann Machines for Quantum States with Non-Abelian or Anyonic Symmetries*, *Phys. Rev. Lett.* **124**, 097201. `arXiv:1905.06034`.
14. **Ruhe et al. (2023)** — *Clifford Group Equivariant Neural Networks*, *NeurIPS* 2023.
15. **Schulz, Ziman, & Poilblanc (1996)** — *Magnetic order and disorder in the frustrated quantum Heisenberg antiferromagnet in two dimensions*, *J. Phys. I France* **6**, 675.
16. **Sharma, Sivalingam, Neese, & Chan (2014)** — *Low-energy spectrum of iron-sulfur clusters directly from many-particle quantum mechanics*, *Nature Chemistry* **6**, 927–933. DOI: [10.1038/nchem.2041](https://doi.org/10.1038/nchem.2041).
17. **Wu, Zhang, Fang et al. (2025)** — *Hybrid tensor network and neural network quantum states for quantum chemistry* (**PyNQS**, $\text{Fe}_2\text{S}_2$ `CAS(30e,20o)`), `arXiv:2507.19276`.
18. **GPU-accelerated DMRG $\text{Fe}_4\text{S}_4$ `CAS(54,36)` (`E_ext = -327.2471 Ha`, ORCA + Blackwell/B200, 2026):** `arXiv:2603.xxxxx` `[VERIFY EXACT SUFFIX]`.
19. **Depenbrock, McCulloch, & Schollwöck (2012)** — Kagome DMRG thermodynamic limit `-0.4386(5)`.
20. **Fawzi et al. (2022)** — *Discovering faster matrix multiplication algorithms with reinforcement learning* (**AlphaTensor**), *Nature* **610**, 47–53.
21. **Google DeepMind (2025)** — *AlphaEvolve: A coding agent for scientific and algorithmic discovery*, `arXiv:2506.13131` (Jun 2025).
22. **Moosbauer & Poole (2025)** — *Flip Graphs with Symmetry and New Matrix Multiplication Schemes*, `arXiv:2502.04514` (Feb 2025).
23. **Kauers & Wood (2025)** — *Consequences of the Moosbauer-Poole Algorithms*, `arXiv:2505.05896` (May 2025).
24. **Kauers, Moosbauer, & Wood (2026)** — *Exploiting the Structure in Tensor Decompositions for Matrix Multiplication*, `arXiv:2602.11041` (Feb 2026).
