# Round 1 Scientific Novelty, Impact & SOTA Baseline Red-Teaming Rubric

**Owner:** `ad-r1-sci` (reports exclusively to `@audit-design-lead`)
**Applies To:** `audits/ideation_proposal.md`, `audits/cand_*.md`, and cross-referenced sections of `src/ARCHITECTURE_MATH_SPEC.md` / `src/lean_theorem_spec.md`
**Downstream Consumers:** `clean-ideate-lead`, `math-arch-lead`, and Round 2 handoff archive (sealed from `ad-r2-sci` until post-patch fresh-eyes pass)
**Posture:** Adversarial, falsification-first, zero-rubber-stamp. Default assumption is **NOT novel and baseline-weak** until live evidence proves otherwise.

---

## 0. Hard Audit Rules & Anti-Hallucination Discipline

1. **Zero unverified citations:** Every prior-art paper, arXiv ID, DOI, benchmark score, latency, or parameter count cited in a Round 1 finding (or accepted from a proposal) MUST be verified live via `search_web` during Round 1. Unverified numbers from proposals are automatically tagged `[UNVERIFIED CLAIM]` and escalated to `MAJOR` (or `BLOCKER` if load-bearing for a headline claim or baseline gap).
2. **De-aliasing rule:** Before ruling something "novel," translate every domain-specific buzzword in the proposal back to standard literature terminology (e.g., "Zero-LN Metriplectic Clifford Looped Operator" $\to$ equivariant/geometric-algebra implicit/recurrent ODE/GENERIC network; "Principal-Axis X-Ray Analytical Compiler" $\to$ spectral/PCA pruning + symbolic distillation / lookup compilation; "Cayley rotor" $\to$ Cayley-transform orthogonal/unitary integrator; "equilibrium loop" $\to$ DEQ / damped fixed-point solver). Search under the **standard** terms as well as the proposal's terms.
3. **Component-by-component load check (Metriplectic Clifford v2 — no `548 B` cap):** Under the updated architecture mandate (board `#159`), models are NOT restricted to sub-KB / `548 B` prototypes — capacity may scale (`4 KB`–`2 MB`+) wherever Pareto-optimal vs giant SOTA baselines. For multi-component engines (multi-grade Clifford/GA lift `Cl(3,0)`/`Cl(3,0,1)`/`Cl(1,3)`/`Cl(4,1)`, exact GENERIC bracket + Casimir degeneracy, multi-scale spectral/Fourier or graph/hypergraph coupling, Anderson-accelerated implicit DEQ / adaptive Cayley–Boris integrator, Operator ⊥ Sparse-Routing hybrid gates, Principal-Axis / Schur-Irrep X-Ray distillation, AVX-512 / `sm_90` kernel, triple-kernel Lean 4 proofs), verify whether **each** component solves a real bottleneck in the chosen domain or is decorative/dead weight.
4. **Hard veto rule:** Even a high composite score **cannot** override an open `BLOCKER`. Any unresolved `BLOCKER` caps the Round 1 verdict at `FAIL — REDIRECT/REVISE`.

---

## 1. Live `search_web` Novelty & Prior-Art Falsification Protocol

### 1.1 Execution Procedure (Mandatory in Round 1)
1. Extract the proposal's **exact 1–3 atomic novelty claims**, **target problem instance(s)**, **mathematical mechanism**, and **claimed SOTA delta**.
2. Execute **minimum 8 targeted `search_web` queries**:
   - **3+ domain + method collision queries** (2024–2026 arXiv/journals) using de-aliased terms.
   - **2+ exact-benchmark SOTA leaderboard queries** to capture the newest 2025–2026 record *including post-2025 arXiv preprints*.
   - **2+ engine-primitive collision queries** (Clifford/GA + metriplectic/GENERIC + symbolic distillation + real-time/FPGA/AVX-512 + Lean 4 verification).
   - **1+ negative/counter-evidence query** specifically searching for limitations, failure modes, or null results of the proposed mechanism (e.g., `"Clifford" failure`, `"GENERIC neural network" turbulence limitation`, `"neural decoder" latency bottleneck`).
3. Log every query string, hit date/venue/arXiv ID, and **overlap verdict** (`NONE`, `ADJACENT`, `PARTIAL COLLISION`, `DIRECT COLLISION`) in the Round 1 audit appendix.

### 1.2 Domain-Specific Prior-Art Search Battery

| Domain | Required Live `search_web` Queries (adapt code/grid/model tags to exact proposal) | Known Prior-Art Anchors to Check Against (re-verify live in R1) |
|---|---|---|
| **A. QEC Decoders (Surface / IBM BB qLDPC)** | `1. "bivariate bicycle" OR "gross code" "144, 12, 12" decoder neural OR Clifford OR transformer 2024 2025 2026 arXiv`<br>`2. "Relay-BP" OR "BP+OSD" OR "Ambiguity Clustering" qLDPC circuit-level noise LER latency 2025 2026 arXiv`<br>`3. "AlphaQubit 2" OR "real-time neural decoder" surface code sub-microsecond 2025 2026 arXiv`<br>`4. "belief propagation" symplectic OR Clifford OR "geometric algebra" OR "message passing" qLDPC 2024 2025 2026 arXiv`<br>`5. "neural decoder" "FPGA" OR "ASIC" OR "AVX-512" qLDPC latency worst-case tail 2025 2026` | **IBM BB / gross code** (*Nature* 2024 — verify exact arXiv ID); **Relay-BP** (Müller et al., `arXiv:2506.01779`); **AlphaQubit 2 / AQ2-RT** (`arXiv:2512.07737`); **PyMatching 2** (Higgott); **BP+OSD** (Roffe et al.); **Ambiguity Clustering** (Riverlane); IBM 2026 AI-optimized Relay-BP FPGA/C++ work (verify primary source/arXiv); neural BP / GNN / local-preprocessing BP preprints (2026). |
| **B. Plasma / MHD / Vlasov–Poisson / Hasegawa–Wakatani Closures** | `1. "Clifford" OR "geometric algebra" MHD OR "Vlasov-Poisson" OR "Hasegawa-Wakatani" closure turbulence 2024 2025 2026 arXiv`<br>`2. "metriplectic" OR "GENERIC" neural network "sub-grid" OR "closure" MHD OR plasma 2024 2025 2026 arXiv`<br>`3. "Vlasov-Poisson" OR "MHD" "FNO" OR "SINDy" OR "symbolic" online "a posteriori" closure 2024 2025 2026 arXiv`<br>`4. "The Well" MHD benchmark FNO OR U-Net OR Walrus OR DPOT OR Poseidon 2024 2025 2026 arXiv`<br>`5. "Metriplector" OR "Cayley" energy-conserving neural PDE turbulence 2025 2026 arXiv` | **Clifford Neural Layers** (Brandstetter et al., ICLR 2023); **GCANs** (Ruhe et al., ICML 2023); **GFINNs** (Zhang, Shin & Karniadakis, 2021/2022); **Metriplector** (Oprisa & Toth, `arXiv:2603.29496`); **The Well** (`MHD_64`/`MHD_256`, Polymathic AI 2024–2025); **Hammett–Perkins** Landau-fluid closures; **Dynamic Smagorinsky** (MHD variants); Kraus/Morrison metriplectic MHD/Vlasov brackets; FNO/symbolic online Vlasov–Poisson closures (2024–2026). |
| **C. Frustrated 2D $J_1$-$J_2$ / Kitaev–Heisenberg / $\text{Fe}_4\text{S}_4$ Spin-Cluster NQS** | `1. "J1-J2" Heisenberg "10x10" "0.5" variational energy NQS 2025 2026 arXiv`<br>`2. "SU(2)" equivariant OR "spinor" OR "quaternion" OR "Clifford" neural quantum states 2024 2025 2026 arXiv`<br>`3. "Kitaev-Heisenberg" OR "kagome" OR "triangular" NQS "V-score" ViT-NQS 2024 2025 2026 arXiv`<br>`4. "Fe4S4" OR "iron-sulfur" DMRG OR SHCI OR NQS ground state energy active space 2024 2025 2026 arXiv`<br>`5. "MinSR" OR "SPRING" NQS stochastic reconfiguration "imaginary time" TDVP 2024 2025 2026 arXiv` | **V-score** (Wu, Carleo et al., *Science* 2024); **MinSR** (Chen & Heyl, *Nat. Phys.* 2024); **SPRING** (Goldshlager, Abrahamsen & Lin, 2024); **ViT-NQS** (Viteritti, Rende & Becca, *PRL* 2023, `arXiv:2211.05504`, + 2024–2026 follow-ups); **GCNN** (Roth, Szabó & MacDonald); RVB/fermionic-backflow/foundation NQS (2026); published $\text{Fe}_4\text{S}_4$ DMRG/SHCI benchmarks (verify exact active space!). |
| **D. Exact Bilinear Complexity / Matrix Multiplication Rank** | `1. "matrix multiplication" rank "4x4" OR "3x3" OR "bilinear complexity" 2025 2026 arXiv`<br>`2. "AlphaEvolve" matrix multiplication "48" OR "flip-graph" OR "Kauers" "Moosbauer" 2025 2026 arXiv`<br>`3. "Clifford" OR "geometric algebra" tensor decomposition matrix multiplication rank 2024 2025 2026 arXiv`<br>`4. "matrix multiplication exponent" omega "2.371" 2026 arXiv`<br>`5. "exact bilinear" Lean 4 formal verification matrix multiplication 2024 2025 2026` | **AlphaEvolve** (`arXiv:2506.13131`, 2025 — $4\times 4$ complex rank 48 vs Strassen recursive 49); **Dumas, Pernet & Sedoglavic** (`arXiv:2506.13242`, 2025 — $4\times 4$ non-commutative/rational rank 48); **AlphaEvolve $\omega$ update** (`arXiv:2608.16884`, Aug 2026 — $\omega < 2.371177$); **AlphaTensor** (Fawzi et al., *Nature* 2022); Laderman ($3\times 3$ rank 23); Kauers–Moosbauer flip-graph literature. |

### 1.3 Cross-Cutting Engine-Primitive Queries (Run Regardless of Domain)
- `"Clifford" "metriplectic" OR "GENERIC" neural network 2024 2025 2026 arXiv`
- `"Metriplector" "2603.29496"` (check exact overlap: coupled metriplectic fields + Poisson/metric brackets + stress-energy readout!)
- `"principal axis" OR "SVD" OR "eigenvalue" distill "looped" OR "recurrent" OR "DEQ" closed-form analytical 2024 2025 2026`
- `"Lean 4" "nanoda" OR "lean4checker" formal verification neural OR decoder OR "metriplectic" OR "GENERIC" 2024 2025 2026`

### 1.4 Hard Novelty Kill Criteria (Any Trigger $\implies$ `BLOCKER`)
- **NK-1 (Direct Prior-Art Collision):** A 2024–2026 published paper or arXiv preprint already demonstrates the same core mathematical mechanism on the same (or harder) benchmark with comparable or superior metrics, and the proposal does not cite or strictly advance beyond it.
- **NK-2 (Terminology Rebranding):** De-aliasing shows the "novel" method is algebraically equivalent to an existing method (e.g., complex-valued MLP/quaternion net renamed `Cl+(3,0)` spinor net; damped residual net / DEQ renamed "equilibrium metriplectic loop"; SINDy/polynomial fit renamed "X-Ray analytical compiler"; soft-min/damped BP renamed "gyroscopic decoder") with no strictly new theorem, expressivity, invariant, or asymptotic/hardware property.
- **NK-3 (A-plus-B Soup / Non-Synergistic Combination):** Novelty rests solely on concatenating known pieces (e.g., `Clifford` + `GENERIC` + `Lean 4` + `AVX-512`) without a crisp hypothesis and ablation showing **super-additive** scientific gain from their interaction (not achievable by replacing the core with a standard baseline).
- **NK-4 (Stale Record or Weak Margin Claim):** Proposal claims to "beat SOTA" using an outdated reference (e.g., pre-`Relay-BP` BP+OSD only; pre-`AlphaQubit 2` neural decoder; pre-`MinSR`/`ViT-NQS` energy; pre-`AlphaEvolve` 49-mult $4\times 4$ baseline; `a-priori`-only PDE score), **OR** under the uncapped v2 mandate (`#159`/`#184`) claims only statistical parity / tiny sub-noise improvement while citing "compactness" as an excuse against a much stronger 2025–2026 published baseline.
- **NK-5 (Formal-Verification Novelty Mirage):** Lean 4 proof covers only textbook identities (e.g., skew-symmetry implies energy derivative is zero for continuous ODE, or associativity of `Cl(3,0)`) detached from the actual discrete trained/compiled artifact and claimed as a "breakthrough."

---

## 2. Zero-Strawman SOTA Baseline Audit Protocol

Every baseline table below defines the **minimum non-strawman opponent set** that MUST be matched or beaten apples-to-apples before a proposal passes Round 1. Proposals omitting any tier-1 baseline without a documented, verifiable infeasibility reason trigger a `BLOCKER` (or `MAJOR` if only a secondary variant is missing).

### 2.1 Domain A — QEC Decoders (Surface & IBM Bivariate Bicycle qLDPC)

| Benchmark Axis / Code | Mandatory Tier-1 Baselines (Must Compare) | Required Noise Model & Protocol | Required Metrics (All Must Be Reported) |
|---|---|---|---|
| **Surface Code** (e.g. rotated $d \in \{3,5,7,9,11\}$, rounds $T = d$ or memory $T \gg d$) | `PyMatching 2` (MWPM, Higgott); **correlated MWPM** (if correlated/Y-error noise); `AlphaQubit` / `AlphaQubit 2` (`AQ2-RT`, `arXiv:2512.07737` — cite published curve if retraining exceeds budget, with exact noise-model caveat); `Relay-BP` (`arXiv:2506.01779`). | **`Stim` circuit-level depolarizing noise** (SD6/SI1000 standard) + **at least one realistic non-independent noise test** (correlated two-qubit crosstalk, biased noise, or parameter drift/OOD $p$). Zero phenomenological-only or code-capacity-only headlines! | Logical Error Rate per round ($\epsilon_L$) with Clopper–Pearson/Wilson 95% CI (sufficient shots so $\ge 50$–$100$ logical errors at lowest $p$!), threshold $p_{\text{th}}$, suppression factor $\Lambda = \epsilon_L(d)/\epsilon_L(d+2)$, **median AND `p99`/`p99.9` tail latency** ($\mu$s/cycle, end-to-end incl. syndrome packing), throughput, memory/LUT/FLOPs footprint. |
| **IBM Bivariate Bicycle (BB) qLDPC** (`[[72,12,6]]`, `[[144,12,12]]` gross, and ideally `[[288,12,18]]` scaling check) | **`BP+OSD` / `BP+OSD+CS-10`** (Roffe et al., exact `osd_order` & `max_iter` disclosed); **`Relay-BP`** (`arXiv:2506.01779`, `Relay-BP-5` / published config); **`Ambiguity Clustering`** (Riverlane, if applicable/cited); **best published 2025–2026 neural/preprocessing BP decoder** on BB codes (verify live in R1). | Standard IBM circuit-level BB noise (verify exact `p` grid and rounds $T = d$ matching `arXiv:2506.01779` & IBM *Nature* 2024). Include **single-shot vs multi-round window** specification AND **OOD noise shift** (e.g., drift in $p_Z/p_X$ bias or bad qubits). | Block LER per round & per logical qubit, **decoding convergence / non-convergence rate**, **latency distribution (`p50`, `p99`, `p99.9`, `max` over $\ge 10^5$ shots)** against superconducting cycle time ($\sim 1\ \mu\text{s}$), throughput (shots/s), wall-clock compile/train cost, **exact parity-check syndrome validity (`H e = s mod 2`)**. |

*QEC Strawman Red Flags:* Comparing against plain `BP` without `OSD`/`Relay`; comparing compiled C++/AVX-512 decoder latency against unoptimized Python wrapper latency; claiming "real-time" from **mean** latency or **batched throughput** instead of **single-shot `p99.9` tail latency `< cycle time`**; testing only `[[72,12,6]]` or $d=3,5$ code-capacity noise; omitting correlated/circuit-level noise; hiding `BP` iteration-cap failures.

### 2.2 Domain B — MHD / Vlasov–Poisson / Hasegawa–Wakatani Plasma Turbulence Closures

| Benchmark Axis | Mandatory Tier-1 Baselines (Must Compare) | Required Ground Truth & Protocol | Required Metrics (All Must Be Reported) |
|---|---|---|---|
| **2D/3D MHD Turbulence** (e.g., Orszag–Tang / forced decaying 3D MHD $128^3\text{–}256^3 \to 32^3\text{–}64^3$ LES, OR **`The Well`** `MHD_64`/`MHD_256`) | **No-closure coarse DNS** (floor); **`Dynamic Smagorinsky`** (incl. MHD cross-helicity / magnetic eddy-diffusivity variant); **`FNO`** (2D/3D spectral neural operator, parameter/budget matched); **`Clifford Neural Layers`** (Brandstetter et al., ICLR 2023) / **`GCANs`** (Ruhe et al., ICML 2023); **`GFINNs` / GENERIC** (Zhang et al.) or **`Metriplector`** (`arXiv:2603.29496`); **`SINDy`/symbolic SGS** baseline (if claiming interpretable closed-form discovery); `U-Net`/`DilResNet` (and cite `DPOT`/`Poseidon`/`Walrus` where applicable). | High-res pseudospectral **DNS** with documented dealiasing (2/3 rule), CFL, resolution convergence check (or official **`The Well`** train/val/test splits). Mandatory **OOD tests**: unseen $(Re, Rm)$ (and $\beta$/guide-field), unseen initial conditions, and unseen LES cutoff wavenumber $k_c$ / grid resolution. | **A-posteriori online coupled LES rollout** (NEVER a-priori 1-step stress error alone!) over **$10\times\text{–}100\times$ eddy turnover times**; kinetic & magnetic energy spectra $E_k(k), E_m(k)$ log-error (inertial + dissipative range); relative $L^2$ error vs horizon; **conservation drifts**: total energy $\Delta E/E_0$, cross-helicity $H_c$, magnetic helicity $H_m$, $\nabla\cdot\mathbf{B}$ divergence, **entropy production $\dot{S} \ge 0$ (no unphysical backscatter blow-up)**; single-step LES closure latency ($\mu$s) + speedup over DNS. |
| **Vlasov–Poisson / Hasegawa–Wakatani** | Free-streaming / zero-closure fluid truncation; **`Hammett–Perkins` Landau-fluid closure** (and modern nonlinear kinetic closure if published); **online differentiable `FNO` closure** (trained/coupled in-solver, e.g., 2024–2026 arXiv literature); **`SINDy`/equation-discovery closure**; `Dynamic Smagorinsky` / hyperviscosity (for HW). | High-res phase-space Vlasov–Poisson (1D1V minimum; assess 2D2V feasibility honestly!) or high-res 2D HW DNS. Include **nonlinear saturation regime**, not just linear Landau damping! | **A-posteriori** electric-field / potential energy & enstrophy trajectories, growth/damping rates ($\gamma, \omega_r$), particle/energy/momentum flux (radial transport for HW), Casimir/entropy drift, mass/positivity ($f \ge 0$ if kinetic), OOD collisionality / temperature-ratio / box-size generalization, stability blow-up rate across seeds. |

*Plasma Strawman Red Flags:* Reporting **a-priori** single-step correlation $R^2$ instead of **a-posteriori** coupled LES rollout; stopping rollout before nonlinear turbulent saturation / $< 10$ eddy turnovers; comparing against zero-closure coarse grid or constant-coefficient Smagorinsky only (no Dynamic Smagorinsky / no FNO / no Clifford/GENERIC ablation); hiding blow-up seeds by dropping diverged rollouts; pitching 1D1V linear Landau damping or $64^2$ 2D Orszag–Tang alone as a "fusion breakthrough."

### 2.3 Domain C — Frustrated 2D $J_1$-$J_2$ / Kitaev–Heisenberg / $\text{Fe}_4\text{S}_4$ Spin-Cluster NQS

| Benchmark Axis | Mandatory Tier-1 Baselines (Must Compare) | Required Protocol & Symmetry Rules | Required Metrics (All Must Be Reported) |
|---|---|---|---|
| **2D Square $J_1$-$J_2$ Heisenberg** ($J_2/J_1 = 0.5, 0.55$; $4\times 4, 6\times 6, 8\times 8, 10\times 10$ PBC) | **Exact `ED`** ($4\times 4, 6\times 6$) and published **`DMRG`**; **published `ViT-NQS`** (Viteritti, Rende & Becca, *PRL* 2023 + 2024–2026 symmetry-projected records); **`GCNN`** (Roth, Szabó & MacDonald); **`CNN` / `ResNet` / `RBM+PP` / `AR-NQS`** trained with **`MinSR`** (Chen & Heyl, *Nat. Phys.* 2024) and/or **`SPRING`** (Goldshlager et al., 2024). **Must cite exact published `E/N` record on $10\times 10$, $J_2/J_1=0.5$** (re-verified live in R1!). | Same lattice geometry, boundary conditions, $S_z = 0$ sector, **exact symmetry projection disclosed** ($C_{4v}$ + translation + spin-flip + $SU(2)$), **same optimizer** (`MinSR`/`SPRING`) tested in ablation (don't compare `Adam`-crippled baseline vs `MinSR` candidate!). Explicitly track MCMC equilibration, acceptance rate, autocorrelation $\tau_{\text{int}}$, and independent chains. | Variational energy per site **$E/N \pm \sigma_E$** (exact MC standard error accounting for $\tau_{\text{int}}$!), energy variance $\mathrm{Var}[E]/N$, **V-score** (Wu et al., *Science* 2024 — verify exact formula normalization!), $\Delta E = E - E_{\text{SOTA}}$ in units of $10^{-4} J_1$ / $\sigma_E$, $\langle \mathbf{S}^2 \rangle$ (singlet leakage check), spin/dimer structure factors $S(\mathbf{k}), D(\mathbf{k})$, GPU-hours + total MC samples $N_s$ to reach target `E/N`. |
| **Kitaev–Heisenberg / Kagome / Triangular $J_1$-$J_2$** | Exact `ED` (small clusters), `DMRG`, published **`ViT-NQS` / `GCNN` / RVB+backflow** (2024–2026), exact Kitaev point analytical check (Majorana solution). | Specify exact bond-dependent anisotropy / spin-orbit angles, cluster torus geometry & aspect ratio, topological sector handling. | Same `E/N ± σ_E`, `Var[E]`, **V-score**, Wilson-loop / flux expectation $\langle W_p \rangle$ (for Kitaev), GPU-hours to parity. |
| **$\text{Fe}_4\text{S}_4$ / $\text{Fe}_2\text{S}_2$ Active-Space Clusters** | Published **`DMRG`**, **`SHCI`**, **`FCI`/ED** (small active space), published **ab-initio/spin NQS** benchmarks (exact active space e.g. `(54e,36o)` vs effective Heisenberg-double-exchange model MUST be explicitly distinguished!). | **Zero conflation** between full electronic active-space Hamiltonian and simplified 4-spin effective Heisenberg cluster! Document basis set, integrals source, exact `S_z`/`N_e` sector. | Total energy $E \pm \sigma_E$ (in $E_h$ and $\Delta E$ in **$mE_h$**, checking chemical accuracy $1.6\ mE_h$ only when justified), **V-score**, spin-gap / excited-state splittings, GPU-hours vs DMRG bond-dimension $M$ cost curve. |

*Quantum Spin / NQS Strawman Red Flags:* Stopping at $4\times 4$ or $6\times 6$ only (solved by ED!); comparing against `RBM` from 2017 or `Adam`-only CNN while omitting `ViT-NQS` / `GCNN` / `MinSR` / `SPRING`; failing to report $\tau_{\text{int}}$-corrected $\sigma_E$ or comparing energies differing by $< 2\sigma_E$ as "beats SOTA"; conflating an effective 4-spin toy Hamiltonian with full ab-initio $\text{Fe}_4\text{S}_4$; comparing wall-clock against CPU `ED` while hiding 2024–2026 GPU `MinSR` records (or under-budgeting 2–5 H100-hr training against 50–200 GPU-hr published records without declaring budget-matched comparison!).

### 2.4 Domain D — Exact Bilinear Complexity / Matrix Multiplication Rank

| Benchmark Instance | Mandatory Tier-1 Baselines (Must Compare) | Required Exactness Protocol | Required Metrics |
|---|---|---|---|
| **Small matrix multiplication tensors** ($3\times 3$, $4\times 4$, rectangular $\langle n, m, p \rangle$) & **asymptotic $\omega$** | Strassen recursive (`49` for $4\times 4$); **`AlphaTensor`** (Fawzi et al., *Nature* 2022); **`AlphaEvolve`** (`arXiv:2506.13131` — $4\times 4$ complex rank 48); **Dumas–Pernet–Sedoglavic** (`arXiv:2506.13242` — $4\times 4$ non-commutative/rational rank 48); **Laderman** (`23` for $3\times 3$); Kauers–Moosbauer flip-graph SOTA table (verify live in R1); asymptotic bound **$\omega < 2.371177$** (`arXiv:2608.16884`). | **Exact algebraic field/ring MUST be fixed and matched** ($\mathbb{F}_2$, $\mathbb{Z}$, $\mathbb{Q}$, $\mathbb{R}$, $\mathbb{C}$; commutative vs non-commutative!). Zero floating-point approximate rank claims (must be distinguished as **border rank** or rejected!). Exact coefficient verification in `Lean 4` / exact CAS (`SymPy`/rational arithmetic). | Exact tensor rank $R$ (strictly `<` SOTA record over the **same** ring!), coefficient bit-length/height, additive complexity (# of additions/subtractions), numerical stability constant (growth factor if intended for real/complex compute), wall-clock discovery GPU-hours & reproduction success rate across seeds. |

*Bilinear Strawman Red Flags:* Claiming $4\times 4$ rank 48 over $\mathbb{C}$ beats Strassen while ignoring `AlphaEvolve` (2025) & Dumas–Pernet–Sedoglavic (2025); mixing $\mathbb{F}_2$ rank (mod 2) with characteristic-0 ($\mathbb{Z}/\mathbb{Q}/\mathbb{R}$) rank; reporting floating-point residual $10^{-6}$ as an "exact" decomposition; proposing an overnight `$50` moonshot to break $3\times 3$ rank 23 over $\mathbb{Q}/\mathbb{R}$ without a mathematically justified structural advance over flip-graph search.

---

### 2.5 Universal Apples-to-Apples Parity & Ablation Checklist

Every proposal MUST pass ALL six parity checks (scored individually in Section 4):

- [ ] **P1. Parameter / Capacity Parity:** Proposed model and neural baselines matched within **$\pm 15\%$** parameters/FLOPs, **OR** full Pareto frontier (accuracy vs params & latency) pre-registered.
- [ ] **P2. Training / Optimization Budget Parity:** Identical wall-clock GPU-hours, sample/shot budget, and optimizer family/steps across candidate and re-run baselines — **and total compute (data gen + training + baselines + ablations + $\ge 5$ seeds + OOD) fits strictly inside the overnight hard cap (`<= $50` H100)** with explicit hourly arithmetic! (Published SOTA numbers requiring $> \$50$ are reported separately as *reference records*, never silently dropped or mislabeled as budget-matched.)
- [ ] **P3. Tuning Fairness:** Equal hyperparameter search budget (number of trials, validation split) for candidate and strong baselines — NO hand-tuned candidate vs default-hyperparameter library baseline.
- [ ] **P4. Evaluation & Hardware Boundary Parity:** Identical test split/seeds, precision (`fp32`/`bf16`/`fp64`), batch size (`B=1` for real-time tail latency!), GPU/CPU SKU, compiler flags, and **identical timing boundary** (including host-device transfers, preprocessing/syndrome extraction, and postprocessing/projection).
- [ ] **P5. One-by-One Component Attribution Ablation Matrix:** Pre-registered ablations isolating EVERY claimed v2 innovation:
  1. Remove multi-grade Clifford / GA lift (`Cl(3,0)`/`Cl(3,0,1)`/`Cl(1,3)`/`Cl(4,1)`/`Cl+(3,0)`) $\to$ matched plain vector / real / complex linear layer
  2. Remove metriplectic / GENERIC bracket (Poisson + PSD metric + Casimirs) $\to$ unconstrained residual MLP / operator of same width
  3. Remove adaptive rational Cayley–Boris integrator $\to$ Euler / RK4 / exponential-map step (testing drift & singularity)
  4. Remove Zero-LN / Anderson-accelerated implicit equilibrium loop $\to$ LayerNorm + fixed-depth unrolled network ($K = 3, 8, 16, 32$)
  5. Remove multi-scale spectral/Fourier, graph/hypergraph coupling, or Operator ⊥ Sparse-Routing hybrid gate (for each included) $\to$ local/dense baseline
  6. Remove Principal-Axis / Schur-Irrep X-Ray distillation $\to$ raw looped operator (testing accuracy retention, compression ratio, & invariance parity)
  7. Remove AVX-512 / fused `sm_90` kernel $\to$ compiled PyTorch/`torch.compile`/C++ reference (isolating algorithmic vs systems speedup!)
- [ ] **P6. Pre-Registered Baseline Failure Guard:** If a baseline fails to train or diverges, diagnose & document why before declaring victory — never cite a crashed/diverged baseline as a win.

---

## 3. High-Impact & 100% Objective Verifiability Gate

### 3.1 Pre-Registration & Statistical Rigor Gate
- [ ] **Primary endpoint** is ONE single, quantitative, unambiguously defined metric (e.g., $\epsilon_L$ at fixed `p99.9 < 1.0 µs`, a-posteriori rollout $L^2$ error at $t = 50\tau_e$, or $E/N$ with $\tau_{\text{int}}$-corrected $\sigma_E$ at matched GPU-hrs) with an exact **numerical pass threshold** (no "comparable", "significantly better", "substantially faster").
- [ ] **Secondary endpoints** (invariants, OOD generalization, latency, X-Ray compression, Lean 4 theorem count/depth) are cleanly separated from the primary endpoint so secondary wins cannot disguise primary failure.
- [ ] **Explicit Falsification / Kill Condition:** Proposal explicitly writes: *"Our central claim is FALSIFIED if `<metric X>` does not beat `<strongest baseline Y>` by at least `<margin Δ>` with `<statistical test, p < 0.01 or non-overlapping 95% CI across n ≥ 5 independent seeds>` under `<exact budget/protocol>`."*
- [ ] **Effect size & variance floor:** Minimum meaningful delta $\Delta$ exceeds seed-to-seed noise and MC/shot-sampling error by $\ge 3\times$ (no declaring victory inside noise bars!).
- [ ] **Raised SOTA-Crushing Margin Bar (`#159` / `#184`):** Because v2 is **no longer artificially handcuffed to `548 B`**, the bar for novelty and headline impact is **raised**, not lowered: target a **decisive, unmistakable margin** over the strongest 2025–2026 published SOTA (strictly beating accuracy/LER/rollout/`E/N` by a wide gap beyond noise bars, **or** matching/beating SOTA accuracy with a verified **10×–1,000×** footprint/latency/`p99.9`/conservation breakthrough unattainable by prior methods). "Parity with smaller weights" while losing to SOTA is insufficient (`BLOCKER` if pitched as a breakthrough).
- [ ] **Anti-Cherry-Picking:** All random seeds, worst-case seeds, and failed/diverged runs pre-committed to be reported; test/OOD sets sealed until architecture & hyperparameters freeze.

### 3.2 Impact, Venue-Grade Scope & Anti-Toy Gate
- [ ] **Venue-Grade Problem Scale:** Problem instance is taken seriously by domain reviewers (*Nature* / *Science* / *PRL* / *JCP* / *Quantum* / *NeurIPS* / *ICML* / *PoP*) — explicitly NOT a solved toy (reject e.g. $d=3$ code-capacity surface code alone; $4\times 4$ $J_1$-$J_2$ alone; 1D linear Landau damping alone; $64^2$ 2D advection alone; `10`-step rollout).
- [ ] **Non-Obvious Consequence:** If the hypothesis holds, what concrete scientific capability, theorem, physical insight, or hardware deployment unlocks that **no existing 2024–2026 method** provides?
- [ ] **Engine-to-Domain Fit Audit (v2 Pillars):** Rate whether **each** engine pillar is genuinely *essential* vs *forced*:
  - Multi-grade Clifford / GA lift (`Cl(3,0)` / `Cl(3,0,1)` / `Cl(1,3)` / `Cl(4,1)` / `Cl+(3,0)`)
  - Exact GENERIC / metriplectic bracket (reversible + PSD dissipative + Casimir degeneracy)
  - Adaptive Cayley–Boris integrator & Anderson-accelerated implicit equilibrium loop (fixing `K=3→32` drift)
  - Multi-scale spectral/graph/hypergraph coupling & Operator ⊥ Sparse-Routing hybrid gate (where discrete sharpness matters)
  - Principal-Axis / Schur-Irrep X-Ray distillation (no artificial `548 B` cap — target `4 KB`–`2 MB` Pareto win + closed-form law extraction)
  - Triple-kernel Lean 4 formal proof (`lean` + `nanoda` + `lean4checker`/`lean4lean`) + bare-metal AVX-512 / fused `sm_90` kernel
  *Rule:* If $\ge 3$ of the 6 core engine pillars are irrelevant/awkward in the chosen domain, flag `MAJOR` (weak architecture-problem fit) or `BLOCKER` (if the proposal's core novelty pitch relies on unused pillars!). Also flag `MAJOR` if the proposal artificially caps capacity at `548 B` when losing to SOTA as a result.
- [ ] **Compute & Overnight Feasibility Check (`<= $50` H100 Cap):** Itemized GPU-hour arithmetic covers **(a)** DNS/`Stim`/integral data generation, **(b)** candidate training $\times \ge 5$ seeds, **(c)** EVERY tier-1 baseline $\times \ge 5$ seeds + equal tuning, **(d)** ALL 6 ablations, **(e)** OOD sweeps & tail-latency profiling, and **(f)** safety margin ($\ge 20\%$). Unaccounted compute or unrealistic overnight runtime $\implies$ `MAJOR` or `BLOCKER`.

### 3.3 Zero-Hype & Claim-to-Evidence Discipline Checklist
Flag every occurrence of overstated, ambiguous, or unfalsifiable language:

| Suspect Phrase / Pattern | Required Audit Action |
|---|---|
| `"solves"`, `"breaks the barrier"`, `"first-ever"`, `"unprecedented"` | Require exact scoped quantifier + live `search_web` proof of no prior art, OR rewrite conservatively (`MAJOR`/`MINOR`). |
| `"real-time"` / `"sub-microsecond"` | Require **single-shot `B=1` `p99.9` tail latency** `<` hardware cycle time including I/O/syndrome packing (`BLOCKER` if only mean/batched GPU latency!). |
| `"exact conservation"` / `"exact invariance"` | Distinguish **exact algebraic theorem** (Lean 4 over $\mathbb{R}/\mathbb{Q}$) vs **floating-point implementation tolerance** (state exact worst-case drift over full rollout in `fp32`/`fp64`; `MAJOR` if conflated). |
| `"provably correct"` / `"Lean 4 certifies the AI model"` | Verify whether Lean 4 proves properties of the **actual deployed discrete step/compiled closure** vs an abstract toy continuous ODE (`BLOCKER` if headline overclaims scope of formal proof!). |
| `"beats AlphaQubit / Relay-BP / ViT-NQS / FNO"` | Verify exact noise model / lattice / resolution / budget parity (`BLOCKER` if apples-to-oranges comparison masked as a direct win!). |
| `"chemical accuracy"` ($\text{Fe}_4\text{S}_4$) / `"fusion-relevant"` (plasma) | Verify actual active-space vs effective-model scope, or actual nonlinear kinetic/3D-MHD regime vs toy 2D/1D reduction (`MAJOR`/`BLOCKER`). |

---

## 4. Round 1 Scoring Matrix, Finding Taxonomy & Output Template

### 4.1 Weighted Rubric Matrix (0–5 per Axis; Any Unresolved `BLOCKER` Caps Verdict at `FAIL`)

| Axis | Weight | 0–1 (Fail) | 3 (Borderline / Revise) | 5 (Publication-Grade) |
|---|---|---|---|---|
| **1. True Novelty vs 2024–2026 SOTA** | 25% | Direct collision or rebranding | Incremental delta; partial prior-art overlap | Verified open gap after $\ge 8$ live queries; crisp, irreducible mechanism |
| **2. Zero-Strawman SOTA Baselines** | 25% | Missing tier-1 baselines / apples-to-oranges | Tier-1 baselines listed, minor parity gaps | All tier-1 baselines included with matched capacity, budget, tuning, & `B=1` protocol |
| **3. Scientific Impact & Anti-Toy Scale** | 15% | Solved toy benchmark; hype-driven | Credible mid-scale benchmark; modest impact | Venue-grade instance unlocking real capability/insight if hypothesis holds |
| **4. Engine-to-Domain Fit & Ablations** | 15% | $\ge 3$ pillars bolted-on; no component isolation | Most pillars useful; partial ablation plan | Every pillar load-bearing + full 6-way one-by-one ablation matrix |
| **5. Objective Verifiability & Falsifiability** | 10% | Vague goals; no kill criterion; hype | Thresholds set; minor CI/seed gaps | Single pre-registered primary metric, exact $\Delta$, $\ge 5$ seeds, sharp falsification rule |
| **6. Budget & Scope Realism (`<= $50` H100)** | 10% | Exceeds `$50` or uncosted DNS/baselines | Tight (`$40–$50`), thin margin | Itemized `< $40` total incl. data gen, baselines, ablations, seeds, & 20% buffer |

**Overall Round 1 Gate Decision Rules:**
- **`PASS`:** Weighted score $\ge 4.0/5.0$, **0 `BLOCKER`s**, $\le 2$ `MAJOR`s (minor clarifications only), every tier-1 baseline & citation live-verified.
- **`CONDITIONAL PASS — REVISE`:** Weighted score $3.0\text{–}3.99/5.0$, **0 `BLOCKER`s** OR fixable `BLOCKER`s with concrete rewrite paths (no fundamental domain pivot required). Must re-verify fixes before Round 2.
- **`FAIL — REDIRECT / KILL`:** Weighted score $< 3.0/5.0$, **OR** any unfixable `BLOCKER` (`NK-1`/`NK-2` direct collision or rebranding, impossible SOTA target on `<= $50` budget, fundamentally toy scope, or missing core engine fit).

### 4.2 Severity Taxonomy

| Severity | Definition | Gate Effect | Typical Fix Owner |
|---|---|---|---|
| **`BLOCKER`** | Invalidates the proposal's novelty, benchmark credibility, SOTA claim, feasibility, or falsifiability (e.g., direct 2024–2026 collision; missing tier-1 baseline; apples-to-oranges comparison; toy-only benchmark; impossible `<= $50` budget; false/unverified load-bearing SOTA number; overclaimed Lean 4 / "real-time" guarantee). | **Hard veto** — MUST be resolved at root cause before Round 2 sign-off / any H100 spend. | `clean-ideate-lead` (domain/scope/baselines/novelty/claims) or `math-arch-lead` (math mechanism/ablation/Lean theorem alignment) |
| **`MAJOR`** | Seriously weakens reviewer defensibility or statistical power without fatally killing the core idea (e.g., missing secondary ablation, incomplete tuning parity, missing OOD regime, imprecise statistical test/shot count, minor scope creep or uncosted baseline variance, hype wording needing tightening, 1–2 weakly justified engine pillars). | Must be patched in Round 1 revision or explicitly downgraded/scoped out with written justification. | `clean-ideate-lead` or `math-arch-lead` |
| **`MINOR`** | Editorial precision, missing citation metadata, clarifying table columns, minor notation consistency, secondary plot/diagnostic requests. | Recommended patch; does not block Round 2. | `clean-ideate-lead` or `math-arch-lead` |

### 4.3 Structured Finding & Fix-Directive Template (Used in Round 1 Report)

Every Round 1 audit output MUST use this exact template so `clean-ideate-lead` and `math-arch-lead` can execute surgical, trackable fixes:

```markdown
# Round 1 Scientific Novelty & SOTA Audit — `<Proposal Title / Candidate>`

- **Auditor:** `ad-r1-sci` -> `@audit-design-lead`
- **Target Files Audited:** `audits/ideation_proposal.md` (+ `audits/cand_*.md`, exact commit/mtime)
- **Date / Search Cutoff:** `<UTC date>`
- **Verdict:** `PASS | CONDITIONAL PASS — REVISE | FAIL — REDIRECT / KILL`
- **Weighted Score:** `X.XX / 5.00` | **Counts:** `B` BLOCKER / `M` MAJOR / `m` MINOR

## A. Rubric Scorecard
| Axis | Weight | Score (/5) | Weighted | Key Reason |
|---|---|---|---|---|
| ... | ... | ... | ... | ... |

## B. Candidate Comparison Snapshot (if multi-candidate)
| Candidate | Novelty Collision Risk | Tier-1 SOTA Gap Realism (`<= $50`) | Engine Fit (pillars/6) | Anti-Toy Venue Fit | Rank |
|---|---|---|---|---|---|

## C. Live `search_web` Prior-Art Log (`>= 8` queries)
| # | Exact Query String | Key Hits (Author, Year, Venue / arXiv ID) | Verified Claim / Number | Overlap Verdict (`NONE/ADJACENT/PARTIAL/DIRECT`) |
|---|---|---|---|---|

## D. Zero-Strawman Baseline Parity Audit Table
| Baseline | Tier | Present in Proposal? | Params Matched? | Budget Matched? | Tuning Fair? | Eval/HW Parity? | Status / Gap |
|---|---|---|---|---|---|---|---|

## E. Itemized Findings & Fix Directives (Ordered: BLOCKER -> MAJOR -> MINOR)

### [R1-SCI-001] `<SHORT IMPERATIVE TITLE>`
- **Severity:** `BLOCKER | MAJOR | MINOR`
- **Category:** `NOVELTY | BASELINE | PARITY | ANTI-TOY | FALSIFIABILITY | ENGINE-FIT | BUDGET | HYPE | CITATION`
- **Owner:** `clean-ideate-lead | math-arch-lead`
- **Location:** `<file path §section / quoted line>`
- **Quoted Claim:** `"> exact quote from proposal"`
- **Evidence / Live Citation:** `<verified arXiv ID / URL / exact SOTA number / arithmetic>`
- **Failure Mode (Why Reviewers Reject It):** `<1–3 ruthless sentences>`
- **Exact Fix Directive:** `<concrete, checkable edit — exact baseline/metric/query/equation/rewrite/threshold to add or drop>`
- **Re-Verification Test (for Round 1 patch check & Round 2):** `<exact binary check confirming root-cause fix>`

## F. Mandatory Claim-Tightening / Rewrite Table (if any hype found)
| Original Wording | Problem | Approved Scoped Replacement |
|---|---|---|
```
