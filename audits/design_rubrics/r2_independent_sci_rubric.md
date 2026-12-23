# Round 2 Independent Fresh-Eyes Re-Audit Rubric & `GO / NO-GO` Decision Protocol
**Role:** `ad-r2-sci` — Novelty, Prior-Art, Scientific Rigor & Claim-Calibration Gatekeeper  
**Reporting Authority:** `@audit-design-lead`  
**Audited Targets (Round 2):** `audits/ideation_proposal.md` and `src/ARCHITECTURE_MATH_SPEC.md` (plus any formal Lean modules/specs and Round 1 artifacts explicitly referenced in Pass B)  
**Gate Power:** Binary `GO / NO-GO` authorization prior to paid H100 compute spend  
**Status:** Pre-registered Phase 1 rubric (updated per directives `#159`/`#184`: unleashed v2 capacity, raised 2025–2026 SOTA-crushing bar; authored prior to reading Round 1 findings, patches, or proposals)

> **Directive `#159`/`#184` Policy Note (No `548 B` Handcuff):** Do **not** impose any artificial `548 B` (~500-bit / 137-float) size cap. Architecture v2 may scale cleanly (e.g., `4 KB`–`2 MB`, still `10×–1,000×` leaner/faster than giant baselines) with full multi-grade Clifford, GENERIC, spectral/graph, DEQ/Cayley–Boris, hybrid routing, and Principal-Axis / Schur-Irrep distillation machinery — **provided every component is mathematically justified, isolated by ablation, honestly cost-accounted, and delivers a decisive, statistically unmistakable margin over real 2025–2026 published SOTA.**

---

## 0. Independence & Quarantine Charter

1. **Zero Round 1 Contamination:** `ad-r2-sci` does not read, comment on, draft, or participate in Round 1 reviews or patch authoring. All Round 1 records remain unread until Pass A of Round 2 is frozen.
2. **No Sunk-Cost or Schedule Deference:** Elapsed wall time, team enthusiasm, patch effort, or prior auditor sign-offs carry zero weight. Only verified mathematical, empirical, and bibliographic evidence can clear a gate.
3. **Strict Burden of Proof:** *Unverified = FAIL.* Any claim, SOTA number, citation, theorem mapping, baseline parity assertion, or Round 1 closure that cannot be independently verified from primary text, code, or primary literature fails its check until proven.
4. **File & Scope Discipline:** This rubric governs read-only auditing of `audits/ideation_proposal.md`, `src/ARCHITECTURE_MATH_SPEC.md`, linked formal artifacts, and primary external sources; `ad-r2-sci` does not patch the proposal or spec itself.

---

## 1. Fresh-Eyes Independence & Anti-Rubber-Stamp Protocol

Round 2 executes in **strictly sequential, quarantined passes**. Merging Pass A and Pass B invalidates the audit and requires restarting Pass A on untouched sections.

### 1.1 Pass A — Blind First-Principles Audit (BEFORE reading Round 1 fix list)

**Inputs allowed in Pass A:**
- Patched `audits/ideation_proposal.md`
- Patched `src/ARCHITECTURE_MATH_SPEC.md`
- Direct formal specs / Lean files cited by those two documents (if present)
- Fresh primary literature via blind `search_web` (Section 2)

**Inputs strictly forbidden during Pass A:**
- Round 1 audit reports, Round 1 issue trackers, diff hunks / changelogs, author rebuttals, or "what we fixed" summaries.

**Procedure:**
1. **Reconstruct from scratch:** Write a concise neutral summary of (a) the exact problem statement, (b) the core claimed contribution / mechanism, (c) the mathematical formulation & load-bearing assumptions, (d) the proposed experiments, baselines, datasets, and metrics, and (e) the proposed Lean formalization scope — purely from the patched documents.
2. **Run blind `search_web` novelty & SOTA verification** (Section 2).
3. **Build the Claim-to-Evidence & Falsifiability Traceability Matrix** (Section 3.1), **Baseline Parity Checklist** (Section 3.2), and **Lean-to-System Fidelity Gap Table** (Section 3.3).
4. **Cross-document consistency audit (`ideation_proposal.md` ↔ `ARCHITECTURE_MATH_SPEC.md`):** Verify 1:1 alignment on:
   - Claim wording, scope quantifiers, and headline numbers/targets
   - Mathematical notation, definitions, objective functions, constraints, and boundary conditions
   - Exact algorithm executed at train/eval time vs idealized object analyzed in theory/Lean
   - Assumptions (explicit AND implicit: convexity, smoothness, i.i.d., stationarity, exact gradients, bounded norms, noiseless observations, oracle access, asymptotic limits)
   - Dataset versions, splits, preprocessing, evaluation metrics, baseline identities, compute budgets, and seed/CI protocol
5. **Assumption-Inversion & Adversarial Failure Hunt:** For each load-bearing assumption or claimed gain, ask:
   - *If this assumption fails slightly in the real H100 regime, does the claim degrade gracefully or collapse completely?*
   - *What is the simplest trivial/degenerate explanation (more compute, better tuning, extra regularization, lucky split, implicit leakage, optimizer tweak, capacity increase, hidden DEQ/Anderson NFE iterations, bug in baseline) that reproduces the predicted gain without the novel mechanism?*
   - *Does the math remain valid at edge cases ($N=1$, zero gradient, ties, rank deficiency, non-convexity, finite precision, distribution shift, extreme hyperparameters, non-contractive fixed-point Jacobians)?*
   - *Could the experiment succeed on the primary metric while falsifying the paper's stated mechanism?*
6. **Architecture v2 Component Justification & Anti-Bloat Audit (Directive `#159`/`#184`):** For every enabled v2 component — no `548 B` ceiling applies (`4 KB`–`2 MB` allowed when justified), so instead audit **necessity, symmetry match, and honest accounting**:
   - **Multi-grade Clifford / Geometric Algebra (`Cl(3,0)`, `Cl(3,0,1)`, `Cl(1,3)`, `Cl(4,1)`):** Is the chosen signature/grade structure mathematically forced by the target domain's symmetries (Euclidean, projective, Lorentz, conformal), rather than decorative complexity? Is it benchmarked against standard matrix/orthogonal/equivariant baselines at equal parameter and FLOP budgets?
   - **Exact GENERIC Brackets (Poisson + PSD Metric + Casimir/Degeneracy):** Do the degeneracy conditions ($L \nabla S = 0$, $M \nabla E = 0$) and metric PSDness hold strictly for the *learned, discrete* operator (not only in continuous prose)?
   - **Multi-Scale Spectral/Fourier + Non-Local Graph/Hypergraph Coupling:** Is non-local coupling justified by true long-range interactions in the target domain, and isolated against matched-receptive-field FNO/GNO/MPNN/hypergraph baselines?
   - **Implicit Equilibrium / Anderson-DEQ / Adaptive Cayley–Boris Integrators:** Is `K_train → K_test >> K_train` drift elimination tested quantitatively, are convergence/implicit-differentiation stability conditions pre-registered (no silent divergence or exploding residuals), and is **total solver NFE / Anderson iteration cost** counted honestly inside compute & latency parity?
   - **Operator $\perp$ Sparse-Routing Hybrid Gates:** Are Operator-only, Sparse-only, Hybrid, and a capacity-matched standard MoE/gated baseline all pre-registered so the claimed orthogonality/synergy is falsifiable?
   - **Principal-Axis / Schur-Irrep X-Ray Distillation:** Are extracted closed-form laws/invariants validated out-of-distribution (ruling out post-hoc coordinate overfitting) and compared against standard SVD / sparse-ID / SINDy / symbolic baselines?
7. **Freeze Pass A Findings:** Record every standalone Pass A defect with unique ID (`R2-PA-##`), severity (`BLOCKER` / `MAJOR` / `MINOR`), exact `file:line` quote, failure mechanism, affected claim ID, and concrete falsifying/fix requirement. Lock Pass A in the final report **before** opening any Round 1 material.

### 1.2 Pass B — Round 1 Closure & Regression Cross-Check (AFTER Pass A is frozen)

**Only after Pass A is frozen**, open Round 1 audit outputs, the Round 1 fix list, and (if available) patch diffs.

For **every** Round 1 `BLOCKER` and `MAJOR` item, execute all four closure tests:
1. **Root-Cause Test (Not Cosmetic Rewording):** Did the patch eliminate the underlying flaw in the method, math, baseline, experiment, metric, or formal theorem — or did it merely soften adjectives, bury a caveat in a footnote, add hand-waving prose ("we will carefully check..."), or rename the flaw?
2. **Scope-Honesty Test (No Dodge / Goalpost Shift):** If the patch fixed an issue by narrowing the claim or switching baselines/metrics/theorems, (a) is the narrowed claim still novel and publishable, (b) were *all* downstream headline/abstract/intro/table references updated consistently, and (c) did the narrowing silently remove the reason to run paid H100 compute?
3. **Shifted-Defect Test:** Did fixing defect X introduce or expose a new flaw Y (e.g., adding a constraint that breaks convergence, adding a baseline that introduces unfair tuning, tightening a Lean lemma until it only covers a trivial case, shifting the core claim onto an untested assumption)?
4. **Evidence-of-Fix Test:** Can Pass A independently confirm the fix directly in the patched text/spec/citations without trusting the author's description of the fix?

Also check:
- **Downgrade Audit:** Flag any Round 1 `BLOCKER` reclassified to `MAJOR`/`MINOR`, or `MAJOR` reclassified to `MINOR`/`WONTFIX`, and independently adjudicate whether the original severity stands.
- **Unaddressed / Silent Omission Check:** Verify that the set of Round 1 `BLOCKER`/`MAJOR` IDs is exhaustively accounted for (zero skipped items).
- **Regression Check:** Verify every patch edit touched only consistent downstream locations and created zero internal contradictions.

### 1.3 Severity Definitions

| Severity | Definition | Gate Impact |
| :--- | :--- | :--- |
| **`BLOCKER`** | Fatal or gate-breaking defect in novelty, SOTA parity, claim validity, mathematical/formal soundness, causal identifiability, leakage/validity, falsifiability, or unclosed R1 `BLOCKER`. Paid H100 spend cannot be scientifically justified while this remains open. | Automatic **`NO-GO`** |
| **`MAJOR`** | Material defect weakening scientific defensibility, baseline fairness, mechanism isolation, theory-to-code fidelity, statistical power, scope calibration, or unclosed R1 `MAJOR` that risks wasting H100 compute or producing an unpublishable/misleading result. | Automatic **`NO-GO`** |
| **`MINOR`** | Non-load-bearing clarity, formatting, exposition, secondary citation polish, or optional auxiliary check that does not affect novelty, fairness, validity, falsifiability, formal soundness, or H100 experimental decisions. | Logged for fix; does **not** block `GO` |

### 1.4 Anti-Rubber-Stamp Rules (Explicitly Prohibited Rationales)

`ad-r2-sci` MUST **reject** all of the following as justification for closing a defect or granting `GO`:
- *"The author promises to tune/verify/check this during or after the H100 run."* (Must be pre-registered and resolved **before** compute.)
- *"This is a standard assumption in the literature."* (Must verify whether it actually holds in the claimed architecture/benchmark and whether the claim is scoped to it.)
- *"The wording was hedged with 'may', 'potentially', or 'we aim to'."* (Hedging prose does not repair a flawed baseline, missing ablation, or broken derivation.)
- *"A similar paper got accepted without this baseline/ablation."* (Not a scientific validity standard; SOTA and rigor bars only rise.)
- *"The Lean proof compiles, so the theory is sound."* (A compiling Lean theorem can be vacuous, trivial, prove a surrogate unrelated to the implemented algorithm, or smuggle extra axioms/`sorry`.)
- *"Pass 1 already signed off on the surrounding section."* (Pass A re-evaluates end-to-end independently.)
- *"The H100 experiment is quick / already queued / cheap relative to the project."* (Binary gate applies strictly to scientific validity.)

---

## 2. Independent Blind `search_web` Novelty & SOTA Cross-Check

### 2.1 Blind Query Design Principle

Formulate **all** initial `search_web` queries strictly from the **underlying mathematical object, algorithmic operation, problem setting, and benchmark task** extracted in Pass A Step 1 — **never** by echoing the proposal's own coined terminology, acronyms, citations, or Round 1's query list. This prevents inheriting citation bubbles or keyword blind spots.

### 2.2 Mandatory Query Families (Minimum 6 Independent Families, ≥ 2–3 Phrasings Each)

| Family | Objective | Required Coverage |
| :--- | :--- | :--- |
| **Q1. Core Mechanism Equivalence** | Detect exact or near-exact prior methods using alternative/standard terminology. | Query generic functional descriptions across ML, stats, optimization, control, geometric physics, and applied math — explicitly covering Clifford/Geometric Algebra neural nets (`Cl(3,0)`/`PGA`/`CGA`/Lorentz), GENERIC/metriplectic/port-Hamiltonian nets, Cayley–Boris/symplectic integrators, Anderson-DEQ/implicit equilibrium layers, spectral/hypergraph operators, sparse-routing/MoE hybrids, and Schur/SINDy/invariant distillation. |
| **Q2. Recent Concurrent Work (2024–2026)** | Catch recent arXiv/OpenReview/top-venue preprints and proceedings. | Target arXiv, NeurIPS, ICML, ICLR, ACL, CVPR, TMLR, JMLR, and domain-specific venues using task + mechanism + key constraint terms — paying special attention to **2025–2026** papers claiming SOTA or structure-preserving neural operators/solvers. |
| **Q3. Classical / Canonical Prior Art** | Identify theorems, reductions, or classic algorithms that subsume the "novel" idea as a special case or corollary. | Search textbook/survey terminology, duality/equivalence terms, and pre-2020 foundational papers in geometric algebra, Hamiltonian/GENERIC mechanics, symplectic/Lie-group integration, fixed-point acceleration, and representation theory (Schur-Weyl / irrep decomposition). |
| **Q4. Current True SOTA & Strongest Baselines** | Verify exact **2025–2026** SOTA numbers, protocols, checkpoints, and strong open baselines on every target benchmark. | Search official leaderboards, benchmark repos, recent 2025–2026 SOTA papers (both giant neural baselines and specialized classical/domain solvers), exact metric/split/eval-harness variants, and known contamination caveats. Verify the chosen domain actually permits a **wide, unmistakable SOTA margin** (not saturated or noise-limited). |
| **Q5. Negative Results, Failure Modes & Critiques** | Uncover known limitations, refuted claims, scaling walls, or replication failures of the paradigm/benchmark. | Query benchmark critique/saturation/leakage papers, "revisiting", "limits of", "fails when", "no free lunch", DEQ instability/phantom-gradient critiques, geometric-algebra overhead critiques, or simple tuned baselines beating complex hybrid methods. |
| **Q6. Formal Verification / Lean 4 Prior Art** | Verify novelty and non-triviality if formalization (including triple-kernel Lean certification) is claimed as a contribution. | Search Mathlib, Lean 4 repositories, and formalization papers covering Clifford algebras, symplectic/GENERIC brackets, Cayley maps, fixed-point theorems, and Schur decomposition to distinguish new formal theory from routine instantiation. |

*Additional check when reading citations already in the proposal (ONLY after blind queries Q1–Q6 are executed):* Spot-check key cited papers and numbers via primary sources to confirm no hallucinated citations, misquoted theorems, misattributed findings, or cherry-picked baseline numbers from outdated/weaker settings.

### 2.3 Primary-Source Evidence & Citation Standards

- Log every executed query verbatim, date of check, and retrieved primary URLs.
- Require **primary sources** (arXiv/OpenReview/journal PDF/abstract, official GitHub repo/benchmark leaderboard, Mathlib docs) — never rely solely on blogs, tweets, or secondary summaries for a decisive novelty or SOTA verdict.
- Confirm exact **protocol parity** when recording any SOTA number: dataset version, split, preprocessing, eval harness/prompt/metric formula, parameter count, training tokens/data, test-time compute, precision, and single-run vs multi-seed mean. Mark any unmatched number as `NON-COMPARABLE` — never mix protocols.

### 2.4 Prior-Art Delta Classification Matrix

Classify every closest neighbor discovered by Q1–Q6:

| Neighbor ID | Citation (Venue/Year) + Primary URL | Query Family | Shared Core Idea / Mechanism | Exact Technical Delta | Classification (`EQUIVALENT` / `SUBSUMED` / `CLOSE-INCREMENTAL` / `DISTINCT`) | Impact on Paper Claims |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `PA-01` | *Author et al. (Venue, Year) — URL* | Q1/Q2/Q3 | *Exact overlap* | *What is genuinely different (if anything)* | *Tier* | *Claim IDs affected* |

Classification rules:
- **`EQUIVALENT`**: Same core algorithm/theorem under different framing, notation, or domain label ⇒ **`BLOCKER`** unless the claim is completely reframed around a genuinely distinct, verified scientific contribution (e.g., new theorem, surprising empirical discovery, or rigorous unification with strict added value).
- **`SUBSUMED`**: Prior result strictly generalizes the proposal's core method or theorem as a special case without providing a non-trivial new guarantee, algorithm, or empirical breakthrough ⇒ **`BLOCKER`**.
- **`CLOSE-INCREMENTAL`**: Substantial overlap with a clear delta (new constraint, proof, regime, or non-trivial combination). Allowed **only if** (a) the prior paper is explicitly cited and accurately contrasted, (b) it is included as a direct baseline/ablation target (or rigorously justified why infeasible under matched constraints), and (c) the delta itself is isolated experimentally and/or theoretically. Missing comparison ⇒ **`BLOCKER`** or **`MAJOR`**.
- **`DISTINCT`**: Materially different mechanism/problem formulation with verified non-trivial separation. Must still accurately position relative to nearest neighbors.

### 2.5 Headline-Claim Calibration Rules

Every verb and quantifier in headline claims (title, abstract, key contributions, conclusions) must match the **strongest verified evidence tier**:

| Claim Wording Pattern | Minimum Required Evidence Tier | Automatic Overclaim Flag |
| :--- | :--- | :--- |
| *"proves / guarantees / always / eliminates / strictly dominates"* | Exact formal Lean theorem (or complete rigorous proof audited for zero gaps) matching the **actual** implemented object and assumptions, OR exhaustive mathematical impossibility/characterization. | Flag **`BLOCKER`** if proved only for a surrogate, toy/linear/1D/asymptotic model, or with unchecked runtime assumptions. |
| *"beats / outperforms SOTA"* (or *"SOTA-crushing"*) | Direct head-to-head comparison against the **verified current 2025–2026 true SOTA** (full-strength published model/solver — **not** shrunk to match a tiny budget!) under exact protocol, data, and metric parity, delivering a **decisive, statistically unmistakable margin** (pre-registered multi-seed CI excluding zero AND clearing a substantive practical effect-size threshold above run-to-run noise), plus honest end-to-end byte/FLOP/NFE/latency accounting for any `10×–1,000×` efficiency claim. | Flag **`BLOCKER`** if baseline is outdated, untuned, weakened/shrunk, pre-2025 when newer SOTA exists, non-comparable protocol, or margin sits inside noise / lacks practical significance. |
| *"because of / caused by / isolates mechanism M"* | Pre-registered single-factor ablation controlling capacity, compute, regularization, optimizer, and data, plus at least one falsifying negative/placebo control. | Flag **`MAJOR`**/`BLOCKER` if confounders remain uncontrolled. |
| *"generalizes across / scales to"* | Pre-registered OOD / multi-domain / multi-scale evaluation spanning ≥2 distinct regimes (not interpolated train-like splits) with scaling law or transfer criteria specified ex ante. | Flag **`MAJOR`** if inferred from a single narrow dataset or single model scale. |
| *"novel / first / unprecedented"* | Clean blind Q1–Q6 sweep with zero `EQUIVALENT`/`SUBSUMED` hits and explicit contrast to closest `CLOSE-INCREMENTAL` neighbors. | Flag **`BLOCKER`** if contradicted by Q1–Q3 or relies solely on renamed standard components. |
| *"empirically improves / suggests / under condition C"* | Scoped strictly to tested setting `C`, matched fair baselines, pre-registered metric & variance reporting, explicit scope boundary stating what is **not** claimed. | Flag **`MAJOR`** if `C` is unstated or prose silently broadens later. |

---

## 3. Claim-to-Evidence & Falsifiability Traceability Matrix Templates

Every single proposed paper claim (from title, abstract, contributions list, theory section, and experimental hypotheses — **zero omissions**) must populate a row in Section 3.1 during Pass A.

### 3.1 Master Claim-to-Evidence & Falsifiability Matrix

| Claim ID | Exact Claim Quote (`doc:line`) | Type & Calibration Tier | (a) Pre-Registered Metric, Dataset/Split, Stats & True SOTA Target | (b) Isolating Ablation & Confounder Control | (c) Formal Lean Theorem & Scope Boundary | Explicit Falsification / Kill Criterion | Prior-Art / SOTA Risk (`PA-##`) | R2 Verdict (`PASS` / `COND` / `FAIL`) | Deficit / Required Action |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `C-01` | *Verbatim quote* (`file:L#`) | `Theorem-Exact` / `Theorem-Surrogate` / `Empirical-Causal` / `Empirical-Comparative` / `Heuristic-Scoped` | Metric name, formula, direction; exact dataset/version/split; seeds + CI/test + min effect size; true SOTA baseline + parity budget + target delta | Single-factor toggle isolating mechanism; matched compute/param/tuning null control; negative/placebo control; alternative hypothesis ruled out | Exact Lean file + theorem name + axioms/hypotheses + Lean↔system gap summary — **OR** explicit `EMPIRICAL-ONLY (no formal guarantee claimed)` | Concrete numerical/logical outcome that **refutes** `C-01` and forces retraction/pivot before further compute | `PA-##` | `PASS` / `COND` / `FAIL` | Exact remediation |
| `C-02` | ... | ... | ... | ... | ... | ... | ... | ... | ... |

**Matrix Completeness Rules:**
- Every claim containing a quantitative promise, comparative assertion, causal attribution, theoretical guarantee, scaling claim, or novelty assertion requires its own row.
- Compound claims bundling two mechanisms or two metrics MUST be split into atomic rows (`C-01a`, `C-01b`).
- `COND` (conditional) is permitted only for non-blocking `MINOR` wording precision; any `FAIL` on a primary/load-bearing claim triggers `NO-GO`.

### 3.2 Baseline Parity & Anti-Strawman Checklist

| Baseline ID | Method Name & Year / Source URL | Why Selected (SOTA / Strong Simple / Nearest Prior / Mechanism Null) | Exact Variant, Checkpoint / Repo & Hyperparameter Tuning Budget | Param / FLOP / Token / Data / Wall-Clock Parity | Eval Protocol & Metric Parity | Known Stronger Variant Missing? (`Y/N`) | Verdict (`PASS` / `FAIL`) | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `B-01` | ... | ... | ... | ... | ... | `Y/N` | ... | ... |

**Mandatory baseline categories (unless rigorously proven N/A):**
1. **Verified Current 2025–2026 True SOTA (Full-Strength)** on the target benchmark/protocol (from Q4 — including giant neural SOTA and best specialized classical/domain solver). Never downgrade or omit a strong published SOTA just because it has `10×–1,000×` more parameters than v2 (`4 KB`–`2 MB`): beat it outright on primary quality **and** report honest Pareto efficiency (params/bytes, total FLOPs incl. DEQ/Anderson NFE, end-to-end wall-clock).
2. **Closest `CLOSE-INCREMENTAL` Prior Method** (from Q1–Q3, e.g., closest Clifford/equivariant, GENERIC/port-Hamiltonian, FNO/GNO, or DEQ baseline).
3. **Strongest Simple / Standard Baseline** (properly tuned modern recipe, not default/legacy config).
4. **Matched-Compute / Matched-Capacity Null Control** (matched to v2's actual `4 KB`–`2 MB` size and NFE-inclusive FLOPs — tests whether params, FLOPs, tokens, steps, or regularization alone explain the gain).
5. **Exact Component Ablations** stripping each active v2 pillar individually (Clifford vs standard matrix/equivariant, GENERIC vs unconstrained residual, spectral/hypergraph vs local, adaptive Cayley–Boris/Anderson-DEQ vs fixed-step/explicit Euler, Operator-only vs Sparse-only vs Hybrid, distilled vs full) on the same codebase, seeds, optimizer, schedule, and data order.

### 3.3 Lean-to-System Fidelity Gap Table

*(Required for every claim invoking formal math or Lean proofs. If zero Lean proofs are claimed, record `N/A — all claims strictly EMPIRICAL-ONLY` and verify prose never implies formal proof.)*

| Theorem / Lemma ID | Lean File & Theorem Name | Exact Formal Statement (Plain-Math Summary) | Hypotheses & Axioms Checked (`sorry` / `axiom` / `admit` / `native_decide` / noncomputable audit) | Exact Implemented Object in `ARCHITECTURE_MATH_SPEC.md` | Fidelity Gap (Toy / Surrogate / Discretization / Finite-Precision / Assumption Delta) | Overclaim Risk (`NONE` / `LOW` / `HIGH` / `FATAL`) | Verdict (`PASS` / `FAIL`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `L-01` | ... | ... | ... | ... | ... | ... | ... |

**Non-negotiable formal-scope checks:**
- Check vacuity: Are the theorem hypotheses jointly satisfiable by a **non-trivial** object relevant to the actual system (witnessed example)?
- Check triviality: Does the conclusion follow from a one-line standard lemma or tautological restatement of a hypothesis?
- Check separation: Explicitly distinguish (i) what Lean proves for the abstract model, (ii) what numerical/unit tests verify on the implementation, and (iii) what remains strictly empirical.
- **Triple-Kernel Certification Hygiene:** Where a claim invokes "triple-kernel Lean-certified" status (e.g., `lean` C++ + `nanoda` Rust + `lean4checker`/`lean4lean`), verify that the claim specifies (a) exact theorems/modules to be checked across all 3 kernels, (b) standard axioms only and zero `sorry`/`admit`/`native_decide`, and (c) zero rhetorical bleed implying that triple-kernel Lean certifies the *empirical SOTA margin* rather than the exact algebraic/dynamical/contractivity properties stated in the theorem.

### 3.4 Pre-Registered Compute Gate & Pilot/Stop-Rule Checklist

| Gate Stage | Scope (CPU / Toy / Small GPU / Pilot H100 / Full H100) | Max Budget Cap (GPU-hrs / $) | Exact Metric & Go Threshold | Pivot Threshold | Hard Kill Threshold | Confound/Sanity Check Required Before Advancing | Verdict (`PASS` / `FAIL`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `G0` | Analytic / unit / toy sanity | ... | ... | ... | ... | ... | ... |
| `G1` | Small-scale pilot / ablations | ... | ... | ... | ... | ... | ... |
| `G2` | Full H100 runs (main + SOTA) | ... | ... | ... | ... | ... | ... |

### 3.5 Round 1 Closure & Regression Verification Table *(POPULATE ONLY IN PASS B)*

| R1 Issue ID | R1 Original Severity | R1 Summary & Root Cause | Patch Location (`file:line`) | Root-Cause Fixed? (`Y/N`) | Scope-Honest? (`Y/N`) | Cosmetic Dodge? (`Y/N`) | Shifted Defect / Regression? (`Y/N`) | Downgrade Justified? (`N/A` / `Y` / `N`) | Closure Status (`CLOSED` / `PARTIAL` / `REOPENED` / `REGRESSED`) | Evidence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `R1-##` | `BLOCKER` / `MAJOR` | ... | ... | ... | ... | ... | ... | ... | ... | ... |

---

## 4. Hard Binary `GO / NO-GO` Gate Criteria

**Strict Rule:** Round 2 issues exactly ONE binary verdict to authorize or block paid H100 compute: **`GO`** or **`NO-GO`**.  
There is **no** *"Conditional GO"*, *"Soft GO"*, *"GO with TBDs"*, *"GO pending minor baseline fix"*, or *"GO to start training while fixing the spec."*

### 4.1 Automatic `NO-GO` Triggers (ANY Single Trigger Active ⇒ MANDATORY `NO-GO`)

| Trigger ID | Category | Trigger Condition (Any One Suffices for `NO-GO`) |
| :--- | :--- | :--- |
| **`N1`** | **Novelty / Prior Art / Target Selection** | Core contribution is `EQUIVALENT` or `SUBSUMED` by verified prior art without valid reframing; OR a decisive direct prior paper (Q1–Q3) was missed and alters the claim or required baseline; OR novelty rests purely on renaming/trivial composition lacking non-trivial guarantee or insight; OR the chosen target domain is saturated, trivially solved by a classical solver, or fundamentally mismatched with the architecture's geometry/physics such that no decisive breakthrough path exists. |
| **`N2`** | **Baseline / 2025–2026 SOTA Parity & Margin** | Missing verified current **2025–2026** true SOTA (full-strength neural or classical domain solver) or closest `CLOSE-INCREMENTAL` method without rigorous infeasibility proof; OR any strawman/outdated/untuned/crippled/shrunk baseline; OR unfair param/FLOP/token/data/test-time-compute/solver-NFE/tuning budget mismatch favoring the proposed method; OR cherry-picked metric/split/subset; OR target margin vs SOTA is noise-level / non-decisive rather than a pre-registered unmistakable win. |
| **`N3`** | **Headline Claim Overreach** | Any headline/abstract/conclusion claim violates Section 2.5 calibration rules; OR prose equates a surrogate/toy/asymptotic/linearized Lean theorem (or triple-kernel algebraic certificate) with full-system empirical behavior or SOTA margin; OR explicit empirical-only vs formally-proved scope boundaries are missing or inconsistent across docs. |
| **`N4`** | **Ablation / Anti-Bloat / Falsifiability** | Any primary claim or active v2 pillar (multi-grade Clifford, GENERIC bracket, spectral/hypergraph coupling, DEQ/Anderson/Cayley–Boris, Operator$\perp$Sparse gate, Principal-Axis/Schur distillation) lacks (a) a pre-registered exact quantitative metric & statistical test/seed plan, (b) a single-factor isolating ablation with matched-capacity/compute/NFE null control, OR (c) a concrete, non-vacuous numerical/logical falsification criterion that can actually fail. |
| **`N5`** | **Math / Formal Soundness** | Any invalid derivation, broken sign/bound/quantifier, undefined edge case, hidden unverified load-bearing assumption, contradiction between `audits/ideation_proposal.md` and `src/ARCHITECTURE_MATH_SPEC.md`, OR a load-bearing Lean claim containing `sorry`/`admit`/unjustified axioms, vacuous hypotheses, or fatal fidelity gap. |
| **`N6`** | **Experimental Validity / Leakage** | Unmitigated train/val/test leakage or benchmark contamination risk; hyperparameter or checkpoint selection on test set; cherry-picked seeds / missing variance & effect-size protocol; non-reproducible evaluation harness or undefined failure-case reporting. |
| **`N7`** | **Round 1 Non-Closure / Regression** | Any Round 1 `BLOCKER` or `MAJOR` issue is unaddressed, skipped, `REOPENED`, `PARTIAL`, cosmetically reworded around, improperly downgraded without justification, OR any Round 1 patch introduced a new `BLOCKER`/`MAJOR` defect (`REGRESSED`). |
| **`N8`** | **Compute-Gate Disproportionality** | Paid H100 run lacks cheap pre-H100 sanity/pilot gating (G0/G1), lacks pre-registered stop/pivot/kill thresholds and GPU-hour cap, OR cannot cleanly discriminate the proposed hypothesis from the null/competing hypothesis even if every run completes cleanly. |
| **`N9`** | **Verification / Citation Integrity** | Any fabricated, hallucinated, broken, or misquoted primary citation/SOTA number; inability to verify a decisive novelty/SOTA claim from primary sources; OR incomplete Master Traceability Matrix (missing any proposed paper claim). |

### 4.2 Necessary & Sufficient `GO` Conditions (ALL Must Hold Simultaneously)

`ad-r2-sci` may issue **`GO`** **if and only if ALL 8 conditions hold**:
1. Zero automatic `NO-GO` triggers (`N1`–`N9`) are active.
2. Zero open `BLOCKER` and zero open `MAJOR` defects from **both** Pass A (fresh-eyes) and Pass B (Round 1 closure & regression).
3. Blind `search_web` sweep across all 6 query families (`Q1`–`Q6`) is logged with primary sources, confirming clear, accurately positioned novelty delta, justified domain selection, and up-to-date **2025–2026** SOTA targets with a pre-registered decisive margin bar (no artificial `548 B` handcuff; `4 KB`–`2 MB` v2 scaling allowed when justified and honestly cost-accounted incl. DEQ/Anderson NFE).
4. Every single proposed paper claim appears in the completed Master Claim-to-Evidence & Falsifiability Matrix (Section 3.1) with calibrated wording, pre-registered metric/stats/SOTA target, isolating ablation, Lean theorem or explicit `EMPIRICAL-ONLY` boundary, and concrete falsifying criterion.
5. Baseline Parity Checklist (Section 3.2) passes for all required categories with fair compute/data/tuning/protocol parity.
6. Lean-to-System Fidelity Gap Table (Section 3.3) confirms zero fatal/high overclaim gaps (or explicitly verifies `EMPIRICAL-ONLY` scope with zero formal-proof overreach).
7. `audits/ideation_proposal.md` and `src/ARCHITECTURE_MATH_SPEC.md` agree identically on claims, equations, assumptions, baselines, datasets, metrics, compute plan, and formal scope.
8. Pre-registered staged compute gate & stop/pivot/kill thresholds (Section 3.4) are defined prior to H100 launch, with zero blocking TBDs left for runtime improvisation.

Any remaining `MINOR` findings must be explicitly itemized in a non-blocking polish list confirming none affects novelty, fairness, soundness, falsifiability, or H100 run design.

### 4.3 Post-`NO-GO` Re-Audit Rule

If Round 2 issues **`NO-GO`**:
- Paid H100 compute remains **strictly blocked**.
- The Round 2 report outputs an exact, minimal, root-cause remediation list keyed to `N1`–`N9` and defect IDs (`R2-PA-##` / `R1-##`).
- Any subsequent Round 3 re-audit must re-verify (a) every modified section from first principles, (b) transitive consistency across untouched claims/equations/baselines/Lean references, and (c) fresh `search_web` verification if the method framing, target benchmark, or core claim changed.

---

## 5. Required Round 2 Output Schema

When triggered by `@audit-design-lead` after Round 1 patches land, write the Round 2 report using this exact top-level structure:

1. **Verdict Banner:** `VERDICT: GO` or `VERDICT: NO-GO` (plus exact H100 compute authorization status, date, audited file checksums/commit or mtimes, and count of active `N1`–`N9` triggers + `BLOCKER`/`MAJOR`/`MINOR` counts).
2. **Pass A Frozen Record (Independent First-Principles Audit):**
   - Neutral reconstruction of proposal, math spec, Lean scope, and experiments
   - Independence attestation confirming Round 1 files were unopened prior to freezing Pass A
   - Cross-document consistency check (`ideation_proposal.md` ↔ `ARCHITECTURE_MATH_SPEC.md`)
   - Assumption-inversion & adversarial failure log (`R2-PA-##`)
3. **Blind `search_web` Log & Prior-Art Delta Matrix (Section 2.4)**
4. **Completed Master Claim-to-Evidence & Falsifiability Matrix (Section 3.1)**
5. **Completed Baseline Parity Checklist (Section 3.2)**
6. **Completed Lean-to-System Fidelity Gap Table (Section 3.3)**
7. **Completed Compute Gate & Stop-Rule Checklist (Section 3.4)**
8. **Pass B Round 1 Closure & Regression Table (Section 3.5)**
9. **Trigger-by-Trigger `N1`–`N9` Gate Evaluation Table** (`CLEAR` / `TRIGGERED` with exact citations)
10. **Decision Justification & Action List:**
    - If `GO`: itemized non-blocking `MINOR` list (if any) + explicit scope boundaries frozen for the H100 run.
    - If `NO-GO`: exact root-cause remediation requirements per active trigger & defect ID, ranked by unblock order, stating precisely what artifact/proof/citation/edit clears each item.
