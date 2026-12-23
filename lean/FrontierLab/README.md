# FrontierLab: Machine-Checked Lean 4 Proof Suite

Pure `Init` Lean 4 (`leanprover/lean4:v4.14.0`) formal verification suite for the **Metriplectic $\mathrm{Cl}_{3,0}$ 3D Helical MHD-LES** architecture. The library contains zero Mathlib dependencies, zero `sorry`/`admit` placeholders, zero `native_decide`, zero `partial def` or `opaque` declarations, and zero custom axioms. Every proof compiles under the standard axiom set `{propext, Classical.choice, Quot.sound}` and was verified from a clean zero-cache replay across **four independent kernels**.

## Proof Architecture & Quad-Kernel Summary

- **Specification coverage:** **111/111** active specification theorems from [`src/lean_theorem_spec.md`](../../src/lean_theorem_spec.md) (**75** Domain-General Core + **36** 3D Helical MHD Domain `B1`–`B9`), plus the concrete non-vacuous step witness [`validMhdStep_witness_ratQ`](FrontierLab/Domain/MHD.lean#L2627) (**37** public theorems in `FrontierLab.Domain.MHD`).
- **Environment size:** **3,367** project constants (**1,167** `thmInfo`, **2,043** `defnInfo`, **25** `inductInfo`, **47** `ctorInfo`, **25** `recInfo`, **0** `opaqueInfo`, and **60** compiler-IR-only `._spec_*`/`._elambda_*` `axiomInfo` nodes with **0** proof or user-definition references) across **11** submodules, root [`FrontierLab.lean`](FrontierLab.lean), and fresh-leaf checker [`FrontierLabVerify.lean`](FrontierLabVerify.lean).
- **Four independent kernels (clean zero-cache replay, `0` discrepancies vs. Round 1):**
  1. **`lean` / `lake build` (`v4.14.0`, C++):** clean cold build (`35.23 s`, `0` `sorry` warnings).
  2. **`lean4export` + `nanoda_bin` (`v0.4.33`, Rust):** `1,492` root exports (`36,599,336 B`, NDJSON `3.1.0`, `1.74 s`), **3,757 declarations typechecked** (`1.82 s`, `0` typechecker errors, `unpermitted_axiom_hard_error: true`).
  3. **`lean4checker` (`v4.14.0`, `.olean` replay):** verified all 12 `FrontierLab*` modules (`9.29 s`) and `--fresh FrontierLabVerify` from an empty environment (`55.84 s`).
  4. **`lean4lean` (`v4.14.0-compat`, Lean-in-Lean):** verified all 12 `FrontierLab*` modules (`19.19 s`) and `--fresh FrontierLabVerify` from an empty environment (`102.31 s`).

Full audit transcripts, adversarial kernel self-tests, and SHA-256 manifests live in [`audits/TRIPLE_KERNEL_AUDIT_R1_R2.md`](../../audits/TRIPLE_KERNEL_AUDIT_R1_R2.md) and [`experiments/raw/triple_kernel_audit.json`](../../experiments/raw/triple_kernel_audit.json).

## Module Inventory

All counts below are from `env_axiom_audit.per_module_counts` in [`triple_kernel_audit.json`](../../experiments/raw/triple_kernel_audit.json). Every submodule imports only pure `Init` except [`FrontierLab/PolyRingTactic.lean`](FrontierLab/PolyRingTactic.lean), which isolates `import Lean` elaboration code so exported proof terms contain zero `Lean.*` constants.

| Module | Lines | Total | `thmInfo` | `defnInfo` | `axiomInfo` (IR-only) | `opaqueInfo` | Summary |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| [`FrontierLab/Algebra.lean`](FrontierLab/Algebra.lean) | 1,509 | 514 | 203 | 290 | 0 | 0 | `CommRing`, `OrderedCommRing`, `OrderedField`, constructive `Int`/`RatQ`/`F2`/`GaussQ`, `finSum`, `Vec`/`Mat`, and `detMat`. |
| [`FrontierLab/PolyRing.lean`](FrontierLab/PolyRing.lean) | 273 | 280 | 96 | 174 | 0 | 0 | Pure `Init` reflective multivariate polynomial normalizer (`RExpr`, `eval_eq_of_norm_eq`). |
| [`FrontierLab/PolyRingTactic.lean`](FrontierLab/PolyRingTactic.lean) | 139 | 166 | 3 | 157 | 3 | 0 | Elaboration-only `cring` tactic (`import Lean`, decoupled from exported `Init` proofs). |
| [`FrontierLab/Cl30Def.lean`](FrontierLab/Cl30Def.lean) | 83 | 80 | 5 | 72 | 0 | 0 | Shared even Clifford algebra $\mathrm{Cl}^+_{3,0}(R) \cong \mathbb{H}(R)$ definitions (`Cl30Even`). |
| [`FrontierLab/CliffordMetriplectic.lean`](FrontierLab/CliffordMetriplectic.lean) | 344 | 58 | 46 | 12 | 0 | 0 | Foundational $\mathrm{Cl}^+_{3,0}$ Euler 4-square, continuous norm conservation, discrete Cayley $S^2$, and Lyapunov descent lemmas. |
| [`FrontierLab/AlgebraAndSymmetry.lean`](FrontierLab/AlgebraAndSymmetry.lean) | 1,791 | 769 | 227 | 498 | 14 | 0 | 8-multiplication de Groote product plus $D_4$ group theory, Burnside's lemma, and character orthogonality. |
| [`FrontierLab/MetriplecticV2.lean`](FrontierLab/MetriplecticV2.lean) | 1,943 | 533 | 201 | 301 | 19 | 0 | Abstract `GenericSystem`, multi-step Cayley $S^2$, fixed points, Lyapunov telescoping, contraction, and `Spin(3)` spinor lift. |
| [`FrontierLab/GenericMetriplectic.lean`](FrontierLab/GenericMetriplectic.lean) | 575 | 160 | 57 | 89 | 11 | 0 | Core Module 2 (11 spec theorems): division-free skew/PSD lemmas, First/Second Laws, Casimirs, direct sums, sparse routing, and witnesses. |
| [`FrontierLab/CliffordV2.lean`](FrontierLab/CliffordV2.lean) | 1,403 | 258 | 90 | 159 | 3 | 0 | Core Module 3 (34 spec theorems): full 8D $\mathrm{Cl}_{3,0}$, parity & `Spin(3)`, Rodrigues–Cayley equivalence, Lyapunov, Cayley–Boris, and Banach contraction. |
| [`FrontierLab/SymmetryAndXRay.lean`](FrontierLab/SymmetryAndXRay.lean) | 1,774 | 179 | 73 | 105 | 1 | 0 | Core Module 4 (16 spec theorems): de Groote 8-mult, `O(C)`/`SO(3)`/`S_C`/`B_C` gauge invariance, $n$-dim Schur/Hadamard, Shaw ratio, and Frobenius truncation. |
| [`FrontierLab/Domain/MHD.lean`](FrontierLab/Domain/MHD.lean) | 2,731 | 370 | 166 | 186 | 9 | 0 | Domain Slot B (36 spec theorems + `validMhdStep_witness_ratQ`): periodic SBP MHD operators, $\mathrm{Cl}_{3,0}$ dual contractions, $4/h_{\mathrm{grid}}^2$ curl-curl bound, local reservoir laws, 4-stage hybrid composition, and rational backscatter witnesses. |
| **Total (11 submodules + [`FrontierLab.lean`](FrontierLab.lean) / [`FrontierLabVerify.lean`](FrontierLabVerify.lean))** | **12,614** | **3,367** | **1,167** | **2,043** | **60** | **0** | Plus `25` `inductInfo`, `47` `ctorInfo`, and `25` `recInfo`. |

*(Total line count includes `FrontierLab.lean` (48 lines) and `FrontierLabVerify.lean` (1 line). All `60` `axiomInfo` entries are Lean 4.14.0 compiler-IR codegen nodes with zero references from any proof or user definition and zero exported to `nanoda_bin`.)*

## Complete Theorem Reference (111/111 Active Spec Theorems + Witness)

### Core Architecture v2 (75 Active Specification Theorems)

| # | Group | Lean Theorem | Location | Guarantee |
| ---: | :--- | :--- | :--- | :--- |
| 1 | Algebra (`F2`) | `F2.char_two` | [`Algebra.lean#L1025`](FrontierLab/Algebra.lean#L1025) | Characteristic two: `a + a = 0` for every `a : F2`. |
| 2 | Algebra (`F2`) | `F2.add_self_cancel` | [`Algebra.lean#L1028`](FrontierLab/Algebra.lean#L1028) | Additive self-cancellation: `a + b + b = a` in `F2`. |
| 3 | Algebra (`F2`) | `F2.zero_ne_one` | [`Algebra.lean#L1031`](FrontierLab/Algebra.lean#L1031) | Non-degeneracy: `(0 : F2) ≠ 1`. |
| 4 | Algebra (`GaussQ`) | `conj_mul` | [`Algebra.lean#L1133`](FrontierLab/Algebra.lean#L1133) | Conjugation reverses multiplication in $\mathbb{Q}[i]$: `conj (a * b) = conj b * conj a`. |
| 5 | Algebra (`GaussQ`) | `mul_conj_eq` | [`Algebra.lean#L1141`](FrontierLab/Algebra.lean#L1141) | `z * conj z = ⟨normSqQ z, 0⟩` in `GaussQ`. |
| 6 | Algebra (`GaussQ`) | `normSqQ_nonneg` | [`Algebra.lean#L1148`](FrontierLab/Algebra.lean#L1148) | Non-negativity of the Gaussian rational squared norm: `0 ≤ normSqQ z`. |
| 7 | Algebra (`GaussQ`) | `normSqQ_eq_zero_iff` | [`Algebra.lean#L1151`](FrontierLab/Algebra.lean#L1151) | Positive-definiteness: `normSqQ z = 0 ↔ z = ⟨0, 0⟩`. |
| 8 | Algebra (`GaussQ`) | `mul_inv_cancel` | [`Algebra.lean#L1164`](FrontierLab/Algebra.lean#L1164) | Multiplicative inverse: `z * inv z = ⟨1, 0⟩` for nonzero `z : GaussQ`. |
| 9 | Algebra (LinAlg) | `finSum_comm` | [`Algebra.lean#L1261`](FrontierLab/Algebra.lean#L1261) | Exchanges double finite summations over any `CommRing R`. |
| 10 | Algebra (LinAlg) | `dotVec_matVec_transpose` | [`Algebra.lean#L1434`](FrontierLab/Algebra.lean#L1434) | Adjoint identity: `⟨u, A v⟩ = ⟨Aᵀ u, v⟩` over any `CommRing R`. |
| 11 | Algebra (LinAlg) | `finSum_nonneg` | [`Algebra.lean#L1449`](FrontierLab/Algebra.lean#L1449) | Sum of pointwise non-negative terms is non-negative in `OrderedCommRing R`. |
| 12 | Algebra (LinAlg) | `finSum_eq_zero_of_nonneg` | [`Algebra.lean#L1457`](FrontierLab/Algebra.lean#L1457) | Zero sum of non-negative terms forces every summand to equal `0`. |
| 13 | Algebra (LinAlg) | `two_mul_cancel_ord` | [`Algebra.lean#L1471`](FrontierLab/Algebra.lean#L1471) | Cancels factor `2` in any `OrderedCommRing R`: `2a = 2b → a = b`. |
| 14 | PolyRing | `PolyRing.eval_eq_of_norm_eq` | [`PolyRing.lean#L266`](FrontierLab/PolyRing.lean#L266) | Soundness of reflection: equal normalized `RExpr` trees evaluate identically in any `CommRing R`. |
| 15 | Generic (`G1a`) | `skew_quad_zero` | [`GenericMetriplectic.lean#L62`](FrontierLab/GenericMetriplectic.lean#L62) | Division-free skew-symmetry identity: `uᵀ L u = 0` for `Lᵀ = -L`. |
| 16 | Generic (`G1b`) | `psd_quad_zero_imp_matVec_zero` | [`GenericMetriplectic.lean#L84`](FrontierLab/GenericMetriplectic.lean#L84) | Division-free PSD kernel lemma: symmetric PSD `M` and `vᵀ M v = 0` imply `M v = 0`. |
| 17 | Generic (`G2`) | `generic_first_law` | [`GenericMetriplectic.lean#L128`](FrontierLab/GenericMetriplectic.lean#L128) | First Law (energy conservation): `⟨∇E, ż⟩ = 0` for `GenericOp`. |
| 18 | Generic (`G3`) | `generic_second_law` | [`GenericMetriplectic.lean#L136`](FrontierLab/GenericMetriplectic.lean#L136) | Second Law (entropy non-decrease): `⟨∇S, ż⟩ ≥ 0` for `GenericOp`. |
| 19 | Generic (`G4`) | `generic_casimir_conservation` | [`GenericMetriplectic.lean#L148`](FrontierLab/GenericMetriplectic.lean#L148) | Casimir conservation: `L ∇C = 0 ∧ M ∇C = 0 → ⟨∇C, ż⟩ = 0`. |
| 20 | Generic (`G5`) | `generic_equilibrium_iff` | [`GenericMetriplectic.lean#L164`](FrontierLab/GenericMetriplectic.lean#L164) | Equilibrium characterization: `⟨∇S, ż⟩ = 0 ↔ M ∇S = 0`. |
| 21 | Generic (`G5b`) | `generic_strict_entropy_pos` | [`GenericMetriplectic.lean#L178`](FrontierLab/GenericMetriplectic.lean#L178) | Strict entropy production: `M ∇S ≠ 0 → ⟨∇S, ż⟩ > 0`. |
| 22 | Generic (`G6`) | `generic_direct_sum_laws` | [`GenericMetriplectic.lean#L349`](FrontierLab/GenericMetriplectic.lean#L349) | Direct sum of two `GenericOp` systems preserves both First and Second Laws. |
| 23 | Generic (`G7`) | `sparse_routed_generic_laws` | [`GenericMetriplectic.lean#L449`](FrontierLab/GenericMetriplectic.lean#L449) | Non-negatively gated sparse expert mixtures preserve energy and entropy laws. |
| 24 | Generic (Witness) | `generic_witness_ratQ` | [`GenericMetriplectic.lean#L542`](FrontierLab/GenericMetriplectic.lean#L542) | Concrete `RatQ` 3D witness with `⟨∇E, ż⟩ = 0`, `⟨∇S, ż⟩ > 0`, and `ż ≠ 0`. |
| 25 | Generic (Witness) | `generic_witness_int` | [`GenericMetriplectic.lean#L563`](FrontierLab/GenericMetriplectic.lean#L563) | Concrete `Int` 3D witness with `⟨∇E, ż⟩ = 0` and `⟨∇S, ż⟩ > 0`. |
| 26 | Clifford (`C1`) | `cl30_mul_assoc` | [`CliffordV2.lean#L184`](FrontierLab/CliffordV2.lean#L184) | Associativity of full 8D `Cl30 R` multiplication over any `CommRing R`. |
| 27 | Clifford (`C1`) | `cl30_rev_mul` | [`CliffordV2.lean#L194`](FrontierLab/CliffordV2.lean#L194) | Reversion is an anti-automorphism: `rev (a * b) = rev b * rev a`. |
| 28 | Clifford (`C1`) | `cl30_gradeInv_mul` | [`CliffordV2.lean#L215`](FrontierLab/CliffordV2.lean#L215) | Grade involution is an automorphism: `gradeInv (a * b) = gradeInv a * gradeInv b`. |
| 29 | Clifford (`C1`) | `cl30_pseudoscalar_sq` | [`CliffordV2.lean#L234`](FrontierLab/CliffordV2.lean#L234) | Pseudoscalar squares to `-1`: `I * I = -1` in `Cl30 R`. |
| 30 | Clifford (`C1`) | `cl30_pseudoscalar_central` | [`CliffordV2.lean#L238`](FrontierLab/CliffordV2.lean#L238) | Pseudoscalar lies in the center of `Cl30 R`: `I * a = a * I`. |
| 31 | Clifford (`C1`) | `cl30_embedEven_mul` | [`CliffordV2.lean#L242`](FrontierLab/CliffordV2.lean#L242) | `Cl30Even` embedding preserves multiplication into full 8D `Cl30 R`. |
| 32 | Clifford (`C1`) | `cl30_embedEven_rev` | [`CliffordV2.lean#L246`](FrontierLab/CliffordV2.lean#L246) | `Cl30Even` embedding preserves reversion into full 8D `Cl30 R`. |
| 33 | Clifford (`C2`) | `cl30_rotor_preserves_polar` | [`CliffordV2.lean#L253`](FrontierLab/CliffordV2.lean#L253) | `Spin(3)` sandwich preserves grade-1 polar vectors and scales squared norm by `‖r‖⁴`. |
| 34 | Clifford (`C2`) | `cl30_rotor_preserves_axial` | [`CliffordV2.lean#L279`](FrontierLab/CliffordV2.lean#L279) | `Spin(3)` sandwich preserves grade-2 axial bivectors and scales squared norm by `‖r‖⁴`. |
| 35 | Clifford (`C2`) | `cl30_rotor_unit_norm_polar_axial` | [`CliffordV2.lean#L303`](FrontierLab/CliffordV2.lean#L303) | Unit rotors (`‖r‖² = 1`) preserve both polar and axial squared norms identically. |
| 36 | Clifford (`C2`) | `cl30_parity_commutes_rotor` | [`CliffordV2.lean#L312`](FrontierLab/CliffordV2.lean#L312) | Grade involution (spatial parity) commutes with every `Spin(3)` rotor sandwich. |
| 37 | Clifford (`C3`) | `cayley_rodrigues_equiv` | [`CliffordV2.lean#L402`](FrontierLab/CliffordV2.lean#L402) | Equivalence of $\mathrm{Cl}^+_{3,0}$ Cayley sandwich and sqrt-free `rodriguesCayley`. |
| 38 | Clifford (`C3`) | `cayley_rodrigues_compact_equiv` | [`CliffordV2.lean#L441`](FrontierLab/CliffordV2.lean#L441) | Equivalence of `rodriguesCayley` and compact fused `rodriguesCayleyCompact`. |
| 39 | Clifford (`C3`) | `cayley_rodrigues_equiv_ratQ` | [`CliffordV2.lean#L484`](FrontierLab/CliffordV2.lean#L484) | Concrete `RatQ` instantiation of both Rodrigues–Cayley equivalences. |
| 40 | Clifford (`C3`) | `cayley_step_diff_normSq` | [`CliffordV2.lean#L490`](FrontierLab/CliffordV2.lean#L490) | Exact Cayley step displacement squared norm (denominator power 1, not 2). |
| 41 | Clifford (`C3`) | `normSq_comm_eq_four_cross` | [`CliffordV2.lean#L548`](FrontierLab/CliffordV2.lean#L548) | `‖[m, H]‖² = 4 ‖m × H‖²` in $\mathrm{Cl}^+_{3,0}$. |
| 42 | Clifford (`C3`) | `llgOmega_cross_normSq` | [`CliffordV2.lean#L555`](FrontierLab/CliffordV2.lean#L555) | `‖ω_LLG × m‖² = (γ² + α² ‖m‖²) ‖m × H‖²`. |
| 43 | Clifford (`C3`) | `cayley_llg_linear_work_eq` | [`CliffordV2.lean#L562`](FrontierLab/CliffordV2.lean#L562) | Exact discrete work identity where gyroscopic parameter `γ` cancels identically. |
| 44 | Clifford (`C4a`) | `discrete_cayley_lyapunov_descent` | [`CliffordV2.lean#L731`](FrontierLab/CliffordV2.lean#L731) | Discrete-time quadratic Lyapunov free-energy descent for Rodrigues–Cayley steps. |
| 45 | Clifford (`C4b`) | `discrete_cayley_lyapunov_rate` | [`CliffordV2.lean#L773`](FrontierLab/CliffordV2.lean#L773) | Quantitative discrete Lyapunov descent rate bounded in commutator norm `‖[m, H]‖²`. |
| 46 | Clifford (`C4b`) | `discrete_cayley_lyapunov_strict_descent` | [`CliffordV2.lean#L844`](FrontierLab/CliffordV2.lean#L844) | Strict free-energy drop when `α > 0` and `[m, H] ≠ 0`. |
| 47 | Clifford (`C5`) | `discrete_fixed_point_iff_general` | [`CliffordV2.lean#L894`](FrontierLab/CliffordV2.lean#L894) | For `h ≠ 0`, `rodriguesCayley h w m = m ↔ w × m = 0`. |
| 48 | Clifford (`C5`) | `discrete_fixed_point_iff` | [`CliffordV2.lean#L939`](FrontierLab/CliffordV2.lean#L939) | Non-degenerate LLG fixed-point equivalence: `rodriguesCayley = m ↔ [m, H] = 0`. |
| 49 | Clifford (`C6`) | `multistep_residual_telescoping` | [`CliffordV2.lean#L986`](FrontierLab/CliffordV2.lean#L986) | Telescoping sum of weighted step residuals is bounded by `F 0 - F K`. |
| 50 | Clifford (`C6`) | `multistep_min_commutator_bound` | [`CliffordV2.lean#L1016`](FrontierLab/CliffordV2.lean#L1016) | $O(1/K)$ minimum-residual stationarity guarantee over `K > 0` descent steps. |
| 51 | Clifford (`C7`) | `routed_cayley_norm_preservation` | [`CliffordV2.lean#L1103`](FrontierLab/CliffordV2.lean#L1103) | Gated multi-expert routed Cayley rotor preserves `‖m‖²` identically. |
| 52 | Clifford (`C7`) | `routed_cayley_llg_equiv` | [`CliffordV2.lean#L1109`](FrontierLab/CliffordV2.lean#L1109) | Routed linear combination of LLG angular velocities equals effective `(∑gγ, ∑gα)` LLG. |
| 53 | Clifford (`C8`) | `cayley_boris_reversible` | [`CliffordV2.lean#L1228`](FrontierLab/CliffordV2.lean#L1228) | Exact time reversibility: `rodriguesCayley (-h) w (rodriguesCayley h w m) = m`. |
| 54 | Clifford (`C8`) | `cayley_boris_implicit_midpoint` | [`CliffordV2.lean#L1127`](FrontierLab/CliffordV2.lean#L1127) | `rodriguesCayley` satisfies the exact implicit-midpoint equation. |
| 55 | Clifford (`C8`) | `cayley_boris_linear_energy_conserving` | [`CliffordV2.lean#L1276`](FrontierLab/CliffordV2.lean#L1276) | Linear invariant conservation along magnetic axis: `⟨B, m'⟩ = ⟨B, m⟩`. |
| 56 | Clifford (`C9`) | `contraction_fixed_point_unique` | [`CliffordV2.lean#L1308`](FrontierLab/CliffordV2.lean#L1308) | Uniqueness of fixed point for any strict contraction (`L < 1`). |
| 57 | Clifford (`C9`) | `contraction_iterate_bound` | [`CliffordV2.lean#L1325`](FrontierLab/CliffordV2.lean#L1325) | Geometric iterate error decay `d(T^k x, x*) ≤ L^k d(x, x*)`. |
| 58 | Clifford (`C9`) | `contraction_residual_bound` | [`CliffordV2.lean#L1342`](FrontierLab/CliffordV2.lean#L1342) | A-posteriori residual bound relating `d(x, x*)` to `d(x, T x)`. |
| 59 | Clifford (Witness) | `clifford_v2_witness_ratQ` | [`CliffordV2.lean#L1359`](FrontierLab/CliffordV2.lean#L1359) | Concrete `RatQ` witness with non-fixed Rodrigues–Cayley step and strict free-energy drop. |
| 60 | Sym/X-Ray (`4.1`) | `de_groote_two_mul_exact` | [`SymmetryAndXRay.lean#L40`](FrontierLab/SymmetryAndXRay.lean#L40) | Division-free `de_groote_two_mul a b = 2 * (a * b)` in $\mathrm{Cl}^+_{3,0}(R)$. |
| 61 | Sym/X-Ray (`4.1`) | `de_groote_8mult_exact` | [`SymmetryAndXRay.lean#L44`](FrontierLab/SymmetryAndXRay.lean#L44) | Exact 8-multiplication Howell–Lafon / de Groote product over any `OrderedField R`. |
| 62 | Sym/X-Ray (`4.1`) | `de_groote_8mult_exact_ratQ` | [`SymmetryAndXRay.lean#L48`](FrontierLab/SymmetryAndXRay.lean#L48) | Concrete `RatQ` instantiation of the 8-multiplication product. |
| 63 | Sym/X-Ray (`S1a`) | `principal_axis_gauge_invariance` | [`SymmetryAndXRay.lean#L123`](FrontierLab/SymmetryAndXRay.lean#L123) | Channel-space `O(C)` gauge invariance of multi-channel norm, coupling, and shared-`ω` Cayley. |
| 64 | Sym/X-Ray (`S1b`) | `spin_so3_gauge_equivariance_cayley` | [`SymmetryAndXRay.lean#L234`](FrontierLab/SymmetryAndXRay.lean#L234) | Spin-fiber `SO(3)` equivariance of per-channel nonlinear Rodrigues–Cayley updates. |
| 65 | Sym/X-Ray (`4.2`) | `perm_equivariance_per_channel_cayley` | [`SymmetryAndXRay.lean#L470`](FrontierLab/SymmetryAndXRay.lean#L470) | Channel-permutation `S_C` equivariance of per-channel Cayley updates. |
| 66 | Sym/X-Ray (`4.2`) | `signed_perm_state_equivariance_cayley` | [`SymmetryAndXRay.lean#L482`](FrontierLab/SymmetryAndXRay.lean#L482) | Signed-permutation `B_C` equivariance of per-channel Cayley updates. |
| 67 | Sym/X-Ray (`S2a`) | `det_eq_pivot_mul_schur` | [`SymmetryAndXRay.lean#L1080`](FrontierLab/SymmetryAndXRay.lean#L1080) | Schur-complement determinant factorization: `det(A) = A₀₀ · det(S)`. |
| 68 | Sym/X-Ray (`S2b`) | `hadamard_det_le_prod_diag` | [`SymmetryAndXRay.lean#L1300`](FrontierLab/SymmetryAndXRay.lean#L1300) | $n$-dimensional rational PSD Hadamard inequality: `0 ≤ det(A) ≤ ∏ᵢ Aᵢᵢ`. |
| 69 | Sym/X-Ray (`S2c`) | `hadamard_strict_gap_of_offdiag_ne_zero` | [`SymmetryAndXRay.lean#L1413`](FrontierLab/SymmetryAndXRay.lean#L1413) | Strict Hadamard gap `det(A) < ∏ᵢ Aᵢᵢ` whenever any off-diagonal entry is nonzero. |
| 70 | Sym/X-Ray (`S2d`) | `shaw_trace_invariant` | [`SymmetryAndXRay.lean#L1498`](FrontierLab/SymmetryAndXRay.lean#L1498) | 2D orthogonal rotation preserves trace (`c² + s² = 1`). |
| 71 | Sym/X-Ray (`S2d`) | `shaw_hadamard_identity` | [`SymmetryAndXRay.lean#L1505`](FrontierLab/SymmetryAndXRay.lean#L1505) | Exact 2D algebraic Hadamard gap identity: `d₁d₂ - ab = (a - b)² (cs)²`. |
| 72 | Sym/X-Ray (`S2d`) | `shaw_det_ratio_gt_one` | [`SymmetryAndXRay.lean#L1513`](FrontierLab/SymmetryAndXRay.lean#L1513) | Algebraic Shaw ratio strictly exceeds `1` for `a ≠ b` and nontrivial rotation `cs ≠ 0`. |
| 73 | Sym/X-Ray (`S3a`) | `frobSq_orth_invariant` | [`SymmetryAndXRay.lean#L1554`](FrontierLab/SymmetryAndXRay.lean#L1554) | Frobenius squared norm is invariant under left/right orthogonal transformations. |
| 74 | Sym/X-Ray (`S3b`) | `frobenius_truncation_error_sq` | [`SymmetryAndXRay.lean#L1570`](FrontierLab/SymmetryAndXRay.lean#L1570) | Exact diagonal tail squared truncation error for rank-`r` X-Ray distillation. |
| 75 | Sym/X-Ray (Witness) | `symmetry_xray_witness_ratQ` | [`SymmetryAndXRay.lean#L1675`](FrontierLab/SymmetryAndXRay.lean#L1675) | Concrete `RatQ` 3×3 SPD strict-Hadamard witness plus non-identity orthogonal matrix `Q`. |

### 3D Helical MHD Domain (`FrontierLab.Domain.MHD`, 36 Active Spec Theorems + Concrete Witness)

| # | Spec ID | Lean Theorem | Location | Guarantee |
| ---: | :--- | :--- | :--- | :--- |
| 76 | `B1` | `centralDiff1D_isSkew` | [`Domain/MHD.lean#L388`](FrontierLab/Domain/MHD.lean#L388) | Periodic 1D central difference matrix is skew-symmetric. |
| 77 | `B1b` | `centralDiff1D_normSq_le` | [`Domain/MHD.lean#L410`](FrontierLab/Domain/MHD.lean#L410) | 1D central-difference spectral bound: `‖D_1D f‖² ≤ dxInv² · ‖f‖²`. |
| 78 | `B2a` | `splitAdvection_isSkew` | [`Domain/MHD.lean#L456`](FrontierLab/Domain/MHD.lean#L456) | Skew-split advection stays skew-symmetric even for non-solenoidal `u`. |
| 79 | `B2b` | `advection_energy_conservation` | [`Domain/MHD.lean#L462`](FrontierLab/Domain/MHD.lean#L462) | Split-form advection conserves kinetic energy identically (`⟨v, A_split v⟩ = 0`). |
| 80 | `B3d` | `curl_h_normSq_le` | [`Domain/MHD.lean#L632`](FrontierLab/Domain/MHD.lean#L632) | $N$-independent discrete curl bound: `‖∇_h × f‖² ≤ 4 · dxInv² · ‖f‖²`. |
| 81 | `B3b` | `lorentz_induction_energy_cancel` | [`Domain/MHD.lean#L699`](FrontierLab/Domain/MHD.lean#L699) | Exact discrete Lorentz-work / induction energy exchange cancellation. |
| 82 | `B3c` | `faraday_preserves_solenoidal` | [`Domain/MHD.lean#L707`](FrontierLab/Domain/MHD.lean#L707) | One-step discrete Faraday update preserves `div_h B = 0`. |
| 83 | `B3c` | `faraday_multistep_solenoidal` | [`Domain/MHD.lean#L721`](FrontierLab/Domain/MHD.lean#L721) | Multi-step Faraday sequence preserves `div_h B^k = 0` for all `k`. |
| 84 | `B4a` | `cross_helicity_conservation` | [`Domain/MHD.lean#L730`](FrontierLab/Domain/MHD.lean#L730) | Discrete cross-helicity Casimir conservation in rotational (Lamb) form. |
| 85 | `B4b` | `magnetic_helicity_conservation` | [`Domain/MHD.lean#L760`](FrontierLab/Domain/MHD.lean#L760) | Discrete magnetic-helicity Casimir conservation (`d⟨A, B⟩/dt = 0`). |
| 86 | `B5a` | `sgs_dissipation_nonpos` | [`Domain/MHD.lean#L783`](FrontierLab/Domain/MHD.lean#L783) | Non-positive SGS dissipation rate (`Ė_SGS ≤ 0`) for `ν ≥ 0`. |
| 87 | `B5b` | `sgs_dissipation_strict_neg` | [`Domain/MHD.lean#L793`](FrontierLab/Domain/MHD.lean#L793) | Strict negative SGS dissipation when `ν > 0` and `D u ≠ 0`. |
| 88 | `B5c` | `sgs_adjoint_form_eq` | [`Domain/MHD.lean#L820`](FrontierLab/Domain/MHD.lean#L820) | Adjoint identity: `⟨u, -Dᵀ(ν ⊙ D u)⟩ = sgsDissipRate D ν u`. |
| 89 | `B6a` | `mhd_cl30_contractions_exact` | [`Domain/MHD.lean#L845`](FrontierLab/Domain/MHD.lean#L845) | Exact $\mathrm{Cl}_{3,0}$ MHD contractions in Hamilton dual bivector basis `(e₃₂, e₁₃, e₂₁)`. |
| 90 | `B6b` | `mhd_cl30_grade_parity_equivariance` | [`Domain/MHD.lean#L916`](FrontierLab/Domain/MHD.lean#L916) | Exact grade-parity transformation and `Spin(3)` equivariance of MHD contractions. |
| 91 | `B6c` | `mhd_damping_convention_equiv` | [`Domain/MHD.lean#L948`](FrontierLab/Domain/MHD.lean#L948) | Exact damping-scale conversion: `α̃ = α_lean = 2 α_avx = 4 α_cl`. |
| 92 | `B7` | `rank2Cayley_denom_pos` | [`Domain/MHD.lean#L978`](FrontierLab/Domain/MHD.lean#L978) | Rank-2 Cayley denominator is strictly positive (`≥ 1`) for all `τ, x, y`. |
| 93 | `B7` | `rank2Cayley_norm_preserving` | [`Domain/MHD.lean#L1062`](FrontierLab/Domain/MHD.lean#L1062) | Rank-2 Cayley step preserves `‖z‖²` identically for orthogonal `x ⊥ y`. |
| 94 | `B7` | `rank2Cayley_reversible` | [`Domain/MHD.lean#L1088`](FrontierLab/Domain/MHD.lean#L1088) | Exact time reversibility of `rank2CayleyStep` under `τ ↦ -τ`. |
| 95 | `B7` | `rank2Cayley_implicit_midpoint` | [`Domain/MHD.lean#L1042`](FrontierLab/Domain/MHD.lean#L1042) | `rank2CayleyStep` satisfies the exact implicit-midpoint relation. |
| 96 | `B7` | `factoredPSD_cauchy_schwarz` | [`Domain/MHD.lean#L1195`](FrontierLab/Domain/MHD.lean#L1195) | Factored PSD Cauchy–Schwarz operator bound for non-negative weights `λ_j ≥ 0`. |
| 97 | `B7` | `blockSkewMhd_isSkew` | [`Domain/MHD.lean#L1336`](FrontierLab/Domain/MHD.lean#L1336) | Coupled reversible MHD block operator `blockSkewMhd` is identically skew-symmetric. |
| 98 | `B7` | `skewRelaxRK2_gamma_bounds` | [`Domain/MHD.lean#L1362`](FrontierLab/Domain/MHD.lean#L1362) | `skewRelaxRK2` relaxation factor satisfies `γ_rev ∈ (0, 1]`. |
| 99 | `B7` | `skewRelaxRK2_norm_preserving` | [`Domain/MHD.lean#L1381`](FrontierLab/Domain/MHD.lean#L1381) | `skewRelaxRK2` preserves `‖Z‖²` identically for any skew `A` and any `τ`. |
| 100 | `B7a` | `mhd_s3_curlCurl_bound` | [`Domain/MHD.lean#L1447`](FrontierLab/Domain/MHD.lean#L1447) | $N$-independent pure-`OrderedField` curl-curl spectral bound (`4 · dxInv² · M_max`). |
| 101 | `B7` | `mhd_reservoir_first_second_law_discrete` | [`Domain/MHD.lean#L1892`](FrontierLab/Domain/MHD.lean#L1892) | Discrete local-reservoir First & Second Laws with `V_fd.divOp (Δu) = V_fd.divOp (Δb) = 0`. |
| 102 | `B7` | `mhd_s3_rho_diss_bounds` | [`Domain/MHD.lean#L1706`](FrontierLab/Domain/MHD.lean#L1706) | Shared-`τ_eff` dissipation deposit factor bounds: `ρ ∈ [½ τ_eff, τ_eff]`. |
| 103 | `B7b` | `orthProj_energy_nonincreasing` | [`Domain/MHD.lean#L2025`](FrontierLab/Domain/MHD.lean#L2025) | Self-adjoint idempotent projection `P_clean = P_{2/3} P_spec` yields `Q_filt ≥ 0`. |
| 104 | `B8` | `relaxation_rk4_energy_exact` | [`Domain/MHD.lean#L2056`](FrontierLab/Domain/MHD.lean#L2056) | Guarded relaxation-RK4 (`S1`) exact norm preservation. |
| 105 | `B8` | `crankNicolson_contraction` | [`Domain/MHD.lean#L2073`](FrontierLab/Domain/MHD.lean#L2073) | Spectral Crank–Nicolson factor satisfies `c² ≤ 1` for `τ, ν, k² ≥ 0`. |
| 106 | `B8` | `mhd_les_global_non_blowup` | [`Domain/MHD.lean#L2121`](FrontierLab/Domain/MHD.lean#L2121) | Global unforced non-blow-up certificate for any valid MHD-LES trajectory. |
| 107 | `B8` | `mhd_full_4stage_valid` | [`Domain/MHD.lean#L2152`](FrontierLab/Domain/MHD.lean#L2152) | Four-stage hybrid composition chaining `(S1) → (S2a) → (S2b) → (S3) → (S4)` into `ValidMhdStep`. |
| 108 | `B8c` | `mhd_les_global_non_blowup_composed` | [`Domain/MHD.lean#L2205`](FrontierLab/Domain/MHD.lean#L2205) | Instantiated global unforced non-blow-up for the composed 4-stage stepper. |
| 109 | `B8b` | `mhd_les_forced_energy_budget` | [`Domain/MHD.lean#L2245`](FrontierLab/Domain/MHD.lean#L2245) | Finite-horizon forced linear `O(T_n)` power-input energy budget (not an absorbing ball). |
| 110 | `B9a` | `mhd_reversible_backscatter_helicity_neutral` | [`Domain/MHD.lean#L2282`](FrontierLab/Domain/MHD.lean#L2282) | Helicity/Casimir neutrality strictly for `rank2CayleyStep` (`S2b`) on the orthogonal subspace. |
| 111 | `B9b` | `mhd_backscatter_witness_ratQ` | [`Domain/MHD.lean#L2294`](FrontierLab/Domain/MHD.lean#L2294) | Concrete `RatQ` witnesses showing indefinite local backscatter in `S2a` and `S2b`. |
| Witness | `ValidMhdStep` | `validMhdStep_witness_ratQ` | [`Domain/MHD.lean#L2627`](FrontierLab/Domain/MHD.lean#L2627) | Non-vacuous `N = 4` `RatQ` witness instantiating `mhd_full_4stage_valid` with `0 < mhdTotalEnergy z`. |

## Reproducing `lake build` and the 4-Kernel Audit

From the repository root:

```bash
# 1. Build the library with Lean 4.14.0 (official C++ kernel)
cd lean/FrontierLab
lake build

# 2. Run all four independent kernels (lean, nanoda_bin, lean4checker, lean4lean)
cd ../..
bash lean/kernels/run_triple_kernel.sh \
  lean/FrontierLab FrontierLab \
  --fresh-leaf FrontierLabVerify \
  --json /tmp/frontierlab_quad_kernel.json
```

To repeat the blind zero-cache cold replay into an isolated temp directory (copying only the 16 source files with zero `.lake`/`.olean` caches), run [`../audit_tools/audit_r2_cold_replay.py`](../audit_tools/audit_r2_cold_replay.py).

## Formal-to-Runtime Scope Boundary

- **Exact algebra vs. floating point:** Proofs hold over exact `CommRing`, `OrderedCommRing`, and `OrderedField` types (instantiated concretely over `Int`, `RatQ`, `F2`, and `GaussQ`). Runtime PyTorch/C/CUDA implementations execute in IEEE-754 `fp64`/`fp32`, so empirical conservation and divergence bounds reflect machine rounding rather than zero arithmetic error.
- **Discrete operator boundary:** In [`mhd_full_4stage_valid`](FrontierLab/Domain/MHD.lean#L2152), stage-internal local increments satisfy finite-difference solenoidality `V_fd.divOp (Δu) = V_fd.divOp (Δb) = 0`, while step-boundary solenoidality is stated for the spectral divergence operator `divSpec` under explicit interface hypotheses (`hS1`, `hS2b`, `hS4`) modeling spectral RRK4, optional `S2b`, and spectral projection / Crank–Nicolson.
- **Scoped guarantees:** [`mhd_les_forced_energy_budget`](FrontierLab/Domain/MHD.lean#L2245) establishes a finite-horizon linear $O(T_n)$ bound under bounded power input (not a time-uniform absorbing ball), and [`mhd_reversible_backscatter_helicity_neutral`](FrontierLab/Domain/MHD.lean#L2282) applies strictly to `rank2CayleyStep` (`S2b`) on the Casimir-orthogonal subspace.
- **Witness note:** [`validMhdStep_witness_ratQ`](FrontierLab/Domain/MHD.lean#L2627) sets `S2a = id` with nontrivial `S3` dissipation; strictly nontrivial `RatQ` backscatter witnesses for `S2a` and `S2b` are proved separately in [`mhd_backscatter_witness_ratQ`](FrontierLab/Domain/MHD.lean#L2294).
- **Compiler-IR axioms:** The `60` `axiomInfo` nodes counted by `env_axiom_audit` are Lean 4.14.0 codegen artifacts (`._spec_*`/`._elambda_*` on non-numeric identifiers) with zero references from any proof or user definition and zero exported to `nanoda_bin`.
