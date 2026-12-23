import FrontierLab.Algebra
import FrontierLab.PolyRing
import FrontierLab.Cl30Def
import FrontierLab.CliffordMetriplectic
import FrontierLab.AlgebraAndSymmetry
import FrontierLab.MetriplecticV2
import FrontierLab.GenericMetriplectic
import FrontierLab.CliffordV2
import FrontierLab.SymmetryAndXRay
import FrontierLab.Domain.MHD

/-!
# FrontierLab: Formal Lean 4 Mathematical Verification Suite (Architecture v2)

Pure Lean 4 (`leanprover/lean4:v4.14.0`, zero Mathlib, zero external dependencies,
zero custom axioms, zero placeholder tactics). All algebraic structures are constructively
inhabited (`Int`, `RatQ`, `GaussQ`, `F2`). `OrderedExpField` (`L-4`) is retired from Core
(Phase 1 `ControlAndInfoBounds.lean` remains archived read-only under `archive_phase1/exp/lean/`).
`PolyRingTactic.lean` (`import Lean`) is decoupled from pure `Init` proof modules.

## Module Map
* `FrontierLab.Algebra` — `CommRing`, `OrderedCommRing`, `OrderedField`, constructive
  `Int`, `RatQ`, `F2`, `GaussQ`, `finSum`, `Vec`, `Mat`, and recursive `detMat`.
* `FrontierLab.PolyRing` — Pure `Init` reflective multivariate polynomial normalizer (`eval_eq_of_norm_eq`).
* `FrontierLab.Cl30Def` — Even Clifford algebra $\mathrm{Cl}^+_{3,0}(R) \cong \mathbb{H}(R)$.
* `FrontierLab.CliffordMetriplectic` — Phase 1 Theorems 1a, 1b, 1c (continuous norm conservation,
  discrete Cayley rotor $S^2$ preservation, algebraic Lyapunov free-energy descent).
* `FrontierLab.AlgebraAndSymmetry` — Phase 1 Theorems 2, 3a, 3b (8-mult de Groote product,
  $D_4$ group + Orbit–Stabilizer + Burnside's Lemma + exact orbits + Schur accounting).
* `FrontierLab.MetriplecticV2` — V2.1–V2.5 core proofs (abstract `GenericSystem` + 3D/4D
  realizations, multi-step Cayley `S²`, fixed points, Lyapunov telescope, geometric contraction,
  `Spin(3)` sandwich & rational Cayley spinor lift, concrete `Int`/`RatQ` witnesses).
* `FrontierLab.GenericMetriplectic` — Core Module 2 (11 spec theorems: division-free
  `skew_quad_zero` & `psd_quad_zero_imp_matVec_zero`, First/Second Laws, Casimirs, equilibrium
  iff, `genericDirectSum`, conservation-preserving `sparseRoutedGeneric`, `Int`/`RatQ` witnesses).
* `FrontierLab.CliffordV2` — Core Module 3 (34 spec theorems: full 8D `Cl30` with exact
  `Cl30Even` embedding, polar/axial parity, Rodrigues–Cayley kernel equivalence, discrete
  quadratic Lyapunov descent, fixed-point iff, `O(1/K)` telescoping, routed Cayley,
  Cayley–Boris reversibility/midpoint/energy, algebraic Banach contraction, `RatQ` witness).
* `FrontierLab.SymmetryAndXRay` — Core Module 4 (16 spec theorems: de Groote 8-mult,
  `O(C)` / `SO(3)` / `S_C` / `B_C` gauge invariance, `n`-dim rational Schur-complement Hadamard
  & Shaw algebraic ratio, Frobenius spectral truncation bound, `RatQ` witnesses).
* `FrontierLab.Domain.MHD` — Selected Domain Slot B (36 public theorems `B1–B9`/`B8b`/`B8c`:
  3D incompressible resistive & strongly helical MHD online LES, periodic SBP vector calculus,
  `4/h_grid²` curl-curl PSD bound, shared-`τ_eff` local-reservoir First/Second Laws,
  `orthProj` `Q_filt ≥ 0`, hybrid 4-stage `ValidMhdStep` & `divSpec`/`V_fd.divOp` separation,
  forced linear `O(T_n)` budget, `S2b` helicity neutrality, and concrete `RatQ` witnesses).
-/
