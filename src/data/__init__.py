"""Domain-agnostic ground-truth data framework and 3D MHD DNS/dataset/metrics suite."""

from __future__ import annotations

import importlib
from typing import Any

from .seeding import (
    UINT32_MAX,
    derive_seed_sequence,
    derive_split_seed,
    set_global_seed,
)
from .simulator_base import (
    ExactGroundTruthSimulator,
    HarmonicRotorReferenceSimulator,
    compute_convergence_orders,
)
from .splits import (
    STANDARD_SPLITS,
    DataLeakageError,
    DisjointSplitManifest,
    RegimeSpec,
    SplitRecord,
    assert_zero_leakage,
    export_leakage_certificate,
    fingerprint_sample,
)
from .verifier_base import (
    ExactVerifier,
    VerificationCertificate,
    VerificationCheck,
    check_exact_error_bounds,
    check_finite_no_nan,
    check_invariant_conservation,
    check_monotonic_lyapunov,
    check_norm_conservation,
)

_MHD_LAZY_EXPORTS = {
    # mhd_dns
    "SpectralGrid3D": ".mhd_dns",
    "get_spectral_grid": ".mhd_dns",
    "compute_invariants": ".mhd_dns",
    "sharp_spectral_filter_3d": ".mhd_dns",
    "filter_mhd_pair_3d": ".mhd_dns",
    "compute_true_sgs_tensors": ".mhd_dns",
    "compute_resolution_metrics": ".mhd_dns",
    "taylor_green_ic": ".mhd_dns",
    "orszag_tang_3d_ic": ".mhd_dns",
    "abc_beltrami_ic": ".mhd_dns",
    "sample_regime_ic": ".mhd_dns",
    "SparseShellForcing": ".mhd_dns",
    "BatchedSparseShellForcing": ".mhd_dns",
    "generate_ou_forcing": ".mhd_dns",
    "MhdSpectralDNS": ".mhd_dns",
    # mhd_datasets
    "MhdSubRegime": ".mhd_datasets",
    "MhdRegimeConfig": ".mhd_datasets",
    "MHD_REGIMES": ".mhd_datasets",
    "verify_regime_resolution_table": ".mhd_datasets",
    "compute_train_floors": ".mhd_datasets",
    "generate_mhd_dataset": ".mhd_datasets",
    "load_mhd_trajectory_npz": ".mhd_datasets",
    # mhd_metrics
    "J_LES_WEIGHTS_DEFAULT": ".mhd_metrics",
    "J_LES_WEIGHTS_R4": ".mhd_metrics",
    "compute_isotropic_spectra": ".mhd_metrics",
    "compute_spectral_hm_flux": ".mhd_metrics",
    "compute_wasserstein_1d": ".mhd_metrics",
    "compute_kurtosis": ".mhd_metrics",
    "compute_j_les": ".mhd_metrics",
    "compute_short_horizon_rel_l2": ".mhd_metrics",
    "MhdConservationVerifier": ".mhd_metrics",
}


def __getattr__(name: str) -> Any:
    mod_name = _MHD_LAZY_EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_name, package=__name__)
    val = getattr(mod, name)
    globals()[name] = val
    return val


__all__ = [
    "UINT32_MAX",
    "set_global_seed",
    "derive_split_seed",
    "derive_seed_sequence",
    "STANDARD_SPLITS",
    "DataLeakageError",
    "RegimeSpec",
    "SplitRecord",
    "DisjointSplitManifest",
    "fingerprint_sample",
    "assert_zero_leakage",
    "export_leakage_certificate",
    "ExactGroundTruthSimulator",
    "HarmonicRotorReferenceSimulator",
    "compute_convergence_orders",
    "VerificationCheck",
    "VerificationCertificate",
    "ExactVerifier",
    "check_finite_no_nan",
    "check_norm_conservation",
    "check_monotonic_lyapunov",
    "check_invariant_conservation",
    "check_exact_error_bounds",
    *_MHD_LAZY_EXPORTS.keys(),
]
