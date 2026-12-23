#!/usr/bin/env python3
"""Hardware inversion latency & throughput benchmark sweep for Metriplectic Clifford v2.

Sweeps B in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
across whichever backends are available locally or remotely:
  - c_cpu_1t               (native C AVX-512 or portable scalar SoA, 1 thread)
  - c_cpu_mt               (native C OpenMP multi-thread, if omp_max_threads > 1)
  - pytorch_cpu            (PyTorch CPU FP32, if torch installed)
  - pytorch_cuda           (PyTorch CUDA eager FP32 + sync, if CUDA available)
  - cuda_sm90_fused_event  (native Hopper sm_90 fused kernel via CUDA events)
  - cuda_sm90_fused_sync   (native Hopper sm_90 fused kernel + cudaDeviceSynchronize)
  - cuda_sm90_fused_e2e    (native Hopper sm_90 H2D + fused kernel + D2H)

Reports warmup-excluded median (p50), p95, p99, mean +/- ddof=1 std latency (us),
throughput (samples/sec), and CPU-vs-GPU crossover B*, with strict allow_nan=False JSON + CSV export.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

try:
    from .parity_harness import (
        HAS_TORCH,
        PARAMS_COUNT,
        S_DEFAULT,
        _default_cpu_lib,
        _default_cuda_lib,
        get_compiled_weights,
        load_cpu_lib,
        load_cuda_lib,
    )
except ImportError:
    from parity_harness import (
        HAS_TORCH,
        PARAMS_COUNT,
        S_DEFAULT,
        _default_cpu_lib,
        _default_cuda_lib,
        get_compiled_weights,
        load_cpu_lib,
        load_cuda_lib,
    )

if HAS_TORCH:
    import torch  # type: ignore[import-not-found]

DEFAULT_BATCH_SIZES: List[int] = [
    1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536
]


def _check_finite(val: float, name: str) -> float:
    if not math.isfinite(val):
        raise ValueError(f"Non-finite statistic {name}={val}")
    return float(val)


def _summarize_times_us(times_us: np.ndarray, batch_size: int, reps_per_sample: int) -> Dict[str, Any]:
    if times_us.size < 2:
        raise ValueError(f"Need >= 2 timing samples for ddof=1 std, got {times_us.size}")
    median_us = _check_finite(float(np.percentile(times_us, 50)), "median_us")
    p95_us = _check_finite(float(np.percentile(times_us, 95)), "p95_us")
    p99_us = _check_finite(float(np.percentile(times_us, 99)), "p99_us")
    mean_us = _check_finite(float(np.mean(times_us)), "mean_us")
    std_us = _check_finite(float(np.std(times_us, ddof=1)), "std_us")
    min_us = _check_finite(float(np.min(times_us)), "min_us")
    max_us = _check_finite(float(np.max(times_us)), "max_us")
    sps = _check_finite(float(batch_size / (median_us * 1e-6)) if median_us > 0.0 else 0.0, "samples_per_s")
    return {
        "median_us": round(median_us, 4),
        "p95_us": round(p95_us, 4),
        "p99_us": round(p99_us, 4),
        "mean_us": round(mean_us, 4),
        "std_us": round(std_us, 4),
        "min_us": round(min_us, 4),
        "max_us": round(max_us, 4),
        "n_samples": int(times_us.size),
        "reps_per_sample": int(reps_per_sample),
        "samples_per_s": round(sps, 2),
    }


def benchmark_callable(
    fn: Callable[[], None],
    batch_size: int,
    target_time_s: float = 0.08,
    warmup_iters: int = 8,
    min_samples: int = 12,
    max_samples: int = 200,
) -> Dict[str, Any]:
    for _ in range(warmup_iters):
        fn()

    t0 = time.perf_counter_ns()
    fn()
    pilot_s = max((time.perf_counter_ns() - t0) * 1e-9, 1e-9)

    # Batch ultra-fast calls (< 15 us) to suppress OS clock jitter.
    if pilot_s < 1.5e-5:
        reps_per_sample = int(min(200, max(4, round(5e-5 / pilot_s))))
    else:
        reps_per_sample = 1

    est_per_sample = pilot_s * reps_per_sample
    n_samples = int(min(max_samples, max(min_samples, round(target_time_s / est_per_sample))))

    times_us = np.empty(n_samples, dtype=np.float64)
    for i in range(n_samples):
        s0 = time.perf_counter_ns()
        for _ in range(reps_per_sample):
            fn()
        s1 = time.perf_counter_ns()
        times_us[i] = (s1 - s0) * 1e-3 / reps_per_sample

    return _summarize_times_us(times_us, batch_size=batch_size, reps_per_sample=reps_per_sample)


def find_crossover(
    batch_sizes: List[int],
    cpu_p50: Dict[int, float],
    gpu_p50: Dict[int, float],
) -> Dict[str, Any]:
    first_gpu_win: Optional[int] = None
    b_star_interp: Optional[float] = None
    prev_b: Optional[int] = None
    prev_lr: Optional[float] = None
    for b in batch_sizes:
        c = cpu_p50.get(b)
        g = gpu_p50.get(b)
        if c is None or g is None or c <= 0.0 or g <= 0.0:
            continue
        lr = math.log(c / g)
        if lr >= 0.0 and first_gpu_win is None:
            first_gpu_win = b
            if prev_b is not None and prev_lr is not None and prev_lr < 0.0:
                frac = (0.0 - prev_lr) / (lr - prev_lr)
                b_star_interp = math.exp(math.log(prev_b) + frac * (math.log(b) - math.log(prev_b)))
            else:
                b_star_interp = float(b)
        prev_b = b
        prev_lr = lr
    return {
        "discrete_first_gpu_win_B": first_gpu_win,
        "log_interp_B_star": round(b_star_interp, 2) if b_star_interp is not None else None,
        "cpu_speedup_at_B1": (
            round(gpu_p50[1] / cpu_p50[1], 3) if (1 in cpu_p50 and 1 in gpu_p50 and cpu_p50[1] > 0) else None
        ),
    }


def _make_torch_runner(params_flat: np.ndarray, K: int, device: str) -> Callable[[Any], Any]:
    dev = torch.device(device)
    pf = torch.from_numpy(np.ascontiguousarray(params_flat, dtype=np.float32)).to(dev)
    o = 0
    W_mix = pf[o : o + 768].view(3, 16, 16); o += 768
    b_field = pf[o : o + 48].view(16, 3); o += 48
    R_pre = pf[o : o + 64].view(16, 4); o += 64
    R_post = pf[o : o + 64].view(16, 4); o += 64
    gamma = pf[o : o + 16]; o += 16
    alpha_base = pf[o : o + 16]; o += 16
    alpha_k = pf[o : o + 64]; o += 64
    dt_k = pf[o : o + 64]; o += 64

    Wxt, Wyt, Wzt = W_mix[0].t().contiguous(), W_mix[1].t().contiguous(), W_mix[2].t().contiguous()
    b0 = b_field.unsqueeze(0)
    g = gamma.view(1, 16, 1)
    ab = alpha_base.view(1, 16, 1)
    ak_list = [float(alpha_k[i].item()) for i in range(64)]
    dt_list = [float(dt_k[i].item()) for i in range(64)]

    def _qmul(a: Any, b: Any) -> Any:
        as_, ax, ay, az = a.unbind(-1)
        bs, bx, by, bz = b.unbind(-1)
        return torch.stack(
            (
                as_ * bs - ax * bx - ay * by - az * bz,
                as_ * bx + ax * bs + ay * bz - az * by,
                as_ * by - ax * bz + ay * bs + az * bx,
                as_ * bz + ax * by - ay * bx + az * bs,
            ),
            dim=-1,
        )

    def _rsand(r: Any, m_: Any) -> Any:
        nsq = (r * r).sum(dim=-1, keepdim=True)
        inv_s = 1.0 / nsq
        rs, rx, ry, rz = r.unbind(-1)
        r_rev = torch.stack((rs, -rx, -ry, -rz), dim=-1)
        return _qmul(_qmul(r, m_), r_rev) * inv_s

    rp = R_pre.unsqueeze(0)
    rq = R_post.unsqueeze(0)

    def _run(x: Any) -> Any:
        ones = torch.ones((x.shape[0], x.shape[1], 1), dtype=torch.float32, device=dev)
        with torch.inference_mode():
            m = _rsand(rp, x)
            for step in range(K):
                k_idx = step if step < 64 else 63
                mv = m[..., 1:]
                bx = b0[..., 0] + mv[..., 0] @ Wxt
                by = b0[..., 1] + mv[..., 1] @ Wyt
                bz = b0[..., 2] + mv[..., 2] @ Wzt
                b_eff = torch.stack((bx, by, bz), dim=-1)
                cross = torch.cross(mv, b_eff, dim=-1)
                omega = g * b_eff + (2.0 * ak_list[k_idx]) * ab * cross
                r_raw = torch.cat((ones, dt_list[k_idx] * omega), dim=-1)
                m = _rsand(r_raw, m)
            out = _rsand(rq, m)
        return out

    return _run


def run_sweep(
    cpu_lib_path: Path,
    cuda_lib_path: Optional[Path],
    batch_sizes: List[int],
    K: int = 4,
    target_time_s: float = 0.08,
    warmup_iters: int = 8,
    min_samples: int = 12,
    max_samples: int = 200,
    seed: int = 2026,
) -> Dict[str, Any]:
    f32p = ctypes.POINTER(ctypes.c_float)
    cpu_lib = load_cpu_lib(cpu_lib_path)
    omp_threads = int(cpu_lib.cl30_v2_max_threads())
    has_avx512 = bool(cpu_lib.cl30_v2_has_avx512())
    compiled_w = get_compiled_weights(cpu_lib)

    cuda_lib = load_cuda_lib(cuda_lib_path) if (cuda_lib_path is not None and cuda_lib_path.is_file()) else None
    has_cuda_fused = cuda_lib is not None and int(cuda_lib.cl30_v2_cuda_device_count()) > 0
    has_torch_cuda = bool(HAS_TORCH and torch.cuda.is_available())

    skipped_backends: Dict[str, str] = {}
    if omp_threads <= 1:
        skipped_backends["c_cpu_mt"] = "OpenMP disabled or omp_max_threads == 1"
    if not HAS_TORCH:
        skipped_backends["pytorch_cpu"] = "torch not installed"
        skipped_backends["pytorch_cuda"] = "torch not installed"
    elif not has_torch_cuda:
        skipped_backends["pytorch_cuda"] = "CUDA not available in torch"
    if cuda_lib is None:
        skipped_backends["cuda_sm90_fused"] = f"CUDA library not found ({cuda_lib_path})"
    elif not has_cuda_fused:
        skipped_backends["cuda_sm90_fused"] = "No CUDA device detected"

    torch_cpu_fn = _make_torch_runner(compiled_w, K, "cpu") if HAS_TORCH else None
    torch_cuda_fn = _make_torch_runner(compiled_w, K, "cuda:0") if has_torch_cuda else None

    rng = np.random.default_rng(seed)
    measurements: List[Dict[str, Any]] = []
    medians_by_backend: Dict[str, Dict[int, float]] = {}

    for B in batch_sizes:
        x_np = np.ascontiguousarray(rng.standard_normal((B, S_DEFAULT, 4)).astype(np.float32))
        x_np /= np.linalg.norm(x_np, axis=-1, keepdims=True)
        y_np = np.empty_like(x_np)
        x_cptr = x_np.ctypes.data_as(f32p)
        y_cptr = y_np.ctypes.data_as(f32p)

        def _record(backend: str, stats: Dict[str, Any]) -> None:
            row = {"backend": backend, "batch_size": int(B), "K": int(K), **stats}
            measurements.append(row)
            medians_by_backend.setdefault(backend, {})[int(B)] = float(stats["median_us"])

        # 1. Native C CPU 1T
        stats_1t = benchmark_callable(
            lambda: cpu_lib.cl30_v2_forward_compiled_1t(B, K, x_cptr, y_cptr),
            batch_size=B,
            target_time_s=target_time_s,
            warmup_iters=warmup_iters,
            min_samples=min_samples,
            max_samples=max_samples,
        )
        _record("c_cpu_1t", stats_1t)

        # 2. Native C CPU MT (only when OpenMP threads > 1)
        if omp_threads > 1:
            stats_mt = benchmark_callable(
                lambda: cpu_lib.cl30_v2_forward_compiled_mt(B, K, x_cptr, y_cptr),
                batch_size=B,
                target_time_s=target_time_s,
                warmup_iters=warmup_iters,
                min_samples=min_samples,
                max_samples=max_samples,
            )
            _record("c_cpu_mt", stats_mt)

        # 3. PyTorch CPU
        if torch_cpu_fn is not None:
            x_t = torch.from_numpy(x_np)
            stats_pt = benchmark_callable(
                lambda: torch_cpu_fn(x_t),
                batch_size=B,
                target_time_s=target_time_s,
                warmup_iters=warmup_iters,
                min_samples=min_samples,
                max_samples=max_samples,
            )
            _record("pytorch_cpu", stats_pt)

        # 4. PyTorch CUDA eager (device-resident + sync)
        if torch_cuda_fn is not None:
            x_d = torch.from_numpy(x_np).to("cuda:0")
            torch.cuda.synchronize()

            def _pt_cuda_step() -> None:
                torch_cuda_fn(x_d)
                torch.cuda.synchronize()

            stats_ptc = benchmark_callable(
                _pt_cuda_step,
                batch_size=B,
                target_time_s=target_time_s,
                warmup_iters=warmup_iters,
                min_samples=min_samples,
                max_samples=max_samples,
            )
            _record("pytorch_cuda", stats_ptc)

        # 5. Native Hopper sm_90 fused CUDA kernel (event, sync, e2e)
        if has_cuda_fused and cuda_lib is not None:
            d_in = f32p()
            d_out = f32p()
            assert cuda_lib.cl30_v2_cuda_alloc_f32(x_np.size, ctypes.byref(d_in)) == 0
            assert cuda_lib.cl30_v2_cuda_alloc_f32(y_np.size, ctypes.byref(d_out)) == 0
            try:
                assert cuda_lib.cl30_v2_cuda_memcpy_h2d(d_in, x_cptr, x_np.size) == 0
                n_ev = 120 if B <= 16384 else 60
                ev_ms = np.empty(n_ev, dtype=np.float32)
                assert cuda_lib.cl30_v2_cuda_launch_timed_ms(
                    B, K, d_in, d_out, None, warmup_iters, n_ev, ev_ms.ctypes.data_as(f32p)
                ) == 0
                ev_us = ev_ms.astype(np.float64) * 1000.0
                _record("cuda_sm90_fused_event", _summarize_times_us(ev_us, batch_size=B, reps_per_sample=1))

                stats_cusync = benchmark_callable(
                    lambda: cuda_lib.cl30_v2_cuda_launch(B, K, d_in, d_out, None, 1),
                    batch_size=B,
                    target_time_s=target_time_s,
                    warmup_iters=warmup_iters,
                    min_samples=min_samples,
                    max_samples=max_samples,
                )
                _record("cuda_sm90_fused_sync", stats_cusync)

                stats_cue2e = benchmark_callable(
                    lambda: cuda_lib.cl30_v2_cuda_e2e(B, K, x_cptr, y_cptr, d_in, d_out, None),
                    batch_size=B,
                    target_time_s=target_time_s,
                    warmup_iters=warmup_iters,
                    min_samples=min_samples,
                    max_samples=max_samples,
                )
                _record("cuda_sm90_fused_e2e", stats_cue2e)
            finally:
                cuda_lib.cl30_v2_cuda_free(d_in)
                cuda_lib.cl30_v2_cuda_free(d_out)

    crossovers: Dict[str, Any] = {}
    cpu_backends = [b for b in ("c_cpu_1t", "c_cpu_mt", "pytorch_cpu") if b in medians_by_backend]
    gpu_backends = [
        b for b in ("cuda_sm90_fused_event", "cuda_sm90_fused_sync", "cuda_sm90_fused_e2e", "pytorch_cuda")
        if b in medians_by_backend
    ]
    for cb in cpu_backends:
        for gb in gpu_backends:
            crossovers[f"{cb}_vs_{gb}"] = find_crossover(
                batch_sizes, medians_by_backend[cb], medians_by_backend[gb]
            )

    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count_os": os.cpu_count(),
        "cpu_lib_path": str(cpu_lib_path.resolve()),
        "has_avx512_compiled": has_avx512,
        "omp_max_threads": omp_threads,
        "params_count": PARAMS_COUNT,
        "params_bytes": PARAMS_COUNT * 4,
        "spinor_count": S_DEFAULT,
        "K": int(K),
        "batch_sizes": [int(b) for b in batch_sizes],
        "warmup_iters": int(warmup_iters),
        "backends_run": sorted(medians_by_backend.keys()),
        "backends_skipped": skipped_backends,
        "crossovers": crossovers,
        "measurements": measurements,
    }


def write_csv(rows: List[Dict[str, Any]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "backend",
        "batch_size",
        "K",
        "median_us",
        "p95_us",
        "p99_us",
        "mean_us",
        "std_us",
        "min_us",
        "max_us",
        "n_samples",
        "reps_per_sample",
        "samples_per_s",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Metriplectic Clifford v2 hardware latency & throughput sweep.")
    parser.add_argument("--cpu-lib", type=Path, default=_default_cpu_lib())
    parser.add_argument("--cuda-lib", type=Path, default=_default_cuda_lib())
    parser.add_argument(
        "--batch-sizes",
        type=str,
        default=",".join(str(b) for b in DEFAULT_BATCH_SIZES),
        help="Comma-separated batch sizes",
    )
    parser.add_argument("--k-steps", type=int, default=4)
    parser.add_argument("--target-time-s", type=float, default=0.08)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--min-samples", type=int, default=12)
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args(argv)

    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    res = run_sweep(
        cpu_lib_path=args.cpu_lib,
        cuda_lib_path=args.cuda_lib,
        batch_sizes=batch_sizes,
        K=args.k_steps,
        target_time_s=args.target_time_s,
        warmup_iters=args.warmup,
        min_samples=args.min_samples,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    encoded = json.dumps(res, indent=2, allow_nan=False)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(encoded + "\n", encoding="utf-8")
    if args.out_csv is not None:
        write_csv(res["measurements"], args.out_csv)
    print(encoded)
    return 0


if __name__ == "__main__":
    sys.exit(main())
