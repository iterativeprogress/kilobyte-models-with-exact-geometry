#!/usr/bin/env python3
"""Live H100 M7 verification on CUDA_VISIBLE_DEVICES=0 (#435).

1. Trains M7 MHD-64K (seed=0, B=2, max_sub_dt=0.125, steps=800, ckpt=False) on
   /root/frontier_exp/datasets/p0_pilot/, saves checkpoint to
   /root/frontier_exp/raw/checkpoints/MHD-64K_p0m7_seed0.pt, empties cache,
   evaluates 20 tau_0 fp64-stepper rollouts on R1a/R1b + k=1..10 log10(E_p/E_g).
2. Runs B2b 5x5 val-only grid {0.0, 0.1, 0.25, 0.5, 1.0}^2 and evaluates test.
3. Runs end-to-end MHD-64K -> X-Ray -> MHD-512B into /root/frontier_exp/logs/p0_m7_xray/.
4. Writes /root/frontier_exp/raw/p0_m7_verify.json (strict allow_nan=False).
"""

from __future__ import annotations

import datetime as dt_mod
import gc
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _dump_strict(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _eval_with_spectra(
    model_name: str,
    model: Any,
    trajs: Sequence[Dict[str, Any]],
    floors: Dict[str, float],
    dev: Any,
    max_sub_dt: float = 0.08,
    is_v2: bool = True,
) -> List[Dict[str, Any]]:
    import torch
    from src.data.mhd_metrics import compute_isotropic_spectra, compute_j_les, compute_short_horizon_rel_l2
    from src.models.mhd_stepper_v2 import MetriplecticMhdStepperV2

    if hasattr(model, "eval"):
        model.eval()
    st_dt = torch.float64 if is_v2 else torch.float32
    stepper = MetriplecticMhdStepperV2(
        N=32, k_c=10, eps_r=float(floors["eps_r"]), stepper_dtype=st_dt
    ).to(dev)
    per_traj: List[Dict[str, Any]] = []

    for tr in trajs:
        t0_wall = time.perf_counter()
        times = tr["times"]
        t_steps = int(tr["u"].shape[0])
        nu, eta, mu_1 = float(tr["nu"]), float(tr["eta"]), float(tr["mu_1"])
        f_obj = tr.get("forcing_obj")

        u_cur = tr["u"][0].unsqueeze(0).to(dev, dtype=st_dt)
        b_cur = tr["b"][0].unsqueeze(0).to(dev, dtype=st_dt)
        r_cur = tr["r"][0].unsqueeze(0).to(dev, dtype=st_dt) if is_v2 else torch.zeros_like(tr["r"][0].unsqueeze(0), device=dev, dtype=st_dt)

        preds_u = [u_cur.squeeze(0).detach().cpu().to(torch.float32)]
        preds_b = [b_cur.squeeze(0).detach().cpu().to(torch.float32)]

        e0 = float((stepper.harness.energy_bar(u_cur, b_cur) + (stepper.harness.energy_sgs(r_cur) if is_v2 else 0.0)).item())
        cum_mol = cum_filt = cum_diss = cum_pin_upper = 0.0
        max_ledger_rel = max_b8b_excess = max_div_spec = max_div_fd = 0.0
        s1_fb = lyap_violations = 0
        prev_e = e0
        diverged = False
        div_reason: Optional[str] = None

        with torch.no_grad():
            for t_idx in range(t_steps - 1):
                t_a, t_b = float(times[t_idx]), float(times[t_idx + 1])
                dt_total = max(1e-9, t_b - t_a)
                n_sub = max(1, int(math.ceil(dt_total / max_sub_dt)))
                sub_dt = dt_total / float(n_sub)
                for s_i in range(n_sub):
                    f_pair = None
                    if f_obj is not None:
                        t_mid = t_a + (s_i + 0.5) * sub_dt
                        f_step = int(round(t_mid / max(1e-12, float(f_obj.dt))))
                        fu, fb = f_obj.field_at_step(f_step, 32, device=dev, dtype=st_dt)
                        f_pair = (fu, fb)
                        dv = stepper.dV
                        e_lin = float(((u_cur.squeeze(0).double() * fu.double()).sum() + (b_cur.squeeze(0).double() * fb.double()).sum()).item()) * dv
                        e_quad = 0.5 * float(((fu.double() ** 2).sum() + (fb.double() ** 2).sum()).item()) * dv
                        cum_pin_upper += max(0.0, sub_dt * e_lin + (sub_dt ** 2) * e_quad)
                    try:
                        if is_v2:
                            u_cur, b_cur, r_cur, info = stepper(
                                u_cur, b_cur, r_cur, closure=model, tau=sub_dt,
                                nu=nu, eta=eta, forcing=f_pair, mu_1=mu_1, floors=floors,
                                track_diagnostics=True,
                            )
                            de_m = float(info["delta_e_mol"].item())
                            de_f = float(info["delta_e_filt"].item())
                            de_d = float(info["delta_e_diss"].item())
                            et = float(info["E_tot"].item())
                            max_div_spec = max(max_div_spec, float(info["div_spec_max"]))
                            max_div_fd = max(max_div_fd, float(info["div_fd_inc_max"]))
                            s1_fb += int(info["s1_fallback_count"])
                        else:
                            u_cur, b_cur, r_cur, info = model.step(
                                u_cur, b_cur, r_cur, sub_dt, nu, eta,
                                forcing=f_pair, mu_1=mu_1, floors=floors, track_diagnostics=True,
                            )
                            s4_i = info.get("s4", {})
                            s1_i = info.get("s1", {})
                            dm = s4_i.get("delta_e_mol", 0.0)
                            df = s4_i.get("delta_e_filt", 0.0)
                            de_m = float(dm.item()) if hasattr(dm, "item") else float(dm)
                            de_f = float(df.item()) if hasattr(df, "item") else float(df)
                            de_d = 0.0
                            et = float(stepper.harness.energy_bar(u_cur, b_cur).item())
                            max_div_spec = max(max_div_spec, float(s4_i.get("div_spec_max", 0.0)))
                            s1_fb += int(s1_i.get("s1_fallback_count", 0)) if isinstance(s1_i, dict) else 0
                    except Exception as exc:
                        diverged = True
                        div_reason = f"t{t_idx}_s{s_i}: {type(exc).__name__}: {exc}"
                        break

                    if not (
                        bool(torch.isfinite(u_cur).all().item())
                        and bool(torch.isfinite(b_cur).all().item())
                        and bool(torch.isfinite(r_cur).all().item())
                    ):
                        diverged = True
                        div_reason = f"non_finite_t{t_idx}_s{s_i}"
                        break

                    cum_mol += de_m
                    cum_filt += de_f
                    cum_diss += de_d
                    if not tr["is_forced"]:
                        ledger = et + cum_mol + cum_filt
                        max_ledger_rel = max(max_ledger_rel, abs(ledger - e0) / max(abs(e0), 1e-12))
                        if (et - prev_e) > (1e-12 if is_v2 else 1e-6):
                            lyap_violations += 1
                    else:
                        max_b8b_excess = max(max_b8b_excess, et - (e0 + cum_pin_upper))
                    prev_e = et

                if diverged:
                    break
                preds_u.append(u_cur.squeeze(0).detach().cpu().to(torch.float32))
                preds_b.append(b_cur.squeeze(0).detach().cpu().to(torch.float32))

        if diverged or len(preds_u) != t_steps:
            per_traj.append({
                "id": tr["traj_id"], "regime": tr["regime_id"], "is_forced": tr["is_forced"],
                "diverged": True, "div_reason": div_reason, "j_les": None,
                "eval_wall_sec": time.perf_counter() - t0_wall,
            })
            continue

        u_pred_t = torch.stack(preds_u, dim=0)
        b_pred_t = torch.stack(preds_b, dim=0)
        j_res = compute_j_les(
            {"u": u_pred_t, "b": b_pred_t}, {"u": tr["u"], "b": tr["b"]},
            floors=floors, regime=tr["regime_id"], k_c=10, times=times,
        )
        sh_res = compute_short_horizon_rel_l2(
            {"u": u_pred_t, "b": b_pred_t}, {"u": tr["u"], "b": tr["b"]}, times
        )

        # Compute signed per-shell log10(E_pred(k) / E_gt(k)) for k=1..10 over active window.
        eps_e = float(floors["eps_E"])
        t_lo = 2.0 if tr["is_forced"] else 1.0
        act_idx = [i for i, t_v in enumerate(times) if t_v >= t_lo - 1e-9]
        log_ratio_eu = torch.zeros(10, dtype=torch.float64)
        log_ratio_eb = torch.zeros(10, dtype=torch.float64)
        for i in act_idx:
            sp_p = compute_isotropic_spectra(u_pred_t[i], b_pred_t[i], k_c=10)
            sp_g = compute_isotropic_spectra(tr["u"][i], tr["b"][i], k_c=10)
            log_ratio_eu += torch.log10((sp_p["E_u"].cpu() + eps_e) / (sp_g["E_u"].cpu() + eps_e))
            log_ratio_eb += torch.log10((sp_p["E_b"].cpu() + eps_e) / (sp_g["E_b"].cpu() + eps_e))
        log_ratio_eu /= max(len(act_idx), 1)
        log_ratio_eb /= max(len(act_idx), 1)

        q_filt_ratio = (cum_filt / max(cum_diss, 1e-12)) if (is_v2 and cum_diss > 0.0) else (0.0 if cum_filt == 0.0 else None)
        per_traj.append({
            "id": tr["traj_id"],
            "regime": tr["regime_id"],
            "is_forced": tr["is_forced"],
            "diverged": bool(j_res["diverged"]),
            "j_les": j_res.get("j_les"),
            "E_log_Eu": j_res.get("E_log_Eu"),
            "E_log_EB": j_res.get("E_log_EB"),
            "E_Hm": j_res.get("E_Hm"),
            "E_Hc": j_res.get("E_Hc"),
            "E_PDF_j": j_res.get("E_PDF_j"),
            "rel_l2_1_5": sh_res["rel_l2_mean"],
            "max_ledger_rel_drift": max_ledger_rel if not tr["is_forced"] else None,
            "forced_b8b_max_excess": max_b8b_excess if tr["is_forced"] else None,
            "max_div_spec": max_div_spec,
            "max_div_fd_inc": max_div_fd,
            "q_filt_over_dEdiss": q_filt_ratio,
            "s1_fallback_count": s1_fb,
            "lyapunov_violations": lyap_violations,
            "signed_log10_Eu_ratio_k1_10": [round(float(x), 4) for x in log_ratio_eu.tolist()],
            "signed_log10_EB_ratio_k1_10": [round(float(x), 4) for x in log_ratio_eb.tolist()],
            "eval_wall_sec": time.perf_counter() - t0_wall,
        })
    return per_traj


def main() -> int:
    import torch
    from experiments.run_mhd_campaign import (
        DEFAULT_CURRICULUM,
        _make_stepper_adapter,
        train_mhd_closure,
    )
    from experiments.run_plans.run_p0v2_pilot_live import _load_p0_dataset
    from src.baselines.mhd_baselines import build_mhd_baseline, get_mhd_hpo_grids
    from src.models import mhd_stepper_v2 as stepper_mod
    from src.models.mhd_cl30_closure import build_mhd_closure
    from src.models.mhd_xray import run_mhd_xray_pipeline

    torch.set_num_threads(min(8, os.cpu_count() or 8))
    dev = torch.device("cuda")
    raw_dir = Path("/root/frontier_exp/raw")
    ckpt_dir = raw_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    xray_dir = Path("/root/frontier_exp/logs/p0_m7_xray")
    manifest = json.loads((raw_dir / "p0_split_manifest.json").read_text(encoding="utf-8"))
    floors = manifest["floors"]
    splits = _load_p0_dataset(manifest)

    print("[M7-GPU0] START MHD-64K (seed=0, B=2, sub_dt=0.125, steps=800, ckpt=False)", flush=True)
    torch.cuda.reset_peak_memory_stats()
    model = build_mhd_closure("MHD-64K").to(dev)
    ln_count = sum(1 for mod in model.modules() if isinstance(mod, torch.nn.LayerNorm))
    param_count = sum(p.numel() for p in model.parameters())
    init_skips = [float(x) for x in model.out_skips.detach().cpu().tolist()]
    init_spec = model.spec_coeff.detach().cpu().tolist()

    tr0 = splits["test"][0]
    with torch.no_grad():
        oi = model(tr0["u"][0].unsqueeze(0).to(dev), tr0["b"][0].unsqueeze(0).to(dev), tr0["r"][0].unsqueeze(0).to(dev),
                   nu=tr0["nu"], eta=tr0["eta"], h_grid=2*math.pi/32.0, delta_cut=math.pi/10.0, floors=floors)
        tr_nu_init = float((oi["nu_w"][:,0,0]+oi["nu_w"][:,1,1]+oi["nu_w"][:,2,2]).mean().item())

    train_adapter = _make_stepper_adapter(
        is_v2=True, stepper_mod=stepper_mod, floors=floors,
        max_sub_dt=0.125, track_diagnostics=False, stepper_dtype=torch.float32,
    )
    train_res = train_mhd_closure(
        model, train_adapter, splits["train"], seed=0, total_steps=800,
        enable_stage0_warmstart=True, stage0_frac=0.08, curriculum=DEFAULT_CURRICULUM,
        batch_size=2, floors=floors, lr=2.0e-3, lambda_eq=1.0e-2,
        use_bf16_autocast=False, use_checkpointing=False, device=dev,
    )
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)

    ckpt_path = ckpt_dir / "MHD-64K_p0m7_seed0.pt"
    tmp_ckpt = ckpt_path.with_suffix(".tmp.pt")
    torch.save(model.state_dict(), tmp_ckpt)
    os.replace(tmp_ckpt, ckpt_path)
    gc.collect()
    torch.cuda.empty_cache()

    final_skips = [float(x) for x in model.out_skips.detach().cpu().tolist()]
    final_spec = model.spec_coeff.detach().cpu().tolist()
    with torch.no_grad():
        of = model(tr0["u"][0].unsqueeze(0).to(dev), tr0["b"][0].unsqueeze(0).to(dev), tr0["r"][0].unsqueeze(0).to(dev),
                   nu=tr0["nu"], eta=tr0["eta"], h_grid=2*math.pi/32.0, delta_cut=math.pi/10.0, floors=floors)
        tr_nu_final = float((of["nu_w"][:,0,0]+of["nu_w"][:,1,1]+of["nu_w"][:,2,2]).mean().item())

    val_eval = _eval_with_spectra("MHD-64K", model, splits["val"], floors, dev, max_sub_dt=0.08, is_v2=True)
    test_eval = _eval_with_spectra("MHD-64K", model, splits["test"], floors, dev, max_sub_dt=0.08, is_v2=True)
    test_j = [x["j_les"] for x in test_eval if x["j_les"] is not None]
    mean_j = sum(test_j) / len(test_j) if len(test_j) == len(test_eval) and test_j else None
    print(f"[M7-GPU0] DONE MHD-64K: train={train_res['wall_time_sec']:.1f}s peak={peak_vram_mb:.0f}MB loss={train_res['final_loss']} mean_J={mean_j}", flush=True)
    for t in test_eval:
        print(f"  {t['id']} J={t['j_les']:.5f} Eu={t['E_log_Eu']:.4f} EB={t['E_log_EB']:.4f} Hm={t['E_Hm']:.4f} Hc={t['E_Hc']:.4f} PDFj={t['E_PDF_j']:.4f} rel15={t['rel_l2_1_5']:.4f} dE={t['max_ledger_rel_drift']} Qr={t['q_filt_over_dEdiss']:.3e}", flush=True)

    # B2b 5x5 expanded val-only grid ({0.0, 0.1, 0.25, 0.5, 1.0}^2).
    print("[M7-GPU0] START B2b 5x5 val grid...", flush=True)
    b2b_grid = get_mhd_hpo_grids().get("B2b", {})
    c_lu_vals = b2b_grid.get("c_L_u", [0.0, 0.1, 0.25, 0.5, 1.0])
    c_lb_vals = b2b_grid.get("c_L_b", [0.0, 0.1, 0.25, 0.5, 1.0])
    best_cfg = {"c_L_u": 0.0, "c_L_b": 0.0}
    best_val = float("inf")
    b2b_trials: List[Dict[str, Any]] = []
    for cu in c_lu_vals:
        for cb in c_lb_vals:
            cand = build_mhd_baseline("B2b", c_L_u=float(cu), c_L_b=float(cb)).to(dev)
            ve = _eval_with_spectra("B2b", cand, splits["val"], floors, dev, max_sub_dt=0.08, is_v2=False)
            vals = [x["j_les"] for x in ve if x["j_les"] is not None]
            sc = sum(vals) / len(vals) if len(vals) == len(ve) and vals else float("inf")
            b2b_trials.append({"c_L_u": float(cu), "c_L_b": float(cb), "val_j_les": sc if math.isfinite(sc) else None})
            if sc < best_val:
                best_val = sc
                best_cfg = {"c_L_u": float(cu), "c_L_b": float(cb)}
    b2b_best = build_mhd_baseline("B2b", **best_cfg).to(dev)
    b2b_test = _eval_with_spectra("B2b", b2b_best, splits["test"], floors, dev, max_sub_dt=0.08, is_v2=False)
    b2b_tj = [x["j_les"] for x in b2b_test if x["j_les"] is not None]
    b2b_mean = sum(b2b_tj) / len(b2b_tj) if b2b_tj else None
    print(f"[M7-GPU0] DONE B2b 5x5: best={best_cfg} val={best_val:.5f} test_mean_J={b2b_mean}", flush=True)

    # Landmine Check #3: End-to-end MHD-64K -> X-Ray -> MHD-512B (train sample state only!).
    print("[M7-GPU0] START X-Ray pipeline check...", flush=True)
    xray_report: Dict[str, Any] = {"status": "FAIL"}
    try:
        tr_samp = splits["train"][0]
        sample_state = (
            tr_samp["u"][0].unsqueeze(0).to(dev, dtype=torch.float32),
            tr_samp["b"][0].unsqueeze(0).to(dev, dtype=torch.float32),
            tr_samp["r"][0].unsqueeze(0).to(dev, dtype=torch.float32),
        )
        xr = run_mhd_xray_pipeline(
            model, sample_state=sample_state, out_dir=xray_dir,
            nu=float(tr_samp["nu"]), eta=float(tr_samp["eta"]),
        )
        m512 = xr["stage3"]["model_512b"].to(dev)
        m512_eval = _eval_with_spectra("MHD-512B_xray", m512, splits["test"], floors, dev, max_sub_dt=0.08, is_v2=True)
        m512_tj = [x["j_les"] for x in m512_eval if x["j_les"] is not None]
        xray_report = {
            "status": "PASS",
            "active_symbolic_terms": xr["stage3"]["active_symbolic_terms"],
            "header_full_bytes": xr["header_full"]["total_bytes"],
            "header_full_sha256": xr["header_full"]["header_sha256"],
            "header_512b_bytes": xr["header_512b"]["total_bytes"],
            "header_512b_sha256": xr["header_512b"]["header_sha256"],
            "ir_sha256": xr["ir_sha256"],
            "stage1_summary": {k: v for k, v in xr["stage1"].items() if isinstance(v, (int, float, bool, str))},
            "stage2_summary": {k: v for k, v in xr["stage2"].items() if isinstance(v, (int, float, bool, str))},
            "mhd_512b_online_test_mean_J": (sum(m512_tj) / len(m512_tj)) if len(m512_tj) == len(m512_eval) and m512_tj else None,
            "mhd_512b_online_test_eval": m512_eval,
        }
        print(f"[M7-GPU0] X-RAY PASS: active_terms={xr['stage3']['active_symbolic_terms']} full={xr['header_full']['total_bytes']}B 512b={xr['header_512b']['total_bytes']}B m512_J={xray_report['mhd_512b_online_test_mean_J']}", flush=True)
    except Exception as exc:
        xray_report = {
            "status": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-2000:],
        }
        print(f"[M7-GPU0] X-RAY FAIL: {xray_report['error']}", flush=True)

    # Load previous P0-v3 reference numbers for direct comparison.
    prev_ref: Dict[str, Any] = {}
    prev_details_p = raw_dir / "p0_pilot_details.json"
    if prev_details_p.is_file():
        pd = json.loads(prev_details_p.read_text(encoding="utf-8"))
        for k, v in pd.get("stage_d_models", {}).items():
            prev_ref[k] = {
                "test_mean_j_les": v.get("test_mean_j_les"),
                "r1a_j_les": next((t.get("j_les") for t in v.get("test_eval", []) if t.get("regime") == "R1a"), None),
                "r1b_j_les": next((t.get("j_les") for t in v.get("test_eval", []) if t.get("regime") == "R1b"), None),
            }

    out = {
        "schema_version": "p0_m7_verify_v1",
        "timestamp_utc": dt_mod.datetime.now(dt_mod.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mhd_64k_m7": {
            "param_count": param_count,
            "layer_norm_count": ln_count,
            "checkpoint_path": str(ckpt_path),
            "train_wall_sec": float(train_res["wall_time_sec"]),
            "peak_vram_mb": peak_vram_mb,
            "train_diverged": bool(train_res["diverged"]),
            "final_loss": train_res["final_loss"],
            "loss_history_tail": train_res.get("loss_history_tail", []),
            "mean_eq_residual": train_res.get("mean_eq_residual"),
            "init_out_skips": init_skips,
            "trained_out_skips": final_skips,
            "init_spec_coeff": init_spec,
            "trained_spec_coeff": final_spec,
            "tr_nu_w_mean_init": tr_nu_init,
            "tr_nu_w_mean_final": tr_nu_final,
            "test_mean_j_les": mean_j,
            "val_eval": val_eval,
            "test_eval": test_eval,
        },
        "b2b_5x5": {
            "grid_c_L_u": [float(x) for x in c_lu_vals],
            "grid_c_L_b": [float(x) for x in c_lb_vals],
            "best_cfg": best_cfg,
            "best_val_j_les": best_val if math.isfinite(best_val) else None,
            "test_mean_j_les": b2b_mean,
            "val_trials": b2b_trials,
            "test_eval": b2b_test,
        },
        "xray_e2e_check": xray_report,
        "p0v3_reference_models": prev_ref,
    }
    out_path = raw_dir / "p0_m7_verify.json"
    _dump_strict(out_path, out)
    print(f"[M7-GPU0] SAVED {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
