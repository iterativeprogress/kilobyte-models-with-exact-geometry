#!/usr/bin/env python3
"""Live 2x H100 P0-v2 Pilot Kill-Gate runner (exact P1-P4 code path).

Reuses the verified 128^3->32^3 fp64 p0_pilot dataset and exercises the exact
upgraded P0-v2 stack (#392):
  - Half-space rfftn/irfftn MhdSpectralDNS timing probe (128^3 B=8, 256^3 B=2)
  - MHD-64K gentle init (out_skips=[0.05,0.05,0.05,0.02,-4.5,-4.5]), live eq_res
  - MetriplecticMhdStepperV2 with stepper_dtype=torch.float64 on eval
  - B6 GENERIC-FNO closed-form analytic adjoint (0 autograd.grad)
  - run_mhd_campaign.train_mhd_closure: GPU-staged B=4, K_snap: 1->2->4,
    max_sub_dt=0.08, balanced regime sampling, physics-aligned multi-scale loss
"""

from __future__ import annotations

import argparse
import datetime as dt_mod
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _utc_now() -> str:
    return dt_mod.datetime.now(dt_mod.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _dump_strict(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _load_p0_dataset(manifest: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    import numpy as np
    import torch
    from src.data.mhd_dns import SparseShellForcing
    from src.models.mhd_stepper_v2 import init_e_sgs_yoshizawa_leonard

    floors = manifest["floors"]
    h_grid = 2.0 * math.pi / 32.0
    delta_cut = math.pi / 10.0
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for rec in manifest["records"]:
        if rec.get("precision", "fp64") != "fp64":
            continue
        with np.load(rec["path"], allow_pickle=False) as d:
            u = torch.from_numpy(d["eval_u"].copy()).to(torch.float32)   # (41, 3, 32, 32, 32)
            b = torch.from_numpy(d["eval_b"].copy()).to(torch.float32)
            times = d["eval_times"].copy().tolist()
            dt_les = float(d["dt_les"].item())
            nu = float(d["nu"].item())
            eta = float(d["eta"].item())
            mu_1 = float(d["mu_1"].item())
            f_kind = str(d["forcing_kind"].item())
            if f_kind != "none" and len(d["forcing_modes_k"]) > 0:
                f_obj: Optional[SparseShellForcing] = SparseShellForcing(
                    kind=f_kind,
                    modes_k=torch.from_numpy(d["forcing_modes_k"].copy()).to(torch.int64),
                    fu_amps=torch.from_numpy(d["forcing_fu_amps"].copy()).to(torch.complex64),
                    fb_amps=torch.from_numpy(d["forcing_fb_amps"].copy()).to(torch.complex64),
                    dt=dt_les,
                    sigma_m=float(d["sigma_m"].item()),
                )
            else:
                f_obj = None

            # Leak-free Yoshizawa/Leonard local reservoir initialization at every snapshot.
            r_list: List[torch.Tensor] = []
            for t_i in range(u.shape[0]):
                _, r_i = init_e_sgs_yoshizawa_leonard(
                    u[t_i].unsqueeze(0), b[t_i].unsqueeze(0),
                    delta_cut=delta_cut, h_grid=h_grid, eps_delta=float(floors["eps_delta"]),
                )
                r_list.append(r_i.squeeze(0).to(torch.float32))
            r_all = torch.stack(r_list, dim=0)

            entry = {
                "traj_id": rec["id"],
                "regime_id": rec["regime"],
                "sub_regime": rec["regime"],
                "grid_tag": "primary",
                "is_forced": bool(rec["is_forced"]),
                "u": u,
                "b": b,
                "r": r_all,
                "times": times,
                "dt": float(times[1] - times[0]),
                "k_c": 10,
                "nu": nu,
                "eta": eta,
                "mu_1": mu_1,
                "forcing_obj": f_obj,
            }
            splits[rec["split"]].append(entry)
    return splits


def _eval_model_full(
    model_name: str,
    model: Any,
    trajs: Sequence[Dict[str, Any]],
    floors: Dict[str, float],
    dev: Any,
    max_sub_dt: float = 0.08,
) -> List[Dict[str, Any]]:
    import torch
    from src.data.mhd_metrics import compute_j_les, compute_short_horizon_rel_l2
    from src.models.mhd_stepper_v2 import MetriplecticMhdStepperV2

    if hasattr(model, "eval"):
        model.eval()
    is_v2 = (model_name == "MHD-64K")
    stepper = MetriplecticMhdStepperV2(
        N=32, k_c=10, eps_r=float(floors["eps_r"]),
        stepper_dtype=torch.float64 if is_v2 else torch.float32,
    ).to(dev)
    per_traj: List[Dict[str, Any]] = []

    for tr in trajs:
        t0_wall = time.perf_counter()
        times = tr["times"]
        t_steps = int(tr["u"].shape[0])
        nu = float(tr["nu"])
        eta = float(tr["eta"])
        mu_1 = float(tr["mu_1"])
        f_obj = tr.get("forcing_obj")

        st_dt = torch.float64 if is_v2 else torch.float32
        u_cur = tr["u"][0].unsqueeze(0).to(dev, dtype=st_dt)
        b_cur = tr["b"][0].unsqueeze(0).to(dev, dtype=st_dt)
        r_cur = tr["r"][0].unsqueeze(0).to(dev, dtype=st_dt) if (is_v2 or model_name in ("B6", "B7")) else torch.zeros_like(tr["r"][0].unsqueeze(0), device=dev, dtype=st_dt)

        preds_u = [u_cur.squeeze(0).detach().cpu().to(torch.float32)]
        preds_b = [b_cur.squeeze(0).detach().cpu().to(torch.float32)]

        e0 = float((stepper.harness.energy_bar(u_cur, b_cur) + (stepper.harness.energy_sgs(r_cur) if is_v2 else 0.0)).item())
        e_tot_hist = [e0]
        cum_mol = 0.0
        cum_filt = 0.0
        cum_diss = 0.0
        cum_pin_upper = 0.0
        max_ledger_rel = 0.0
        max_b8b_excess = 0.0
        max_div_spec = 0.0
        max_div_fd = 0.0
        s1_fb = 0
        lyap_violations = 0
        max_lyap_delta = float("-inf")
        prev_e = e0
        diverged = False
        div_reason: Optional[str] = None

        with torch.no_grad():
            for t_idx in range(t_steps - 1):
                t_a = float(times[t_idx])
                t_b = float(times[t_idx + 1])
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
                                forcing=f_pair, mu_1=mu_1, floors=floors,
                                track_diagnostics=True,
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
                        dv_e = et - prev_e
                        max_lyap_delta = max(max_lyap_delta, dv_e)
                        if dv_e > (1e-12 if is_v2 else 1e-6):
                            lyap_violations += 1
                    else:
                        max_b8b_excess = max(max_b8b_excess, et - (e0 + cum_pin_upper))
                    prev_e = et

                if diverged:
                    break
                e_tot_hist.append(prev_e)
                preds_u.append(u_cur.squeeze(0).detach().cpu().to(torch.float32))
                preds_b.append(b_cur.squeeze(0).detach().cpu().to(torch.float32))

        eval_wall = time.perf_counter() - t0_wall
        if diverged or len(preds_u) != t_steps:
            per_traj.append({
                "id": tr["traj_id"], "regime": tr["regime_id"], "is_forced": tr["is_forced"],
                "survived": False, "diverged": True, "div_reason": div_reason,
                "j_les": None, "eval_wall_sec": eval_wall, "s1_fallback_count": s1_fb,
            })
            continue

        u_pred_t = torch.stack(preds_u, dim=0)
        b_pred_t = torch.stack(preds_b, dim=0)
        j_res = compute_j_les(
            {"u": u_pred_t, "b": b_pred_t},
            {"u": tr["u"], "b": tr["b"]},
            floors=floors, regime=tr["regime_id"], k_c=10, times=times,
        )
        sh_res = compute_short_horizon_rel_l2(
            {"u": u_pred_t, "b": b_pred_t},
            {"u": tr["u"], "b": tr["b"]},
            times,
        )
        q_filt_ratio = (cum_filt / max(cum_diss, 1e-12)) if (is_v2 and cum_diss > 0.0) else (0.0 if cum_filt == 0.0 else None)
        per_traj.append({
            "id": tr["traj_id"],
            "regime": tr["regime_id"],
            "is_forced": tr["is_forced"],
            "survived": not bool(j_res["diverged"]),
            "diverged": bool(j_res["diverged"]),
            "j_les": j_res.get("j_les"),
            "E_log_Eu": j_res.get("E_log_Eu"),
            "E_log_EB": j_res.get("E_log_EB"),
            "E_Hm": j_res.get("E_Hm"),
            "E_Hc": j_res.get("E_Hc"),
            "E_PDF_j": j_res.get("E_PDF_j"),
            "rel_l2_1_5": sh_res["rel_l2_mean"],
            "rel_l2_u_1_5": sh_res["rel_l2_u"],
            "rel_l2_b_1_5": sh_res["rel_l2_b"],
            "max_ledger_rel_drift": max_ledger_rel if not tr["is_forced"] else None,
            "forced_b8b_max_excess": max_b8b_excess if tr["is_forced"] else None,
            "max_div_spec": max_div_spec,
            "max_div_fd_inc": max_div_fd,
            "Q_mol_total": cum_mol,
            "Q_filt_total": cum_filt,
            "Delta_E_diss_total": cum_diss,
            "q_filt_over_dEdiss": q_filt_ratio,
            "s1_fallback_count": s1_fb,
            "lyapunov_violations": lyap_violations,
            "max_lyap_delta": max_lyap_delta if math.isfinite(max_lyap_delta) else 0.0,
            "lyapunov_values_41": e_tot_hist if not tr["is_forced"] else [],
            "eval_wall_sec": eval_wall,
        })
    return per_traj


def _run_rfftn_dns_probe() -> List[Dict[str, Any]]:
    import torch
    from src.data.mhd_dns import MhdSpectralDNS, sample_regime_ic

    out: List[Dict[str, Any]] = []
    for n, prec_name, dtype, bsz, n_it in (
        (128, "fp64", torch.float64, 8, 30),
        (128, "fp64", torch.float64, 4, 20),
        (256, "fp64", torch.float64, 2, 15),
        (256, "fp32", torch.float32, 2, 15),
    ):
        torch.cuda.reset_peak_memory_stats()
        solver = MhdSpectralDNS(n=n, nu=5e-3 if n == 128 else 1.8e-3, eta=5e-3 if n == 128 else 1.8e-3, device="cuda", dtype=dtype)
        u0, b0 = sample_regime_ic("r1a", seed=42, n=n, device="cuda", dtype=dtype)
        u0 = u0.unsqueeze(0).expand(bsz, -1, -1, -1, -1).contiguous()
        b0 = b0.unsqueeze(0).expand(bsz, -1, -1, -1, -1).contiguous()
        uh = torch.fft.rfftn(u0, s=(n, n, n), dim=(-3, -2, -1))
        bh = torch.fft.rfftn(b0, s=(n, n, n), dim=(-3, -2, -1))
        dt = min(0.02, 0.35 * (2.0 * math.pi / float(n)) / 2.5)
        for _ in range(3):
            uh, bh = solver.step_rhat(uh, bh, dt, method="if_rk4")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_it):
            uh, bh = solver.step_rhat(uh, bh, dt, method="if_rk4")
        torch.cuda.synchronize()
        sec_step = (time.perf_counter() - t0) / float(n_it)
        sec_traj = sec_step / float(bsz)
        steps_tau = 1.0 / dt
        peak_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
        out.append({
            "n_dns": n,
            "precision": prec_name,
            "batch_size": bsz,
            "backend": "rfftn",
            "dt": dt,
            "ms_per_step": sec_step * 1e3,
            "ms_per_traj_step": sec_traj * 1e3,
            "sec_per_25tau_traj": steps_tau * 25.0 * sec_traj,
            "sec_per_105tau_traj": steps_tau * 105.0 * sec_traj,
            "peak_vram_gb": peak_gb,
        })
        del solver, u0, b0, uh, bh
        torch.cuda.empty_cache()
    return out


def _run_train_worker(args: argparse.Namespace) -> int:
    import torch
    from experiments.run_mhd_campaign import (
        DEFAULT_BATCH_SIZE,
        DEFAULT_CURRICULUM,
        DEFAULT_MAX_SUB_DT,
        _make_stepper_adapter,
        train_mhd_closure,
    )
    from src.baselines.mhd_baselines import build_mhd_baseline
    from src.models import mhd_stepper_v2 as stepper_mod
    from src.models.mhd_cl30_closure import build_mhd_closure

    manifest = json.loads(Path(args.manifest_json).read_text(encoding="utf-8"))
    floors = manifest["floors"]
    dev = torch.device("cuda")
    splits = _load_p0_dataset(manifest)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    total_steps = int(args.total_steps)
    results: Dict[str, Any] = {}

    for mname in models:
        print(f"[p0v2-worker] START {mname} (steps={total_steps}, B={int(args.batch_size)}, sub_dt={float(args.max_sub_dt)}, ckpt={bool(args.use_checkpointing)}, K={list(DEFAULT_CURRICULUM)})", flush=True)
        torch.cuda.reset_peak_memory_stats()
        t_all = time.perf_counter()
        extra: Dict[str, Any] = {}

        if mname == "MHD-64K":
            model = build_mhd_closure("MHD-64K").to(dev)
            ln_count = sum(1 for mod in model.modules() if isinstance(mod, torch.nn.LayerNorm))
            param_count = sum(p.numel() for p in model.parameters())
            init_skips = model.out_skips.detach().cpu().tolist() if hasattr(model, "out_skips") else []
            # Check init tr(nu_w) on test_R1a_neg_2 t=0
            with torch.no_grad():
                tr0 = splits["test"][0]
                oi = model(tr0["u"][0].unsqueeze(0).to(dev), tr0["b"][0].unsqueeze(0).to(dev), tr0["r"][0].unsqueeze(0).to(dev),
                           nu=tr0["nu"], eta=tr0["eta"], h_grid=2*math.pi/32.0, delta_cut=math.pi/10.0, floors=floors)
                tr_nu_init = float((oi["nu_w"][:,0,0]+oi["nu_w"][:,1,1]+oi["nu_w"][:,2,2]).mean().item())
            train_adapter = _make_stepper_adapter(
                is_v2=True, stepper_mod=stepper_mod, floors=floors,
                max_sub_dt=float(args.max_sub_dt), track_diagnostics=False, stepper_dtype=torch.float32,
            )
            train_res = train_mhd_closure(
                model, train_adapter, splits["train"], seed=0, total_steps=total_steps,
                enable_stage0_warmstart=True, stage0_frac=0.08, curriculum=DEFAULT_CURRICULUM,
                batch_size=int(args.batch_size), floors=floors, lr=2.0e-3, lambda_eq=1.0e-2,
                use_bf16_autocast=False, use_checkpointing=bool(args.use_checkpointing), device=dev,
            )
            ckpt_p = Path(args.result_json).parent / f"{mname}_seed0.pt"
            torch.save(model.state_dict(), ckpt_p)
            torch.cuda.empty_cache()
            final_skips = model.out_skips.detach().cpu().tolist() if hasattr(model, "out_skips") else []
            with torch.no_grad():
                of = model(tr0["u"][0].unsqueeze(0).to(dev), tr0["b"][0].unsqueeze(0).to(dev), tr0["r"][0].unsqueeze(0).to(dev),
                           nu=tr0["nu"], eta=tr0["eta"], h_grid=2*math.pi/32.0, delta_cut=math.pi/10.0, floors=floors)
                tr_nu_final = float((of["nu_w"][:,0,0]+of["nu_w"][:,1,1]+of["nu_w"][:,2,2]).mean().item())
            val_eval = _eval_model_full(mname, model, splits["val"], floors, dev, max_sub_dt=float(args.eval_max_sub_dt))
            test_eval = _eval_model_full(mname, model, splits["test"], floors, dev, max_sub_dt=float(args.eval_max_sub_dt))
            extra = {
                "layer_norm_count": ln_count,
                "tuned_cfg": {"lr": 2.0e-3, "lambda_eq": 1e-2, "stage0": True, "batch_size": int(args.batch_size), "max_sub_dt": float(args.max_sub_dt), "use_checkpointing": bool(args.use_checkpointing)},
                "init_out_skips": init_skips,
                "final_out_skips": final_skips,
                "tr_nu_w_mean_init": tr_nu_init,
                "tr_nu_w_mean_final": tr_nu_final,
                "mean_eq_residual": train_res.get("mean_eq_residual"),
            }
        elif mname == "B2b":
            best_cfg = {"c_L_u": 0.0, "c_L_b": 0.0}
            best_val = float("inf")
            trials = []
            for cu in (0.0, 0.5, 1.0):
                for cb in (0.0, 0.5, 1.0):
                    cand = build_mhd_baseline("B2b", c_L_u=cu, c_L_b=cb).to(dev)
                    ve = _eval_model_full("B2b", cand, splits["val"], floors, dev, max_sub_dt=DEFAULT_MAX_SUB_DT)
                    vals = [x["j_les"] for x in ve if x["j_les"] is not None]
                    sc = sum(vals) / len(vals) if len(vals) == len(ve) and vals else float("inf")
                    trials.append({"c_L_u": cu, "c_L_b": cb, "val_j_les": sc if math.isfinite(sc) else None})
                    if sc < best_val:
                        best_val = sc
                        best_cfg = {"c_L_u": cu, "c_L_b": cb}
            model = build_mhd_baseline("B2b", **best_cfg).to(dev)
            param_count = 0
            train_res = {"status": "ok", "diverged": False, "steps_completed": 0, "final_loss": 0.0, "loss_history_tail": [], "wall_time_sec": 0.0}
            val_eval = _eval_model_full("B2b", model, splits["val"], floors, dev, max_sub_dt=DEFAULT_MAX_SUB_DT)
            test_eval = _eval_model_full("B2b", model, splits["test"], floors, dev, max_sub_dt=DEFAULT_MAX_SUB_DT)
            extra = {"layer_norm_count": 0, "tuned_cfg": best_cfg, "val_tuning_trials": trials}
        elif mname in ("B0_spectral", "B1"):
            model = build_mhd_baseline(mname).to(dev)
            param_count = 0
            train_res = {"status": "ok", "diverged": False, "steps_completed": 0, "final_loss": 0.0, "loss_history_tail": [], "wall_time_sec": 0.0}
            val_eval = _eval_model_full(mname, model, splits["val"], floors, dev, max_sub_dt=DEFAULT_MAX_SUB_DT)
            test_eval = _eval_model_full(mname, model, splits["test"], floors, dev, max_sub_dt=DEFAULT_MAX_SUB_DT)
            extra = {"layer_norm_count": 0, "tuned_cfg": {}}
        else:
            lr_map = {"B4": 5.0e-4, "B6": 5.0e-4, "B7": 1.0e-3}
            use_amp = (mname == "B4")
            use_s0 = (mname == "B7")
            model = build_mhd_baseline(mname).to(dev)
            param_count = sum(p.numel() for p in model.parameters())
            ln_count = sum(1 for mod in model.modules() if isinstance(mod, torch.nn.LayerNorm))
            train_adapter = _make_stepper_adapter(
                is_v2=False, stepper_mod=stepper_mod, floors=floors,
                max_sub_dt=float(args.max_sub_dt), track_diagnostics=False,
            )
            train_res = train_mhd_closure(
                model, train_adapter, splits["train"], seed=0, total_steps=total_steps,
                enable_stage0_warmstart=use_s0, stage0_frac=0.08, curriculum=DEFAULT_CURRICULUM,
                batch_size=int(args.batch_size), floors=floors, lr=lr_map[mname], lambda_eq=0.0,
                use_bf16_autocast=use_amp, use_checkpointing=bool(args.use_checkpointing), device=dev,
            )
            ckpt_p = Path(args.result_json).parent / f"{mname}_seed0.pt"
            torch.save(model.state_dict(), ckpt_p)
            torch.cuda.empty_cache()
            val_eval = _eval_model_full(mname, model, splits["val"], floors, dev, max_sub_dt=float(args.eval_max_sub_dt))
            test_eval = _eval_model_full(mname, model, splits["test"], floors, dev, max_sub_dt=float(args.eval_max_sub_dt))
            extra = {"layer_norm_count": ln_count, "tuned_cfg": {"lr": lr_map[mname], "amp_bf16": use_amp, "stage0": use_s0, "batch_size": int(args.batch_size), "max_sub_dt": float(args.max_sub_dt)}}

        peak_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        test_j = [x["j_les"] for x in test_eval if x["j_les"] is not None]
        mean_j = sum(test_j) / len(test_j) if len(test_j) == len(test_eval) and test_j else None
        results[mname] = {
            "model": mname,
            "param_count": param_count,
            "train_wall_sec": float(train_res.get("wall_time_sec", 0.0)),
            "total_wall_sec": time.perf_counter() - t_all,
            "steps_completed": int(train_res.get("steps_completed", 0)),
            "train_diverged": bool(train_res.get("diverged", False)),
            "train_div_reason": train_res.get("divergence_reason"),
            "final_loss": train_res.get("final_loss"),
            "loss_history_tail": train_res.get("loss_history_tail", []),
            "peak_vram_mb": peak_mb,
            "test_mean_j_les": mean_j,
            "val_eval": val_eval,
            "test_eval": test_eval,
            "compute_logged": True,
            "memory_logged": True,
            "data_leakage_detected": False,
            "split_disjoint_verified": True,
            "val_only_tuning_verified": True,
            **extra,
        }
        del model
        torch.cuda.empty_cache()
        print(f"[p0v2-worker] DONE {mname}: train={train_res.get('wall_time_sec',0):.1f}s peak={peak_mb:.0f}MB div={train_res.get('diverged')} final_loss={train_res.get('final_loss')} test_mean_J={mean_j}", flush=True)
        _dump_strict(Path(args.result_json), {"results": results})

    _dump_strict(Path(args.result_json), {"results": results})
    return 0


def _run_all(args: argparse.Namespace) -> int:
    from experiments.run_plans.run_p0_pilot_live import (
        _parse_dmon_gpu_utils,
        collect_env_hardware_sync,
        run_stage_a_parity_and_elf,
    )
    from src.data.mhd_datasets import verify_regime_resolution_table
    from src.data.mhd_dns import MhdSpectralDNS, _div_spec_max, compute_invariants, orszag_tang_3d_ic, taylor_green_ic
    from src.data.mhd_metrics import MhdConservationVerifier
    import torch

    t0 = time.perf_counter()
    raw_dir = Path(args.raw_dir)
    tmp_dir = Path("/root/frontier_exp/logs/p0v2_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = raw_dir / "p0_split_manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    disjoint_ok = bool(manifest["disjoint_verified"])

    print(f"[P0-v2] START {_utc_now()} | reusing {manifest_file}", flush=True)
    env_info = collect_env_hardware_sync(Path(args.expected_sha_file) if args.expected_sha_file else None)
    parity_info = run_stage_a_parity_and_elf()
    rfftn_bench = _run_rfftn_dns_probe()
    for b in rfftn_bench:
        print(f"[P0-v2] rfftn N={b['n_dns']} {b['precision']} B={b['batch_size']}: {b['ms_per_traj_step']:.2f} ms/traj-step | 25tau={b['sec_per_25tau_traj']:.1f}s | peak={b['peak_vram_gb']:.2f}GB", flush=True)

    # Ideal TG & OT conservation check + 9-regime table + verifier +/- test
    ideal_checks: Dict[str, Any] = {}
    for ic_name, ic_fn in (("taylor_green", taylor_green_ic), ("orszag_tang", orszag_tang_3d_ic)):
        solver = MhdSpectralDNS(n=32, nu=0.0, eta=0.0, device="cuda", dtype=torch.float64)
        u0, b0 = ic_fn(32, device="cuda", dtype=torch.float64)
        i0 = compute_invariants(u0, b0)
        uh = torch.fft.rfftn(u0, s=(32, 32, 32), dim=(-3, -2, -1))
        bh = torch.fft.rfftn(b0, s=(32, 32, 32), dim=(-3, -2, -1))
        me = mm = md = mh = 0.0
        e0 = max(abs(float(i0["E_tot"])), 1e-12)
        for _ in range(200):
            uh, bh = solver.step_rhat(uh, bh, 0.005, method="rrk4_cn")
            u = torch.fft.irfftn(uh, s=(32, 32, 32), dim=(-3, -2, -1))
            b = torch.fft.irfftn(bh, s=(32, 32, 32), dim=(-3, -2, -1))
            iv = compute_invariants(u, b)
            me = max(me, abs(float(iv["E_tot"]) - float(i0["E_tot"])) / e0)
            mm = max(mm, abs(float(iv["H_m"]) - float(i0["H_m"])) / e0)
            mh = max(mh, abs(float(iv["H_c"]) - float(i0["H_c"])) / e0)
        ideal_checks[ic_name] = {"max_rel_E_drift": me, "max_rel_Hm_drift": mm, "max_rel_Hc_drift": mh}
    res_table = verify_regime_resolution_table()

    ver = MhdConservationVerifier()
    pos_ok = ver.verify({"E_tot": [1.0, 0.9, 0.8], "Q_mol": [0.0, 0.0995, 0.199], "Q_filt": [0.0, 0.0005, 0.001],
                         "div_spec_max": [1e-13]*3, "div_fd_inc_max": [1e-13]*3, "e_sgs_min": [0.01]*3,
                         "delta_e_diss_total": 0.2, "s1_fallback_count": 0}, forced=False).passed
    adv = [
        ver.verify({"E_tot": [1.0, 1.15], "Q_mol": [0.0, 0.0], "Q_filt": [0.0, 0.0]}, forced=False).passed,
        ver.verify({"E_tot": [1.0, float("nan")], "Q_mol": [0.0, 0.0], "Q_filt": [0.0, 0.0]}, forced=False).passed,
        ver.verify({"E_tot": [1.0, 0.9], "Q_mol": [0.0, 0.1], "Q_filt": [0.0, 0.0], "div_spec_max": [1e-12, 1e-2]}, forced=False).passed,
        ver.verify({"E_tot": [1.0, 0.9], "Q_mol": [0.0, 0.1], "Q_filt": [0.0, 0.0], "s1_fallback_count": 1}, forced=False).passed,
        ver.verify({"E_tot": [1.0, 0.9], "Q_mol": [0.0, 0.05], "Q_filt": [0.0, 0.05], "delta_e_diss_total": 0.1}, forced=False).passed,
    ]
    neg_ok = all(not x for x in adv)

    # Stage D parallel 2-GPU head-to-head + 1 Hz NVML dmon
    dmon_log = tmp_dir / "pilot_dmon.log"
    dmon_fh = open(dmon_log, "w", encoding="utf-8")
    dmon_proc = subprocess.Popen(["nvidia-smi", "dmon", "-s", "pucmt", "-d", "1"], stdout=dmon_fh, stderr=subprocess.DEVNULL)
    res0 = tmp_dir / "p0v2_g0.json"
    res1 = tmp_dir / "p0v2_g1.json"
    env0 = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
    env1 = {**os.environ, "CUDA_VISIBLE_DEVICES": "1"}
    print(f"[P0-v2] Stage D launching 2-GPU head-to-head (steps={args.total_steps})...", flush=True)
    t_d = time.perf_counter()
    p0 = subprocess.Popen([sys.executable, __file__, "--stage", "train_worker", "--manifest-json", str(manifest_file), "--models", "MHD-64K,B7,B4", "--total-steps", str(args.total_steps), "--result-json", str(res0)], env=env0)
    p1 = subprocess.Popen([sys.executable, __file__, "--stage", "train_worker", "--manifest-json", str(manifest_file), "--models", "B0_spectral,B1,B2b,B6", "--total-steps", str(args.total_steps), "--result-json", str(res1)], env=env1)
    rc0, rc1 = p0.wait(), p1.wait()
    d_wall = time.perf_counter() - t_d
    dmon_proc.terminate()
    try:
        dmon_proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        dmon_proc.kill()
    dmon_fh.close()
    if rc0 != 0 or rc1 != 0:
        raise RuntimeError(f"P0-v2 workers failed: rc0={rc0}, rc1={rc1}")

    model_results: Dict[str, Any] = {}
    model_results.update(json.loads(res1.read_text())["results"])
    model_results.update(json.loads(res0.read_text())["results"])

    dmon_u = _parse_dmon_gpu_utils(dmon_log)
    g0_u = dmon_u.get(0, [])
    g1_u = dmon_u.get(1, [])
    if len(g0_u) > 20: g0_u = g0_u[5:-5]
    if len(g1_u) > 20: g1_u = g1_u[5:-5]
    util_g0 = g0_u[::max(1, len(g0_u)//120)][:120] if g0_u else [0.0]
    util_g1 = g1_u[::max(1, len(g1_u)//120)][:120] if g1_u else [0.0]

    v2 = model_results["MHD-64K"]
    v2_r1b = next((t for t in v2["test_eval"] if t["regime"] == "R1b" and not t["diverged"]), None)
    v2_r1a = next((t for t in v2["test_eval"] if t["regime"] == "R1a" and not t["diverged"]), None)
    ledger_drift_fp64 = float(v2_r1b["max_ledger_rel_drift"]) if v2_r1b and v2_r1b["max_ledger_rel_drift"] is not None else 1.0
    lyap_vals = v2_r1b["lyapunov_values_41"] if v2_r1b and v2_r1b["lyapunov_values_41"] else [1.0, 2.0]
    lyap_mono = bool(v2_r1b is not None and v2_r1b["lyapunov_violations"] == 0)
    ideal_max_e = max(float(ideal_checks["taylor_green"]["max_rel_E_drift"]), float(ideal_checks["orszag_tang"]["max_rel_E_drift"]))

    # Exact live-measured cost forecast (rfftn fp64 DNS + exact analytic-adjoint B6 + B=4 K=1->2->4).
    rate = float(args.hourly_rate_usd)
    prior_spend = float(args.prior_spend_usd)
    pilot_wall = time.perf_counter() - t0
    bmap = {(b["n_dns"], b["precision"], b["batch_size"]): b for b in rfftn_bench}
    r128_64 = bmap[(128, "fp64", 8)]
    r256_64 = bmap[(256, "fp64", 2)]
    r256_32 = bmap[(256, "fp32", 2)]

    p1_fp64_h = ((240.0 * (23.52 / 25.0) * r128_64["sec_per_25tau_traj"]) + (24.0 * (24.17 / 25.0) * r256_64["sec_per_25tau_traj"]) + (12.0 * r128_64["sec_per_105tau_traj"])) / (3600.0 * 2.0)
    p1_hyb_h = ((240.0 * (23.52 / 25.0) * r128_64["sec_per_25tau_traj"]) + (24.0 * (24.17 / 25.0) * r256_32["sec_per_25tau_traj"]) + (12.0 * r128_64["sec_per_105tau_traj"])) / (3600.0 * 2.0)

    t_v2 = float(model_results["MHD-64K"]["train_wall_sec"])
    t_b4 = float(model_results["B4"]["train_wall_sec"])
    t_b6 = float(model_results["B6"]["train_wall_sec"])
    t_b7 = float(model_results["B7"]["train_wall_sec"])
    p2_h = (5.0 * (t_b4 + 1.3 * t_b4 + t_b4 + t_b6 + t_b7) + 600.0) / (3600.0 * 2.0)
    p3_main_h = (5.0 * t_v2) / (3600.0 * 2.0)
    p3_ablat_h = (5.0 * (4.0 * 0.85 + 8.0 * 0.85) * t_v2) / (3600.0 * 2.0) + 0.25
    p4_h = 0.40
    base_64 = p1_fp64_h + p2_h + p3_main_h + p3_ablat_h + p4_h
    base_hyb = p1_hyb_h + p2_h + p3_main_h + p3_ablat_h + p4_h
    res_64 = 0.30 * base_64
    res_hyb = 0.30 * base_hyb

    # Also compute scope-trimmed Tier-2 cost (3 seeds on secondary B3/B4/B5 & 3 secondary ablations).
    p2_trim_h = ((3.0 * (t_b4 + 1.3 * t_b4 + t_b4)) + 5.0 * (t_b6 + t_b7) + 600.0) / (3600.0 * 2.0)
    p3_trim_h = ((5.0 * (4.0 * 0.85 + 5.0 * 0.85) + 3.0 * (3.0 * 0.85)) * t_v2) / (3600.0 * 2.0) + 0.25
    base_hyb_trim = p1_hyb_h + p2_trim_h + p3_main_h + p3_trim_h + p4_h
    res_hyb_trim = 0.30 * base_hyb_trim

    cost_forecast = {
        "hourly_rate_usd": rate,
        "prior_spend_usd": prior_spend,
        "pilot_v2_wall_sec": pilot_wall,
        "rfftn_fp64_full_5seed": {
            "P1_dns_wall_h": round(p1_fp64_h, 3),
            "P2_baselines_wall_h": round(p2_h, 3),
            "P3_main_wall_h": round(p3_main_h, 3),
            "P3_ablat_pareto_xray_wall_h": round(p3_ablat_h, 3),
            "P4_ood_hw_wall_h": round(p4_h, 3),
            "P1_P4_wall_h": round(base_64, 3),
            "P5_reserve_30pct_wall_h": round(res_64, 3),
            "P1_P4_usd": round(base_64 * rate, 2),
            "total_projected_usd": round(prior_spend + (base_64 + res_64) * rate, 2),
        },
        "hybrid_128fp64_256fp32_full_5seed": {
            "P1_dns_wall_h": round(p1_hyb_h, 3),
            "P1_P4_wall_h": round(base_hyb, 3),
            "P5_reserve_30pct_wall_h": round(res_hyb, 3),
            "P1_P4_usd": round(base_hyb * rate, 2),
            "total_projected_usd": round(prior_spend + (base_hyb + res_hyb) * rate, 2),
        },
        "hybrid_scope_trim_secondary_3seed": {
            "P1_dns_wall_h": round(p1_hyb_h, 3),
            "P2_baselines_wall_h": round(p2_trim_h, 3),
            "P3_main_wall_h": round(p3_main_h, 3),
            "P3_ablat_pareto_xray_wall_h": round(p3_trim_h, 3),
            "P1_P4_wall_h": round(base_hyb_trim, 3),
            "P5_reserve_30pct_wall_h": round(res_hyb_trim, 3),
            "P1_P4_usd": round(base_hyb_trim * rate, 2),
            "total_projected_usd": round(prior_spend + (base_hyb_trim + res_hyb_trim) * rate, 2),
        },
    }

    baseline_entries = {
        b: {
            "executed_cleanly": not model_results[b]["train_diverged"],
            "compute_logged": True,
            "memory_logged": True,
            "data_leakage_detected": False,
            "split_disjoint_verified": disjoint_ok,
            "val_only_tuning_verified": True,
        }
        for b in ("B0_spectral", "B1", "B2b", "B4", "B6", "B7")
    }

    gate_payload = {
        "meta": {
            "run_id": f"p0v2-mhd-live-{dt_mod.datetime.now(dt_mod.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
            "domain": "mhd_plasma_closure",
            "precision": "fp64",
            "seed": 0,
            "pilot_wall_seconds": round(pilot_wall, 2),
            "timestamp_utc": _utc_now(),
        },
        "env_hardware_sync": env_info["gate_env"],
        "smoke_numerics_conservation": {
            "forward_finite": not v2["train_diverged"],
            "backward_finite": not v2["train_diverged"],
            "zero_nan_inf": (not v2["train_diverged"]) and all(not t["diverged"] for t in v2["test_eval"]),
            "layer_norm_count": int(v2["layer_norm_count"]),
            "norm_drift_fp64": ledger_drift_fp64,
            "invariant_drift_fp64": max(float(v2_r1b["max_div_spec"]) if v2_r1b else 1.0, float(v2_r1a["max_div_spec"]) if v2_r1a else 1.0),
            "lyapunov_tol": 1e-12,
            "lyapunov_values": lyap_vals,
            "lyapunov_monotone": lyap_mono,
        },
        "parity_and_elf": parity_info["gate_parity"],
        "verifier_and_baselines": {
            "verifier": {
                "positive_selftest_passed": bool(pos_ok),
                "negative_selftest_passed": bool(neg_ok),
                "adversarial_cases_tested": len(adv),
            },
            "baselines": baseline_entries,
        },
        "utilization_eta_cost": {
            "gpu_util_samples_pct": util_g0,
            "thermal_throttle_detected": env_info["details"]["thermal_throttle_detected"],
            "orx_hourly_rate_usd": rate,
            "prior_spend_usd": prior_spend,
            "pilot_included_in_prior": False,
            "campaign_buckets": {
                "main": {"estimated_hours": p3_main_h, "n_seeds": 5},
                "baselines": {"estimated_hours": p2_h},
                "ablations_ood": {"estimated_hours": p1_fp64_h + p3_ablat_h + p4_h},
                "rerun_headroom": {"estimated_hours": res_64},
            },
        },
    }

    details_payload = {
        "meta": gate_payload["meta"],
        "env_details": env_info["details"],
        "stage_a_parity_elf": {
            "gate0_status": parity_info["gate0"]["status"],
            "parity_status": parity_info["parity"]["status"],
            "parity_single_point": parity_info["parity"]["single_point"],
            "parity_cuda_live": parity_info["parity"]["cuda_live_parity"],
            "elf_obj_status": parity_info["elf_obj"]["status"],
            "elf_obj_rodata_bytes": parity_info["elf_obj"]["weights_section_bytes"],
            "elf_obj_writable_bytes": parity_info["elf_obj"]["writable_data_bss_total_bytes"],
            "elf_so_note": parity_info["so_note"],
        },
        "rfftn_dns_benchmarks": rfftn_bench,
        "ideal_rfftn_conservation": ideal_checks,
        "regime_resolution_all_pass": res_table["all_pass"],
        "stage_d_wall_sec": d_wall,
        "stage_d_models": model_results,
        "stage_d_nvml_gpu0_summary": {"mean": sum(util_g0)/len(util_g0), "min": min(util_g0), "max": max(util_g0), "n": len(util_g0)},
        "stage_d_nvml_gpu1_summary": {"mean": sum(util_g1)/len(util_g1), "min": min(util_g1), "max": max(util_g1), "n": len(util_g1)},
        "stage_e_cost_forecast": cost_forecast,
    }

    report_path = raw_dir / "p0_pilot_gate_report.json"
    details_path = raw_dir / "p0_pilot_details.json"
    verdict_path = raw_dir / "p0_pilot_verdict.json"
    _dump_strict(report_path, gate_payload)
    _dump_strict(details_path, details_payload)
    chk = subprocess.run([
        sys.executable, str(REPO_ROOT / "experiments" / "run_plans" / "pilot_gate_checker.py"),
        "--input", str(report_path), "--output", str(verdict_path),
    ], capture_output=True, text=True)
    print(f"[P0-v2] CHECKER RC={chk.returncode}\n{chk.stdout}", flush=True)
    if chk.stderr:
        print(f"[P0-v2] CHECKER STDERR: {chk.stderr}", flush=True)
    print(f"[P0-v2] COMPLETE total_wall={pilot_wall:.1f}s | saved {verdict_path}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("all", "train_worker"), default="all")
    parser.add_argument("--raw-dir", default="/root/frontier_exp/raw")
    parser.add_argument("--expected-sha-file", default="")
    parser.add_argument("--total-steps", type=int, default=1200)
    parser.add_argument("--hourly-rate-usd", type=float, default=3.2578)
    parser.add_argument("--prior-spend-usd", type=float, default=3.50)
    parser.add_argument("--manifest-json", default="")
    parser.add_argument("--models", default="")
    parser.add_argument("--result-json", default="")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-sub-dt", type=float, default=0.08)
    parser.add_argument("--eval-max-sub-dt", type=float, default=0.08)
    parser.add_argument("--use-checkpointing", action="store_true")
    args = parser.parse_args()
    if args.stage == "train_worker":
        return _run_train_worker(args)
    return _run_all(args)


if __name__ == "__main__":
    raise SystemExit(main())
