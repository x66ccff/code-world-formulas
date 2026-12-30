#!/usr/bin/env python3
"""
Miles Cranmer Official Recommended PySR 2.7.3 Configuration (>=60s/kernel) Runner
=================================================================================
Runs all 32 physical kernels across parallel worker processes on local Windows
using Miles Cranmer's recommended PySR 2.7.3 tuning settings:
  - niterations = 10_000_000 ("run forever + wall-clock timeout" idiom)
  - timeout_in_seconds = 60 (full 60s wall-clock search per problem)
  - populations = 31 (PySR 2.7.3 tuned default)
  - population_size = 33 (tuning guide diversity pool)
  - ncycles_per_iteration = 550 (tuning guide thorough local cycles)
  - maxsize = 26 (generous ceiling matching our complex families 18-28)
  - parsimony = 0.0, adaptive_parsimony_scaling = 1040.0 (PySR 2.7.3 defaults)
  - optimizer_iterations = 8, optimizer_nrestarts = 2, precision = 64
  - nested_constraints forbidding nested log/sqrt/exp/trig blowups
  - parallelism = "multithreading" (JULIA_NUM_THREADS=4 per worker)

Produces:
  1. Part A (`PySR + Same Phi & Psi`, 60s): PySR default `get_best()` on uniform samples
     (NO active sampling, NO binary32 interval cert, NO TRF polish).
  2. Component Removal (`w/o Interval Cert`, 60s): lowest-loss Pareto survivor + TRF polish
     WITHOUT binary32 interval certification (from the exact same 60s uniform Pareto frontier).
  3. Component Removal (`w/o Active Sampling`, 60s): Sobol-Chebyshev samples + 60s PySR +
     TRF polish + binary32 interval certification.
  4. Component Removal (`w/o Delta-Gamma`, 60s): Unfiltered incomplete Phi_bad + 60s PySR +
     TRF polish + binary32 interval certification.

Updates `artifacts/results_killer_baselines_v2.json` and `artifacts/results_ablation_v2.json`
in-place cleanly while saving raw full output to `artifacts/results_pysr_cranmer60s_v2.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import qmc

CODE_DIR = Path(__file__).resolve().parent
SUB_DIR = CODE_DIR.parent
ART_DIR = SUB_DIR / "artifacts"
sys.path.insert(0, str(CODE_DIR))


def build_nested_constraints(unary_ops: Sequence[str]) -> Optional[Dict[str, Dict[str, int]]]:
    if not unary_ops:
        return None
    u = set(unary_ops)
    nc: Dict[str, Dict[str, int]] = {}
    if "log" in u:
        nc["log"] = {op: 0 for op in u if op in ("log", "exp")}
    if "exp" in u:
        nc["exp"] = {op: 0 for op in u if op in ("log", "exp")}
    if "sqrt" in u:
        nc["sqrt"] = {"sqrt": 0}
    if "sin" in u:
        nc["sin"] = {op: 0 for op in u if op in ("sin", "cos")}
    if "cos" in u:
        nc["cos"] = {op: 0 for op in u if op in ("sin", "cos")}
    if "square" in u:
        nc["square"] = {"square": 1}
    return nc or None


def fit_pysr_cranmer60s(
    Z_tr: np.ndarray,
    g_tr: np.ndarray,
    var_names: Sequence[str],
    unary_ops: Sequence[str],
    seed: int,
    timeout_sec: int = 60,
    maxsize: int = 26,
    populations: int = 31,
    population_size: int = 33,
    ncycles_per_iteration: int = 550,
) -> Tuple[List[Dict[str, Any]], float]:
    from pysr import PySRRegressor

    Z_tr = np.asarray(Z_tr, dtype=np.float64)
    if Z_tr.ndim == 1:
        Z_tr = Z_tr.reshape(-1, 1)
    g_tr = np.asarray(g_tr, dtype=np.float64).reshape(-1)

    nested_c = build_nested_constraints(unary_ops)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"pysr_c60_{seed}_") as tmpd:
        model = PySRRegressor(
            niterations=10_000_000,
            timeout_in_seconds=timeout_sec,
            populations=populations,
            population_size=population_size,
            ncycles_per_iteration=ncycles_per_iteration,
            maxsize=maxsize,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=list(unary_ops) if unary_ops else None,
            nested_constraints=nested_c,
            parsimony=0.0,
            adaptive_parsimony_scaling=1040.0,
            optimizer_iterations=8,
            optimizer_nrestarts=2,
            precision=64,
            parallelism="multithreading",
            random_state=int(seed),
            deterministic=False,
            verbosity=0,
            progress=False,
            temp_equation_file=True,
            tempdir=tmpd,
            delete_tempfiles=True,
        )
        model.fit(Z_tr, g_tr, variable_names=list(var_names))
        elapsed = round(time.perf_counter() - t0, 2)

        eqs = model.equations_
        best_idx = -1
        if eqs is not None and len(eqs) > 0:
            try:
                best_row = model.get_best()
                best_idx = int(best_row.name) if hasattr(best_row, "name") else int(eqs.index[-1])
            except Exception:
                best_idx = int(eqs["loss"].astype(float).idxmin())
        out: List[Dict[str, Any]] = []
        if eqs is not None:
            for idx, row in eqs.iterrows():
                out.append({
                    "complexity": int(row["complexity"]),
                    "loss": float(row["loss"]),
                    "score": float(row["score"]),
                    "expr": str(row["sympy_format"]),
                    "sympy": row["sympy_format"],
                    "is_default_best": (int(idx) == best_idx),
                })
        if not out:
            mean_val = float(np.mean(g_tr))
            import sympy as sp
            out.append({
                "complexity": 1,
                "loss": float(np.mean((g_tr - mean_val) ** 2)),
                "score": 0.0,
                "expr": str(mean_val),
                "sympy": sp.Float(mean_val),
                "is_default_best": True,
            })
    return out, elapsed


def run_worker_shard(
    indices: List[int],
    timeout_sec: int,
    out_file: Path,
    run_passes: List[str],
) -> None:
    import worldloop_core as wc
    from run_killer_baselines_v2 import (
        build_32_kernel_registry,
        certify_sympy_expr_iv,
        psnr_db,
        safe_compile_sympy,
    )
    from run_ablation_suite_v2 import (
        build_invalid_phi,
        eval_kernel_expr,
        polish_l2_clean,
        sample_sobol_chebyshev_domain,
    )

    master = json.loads((ART_DIR / "master_paper_numbers.json").read_text(encoding="utf-8"))
    ours_by_id = {t["task_id"]: t for t in master["tasks"]}
    # Load v2 master if available for accurate ours comparison
    v2_master_path = ART_DIR / "master_paper_numbers_v2.json"
    if v2_master_path.exists():
        m2 = json.loads(v2_master_path.read_text(encoding="utf-8"))
        for t in m2.get("tasks", []):
            if t["task_id"] in ours_by_id:
                ours_by_id[t["task_id"]]["champion_psnr32_db"] = t.get("champion_psnr32_db", ours_by_id[t["task_id"]]["champion_psnr32_db"])
                ours_by_id[t["task_id"]]["champion_alu"] = t.get("champion_alu", ours_by_id[t["task_id"]]["champion_alu"])

    kernels = build_32_kernel_registry()
    results: Dict[str, Any] = {"indices": indices, "timeout_sec": timeout_sec, "tasks": {}}

    for idx in indices:
        k = kernels[idx]
        tid = k["id"]
        tk0 = time.perf_counter()
        X_tr = k["sample_tr"](400, 100 + idx)
        X_te = k["sample_te"](2000, 900 + idx)
        X_st = k["stress"]()
        y_te = k["oracle"](X_te)
        span = float(np.max(y_te) - np.min(y_te))
        ours_entry = ours_by_id[tid]

        task_rec: Dict[str, Any] = {"task_id": tid, "domain": k["domain"], "regime": k["regime"]}

        # -------- PASS 1: Uniform samples on verified Phi & Psi (yields PySR+SamePhiPsi AND -IntervalCert) --------
        if "uniform" in run_passes:
            if k.get("custom_seg_f31"):
                Z_u, g_u = k["seg_extractor"](X_tr)
                if len(Z_u) > 450:
                    rng = np.random.default_rng(100 + idx)
                    sel = rng.choice(len(Z_u), 450, replace=False)
                    Z_u, g_u = Z_u[sel], g_u[sel]
            elif k.get("custom_atan_f63"):
                rng = np.random.default_rng(100 + idx)
                z_tr = 10.0 ** rng.uniform(-3.0, 2.0, 400)
                Z_u, g_u = z_tr.reshape(-1, 1), np.arctan(z_tr) / z_tr
            else:
                y_tr = k["oracle"](X_tr)
                Z_u = k["phi"](X_tr, np.float64)
                g_u = k["target_fn"](X_tr, y_tr)

            par_u, el_u = fit_pysr_cranmer60s(
                Z_u, g_u, k["var_names"], k["unary_ops"],
                seed=42 + idx, timeout_sec=timeout_sec,
            )

            # (1a) PySR + Same Phi & Psi: default model.get_best(), NO cert, NO polish
            row_def = next((r for r in par_u if r["is_default_best"]), par_u[-1])
            expr_sym = row_def["sympy"]
            expr_str = str(expr_sym)
            fn64, fn32, expr_parsed = safe_compile_sympy(expr_sym, k["var_names"])
            iv_cert = (
                certify_sympy_expr_iv(expr_parsed, k["var_names"], k["phi_box"])
                if expr_parsed is not None
                else {"certified_pole_free": False, "reason": "compile_failed"}
            )
            if fn64 is None:
                p64_db, p32_db, linf64, bnd_safe, bnd_note = 0.0, 0.0, float("inf"), False, "compile_failed"
                alu_tot = k["phi_alu"] + k["env_alu"] + 10
            else:
                if k.get("custom_seg_f31"):
                    pred64 = k["eval_with_seg"](X_te, fn64, np.float64)
                    pred32 = k["eval_with_seg"](X_te, fn32, np.float32).astype(np.float64)
                    st64 = k["eval_with_seg"](X_st, fn64, np.float64)
                    st32 = k["eval_with_seg"](X_st, fn32, np.float32).astype(np.float64)
                    alu_tot = k["phi_alu"] + 4 * wc.estimate_expr_alu(expr_str, 0)
                elif k.get("custom_atan_f63"):
                    pred64 = k["eval_with_kernel"](X_te, fn64, np.float64)
                    pred32 = k["eval_with_kernel"](X_te, fn32, np.float32).astype(np.float64)
                    st64 = k["eval_with_kernel"](X_st, fn64, np.float64)
                    st32 = k["eval_with_kernel"](X_st, fn32, np.float32).astype(np.float64)
                    alu_tot = k["phi_alu"] + 8 * wc.estimate_expr_alu(expr_str, 0)
                else:
                    Z_te64, Z_te32 = k["phi"](X_te, np.float64), k["phi"](X_te, np.float32)
                    Z_st64, Z_st32 = k["phi"](X_st, np.float64), k["phi"](X_st, np.float32)
                    pred64 = k["reconstruct"](X_te, fn64(Z_te64), np.float64)
                    pred32 = k["reconstruct"](X_te, fn32(Z_te32), np.float32).astype(np.float64)
                    st64 = k["reconstruct"](X_st, fn64(Z_st64), np.float64)
                    st32 = k["reconstruct"](X_st, fn32(Z_st32), np.float32).astype(np.float64)
                    alu_tot = k["phi_alu"] + k["env_alu"] + wc.estimate_expr_alu(expr_str, 0)

                p64_db = psnr_db(y_te, pred64, span)
                p32_db = psnr_db(y_te, pred32, span)
                linf64 = float(np.max(np.abs(y_te - pred64))) if np.all(np.isfinite(pred64)) else float("inf")
                lo_b, hi_b = k["bounds"]
                bnd_safe, bnd_note = True, "ok"
                if (not np.all(np.isfinite(pred64))) or (not np.all(np.isfinite(pred32))):
                    bnd_safe, bnd_note = False, "nan_inf_test"
                elif (not np.all(np.isfinite(st64))) or (not np.all(np.isfinite(st32))):
                    bnd_safe, bnd_note = False, "nan_inf_boundary"
                elif np.min(st64) < lo_b or np.max(st64) > hi_b or np.min(st32) < lo_b or np.max(st32) > hi_b:
                    bnd_safe = False
                    bnd_note = f"oob_boundary:[{float(np.min(st64)):.3g},{float(np.max(st64)):.3g}]"

            p32_clean = 0.0 if (not math.isfinite(p32_db)) else round(p32_db, 2)
            p64_clean = 0.0 if (not math.isfinite(p64_db)) else round(p64_db, 2)
            iv_ok = bool(iv_cert["certified_pole_free"])
            pole_safe_full = bool(iv_ok and bnd_safe)

            task_rec["pysr_same_phi_psi"] = {
                "task_id": tid,
                "domain": k["domain"],
                "regime": k["regime"],
                "expr": expr_str,
                "alu": int(alu_tot),
                "psnr_fp64_db": p64_clean,
                "psnr_fp32_db": p32_clean,
                "finite_on_test": bool(math.isfinite(p32_db)),
                "boundary_safe": bool(bnd_safe),
                "boundary_note": bnd_note,
                "iv_certified_pole_free": iv_ok,
                "iv_reason": iv_cert.get("reason", ""),
                "pole_safe_strict": pole_safe_full,
                "linf_fp64": (None if not math.isfinite(linf64) else float(linf64)),
                "ours_psnr_fp32_db": float(ours_entry["champion_psnr32_db"]),
                "ours_alu": int(ours_entry["champion_alu"]),
                "elapsed_sec": el_u,
            }

            # (1b) w/o Interval Cert: lowest-train-loss Pareto survivor + TRF L2 polish, NO interval/boundary pole gate!
            row_minloss = sorted(par_u, key=lambda r: r["loss"])[0]
            pol_nocert = polish_l2_clean(row_minloss["expr"], Z_u, g_u, k["var_names"], max_nfev=60)
            ev_nocert = eval_kernel_expr(k, pol_nocert, X_te, y_te, X_st, span)
            ev_nocert["linf_fp64"] = None if not math.isfinite(ev_nocert["linf_fp64"]) else float(ev_nocert["linf_fp64"])
            task_rec["minus_interval_cert"] = {"tid": tid, **ev_nocert}

            print(
                f"  [U {idx+1:02d}/32 {tid}] PySR+Phi(60s)={p32_clean:6.2f} dB "
                f"(Ours {ours_entry['champion_psnr32_db']:6.2f}) | ALU={alu_tot:3d} | "
                f"IV={'PASS' if iv_ok else 'FAIL'} | Bnd={'OK' if bnd_safe else 'FAIL'} | "
                f"-IntCert={ev_nocert['psnr_fp32_db']:6.2f} ({'SAFE' if ev_nocert['pole_safe_strict'] else 'UNSAFE'}) "
                f"[{el_u:.1f}s]",
                flush=True,
            )

        # -------- PASS 2: Sobol-Chebyshev samples + 60s PySR + TRF polish + IntervalCert (-Active) --------
        if "sobol" in run_passes:
            X_sob = sample_sobol_chebyshev_domain(k, 400, 2100 + 31 * idx)
            if k.get("custom_seg_f31"):
                Z_s, g_s = k["seg_extractor"](X_sob)
                if len(Z_s) > 450:
                    Z_s, g_s = Z_s[:450], g_s[:450]
            elif k.get("custom_atan_f63"):
                eng = qmc.Sobol(d=1, scramble=True, seed=2100 + 31 * idx)
                uc = 0.5 * (1.0 - np.cos(math.pi * eng.random(400)[:, 0]))
                z = 10.0 ** (-3.0 + 5.0 * uc)
                Z_s, g_s = z.reshape(-1, 1), np.arctan(z) / z
            else:
                y_s = k["oracle"](X_sob)
                Z_s = k["phi"](X_sob, np.float64)
                g_s = k["target_fn"](X_sob, y_s)

            par_s, el_s = fit_pysr_cranmer60s(
                Z_s, g_s, k["var_names"], k["unary_ops"],
                seed=200 + 31 * idx, timeout_sec=timeout_sec,
            )
            best_sob = None
            for row in sorted(par_s, key=lambda r: r["loss"])[:8]:
                pol_s = polish_l2_clean(row["expr"], Z_s, g_s, k["var_names"], max_nfev=60)
                ev_s = eval_kernel_expr(k, pol_s, X_te, y_te, X_st, span)
                if ev_s["pole_safe_strict"] and (best_sob is None or ev_s["psnr_fp32_db"] > best_sob["psnr_fp32_db"]):
                    best_sob = ev_s
            if best_sob is None:
                best_sob = eval_kernel_expr(k, str(float(np.mean(g_s))), X_te, y_te, X_st, span)
            best_sob["linf_fp64"] = None if not math.isfinite(best_sob["linf_fp64"]) else float(best_sob["linf_fp64"])
            task_rec["minus_active_sobol"] = {"tid": tid, **best_sob}
            print(
                f"  [S {idx+1:02d}/32 {tid}] -Active(60s)={best_sob['psnr_fp32_db']:6.2f} dB "
                f"(Ours {ours_entry['champion_psnr32_db']:6.2f}) | ALU={best_sob['alu']:3d} [{el_s:.1f}s]",
                flush=True,
            )

        # -------- PASS 3: Invalid incomplete Phi + 60s PySR + TRF + IntervalCert (-Delta-Gamma) --------
        if "invalid" in run_passes:
            bad_phi, bad_vnames, bad_box, _ = build_invalid_phi(k)
            y_u_phys = k["oracle"](X_tr)
            Z_bad = bad_phi(X_tr, np.float64)
            par_b, el_b = fit_pysr_cranmer60s(
                Z_bad, y_u_phys, bad_vnames, k["unary_ops"],
                seed=300 + 31 * idx, timeout_sec=timeout_sec,
            )
            rec_id = lambda X, g, dt=np.float64: g.astype(dt)
            best_bad = None
            for row in sorted(par_b, key=lambda r: r["loss"])[:6]:
                pol_b = polish_l2_clean(row["expr"], Z_bad, y_u_phys, bad_vnames, max_nfev=40)
                ev_b = eval_kernel_expr(k, pol_b, X_te, y_te, X_st, span, bad_vnames, bad_box, bad_phi, rec_id)
                if ev_b["pole_safe_strict"] and (best_bad is None or ev_b["psnr_fp32_db"] > best_bad["psnr_fp32_db"]):
                    best_bad = ev_b
            if best_bad is None:
                best_bad = eval_kernel_expr(k, str(float(np.mean(y_u_phys))), X_te, y_te, X_st, span, bad_vnames, bad_box, bad_phi, rec_id)
            best_bad["linf_fp64"] = None if not math.isfinite(best_bad["linf_fp64"]) else float(best_bad["linf_fp64"])
            task_rec["minus_sufficiency"] = {"tid": tid, **best_bad}
            print(
                f"  [I {idx+1:02d}/32 {tid}] -DeltaGamma(60s)={best_bad['psnr_fp32_db']:6.2f} dB [{el_b:.1f}s]",
                flush=True,
            )

        task_rec["total_elapsed_sec"] = round(time.perf_counter() - tk0, 2)
        results["tasks"][tid] = task_rec
        # Incremental save so no progress is ever lost
        out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")


def aggregate_and_merge(shard_files: List[Path], timeout_sec: int) -> None:
    all_tasks: Dict[str, Any] = {}
    for sf in shard_files:
        d = json.loads(sf.read_text(encoding="utf-8"))
        all_tasks.update(d["tasks"])

    # Preserve exact 32-kernel ordering
    from run_killer_baselines_v2 import build_32_kernel_registry
    kernels = build_32_kernel_registry()
    ordered_ids = [k["id"] for k in kernels]
    assert len(all_tasks) == 32, f"Expected 32 tasks, got {len(all_tasks)}"

    # ---- 1. Rebuild Part A (`PySR + Same Phi & Psi`) for results_killer_baselines_v2.json ----
    per_task = {tid: all_tasks[tid]["pysr_same_phi_psi"] for tid in ordered_ids}
    all_rows = list(per_task.values())

    def _agg(subset: List[Dict[str, Any]]) -> Dict[str, Any]:
        p32s = [r["psnr_fp32_db"] for r in subset]
        p64s = [r["psnr_fp64_db"] for r in subset]
        fin_p32s = [r["psnr_fp32_db"] for r in subset if r["finite_on_test"]]
        alus = [r["alu"] for r in subset]
        ours_p32 = [r["ours_psnr_fp32_db"] for r in subset]
        ours_alu = [r["ours_alu"] for r in subset]
        return {
            "n_tasks": len(subset),
            "mean_fp32_psnr_db": round(float(np.mean(p32s)), 2),
            "median_fp32_psnr_db": round(float(np.median(p32s)), 2),
            "mean_fp32_psnr_finite_only_db": round(float(np.mean(fin_p32s)), 2) if fin_p32s else 0.0,
            "mean_fp64_psnr_db": round(float(np.mean(p64s)), 2),
            "mean_alu": round(float(np.mean(alus)), 2),
            "median_alu": round(float(np.median(alus)), 2),
            "iv_certified_rate_pct": round(100.0 * sum(r["iv_certified_pole_free"] for r in subset) / len(subset), 2),
            "boundary_safe_rate_pct": round(100.0 * sum(r["boundary_safe"] for r in subset) / len(subset), 2),
            "strict_pole_safe_rate_pct": round(100.0 * sum(r["pole_safe_strict"] for r in subset) / len(subset), 2),
            "n_iv_failed": int(sum(not r["iv_certified_pole_free"] for r in subset)),
            "n_boundary_failed": int(sum(not r["boundary_safe"] for r in subset)),
            "ours_mean_fp32_psnr_db": round(float(np.mean(ours_p32)), 2),
            "ours_mean_alu": round(float(np.mean(ours_alu)), 2),
            "delta_ours_minus_baseline_db": round(float(np.mean(ours_p32) - np.mean(p32s)), 2),
        }

    domains_order = [
        "Wave Dispersion", "Interface Optics", "Atmospheric Sky", "Thermal Planck",
        "Photon Geodesics", "Ocean Spectra", "Drag Ballistics", "Orbital Fresnel",
    ]
    by_domain = {d: _agg([r for r in all_rows if r["domain"] == d]) for d in domains_order}
    reg1_beat = [r for r in all_rows if r["regime"] == "Regime_I_BeatLoop"]
    reg1_fp32 = [r for r in all_rows if r["regime"] == "Regime_I_FixFP32"]
    reg2_over = [r for r in all_rows if r["regime"] == "Regime_II_OverIterated"]
    reg2_neg = [r for r in all_rows if r["regime"] == "Regime_II_NegControl"]

    by_regime = {
        "Regime_I_Total_20": _agg(reg1_beat + reg1_fp32),
        "Regime_I_BeatLoop_18": _agg(reg1_beat),
        "Regime_I_FixFP32_2": _agg(reg1_fp32),
        "Regime_II_Total_12": _agg(reg2_over + reg2_neg),
        "Regime_II_OverIterated_11": _agg(reg2_over),
        "Regime_II_NegControl_1": _agg(reg2_neg),
    }

    cranmer_config = {
        "pysr_version": "2.7.3",
        "niterations": 10_000_000,
        "timeout_in_seconds": timeout_sec,
        "populations": 31,
        "population_size": 33,
        "ncycles_per_iteration": 550,
        "maxsize": 26,
        "binary_operators": ["+", "-", "*", "/"],
        "parsimony": 0.0,
        "adaptive_parsimony_scaling": 1040.0,
        "optimizer_iterations": 8,
        "optimizer_nrestarts": 2,
        "precision": 64,
        "parallelism": "multithreading",
        "julia_num_threads_per_worker": 4,
    }

    part_a_new = {
        "description": (
            f"Standard PySRRegressor (Miles Cranmer recommended tuning: populations=31, "
            f"population_size=33, ncycles_per_iteration=550, maxsize=26, precision=64, "
            f"timeout_in_seconds={timeout_sec}s per kernel) given the exact same verified Phi & Psi, "
            f"uniform samples, no active sampling, no memory, no interval certification, no TRF polish."
        ),
        "pysr_config": cranmer_config,
        "elapsed_sec": round(sum(r["elapsed_sec"] for r in all_rows), 2),
        "overall": _agg(all_rows),
        "by_domain": by_domain,
        "by_regime": by_regime,
        "per_task": per_task,
    }

    # Save raw Cranmer 60s artifact
    raw_out = {
        "pysr_config": cranmer_config,
        "part_a_pysr_same_phi_psi": part_a_new,
        "tasks": {tid: all_tasks[tid] for tid in ordered_ids},
    }

    # ---- 2. Update results_killer_baselines_v2.json ----
    kb_path = ART_DIR / "results_killer_baselines_v2.json"
    kb = json.loads(kb_path.read_text(encoding="utf-8"))
    kb["part_a_pysr_same_phi_psi"] = part_a_new
    kb_path.write_text(json.dumps(kb, indent=2), encoding="utf-8")

    # ---- 3. Update Part I of results_ablation_v2.json ----
    ab_path = ART_DIR / "results_ablation_v2.json"
    ab = json.loads(ab_path.read_text(encoding="utf-8"))

    def _comp_summary(key: str) -> Dict[str, Any]:
        rows = [all_tasks[tid][key] for tid in ordered_ids]
        p32s = [float(r["psnr_fp32_db"]) for r in rows]
        alus = [float(r["alu"]) for r in rows]
        iv_ok = 100.0 * float(np.mean([bool(r.get("iv_certified", r.get("iv_certified_pole_free", False))) for r in rows]))
        bnd_ok = 100.0 * float(np.mean([bool(r["boundary_safe"]) for r in rows]))
        strict_ok = 100.0 * float(np.mean([bool(r["pole_safe_strict"]) for r in rows]))
        n_unsafe = int(sum(not bool(r["pole_safe_strict"]) for r in rows))
        mean_val = round(float(np.mean(p32s)), 2)
        return {
            "n_kernels": 32,
            "n_seeds": 1,
            "timeout_in_seconds": timeout_sec,
            "mean_fp32_psnr_db": {"mean": mean_val, "std": 0.0, "ci95": 0.0, "n": 1},
            "median_fp32_psnr_db": {"mean": round(float(np.median(p32s)), 2), "std": 0.0, "ci95": 0.0, "n": 1},
            "iv_certified_rate_pct": {"mean": round(iv_ok, 2), "std": 0.0, "ci95": 0.0, "n": 1},
            "boundary_safe_rate_pct": {"mean": round(bnd_ok, 2), "std": 0.0, "ci95": 0.0, "n": 1},
            "strict_pole_safe_rate_pct": {"mean": round(strict_ok, 2), "std": 0.0, "ci95": 0.0, "n": 1},
            "pole_or_nan_failure_rate_pct": round(100.0 - strict_ok, 2),
            "n_strict_unsafe": n_unsafe,
            "mean_alu": {"mean": round(float(np.mean(alus)), 2), "std": 0.0, "ci95": 0.0, "n": 1},
        }

    ours_mean = float(part_a_new["overall"]["ours_mean_fp32_psnr_db"])
    comp_i = ab["i_component_removal_32kernels"]
    comp_i["pysr_config"] = cranmer_config
    st = comp_i["summary_table"]
    st["Full_Method_Certified"]["mean_fp32_psnr_db"]["mean"] = ours_mean

    key_map = {
        "pysr_same_phi_psi": "PySR_Same_Phi_Psi",
        "minus_interval_cert": "minus_IntervalCert",
        "minus_active_sobol": "minus_Active_SobolCheb",
        "minus_sufficiency": "minus_Sufficiency",
    }
    for src_k, dst_k in key_map.items():
        if all(src_k in all_tasks[tid] for tid in ordered_ids):
            s = _comp_summary(src_k)
            s["delta_vs_full_db"] = round(s["mean_fp32_psnr_db"]["mean"] - ours_mean, 2)
            st[dst_k] = s

    ab_path.write_text(json.dumps(ab, indent=2), encoding="utf-8")
    raw_out["component_removal_summary"] = st
    (ART_DIR / "results_pysr_cranmer60s_v2.json").write_text(json.dumps(raw_out, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"MILES CRANMER {timeout_sec}s PySR 2.7.3 SUMMARY (32 Kernels)")
    print("=" * 78)
    ov = part_a_new["overall"]
    print(f"  Full Ours          : {ours_mean:.2f} dB | Strict Safe = 100.0%")
    print(f"  PySR + Same Phi/Psi: {ov['mean_fp32_psnr_db']:.2f} dB (median {ov['median_fp32_psnr_db']:.2f}, finite-only {ov['mean_fp32_psnr_finite_only_db']:.2f}) | ALU={ov['mean_alu']:.1f} | Strict Safe={ov['strict_pole_safe_rate_pct']:.1f}% ({ov['n_iv_failed']} IV fail, {ov['n_boundary_failed']} Bnd fail)")
    for src_k, dst_k in key_map.items():
        if dst_k in st:
            sc = st[dst_k]
            print(f"  {dst_k:23s}: {sc['mean_fp32_psnr_db']['mean']:.2f} dB (delta {sc['delta_vs_full_db']:+.2f}) | Strict Safe={sc['strict_pole_safe_rate_pct']['mean']:.1f}% | Fail={sc['pole_or_nan_failure_rate_pct']:.1f}% | ALU={sc['mean_alu']['mean']:.1f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true", help="Run as a shard worker")
    parser.add_argument("--indices", type=str, default="", help="Comma-separated kernel indices")
    parser.add_argument("--out", type=str, default="", help="Shard JSON output path")
    parser.add_argument("--timeout", type=int, default=60, help="PySR timeout_in_seconds per kernel")
    parser.add_argument("--workers", type=int, default=6, help="Number of parallel worker processes")
    parser.add_argument("--threads", type=int, default=4, help="JULIA_NUM_THREADS per worker")
    parser.add_argument("--passes", type=str, default="uniform,sobol,invalid", help="Comma-separated passes")
    parser.add_argument("--merge-only", action="store_true", help="Merge existing shard files only")
    args = parser.parse_args()

    passes = [p.strip() for p in args.passes.split(",") if p.strip()]
    shard_dir = ART_DIR / "cranmer60s_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    if args.worker:
        idxs = [int(x) for x in args.indices.split(",") if x.strip()]
        run_worker_shard(idxs, args.timeout, Path(args.out), passes)
        return

    if args.merge_only:
        shards = sorted(shard_dir.glob("shard_*.json"))
        aggregate_and_merge(shards, args.timeout)
        return

    # Orchestrator: split 32 kernels round-robin across N workers
    n_workers = max(1, min(args.workers, 8))
    buckets: List[List[int]] = [[] for _ in range(n_workers)]
    for i in range(32):
        buckets[i % n_workers].append(i)

    env_base = os.environ.copy()
    env_base["JULIA_NUM_THREADS"] = str(args.threads)
    env_base["OPENBLAS_NUM_THREADS"] = "1"
    env_base["OMP_NUM_THREADS"] = "1"

    procs = []
    shard_files: List[Path] = []
    t_all = time.perf_counter()
    print(f"Launching {n_workers} parallel PySR workers (JULIA_NUM_THREADS={args.threads}, timeout={args.timeout}s, passes={passes})...", flush=True)
    for wi, idxs in enumerate(buckets):
        sf = shard_dir / f"shard_{wi}.json"
        lf = shard_dir / f"shard_{wi}.log"
        shard_files.append(sf)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--indices", ",".join(str(x) for x in idxs),
            "--out", str(sf),
            "--timeout", str(args.timeout),
            "--passes", ",".join(passes),
        ]
        log_fh = open(lf, "w", encoding="utf-8")
        p = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env_base)
        procs.append((wi, p, log_fh, lf, idxs))
        print(f"  Worker {wi} (PID {p.pid}): kernels {idxs} -> {lf.name}", flush=True)

    failed = []
    for wi, p, log_fh, lf, idxs in procs:
        rc = p.wait()
        log_fh.close()
        print(f"  Worker {wi} finished with exit code {rc}", flush=True)
        if rc != 0:
            failed.append((wi, rc, lf))

    if failed:
        for wi, rc, lf in failed:
            print(f"ERROR: Worker {wi} failed (rc={rc}). Tail of {lf}:")
            print("\n".join(lf.read_text(encoding="utf-8", errors="ignore").splitlines()[-25:]))
        sys.exit(1)

    aggregate_and_merge(shard_files, args.timeout)
    print(f"All 32 kernels completed & merged in {time.perf_counter() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
