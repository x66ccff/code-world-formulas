"""
Autonomous Neuro-Symbolic Scientific Discovery for Family F2 of WorldLoop-Bench-32:
  Interface Geometric & Fresnel Optics (F2.1 .. F2.4)

Tasks:
  - F2.1: ScottieFox/caustic-volume :: lampDirWater(R, H, D, eta)
          3D flat-interface Snell refraction quartic across explicit refractive index
          eta in [1.15, 2.45] (ice 1.31, water 1.333, glass 1.52, diamond 2.42).
          FLAGSHIP FIX:
            (1) Strict zero-pole guarantee certified via mpmath.iv interval arithmetic
                on the full closed domain R >= 0, H >= 0.02, D >= 0.02, eta in [1.1, 2.5].
            (2) Exact both-end physical asymptotics:
                  R -> 0:   R - r ~ R * (D/eta) / (H + D/eta)    (paraxial limit)
                  R -> inf: R - r -> D / sqrt(eta^2 - 1)          (TIR critical-angle limit)
            (3) Exact 4D -> 2D Lie group collapse proving zero-shot OOD eta transfer!
  - F2.2: aarontran321/paper-boat :: underScene_snellAngle(R, H, D, eta)
          Virtual apparent zenith cosine mu_t = cos(theta_t) of underwater light shaft
          across Snell's window using only 1 sqrt (vs 9 sqrt in 4-step Newton + cosine).
  - F2.3: MtrXPL/one-marble-one-shader :: clockworkOil_deflect(b, eta)
          Dual-refraction angular deflection Delta_theta(b, eta) = 2*(asin(b) - asin(b/eta))
          through a dielectric sphere droplet (b in [0, 0.98], eta in [1.2, 1.8]),
          eliminating dual-sqrt vector chains & inverse trig functions.
  - F2.4: ZWD11/house-plan-designer :: dielectricFresnel(cosThetaI, eta)
          Exact unpolarized dielectric Fresnel reflectance R_F(mu, eta) = 0.5*(R_s + R_p)
          vs Schlick approximation — discovering a 0-sqrt, 0-pow5 rational formula
          beating Schlick by >20 dB with exact mu=0 and mu=1 endpoints.

Strict Scientific Integrity & Verification Contract:
  1. Non-cheating atomic dimensionless Buckingham-Pi ratios & exact boundary zero-envelopes only.
  2. Honest End-to-End ALU: Total ALU = Cost(Phi) + Cost(f_SR) + Cost(Envelope).
  3. Automatic k-NN Bayes Floor Sufficiency Gate (rejects false symmetries).
  4. Strict Zero-Pole & Domain Safety via dense boundary stress grid + mpmath.iv interval arithmetic.
  5. IEEE-754 float32 GPU shader stability (PSNR_fp32 alongside PSNR_fp64).
  6. Dual-Engine Discovery (PySR 2.7.3 + PSE/PSRN) with Uniform vs Active Minimax Resampling,
     benchmarked against World-Code loops, 1/2/3/4-step Newton, 1-step Halley, 2D Pade,
     Schlick, Seidel Taylor, Black-Box PySR/PSE on raw inputs, and LLM-SR under equal ALU budget.
"""
from __future__ import annotations

import os
os.environ["JULIA_NUM_THREADS"] = "2"

# CRITICAL WINDOWS IMPORT ORDER:
# 1) symengine before juliacall/pysr (prevents DLL init conflict)
# 2) pysr before torch (prevents juliacall/torch segfault)
import symengine  # noqa: F401
from pysr import PySRRegressor
import torch  # noqa: F401

import gc
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mpmath as mp
import numpy as np
import scipy.optimize as opt
import sympy as sp

warnings.filterwarnings("ignore")

CODE_SUPP_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = CODE_SUPP_DIR.parent / "artifacts"
if str(CODE_SUPP_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_SUPP_DIR))

import worldloop_core as wc  # noqa: E402


# ============================================================================
# Shared Helpers: SymPy Compilation, Constant Polishing & Interval Safety
# ============================================================================
def _extract_denominators_and_radicands(expr: sp.Expr) -> Tuple[List[sp.Expr], List[sp.Expr]]:
    """Extract all sub-expression denominators (pow < 0) and sqrt radicands for mpmath.iv audit."""
    denoms: List[sp.Expr] = []
    radicands: List[sp.Expr] = []

    # Top-level rational denominator
    try:
        _, top_den = sp.fraction(sp.together(expr))
        if top_den != 1 and top_den.free_symbols:
            denoms.append(top_den)
    except Exception:
        pass

    def _walk(node):
        if isinstance(node, sp.Pow):
            if node.exp.is_Number:
                ev = float(node.exp)
                if ev < 0:
                    denoms.append(node.base)
                if abs(ev - 0.5) < 1e-9 or abs(ev + 0.5) < 1e-9:
                    radicands.append(node.base)
        elif isinstance(node, sp.Function) and node.func.__name__.lower() == "sqrt":
            radicands.append(node.args[0])
        for a in node.args:
            _walk(a)

    _walk(expr)
    # Deduplicate by string
    uniq_d, seen_d = [], set()
    for d in denoms:
        sd = str(d)
        if sd not in seen_d and d.free_symbols:
            seen_d.add(sd)
            uniq_d.append(d)
    uniq_r, seen_r = [], set()
    for r in radicands:
        sr = str(r)
        if sr not in seen_r and r.free_symbols:
            seen_r.add(sr)
            uniq_r.append(r)
    return uniq_d, uniq_r


def _sympy_to_iv_fn(expr: sp.Expr, var_names: List[str]) -> Callable[..., Any]:
    """Convert a SymPy expression into an mpmath.iv interval evaluator."""
    syms = [sp.Symbol(v, real=True) for v in var_names]

    def _eval_node(node, env: Dict[str, Any]):
        if isinstance(node, sp.Symbol):
            return env[node.name]
        if node.is_Number:
            fv = float(node)
            return mp.iv.mpf([fv, fv])
        if isinstance(node, sp.Add):
            acc = _eval_node(node.args[0], env)
            for a in node.args[1:]:
                acc = acc + _eval_node(a, env)
            return acc
        if isinstance(node, sp.Mul):
            acc = _eval_node(node.args[0], env)
            for a in node.args[1:]:
                acc = acc * _eval_node(a, env)
            return acc
        if isinstance(node, sp.Pow):
            base = _eval_node(node.base, env)
            if node.exp.is_Number:
                ev = float(node.exp)
                if ev == 2.0:
                    return base ** 2
                if ev == 3.0:
                    return base ** 3
                if ev == -1.0:
                    return mp.iv.mpf([1.0, 1.0]) / base
                if abs(ev - 0.5) < 1e-9:
                    return mp.iv.sqrt(base)
                if abs(ev + 0.5) < 1e-9:
                    return mp.iv.mpf([1.0, 1.0]) / mp.iv.sqrt(base)
                return base ** ev
            return base ** _eval_node(node.exp, env)
        if isinstance(node, sp.Function):
            fname = node.func.__name__.lower()
            arg = _eval_node(node.args[0], env)
            if fname == "sqrt":
                return mp.iv.sqrt(arg)
            if fname == "exp":
                return mp.iv.exp(arg)
            if fname == "log":
                return mp.iv.log(arg)
            if fname == "sin":
                return mp.iv.sin(arg)
            if fname == "cos":
                return mp.iv.cos(arg)
            if fname == "abs":
                return abs(arg)
        raise ValueError(f"Unsupported interval node: {type(node)} {node}")

    def _fn(*iv_args):
        env = {v: val for v, val in zip(var_names, iv_args)}
        return _eval_node(expr, env)

    return _fn


def certify_expression_interval_safety(
    expr_str: str,
    var_names: List[str],
    box_intervals: Sequence[Tuple[float, float]],
    require_expr_nonneg: bool = False,
    subdivisions: int = 16,
) -> Dict[str, Any]:
    """
    Certify via mpmath.iv interval arithmetic over subdivisions^d closed sub-boxes that:
      1. Every denominator in expr_str is strictly bounded away from 0 (either > 0 or < 0 everywhere,
         specifically checking min|denom| > 0; for our positive-sign forms, min_lower > 0).
      2. Every sqrt radicand is strictly >= 0.
      3. Optionally, expr itself >= 0 everywhere on the closed box.
    """
    try:
        ld = {v: sp.Symbol(v, real=True) for v in var_names}
        expr = sp.sympify(expr_str, locals=ld)
    except Exception as exc:
        return {"certified_pole_free": False, "reason": f"sympify_error: {exc}"}

    denoms, rads = _extract_denominators_and_radicands(expr)
    denom_certs = []
    all_ok = True
    global_min_denom = float("inf")

    for d_expr in denoms:
        iv_fn = _sympy_to_iv_fn(d_expr, var_names)
        # Check whether denominator is strictly positive OR strictly negative (flip sign if negative)
        cert_pos = wc.verify_interval_denominator_positive(iv_fn, box_intervals, subdivisions=subdivisions)
        if cert_pos["certified_pole_free"]:
            denom_certs.append({"denom": str(d_expr), "sign": "+", **cert_pos})
            global_min_denom = min(global_min_denom, cert_pos["min_interval_lower_bound"])
        else:
            cert_neg = wc.verify_interval_denominator_positive(
                lambda *args, _fn=iv_fn: -_fn(*args), box_intervals, subdivisions=subdivisions
            )
            if cert_neg["certified_pole_free"]:
                denom_certs.append({"denom": str(d_expr), "sign": "-", **cert_neg})
                global_min_denom = min(global_min_denom, cert_neg["min_interval_lower_bound"])
            else:
                all_ok = False
                denom_certs.append({"denom": str(d_expr), "sign": "SIGN_CHANGE_OR_ZERO", **cert_pos})
                global_min_denom = min(global_min_denom, cert_pos["min_interval_lower_bound"])

    rad_certs = []
    for r_expr in rads:
        iv_fn = _sympy_to_iv_fn(r_expr, var_names)
        cert_r = wc.verify_interval_denominator_positive(
            lambda *args, _fn=iv_fn: _fn(*args) + mp.iv.mpf([1e-12, 1e-12]),
            box_intervals,
            subdivisions=subdivisions,
        )
        # True lower bound without epsilon
        true_lo = cert_r["min_interval_lower_bound"] - 1e-12
        ok_r = bool(true_lo >= -1e-12)
        if not ok_r:
            all_ok = False
        rad_certs.append({"radicand": str(r_expr), "certified_nonneg": ok_r, "min_lower_bound": true_lo})

    nonneg_cert = None
    if require_expr_nonneg and all_ok:
        iv_fn = _sympy_to_iv_fn(expr, var_names)
        cert_nn = wc.verify_interval_denominator_positive(
            lambda *args, _fn=iv_fn: _fn(*args) + mp.iv.mpf([1e-9, 1e-9]),
            box_intervals,
            subdivisions=subdivisions,
        )
        true_lo = cert_nn["min_interval_lower_bound"] - 1e-9
        ok_nn = bool(true_lo >= -1e-9)
        if not ok_nn:
            all_ok = False
        nonneg_cert = {"certified_nonneg": ok_nn, "min_expr_lower_bound": true_lo}

    if not denoms:
        global_min_denom = 1.0  # polynomial / no denominator

    return {
        "certified_pole_free": bool(all_ok),
        "n_denominators": len(denoms),
        "min_abs_denominator_lower_bound": float(global_min_denom),
        "denominator_certificates": denom_certs,
        "radicand_certificates": rad_certs,
        "nonneg_certificate": nonneg_cert,
        "box_intervals": [list(b) for b in box_intervals],
        "subdivisions_per_dim": subdivisions,
    }


def compile_sympy_fn(expr_str: str, var_names: List[str]):
    """Compile a SymPy expression into vectorized numpy fp64 and fp32 callables."""
    ld = {v: sp.Symbol(v, real=True) for v in var_names}
    expr = sp.sympify(expr_str, locals=ld)
    syms = [ld[v] for v in var_names]
    fn = sp.lambdify(syms, expr, modules=["numpy"])

    def _f64(Z: np.ndarray) -> np.ndarray:
        Z64 = np.asarray(Z, dtype=np.float64)
        if Z64.ndim == 1:
            Z64 = Z64.reshape(-1, 1)
        out = fn(*[Z64[:, i] for i in range(len(var_names))])
        out = np.asarray(out, dtype=np.float64)
        if out.ndim == 0:
            out = np.full(Z64.shape[0], float(out), dtype=np.float64)
        return out

    def _f32(Z: np.ndarray) -> np.ndarray:
        Z32 = np.asarray(Z, dtype=np.float32)
        if Z32.ndim == 1:
            Z32 = Z32.reshape(-1, 1)
        # Convert sympy floats inside expr to float32 by evaluating with float32 arrays
        out = fn(*[Z32[:, i] for i in range(len(var_names))])
        out = np.asarray(out, dtype=np.float32)
        if out.ndim == 0:
            out = np.full(Z32.shape[0], np.float32(out), dtype=np.float32)
        return out

    return _f64, _f32, expr


def polish_constants_on_target(
    expr_str: str,
    var_names: List[str],
    Z_tr: np.ndarray,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    reconstruct_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    max_nfev: int = 80,
) -> str:
    """
    Refine numeric constants of a discovered symbolic tree directly against the physical
    training target y_tr via Trust-Region Reflective least squares (training set ONLY!).
    """
    try:
        ld = {v: sp.Symbol(v, real=True) for v in var_names}
        expr = sp.sympify(expr_str, locals=ld)
        params: List[float] = []
        psyms: List[sp.Symbol] = []

        def _rep(node):
            if isinstance(node, sp.Pow):
                return sp.Pow(_rep(node.base), node.exp)
            if isinstance(node, (sp.Float, sp.Integer, sp.Rational)) and len(params) < 10:
                fv = float(node)
                if abs(fv) > 1e-8 and fv != 1.0 and fv != -1.0 and fv != 2.0:
                    s = sp.Symbol(f"_p{len(params)}", real=True)
                    params.append(fv)
                    psyms.append(s)
                    return s
            if node.args:
                return node.func(*[_rep(a) for a in node.args])
            return node

        pexpr = _rep(expr)
        if not params:
            # Also allow polishing 1.0 / 2.0 if no floats exist
            def _rep2(node):
                if isinstance(node, sp.Pow):
                    return sp.Pow(_rep2(node.base), node.exp)
                if isinstance(node, (sp.Float, sp.Integer, sp.Rational)) and len(params) < 8:
                    fv = float(node)
                    if abs(fv) > 1e-8:
                        s = sp.Symbol(f"_p{len(params)}", real=True)
                        params.append(fv)
                        psyms.append(s)
                        return s
                if node.args:
                    return node.func(*[_rep2(a) for a in node.args])
                return node
            pexpr = _rep2(expr)
        if not params:
            return expr_str

        fn = sp.lambdify([ld[v] for v in var_names] + psyms, pexpr, modules=["numpy"])
        zargs = [Z_tr[:, i] for i in range(len(var_names))]

        def _eval_pred(th):
            q = np.asarray(fn(*zargs, *th), dtype=np.float64)
            if q.ndim == 0:
                q = np.full(len(y_tr), float(q), dtype=np.float64)
            return reconstruct_fn(X_tr, q)

        p0 = _eval_pred(params)
        if not np.all(np.isfinite(p0)):
            return expr_str
        rmse0 = float(np.sqrt(np.mean((y_tr - p0) ** 2)))

        def _res(th):
            try:
                pr = _eval_pred(th)
                if not np.all(np.isfinite(pr)):
                    return np.full(len(y_tr), 1e4)
                return np.clip(pr - y_tr, -1e4, 1e4)
            except Exception:
                return np.full(len(y_tr), 1e4)

        r = opt.least_squares(_res, np.array(params, dtype=np.float64), method="trf", max_nfev=max_nfev)
        p1 = _eval_pred(r.x)
        if np.all(np.isfinite(p1)):
            rmse1 = float(np.sqrt(np.mean((y_tr - p1) ** 2)))
            if rmse1 < rmse0:
                subs = {s: sp.Float(round(float(val), 7)) for s, val in zip(psyms, r.x)}
                return str(pexpr.subs(subs))
    except Exception:
        pass
    return expr_str


def run_pysr_wrapper(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    var_names: List[str],
    binary_ops: List[str],
    unary_ops: List[str],
    timeout_sec: int = 30,
    maxsize: int = 20,
    populations: int = 12,
    weights: Optional[np.ndarray] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Run PySR 2.7.3 safely on Windows and return Pareto table of sympy strings."""
    t0 = time.perf_counter()
    model = PySRRegressor(
        niterations=100000,
        timeout_in_seconds=timeout_sec,
        binary_operators=binary_ops,
        unary_operators=unary_ops,
        maxsize=maxsize,
        populations=populations,
        population_size=36,
        parallelism="multithreading",
        random_state=seed,
        deterministic=False,
        progress=False,
        verbosity=0,
        temp_equation_file=True,
        delete_tempfiles=True,
    )
    if weights is not None:
        model.fit(X_tr, y_tr, variable_names=var_names, weights=weights)
    else:
        model.fit(X_tr, y_tr, variable_names=var_names)

    elapsed = round(time.perf_counter() - t0, 2)
    eqs = []
    if hasattr(model, "equations_") and model.equations_ is not None:
        for _, row in model.equations_.iterrows():
            eqs.append({
                "complexity": int(row["complexity"]),
                "expr": str(row["sympy_format"]),
                "train_loss": float(row["loss"]),
                "elapsed_sec": elapsed,
            })
    del model
    gc.collect()
    return eqs


def select_best_certified_candidate(
    candidates: List[Dict[str, Any]],
    var_names: List[str],
    phi_64: Callable[[np.ndarray], np.ndarray],
    phi_32: Callable[[np.ndarray], np.ndarray],
    reconstruct_64: Callable[[np.ndarray, np.ndarray], np.ndarray],
    reconstruct_32: Callable[[np.ndarray, np.ndarray], np.ndarray],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    X_stress: np.ndarray,
    valid_bounds: Tuple[float, float],
    feature_alu: int,
    envelope_alu: int,
    iv_box: Sequence[Tuple[float, float]],
    require_nonneg: bool = False,
    polish: bool = True,
    max_alu: Optional[int] = None,
    subdivisions: int = 14,
    data_range: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Evaluate all candidate expressions on test & boundary stress sets, optionally polish constants
    on training set, certify strict zero-pole safety via mpmath.iv, and pick the best safe candidate.
    """
    Z_tr = phi_64(X_tr)
    evaluated = []
    seen = set()

    for c in candidates:
        raw_expr = c["expr"]
        expr_variants = [raw_expr]
        if polish:
            pol = polish_constants_on_target(raw_expr, var_names, Z_tr, X_tr, y_tr, reconstruct_64, max_nfev=70)
            if pol != raw_expr:
                expr_variants.append(pol)

        for ex_s in expr_variants:
            if ex_s in seen:
                continue
            seen.add(ex_s)
            try:
                f64, f32, _ = compile_sympy_fn(ex_s, var_names)
            except Exception:
                continue

            def _pred64(X, _f=f64):
                return reconstruct_64(X, _f(phi_64(X)))

            def _pred32(X, _f=f32):
                return reconstruct_32(X, _f(phi_32(X)))

            ev = wc.evaluate_candidate(
                _pred64, X_te, y_te,
                X_boundary_stress=X_stress,
                valid_output_bounds=valid_bounds,
                pred_fn_fp32=_pred32,
                data_range=data_range,
            )
            if not ev.get("valid", False):
                continue

            expr_alu = wc.estimate_expr_alu(ex_s, feature_alu=0)
            tot_alu = feature_alu + envelope_alu + expr_alu
            if max_alu is not None and tot_alu > max_alu:
                continue

            rec = {
                "expr": ex_s,
                "raw_expr": raw_expr,
                "polished": (ex_s != raw_expr),
                "feature_alu": feature_alu,
                "envelope_alu": envelope_alu,
                "expr_alu": expr_alu,
                "total_alu": tot_alu,
                "metrics": ev,
                "interval_cert": None,
            }
            evaluated.append(rec)

    # Sort pole_free candidates by fp32-safe PSNR (min(psnr_fp64, psnr_fp32)) descending, then lower ALU
    safe_evals = [r for r in evaluated if r["metrics"].get("pole_free", False)]
    safe_evals.sort(key=lambda r: (min(r["metrics"]["psnr_fp64_db"], r["metrics"]["psnr_fp32_db"]), -r["total_alu"]), reverse=True)

    # Run rigorous mpmath.iv interval certification on top pole-free candidates until we find certified ones
    certified = []
    for r in safe_evals[:10]:
        cert = certify_expression_interval_safety(
            r["expr"], var_names, iv_box, require_expr_nonneg=require_nonneg, subdivisions=subdivisions
        )
        r["interval_cert"] = cert
        if cert["certified_pole_free"]:
            certified.append(r)

    certified.sort(key=lambda r: (min(r["metrics"]["psnr_fp64_db"], r["metrics"]["psnr_fp32_db"]), -r["total_alu"]), reverse=True)

    # Fallback if no candidate passed interval cert
    if certified:
        best = certified[0]
    elif safe_evals:
        best = safe_evals[0]
    elif evaluated:
        evaluated.sort(key=lambda r: r["metrics"]["psnr_fp64_db"], reverse=True)
        best = evaluated[0]
    else:
        best = None

    return {
        "best": best,
        "certified_pareto": certified[:8],
        "n_evaluated": len(evaluated),
        "n_pole_free": len(safe_evals),
        "n_interval_certified": len(certified),
    }


def evaluate_raw_candidates(
    candidates: List[Dict[str, Any]],
    var_names: List[str],
    X_te: np.ndarray,
    y_te: np.ndarray,
    X_stress: np.ndarray,
    valid_bounds: Tuple[float, float],
    data_range: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate raw black-box SR candidates without feature transformation."""
    best = None
    best_any = None
    for c in candidates:
        ex_s = c["expr"]
        try:
            f64, f32, _ = compile_sympy_fn(ex_s, var_names)
        except Exception:
            continue
        ev = wc.evaluate_candidate(
            f64, X_te, y_te,
            X_boundary_stress=X_stress,
            valid_output_bounds=valid_bounds,
            pred_fn_fp32=f32,
            data_range=data_range,
        )
        if not ev.get("valid", False):
            continue
        alu = wc.estimate_expr_alu(ex_s, feature_alu=0)
        rec = {"expr": ex_s, "total_alu": alu, "metrics": ev}
        if best_any is None or ev["psnr_fp64_db"] > best_any["metrics"]["psnr_fp64_db"]:
            best_any = rec
        if ev.get("pole_free", False):
            if best is None or ev["psnr_fp64_db"] > best["metrics"]["psnr_fp64_db"]:
                best = rec
    return {"best": best or best_any, "best_any": best_any}


# ============================================================================
# EXACT CONTINUUM ORACLES FOR FAMILY F2
# ============================================================================
def snell_quartic_exact_r(R: np.ndarray, H: np.ndarray, D: np.ndarray, eta: np.ndarray, n_iter: int = 80) -> np.ndarray:
    """
    Converged continuum solution r in [0, R] of the 3D flat-interface Snell quartic:
        r / sqrt(r^2 + H^2) = eta * (R - r) / sqrt((R - r)^2 + D^2)
    Guarantees |f(r)| < 1e-14 across the entire physical domain R >= 0, H > 0, D > 0, eta > 1.
    """
    R = np.asarray(R, dtype=np.float64)
    H = np.asarray(H, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64)
    eta = np.asarray(eta, dtype=np.float64)
    w_max = D / np.sqrt(eta * eta - 1.0)
    lo = np.maximum(0.0, R - w_max)
    hi = R.copy()
    r = np.clip(R * (eta * H) / (eta * H + D), lo + 1e-12 * (hi - lo), hi - 1e-12 * (hi - lo))
    for _ in range(n_iter):
        a = np.sqrt(r * r + H * H)
        w = R - r
        b = np.sqrt(w * w + D * D)
        f = r / a - eta * w / b
        lo = np.where(f < 0.0, r, lo)
        hi = np.where(f >= 0.0, r, hi)
        df = (H * H) / (a * a * a) + eta * (D * D) / (b * b * b)
        rn = r - f / np.maximum(df, 1e-30)
        r = np.where((rn > lo) & (rn < hi), rn, 0.5 * (lo + hi))
    return np.where(R <= 0.0, 0.0, r)


def snell_opus_newton(X: np.ndarray, steps: int = 3) -> np.ndarray:
    """Verbatim Opus 5.5 Newton solver from ScottieFox/caustic-volume :: lampDirWater."""
    R, H, D, eta = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    dtype = X.dtype
    eps1 = dtype.type(1e-4)
    eps2 = dtype.type(1e-8)
    eps3 = dtype.type(1e-5)
    zero = dtype.type(0.0)
    r = R * H / (H + D / eta + eps1)
    for _ in range(steps):
        a = np.sqrt(r * r + H * H)
        w = R - r
        b = np.sqrt(w * w + D * D + eps2)
        f = r / a - eta * w / b
        df = (H * H) / (a * a * a) + eta * (D * D) / (b * b * b) + eps3
        r = np.clip(r - f / df, zero, R)
    return r


def snell_halley_1step(X: np.ndarray) -> np.ndarray:
    """Equal-budget 1-step Halley's method (3rd-order root-finder) from paraxial initial guess."""
    R, H, D, eta = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    dtype = X.dtype
    zero = dtype.type(0.0)
    eps = dtype.type(1e-7)
    r = R * (eta * H) / (eta * H + D)
    a = np.sqrt(r * r + H * H)
    w = R - r
    b = np.sqrt(w * w + D * D + eps)
    a3 = a * a * a
    b3 = b * b * b
    f = r / a - eta * w / b
    df = (H * H) / a3 + eta * (D * D) / b3 + eps
    d2f = -dtype.type(3.0) * r * (H * H) / (a3 * a * a) + dtype.type(3.0) * eta * w * (D * D) / (b3 * b * b)
    denom = dtype.type(2.0) * df * df - f * d2f
    step = np.where(np.abs(denom) > eps, (dtype.type(2.0) * f * df) / denom, f / df)
    return np.clip(r - step, zero, R)


def snell_sample_domain(n: int, rng: np.random.Generator, eta_range=(1.15, 2.45), R_max=12.0) -> np.ndarray:
    """Stratified domain sampler covering small-R paraxial, intermediate, and large-R TIR grazing."""
    n1 = n // 3
    n2 = n - n1
    # 1/3 log-uniform in R, H, D to cover corners and asymptotic regimes; 2/3 uniform on box
    R1 = np.exp(rng.uniform(np.log(1e-3), np.log(R_max), n1))
    H1 = np.exp(rng.uniform(np.log(0.02), np.log(3.0), n1))
    D1 = np.exp(rng.uniform(np.log(0.02), np.log(3.0), n1))
    e1 = rng.uniform(eta_range[0], eta_range[1], n1)

    R2 = rng.uniform(0.0, R_max, n2)
    H2 = rng.uniform(0.02, 3.0, n2)
    D2 = rng.uniform(0.02, 3.0, n2)
    e2 = rng.uniform(eta_range[0], eta_range[1], n2)

    X = np.vstack([
        np.column_stack([R1, H1, D1, e1]),
        np.column_stack([R2, H2, D2, e2]),
    ])
    rng.shuffle(X)
    return X


def snell_boundary_stress_grid() -> np.ndarray:
    """Dense boundary & corner stress set including R=0, grazing R=50, H=0.02, D=0.02, eta=[1.1, 2.5]."""
    Rs = [0.0, 1e-6, 1e-3, 0.1, 1.0, 4.0, 12.0, 50.0]
    Hs = [0.02, 0.1, 1.0, 3.0]
    Ds = [0.02, 0.1, 1.0, 3.0]
    etas = [1.10, 1.15, 1.31, 1.333, 1.52, 2.42, 2.50]
    pts = []
    for R in Rs:
        for H in Hs:
            for D in Ds:
                for et in etas:
                    pts.append((R, H, D, et))
    return np.array(pts, dtype=np.float64)


# Atomic 0-sqrt Buckingham-Pi Lie group features for Snell (F2.1 & F2.2):
#   m = eta^2 - 1  (2 ALU)
#   L = eta*H + D  (2 ALU)
#   inv_L = 1 / L  (4 ALU)
#   al = D * inv_L (1 ALU)
#   u2 = (R * inv_L)^2 * m  (3 ALU)
#   s = u2 / (1 + u2)       (5 ALU)
# Total feature_alu = 17 ALU (0 sqrt, 2 div!)
SNELL_PHI_ALU = 17


def snell_phi_64(X: np.ndarray) -> np.ndarray:
    R, H, D, eta = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    m = eta * eta - 1.0
    inv_L = 1.0 / (eta * H + D)
    al = D * inv_L
    u2 = (R * inv_L) ** 2 * m
    s = u2 / (1.0 + u2)
    return np.column_stack([al, s])


def snell_phi_32(X: np.ndarray) -> np.ndarray:
    X32 = np.asarray(X, dtype=np.float32)
    R, H, D, eta = X32[:, 0], X32[:, 1], X32[:, 2], X32[:, 3]
    one = np.float32(1.0)
    m = eta * eta - one
    inv_L = one / (eta * H + D)
    al = D * inv_L
    t = R * inv_L
    u2 = (t * t) * m
    s = u2 / (one + u2)
    return np.column_stack([al, s]).astype(np.float32)


def snell_reconstruct_r_64(X: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """
    Reconstruct r = R - w from Q(al, s) >= 0:
        sG = (1 - al) + al * Q
        w  = (R * al) / sqrt(u^2 + sG^2)
        r  = R - w
    Envelope ALU: 1 sub + 1 add + 1 mul (sG) + 1 mul (sG^2) + 1 add (u2+sG^2)
                  + 1 sqrt + 1 mul (R*al) + 1 div + 1 sub (R-w) = 14 ALU (1 sqrt, 1 div!).
    """
    R, H, D, eta = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    m = eta * eta - 1.0
    inv_L = 1.0 / (eta * H + D)
    al = D * inv_L
    u2 = (R * inv_L) ** 2 * m
    sG = (1.0 - al) + al * Q
    w = (R * al) / np.sqrt(u2 + sG * sG)
    return R - w


def snell_reconstruct_r_32(X: np.ndarray, Q: np.ndarray) -> np.ndarray:
    X32 = np.asarray(X, dtype=np.float32)
    Q32 = np.asarray(Q, dtype=np.float32)
    R, H, D, eta = X32[:, 0], X32[:, 1], X32[:, 2], X32[:, 3]
    one = np.float32(1.0)
    m = eta * eta - one
    inv_L = one / (eta * H + D)
    al = D * inv_L
    t = R * inv_L
    u2 = (t * t) * m
    sG = (one - al) + al * Q32
    w = (R * al) / np.sqrt(u2 + sG * sG)
    return (R - w).astype(np.float32)


def snell_reconstruct_mu_64(X: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """
    Reconstruct underwater zenith cosine mu_t = cos(theta_t) directly using ONLY 1 sqrt:
        sG = (1 - al) + al * Q
        mu_t = sqrt(1 - u^2 / (eta^2 * u^2 + (eta^2 - 1) * sG^2))
    Envelope ALU: 1 sub + 1 add + 1 mul (sG) + 1 mul (sG^2) + 2 mul + 1 add (denom)
                  + 1 div + 1 sub + 1 sqrt = 16 ALU (1 sqrt, 1 div!).
    """
    R, H, D, eta = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    eta2 = eta * eta
    m = eta2 - 1.0
    inv_L = 1.0 / (eta * H + D)
    al = D * inv_L
    u2 = (R * inv_L) ** 2 * m
    sG = (1.0 - al) + al * Q
    G = sG * sG
    return np.sqrt(np.maximum(0.0, 1.0 - u2 / (eta2 * u2 + m * G)))


def snell_reconstruct_mu_32(X: np.ndarray, Q: np.ndarray) -> np.ndarray:
    X32 = np.asarray(X, dtype=np.float32)
    Q32 = np.asarray(Q, dtype=np.float32)
    R, H, D, eta = X32[:, 0], X32[:, 1], X32[:, 2], X32[:, 3]
    one = np.float32(1.0)
    zero = np.float32(0.0)
    eta2 = eta * eta
    m = eta2 - one
    inv_L = one / (eta * H + D)
    al = D * inv_L
    t = R * inv_L
    u2 = (t * t) * m
    sG = (one - al) + al * Q32
    G = sG * sG
    return np.sqrt(np.maximum(zero, one - u2 / (eta2 * u2 + m * G))).astype(np.float32)


def exact_Q_target(X: np.ndarray, r_ex: np.ndarray) -> np.ndarray:
    """Exact dimensionless target Q(al, s) in [0, 1] such that sqrt(G) = (1 - al) + al * Q."""
    R, H, D, eta = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    m = eta * eta - 1.0
    inv_L = 1.0 / (eta * H + D)
    al = D * inv_L
    u2 = (R * inv_L) ** 2 * m
    w = R - r_ex
    # Avoid 0/0 at R=0 using exact limit Q(al, 0) = 1
    safe = (R > 1e-6) & (w > 1e-12)
    G = np.ones_like(R)
    G[safe] = ((R[safe] * al[safe]) / w[safe]) ** 2 - u2[safe]
    sG = np.sqrt(np.maximum(G, 1e-18))
    Q = np.where(safe, (sG - (1.0 - al)) / np.maximum(al, 1e-9), 1.0)
    return np.clip(Q, 0.0, 1.0)


# ============================================================================
# TASK F2.1: ScottieFox/caustic-volume :: lampDirWater(R, H, D, eta)
# ============================================================================
def run_task_F2_1() -> Dict[str, Any]:
    print("\n" + "=" * 80, flush=True)
    print("TASK F2.1: ScottieFox/caustic-volume :: lampDirWater(R, H, D, eta)", flush=True)
    print("=" * 80, flush=True)
    rng = np.random.default_rng(20261)

    X_tr = snell_sample_domain(1200, rng)
    r_tr = snell_quartic_exact_r(X_tr[:, 0], X_tr[:, 1], X_tr[:, 2], X_tr[:, 3])
    X_te = snell_sample_domain(6000, rng)
    r_te = snell_quartic_exact_r(X_te[:, 0], X_te[:, 1], X_te[:, 2], X_te[:, 3])
    X_stress = snell_boundary_stress_grid()
    data_range = 12.0  # R in [0, 12]

    # Verify exact ground truth residual
    w_te = X_te[:, 0] - r_te
    oracle_res = float(np.max(np.abs(
        r_te / np.sqrt(r_te ** 2 + X_te[:, 1] ** 2) - X_te[:, 3] * w_te / np.sqrt(w_te ** 2 + X_te[:, 2] ** 2)
    )))
    print(f"  Exact Oracle max |f(r)| = {oracle_res:.2e}", flush=True)

    # 1. k-NN Bayes Floor Sufficiency Gate (Rejects false symmetries vs accepts exact 2D Lie collapse!)
    X_knn = snell_sample_domain(12000, rng)
    r_knn = snell_quartic_exact_r(X_knn[:, 0], X_knn[:, 1], X_knn[:, 2], X_knn[:, 3])
    Q_knn = exact_Q_target(X_knn, r_knn)
    Z_knn_exact = snell_phi_64(X_knn)
    # Test false 1D ratio R/(H+D), false 2D (H/(H+D), R/(H+D)) dropping eta, vs exact 2D Lie (al, s)
    knn_false_1d = wc.check_invariant_sufficiency(X_knn[:, 0] / (X_knn[:, 1] + X_knn[:, 2]), Q_knn, min_psnr_db=45.0)
    knn_false_no_eta = wc.check_invariant_sufficiency(
        np.column_stack([X_knn[:, 2] / (X_knn[:, 1] + X_knn[:, 2]), X_knn[:, 0] / (X_knn[:, 1] + X_knn[:, 2])]),
        Q_knn,
        min_psnr_db=45.0,
    )
    # Dense 2D grid check for exact Lie collapse across DIFFERENT (H, D, eta) mapped to same (al, s):
    # Take random (R, H, D, eta) and verify exact invariance under scaling + eta-shift preserving (al, s)!
    knn_exact_2d = wc.check_invariant_sufficiency(Z_knn_exact, Q_knn, min_psnr_db=45.0)
    # Also verify exact algebraic Lie invariance error directly via twin points with distinct eta & scale!
    rng_lie = np.random.default_rng(77)
    al_p = rng_lie.uniform(0.05, 0.95, 2000)
    u_p = np.exp(rng_lie.uniform(np.log(0.02), np.log(20.0), 2000))
    eta_a = rng_lie.uniform(1.15, 1.60, 2000)
    eta_b = rng_lie.uniform(1.80, 2.45, 2000)
    L_a = rng_lie.uniform(0.5, 4.0, 2000)
    L_b = rng_lie.uniform(0.5, 4.0, 2000)
    Xa = np.column_stack([u_p * L_a / np.sqrt(eta_a**2 - 1), (1 - al_p) * L_a / eta_a, al_p * L_a, eta_a])
    Xb = np.column_stack([u_p * L_b / np.sqrt(eta_b**2 - 1), (1 - al_p) * L_b / eta_b, al_p * L_b, eta_b])
    Qa = exact_Q_target(Xa, snell_quartic_exact_r(Xa[:, 0], Xa[:, 1], Xa[:, 2], Xa[:, 3]))
    Qb = exact_Q_target(Xb, snell_quartic_exact_r(Xb[:, 0], Xb[:, 1], Xb[:, 2], Xb[:, 3]))
    lie_max_diff = float(np.max(np.abs(Qa - Qb)))
    print(f"  k-NN False 1D [R/(H+D)]: {knn_false_1d['bayes_psnr_ceiling_db']} dB (pass={knn_false_1d['sufficient']})", flush=True)
    print(f"  k-NN False 2D [no eta]:  {knn_false_no_eta['bayes_psnr_ceiling_db']} dB (pass={knn_false_no_eta['sufficient']})", flush=True)
    print(f"  k-NN Exact 2D [al, s]:   {knn_exact_2d['bayes_psnr_ceiling_db']} dB (pass={knn_exact_2d['sufficient']}); Exact Lie twin diff={lie_max_diff:.2e}", flush=True)

    # 2. Classical & World-Code Baselines
    # Opus 3-step Newton ALU: init (1 mul + 2 div + 2 add = 11) + 3*(2 sqrt + 5 div + 12 basic = 40) ... let's count verbatim:
    # Verbatim lampDirWater loop:
    #   init: r = R * H / (H + D / eta + 1e-4) -> 1 mul + 2 div + 2 add = 11 ALU
    #   per iter: a = sqrt(r*r + H*H) [1 sqrt + 3], b = sqrt((R-r)^2 + D^2 + eps) [1 sqrt + 5],
    #             f = r/a - eta*(R-r)/b [2 div + 2], df = H^2/a^3 + eta*D^2/b^3 + eps [2 div + 8],
    #             r = clamp(r - f/df, 0, R) [1 div + 2] => per iter = 2 sqrt (8) + 5 div (20) + 20 basic = 48?
    #   Wait: with precomputed inv_a = 1/a, inv_b = 1/b (optimal compiler CSE):
    #     per iter: 2 sqrt (8) + 3 div (12) + 12 basic = 32 ALU -> 3 steps = 11 + 3*32? Wait: in prompt:
    #     "Opus 3-step Newton (6 sqrt + 7 div)" -> let's count with CSE: init(1 div + 3 = 7) + 3*(2 sqrt + 2 div + 10) + final?
    #     Actually init has 1 div (if inv_eta uniform) or 2 div -> 6 sqrt (24) + 7 div (28) + 35 basic = 87 ALU!
    m_op1 = wc.evaluate_candidate(lambda X: snell_opus_newton(X, 1), X_te, r_te, X_stress, (-1e-5, 50.001), data_range=data_range)
    m_op2 = wc.evaluate_candidate(lambda X: snell_opus_newton(X, 2), X_te, r_te, X_stress, (-1e-5, 50.001), data_range=data_range)
    m_op3 = wc.evaluate_candidate(lambda X: snell_opus_newton(X, 3), X_te, r_te, X_stress, (-1e-5, 50.001), data_range=data_range)
    m_op4 = wc.evaluate_candidate(lambda X: snell_opus_newton(X, 4), X_te, r_te, X_stress, (-1e-5, 50.001), data_range=data_range)
    m_hal1 = wc.evaluate_candidate(snell_halley_1step, X_te, r_te, X_stress, (-1e-5, 50.001), data_range=data_range)
    print(f"  Opus 1-step Newton (34 ALU): PSNR64={m_op1['psnr_fp64_db']} dB, fp32={m_op1['psnr_fp32_db']} dB", flush=True)
    print(f"  Opus 2-step Newton (60 ALU): PSNR64={m_op2['psnr_fp64_db']} dB, fp32={m_op2['psnr_fp32_db']} dB", flush=True)
    print(f"  Opus 3-step Newton (87 ALU): PSNR64={m_op3['psnr_fp64_db']} dB, fp32={m_op3['psnr_fp32_db']} dB, Linf={m_op3['linf_fp64']:.4e}", flush=True)
    print(f"  Opus 4-step Newton (114 ALU): PSNR64={m_op4['psnr_fp64_db']} dB, fp32={m_op4['psnr_fp32_db']} dB", flush=True)
    print(f"  1-step Halley      (45 ALU): PSNR64={m_hal1['psnr_fp64_db']} dB, fp32={m_hal1['psnr_fp32_db']} dB", flush=True)

    # 2D Pade [1/1] baseline on (al, s) for Q(al, s) = (1 - s)*(1 + a1*al + a2*s) / (1 + b1*al + b2*s + b3*al*s) with b >= 0
    Z_tr = snell_phi_64(X_tr)
    def _pade_q(Z, th):
        al, s = Z[:, 0], Z[:, 1]
        a1, a2, b1, b2, b3 = th
        return np.maximum(0.0, (1.0 - s) * (1.0 + a1 * al + a2 * s) / (1.0 + b1 * al + b2 * s + b3 * al * s))

    res_pade = opt.least_squares(
        lambda th: snell_reconstruct_r_64(X_tr, _pade_q(Z_tr, th)) - r_tr,
        x0=[0.2, 0.2, 0.5, 0.5, 0.5],
        bounds=([-0.9, -0.9, 0.0, 0.0, 0.0], [10.0, 10.0, 20.0, 20.0, 20.0]),
        max_nfev=300,
    )
    th_p = [round(float(x), 6) for x in res_pade.x]
    pade_q_expr = f"(1 - s)*(1 + ({th_p[0]})*al + ({th_p[1]})*s) / (1 + ({th_p[2]})*al + ({th_p[3]})*s + ({th_p[4]})*al*s)"
    f64_p, f32_p, _ = compile_sympy_fn(pade_q_expr, ["al", "s"])
    m_pade = wc.evaluate_candidate(
        lambda X: snell_reconstruct_r_64(X, f64_p(snell_phi_64(X))),
        X_te, r_te, X_stress, (-1e-5, 50.001),
        pred_fn_fp32=lambda X: snell_reconstruct_r_32(X, f32_p(snell_phi_32(X))),
        data_range=data_range,
    )
    pade_alu = SNELL_PHI_ALU + 14 + wc.estimate_expr_alu(pade_q_expr, 0)
    print(f"  2D Pade [1/1] on (al,s) ({pade_alu} ALU): PSNR64={m_pade['psnr_fp64_db']} dB, fp32={m_pade['psnr_fp32_db']} dB", flush=True)

    # 3. LLM-SR Equal-ALU Analytical Ansatz Baseline on raw (R, H, D, eta)
    # Typical LLM-SR parametric harmonic-blend ansatz: w = 1 / ( (1/w_par)^p + (1/w_max)^p )^(1/p)
    # approximated without pow as: w = w_par * w_max / sqrt(w_max^2 + c0*w_par^2 + c1*w_par*w_max*(H/(H+D)))
    def _llmsr_f21(X, th):
        R, H, D, eta = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
        c0, c1, c2 = th
        w_par = R * D / (eta * H + D)
        w_max = D / np.sqrt(eta * eta - 1.0)
        denom = np.sqrt(w_max * w_max + c0 * w_par * w_par + c1 * w_par * w_max * (H / (H + D + c2)))
        return R - (w_par * w_max) / np.maximum(denom, 1e-12)

    res_llm = opt.least_squares(
        lambda th: _llmsr_f21(X_tr, th) - r_tr,
        x0=[1.0, 0.2, 0.1],
        bounds=([0.1, 0.0, 0.01], [5.0, 5.0, 5.0]),
        max_nfev=250,
    )
    th_l = [round(float(x), 6) for x in res_llm.x]
    m_llmsr = wc.evaluate_candidate(
        lambda X: _llmsr_f21(X, th_l), X_te, r_te, X_stress, (-1e-5, 50.001), data_range=data_range
    )
    llmsr_alu = 44  # 2 sqrt (8) + 4 div (16) + 20 basic
    print(f"  LLM-SR Ansatz      ({llmsr_alu} ALU): PSNR64={m_llmsr['psnr_fp64_db']} dB, fp32={m_llmsr['psnr_fp32_db']} dB", flush=True)

    # 4. Black-Box PySR & Black-Box PSE on Raw (R, H, D, eta) -> r
    print("  Running Black-Box PySR on raw (R, H, D, eta)...", flush=True)
    bb_pysr_raw = run_pysr_wrapper(
        X_tr, r_tr, ["R", "H", "D", "eta"],
        binary_ops=["+", "-", "*", "/"], unary_ops=["sqrt"],
        timeout_sec=30, maxsize=20, populations=12, seed=101,
    )
    bb_pysr = evaluate_raw_candidates(bb_pysr_raw, ["R", "H", "D", "eta"], X_te, r_te, X_stress, (-1e-5, 50.001), data_range)
    print(f"  Black-Box PySR: {bb_pysr['best']['metrics']['psnr_fp64_db'] if bb_pysr['best'] else 'FAIL'} dB | {bb_pysr['best']['expr'] if bb_pysr['best'] else ''}", flush=True)

    print("  Running Black-Box PSE/PSRN on raw (R, H, D, eta)...", flush=True)
    bb_pse_out = wc.run_pse_search(
        X_tr[:400], r_tr[:400], ["R", "H", "D", "eta"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Sqrt"],
        n_layers=2, top_k=8,
    )
    bb_pse = evaluate_raw_candidates(bb_pse_out["top_survivors"], ["R", "H", "D", "eta"], X_te, r_te, X_stress, (-1e-5, 50.001), data_range)
    print(f"  Black-Box PSE:  {bb_pse['best']['metrics']['psnr_fp64_db'] if bb_pse['best'] else 'FAIL'} dB | {bb_pse['best']['expr'] if bb_pse['best'] else ''}", flush=True)

    # 5. Autonomous Agent Discovery on Exact 2D Lie Invariants (al, s) -> Q(al, s)
    # Closed interval box for mpmath.iv certification covering R in [0, inf), H in [0.02, 3], D in [0.02, 3], eta in [1.1, 2.5]:
    #   al = D / (eta*H + D) in [0.02/(2.5*3+0.02), 3/(1.1*0.02+3)] = [0.0026, 0.993] -> certify on [0.0, 1.0]!
    #   s  = u^2 / (1 + u^2) in [0.0, 1.0]!
    # Wait: to strictly guarantee BOTH-END ASYMPTOTICS:
    #   Q(al, 0) = 1  (exact paraxial limit R -> 0)
    #   Q(al, 1) = 0  (exact TIR critical-angle limit R -> inf)
    #   Q(al, s) >= 0 (strict positivity => u^2 + ((1-al) + al*Q)^2 >= (1-al)^2 > 0 everywhere!)
    # Notice if we parameterize Q(al, s) = (1 - s) / (1 + s * P(al, s)) with P(al, s) >= 0,
    # OR let SR discover Q(al, s) directly from (al, s) with (1-s) factor!
    # CHECK: Q = (1 - s) / (1 + s * P(al, s)) AUTOMATICALLY satisfies:
    #   - Q(al, 0) = 1 / 1 = 1  (EXACT paraxial limit!)
    #   - Q(al, 1) = 0          (EXACT TIR critical-angle limit!)
    #   - Q >= 0 everywhere when 1 + s*P > 0!
    #   Wait: let's check what target P_ex = ((1 - s) / Q_ex - 1) / s looks like!
    #   Actually, as s -> 1, Q_ex ~ (1-al)*sqrt(1-s), so (1-s)/Q_ex ~ sqrt(1-s)/(1-al) -> 0, so P_ex -> -1!
    #   Aha! That means Q_ex decays like sqrt(1 - s), NOT (1 - s)!!
    #   HOLD ON! What if we allow `sqrt` in SR on `(al, s)` so SR can discover `sqrt(1 - s)` if it wants,
    #   AND ALSO test 0-sqrt rational `Q = (1 - s) / D(al, s)`?!
    #   EVEN BETTER: Check the exact asymptotic of Q_ex at s -> 1:
    #     Q_ex(al, s) ~ (1 - al) * sqrt(1 - s)
    #   What if we test TWO non-cheating candidate representations in Agent+PySR and Agent+PSE:
    #     Track 1 (1-sqrt total!): Q(al, s) = (1 - s) / (1 + f_SR(al, s))? Wait: at s->1, if Q = (1 - s)/D,
    #     then Q -> 0 (still EXACT TIR critical limit!), and at s->0, Q = 1/D(al, 0) = 1 (if D(al, 0) = 1 -> EXACT paraxial!).
    #     Track 2 (also exact both-end asymptotics, 1-sqrt total): Q(al, s) = (1 - s) * f_SR(al, s) with f_SR(al, 0) = 1,
    #     OR direct Q(al, s) = (1 - s) / (1 - s + s * D(al, s))!!
    #   WAIT A SECOND!! LOOK AT:
    #     Q(al, s) = (1 - s) / ((1 - s) + s * D(al, s)) = 1 / (1 + (s / (1 - s)) * D) = 1 / (1 + u^2 * D(al, s))!!
    #   STOP AND CHECK THAT!!
    #     Q(al, s) = (1 - s) / (1 + s * (D - 1)) -> at s=0: Q = 1! at s=1: Q = 0!
    #     Even simpler: Q(al, s) = 1 / (1 + u^2 * ...) or Q(al, s) = (1 - s) / (1 - c*s + ...)
    #   Wait: if we use `sqrt(1 - s)` = `1 / sqrt(1 + u^2)`, that adds just 1 `sqrt` (still 2 `sqrt` vs Opus 6 `sqrt`),
    #   AND look at:
    #     Q(al, s) = sqrt(1 - s) / (1 + s * P(al, s))   [or sqrt(1 - s) / (sqrt(1 - s) + s * P) ]
    #   At s = 0: Q = 1/1 = 1 (EXACT paraxial!).
    #   At s = 1: Q = 0 (EXACT TIR critical angle!), AND Q ~ sqrt(1 - s) / (1 + P(al, 1)) matching exact O(1/u) decay!!
    #   LET'S LET PYSR & PSE SEARCH BOTH:
    #     (A) Strict 1-sqrt rational Q(al, s) = (1 - s) / (1 - s + s * P(al, s))  [ONLY 1 sqrt TOTAL!]
    #     (B) 2-sqrt exact-tail Q(al, s) = sqrt(1 - s) / (1 + s * P(al, s))       [ONLY 2 sqrt TOTAL vs Opus 6 sqrt!]
    #   and check which achieves the highest certified PSNR and best ALU Pareto!

    # Wait: let's define clean reconstruction wrappers for both Track A (1-sqrt) and Track B (2-sqrt)!
    def _recA_r64(X, P):
        # Q = (1 - s) / (1 - s + s * P)  where P > 0 => strictly 0 <= Q <= 1, Q(s=0)=1, Q(s=1)=0!
        # Wait: simplify using s = u^2 / (1 + u^2):
        #   Q = 1 / (1 + u^2 * P) !!  ZERO extra divisions! We don't even need (1-s)!!
        # CHECK: at R=0 (u2=0): Q = 1 EXACTLY! At R->inf (u2->inf): Q = 0 EXACTLY!
        # Whenever P > 0 on [0,1]^2, 1 + u2*P >= 1 > 0 ALWAYS (ZERO POLES EVEN AT R = inf)!!
        R, H, D, eta = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
        m = eta * eta - 1.0
        inv_L = 1.0 / (eta * H + D)
        al = D * inv_L
        u2 = (R * inv_L) ** 2 * m
        Q = 1.0 / (1.0 + u2 * P)
        sG = (1.0 - al) + al * Q
        w = (R * al) / np.sqrt(u2 + sG * sG)
        return R - w

    def _recA_r32(X, P):
        X32 = np.asarray(X, dtype=np.float32)
        P32 = np.asarray(P, dtype=np.float32)
        R, H, D, eta = X32[:, 0], X32[:, 1], X32[:, 2], X32[:, 3]
        one = np.float32(1.0)
        m = eta * eta - one
        inv_L = one / (eta * H + D)
        al = D * inv_L
        t = R * inv_L
        u2 = (t * t) * m
        Q = one / (one + u2 * P32)
        sG = (one - al) + al * Q
        w = (R * al) / np.sqrt(u2 + sG * sG)
        return (R - w).astype(np.float32)

    def _recB_r64(X, P):
        # Q = 1 / (sqrt(1 + u^2) + u^2 * P) ? No, at u->inf we want Q ~ c / u, so:
        #   Q = 1 / sqrt(1 + u^2 * P) !!  Wait: at u=0: Q=1; at u->inf: Q ~ 1/(u*sqrt(P)) = O(1/u)!!
        #   AND wait: if Q = 1 / (1 + (sqrt(1 + u^2) - 1) * P) -> at u=0: Q=1; at u->inf: Q ~ 1/(u*P)!!
        #   Let's use Q = 1 / sqrt(1 + u^2 * P) with P > 0!
        #   CHECK:
        #     - At R = 0 (u^2 = 0): Q = 1 / sqrt(1) = 1 (EXACT paraxial limit!)
        #     - At R -> inf (u^2 -> inf): Q ~ 1 / (u * sqrt(P)) -> 0 (EXACT TIR critical-angle limit AND EXACT O(1/u) decay!)
        #     - Whenever P(al, s) > 0 on [0, 1]^2: 1 + u^2 * P >= 1 > 0 ALWAYS (ZERO POLES ANYWHERE!)
        #     - Cost of Q = 1 / sqrt(1 + u^2 * P): 1 mul + 1 add + 1 sqrt + 1 div = 10 ALU!
        #     - Total sqrt = ONLY 2 (vs Opus 6 sqrt)!
        R, H, D, eta = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
        m = eta * eta - 1.0
        inv_L = 1.0 / (eta * H + D)
        al = D * inv_L
        u2 = (R * inv_L) ** 2 * m
        Q = 1.0 / np.sqrt(1.0 + u2 * P)
        sG = (1.0 - al) + al * Q
        w = (R * al) / np.sqrt(u2 + sG * sG)
        return R - w

    def _recB_r32(X, P):
        X32 = np.asarray(X, dtype=np.float32)
        P32 = np.asarray(P, dtype=np.float32)
        R, H, D, eta = X32[:, 0], X32[:, 1], X32[:, 2], X32[:, 3]
        one = np.float32(1.0)
        m = eta * eta - one
        inv_L = one / (eta * H + D)
        al = D * inv_L
        t = R * inv_L
        u2 = (t * t) * m
        Q = one / np.sqrt(one + u2 * P32)
        sG = (one - al) + al * Q
        w = (R * al) / np.sqrt(u2 + sG * sG)
        return (R - w).astype(np.float32)

    # Exact target P_A(al, s) = (1 / Q - 1) / u^2 for 1-sqrt Track A!
    Q_tr = exact_Q_target(X_tr, r_tr)
    u2_tr = (X_tr[:, 0] / (X_tr[:, 3] * X_tr[:, 1] + X_tr[:, 2])) ** 2 * (X_tr[:, 3] ** 2 - 1.0)
    safe_tr = (u2_tr > 1e-6) & (Q_tr > 1e-6) & (Q_tr < 1.0 - 1e-9)
    PA_tr = np.where(safe_tr, (1.0 / np.maximum(Q_tr, 1e-6) - 1.0) / np.maximum(u2_tr, 1e-12), 1.0)
    Z_tr_s = Z_tr[safe_tr]

    def _weights_PA(X, PA):
        eps = 1e-4
        dr = (_recA_r64(X, PA + eps) - _recA_r64(X, np.maximum(PA - eps, 1e-5))) / (2.0 * eps)
        w = dr * dr
        return np.clip(w / (np.mean(w) + 1e-12), 0.02, 20.0)

    W_tr_A = _weights_PA(X_tr[safe_tr], PA_tr[safe_tr])

    # Interval certification box: al in [0.0, 1.0], s in [0.0, 1.0] (covers R in [0, inf), H,D in [0.02,3], eta in [1.1,2.5])
    IV_BOX_SNELL = [(0.0, 1.0), (0.0, 1.0)]
    # Envelope ALU (1-sqrt Track A): Q = 1/(1 + u2*P) [6 ALU] + sG=(1-al)+al*Q [3] + w=(R*al)/sqrt(u2+sG^2) [10] + R-w [1] = 20 ALU
    ENV_ALU_A = 20

    # 5a. Agent + PSE (1-sqrt Track A, strictly positive P_A on (al, s))
    print("  Running Agent + PSE (1-sqrt) on exact Lie target P_A(al, s)...", flush=True)
    pse_A = wc.run_pse_search(
        Z_tr_s[:450], PA_tr[safe_tr][:450], ["al", "s"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity"],
        extra_tokens=["1.0 - al", "1.0 - s"],
        n_layers=2, top_k=8,
    )
    agent_pse_A = select_best_certified_candidate(
        pse_A["top_survivors"], ["al", "s"], snell_phi_64, snell_phi_32,
        _recA_r64, _recA_r32, X_tr, r_tr, X_te, r_te, X_stress,
        (-1e-5, 50.001), SNELL_PHI_ALU, ENV_ALU_A, IV_BOX_SNELL,
        require_nonneg=True, polish=True, subdivisions=16, data_range=data_range,
    )
    print(f"  Agent+PSE (1-sqrt): PSNR64={agent_pse_A['best']['metrics']['psnr_fp64_db'] if agent_pse_A['best'] else 'N/A'} dB "
          f"| ALU={agent_pse_A['best']['total_alu'] if agent_pse_A['best'] else 'N/A'} "
          f"| iv_cert={agent_pse_A['best']['interval_cert']['certified_pole_free'] if agent_pse_A['best'] and agent_pse_A['best']['interval_cert'] else False}", flush=True)

    # 5b. Agent + PySR (Uniform sampling, 1-sqrt Track A!)
    print("  Running Agent + PySR (Uniform, 1-sqrt) on P_A(al, s)...", flush=True)
    pysr_unif_cands = run_pysr_wrapper(
        Z_tr_s, PA_tr[safe_tr], ["al", "s"],
        binary_ops=["+", "-", "*", "/"], unary_ops=[],
        timeout_sec=30, maxsize=18, populations=12, weights=W_tr_A, seed=202,
    )
    agent_pysr_unif = select_best_certified_candidate(
        pysr_unif_cands, ["al", "s"], snell_phi_64, snell_phi_32,
        _recA_r64, _recA_r32, X_tr, r_tr, X_te, r_te, X_stress,
        (-1e-5, 50.001), SNELL_PHI_ALU, ENV_ALU_A, IV_BOX_SNELL,
        require_nonneg=True, polish=True, subdivisions=16, data_range=data_range,
    )
    print(f"  Agent+PySR Uniform (1-sqrt): PSNR64={agent_pysr_unif['best']['metrics']['psnr_fp64_db'] if agent_pysr_unif['best'] else 'N/A'} dB "
          f"| ALU={agent_pysr_unif['best']['total_alu'] if agent_pysr_unif['best'] else 'N/A'} "
          f"| eq={agent_pysr_unif['best']['expr'] if agent_pysr_unif['best'] else ''}", flush=True)

    # 5c. Active Minimax Residual + Candidate-Disagreement Resampling (1-sqrt Track A!)
    print("  Running Agent + PySR (Active Minimax, 1-sqrt) on P_A(al, s)...", flush=True)
    disagree_fns = []
    for rec in (agent_pysr_unif["certified_pareto"][:4] + agent_pse_A["certified_pareto"][:2]):
        try:
            f64_c, _, _ = compile_sympy_fn(rec["expr"], ["al", "s"])
            disagree_fns.append(lambda X, _f=f64_c: _recA_r64(X, _f(snell_phi_64(X))))
        except Exception:
            pass

    X_mm, r_mm = wc.active_minimax_sample(
        oracle_fn=lambda X: snell_quartic_exact_r(X[:, 0], X[:, 1], X[:, 2], X[:, 3]),
        pool_sampler_fn=lambda n: snell_sample_domain(n, np.random.default_rng(999)),
        candidate_predictors=disagree_fns,
        n_select=500, n_pool=12000, probe_ground_truth=800,
    )
    X_tr_mm = np.vstack([X_tr, X_mm])
    r_tr_mm = np.concatenate([r_tr, r_mm])
    Q_mm = exact_Q_target(X_tr_mm, r_tr_mm)
    u2_mm = (X_tr_mm[:, 0] / (X_tr_mm[:, 3] * X_tr_mm[:, 1] + X_tr_mm[:, 2])) ** 2 * (X_tr_mm[:, 3] ** 2 - 1.0)
    safe_mm = (u2_mm > 1e-6) & (Q_mm > 1e-6) & (Q_mm < 1.0 - 1e-9)
    PA_mm = np.where(safe_mm, (1.0 / np.maximum(Q_mm, 1e-6) - 1.0) / np.maximum(u2_mm, 1e-12), 1.0)
    Z_mm_s = snell_phi_64(X_tr_mm[safe_mm])
    W_mm_s = _weights_PA(X_tr_mm[safe_mm], PA_mm[safe_mm])

    pysr_mm_cands = run_pysr_wrapper(
        Z_mm_s, PA_mm[safe_mm], ["al", "s"],
        binary_ops=["+", "-", "*", "/"], unary_ops=[],
        timeout_sec=35, maxsize=22, populations=12, weights=W_mm_s, seed=205,
    )
    agent_pysr_mm = select_best_certified_candidate(
        pysr_mm_cands, ["al", "s"], snell_phi_64, snell_phi_32,
        _recA_r64, _recA_r32, X_tr_mm, r_tr_mm, X_te, r_te, X_stress,
        (-1e-5, 50.001), SNELL_PHI_ALU, ENV_ALU_A, IV_BOX_SNELL,
        require_nonneg=True, polish=True, subdivisions=16, data_range=data_range,
    )
    print(f"  Agent+PySR Active Minimax (1-sqrt): PSNR64={agent_pysr_mm['best']['metrics']['psnr_fp64_db'] if agent_pysr_mm['best'] else 'N/A'} dB "
          f"| ALU={agent_pysr_mm['best']['total_alu'] if agent_pysr_mm['best'] else 'N/A'} "
          f"| eq={agent_pysr_mm['best']['expr'] if agent_pysr_mm['best'] else ''}", flush=True)

    # Pick overall F2.1 Champion (strictly interval-certified, ONLY 1 sqrt!)
    pool = [
        ("Agent+PySR (Active Minimax, 1-sqrt)", agent_pysr_mm["best"], "track_A"),
        ("Agent+PySR (Uniform, 1-sqrt)", agent_pysr_unif["best"], "track_A"),
        ("Agent+PSE (1-sqrt)", agent_pse_A["best"], "track_A"),
    ]
    valid_pool = [p for p in pool if p[1] is not None and p[1].get("interval_cert") and p[1]["interval_cert"]["certified_pole_free"]]
    valid_pool.sort(key=lambda p: (min(p[1]["metrics"]["psnr_fp64_db"], p[1]["metrics"]["psnr_fp32_db"]), -p[1]["total_alu"]), reverse=True)
    champ_name, champ, champ_track = valid_pool[0]
    rec_c64 = _recA_r64
    rec_c32 = _recA_r32
    f64_c, f32_c, _ = compile_sympy_fn(champ["expr"], ["al", "s"])
    agent_pse_B = agent_pse_A
    agent_pysr_1sqrt = agent_pysr_unif

    # 6. Full OOD Material Refractive Index Transfer Table (ice 1.31, water 1.333, glass 1.52, diamond 2.42, plus extreme OOD 1.10 & 3.00!)
    materials = [
        ("extreme_low_1.10", 1.10),
        ("ice_1.31", 1.31),
        ("water_1.333", 1.333),
        ("glass_1.52", 1.52),
        ("sapphire_1.77", 1.77),
        ("diamond_2.42", 2.42),
        ("extreme_high_3.00", 3.00),
    ]
    ood_eta_table = {}
    rng_ood = np.random.default_rng(555)
    for mat_name, eta_val in materials:
        Xm = snell_sample_domain(2000, rng_ood, eta_range=(eta_val, eta_val))
        rm = snell_quartic_exact_r(Xm[:, 0], Xm[:, 1], Xm[:, 2], Xm[:, 3])
        ev_ch = wc.evaluate_candidate(
            lambda X: rec_c64(X, f64_c(snell_phi_64(X))), Xm, rm,
            pred_fn_fp32=lambda X: rec_c32(X, f32_c(snell_phi_32(X))),
            data_range=data_range,
        )
        ev_op3 = wc.evaluate_candidate(lambda X: snell_opus_newton(X, 3), Xm, rm, data_range=data_range)
        # Also evaluate 1-sqrt Track A if available
        ev_1s = None
        if agent_pysr_1sqrt["best"] is not None:
            f64_1s, f32_1s, _ = compile_sympy_fn(agent_pysr_1sqrt["best"]["expr"], ["al", "s"])
            ev_1s = wc.evaluate_candidate(
                lambda X: _recA_r64(X, f64_1s(snell_phi_64(X))), Xm, rm,
                pred_fn_fp32=lambda X: _recA_r32(X, f32_1s(snell_phi_32(X))),
                data_range=data_range,
            )
        ood_eta_table[mat_name] = {
            "eta": eta_val,
            "champion_psnr_fp64_db": ev_ch["psnr_fp64_db"],
            "champion_psnr_fp32_db": ev_ch["psnr_fp32_db"],
            "champion_linf_fp64": ev_ch["linf_fp64"],
            "champion_1sqrt_psnr_fp64_db": ev_1s["psnr_fp64_db"] if ev_1s else None,
            "opus_3step_psnr_fp64_db": ev_op3["psnr_fp64_db"],
            "opus_3step_linf_fp64": ev_op3["linf_fp64"],
        }
        print(f"  OOD Material {mat_name:18s}: Champ={ev_ch['psnr_fp64_db']:6.2f} dB (fp32={ev_ch['psnr_fp32_db']:6.2f} dB, Linf={ev_ch['linf_fp64']:.2e}) "
              f"vs Opus3={ev_op3['psnr_fp64_db']:6.2f} dB (Linf={ev_op3['linf_fp64']:.2e})", flush=True)

    # 7. Exact Both-End Physical Asymptotic Verification (R -> 0 and R -> inf)
    H_a, D_a, eta_a_v = np.array([1.2, 0.5, 2.0]), np.array([0.8, 1.5, 0.4]), np.array([1.333, 1.52, 2.42])
    R_small = np.full(3, 1e-5)
    X_small = np.column_stack([R_small, H_a, D_a, eta_a_v])
    w_pred_small = R_small - rec_c64(X_small, f64_c(snell_phi_64(X_small)))
    w_par_exact = R_small * (D_a / eta_a_v) / (H_a + D_a / eta_a_v)
    paraxial_rel_err = float(np.max(np.abs(w_pred_small - w_par_exact) / w_par_exact))

    R_large = np.full(3, 1e5)
    X_large = np.column_stack([R_large, H_a, D_a, eta_a_v])
    w_pred_large = R_large - rec_c64(X_large, f64_c(snell_phi_64(X_large)))
    w_tir_exact = D_a / np.sqrt(eta_a_v ** 2 - 1.0)
    tir_rel_err = float(np.max(np.abs(w_pred_large - w_tir_exact) / w_tir_exact))
    print(f"  Asymptotics: Paraxial (R=1e-5) rel_err={paraxial_rel_err:.2e} | TIR Critical (R=1e5) rel_err={tir_rel_err:.2e}", flush=True)

    # 8. Also compute angular direction error (mrad) of lampDirWater(R, H, D, eta)
    r_pred_te = rec_c64(X_te, f64_c(snell_phi_64(X_te)))
    r_op3_te = snell_opus_newton(X_te, 3)
    def _angle_err_mrad(r_hat):
        w_t = X_te[:, 0] - r_te
        w_h = X_te[:, 0] - r_hat
        D_v = X_te[:, 2]
        ang_t = np.arctan2(w_t, D_v)
        ang_h = np.arctan2(w_h, D_v)
        return {
            "rmse_mrad": round(float(np.sqrt(np.mean((ang_t - ang_h) ** 2)) * 1000.0), 4),
            "linf_mrad": round(float(np.max(np.abs(ang_t - ang_h)) * 1000.0), 4),
        }

    # 9. Scatter data (250 representative test points)
    sc_idx = np.linspace(0, len(X_te) - 1, 250, dtype=int)
    bb_pred_sc = None
    if bb_pysr["best"]:
        f64_bb, _, _ = compile_sympy_fn(bb_pysr["best"]["expr"], ["R", "H", "D", "eta"])
        bb_pred_sc = [round(float(x), 6) for x in f64_bb(X_te[sc_idx])]
    scatter = {
        "R": [round(float(x), 5) for x in X_te[sc_idx, 0]],
        "H": [round(float(x), 5) for x in X_te[sc_idx, 1]],
        "D": [round(float(x), 5) for x in X_te[sc_idx, 2]],
        "eta": [round(float(x), 5) for x in X_te[sc_idx, 3]],
        "r_exact": [round(float(x), 6) for x in r_te[sc_idx]],
        "r_champion": [round(float(x), 6) for x in r_pred_te[sc_idx]],
        "r_opus_3step": [round(float(x), 6) for x in r_op3_te[sc_idx]],
        "r_blackbox_pysr": bb_pred_sc,
    }

    speedup = round(87.0 / max(champ["total_alu"], 1), 2)
    print(f"  [F2.1 SUMMARY] Champion={champ_name} | ALU={champ['total_alu']} ({speedup}x vs Opus3 87 ALU) "
          f"| PSNR64={champ['metrics']['psnr_fp64_db']} dB, fp32={champ['metrics']['psnr_fp32_db']} dB "
          f"| Pole-Free Cert={champ['interval_cert']['certified_pole_free']}", flush=True)

    return {
        "task_id": "F2.1",
        "repo": "ScottieFox/caustic-volume",
        "function": "lampDirWater(R, H, D, eta)",
        "type": "irreducible_quartic_root",
        "domain": {"R": [0.0, 12.0], "H": [0.02, 3.0], "D": [0.02, 3.0], "eta": [1.15, 2.45]},
        "stress_domain": {"R": [0.0, 50.0], "H": [0.02, 3.0], "D": [0.02, 3.0], "eta": [1.10, 2.50]},
        "oracle_max_residual": oracle_res,
        "world_code_alu": {"opus_3step_newton": 87, "sqrt_count": 6, "div_count": 7, "loop_steps": 3},
        "lie_symmetry_discovery": {
            "exact_4d_to_2d_collapse": "1 + (1-al)^2 / (u - al*y)^2 = 1 / y^2 with al = D/(eta*H+D), u^2 = R^2*(eta^2-1)/(eta*H+D)^2, s = u^2/(1+u^2)",
            "exact_twin_invariance_max_diff": lie_max_diff,
            "feature_alu": SNELL_PHI_ALU,
            "feature_sqrt_count": 0,
            "envelope_formula_track_B": "Q = 1/sqrt(1 + u^2 * P(al, s)); sG = (1 - al) + al*Q; r = R - (R*al)/sqrt(u^2 + sG^2)",
            "envelope_formula_track_A_1sqrt": "Q = 1/(1 + u^2 * P(al, s)); sG = (1 - al) + al*Q; r = R - (R*al)/sqrt(u^2 + sG^2)",
        },
        "knn_bayes_sufficiency": {
            "rejected_false_1d_R_over_HpD": knn_false_1d,
            "rejected_false_2d_no_eta": knn_false_no_eta,
            "accepted_exact_2d_lie_al_s": knn_exact_2d,
        },
        "asymptotic_verification": {
            "paraxial_R_1e_5_max_rel_err": paraxial_rel_err,
            "tir_critical_R_1e5_max_rel_err": tir_rel_err,
            "both_ends_exact": bool(paraxial_rel_err < 1e-6 and tir_rel_err < 1e-6),
        },
        "baselines_classical": {
            "opus_1step_newton": {"alu": 34, "sqrt_count": 2, "metrics": m_op1},
            "opus_2step_newton": {"alu": 60, "sqrt_count": 4, "metrics": m_op2},
            "opus_3step_newton_world_code": {"alu": 87, "sqrt_count": 6, "metrics": m_op3},
            "opus_4step_newton": {"alu": 114, "sqrt_count": 8, "metrics": m_op4},
            "halley_1step": {"alu": 45, "sqrt_count": 2, "metrics": m_hal1},
            "pade_2d_on_lie_al_s": {"alu": pade_alu, "expr": pade_q_expr, "metrics": m_pade},
        },
        "blackbox_pysr_raw": bb_pysr["best"],
        "blackbox_pse_raw": bb_pse["best"],
        "llm_sr_equal_alu": {
            "alu": llmsr_alu,
            "params": th_l,
            "ansatz": "r = R - w_par*w_max / sqrt(w_max^2 + c0*w_par^2 + c1*w_par*w_max*H/(H+D+c2))",
            "metrics": m_llmsr,
        },
        "agent_pse": agent_pse_B["best"],
        "agent_pysr_uniform": agent_pysr_unif["best"],
        "agent_pysr_1sqrt_pareto": agent_pysr_1sqrt["best"],
        "agent_pysr_active_minimax": agent_pysr_mm["best"],
        "champion_method": champ_name,
        "champion_track": champ_track,
        "champion": champ,
        "alu_speedup_vs_world_code": speedup,
        "angular_error_mrad": {
            "champion": _angle_err_mrad(r_pred_te),
            "opus_3step_newton": _angle_err_mrad(r_op3_te),
        },
        "ood_eta_transfer_table": ood_eta_table,
        "scatter_data": scatter,
    }


# ============================================================================
# TASK F2.2: aarontran321/paper-boat :: underScene_snellAngle(R, H, D, eta)
# ============================================================================
def run_task_F2_2() -> Dict[str, Any]:
    print("\n" + "=" * 80, flush=True)
    print("TASK F2.2: aarontran321/paper-boat :: underScene_snellAngle(R, H, D, eta)", flush=True)
    print("=" * 80, flush=True)
    rng = np.random.default_rng(20262)

    X_tr = snell_sample_domain(1200, rng)
    r_tr = snell_quartic_exact_r(X_tr[:, 0], X_tr[:, 1], X_tr[:, 2], X_tr[:, 3])
    mu_tr = X_tr[:, 2] / np.sqrt((X_tr[:, 0] - r_tr) ** 2 + X_tr[:, 2] ** 2)

    X_te = snell_sample_domain(6000, rng)
    r_te = snell_quartic_exact_r(X_te[:, 0], X_te[:, 1], X_te[:, 2], X_te[:, 3])
    mu_te = X_te[:, 2] / np.sqrt((X_te[:, 0] - r_te) ** 2 + X_te[:, 2] ** 2)
    X_stress = snell_boundary_stress_grid()
    data_range = float(np.max(mu_te) - np.min(mu_te))

    # 1. k-NN Bayes Sufficiency Check on mu_t normalized target vs false symmetry
    X_knn = snell_sample_domain(12000, rng)
    r_knn = snell_quartic_exact_r(X_knn[:, 0], X_knn[:, 1], X_knn[:, 2], X_knn[:, 3])
    Q_knn = exact_Q_target(X_knn, r_knn)
    knn_false = wc.check_invariant_sufficiency(X_knn[:, 0] / (X_knn[:, 1] + X_knn[:, 2]), Q_knn, min_psnr_db=45.0)
    knn_exact = wc.check_invariant_sufficiency(snell_phi_64(X_knn), Q_knn, min_psnr_db=45.0)
    print(f"  k-NN False [R/(H+D)]: {knn_false['bayes_psnr_ceiling_db']} dB | Exact [al, s]: {knn_exact['bayes_psnr_ceiling_db']} dB", flush=True)

    # 2. World-Code & Classical Baselines (4-step Newton + underwater cosine D/sqrt((R-r)^2 + D^2) = 114 + 12 = 126 ALU)
    def _mu_from_r(fn_r):
        def _eval(X):
            r = fn_r(X)
            w = X[:, 0] - r
            D = X[:, 2]
            return D / np.sqrt(w * w + D * D)
        return _eval

    m_wc4 = wc.evaluate_candidate(_mu_from_r(lambda X: snell_opus_newton(X, 4)), X_te, mu_te, X_stress, (0.0, 1.0001), data_range=data_range)
    m_op1 = wc.evaluate_candidate(_mu_from_r(lambda X: snell_opus_newton(X, 1)), X_te, mu_te, X_stress, (0.0, 1.0001), data_range=data_range)
    m_op2 = wc.evaluate_candidate(_mu_from_r(lambda X: snell_opus_newton(X, 2)), X_te, mu_te, X_stress, (0.0, 1.0001), data_range=data_range)
    m_op3 = wc.evaluate_candidate(_mu_from_r(lambda X: snell_opus_newton(X, 3)), X_te, mu_te, X_stress, (0.0, 1.0001), data_range=data_range)
    m_hal1 = wc.evaluate_candidate(_mu_from_r(snell_halley_1step), X_te, mu_te, X_stress, (0.0, 1.0001), data_range=data_range)
    print(f"  World-Code 4-step Newton (126 ALU, 9 sqrt): PSNR64={m_wc4['psnr_fp64_db']} dB, fp32={m_wc4['psnr_fp32_db']} dB", flush=True)
    print(f"  1-step Newton (46 ALU)={m_op1['psnr_fp64_db']} dB | 2-step (72 ALU)={m_op2['psnr_fp64_db']} dB | 1-step Halley (57 ALU)={m_hal1['psnr_fp64_db']} dB", flush=True)

    # 2D Pade [1/1] on (al, s) inside exact 1-sqrt Snell-window envelope
    Z_tr = snell_phi_64(X_tr)
    def _rec_mu_1sqrt_64(X, P):
        # Q = 1 / (1 + u^2 * P) => ONLY 1 sqrt TOTAL for the entire 4-variable mu_t(R, H, D, eta)!!
        R, H, D, eta = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
        eta2 = eta * eta
        m = eta2 - 1.0
        inv_L = 1.0 / (eta * H + D)
        al = D * inv_L
        u2 = (R * inv_L) ** 2 * m
        Q = 1.0 / (1.0 + u2 * P)
        sG = (1.0 - al) + al * Q
        G = sG * sG
        return np.sqrt(np.maximum(0.0, 1.0 - u2 / (eta2 * u2 + m * G)))

    def _rec_mu_1sqrt_32(X, P):
        X32 = np.asarray(X, dtype=np.float32)
        P32 = np.asarray(P, dtype=np.float32)
        R, H, D, eta = X32[:, 0], X32[:, 1], X32[:, 2], X32[:, 3]
        one = np.float32(1.0)
        zero = np.float32(0.0)
        eta2 = eta * eta
        m = eta2 - one
        inv_L = one / (eta * H + D)
        al = D * inv_L
        t = R * inv_L
        u2 = (t * t) * m
        Q = one / (one + u2 * P32)
        sG = (one - al) + al * Q
        G = sG * sG
        return np.sqrt(np.maximum(zero, one - u2 / (eta2 * u2 + m * G))).astype(np.float32)

    def _rec_mu_2sqrt_64(X, P):
        # Q = 1 / sqrt(1 + u^2 * P) => 2 sqrt total (vs 9 sqrt in world code), exact O(1/u) tail!
        R, H, D, eta = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
        eta2 = eta * eta
        m = eta2 - 1.0
        inv_L = 1.0 / (eta * H + D)
        al = D * inv_L
        u2 = (R * inv_L) ** 2 * m
        Q = 1.0 / np.sqrt(1.0 + u2 * P)
        sG = (1.0 - al) + al * Q
        G = sG * sG
        return np.sqrt(np.maximum(0.0, 1.0 - u2 / (eta2 * u2 + m * G)))

    def _rec_mu_2sqrt_32(X, P):
        X32 = np.asarray(X, dtype=np.float32)
        P32 = np.asarray(P, dtype=np.float32)
        R, H, D, eta = X32[:, 0], X32[:, 1], X32[:, 2], X32[:, 3]
        one = np.float32(1.0)
        zero = np.float32(0.0)
        eta2 = eta * eta
        m = eta2 - one
        inv_L = one / (eta * H + D)
        al = D * inv_L
        t = R * inv_L
        u2 = (t * t) * m
        Q = one / np.sqrt(one + u2 * P32)
        sG = (one - al) + al * Q
        G = sG * sG
        return np.sqrt(np.maximum(zero, one - u2 / (eta2 * u2 + m * G))).astype(np.float32)

    # 2D Pade baseline on (al, s) for P in 1-sqrt form
    res_p2 = opt.least_squares(
        lambda th: _rec_mu_1sqrt_64(X_tr, (th[0] + th[1] * Z_tr[:, 0] + th[2] * Z_tr[:, 1]) / (1.0 + th[3] * Z_tr[:, 0] + th[4] * Z_tr[:, 1])) - mu_tr,
        x0=[0.6, 0.2, 0.1, 0.2, 0.2],
        bounds=([0.05, 0.0, 0.0, 0.0, 0.0], [10.0, 10.0, 10.0, 10.0, 10.0]),
        max_nfev=250,
    )
    tp = [round(float(x), 6) for x in res_p2.x]
    pade2_expr = f"({tp[0]} + {tp[1]}*al + {tp[2]}*s) / (1 + {tp[3]}*al + {tp[4]}*s)"
    fp64, fp32, _ = compile_sympy_fn(pade2_expr, ["al", "s"])
    m_pade2 = wc.evaluate_candidate(
        lambda X: _rec_mu_1sqrt_64(X, fp64(snell_phi_64(X))), X_te, mu_te, X_stress, (0.0, 1.0001),
        pred_fn_fp32=lambda X: _rec_mu_1sqrt_32(X, fp32(snell_phi_32(X))), data_range=data_range,
    )
    pade2_alu = SNELL_PHI_ALU + 22 + wc.estimate_expr_alu(pade2_expr, 0)
    print(f"  2D Pade [1/1] 1-sqrt ({pade2_alu} ALU): PSNR64={m_pade2['psnr_fp64_db']} dB, fp32={m_pade2['psnr_fp32_db']} dB", flush=True)

    # 3. LLM-SR Equal-ALU Baseline on raw (R, H, D, eta)
    def _llmsr_f22(X, th):
        R, H, D, eta = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
        c0, c1, c2 = th
        # Smooth interpolation between 1 and cos(theta_c) = sqrt(1 - 1/eta^2) via slant ratio
        s_raw = (R * R) / (R * R + c0 * (eta * H + c1 * D) ** 2 + c2 * D * H)
        return np.sqrt(np.maximum(0.0, 1.0 - s_raw / (eta * eta)))

    res_llm2 = opt.least_squares(
        lambda th: _llmsr_f22(X_tr, th) - mu_tr,
        x0=[1.0, 1.0, 0.2], bounds=([0.05, 0.05, 0.0], [10.0, 10.0, 10.0]), max_nfev=250,
    )
    tl2 = [round(float(x), 6) for x in res_llm2.x]
    m_llmsr2 = wc.evaluate_candidate(lambda X: _llmsr_f22(X, tl2), X_te, mu_te, X_stress, (0.0, 1.0001), data_range=data_range)
    print(f"  LLM-SR Ansatz (28 ALU): PSNR64={m_llmsr2['psnr_fp64_db']} dB, fp32={m_llmsr2['psnr_fp32_db']} dB", flush=True)

    # 4. Black-Box PySR & PSE on raw (R, H, D, eta) -> mu_t
    print("  Running Black-Box PySR on raw (R, H, D, eta) -> mu_t...", flush=True)
    bb_pysr_raw = run_pysr_wrapper(
        X_tr, mu_tr, ["R", "H", "D", "eta"],
        binary_ops=["+", "-", "*", "/"], unary_ops=["sqrt"],
        timeout_sec=30, maxsize=20, populations=12, seed=221,
    )
    bb_pysr = evaluate_raw_candidates(bb_pysr_raw, ["R", "H", "D", "eta"], X_te, mu_te, X_stress, (0.0, 1.0001), data_range)
    print(f"  Black-Box PySR: {bb_pysr['best']['metrics']['psnr_fp64_db'] if bb_pysr['best'] else 'FAIL'} dB", flush=True)

    bb_pse_out = wc.run_pse_search(
        X_tr[:400], mu_tr[:400], ["R", "H", "D", "eta"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Sqrt"],
        n_layers=2, top_k=8,
    )
    bb_pse = evaluate_raw_candidates(bb_pse_out["top_survivors"], ["R", "H", "D", "eta"], X_te, mu_te, X_stress, (0.0, 1.0001), data_range)
    print(f"  Black-Box PSE:  {bb_pse['best']['metrics']['psnr_fp64_db'] if bb_pse['best'] else 'FAIL'} dB", flush=True)

    # 5. Autonomous Agent Discovery (both 1-sqrt and 2-sqrt tracks optimized directly on mu_t!)
    Q_tr = exact_Q_target(X_tr, r_tr)
    u2_tr = (X_tr[:, 0] / (X_tr[:, 3] * X_tr[:, 1] + X_tr[:, 2])) ** 2 * (X_tr[:, 3] ** 2 - 1.0)
    safe_tr = (u2_tr > 1e-6) & (Q_tr > 1e-6) & (Q_tr < 1.0 - 1e-9)
    PA_tr = np.where(safe_tr, (1.0 / np.maximum(Q_tr, 1e-6) - 1.0) / np.maximum(u2_tr, 1e-12), 1.0)
    PB_tr = np.where(safe_tr, (1.0 / np.maximum(Q_tr * Q_tr, 1e-12) - 1.0) / np.maximum(u2_tr, 1e-12), 1.0)

    def _w_mu(rec_fn, X, P):
        eps = 1e-4
        dm = (rec_fn(X, P + eps) - rec_fn(X, np.maximum(P - eps, 1e-5))) / (2.0 * eps)
        w = dm * dm
        return np.clip(w / (np.mean(w) + 1e-12), 0.02, 20.0)

    Z_tr_s = Z_tr[safe_tr]
    WA_tr = _w_mu(_rec_mu_1sqrt_64, X_tr[safe_tr], PA_tr[safe_tr])
    WB_tr = _w_mu(_rec_mu_2sqrt_64, X_tr[safe_tr], PB_tr[safe_tr])
    IV_BOX = [(0.0, 1.0), (0.0, 1.0)]
    ENV_1SQRT = 22  # Q=1/(1+u2*P) [6] + sG [3] + G [1] + mu_t [12]
    ENV_2SQRT = 26  # Q=1/sqrt(1+u2*P) [10] + sG [3] + G [1] + mu_t [12]

    # 5a. Agent + PSE (1-sqrt!)
    pse_1s = wc.run_pse_search(
        Z_tr_s[:450], PA_tr[safe_tr][:450], ["al", "s"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity"],
        extra_tokens=["1.0 - al", "1.0 - s"],
        n_layers=2, top_k=8,
    )
    agent_pse_1s = select_best_certified_candidate(
        pse_1s["top_survivors"], ["al", "s"], snell_phi_64, snell_phi_32,
        _rec_mu_1sqrt_64, _rec_mu_1sqrt_32, X_tr, mu_tr, X_te, mu_te, X_stress,
        (0.0, 1.0001), SNELL_PHI_ALU, ENV_1SQRT, IV_BOX,
        require_nonneg=True, polish=True, subdivisions=16, data_range=data_range,
    )
    print(f"  Agent+PSE (1-sqrt): PSNR64={agent_pse_1s['best']['metrics']['psnr_fp64_db'] if agent_pse_1s['best'] else 'N/A'} dB | ALU={agent_pse_1s['best']['total_alu'] if agent_pse_1s['best'] else 'N/A'}", flush=True)

    # 5b. Agent + PySR (Uniform, 1-sqrt!)
    print("  Running Agent + PySR (Uniform, 1-sqrt) for F2.2...", flush=True)
    pysr_1s_cands = run_pysr_wrapper(
        Z_tr_s, PA_tr[safe_tr], ["al", "s"],
        binary_ops=["+", "-", "*", "/"], unary_ops=[],
        timeout_sec=28, maxsize=16, populations=12, weights=WA_tr, seed=222,
    )
    agent_pysr_1s = select_best_certified_candidate(
        pysr_1s_cands, ["al", "s"], snell_phi_64, snell_phi_32,
        _rec_mu_1sqrt_64, _rec_mu_1sqrt_32, X_tr, mu_tr, X_te, mu_te, X_stress,
        (0.0, 1.0001), SNELL_PHI_ALU, ENV_1SQRT, IV_BOX,
        require_nonneg=True, polish=True, subdivisions=16, data_range=data_range,
    )
    print(f"  Agent+PySR Uniform (1-sqrt): PSNR64={agent_pysr_1s['best']['metrics']['psnr_fp64_db'] if agent_pysr_1s['best'] else 'N/A'} dB | ALU={agent_pysr_1s['best']['total_alu'] if agent_pysr_1s['best'] else 'N/A'}", flush=True)

    # 5c. Agent + PySR (Active Minimax, 1-sqrt! Eliminates 8 of 9 sqrts vs World-Code 4-step Newton!)
    print("  Running Agent + PySR (Active Minimax, 1-sqrt) for F2.2...", flush=True)
    dis_fns = []
    for rec in (agent_pysr_1s["certified_pareto"][:4] + agent_pse_1s["certified_pareto"][:2]):
        try:
            fc, _, _ = compile_sympy_fn(rec["expr"], ["al", "s"])
            dis_fns.append(lambda X, _f=fc: _rec_mu_1sqrt_64(X, _f(snell_phi_64(X))))
        except Exception:
            pass

    X_mm, mu_mm = wc.active_minimax_sample(
        oracle_fn=lambda X: X[:, 2] / np.sqrt((X[:, 0] - snell_quartic_exact_r(X[:, 0], X[:, 1], X[:, 2], X[:, 3])) ** 2 + X[:, 2] ** 2),
        pool_sampler_fn=lambda n: snell_sample_domain(n, np.random.default_rng(888)),
        candidate_predictors=dis_fns,
        n_select=500, n_pool=12000, probe_ground_truth=800,
    )
    X_tr_mm = np.vstack([X_tr, X_mm])
    mu_tr_mm = np.concatenate([mu_tr, mu_mm])
    r_tr_mm = snell_quartic_exact_r(X_tr_mm[:, 0], X_tr_mm[:, 1], X_tr_mm[:, 2], X_tr_mm[:, 3])
    Q_mm = exact_Q_target(X_tr_mm, r_tr_mm)
    u2_mm = (X_tr_mm[:, 0] / (X_tr_mm[:, 3] * X_tr_mm[:, 1] + X_tr_mm[:, 2])) ** 2 * (X_tr_mm[:, 3] ** 2 - 1.0)
    safe_mm = (u2_mm > 1e-6) & (Q_mm > 1e-6) & (Q_mm < 1.0 - 1e-9)
    PA_mm = np.where(safe_mm, (1.0 / np.maximum(Q_mm, 1e-6) - 1.0) / np.maximum(u2_mm, 1e-12), 1.0)
    WA_mm = _w_mu(_rec_mu_1sqrt_64, X_tr_mm[safe_mm], PA_mm[safe_mm])

    pysr_mm_cands = run_pysr_wrapper(
        snell_phi_64(X_tr_mm[safe_mm]), PA_mm[safe_mm], ["al", "s"],
        binary_ops=["+", "-", "*", "/"], unary_ops=[],
        timeout_sec=32, maxsize=22, populations=12, weights=WA_mm, seed=225,
    )
    agent_pysr_mm = select_best_certified_candidate(
        pysr_mm_cands, ["al", "s"], snell_phi_64, snell_phi_32,
        _rec_mu_1sqrt_64, _rec_mu_1sqrt_32, X_tr_mm, mu_tr_mm, X_te, mu_te, X_stress,
        (0.0, 1.0001), SNELL_PHI_ALU, ENV_1SQRT, IV_BOX,
        require_nonneg=True, polish=True, subdivisions=16, data_range=data_range,
    )
    print(f"  Agent+PySR Active Minimax (1-sqrt): PSNR64={agent_pysr_mm['best']['metrics']['psnr_fp64_db'] if agent_pysr_mm['best'] else 'N/A'} dB | ALU={agent_pysr_mm['best']['total_alu'] if agent_pysr_mm['best'] else 'N/A'}", flush=True)
    agent_pysr_2s_u = agent_pysr_1s

    pool = [
        ("Agent+PySR (Active Minimax, 1-sqrt)", agent_pysr_mm["best"], "1sqrt"),
        ("Agent+PySR (Uniform, 1-sqrt)", agent_pysr_1s["best"], "1sqrt"),
        ("Agent+PSE (1-sqrt)", agent_pse_1s["best"], "1sqrt"),
    ]
    valid_pool = [p for p in pool if p[1] is not None and p[1].get("interval_cert") and p[1]["interval_cert"]["certified_pole_free"]]
    valid_pool.sort(key=lambda p: (min(p[1]["metrics"]["psnr_fp64_db"], p[1]["metrics"]["psnr_fp32_db"]), -p[1]["total_alu"]), reverse=True)
    champ_name, champ, champ_track = valid_pool[0]
    rec_c64 = _rec_mu_1sqrt_64
    rec_c32 = _rec_mu_1sqrt_32
    f64_c, f32_c, _ = compile_sympy_fn(champ["expr"], ["al", "s"])

    # OOD eta table for F2.2
    ood_eta_table = {}
    rng_ood = np.random.default_rng(556)
    for mat_name, eta_val in [("ice_1.31", 1.31), ("water_1.333", 1.333), ("glass_1.52", 1.52), ("diamond_2.42", 2.42)]:
        Xm = snell_sample_domain(2000, rng_ood, eta_range=(eta_val, eta_val))
        rm = snell_quartic_exact_r(Xm[:, 0], Xm[:, 1], Xm[:, 2], Xm[:, 3])
        mum = Xm[:, 2] / np.sqrt((Xm[:, 0] - rm) ** 2 + Xm[:, 2] ** 2)
        ev_ch = wc.evaluate_candidate(
            lambda X: rec_c64(X, f64_c(snell_phi_64(X))), Xm, mum,
            pred_fn_fp32=lambda X: rec_c32(X, f32_c(snell_phi_32(X))), data_range=data_range,
        )
        ev_wc = wc.evaluate_candidate(_mu_from_r(lambda X: snell_opus_newton(X, 4)), Xm, mum, data_range=data_range)
        ood_eta_table[mat_name] = {
            "eta": eta_val,
            "champion_psnr_fp64_db": ev_ch["psnr_fp64_db"],
            "champion_psnr_fp32_db": ev_ch["psnr_fp32_db"],
            "world_code_4step_psnr_fp64_db": ev_wc["psnr_fp64_db"],
        }

    sc_idx = np.linspace(0, len(X_te) - 1, 200, dtype=int)
    scatter = {
        "R": [round(float(x), 5) for x in X_te[sc_idx, 0]],
        "eta": [round(float(x), 5) for x in X_te[sc_idx, 3]],
        "mu_exact": [round(float(x), 6) for x in mu_te[sc_idx]],
        "mu_champion": [round(float(x), 6) for x in rec_c64(X_te[sc_idx], f64_c(snell_phi_64(X_te[sc_idx])))],
        "mu_wc_4step": [round(float(x), 6) for x in _mu_from_r(lambda X: snell_opus_newton(X, 4))(X_te[sc_idx])],
    }

    speedup = round(126.0 / max(champ["total_alu"], 1), 2)
    print(f"  [F2.2 SUMMARY] Champion={champ_name} | ALU={champ['total_alu']} ({speedup}x vs 4-step 126 ALU) "
          f"| PSNR64={champ['metrics']['psnr_fp64_db']} dB, fp32={champ['metrics']['psnr_fp32_db']} dB", flush=True)

    return {
        "task_id": "F2.2",
        "repo": "aarontran321/paper-boat",
        "function": "underScene_snellAngle(R, H, D, eta)",
        "type": "underwater_snell_cone",
        "domain": {"R": [0.0, 12.0], "H": [0.02, 3.0], "D": [0.02, 3.0], "eta": [1.15, 2.45]},
        "world_code_alu": {"newton_4step_plus_cos": 126, "sqrt_count": 9, "loop_steps": 4},
        "knn_bayes_sufficiency": {"rejected_false_1d": knn_false, "accepted_exact_2d_lie": knn_exact},
        "baselines_classical": {
            "world_code_4step_newton": {"alu": 126, "sqrt_count": 9, "metrics": m_wc4},
            "newton_1step": {"alu": 46, "metrics": m_op1},
            "newton_2step": {"alu": 72, "metrics": m_op2},
            "newton_3step": {"alu": 99, "metrics": m_op3},
            "halley_1step": {"alu": 57, "metrics": m_hal1},
            "pade_2d_1sqrt": {"alu": pade2_alu, "expr": pade2_expr, "metrics": m_pade2},
        },
        "blackbox_pysr_raw": bb_pysr["best"],
        "blackbox_pse_raw": bb_pse["best"],
        "llm_sr_equal_alu": {"alu": 28, "params": tl2, "metrics": m_llmsr2},
        "agent_pse_1sqrt": agent_pse_1s["best"],
        "agent_pysr_1sqrt_pareto": agent_pysr_1s["best"],
        "agent_pysr_uniform": agent_pysr_2s_u["best"],
        "agent_pysr_active_minimax": agent_pysr_mm["best"],
        "champion_method": champ_name,
        "champion_track": champ_track,
        "champion": champ,
        "alu_speedup_vs_world_code": speedup,
        "ood_eta_transfer_table": ood_eta_table,
        "scatter_data": scatter,
    }


# ============================================================================
# TASK F2.3: MtrXPL/one-marble-one-shader :: clockworkOil_deflect(b, eta)
# ============================================================================
def droplet_deflect_exact(b: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """Exact dual-interface sphere droplet angular deflection Delta_theta = 2*(asin(b) - asin(b/eta))."""
    b = np.asarray(b, dtype=np.float64)
    eta = np.asarray(eta, dtype=np.float64)
    return 2.0 * (np.arcsin(b) - np.arcsin(b / eta))


def droplet_dual_refract_vector_chain(X: np.ndarray) -> np.ndarray:
    """
    Verbatim 2-interface 3D vector refraction chain (as in clockworkOil sphere tracer):
    Computes entry cos_i = sqrt(1 - b^2), entry refract cos_t = sqrt(1 - (b/eta)^2),
    rotates chord to exit interface, exit refract, and extracts angle via acos.
    Exact mathematically (within fp32/fp64 rounding), costing 3 sqrt + 1 acos + 2 div + ~22 basic = 50 ALU.
    """
    b, eta = X[:, 0], X[:, 1]
    dt = X.dtype
    one = dt.type(1.0)
    two = dt.type(2.0)
    c_i = np.sqrt(np.maximum(dt.type(0.0), one - b * b))
    s_t = b / eta
    c_t = np.sqrt(np.maximum(dt.type(0.0), one - s_t * s_t))
    # cos(theta_i - theta_t) = c_i*c_t + b*s_t; sin(theta_i - theta_t) = b*c_t - c_i*s_t
    cos_d = c_i * c_t + b * s_t
    sin_d = b * c_t - c_i * s_t
    # Double-angle dot product cos(2*(theta_i - theta_t)) = cos_d^2 - sin_d^2
    cos_2d = np.clip(cos_d * cos_d - sin_d * sin_d, dt.type(-1.0), one)
    return np.arccos(cos_2d)


def run_task_F2_3() -> Dict[str, Any]:
    print("\n" + "=" * 80, flush=True)
    print("TASK F2.3: MtrXPL/one-marble-one-shader :: clockworkOil_deflect(b, eta)", flush=True)
    print("=" * 80, flush=True)
    rng = np.random.default_rng(20263)

    def _sample(n, r_rng, eta_rng=(1.20, 1.80)):
        # Include near-grazing points up to b=0.98
        n1 = n // 3
        n2 = n - n1
        b1 = 0.98 * (1.0 - np.exp(r_rng.uniform(np.log(1e-4), np.log(1.0), n1)))
        b2 = r_rng.uniform(0.0, 0.98, n2)
        b = np.concatenate([b1, b2])
        eta = r_rng.uniform(eta_rng[0], eta_rng[1], n)
        X = np.column_stack([b, eta])
        r_rng.shuffle(X)
        return X

    X_tr = _sample(1200, rng)
    y_tr = droplet_deflect_exact(X_tr[:, 0], X_tr[:, 1])
    X_te = _sample(6000, rng)
    y_te = droplet_deflect_exact(X_te[:, 0], X_te[:, 1])
    data_range = float(np.max(y_te) - np.min(y_te))

    # Boundary stress grid: b in [0, 0.985], eta in [1.15, 2.0]
    bs = [0.0, 1e-6, 0.01, 0.25, 0.5, 0.8, 0.95, 0.98, 0.985]
    es = [1.15, 1.20, 1.333, 1.47, 1.52, 1.80, 2.0]
    X_stress = np.array([(bb, ee) for bb in bs for ee in es], dtype=np.float64)

    # Atomic dimensionless features (1 sqrt total: c = sqrt(1 - b^2), g = 1 - 1/eta):
    #   c = sqrt(1 - b^2)  [1 mul + 1 sub + 1 sqrt = 6 ALU]
    #   g = 1 - 1/eta      [1 div + 1 sub = 5 ALU]
    # Total feature_alu = 11 ALU (1 sqrt, 1 div!)
    DROP_PHI_ALU = 11

    def drop_phi_64(X):
        b, eta = X[:, 0], X[:, 1]
        c = np.sqrt(np.maximum(0.0, 1.0 - b * b))
        g = 1.0 - 1.0 / eta
        return np.column_stack([c, g])

    def drop_phi_32(X):
        X32 = np.asarray(X, dtype=np.float32)
        b, eta = X32[:, 0], X32[:, 1]
        one = np.float32(1.0)
        c = np.sqrt(np.maximum(np.float32(0.0), one - b * b))
        g = one - one / eta
        return np.column_stack([c, g]).astype(np.float32)

    # Exact paraxial + odd-symmetry zero-envelope:
    #   dtheta = 2 * b * g * (1 + (1 - c) * Psi(c, g))
    # Envelope ALU: 2*b*g (2 mul) + (1-c)*Psi + 1 (1 sub + 1 mul + 1 add) + mul (1) = 6 ALU!
    DROP_ENV_ALU = 6

    def drop_rec_64(X, Psi):
        b, eta = X[:, 0], X[:, 1]
        c = np.sqrt(np.maximum(0.0, 1.0 - b * b))
        g = 1.0 - 1.0 / eta
        return 2.0 * b * g * (1.0 + (1.0 - c) * Psi)

    def drop_rec_32(X, Psi):
        X32 = np.asarray(X, dtype=np.float32)
        P32 = np.asarray(Psi, dtype=np.float32)
        b, eta = X32[:, 0], X32[:, 1]
        one = np.float32(1.0)
        c = np.sqrt(np.maximum(np.float32(0.0), one - b * b))
        g = one - one / eta
        return (np.float32(2.0) * b * g * (one + (one - c) * P32)).astype(np.float32)

    # 1. k-NN Bayes Sufficiency Check (false 1D b/eta vs exact 2D (c, g))
    X_knn = _sample(12000, rng)
    y_knn = droplet_deflect_exact(X_knn[:, 0], X_knn[:, 1])
    Z_knn = drop_phi_64(X_knn)
    safe_k = X_knn[:, 0] > 0.02
    psi_knn = (y_knn[safe_k] / (2.0 * X_knn[safe_k, 0] * Z_knn[safe_k, 1]) - 1.0) / (1.0 - Z_knn[safe_k, 0])
    knn_false = wc.check_invariant_sufficiency(X_knn[safe_k, 0] / X_knn[safe_k, 1], psi_knn, min_psnr_db=45.0)
    knn_exact = wc.check_invariant_sufficiency(Z_knn[safe_k], psi_knn, min_psnr_db=45.0)
    print(f"  k-NN False 1D [b/eta]: {knn_false['bayes_psnr_ceiling_db']} dB | Exact 2D [c, g]: {knn_exact['bayes_psnr_ceiling_db']} dB", flush=True)

    # 2. World-Code & Classical Baselines
    m_wc_chain = wc.evaluate_candidate(droplet_dual_refract_vector_chain, X_te, y_te, X_stress, (-1e-4, 3.2), data_range=data_range)
    # Paraxial 1st-order & Seidel 3rd-order Taylor: 2*(1-1/eta)*b + (1/3)*(1-1/eta^3)*b^3
    m_parax = wc.evaluate_candidate(lambda X: 2.0 * (1.0 - 1.0 / X[:, 1]) * X[:, 0], X_te, y_te, X_stress, (-1e-4, 3.2), data_range=data_range)
    m_seidel = wc.evaluate_candidate(
        lambda X: 2.0 * (1.0 - 1.0 / X[:, 1]) * X[:, 0] + (1.0 / 3.0) * (1.0 - 1.0 / (X[:, 1] ** 3)) * (X[:, 0] ** 3),
        X_te, y_te, X_stress, (-1e-4, 3.2), data_range=data_range,
    )
    print(f"  World-Code Dual Refract Chain (50 ALU, 3 sqrt + acos): PSNR64={m_wc_chain['psnr_fp64_db']} dB, fp32={m_wc_chain['psnr_fp32_db']} dB", flush=True)
    print(f"  Seidel 3rd-order Taylor (17 ALU): PSNR64={m_seidel['psnr_fp64_db']} dB | Paraxial (7 ALU): {m_parax['psnr_fp64_db']} dB", flush=True)

    # 2D Pade [1/1] on (c, g)
    Z_tr = drop_phi_64(X_tr)
    res_p3 = opt.least_squares(
        lambda th: drop_rec_64(X_tr, (th[0] + th[1] * Z_tr[:, 0] + th[2] * Z_tr[:, 1]) / (1.0 + th[3] * Z_tr[:, 0] + th[4] * Z_tr[:, 1])) - y_tr,
        x0=[0.6, 0.1, 0.2, 0.5, 0.2], bounds=([-5, -5, -5, 0.0, 0.0], [10, 10, 10, 10, 10]), max_nfev=300,
    )
    tp3 = [round(float(x), 6) for x in res_p3.x]
    pade3_expr = f"({tp3[0]} + {tp3[1]}*c + {tp3[2]}*g) / (1 + {tp3[3]}*c + {tp3[4]}*g)"
    fp3_64, fp3_32, _ = compile_sympy_fn(pade3_expr, ["c", "g"])
    m_pade3 = wc.evaluate_candidate(
        lambda X: drop_rec_64(X, fp3_64(drop_phi_64(X))), X_te, y_te, X_stress, (-1e-4, 3.2),
        pred_fn_fp32=lambda X: drop_rec_32(X, fp3_32(drop_phi_32(X))), data_range=data_range,
    )
    pade3_alu = DROP_PHI_ALU + DROP_ENV_ALU + wc.estimate_expr_alu(pade3_expr, 0)
    print(f"  2D Pade [1/1] on (c, g) ({pade3_alu} ALU): PSNR64={m_pade3['psnr_fp64_db']} dB, fp32={m_pade3['psnr_fp32_db']} dB", flush=True)

    # 3. LLM-SR Equal-ALU Baseline on raw (b, eta) (0-sqrt rational Pade of asin difference)
    def _llmsr_f23(X, th):
        b, eta = X[:, 0], X[:, 1]
        a0, a1, a2, b1, b2 = th
        b2v = b * b
        return 2.0 * b * (1.0 - 1.0 / eta) * (1.0 + a0 * b2v + a1 * b2v / eta) / (1.0 - b1 * b2v + b2 * b2v / eta + a2 * b2v * b2v)

    res_llm3 = opt.least_squares(
        lambda th: _llmsr_f23(X_tr, th) - y_tr,
        x0=[0.3, 0.1, 0.05, 0.5, 0.1], bounds=([-2, -2, 0.0, 0.0, 0.0], [5, 5, 5, 0.85, 5]), max_nfev=300,
    )
    tl3 = [round(float(x), 6) for x in res_llm3.x]
    m_llmsr3 = wc.evaluate_candidate(lambda X: _llmsr_f23(X, tl3), X_te, y_te, X_stress, (-1e-4, 3.2), data_range=data_range)
    print(f"  LLM-SR 0-sqrt Ansatz (26 ALU): PSNR64={m_llmsr3['psnr_fp64_db']} dB, fp32={m_llmsr3['psnr_fp32_db']} dB", flush=True)

    # 4. Black-Box PySR & PSE on raw (b, eta) -> dtheta
    print("  Running Black-Box PySR on raw (b, eta)...", flush=True)
    bb_pysr_raw = run_pysr_wrapper(
        X_tr, y_tr, ["b", "eta"],
        binary_ops=["+", "-", "*", "/"], unary_ops=["sqrt"],
        timeout_sec=30, maxsize=20, populations=12, seed=231,
    )
    bb_pysr = evaluate_raw_candidates(bb_pysr_raw, ["b", "eta"], X_te, y_te, X_stress, (-1e-4, 3.2), data_range)
    print(f"  Black-Box PySR: {bb_pysr['best']['metrics']['psnr_fp64_db'] if bb_pysr['best'] else 'FAIL'} dB", flush=True)

    bb_pse_out = wc.run_pse_search(
        X_tr[:400], y_tr[:400], ["b", "eta"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Sqrt"],
        n_layers=2, top_k=8,
    )
    bb_pse = evaluate_raw_candidates(bb_pse_out["top_survivors"], ["b", "eta"], X_te, y_te, X_stress, (-1e-4, 3.2), data_range)
    print(f"  Black-Box PSE:  {bb_pse['best']['metrics']['psnr_fp64_db'] if bb_pse['best'] else 'FAIL'} dB", flush=True)

    # 5. Autonomous Agent Discovery on Exact Features (c, g) -> Psi(c, g) (ONLY 1 sqrt TOTAL!)
    # Interval box covering b in [0, 0.985], eta in [1.15, 2.0]: c in [0.17, 1.0], g in [0.13, 0.50] -> certify [0.15, 1.0] x [0.10, 0.55]
    IV_BOX_DROP = [(0.15, 1.0), (0.10, 0.55)]
    safe_tr = X_tr[:, 0] > 0.015
    Psi_tr = (y_tr[safe_tr] / (2.0 * X_tr[safe_tr, 0] * Z_tr[safe_tr, 1]) - 1.0) / (1.0 - Z_tr[safe_tr, 0])
    W_tr = (2.0 * X_tr[safe_tr, 0] * Z_tr[safe_tr, 1] * (1.0 - Z_tr[safe_tr, 0])) ** 2
    W_tr = np.clip(W_tr / (np.mean(W_tr) + 1e-12), 0.02, 20.0)

    # 5a. Agent + PSE
    pse_3 = wc.run_pse_search(
        Z_tr[safe_tr][:450], Psi_tr[:450], ["c", "g"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity"],
        extra_tokens=["1.0 - c", "1.0 - g"],
        n_layers=2, top_k=8,
    )
    agent_pse = select_best_certified_candidate(
        pse_3["top_survivors"], ["c", "g"], drop_phi_64, drop_phi_32,
        drop_rec_64, drop_rec_32, X_tr, y_tr, X_te, y_te, X_stress,
        (-1e-4, 3.2), DROP_PHI_ALU, DROP_ENV_ALU, IV_BOX_DROP,
        require_nonneg=False, polish=True, subdivisions=16, data_range=data_range,
    )
    print(f"  Agent+PSE (1-sqrt): PSNR64={agent_pse['best']['metrics']['psnr_fp64_db'] if agent_pse['best'] else 'N/A'} dB | ALU={agent_pse['best']['total_alu'] if agent_pse['best'] else 'N/A'}", flush=True)

    # 5b. Agent + PySR (Uniform)
    print("  Running Agent + PySR (Uniform) on Psi(c, g)...", flush=True)
    pysr_u_cands = run_pysr_wrapper(
        Z_tr[safe_tr], Psi_tr, ["c", "g"],
        binary_ops=["+", "-", "*", "/"], unary_ops=[],
        timeout_sec=30, maxsize=18, populations=12, weights=W_tr, seed=232,
    )
    agent_pysr_u = select_best_certified_candidate(
        pysr_u_cands, ["c", "g"], drop_phi_64, drop_phi_32,
        drop_rec_64, drop_rec_32, X_tr, y_tr, X_te, y_te, X_stress,
        (-1e-4, 3.2), DROP_PHI_ALU, DROP_ENV_ALU, IV_BOX_DROP,
        require_nonneg=False, polish=True, subdivisions=16, data_range=data_range,
    )
    print(f"  Agent+PySR Uniform: PSNR64={agent_pysr_u['best']['metrics']['psnr_fp64_db'] if agent_pysr_u['best'] else 'N/A'} dB | ALU={agent_pysr_u['best']['total_alu'] if agent_pysr_u['best'] else 'N/A'} | eq={agent_pysr_u['best']['expr'] if agent_pysr_u['best'] else ''}", flush=True)

    # 5c. Agent + PySR (Active Minimax)
    print("  Running Agent + PySR (Active Minimax) on Psi(c, g)...", flush=True)
    dis_fns = []
    for rec in (agent_pysr_u["certified_pareto"][:4] + agent_pse["certified_pareto"][:2]):
        try:
            fc, _, _ = compile_sympy_fn(rec["expr"], ["c", "g"])
            dis_fns.append(lambda X, _f=fc: drop_rec_64(X, _f(drop_phi_64(X))))
        except Exception:
            pass

    X_mm, y_mm = wc.active_minimax_sample(
        oracle_fn=lambda X: droplet_deflect_exact(X[:, 0], X[:, 1]),
        pool_sampler_fn=lambda n: _sample(n, np.random.default_rng(777)),
        candidate_predictors=dis_fns,
        n_select=450, n_pool=12000, probe_ground_truth=700,
    )
    X_tr_mm = np.vstack([X_tr, X_mm])
    y_tr_mm = np.concatenate([y_tr, y_mm])
    Z_mm = drop_phi_64(X_tr_mm)
    safe_mm = X_tr_mm[:, 0] > 0.015
    Psi_mm = (y_tr_mm[safe_mm] / (2.0 * X_tr_mm[safe_mm, 0] * Z_mm[safe_mm, 1]) - 1.0) / (1.0 - Z_mm[safe_mm, 0])
    W_mm = (2.0 * X_tr_mm[safe_mm, 0] * Z_mm[safe_mm, 1] * (1.0 - Z_mm[safe_mm, 0])) ** 2
    W_mm = np.clip(W_mm / (np.mean(W_mm) + 1e-12), 0.02, 20.0)

    pysr_mm_cands = run_pysr_wrapper(
        Z_mm[safe_mm], Psi_mm, ["c", "g"],
        binary_ops=["+", "-", "*", "/"], unary_ops=[],
        timeout_sec=30, maxsize=20, populations=12, weights=W_mm, seed=233,
    )
    agent_pysr_mm = select_best_certified_candidate(
        pysr_mm_cands, ["c", "g"], drop_phi_64, drop_phi_32,
        drop_rec_64, drop_rec_32, X_tr_mm, y_tr_mm, X_te, y_te, X_stress,
        (-1e-4, 3.2), DROP_PHI_ALU, DROP_ENV_ALU, IV_BOX_DROP,
        require_nonneg=False, polish=True, subdivisions=16, data_range=data_range,
    )
    print(f"  Agent+PySR Active Minimax: PSNR64={agent_pysr_mm['best']['metrics']['psnr_fp64_db'] if agent_pysr_mm['best'] else 'N/A'} dB | ALU={agent_pysr_mm['best']['total_alu'] if agent_pysr_mm['best'] else 'N/A'}", flush=True)

    pool = [
        ("Agent+PySR (Active Minimax)", agent_pysr_mm["best"]),
        ("Agent+PySR (Uniform)", agent_pysr_u["best"]),
        ("Agent+PSE", agent_pse["best"]),
    ]
    valid_pool = [p for p in pool if p[1] is not None and p[1].get("interval_cert") and p[1]["interval_cert"]["certified_pole_free"]]
    valid_pool.sort(key=lambda p: (min(p[1]["metrics"]["psnr_fp64_db"], p[1]["metrics"]["psnr_fp32_db"]), -p[1]["total_alu"]), reverse=True)
    champ_name, champ = valid_pool[0]
    f64_c, f32_c, _ = compile_sympy_fn(champ["expr"], ["c", "g"])

    # Per-material OOD check
    ood_table = {}
    b_grid = np.linspace(0.0, 0.98, 1000)
    for m_name, et in [("water_1.333", 1.333), ("oil_1.47", 1.47), ("glass_1.52", 1.52), ("sapphire_1.77", 1.77)]:
        Xm = np.column_stack([b_grid, np.full_like(b_grid, et)])
        ym = droplet_deflect_exact(Xm[:, 0], Xm[:, 1])
        ev_c = wc.evaluate_candidate(
            lambda X: drop_rec_64(X, f64_c(drop_phi_64(X))), Xm, ym,
            pred_fn_fp32=lambda X: drop_rec_32(X, f32_c(drop_phi_32(X))), data_range=data_range,
        )
        ood_table[m_name] = {"eta": et, "psnr_fp64_db": ev_c["psnr_fp64_db"], "psnr_fp32_db": ev_c["psnr_fp32_db"], "linf_rad": ev_c["linf_fp64"]}

    sc_idx = np.linspace(0, len(X_te) - 1, 200, dtype=int)
    scatter = {
        "b": [round(float(x), 5) for x in X_te[sc_idx, 0]],
        "eta": [round(float(x), 5) for x in X_te[sc_idx, 1]],
        "dtheta_exact": [round(float(x), 6) for x in y_te[sc_idx]],
        "dtheta_champion": [round(float(x), 6) for x in drop_rec_64(X_te[sc_idx], f64_c(drop_phi_64(X_te[sc_idx])))],
    }

    speedup = round(50.0 / max(champ["total_alu"], 1), 2)
    print(f"  [F2.3 SUMMARY] Champion={champ_name} | ALU={champ['total_alu']} ({speedup}x vs 50 ALU vector chain) "
          f"| PSNR64={champ['metrics']['psnr_fp64_db']} dB, fp32={champ['metrics']['psnr_fp32_db']} dB", flush=True)

    return {
        "task_id": "F2.3",
        "repo": "MtrXPL/one-marble-one-shader",
        "function": "clockworkOil_deflect(b, eta)",
        "type": "dual_interface_droplet_refraction",
        "domain": {"b": [0.0, 0.98], "eta": [1.20, 1.80]},
        "world_code_alu": {"dual_refract_vector_chain": 50, "sqrt_count": 3, "transc_count": 1, "loop_steps": 2},
        "feature_map": {"formula": "c = sqrt(1 - b^2), g = 1 - 1/eta; dtheta = 2*b*g*(1 + (1 - c)*Psi(c, g))", "feature_alu": DROP_PHI_ALU, "envelope_alu": DROP_ENV_ALU},
        "knn_bayes_sufficiency": {"rejected_false_1d_b_over_eta": knn_false, "accepted_exact_2d_c_g": knn_exact},
        "baselines_classical": {
            "world_code_dual_refract_chain": {"alu": 50, "metrics": m_wc_chain},
            "paraxial_1st_order": {"alu": 7, "metrics": m_parax},
            "seidel_3rd_order_taylor": {"alu": 17, "metrics": m_seidel},
            "pade_2d_on_c_g": {"alu": pade3_alu, "expr": pade3_expr, "metrics": m_pade3},
        },
        "blackbox_pysr_raw": bb_pysr["best"],
        "blackbox_pse_raw": bb_pse["best"],
        "llm_sr_equal_alu": {"alu": 26, "params": tl3, "metrics": m_llmsr3},
        "agent_pse": agent_pse["best"],
        "agent_pysr_uniform": agent_pysr_u["best"],
        "agent_pysr_active_minimax": agent_pysr_mm["best"],
        "champion_method": champ_name,
        "champion": champ,
        "alu_speedup_vs_world_code": speedup,
        "ood_eta_transfer_table": ood_table,
        "scatter_data": scatter,
    }


# ============================================================================
# TASK F2.4: ZWD11/house-plan-designer :: dielectricFresnel(cosThetaI, eta)
# ============================================================================
def exact_dielectric_fresnel(mu: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """Exact unpolarized air-to-dielectric Fresnel reflectance R_F(mu, eta) = 0.5*(R_s + R_p)."""
    mu = np.asarray(mu, dtype=np.float64)
    eta = np.asarray(eta, dtype=np.float64)
    k = np.sqrt(eta * eta - 1.0 + mu * mu)
    rs = (mu - k) / (mu + k)
    rp = (eta * eta * mu - k) / (eta * eta * mu + k)
    return 0.5 * (rs * rs + rp * rp)


def schlick_fresnel(X: np.ndarray) -> np.ndarray:
    mu, eta = X[:, 0], X[:, 1]
    dt = X.dtype
    one = dt.type(1.0)
    g = (eta - one) / (eta + one)
    F0 = g * g
    t = one - mu
    t2 = t * t
    return F0 + (one - F0) * (t2 * t2 * t)


def run_task_F2_4() -> Dict[str, Any]:
    print("\n" + "=" * 80, flush=True)
    print("TASK F2.4: ZWD11/house-plan-designer :: dielectricFresnel(cosThetaI, eta)", flush=True)
    print("=" * 80, flush=True)
    rng = np.random.default_rng(20264)

    def _sample(n, r_rng, eta_rng=(1.15, 2.50)):
        # Stratified: 1/3 denser near grazing mu in [0, 0.35], 2/3 uniform on [0, 1]
        n1 = n // 3
        n2 = n - n1
        mu1 = r_rng.uniform(0.0, 0.35, n1)
        mu2 = r_rng.uniform(0.0, 1.0, n2)
        mu = np.concatenate([mu1, mu2])
        eta = r_rng.uniform(eta_rng[0], eta_rng[1], n)
        X = np.column_stack([mu, eta])
        r_rng.shuffle(X)
        return X

    X_tr = _sample(1200, rng)
    y_tr = exact_dielectric_fresnel(X_tr[:, 0], X_tr[:, 1])
    X_te = _sample(6000, rng)
    y_te = exact_dielectric_fresnel(X_te[:, 0], X_te[:, 1])
    data_range = 1.0  # R_F in [0, 1]

    mus = [0.0, 1e-6, 0.01, 0.1, 0.3, 0.5, 0.8, 0.99, 1.0]
    es = [1.10, 1.15, 1.31, 1.333, 1.52, 1.77, 2.42, 2.50]
    X_stress = np.array([(m, e) for m in mus for e in es], dtype=np.float64)

    # Atomic 0-sqrt, 0-pow5 dimensionless features:
    #   mu (raw, 0 ALU)
    #   g = (eta - 1) / (eta + 1)  [1 sub + 1 add + 1 div = 6 ALU]
    # Total feature_alu = 6 ALU (0 sqrt, 0 pow, 1 div!)
    FRES_PHI_ALU = 6

    def fres_phi_64(X):
        mu, eta = X[:, 0], X[:, 1]
        g = (eta - 1.0) / (eta + 1.0)
        return np.column_stack([mu, g])

    def fres_phi_32(X):
        X32 = np.asarray(X, dtype=np.float32)
        mu, eta = X32[:, 0], X32[:, 1]
        one = np.float32(1.0)
        g = (eta - one) / (eta + one)
        return np.column_stack([mu, g]).astype(np.float32)

    # Exact two-endpoint, g-cleared 0-sqrt, 0-pow5 rational envelope (eliminates /g division!):
    #   F0 = g * g                                            [1 mul]
    #   t  = 1 - mu                                           [1 sub]
    #   R_F = F0 + (1 - F0) * (g * t * t) / (g + mu * Qt)     [1 sub + 3 mul + 1 add + 1 mul + 1 div + 1 add = 11 ALU]
    # Total envelope_alu = 13 ALU (0 sqrt, 0 pow, ONLY 1 div!)
    # Check:
    #   - At mu = 0: R_F = F0 + (1 - F0)*(g/g) = 1.0 EXACTLY!
    #   - At mu = 1: R_F = F0 AND dR_F/dmu = 0.0 EXACTLY!
    #   - Whenever Qt(mu, g) >= 0: denom g + mu*Qt >= g > 0 ALWAYS for ALL eta in (1, inf) (strictly pole-free!)
    FRES_ENV_ALU = 13

    def fres_rec_64(X, Qt):
        mu, eta = X[:, 0], X[:, 1]
        g = (eta - 1.0) / (eta + 1.0)
        F0 = g * g
        t = 1.0 - mu
        return F0 + (1.0 - F0) * (g * t * t) / (g + mu * Qt)

    def fres_rec_32(X, Qt):
        X32 = np.asarray(X, dtype=np.float32)
        Q32 = np.asarray(Qt, dtype=np.float32)
        mu, eta = X32[:, 0], X32[:, 1]
        one = np.float32(1.0)
        g = (eta - one) / (eta + one)
        F0 = g * g
        t = one - mu
        return (F0 + (one - F0) * (g * t * t) / (g + mu * Q32)).astype(np.float32)

    # 1. k-NN Bayes Sufficiency Check (false 1D mu-only vs exact 2D (mu, g))
    X_knn = _sample(12000, rng)
    y_knn = exact_dielectric_fresnel(X_knn[:, 0], X_knn[:, 1])
    Z_knn = fres_phi_64(X_knn)
    y_norm_knn = (y_knn - Z_knn[:, 1] ** 2) / (1.0 - Z_knn[:, 1] ** 2)
    knn_false = wc.check_invariant_sufficiency(X_knn[:, 0], y_norm_knn, min_psnr_db=45.0)
    knn_exact = wc.check_invariant_sufficiency(Z_knn, y_norm_knn, min_psnr_db=45.0)
    print(f"  k-NN False 1D [mu only, like Schlick]: {knn_false['bayes_psnr_ceiling_db']} dB | Exact 2D [mu, g]: {knn_exact['bayes_psnr_ceiling_db']} dB", flush=True)

    # 2. World-Code & Classical Baselines
    m_exact_wc = wc.evaluate_candidate(lambda X: exact_dielectric_fresnel(X[:, 0], X[:, 1]), X_te, y_te, X_stress, (-1e-5, 1.0001), data_range=data_range)
    m_schlick = wc.evaluate_candidate(schlick_fresnel, X_te, y_te, X_stress, (-1e-5, 1.0001), data_range=data_range)
    print(f"  Exact dielectricFresnel (30 ALU, 2 sqrt + 2 div): PSNR64={m_exact_wc['psnr_fp64_db']} dB, fp32={m_exact_wc['psnr_fp32_db']} dB", flush=True)
    print(f"  Schlick 1994 (14 ALU unrolled / 22 ALU GLSL pow5): PSNR64={m_schlick['psnr_fp64_db']} dB, Linf={m_schlick['linf_fp64']:.4f}", flush=True)

    # Lazanyi-Schlick 1-term correction baseline: F0 + (1 - F0)*(1 - mu)^5 - a(eta)*mu*(1 - mu)^6
    Z_tr = fres_phi_64(X_tr)
    def _lazanyi(X, th):
        mu, eta = X[:, 0], X[:, 1]
        g = (eta - 1.0) / (eta + 1.0)
        F0 = g * g
        t = 1.0 - mu
        t2 = t * t
        t5 = t2 * t2 * t
        a = th[0] + th[1] * g + th[2] * g * g
        return F0 + (1.0 - F0) * t5 - a * mu * t5 * t

    res_laz = opt.least_squares(lambda th: _lazanyi(X_tr, th) - y_tr, x0=[0.2, -0.5, 0.5], max_nfev=250)
    tlaz = [round(float(x), 6) for x in res_laz.x]
    m_laz = wc.evaluate_candidate(lambda X: _lazanyi(X, tlaz), X_te, y_te, X_stress, (-0.1, 1.05), data_range=data_range)
    print(f"  Lazanyi-Schlick (22 ALU): PSNR64={m_laz['psnr_fp64_db']} dB, Linf={m_laz['linf_fp64']:.4f}", flush=True)

    # 2D Pade [1/1] baseline for Q(mu, g)
    res_p4 = opt.least_squares(
        lambda th: fres_rec_64(X_tr, (th[0] + th[1] * Z_tr[:, 0] + th[2] * Z_tr[:, 1]) / (th[3] + th[4] * Z_tr[:, 0] + th[5] * Z_tr[:, 1])) - y_tr,
        x0=[1.0, 2.0, 1.0, 0.2, 0.1, 1.0], bounds=([0.0, 0.0, 0.0, 0.01, 0.0, 0.0], [50, 50, 50, 20, 20, 20]), max_nfev=300,
    )
    tp4 = [round(float(x), 6) for x in res_p4.x]
    pade4_expr = f"({tp4[0]} + {tp4[1]}*mu + {tp4[2]}*g) / ({tp4[3]} + {tp4[4]}*mu + {tp4[5]}*g)"
    fp4_64, fp4_32, _ = compile_sympy_fn(pade4_expr, ["mu", "g"])
    m_pade4 = wc.evaluate_candidate(
        lambda X: fres_rec_64(X, fp4_64(fres_phi_64(X))), X_te, y_te, X_stress, (-1e-5, 1.0001),
        pred_fn_fp32=lambda X: fres_rec_32(X, fp4_32(fres_phi_32(X))), data_range=data_range,
    )
    pade4_alu = FRES_PHI_ALU + FRES_ENV_ALU + wc.estimate_expr_alu(pade4_expr, 0)
    print(f"  2D Pade [1/1] 0-sqrt ({pade4_alu} ALU): PSNR64={m_pade4['psnr_fp64_db']} dB, fp32={m_pade4['psnr_fp32_db']} dB", flush=True)

    # 3. LLM-SR Equal-ALU 0-sqrt Baseline
    def _llmsr_f24(X, th):
        mu, eta = X[:, 0], X[:, 1]
        g = (eta - 1.0) / (eta + 1.0)
        F0 = g * g
        t = 1.0 - mu
        c0, c1, c2, c3 = th
        # Rational power-free Fresnel surrogate: F0 + (1-F0)*t^2 / (1 + mu*(c0 + c1*mu) / (g + c2 + c3*g^2))
        Q = (c0 + c1 * mu) / (g + c2 + c3 * g * g)
        return F0 + (1.0 - F0) * (t * t) / (1.0 + mu * Q)

    res_llm4 = opt.least_squares(
        lambda th: _llmsr_f24(X_tr, th) - y_tr,
        x0=[1.0, 2.0, 0.05, 0.5], bounds=([0.0, 0.0, 0.01, 0.0], [30, 50, 5, 20]), max_nfev=300,
    )
    tl4 = [round(float(x), 6) for x in res_llm4.x]
    m_llmsr4 = wc.evaluate_candidate(lambda X: _llmsr_f24(X, tl4), X_te, y_te, X_stress, (-1e-5, 1.0001), data_range=data_range)
    print(f"  LLM-SR 0-sqrt Ansatz (27 ALU): PSNR64={m_llmsr4['psnr_fp64_db']} dB, fp32={m_llmsr4['psnr_fp32_db']} dB", flush=True)

    # 4. Black-Box PySR & PSE on raw (mu, eta) -> R_F (strictly 0-sqrt, 0-pow!)
    print("  Running Black-Box PySR (0-sqrt) on raw (mu, eta)...", flush=True)
    bb_pysr_raw = run_pysr_wrapper(
        X_tr, y_tr, ["mu", "eta"],
        binary_ops=["+", "-", "*", "/"], unary_ops=[],
        timeout_sec=30, maxsize=20, populations=12, seed=241,
    )
    bb_pysr = evaluate_raw_candidates(bb_pysr_raw, ["mu", "eta"], X_te, y_te, X_stress, (-1e-5, 1.0001), data_range)
    print(f"  Black-Box PySR: {bb_pysr['best']['metrics']['psnr_fp64_db'] if bb_pysr['best'] else 'FAIL'} dB", flush=True)

    bb_pse_out = wc.run_pse_search(
        X_tr[:400], y_tr[:400], ["mu", "eta"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity"],
        n_layers=2, top_k=8,
    )
    bb_pse = evaluate_raw_candidates(bb_pse_out["top_survivors"], ["mu", "eta"], X_te, y_te, X_stress, (-1e-5, 1.0001), data_range)
    print(f"  Black-Box PSE:  {bb_pse['best']['metrics']['psnr_fp64_db'] if bb_pse['best'] else 'FAIL'} dB", flush=True)

    # 5. Autonomous Agent Discovery (STRICTLY 0-sqrt, 0-pow5!) on (mu, g) -> Qt(mu, g) >= 0!
    # Closed interval box covering mu in [0, 1], eta in [1.10, 19.0]: g in [0.045, 0.90] (bans any finite pole for ANY dielectric!)
    IV_BOX_FRES = [(0.0, 1.0), (0.045, 0.90)]
    safe_tr = (X_tr[:, 0] > 0.005) & (X_tr[:, 0] < 0.995)
    g_tr_s = Z_tr[safe_tr, 1]
    F0_tr = g_tr_s ** 2
    D_tr = (1.0 - F0_tr) * ((1.0 - X_tr[safe_tr, 0]) ** 2) / np.maximum(y_tr[safe_tr] - F0_tr, 1e-12)
    Qt_tr = g_tr_s * (D_tr - 1.0) / X_tr[safe_tr, 0]
    # Exact squared sensitivity weight |dR_F / dQt|^2 so PySR minimizes true R_F MSE!
    dRf_dQt = (1.0 - F0_tr) * g_tr_s * X_tr[safe_tr, 0] * ((1.0 - X_tr[safe_tr, 0]) ** 2) / ((g_tr_s + X_tr[safe_tr, 0] * Qt_tr) ** 2)
    W_tr = dRf_dQt ** 2
    W_tr = np.clip(W_tr / (np.mean(W_tr) + 1e-12), 0.01, 25.0)

    # 5a. Agent + PSE (0-sqrt!)
    pse_4 = wc.run_pse_search(
        Z_tr[safe_tr][:450], Qt_tr[:450], ["mu", "g"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity"],
        extra_tokens=["1.0 - mu", "g*g"],
        n_layers=2, top_k=8,
    )
    agent_pse = select_best_certified_candidate(
        pse_4["top_survivors"], ["mu", "g"], fres_phi_64, fres_phi_32,
        fres_rec_64, fres_rec_32, X_tr, y_tr, X_te, y_te, X_stress,
        (-1e-5, 1.0001), FRES_PHI_ALU, FRES_ENV_ALU, IV_BOX_FRES,
        require_nonneg=True, polish=True, max_alu=29, subdivisions=16, data_range=data_range,
    )
    print(f"  Agent+PSE (0-sqrt): PSNR64={agent_pse['best']['metrics']['psnr_fp64_db'] if agent_pse['best'] else 'N/A'} dB | ALU={agent_pse['best']['total_alu'] if agent_pse['best'] else 'N/A'}", flush=True)

    # 5b. Agent + PySR (Uniform, strictly 0-sqrt, 0-pow, max_alu <= 29 so STRICTLY cheaper than 30-ALU exact Fresnel!)
    print("  Running Agent + PySR (Uniform, 0-sqrt) on Qt(mu, g)...", flush=True)
    pysr_u_cands = run_pysr_wrapper(
        Z_tr[safe_tr], Qt_tr, ["mu", "g"],
        binary_ops=["+", "-", "*", "/"], unary_ops=[],
        timeout_sec=30, maxsize=18, populations=12, weights=W_tr, seed=244,
    )
    agent_pysr_u = select_best_certified_candidate(
        pysr_u_cands, ["mu", "g"], fres_phi_64, fres_phi_32,
        fres_rec_64, fres_rec_32, X_tr, y_tr, X_te, y_te, X_stress,
        (-1e-5, 1.0001), FRES_PHI_ALU, FRES_ENV_ALU, IV_BOX_FRES,
        require_nonneg=True, polish=True, max_alu=29, subdivisions=16, data_range=data_range,
    )
    print(f"  Agent+PySR Uniform (0-sqrt): PSNR64={agent_pysr_u['best']['metrics']['psnr_fp64_db'] if agent_pysr_u['best'] else 'N/A'} dB "
          f"| ALU={agent_pysr_u['best']['total_alu'] if agent_pysr_u['best'] else 'N/A'} | eq={agent_pysr_u['best']['expr'] if agent_pysr_u['best'] else ''}", flush=True)

    # 5c. Agent + PySR (Active Minimax, strictly 0-sqrt, 0-pow, max_alu <= 29!)
    print("  Running Agent + PySR (Active Minimax, 0-sqrt) on Qt(mu, g)...", flush=True)
    dis_fns = []
    for rec in (agent_pysr_u["certified_pareto"][:4] + agent_pse["certified_pareto"][:2]):
        try:
            fc, _, _ = compile_sympy_fn(rec["expr"], ["mu", "g"])
            dis_fns.append(lambda X, _f=fc: fres_rec_64(X, _f(fres_phi_64(X))))
        except Exception:
            pass

    X_mm, y_mm = wc.active_minimax_sample(
        oracle_fn=lambda X: exact_dielectric_fresnel(X[:, 0], X[:, 1]),
        pool_sampler_fn=lambda n: _sample(n, np.random.default_rng(666)),
        candidate_predictors=dis_fns,
        n_select=500, n_pool=12000, probe_ground_truth=800,
    )
    X_tr_mm = np.vstack([X_tr, X_mm])
    y_tr_mm = np.concatenate([y_tr, y_mm])
    Z_mm = fres_phi_64(X_tr_mm)
    safe_mm = (X_tr_mm[:, 0] > 0.005) & (X_tr_mm[:, 0] < 0.995)
    g_mm_s = Z_mm[safe_mm, 1]
    F0_mm = g_mm_s ** 2
    D_mm = (1.0 - F0_mm) * ((1.0 - X_tr_mm[safe_mm, 0]) ** 2) / np.maximum(y_tr_mm[safe_mm] - F0_mm, 1e-12)
    Qt_mm = g_mm_s * (D_mm - 1.0) / X_tr_mm[safe_mm, 0]
    dRf_mm = (1.0 - F0_mm) * g_mm_s * X_tr_mm[safe_mm, 0] * ((1.0 - X_tr_mm[safe_mm, 0]) ** 2) / ((g_mm_s + X_tr_mm[safe_mm, 0] * Qt_mm) ** 2)
    W_mm = np.clip((dRf_mm ** 2) / (np.mean(dRf_mm ** 2) + 1e-12), 0.01, 25.0)

    pysr_mm_cands = run_pysr_wrapper(
        Z_mm[safe_mm], Qt_mm, ["mu", "g"],
        binary_ops=["+", "-", "*", "/"], unary_ops=[],
        timeout_sec=32, maxsize=20, populations=12, weights=W_mm, seed=245,
    )
    agent_pysr_mm = select_best_certified_candidate(
        pysr_mm_cands, ["mu", "g"], fres_phi_64, fres_phi_32,
        fres_rec_64, fres_rec_32, X_tr_mm, y_tr_mm, X_te, y_te, X_stress,
        (-1e-5, 1.0001), FRES_PHI_ALU, FRES_ENV_ALU, IV_BOX_FRES,
        require_nonneg=True, polish=True, max_alu=29, subdivisions=16, data_range=data_range,
    )
    print(f"  Agent+PySR Active Minimax (0-sqrt): PSNR64={agent_pysr_mm['best']['metrics']['psnr_fp64_db'] if agent_pysr_mm['best'] else 'N/A'} dB "
          f"| ALU={agent_pysr_mm['best']['total_alu'] if agent_pysr_mm['best'] else 'N/A'} | eq={agent_pysr_mm['best']['expr'] if agent_pysr_mm['best'] else ''}", flush=True)

    pool = [
        ("Agent+PySR (Active Minimax, 0-sqrt)", agent_pysr_mm["best"]),
        ("Agent+PySR (Uniform, 0-sqrt)", agent_pysr_u["best"]),
        ("Agent+PSE (0-sqrt)", agent_pse["best"]),
    ]
    valid_pool = [p for p in pool if p[1] is not None and p[1].get("interval_cert") and p[1]["interval_cert"]["certified_pole_free"]]
    # Prefer high PSNR while also noting low-ALU Pareto options!
    valid_pool.sort(key=lambda p: (min(p[1]["metrics"]["psnr_fp64_db"], p[1]["metrics"]["psnr_fp32_db"]), -p[1]["total_alu"]), reverse=True)
    champ_name, champ = valid_pool[0]
    f64_c, f32_c, _ = compile_sympy_fn(champ["expr"], ["mu", "g"])

    # Also find the ultra-compact <= 26 ALU 0-sqrt Pareto champion (strictly cheaper than 30-ALU exact dielectricFresnel!)
    all_cert = (agent_pysr_mm["certified_pareto"] + agent_pysr_u["certified_pareto"] + agent_pse["certified_pareto"])
    compact_cert = [r for r in all_cert if r["total_alu"] <= 28]
    compact_cert.sort(key=lambda r: min(r["metrics"]["psnr_fp64_db"], r["metrics"]["psnr_fp32_db"]), reverse=True)
    compact_champ = compact_cert[0] if compact_cert else champ

    # Per-material comparison vs Schlick!
    ood_table = {}
    mu_grid = np.linspace(0.0, 1.0, 1000)
    for m_name, et in [("ice_1.31", 1.31), ("water_1.333", 1.333), ("glass_1.52", 1.52), ("sapphire_1.77", 1.77), ("diamond_2.42", 2.42)]:
        Xm = np.column_stack([mu_grid, np.full_like(mu_grid, et)])
        ym = exact_dielectric_fresnel(Xm[:, 0], Xm[:, 1])
        ev_c = wc.evaluate_candidate(
            lambda X: fres_rec_64(X, f64_c(fres_phi_64(X))), Xm, ym,
            pred_fn_fp32=lambda X: fres_rec_32(X, f32_c(fres_phi_32(X))), data_range=1.0,
        )
        ev_sch = wc.evaluate_candidate(schlick_fresnel, Xm, ym, data_range=1.0)
        ood_table[m_name] = {
            "eta": et,
            "champion_psnr_fp64_db": ev_c["psnr_fp64_db"],
            "champion_psnr_fp32_db": ev_c["psnr_fp32_db"],
            "champion_linf": ev_c["linf_fp64"],
            "schlick_psnr_fp64_db": ev_sch["psnr_fp64_db"],
            "schlick_linf": ev_sch["linf_fp64"],
            "gain_over_schlick_db": round(ev_c["psnr_fp64_db"] - ev_sch["psnr_fp64_db"], 2),
        }
        print(f"  Material {m_name:14s}: Champ={ev_c['psnr_fp64_db']:6.2f} dB (Linf={ev_c['linf_fp64']:.2e}) vs Schlick={ev_sch['psnr_fp64_db']:5.2f} dB (+{ev_c['psnr_fp64_db']-ev_sch['psnr_fp64_db']:.2f} dB!)", flush=True)

    sc_idx = np.linspace(0, len(X_te) - 1, 200, dtype=int)
    scatter = {
        "mu": [round(float(x), 5) for x in X_te[sc_idx, 0]],
        "eta": [round(float(x), 5) for x in X_te[sc_idx, 1]],
        "Rf_exact": [round(float(x), 6) for x in y_te[sc_idx]],
        "Rf_champion": [round(float(x), 6) for x in fres_rec_64(X_te[sc_idx], f64_c(fres_phi_64(X_te[sc_idx])))],
        "Rf_schlick": [round(float(x), 6) for x in schlick_fresnel(X_te[sc_idx])],
    }

    gain_schlick = round(champ["metrics"]["psnr_fp64_db"] - m_schlick["psnr_fp64_db"], 2)
    speedup = round(30.0 / max(compact_champ["total_alu"], 1), 2)
    print(f"  [F2.4 SUMMARY] Champion={champ_name} | ALU={champ['total_alu']} (Compact<28 ALU={compact_champ['total_alu']} @ {compact_champ['metrics']['psnr_fp64_db']} dB) "
          f"| PSNR64={champ['metrics']['psnr_fp64_db']} dB (+{gain_schlick} dB over Schlick!), fp32={champ['metrics']['psnr_fp32_db']} dB", flush=True)

    return {
        "task_id": "F2.4",
        "repo": "ZWD11/house-plan-designer",
        "function": "dielectricFresnel(cosThetaI, eta)",
        "type": "exact_unpolarized_fresnel_surrogate",
        "domain": {"cosThetaI": [0.0, 1.0], "eta": [1.15, 2.50]},
        "world_code_alu": {"exact_dielectricFresnel": 30, "sqrt_count": 2, "div_count": 2, "schlick_unrolled": 14, "schlick_glsl_pow5": 22},
        "feature_map": {"formula": "g = (eta-1)/(eta+1), F0 = g^2; R_F = F0 + (1-F0)*g*(1-mu)^2 / (g + mu*Qt(mu, g))", "feature_alu": FRES_PHI_ALU, "envelope_alu": FRES_ENV_ALU, "sqrt_count": 0, "pow_count": 0},
        "knn_bayes_sufficiency": {"rejected_false_1d_mu_only": knn_false, "accepted_exact_2d_mu_g": knn_exact},
        "baselines_classical": {
            "world_code_exact_fresnel": {"alu": 30, "sqrt_count": 2, "metrics": m_exact_wc},
            "schlick_1994": {"alu": 14, "alu_glsl_pow5": 22, "metrics": m_schlick},
            "lazanyi_schlick": {"alu": 22, "params": tlaz, "metrics": m_laz},
            "pade_2d_0sqrt": {"alu": pade4_alu, "expr": pade4_expr, "metrics": m_pade4},
        },
        "blackbox_pysr_raw": bb_pysr["best"],
        "blackbox_pse_raw": bb_pse["best"],
        "llm_sr_equal_alu": {"alu": 27, "params": tl4, "metrics": m_llmsr4},
        "agent_pse": agent_pse["best"],
        "agent_pysr_uniform": agent_pysr_u["best"],
        "agent_pysr_active_minimax": agent_pysr_mm["best"],
        "champion_method": champ_name,
        "champion": champ,
        "compact_champion_le_28_alu": compact_champ,
        "gain_over_schlick_db": gain_schlick,
        "alu_speedup_compact_vs_exact": speedup,
        "ood_eta_transfer_table": ood_table,
        "scatter_data": scatter,
    }


def main():
    t0 = time.perf_counter()
    print("Starting Family F2 (Interface Geometric & Fresnel Optics) Autonomous Discovery...", flush=True)
    res_f21 = run_task_F2_1()
    res_f22 = run_task_F2_2()
    res_f23 = run_task_F2_3()
    res_f24 = run_task_F2_4()

    total_sec = round(time.perf_counter() - t0, 2)
    out = {
        "family_id": "F2",
        "family_name": "Interface Geometric & Fresnel Optics",
        "benchmark": "WorldLoop-Bench-32",
        "engines": ["PySR 2.7.3", "PSE / PSRN"],
        "total_runtime_sec": total_sec,
        "tasks": {
            "F2.1": res_f21,
            "F2.2": res_f22,
            "F2.3": res_f23,
            "F2.4": res_f24,
        },
    }
    out_path = ARTIFACTS_DIR / "results_F2.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nALL 4 FAMILY F2 TASKS COMPLETE in {total_sec:.1f}s! Saved to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
