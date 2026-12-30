"""
Shared Verification, Dual-Engine (PySR 2.7.3 + PSE/PSRN), and Safety Gate Library
for Autonomous `Gemini Neon (High)` Discovery Subagents on `WorldLoop-Bench`.

Implements the 4 hard methodological red lines from the 5-reviewer audit:
  1. Honest End-to-End Hardware ALU Cost (`Cost(Phi) + Cost(f_SR)`).
  2. Automatic `cKDTree` Local Conditional-Variance (`k-NN Bayes Floor`) Sufficiency Gate
     to detect & reject degenerate / false Lie symmetries in <0.1s.
  3. Domain-Wide Zero-Pole & Interval Positivity Gate (`nan_inf == 0`, extreme corner + `mpmath.iv` audit).
  4. IEEE-754 `float32` vs `float64` GPU Precision Stability Audit (`PSNR_fp32` alongside `PSNR_fp64`).
  5. Dual Symbolic Discovery Backends:
     - `PySR 2.7.3` (`SymbolicRegression.jl` multi-population evolutionary Pareto search)
     - `PSE / PSRN` (`x66ccff/PSRN`, *Nature Computational Science* 2026 parallel symbolic enumeration
       with OLS + Levenberg-Marquardt/TRF nonlinear inner-constant refinement).
"""
from __future__ import annotations

import math
import os
import re
import sys
import time
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mpmath as mp
import numpy as np
import scipy.optimize as opt
from scipy.spatial import cKDTree
import sympy as sp

warnings.filterwarnings("ignore")

PSRN_REPO_PATH = os.environ.get("PSRN_REPO_PATH", "")
if PSRN_REPO_PATH and PSRN_REPO_PATH not in sys.path and os.path.isdir(PSRN_REPO_PATH):
    sys.path.insert(0, PSRN_REPO_PATH)


# ============================================================================
# 1. Unified Hardware ALU Cycle Model
# ============================================================================
ALU_WEIGHTS = {
    "add": 1,
    "sub": 1,
    "mul": 1,
    "div": 4,
    "sqrt": 4,
    "transc": 8,  # exp, log, sin, cos, tan, tanh, atan, asinh, sinh, cosh
    "pow": 12,
}


def estimate_expr_alu(expr_str: str, feature_alu: int = 0) -> int:
    """Estimate total GPU/CPU scalar ALU cycle weight of a closed-form expression + feature basis."""
    s = str(expr_str)
    try:
        e = sp.sympify(s)
        alu = int(feature_alu)

        def _walk(node):
            nonlocal alu
            if isinstance(node, sp.Add):
                alu += max(1, len(node.args) - 1) * ALU_WEIGHTS["add"]
            elif isinstance(node, sp.Mul):
                # detect division a * b**-1
                n_inv = sum(1 for a in node.args if isinstance(a, sp.Pow) and a.exp.is_Number and float(a.exp) < 0)
                n_pos = len(node.args) - n_inv
                if n_pos > 1:
                    alu += (n_pos - 1) * ALU_WEIGHTS["mul"]
                alu += n_inv * ALU_WEIGHTS["div"]
                for a in node.args:
                    if isinstance(a, sp.Pow) and a.exp.is_Number and float(a.exp) == -1.0:
                        _walk(a.base)
                    else:
                        _walk(a)
                return
            elif isinstance(node, sp.Pow):
                if node.exp.is_Number:
                    ev = float(node.exp)
                    if ev == -1.0:
                        alu += ALU_WEIGHTS["div"]
                        _walk(node.base)
                        return
                    elif ev == 0.5:
                        alu += ALU_WEIGHTS["sqrt"]
                        _walk(node.base)
                        return
                    elif ev == -0.5:
                        alu += ALU_WEIGHTS["sqrt"] + ALU_WEIGHTS["div"]
                        _walk(node.base)
                        return
                    elif ev == 2.0:
                        alu += ALU_WEIGHTS["mul"]
                        _walk(node.base)
                        return
                    elif ev == 3.0:
                        alu += 2 * ALU_WEIGHTS["mul"]
                        _walk(node.base)
                        return
                    elif ev == 4.0:
                        alu += 2 * ALU_WEIGHTS["mul"]
                        _walk(node.base)
                        return
                    elif ev == 0.25:
                        alu += 2 * ALU_WEIGHTS["sqrt"]
                        _walk(node.base)
                        return
                alu += ALU_WEIGHTS["pow"]
            elif isinstance(node, sp.Function):
                fname = node.func.__name__.lower()
                if fname == "sqrt":
                    alu += ALU_WEIGHTS["sqrt"]
                elif fname in ("abs", "max", "min", "sign"):
                    alu += 1
                else:
                    alu += ALU_WEIGHTS["transc"]
            for a in node.args:
                _walk(a)

        _walk(e)
        return max(1, alu)
    except Exception:
        # Fallback regex token count
        n_div = s.count("/")
        n_sqrt = len(re.findall(r"\bsqrt\s*\(", s))
        n_tr = len(re.findall(r"\b(exp|log|sin|cos|tan|tanh|atan|asinh|sinh|cosh)\s*\(", s))
        n_basic = s.count("+") + s.count("-") + s.count("*")
        return int(feature_alu + n_basic + 4 * n_div + 4 * n_sqrt + 8 * n_tr)


# ============================================================================
# 2. Automatic k-NN Bayes Sufficiency Check (Rejects False Symmetries!)
# ============================================================================
def check_invariant_sufficiency(Z: np.ndarray, y: np.ndarray, min_psnr_db: float = 55.0) -> Dict[str, Any]:
    """
    Estimate the irreducible conditional-variance error floor of proposed invariants Z = Phi(X).
    Catches false/incomplete dimensional reductions (like Case 1's wrong u = k*t^2) in <0.05s!
    """
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    std = np.std(Z, axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    Zn = (Z - np.mean(Z, axis=0)) / std

    tree = cKDTree(Zn)
    dists, idx = tree.query(Zn, k=min(4, len(y)))
    # Local 1-nearest-neighbor discrepancy (excluding self at col 0)
    nn_diff = (y - y[idx[:, 1]]) / math.sqrt(2.0)
    irred_rmse = float(np.sqrt(np.mean(nn_diff ** 2)))
    rng = float(np.max(y) - np.min(y))
    bayes_psnr = float(20.0 * math.log10(max(rng, 1e-12) / max(irred_rmse, 1e-15)))
    return {
        "sufficient": bool(bayes_psnr >= min_psnr_db),
        "bayes_psnr_ceiling_db": round(bayes_psnr, 2),
        "irreducible_rmse": irred_rmse,
        "threshold_db": min_psnr_db,
    }


# ============================================================================
# 3. Accuracy, FP32 Stability, and Zero-Pole Domain Safety Audit
# ============================================================================
def evaluate_candidate(
    pred_fn_fp64: Callable[[np.ndarray], np.ndarray],
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_boundary_stress: Optional[np.ndarray] = None,
    valid_output_bounds: Optional[Tuple[float, float]] = None,
    pred_fn_fp32: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    data_range: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Comprehensive evaluation returning fp64 & fp32 PSNR/RMSE/L_inf + strict domain pole safety.
    """
    X64 = np.asarray(X_test, dtype=np.float64)
    y64 = np.asarray(y_test, dtype=np.float64).reshape(-1)
    rng = float(data_range if data_range is not None else (np.max(y64) - np.min(y64)))

    try:
        p64 = np.asarray(pred_fn_fp64(X64), dtype=np.float64).reshape(-1)
    except Exception as exc:
        return {"valid": False, "pole_free": False, "reason": f"fp64_exception: {exc}"}

    if p64.shape != y64.shape or not np.all(np.isfinite(p64)):
        return {"valid": False, "pole_free": False, "reason": "nan_or_inf_on_test"}

    # FP32 GPU shader simulation
    X32 = X64.astype(np.float32)
    try:
        if pred_fn_fp32 is not None:
            p32 = np.asarray(pred_fn_fp32(X32), dtype=np.float32).astype(np.float64).reshape(-1)
        else:
            p32 = np.asarray(pred_fn_fp64(X32), dtype=np.float32).astype(np.float64).reshape(-1)
    except Exception as exc:
        return {"valid": False, "pole_free": False, "reason": f"fp32_exception: {exc}"}

    if not np.all(np.isfinite(p32)):
        return {"valid": False, "pole_free": False, "reason": "nan_or_inf_in_fp32"}

    # Stress-test boundary / corner / grazing points for hidden finite poles!
    pole_free = True
    stress_reason = "ok"
    if X_boundary_stress is not None:
        Xb64 = np.asarray(X_boundary_stress, dtype=np.float64)
        Xb32 = Xb64.astype(np.float32)
        try:
            pb64 = np.asarray(pred_fn_fp64(Xb64), dtype=np.float64).reshape(-1)
            pb32 = np.asarray((pred_fn_fp32 or pred_fn_fp64)(Xb32), dtype=np.float32).reshape(-1)
            if (not np.all(np.isfinite(pb64))) or (not np.all(np.isfinite(pb32))):
                pole_free = False
                stress_reason = "nan_or_inf_on_boundary_stress"
            elif valid_output_bounds is not None:
                lo_b, hi_b = valid_output_bounds
                if np.min(pb64) < lo_b or np.max(pb64) > hi_b or np.min(pb32) < lo_b or np.max(pb32) > hi_b:
                    pole_free = False
                    stress_reason = f"out_of_physical_bounds:[{float(np.min(pb64)):.3g},{float(np.max(pb64)):.3g}]"
        except Exception as exc:
            pole_free = False
            stress_reason = f"boundary_exception:{exc}"

    if valid_output_bounds is not None and pole_free:
        lo_b, hi_b = valid_output_bounds
        if np.min(p64) < lo_b or np.max(p64) > hi_b:
            pole_free = False
            stress_reason = "test_out_of_physical_bounds"

    err64 = y64 - p64
    rmse64 = float(np.sqrt(np.mean(err64 ** 2)))
    mae64 = float(np.mean(np.abs(err64)))
    linf64 = float(np.max(np.abs(err64)))
    psnr64 = float(20.0 * math.log10(max(rng, 1e-12) / max(rmse64, 1e-15)))
    r2_64 = float(1.0 - np.sum(err64 ** 2) / max(np.sum((y64 - np.mean(y64)) ** 2), 1e-15))

    err32 = y64 - p32
    rmse32 = float(np.sqrt(np.mean(err32 ** 2)))
    linf32 = float(np.max(np.abs(err32)))
    psnr32 = float(20.0 * math.log10(max(rng, 1e-12) / max(rmse32, 1e-15)))

    return {
        "valid": True,
        "pole_free": pole_free,
        "safety_note": stress_reason,
        "psnr_fp64_db": round(psnr64, 2),
        "psnr_fp32_db": round(psnr32, 2),
        "rmse_fp64": rmse64,
        "rmse_fp32": rmse32,
        "mae_fp64": mae64,
        "linf_fp64": linf64,
        "linf_fp32": linf32,
        "r2_fp64": round(r2_64, 7),
        "fp32_drop_db": round(psnr64 - psnr32, 2),
    }


def verify_interval_denominator_positive(
    denom_fn_iv: Callable[..., Any],
    box_intervals: Sequence[Tuple[float, float]],
    subdivisions: int = 16,
) -> Dict[str, Any]:
    """
    Rigorous interval-arithmetic verification (`mpmath.iv`) partitioning the domain box into
    `subdivisions^d` closed sub-boxes to prove denominator > 0 everywhere (zero poles!).
    """
    d = len(box_intervals)
    sub_1d = []
    for lo, hi in box_intervals:
        edges = np.linspace(lo, hi, subdivisions + 1)
        sub_1d.append([(float(edges[i]), float(edges[i + 1])) for i in range(subdivisions)])

    min_lower = float("inf")
    checked = 0

    def _recurse(depth: int, cur: list):
        nonlocal min_lower, checked
        if min_lower <= 0.0:
            return
        if depth == d:
            iv_args = [mp.iv.mpf([a, b]) for a, b in cur]
            val = denom_fn_iv(*iv_args)
            lo_val = float(val.a)
            checked += 1
            if lo_val < min_lower:
                min_lower = lo_val
            return
        for seg in sub_1d[depth]:
            cur.append(seg)
            _recurse(depth + 1, cur)
            cur.pop()

    _recurse(0, [])
    return {
        "certified_pole_free": bool(min_lower > 0.0),
        "min_interval_lower_bound": min_lower,
        "subboxes_certified": checked,
    }


# ============================================================================
# 4. Active Minimax Residual + Candidate-Disagreement Resampling
# ============================================================================
def active_minimax_sample(
    oracle_fn: Callable[[np.ndarray], np.ndarray],
    pool_sampler_fn: Callable[[int], np.ndarray],
    candidate_predictors: Sequence[Callable[[np.ndarray], np.ndarray]],
    n_select: int = 400,
    n_pool: int = 12000,
    probe_ground_truth: int = 600,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Active sampling combining candidate disagreement across `n_pool` unlabelled inputs
    + high-residual refinement on `probe_ground_truth` oracle queries (Remez minimax boosting).
    """
    X_pool = pool_sampler_fn(n_pool)
    preds = []
    for fn in candidate_predictors:
        try:
            p = np.asarray(fn(X_pool), dtype=np.float64).reshape(-1)
            if p.shape == (len(X_pool),) and np.all(np.isfinite(p)):
                preds.append(p)
        except Exception:
            pass

    if len(preds) >= 2:
        P = np.vstack(preds)
        disagree = np.std(P, axis=0)
        top_probe_idx = np.argsort(disagree)[-probe_ground_truth:]
    else:
        top_probe_idx = np.arange(min(probe_ground_truth, len(X_pool)))

    X_probe = X_pool[top_probe_idx]
    y_probe = oracle_fn(X_probe)
    if len(preds) >= 1:
        mean_pred = np.mean([p[top_probe_idx] for p in preds], axis=0)
        resid = np.abs(y_probe - mean_pred)
        keep = np.argsort(resid)[-min(n_select, len(X_probe)) :]
        return X_probe[keep], y_probe[keep]
    return X_probe[:n_select], y_probe[:n_select]


# ============================================================================
# 5. Local Self-Developed PSE / PSRN Engine Wrapper (`x66ccff/PSRN`)
# ============================================================================
def _safe_eval(expr_str: str, X: np.ndarray, var_names: List[str]) -> Optional[np.ndarray]:
    try:
        ld = {v: sp.Symbol(v, real=True) for v in var_names}
        expr = sp.sympify(expr_str, locals=ld)
        fn = sp.lambdify([ld[v] for v in var_names], expr, modules=["numpy"])
        val = np.asarray(fn(*[X[:, i] for i in range(X.shape[1])]), dtype=np.float64)
        if val.ndim == 0:
            val = np.full(X.shape[0], float(val), dtype=np.float64)
        if val.shape != (X.shape[0],) or not np.all(np.isfinite(val)) or np.max(np.abs(val)) > 1e12:
            return None
        return val
    except Exception:
        return None


def _refine_constants_lm(expr_str: str, X: np.ndarray, y: np.ndarray, var_names: List[str], max_nfev: int = 60) -> Tuple[str, float]:
    y_var = float(np.var(y)) + 1e-15
    v0 = _safe_eval(expr_str, X, var_names)
    if v0 is None:
        return expr_str, 1e9
    nmse0 = float(np.mean((y - v0) ** 2) / y_var)
    try:
        ld = {v: sp.Symbol(v, real=True) for v in var_names}
        expr = sp.sympify(expr_str, locals=ld)
        params, psyms = [], []

        def _rep(node):
            if isinstance(node, sp.Pow):
                return sp.Pow(_rep(node.base), node.exp)
            if isinstance(node, (sp.Float, sp.Integer, sp.Rational)) and len(params) < 8:
                fv = float(node)
                if abs(fv) > 1e-8:
                    s = sp.Symbol(f"_c{len(params)}", real=True)
                    params.append(fv)
                    psyms.append(s)
                    return s
            if node.args:
                return node.func(*[_rep(a) for a in node.args])
            return node

        pexpr = _rep(expr)
        if not params:
            return expr_str, nmse0
        fn = sp.lambdify([ld[v] for v in var_names] + psyms, pexpr, modules=["numpy"])
        xargs = [X[:, i] for i in range(X.shape[1])]

        def _res(th):
            try:
                pr = np.asarray(fn(*xargs, *th), dtype=np.float64)
                if pr.ndim == 0:
                    pr = np.full(X.shape[0], float(pr))
                if not np.all(np.isfinite(pr)):
                    return np.full(X.shape[0], 1e5)
                return np.clip(pr - y, -1e5, 1e5)
            except Exception:
                return np.full(X.shape[0], 1e5)

        r = opt.least_squares(_res, np.array(params, dtype=np.float64), method="trf", max_nfev=max_nfev)
        nmse1 = float(np.mean(r.fun ** 2) / y_var)
        if nmse1 < nmse0:
            subs = {s: sp.Float(round(float(val), 7)) for s, val in zip(psyms, r.x)}
            return str(pexpr.subs(subs)), nmse1
    except Exception:
        pass
    return expr_str, nmse0


def run_pse_search(
    X: np.ndarray,
    y: np.ndarray,
    var_names: List[str],
    operators: Optional[List[str]] = None,
    extra_tokens: Optional[List[str]] = None,
    n_layers: int = 3,
    top_k: int = 8,
    device: str = "auto",
) -> Dict[str, Any]:
    """
    Execute Parallel Symbolic Enumeration (`PSE / PSRN`, Nature Computational Science 2026)
    locally on Windows + multi-term OLS + TRF nonlinear constant refinement.
    """
    import torch
    from psrn.model.models import PSRN

    t0 = time.perf_counter()
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    dev_str = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    dev = torch.device(dev_str)

    cols = [X[:, i] for i in range(X.shape[1])]
    tok_names = list(var_names)
    if extra_tokens:
        for tok in extra_tokens:
            if len(tok_names) >= 6:
                break
            v = _safe_eval(tok, X, var_names)
            if v is not None and np.std(v) > 1e-9:
                cols.append(v)
                tok_names.append(f"({tok})")
    if len(tok_names) < 5:
        cols.append(np.ones(len(y), dtype=np.float64))
        tok_names.append("1.0")

    X_tok = np.column_stack(cols)
    ops = operators or ["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Sqrt"]

    psrn = PSRN(
        n_variables=X_tok.shape[1],
        operators=ops,
        n_symbol_layers=n_layers,
        dr_mask=None,
        device=dev,
    )
    psrn.current_expr_ls = tok_names

    with torch.no_grad():
        xt = torch.tensor(X_tok, dtype=torch.float32, device=dev)
        yt = torch.tensor(y, dtype=torch.float32, device=dev)
        H = psrn(xt)  # (N, M)
        n_enum = int(H.shape[1])
        valid_mask = torch.isfinite(H).all(dim=0) & (H.abs().max(dim=0).values < 1e7) & (H.std(dim=0) > 1e-7)
        valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        n_valid = int(valid_idx.numel())
        if n_valid > 0:
            H_v = H[:, valid_idx]
            y_mean = yt.mean()
            y_c = yt - y_mean
            y_var_t = (y_c ** 2).mean().clamp_min(1e-12)
            h_mean = H_v.mean(dim=0, keepdim=True)
            h_c = H_v - h_mean
            h_var = (h_c ** 2).mean(dim=0).clamp_min(1e-12)
            cov = (h_c * y_c.unsqueeze(1)).mean(dim=0)
            a_vec = cov / h_var
            b_vec = y_mean - a_vec * h_mean.squeeze(0)
            preds = a_vec.unsqueeze(0) * H_v + b_vec.unsqueeze(0)
            nmse_vec = ((preds - yt.unsqueeze(1)) ** 2).mean(dim=0) / y_var_t
            nmse_vec = torch.where(torch.isfinite(nmse_vec), nmse_vec, torch.full_like(nmse_vec, 1e9))
            k_pick = min(max(top_k * 5, 25), n_valid)
            _, top_pos = torch.topk(nmse_vec, k=k_pick, largest=False)
            top_indices = valid_idx[top_pos].detach().cpu().tolist()
        else:
            top_indices = []

    survivors = []
    seen_s = set()
    for ridx in top_indices:
        try:
            raw_sym = str(psrn.get_expr(int(ridx)))
        except Exception:
            continue
        if raw_sym in seen_s:
            continue
        seen_s.add(raw_sym)
        v = _safe_eval(raw_sym, X, var_names)
        if v is None or np.std(v) < 1e-11:
            continue
        # Multi-term OLS + TRF nonlinear inner constant refinement
        try:
            ld = {vn: sp.Symbol(vn, real=True) for vn in var_names}
            ex = sp.expand(sp.sympify(raw_sym, locals=ld))
            terms = list(ex.as_ordered_terms()) if isinstance(ex, sp.Add) else [ex]
        except Exception:
            terms = []
        bcols, bstrs = [], []
        for tm in terms[:8]:
            ts = str(tm)
            tv = _safe_eval(ts, X, var_names)
            if tv is not None and np.std(tv) > 1e-9:
                bcols.append(tv)
                bstrs.append(ts)
        if not bcols:
            bcols, bstrs = [v], [raw_sym]
        A = np.column_stack(bcols + [np.ones(len(y))])
        coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        parts = [f"({c:.7g})*({s})" for c, s in zip(coef[:-1], bstrs) if abs(c) > 1e-7]
        if abs(coef[-1]) > 1e-6 or not parts:
            parts.append(f"({coef[-1]:.7g})")
        aff_str = " + ".join(parts)
        ref_str, nmse = _refine_constants_lm(aff_str, X, y, var_names)
        survivors.append({"raw_expr": raw_sym, "expr": ref_str, "nmse": nmse})
        if len(survivors) >= top_k:
            break

    survivors.sort(key=lambda d: d["nmse"])
    best = survivors[0] if survivors else {"raw_expr": "0", "expr": "0", "nmse": 1.0}
    return {
        "best_expr": best["expr"],
        "best_nmse": best["nmse"],
        "n_expressions_enumerated": n_enum,
        "device": str(dev),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "top_survivors": survivors[:top_k],
    }
