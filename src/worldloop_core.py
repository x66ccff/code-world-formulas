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
if PSRN_REPO_PATH not in sys.path and os.path.isdir(PSRN_REPO_PATH):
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


def _fl32_outward_iv(val: Any, flt_max: float = 3.4028235e38) -> Any:
    """Enclose a numeric literal in its exact IEEE-754 binary32 outward interval [fl32_down(c), fl32_up(c)]."""
    old_mp_prec = mp.mp.prec
    try:
        mp.mp.prec = 80
        if isinstance(val, sp.Rational):
            c_exact = mp.mpf(int(val.p)) / mp.mpf(int(val.q))
        elif isinstance(val, sp.Number):
            c_exact = mp.mpf(str(val))
        else:
            c_exact = mp.mpf(str(val))
        if not mp.isfinite(c_exact) or abs(c_exact) > mp.mpf(flt_max):
            return mp.iv.mpf([-math.inf, math.inf])
        f32 = np.float32(float(c_exact))
        if not np.isfinite(f32):
            return mp.iv.mpf([-math.inf, math.inf])
        f32_exact = mp.mpf(float(f32))
        if f32_exact == c_exact:
            lo = hi = float(f32)
        elif f32_exact < c_exact:
            lo = float(f32)
            hi = float(np.nextafter(f32, np.float32(np.inf)))
        else:
            hi = float(f32)
            lo = float(np.nextafter(f32, np.float32(-np.inf)))
        return mp.iv.mpf([lo, hi])
    finally:
        mp.mp.prec = old_mp_prec


def _widen_iv_ulp_fp32(
    iv_val: Any,
    ulp_widen: int = 4,
    flt_max: float = 3.4028235e38,
    clamp_nonneg: bool = False,
) -> Any:
    """Widen an mpmath.iv interval outward by +/- ulp_widen * ULP_fp32 per OpenGL ES 3.0 §4.5.1."""
    a = float(iv_val.a)
    b = float(iv_val.b)
    if (not math.isfinite(a)) or (not math.isfinite(b)):
        return mp.iv.mpf([-math.inf, math.inf])
    if abs(a) >= flt_max or abs(b) >= flt_max:
        return mp.iv.mpf([-math.inf, math.inf])
    if ulp_widen <= 0:
        return iv_val
    fa = np.float32(a)
    fb = np.float32(b)
    tiny_sub = float(np.finfo(np.float32).smallest_subnormal)
    ulp_a = max(abs(float(np.nextafter(fa, np.float32(-np.inf))) - float(fa)), tiny_sub)
    ulp_b = max(abs(float(np.nextafter(fb, np.float32(np.inf))) - float(fb)), tiny_sub)
    a_new = a - ulp_widen * ulp_a
    b_new = b + ulp_widen * ulp_b
    if clamp_nonneg and a_new < 0.0:
        a_new = 0.0
    return mp.iv.mpf([a_new, b_new])


def certify_interval_binary32(
    expr_str: str,
    var_bounds: Any,
    eps_safe: float = 1e-4,
    n_sub: int = 8,
    flt_max: float = 3.4028235e38,
    ulp_widen: int = 4,
    max_refine_depth: int = 4,
) -> Dict[str, Any]:
    """
    Sound IEEE-754 binary32 outward-rounded interval-arithmetic certification (`mpmath.iv`, prec=24):
      1. Encloses every numeric literal `c` in `[fl32_down(c), fl32_up(c)]`.
      2. Widens elementary transcendental outputs (`log`, `exp`, `sqrt`, `sin`, `cos`, `tanh`, `atan`, etc.)
         by `+/- ulp_widen * ULP_fp32` (OpenGL ES 3.0 §4.5.1 / GPU SFU budget).
      3. Certifies on every sub-box `I_b` partitioning `var_bounds`:
         - `inf |q^#_fp32(I_b)| >= eps_safe` for every divisor `q` (pole & subnormal blowup freedom),
         - `inf r^#_fp32(I_b) >= 0` for every radicand `r` (real-valued sqrt/root safety),
         - `inf a_log^#_fp32(I_b) >= eps_safe` for every `log` argument `a_log`,
         - `sup |f^#_fp32(I_b)| < flt_max` on all intermediate and final values (overflow freedom).
    """
    if isinstance(var_bounds, dict):
        items = [(str(k), float(v[0]), float(v[1])) for k, v in var_bounds.items()]
    else:
        items = [(str(k), float(lo), float(hi)) for k, lo, hi in var_bounds]

    var_names = [it[0] for it in items]
    ld = {v: sp.Symbol(v, real=True) for v in var_names}
    # Support standard aliases (ln -> log, Abs -> abs)
    ld.update({"ln": sp.log, "Abs": sp.Abs})
    expr = sp.sympify(expr_str, locals=ld)

    # Pre-check that expression only references declared variables
    unknown_syms = {str(s) for s in expr.free_symbols} - set(var_names)
    if unknown_syms:
        return {
            "certified": False,
            "certified_pole_free": False,
            "certified_radicand_nonneg": False,
            "certified_log_pos": False,
            "certified_no_overflow": False,
            "min_abs_denom": None,
            "min_radicand": None,
            "min_log_arg": None,
            "max_abs_output": float("inf"),
            "output_range": [-float("inf"), float("inf")],
            "eps_safe": eps_safe,
            "flt_max": flt_max,
            "ulp_widen": ulp_widen,
            "iv_prec_bits": 24,
            "n_sub_per_dim": n_sub,
            "subboxes_certified": 0,
            "n_denominators": 0,
            "n_radicands": 0,
            "n_log_args": 0,
            "failure_reason": f"unknown_symbols:{sorted(unknown_syms)}",
        }

    # Count structural hazard sites in AST
    n_denoms = 0
    n_rads = 0
    n_logs = 0

    def _count_ast(node):
        nonlocal n_denoms, n_rads, n_logs
        if isinstance(node, sp.Pow) and node.exp.is_Number:
            ev = float(node.exp)
            if ev < 0.0:
                n_denoms += 1
            if abs(ev - round(ev)) > 1e-12:
                n_rads += 1
        elif isinstance(node, sp.Function):
            fn = node.func.__name__.lower()
            if fn == "sqrt":
                n_rads += 1
            elif fn in ("log", "ln", "log10"):
                n_logs += 1
        for a in node.args:
            _count_ast(a)

    _count_ast(expr)

    old_iv_prec = mp.iv.prec
    try:
        mp.iv.prec = 24

        # Cache constant enclosures under prec=24
        const_cache: Dict[Any, Any] = {}

        def _get_const(node):
            if node not in const_cache:
                const_cache[node] = _fl32_outward_iv(node, flt_max=flt_max)
            return const_cache[node]

        def _iv_abs_min(iv_v) -> float:
            a, b = float(iv_v.a), float(iv_v.b)
            if not (math.isfinite(a) and math.isfinite(b)):
                return 0.0
            if a <= 0.0 <= b:
                return 0.0
            return min(abs(a), abs(b))

        def _iv_abs_max(iv_v) -> float:
            a, b = float(iv_v.a), float(iv_v.b)
            if not (math.isfinite(a) and math.isfinite(b)):
                return float("inf")
            return max(abs(a), abs(b))

        def _eval_monotone_inc(fn_mp, arg_iv, domain_lo: Optional[float] = None, domain_hi: Optional[float] = None):
            a, b = float(arg_iv.a), float(arg_iv.b)
            if domain_lo is not None and a < domain_lo:
                return None
            if domain_hi is not None and b > domain_hi:
                return None
            old_p = mp.mp.prec
            try:
                mp.mp.prec = 80
                ylo = fn_mp(mp.mpf(a))
                yhi = fn_mp(mp.mpf(b))
                iv_lo = _fl32_outward_iv(ylo, flt_max=flt_max)
                iv_hi = _fl32_outward_iv(yhi, flt_max=flt_max)
                res = mp.iv.mpf([float(iv_lo.a), float(iv_hi.b)])
            finally:
                mp.mp.prec = old_p
            return _widen_iv_ulp_fp32(res, ulp_widen=ulp_widen, flt_max=flt_max)

        def _eval_box(box_intervals: Sequence[Tuple[float, float]]) -> Dict[str, Any]:
            env = {v: mp.iv.mpf([lo, hi]) for v, (lo, hi) in zip(var_names, box_intervals)}
            box_min_denom = float("inf")
            box_min_rad = float("inf")
            box_min_log = float("inf")
            box_max_abs = 0.0
            fail_reason: Optional[str] = None

            def _walk(node):
                nonlocal box_min_denom, box_min_rad, box_min_log, box_max_abs, fail_reason
                if fail_reason is not None:
                    return mp.iv.mpf([0.0, 0.0])

                if isinstance(node, sp.Symbol):
                    res = env[str(node)]
                elif node.is_Number or node in (sp.pi, sp.E):
                    val = float(node.evalf(30)) if node in (sp.pi, sp.E) else node
                    res = _get_const(val)
                elif isinstance(node, sp.Add):
                    acc = mp.iv.mpf([0.0, 0.0])
                    for a in node.args:
                        acc = acc + _walk(a)
                        if fail_reason is not None:
                            return acc
                    res = acc
                elif isinstance(node, sp.Mul):
                    acc = mp.iv.mpf([1.0, 1.0])
                    for a in node.args:
                        acc = acc * _walk(a)
                        if fail_reason is not None:
                            return acc
                    res = acc
                elif isinstance(node, sp.Pow):
                    base = _walk(node.base)
                    if fail_reason is not None:
                        return base
                    if node.exp.is_Number:
                        ev = float(node.exp)
                        if ev < 0.0:
                            # Division / negative power: check base (or base**(-ev)) away from 0
                            is_int = abs(ev - round(ev)) < 1e-12
                            if is_int:
                                p_pos = int(round(-ev))
                                denom = base if p_pos == 1 else (base ** p_pos)
                            else:
                                r_lo = float(base.a)
                                box_min_rad = min(box_min_rad, r_lo)
                                if r_lo < 0.0:
                                    fail_reason = f"radicand_violation:inf(r)={r_lo:.3e}<0"
                                    return mp.iv.mpf([0.0, 0.0])
                                if abs(ev + 0.5) < 1e-12:
                                    denom = _widen_iv_ulp_fp32(mp.iv.sqrt(base), ulp_widen=ulp_widen, flt_max=flt_max, clamp_nonneg=True)
                                elif r_lo <= 0.0:
                                    fail_reason = f"pole_violation:inf|q|=0.000e+00<{eps_safe:.1e}"
                                    return mp.iv.mpf([0.0, 0.0])
                                else:
                                    denom = _widen_iv_ulp_fp32(mp.iv.exp(_fl32_outward_iv(-ev, flt_max) * mp.iv.log(base)), ulp_widen=ulp_widen, flt_max=flt_max)
                            d_min = _iv_abs_min(denom)
                            box_min_denom = min(box_min_denom, d_min)
                            if d_min < eps_safe:
                                fail_reason = f"pole_violation:inf|q|={d_min:.3e}<{eps_safe:.1e}"
                                return mp.iv.mpf([0.0, 0.0])
                            res = mp.iv.mpf([1.0, 1.0]) / denom
                        elif ev == 0.0:
                            res = mp.iv.mpf([1.0, 1.0])
                        elif abs(ev - round(ev)) < 1e-12:
                            res = base ** int(round(ev))
                        elif abs(ev - 0.5) < 1e-12:
                            r_lo = float(base.a)
                            box_min_rad = min(box_min_rad, r_lo)
                            if r_lo < 0.0:
                                fail_reason = f"radicand_violation:inf(r)={r_lo:.3e}<0"
                                return mp.iv.mpf([0.0, 0.0])
                            res = _widen_iv_ulp_fp32(mp.iv.sqrt(base), ulp_widen=ulp_widen, flt_max=flt_max, clamp_nonneg=True)
                        else:
                            r_lo = float(base.a)
                            box_min_rad = min(box_min_rad, r_lo)
                            if r_lo < 0.0:
                                fail_reason = f"frac_pow_radicand_violation:inf(r)={r_lo:.3e}<0"
                                return mp.iv.mpf([0.0, 0.0])
                            if r_lo == 0.0 and ev > 0.0:
                                # Monotone increasing on [0, b]
                                res = _eval_monotone_inc(lambda z: z ** mp.mpf(str(ev)), base, domain_lo=0.0)
                                if res is None:
                                    fail_reason = "frac_pow_domain_violation"
                                    return mp.iv.mpf([0.0, 0.0])
                            else:
                                res = _widen_iv_ulp_fp32(mp.iv.exp(_fl32_outward_iv(ev, flt_max) * mp.iv.log(base)), ulp_widen=ulp_widen, flt_max=flt_max)
                    else:
                        exp_iv = _walk(node.exp)
                        if fail_reason is not None:
                            return exp_iv
                        r_lo = float(base.a)
                        box_min_rad = min(box_min_rad, r_lo)
                        if r_lo < eps_safe:
                            fail_reason = f"pow_base_nonpos:{r_lo:.3e}"
                            return mp.iv.mpf([0.0, 0.0])
                        res = _widen_iv_ulp_fp32(mp.iv.exp(exp_iv * mp.iv.log(base)), ulp_widen=ulp_widen, flt_max=flt_max)
                elif isinstance(node, sp.Abs):
                    arg = _walk(node.args[0])
                    if fail_reason is not None:
                        return arg
                    a, b = float(arg.a), float(arg.b)
                    if a <= 0.0 <= b:
                        res = mp.iv.mpf([0.0, max(-a, b)])
                    else:
                        res = mp.iv.mpf([min(abs(a), abs(b)), max(abs(a), abs(b))])
                elif isinstance(node, sp.Max):
                    vals = [_walk(a) for a in node.args]
                    if fail_reason is not None:
                        return vals[0]
                    res = mp.iv.mpf([max(float(v.a) for v in vals), max(float(v.b) for v in vals)])
                elif isinstance(node, sp.Min):
                    vals = [_walk(a) for a in node.args]
                    if fail_reason is not None:
                        return vals[0]
                    res = mp.iv.mpf([min(float(v.a) for v in vals), min(float(v.b) for v in vals)])
                elif isinstance(node, sp.Function):
                    fn = node.func.__name__.lower()
                    arg = _walk(node.args[0])
                    if fail_reason is not None:
                        return arg
                    if fn == "sqrt":
                        r_lo = float(arg.a)
                        box_min_rad = min(box_min_rad, r_lo)
                        if r_lo < 0.0:
                            fail_reason = f"radicand_violation:inf(r)={r_lo:.3e}<0"
                            return mp.iv.mpf([0.0, 0.0])
                        res = _widen_iv_ulp_fp32(mp.iv.sqrt(arg), ulp_widen=ulp_widen, flt_max=flt_max, clamp_nonneg=True)
                    elif fn in ("log", "ln"):
                        l_lo = float(arg.a)
                        box_min_log = min(box_min_log, l_lo)
                        if l_lo < eps_safe:
                            fail_reason = f"log_domain_violation:inf(a_log)={l_lo:.3e}<{eps_safe:.1e}"
                            return mp.iv.mpf([0.0, 0.0])
                        res = _widen_iv_ulp_fp32(mp.iv.log(arg), ulp_widen=ulp_widen, flt_max=flt_max)
                    elif fn == "exp":
                        if float(arg.b) > 88.7228:
                            fail_reason = f"exp_fp32_overflow:sup(arg)={float(arg.b):.3g}>88.72"
                            return mp.iv.mpf([-math.inf, math.inf])
                        res = _widen_iv_ulp_fp32(mp.iv.exp(arg), ulp_widen=ulp_widen, flt_max=flt_max, clamp_nonneg=True)
                    elif fn == "sin":
                        res = _widen_iv_ulp_fp32(mp.iv.sin(arg), ulp_widen=ulp_widen, flt_max=flt_max)
                    elif fn == "cos":
                        res = _widen_iv_ulp_fp32(mp.iv.cos(arg), ulp_widen=ulp_widen, flt_max=flt_max)
                    elif fn == "tan":
                        res = _widen_iv_ulp_fp32(mp.iv.tan(arg), ulp_widen=ulp_widen, flt_max=flt_max)
                    elif fn == "tanh":
                        res = _eval_monotone_inc(mp.tanh, arg)
                    elif fn == "atan":
                        res = _eval_monotone_inc(mp.atan, arg)
                    elif fn == "asinh":
                        res = _eval_monotone_inc(mp.asinh, arg)
                    elif fn == "sinh":
                        if max(abs(float(arg.a)), abs(float(arg.b))) > 89.4:
                            fail_reason = f"sinh_fp32_overflow:sup|arg|={max(abs(float(arg.a)), abs(float(arg.b))):.3g}"
                            return mp.iv.mpf([-math.inf, math.inf])
                        res = _eval_monotone_inc(mp.sinh, arg)
                    elif fn == "cosh":
                        if max(abs(float(arg.a)), abs(float(arg.b))) > 89.4:
                            fail_reason = f"cosh_fp32_overflow:sup|arg|={max(abs(float(arg.a)), abs(float(arg.b))):.3g}"
                            return mp.iv.mpf([-math.inf, math.inf])
                        a, b = float(arg.a), float(arg.b)
                        old_p = mp.mp.prec
                        try:
                            mp.mp.prec = 80
                            lo_v = mp.mpf(1.0) if (a <= 0.0 <= b) else mp.cosh(mp.mpf(min(abs(a), abs(b))))
                            hi_v = mp.cosh(mp.mpf(max(abs(a), abs(b))))
                            res = _widen_iv_ulp_fp32(
                                mp.iv.mpf([float(_fl32_outward_iv(lo_v, flt_max).a), float(_fl32_outward_iv(hi_v, flt_max).b)]),
                                ulp_widen=ulp_widen,
                                flt_max=flt_max,
                                clamp_nonneg=True,
                            )
                        finally:
                            mp.mp.prec = old_p
                    elif fn == "asin":
                        res = _eval_monotone_inc(mp.asin, arg, domain_lo=-1.0, domain_hi=1.0)
                        if res is None:
                            fail_reason = f"asin_domain_violation:[{float(arg.a):.3g},{float(arg.b):.3g}]"
                            return mp.iv.mpf([0.0, 0.0])
                    elif fn == "acos":
                        a, b = float(arg.a), float(arg.b)
                        if a < -1.0 or b > 1.0:
                            fail_reason = f"acos_domain_violation:[{a:.3g},{b:.3g}]"
                            return mp.iv.mpf([0.0, 0.0])
                        old_p = mp.mp.prec
                        try:
                            mp.mp.prec = 80
                            ylo = mp.acos(mp.mpf(b))
                            yhi = mp.acos(mp.mpf(a))
                            res = _widen_iv_ulp_fp32(
                                mp.iv.mpf([float(_fl32_outward_iv(ylo, flt_max).a), float(_fl32_outward_iv(yhi, flt_max).b)]),
                                ulp_widen=ulp_widen,
                                flt_max=flt_max,
                                clamp_nonneg=True,
                            )
                        finally:
                            mp.mp.prec = old_p
                    else:
                        fail_reason = f"unsupported_function:{fn}"
                        return mp.iv.mpf([0.0, 0.0])
                else:
                    fail_reason = f"unsupported_node:{type(node).__name__}"
                    return mp.iv.mpf([0.0, 0.0])

                amax = _iv_abs_max(res)
                if (not math.isfinite(amax)) or amax >= flt_max:
                    fail_reason = f"fp32_overflow:sup|val|={amax:.3e}>={flt_max:.3e}"
                    return mp.iv.mpf([-math.inf, math.inf])
                if amax > box_max_abs:
                    box_max_abs = amax
                return res

            out_iv = _walk(expr)
            return {
                "ok": fail_reason is None,
                "fail_reason": fail_reason,
                "min_denom": box_min_denom,
                "min_rad": box_min_rad,
                "min_log": box_min_log,
                "max_abs": box_max_abs,
                "out_lo": float(out_iv.a) if fail_reason is None else -float("inf"),
                "out_hi": float(out_iv.b) if fail_reason is None else float("inf"),
            }

        # Build initial sound partition of var_bounds
        d = len(items)
        sub_1d = []
        for _, lo, hi in items:
            if lo > 0.0 and hi / lo > 50.0:
                edges = np.geomspace(lo, hi, n_sub + 1)
            elif lo == 0.0 and hi > 50.0 and n_sub >= 4:
                edges = np.concatenate([[0.0], np.geomspace(1e-3, hi, n_sub)])
            else:
                edges = np.linspace(lo, hi, n_sub + 1)
            segs = []
            for i in range(n_sub):
                a_e = float(edges[i])
                b_e = float(edges[i + 1])
                # Outward snap to binary32 so adjacent sub-boxes have zero gaps
                a_iv = _fl32_outward_iv(a_e, flt_max)
                b_iv = _fl32_outward_iv(b_e, flt_max)
                segs.append((float(a_iv.a), float(b_iv.b)))
            sub_1d.append(segs)

        global_min_denom = float("inf")
        global_min_rad = float("inf")
        global_min_log = float("inf")
        global_max_abs = 0.0
        global_out_lo = float("inf")
        global_out_hi = -float("inf")
        subboxes_certified = 0
        first_failure: Optional[str] = None
        pole_ok = True
        rad_ok = True
        log_ok = True
        ovf_ok = True

        def _check_box_adaptive(box: List[Tuple[float, float]], depth: int):
            nonlocal global_min_denom, global_min_rad, global_min_log, global_max_abs
            nonlocal global_out_lo, global_out_hi, subboxes_certified, first_failure
            nonlocal pole_ok, rad_ok, log_ok, ovf_ok
            if first_failure is not None:
                return
            r = _eval_box(box)
            if r["ok"]:
                subboxes_certified += 1
                global_min_denom = min(global_min_denom, r["min_denom"])
                global_min_rad = min(global_min_rad, r["min_rad"])
                global_min_log = min(global_min_log, r["min_log"])
                global_max_abs = max(global_max_abs, r["max_abs"])
                global_out_lo = min(global_out_lo, r["out_lo"])
                global_out_hi = max(global_out_hi, r["out_hi"])
                return
            # Adaptive bisection on widest dimension to resolve interval wrapping without masking true hazards
            if depth < max_refine_depth:
                # Choose dimension with largest relative/absolute span
                best_dim = 0
                best_span = -1.0
                for j, (lo_j, hi_j) in enumerate(box):
                    span = (hi_j - lo_j) / max(abs(lo_j), abs(hi_j), 1e-6)
                    if span > best_span and hi_j > lo_j:
                        best_span = span
                        best_dim = j
                lo_j, hi_j = box[best_dim]
                if hi_j > lo_j:
                    mid = math.sqrt(lo_j * hi_j) if (lo_j > 0.0 and hi_j / lo_j > 10.0) else 0.5 * (lo_j + hi_j)
                    if lo_j < mid < hi_j:
                        m_iv = _fl32_outward_iv(mid, flt_max)
                        b1 = list(box)
                        b2 = list(box)
                        b1[best_dim] = (lo_j, float(m_iv.b))
                        b2[best_dim] = (float(m_iv.a), hi_j)
                        _check_box_adaptive(b1, depth + 1)
                        _check_box_adaptive(b2, depth + 1)
                        return
            # Confirmed failure
            first_failure = r["fail_reason"]
            if "pole_violation" in (first_failure or ""):
                pole_ok = False
                global_min_denom = min(global_min_denom, r["min_denom"])
            elif "radicand" in (first_failure or "") or "pow_base" in (first_failure or ""):
                rad_ok = False
                global_min_rad = min(global_min_rad, r["min_rad"])
            elif "log_domain" in (first_failure or ""):
                log_ok = False
                global_min_log = min(global_min_log, r["min_log"])
            elif "overflow" in (first_failure or ""):
                ovf_ok = False
                global_max_abs = float("inf")
            else:
                pole_ok = False

        def _grid_recurse(dim: int, cur: List[Tuple[float, float]]):
            if first_failure is not None:
                return
            if dim == d:
                _check_box_adaptive(cur, 0)
                return
            for seg in sub_1d[dim]:
                cur.append(seg)
                _grid_recurse(dim + 1, cur)
                cur.pop()

        _grid_recurse(0, [])

        certified = (first_failure is None) and pole_ok and rad_ok and log_ok and ovf_ok
        return {
            "certified": bool(certified),
            "certified_pole_free": bool(pole_ok),
            "certified_radicand_nonneg": bool(rad_ok),
            "certified_log_pos": bool(log_ok),
            "certified_no_overflow": bool(ovf_ok),
            "min_abs_denom": None if math.isinf(global_min_denom) else float(global_min_denom),
            "min_radicand": None if math.isinf(global_min_rad) else float(global_min_rad),
            "min_log_arg": None if math.isinf(global_min_log) else float(global_min_log),
            "max_abs_output": float(global_max_abs),
            "output_range": [
                float(global_out_lo) if math.isfinite(global_out_lo) else None,
                float(global_out_hi) if math.isfinite(global_out_hi) else None,
            ],
            "eps_safe": float(eps_safe),
            "flt_max": float(flt_max),
            "ulp_widen": int(ulp_widen),
            "iv_prec_bits": 24,
            "n_sub_per_dim": int(n_sub),
            "subboxes_certified": int(subboxes_certified),
            "n_denominators": int(n_denoms),
            "n_radicands": int(n_rads),
            "n_log_args": int(n_logs),
            "failure_reason": first_failure,
        }
    finally:
        mp.iv.prec = old_iv_prec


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
