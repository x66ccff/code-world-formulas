"""
WorldLoop-Bench-32 :: Family F8 (Celestial Kepler & Wave-Diffraction Transcendentals)
Autonomous Neuro-Symbolic Discovery, Dual-Backend (PySR 2.7.3 + PSE/PSRN),
Active Minimax Resampling, Zero-Pole Interval Certification, and FP32 GPU Stability Audit.

Tasks:
  F8.1: j10leblanc/EERS2Simulation & pbseiya/solar-system-3d :: Elliptic solveKepler(M, e)
  F8.2: w00l23/solar-system :: Hyperbolic Escape keplerOut(M, e)
  F8.3: xun73/multi-source-diffraction-simulator :: Fresnel Auxiliary f(x), g(x)
  F8.4: debo-flow/Schrodinger-Equation-Solver & CW106/ascii-live-wallpaper :: Scaled Bessel e^-x I0(x)

Process-isolation architecture:
  On Windows, juliacall (PySR) and symengine/torch (PSE/PSRN) link conflicting native DLLs
  when imported into the same process. Running `--phase all` (default) orchestrates:
    1) `--phase pse`  (isolated subprocess: PSE/PSRN only)
    2) `--phase pysr` (isolated subprocess: PySR 2.7.3 with JULIA_NUM_THREADS=2 only)
    3) `--phase eval` (unified baselines, active minimax evaluation, mpmath.iv certification,
                       FP32 stability audit, and final JSON export to artifacts/results_F8.json)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
ARTIFACTS_DIR = ROOT_DIR / "data"
OUT_JSON = ARTIFACTS_DIR / "results_F8.json"
PSE_CACHE = ARTIFACTS_DIR / ".cache_F8_pse.json"
PYSR_CACHE = ARTIFACTS_DIR / ".cache_F8_pysr.json"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import mpmath as mp
import numpy as np
import scipy.optimize as opt
import scipy.special as sp_spec
import sympy as sp

from worldloop_core import (
    active_minimax_sample,
    check_invariant_sufficiency,
    estimate_expr_alu,
    evaluate_candidate,
    verify_interval_denominator_positive,
)


# ============================================================================
# 1. Exact Physical Oracles (Converged Continuum Truth) & Samplers
# ============================================================================
def oracle_f81_kepler_elliptic(X: np.ndarray) -> np.ndarray:
    """Exact converged root of E - e*sin(E) = M for M in [0, pi], e in [0, 0.92]."""
    X = np.asarray(X, dtype=np.float64)
    M = X[:, 0]
    e = X[:, 1]
    E = M + 0.85 * e * np.sign(np.sin(M) + 1e-30)
    E = np.where(M <= 0.0, 0.0, np.where(M >= np.pi, np.pi, E))
    for _ in range(60):
        f = E - e * np.sin(E) - M
        fp = 1.0 - e * np.cos(E)
        dE = f / fp
        E = E - dE
        if np.max(np.abs(dE)) < 1e-15:
            break
    return E


def oracle_f82_kepler_hyperbolic(X: np.ndarray) -> np.ndarray:
    """Exact converged root of e*sinh(H) - H = M for M in [0, 50], e in [1.05, 5.0]."""
    X = np.asarray(X, dtype=np.float64)
    M = X[:, 0]
    e = X[:, 1]
    H = np.arcsinh(M / e)
    for _ in range(80):
        f = e * np.sinh(H) - H - M
        fp = e * np.cosh(H) - 1.0
        dH = f / fp
        H = H - dH
        if np.max(np.abs(dH)) < 1e-14:
            break
    return np.where(M <= 0.0, 0.0, H)


def oracle_f83_fresnel_fg(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Fresnel diffraction auxiliary functions f(x), g(x) via scipy.special.fresnel."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    S, C = sp_spec.fresnel(x)
    p = 0.5 * np.pi * x * x
    s = np.sin(p)
    c = np.cos(p)
    f = (0.5 - S) * c - (0.5 - C) * s
    g = (0.5 - C) * c + (0.5 - S) * s
    return f, g


def oracle_f83_f(X: np.ndarray) -> np.ndarray:
    return oracle_f83_fresnel_fg(X[:, 0])[0]


def oracle_f83_g(X: np.ndarray) -> np.ndarray:
    return oracle_f83_fresnel_fg(X[:, 0])[1]


def oracle_f84_bessel_i0e(X: np.ndarray) -> np.ndarray:
    """Exact scaled modified Bessel e^-x I0(x) via scipy.special.i0e."""
    x = np.asarray(X, dtype=np.float64).reshape(-1)
    return sp_spec.i0e(x)


# Deterministic domain samplers
def sample_f81(n: int, seed: int = 42, interior_only: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lo_m = 1e-3 if interior_only else 0.0
    hi_m = np.pi - 1e-3 if interior_only else np.pi
    lo_e = 1e-3 if interior_only else 0.0
    # Stratified mix: 70% uniform + 30% concentrated near high-e / small-M curvature zone
    n1 = int(0.7 * n)
    n2 = n - n1
    M1 = rng.uniform(lo_m, hi_m, n1)
    e1 = rng.uniform(lo_e, 0.92, n1)
    M2 = np.exp(rng.uniform(math.log(max(lo_m, 1e-4)), math.log(hi_m), n2))
    e2 = 0.92 - (0.92 - lo_e) * (rng.uniform(0.0, 1.0, n2) ** 2.2)
    return np.column_stack([np.concatenate([M1, M2]), np.concatenate([e1, e2])])


def sample_f82(n: int, seed: int = 42, interior_only: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lo_m = 1e-3 if interior_only else 0.0
    n1 = int(0.5 * n)
    n2 = n - n1
    # Mix uniform M in [0, 50] and log-uniform M in [1e-3, 50] to resolve both small-M and large-M regimes
    M1 = rng.uniform(lo_m, 50.0, n1)
    M2 = np.exp(rng.uniform(math.log(max(lo_m, 1e-4)), math.log(50.0), n2))
    e1 = rng.uniform(1.05, 5.0, n1)
    # Emphasize low-v = e-1 regime where cubic crossover is sharpest
    e2 = 1.05 + (5.0 - 1.05) * (rng.uniform(0.0, 1.0, n2) ** 2.0)
    return np.column_stack([np.concatenate([M1, M2]), np.concatenate([e1, e2])])


def sample_f83(n: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n1 = int(0.5 * n)
    n2 = n - n1
    x1 = rng.uniform(0.0, 20.0, n1)
    # Uniform in compactified coordinate s = 1/(1+x) in [1/21, 1] -> dense near x in [0, 4]
    s2 = rng.uniform(1.0 / 21.0, 1.0, n2)
    x2 = (1.0 - s2) / s2
    return np.concatenate([x1, x2]).reshape(-1, 1)


def sample_f84(n: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n1 = int(0.5 * n)
    n2 = n - n1
    x1 = rng.uniform(0.0, 30.0, n1)
    w2 = rng.uniform(1.0 / 31.0, 1.0, n2)
    x2 = (1.0 - w2) / w2
    return np.concatenate([x1, x2]).reshape(-1, 1)


# ============================================================================
# 2. Atomic Physics Coordinate Maps Phi(x) (STRICT NON-CHEATING!)
# ============================================================================
def phi_f81_features(X: np.ndarray, dtype=np.float64) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    F8.1 atomic circular/eccentricity-vector coordinates:
      c = cos(M), s = sin(M), a = 1 - e*c, p = e*s.
    Cost(Phi) = 1 sin(8) + 1 cos(8) + 2 mul(2) + 1 sub(1) = 19 ALU.
    Zero target approximation, zero solver step, zero nested trigs.
    """
    dt = np.dtype(dtype).type
    X = np.asarray(X, dtype=dt)
    M = X[:, 0]
    e = X[:, 1]
    one = dt(1.0)
    c = np.cos(M)
    s = np.sin(M)
    a = one - e * c
    p = e * s
    return np.column_stack([a, p]), M, p


def phi_f82_features(X: np.ndarray, dtype=np.float64) -> Tuple[np.ndarray, np.ndarray]:
    """
    F8.2 atomic hyperbolic asymptotic coordinates:
      u = M / e           (dimensionless large-M scale, 4 ALU)
      v = e - 1           (parabolic bifurcation distance, 1 ALU)
      w = M / (e - 1)     (exact small-M linear limit, 4 ALU)
      L = log(1 + 2*u)    (exact large-M log asymptote regularized at M=0, 10 ALU)
    Zero sinh, zero cosh, zero solver step.
    """
    dt = np.dtype(dtype).type
    X = np.asarray(X, dtype=dt)
    M = X[:, 0]
    e = X[:, 1]
    one = dt(1.0)
    two = dt(2.0)
    u = M / e
    v = e - one
    w = M / v
    L = np.log(one + two * u)
    return np.column_stack([u, v, w, L]), L


def phi_f83_features(X: np.ndarray, dtype=np.float64) -> Tuple[np.ndarray, np.ndarray]:
    """
    F8.3 atomic Mobius compactification s = 1 / (1 + x) in (0, 1].
    Cost(Phi) = 1 add(1) + 1 div(4) = 5 ALU. Zero trig, zero table, zero branch.
    """
    dt = np.dtype(dtype).type
    x = np.asarray(X, dtype=dt).reshape(-1)
    one = dt(1.0)
    s = one / (one + x)
    return s.reshape(-1, 1), s


def phi_f84_features(X: np.ndarray, dtype=np.float64) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    F8.4 atomic Mobius compactification w = 1 / (1 + x) and large-x envelope sw = sqrt(w).
    Cost(Phi) = 1 add(1) + 1 div(4) + 1 sqrt(4) = 9 ALU. Strictly 1 sqrt, 0 exp!
    """
    dt = np.dtype(dtype).type
    x = np.asarray(X, dtype=dt).reshape(-1)
    one = dt(1.0)
    w = one / (one + x)
    sw = np.sqrt(w)
    return w.reshape(-1, 1), w, sw


# ============================================================================
# 3. Symbolic Expression Helpers, Constant Polishing & Interval Certification
# ============================================================================
def _sympy_to_numpy_fn(expr_str: str, var_names: List[str]):
    ld = {v: sp.Symbol(v, real=True) for v in var_names}
    expr = sp.sympify(expr_str, locals=ld)
    syms = [ld[v] for v in var_names]
    fn = sp.lambdify(syms, expr, modules=["numpy"])
    return expr, fn


def eval_sympy_expr(expr_str: str, Z: np.ndarray, var_names: List[str], dtype=np.float64) -> np.ndarray:
    dt = np.dtype(dtype).type
    Z = np.asarray(Z, dtype=dt)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    _, fn = _sympy_to_numpy_fn(expr_str, var_names)
    args = [Z[:, i].astype(dt) for i in range(len(var_names))]
    out = np.asarray(fn(*args), dtype=dt)
    if out.ndim == 0:
        out = np.full(Z.shape[0], dt(out), dtype=dt)
    return out


def polish_expr_on_physical_target(
    expr_str: str,
    var_names: List[str],
    Z_train: np.ndarray,
    reconstruct_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    X_train: np.ndarray,
    y_train: np.ndarray,
    max_nfev: int = 80,
) -> Tuple[str, float]:
    """
    Refine floating-point constants inside a SR-discovered symbolic tree directly against the
    physical target y_train (preserving the exact discovered symbolic topology).
    """
    ld = {v: sp.Symbol(v, real=True) for v in var_names}
    try:
        expr = sp.sympify(expr_str, locals=ld)
    except Exception:
        return expr_str, 1e9

    params: List[float] = []
    psyms: List[sp.Symbol] = []

    def _replace_consts(node):
        if isinstance(node, sp.Pow):
            # Keep exact exponents (e.g., -1, 0.5, 2, 3) fixed!
            return sp.Pow(_replace_consts(node.base), node.exp)
        if isinstance(node, (sp.Float, sp.Integer, sp.Rational)) and len(params) < 10:
            fv = float(node)
            if abs(fv) > 1e-9:
                sym = sp.Symbol(f"_c{len(params)}", real=True)
                params.append(fv)
                psyms.append(sym)
                return sym
        if node.args:
            return node.func(*[_replace_consts(a) for a in node.args])
        return node

    pexpr = _replace_consts(expr)
    if not params:
        try:
            raw_v = eval_sympy_expr(expr_str, Z_train, var_names)
            pred = reconstruct_fn(X_train, raw_v)
            rmse = float(np.sqrt(np.mean((pred - y_train) ** 2)))
            return expr_str, rmse
        except Exception:
            return expr_str, 1e9

    syms = [ld[v] for v in var_names] + psyms
    fn = sp.lambdify(syms, pexpr, modules=["numpy"])
    zargs = [Z_train[:, i] for i in range(len(var_names))]

    def _eval_rmse(th):
        try:
            v = np.asarray(fn(*zargs, *th), dtype=np.float64)
            if v.ndim == 0:
                v = np.full(len(y_train), float(v))
            if not np.all(np.isfinite(v)):
                return None
            pred = reconstruct_fn(X_train, v)
            if not np.all(np.isfinite(pred)):
                return None
            return pred - y_train
        except Exception:
            return None

    r0 = _eval_rmse(np.array(params, dtype=np.float64))
    rmse0 = float(np.sqrt(np.mean(r0 ** 2))) if r0 is not None else 1e9

    def _res(th):
        err = _eval_rmse(th)
        if err is None:
            return np.full(len(y_train), 1e5, dtype=np.float64)
        return np.clip(err, -1e5, 1e5)

    try:
        sol = opt.least_squares(_res, np.array(params, dtype=np.float64), method="trf", max_nfev=max_nfev)
        r1 = _eval_rmse(sol.x)
        if r1 is not None:
            rmse1 = float(np.sqrt(np.mean(r1 ** 2)))
            if rmse1 < rmse0:
                subs = {s: sp.Float(round(float(val), 8)) for s, val in zip(psyms, sol.x)}
                new_expr = str(pexpr.subs(subs))
                return new_expr, rmse1
    except Exception:
        pass
    return expr_str, rmse0


def _sympy_to_mpmath_iv_fn(expr: sp.Expr, var_names: List[str]):
    """Compile a SymPy expression into an mpmath.iv interval-arithmetic callable."""
    def _eval_node(node, env: Dict[str, Any]):
        if isinstance(node, sp.Symbol):
            return env[str(node)]
        if isinstance(node, sp.Number):
            return mp.iv.mpf(float(node))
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
                if ev == 4.0:
                    return (base ** 2) ** 2
                if ev == -1.0:
                    return mp.iv.mpf(1.0) / base
                if ev == 0.5:
                    return mp.iv.sqrt(base)
                if ev == -0.5:
                    return mp.iv.mpf(1.0) / mp.iv.sqrt(base)
                if ev == int(ev):
                    return base ** int(ev)
                return mp.iv.exp(mp.iv.mpf(ev) * mp.iv.log(base))
            return mp.iv.exp(_eval_node(node.exp, env) * mp.iv.log(base))
        if isinstance(node, sp.Function):
            fname = node.func.__name__.lower()
            arg = _eval_node(node.args[0], env)
            if fname == "sqrt":
                return mp.iv.sqrt(arg)
            if fname == "log":
                return mp.iv.log(arg)
            if fname == "sin":
                return mp.iv.sin(arg)
            if fname == "cos":
                return mp.iv.cos(arg)
            if fname == "exp":
                return mp.iv.exp(arg)
            if fname == "abs":
                lo, hi = float(arg.a), float(arg.b)
                if lo >= 0:
                    return arg
                if hi <= 0:
                    return -arg
                return mp.iv.mpf([0.0, max(-lo, hi)])
        raise ValueError(f"Unsupported interval node: {node}")

    def _fn(*iv_args):
        env = {v: val for v, val in zip(var_names, iv_args)}
        return _eval_node(expr, env)

    return _fn


def certify_expression_zero_pole_iv(
    expr_str: str,
    var_names: List[str],
    feature_iv_fn: Callable[..., Tuple[Any, ...]],
    box_intervals: Sequence[Tuple[float, float]],
    outer_positive_check: bool = False,
    subdivisions: int = 24,
) -> Dict[str, Any]:
    """
    Rigorous mpmath.iv certification of ALL denominators and sqrt/log arguments in `expr_str`
    across the full closed physical domain `box_intervals`.
    If `outer_positive_check=True`, also proves `expr_str > 0` everywhere (e.g., when E = M + p / expr).
    """
    ld = {v: sp.Symbol(v, real=True) for v in var_names}
    expr = sp.sympify(expr_str, locals=ld)

    checks: List[Tuple[str, sp.Expr, bool]] = []  # (kind, subexpr, strict_gt_zero)
    if outer_positive_check:
        checks.append(("outer_denominator", expr, True))

    def _collect(node):
        if isinstance(node, sp.Pow):
            if node.exp.is_Number:
                ev = float(node.exp)
                if ev < 0.0:
                    checks.append(("internal_denominator", node.base, True))
                elif ev != int(ev):
                    checks.append(("sqrt_or_frac_pow_arg", node.base, False))
        elif isinstance(node, sp.Function):
            fname = node.func.__name__.lower()
            if fname == "sqrt":
                checks.append(("sqrt_arg", node.args[0], False))
            elif fname == "log":
                checks.append(("log_arg", node.args[0], True))
        for a in node.args:
            _collect(a)

    _collect(expr)

    if not checks:
        return {
            "certified_pole_free": True,
            "n_checks": 0,
            "min_interval_lower_bound": None,
            "subboxes_certified": subdivisions ** len(box_intervals),
            "details": ["pure_polynomial_no_denominators"],
        }

    all_ok = True
    worst_lb = float("inf")
    details = []
    subboxes = 0

    for kind, subexpr, strict_pos in checks:
        sub_iv_fn = _sympy_to_mpmath_iv_fn(subexpr, var_names)

        def _wrapped(*raw_ivs, _fn=sub_iv_fn):
            feats = feature_iv_fn(*raw_ivs)
            return _fn(*feats)

        # For denominator sign, check either > 0 OR < 0 consistently (no sign change -> zero pole!)
        cert_pos = verify_interval_denominator_positive(_wrapped, box_intervals, subdivisions=subdivisions)
        subboxes = max(subboxes, cert_pos["subboxes_certified"])
        if cert_pos["certified_pole_free"]:
            lb = cert_pos["min_interval_lower_bound"]
            worst_lb = min(worst_lb, lb)
            details.append({"kind": kind, "expr": str(subexpr), "sign": "positive", "min_lb": lb, "passed": True})
            continue

        if (not strict_pos) and cert_pos["min_interval_lower_bound"] >= -1e-12:
            # sqrt argument >= 0 everywhere (e.g. a^2 + p^2 >= 0)
            lb = cert_pos["min_interval_lower_bound"]
            worst_lb = min(worst_lb, lb)
            details.append({"kind": kind, "expr": str(subexpr), "sign": "nonnegative", "min_lb": lb, "passed": True})
            continue

        # Also check strictly negative denominator (only for internal denominators, not outer_positive or sqrt/log)
        if kind == "internal_denominator":
            def _wrapped_neg(*raw_ivs, _fn=sub_iv_fn):
                feats = feature_iv_fn(*raw_ivs)
                return -_fn(*feats)

            cert_neg = verify_interval_denominator_positive(_wrapped_neg, box_intervals, subdivisions=subdivisions)
            if cert_neg["certified_pole_free"]:
                lb = cert_neg["min_interval_lower_bound"]
                worst_lb = min(worst_lb, lb)
                details.append({"kind": kind, "expr": str(subexpr), "sign": "strictly_negative", "min_lb": lb, "passed": True})
                continue

        all_ok = False
        worst_lb = min(worst_lb, cert_pos["min_interval_lower_bound"])
        details.append({
            "kind": kind,
            "expr": str(subexpr),
            "min_lb": cert_pos["min_interval_lower_bound"],
            "passed": False,
        })

    return {
        "certified_pole_free": all_ok,
        "n_checks": len(checks),
        "min_interval_lower_bound": None if not math.isfinite(worst_lb) else worst_lb,
        "subboxes_certified": subboxes,
        "details": details,
    }


def compute_honest_alu_f81(d_expr: str) -> int:
    # Phi(M, e): s=sin(M)[8], c=cos(M)[8], p=e*s[1], a=1-e*c[2] => 19 ALU
    # Reconstruction: E = M + p / D => +5 ALU (1 div + 1 add)
    return estimate_expr_alu(d_expr, feature_alu=19 + 5)


def compute_honest_alu_f82(f_expr: str, mode: str = "L_mul") -> int:
    # Only charge atomic Phi features actually used in f_expr (+ envelope)
    s = str(f_expr)
    used_syms = {str(sym) for sym in sp.sympify(s).free_symbols}
    used_u = ("u" in used_syms) or (mode == "L_res")
    used_v = "v" in used_syms
    used_w = ("w" in used_syms) or (mode == "w_div")
    used_L = ("L" in used_syms) or (mode in ("L_mul", "L_res"))
    phi_alu = 0
    if used_u or used_L:
        phi_alu += 4  # u = M / e
    if used_L:
        phi_alu += 10  # L = log(1 + 2*u)
    if used_v or used_w:
        phi_alu += 1  # v = e - 1
    if used_w:
        phi_alu += 4  # w = M / v
    recon_alu = 1 if mode == "L_mul" else (4 if mode == "w_div" else (2 if mode == "L_res" else 0))
    return estimate_expr_alu(f_expr, feature_alu=phi_alu + recon_alu)


def compute_honest_alu_f83(h_expr: str, power_s: int = 1) -> int:
    # s = 1 / (1 + x) => 5 ALU
    # f = s * h_f(s) => +1 ALU; g = s^3 * h_g(s) => +3 ALU (s2=s*s, s3=s2*s, s3*h)
    recon = 1 if power_s == 1 else 3
    return estimate_expr_alu(h_expr, feature_alu=5 + recon)


def compute_honest_alu_f84(h_expr: str) -> int:
    # w = 1 / (1 + x) => 5 ALU; sw = sqrt(w) => 4 ALU; y = sw * H(w) => +1 ALU
    return estimate_expr_alu(h_expr, feature_alu=10)


# ============================================================================
# 4. PHASE 1: Isolated PSE / PSRN Discovery (Runs without juliacall!)
# ============================================================================
def run_phase_pse() -> Dict[str, Any]:
    from worldloop_core import run_pse_search

    t_start = time.perf_counter()
    out: Dict[str, Any] = {}

    # ----- F8.1 Elliptic Kepler -----
    print("[PSE] F8.1 Elliptic Kepler ...", flush=True)
    X1_tr = sample_f81(240, seed=101, interior_only=True)
    y1_tr = oracle_f81_kepler_elliptic(X1_tr)
    # Black-box PSE on raw (M, e)
    bb1 = run_pse_search(
        X1_tr, y1_tr, ["M", "e"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Sin", "Cos"],
        n_layers=2, top_k=6, device="cpu",
    )
    print(f"  [PSE F8.1] BB done ({bb1['elapsed_sec']}s, n_enum={bb1['n_expressions_enumerated']})", flush=True)
    # Agent + PSE on atomic (a, p) -> D = p / (E - M)
    Z1_tr, M1_tr, p1_tr = phi_f81_features(X1_tr)
    D1_tr = p1_tr / (y1_tr - M1_tr)
    ag1_u = run_pse_search(
        Z1_tr, D1_tr, ["a", "p"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Sqrt"],
        extra_tokens=["a*a", "p*p"],
        n_layers=2, top_k=6, device="cpu",
    )
    print(f"  [PSE F8.1] Agent Uniform done ({ag1_u['elapsed_sec']}s, n_enum={ag1_u['n_expressions_enumerated']})", flush=True)
    # Active minimax Round 2 for Agent + PSE
    cands1 = []
    for sv in ag1_u["top_survivors"][:5]:
        ex = sv["expr"]
        def _mk1(e_s=ex):
            def _p(Xq):
                Zq, Mq, pq = phi_f81_features(Xq)
                Dv = eval_sympy_expr(e_s, Zq, ["a", "p"])
                return Mq + pq / Dv
            return _p
        cands1.append(_mk1())
    X1_am, y1_am = active_minimax_sample(
        oracle_f81_kepler_elliptic,
        lambda n: sample_f81(n, seed=102, interior_only=True),
        cands1, n_select=120, n_pool=6000, probe_ground_truth=350,
    )
    X1_r2 = np.vstack([X1_tr[:140], X1_am])
    y1_r2 = np.concatenate([y1_tr[:140], y1_am])
    Z1_r2, M1_r2, p1_r2 = phi_f81_features(X1_r2)
    D1_r2 = p1_r2 / (y1_r2 - M1_r2)
    ag1_am = run_pse_search(
        Z1_r2, D1_r2, ["a", "p"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Sqrt"],
        extra_tokens=["a*a", "p*p"],
        n_layers=2, top_k=6, device="cpu",
    )
    print(f"  [PSE F8.1] Agent Active Minimax done ({ag1_am['elapsed_sec']}s)", flush=True)
    out["F8.1"] = {"blackbox_pse": bb1, "agent_pse_uniform": ag1_u, "agent_pse_active_minimax": ag1_am}

    # ----- F8.2 Hyperbolic Escape Kepler -----
    print("[PSE] F8.2 Hyperbolic Escape Kepler ...", flush=True)
    X2_tr = sample_f82(240, seed=201, interior_only=True)
    y2_tr = oracle_f82_kepler_hyperbolic(X2_tr)
    bb2 = run_pse_search(
        X2_tr, y2_tr, ["M", "e"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Log", "Sqrt"],
        n_layers=2, top_k=6, device="cpu",
    )
    print(f"  [PSE F8.2] BB done ({bb2['elapsed_sec']}s, n_enum={bb2['n_expressions_enumerated']})", flush=True)
    Z2_tr, L2_tr = phi_f82_features(X2_tr)
    # Target ratio R = H / L on atomic (u, v, w, L)
    R2_tr = y2_tr / L2_tr
    ag2_u = run_pse_search(
        Z2_tr, R2_tr, ["u", "v", "w", "L"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Sqrt"],
        n_layers=2, top_k=6, device="cpu",
    )
    print(f"  [PSE F8.2] Agent Uniform done ({ag2_u['elapsed_sec']}s, n_enum={ag2_u['n_expressions_enumerated']})", flush=True)
    cands2 = []
    for sv in ag2_u["top_survivors"][:5]:
        ex = sv["expr"]
        def _mk2(e_s=ex):
            def _p(Xq):
                Zq, Lq = phi_f82_features(Xq)
                return Lq * eval_sympy_expr(e_s, Zq, ["u", "v", "w", "L"])
            return _p
        cands2.append(_mk2())
    X2_am, y2_am = active_minimax_sample(
        oracle_f82_kepler_hyperbolic,
        lambda n: sample_f82(n, seed=202, interior_only=True),
        cands2, n_select=120, n_pool=6000, probe_ground_truth=350,
    )
    X2_r2 = np.vstack([X2_tr[:140], X2_am])
    y2_r2 = np.concatenate([y2_tr[:140], y2_am])
    Z2_r2, L2_r2 = phi_f82_features(X2_r2)
    ag2_am = run_pse_search(
        Z2_r2, y2_r2 / L2_r2, ["u", "v", "w", "L"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Sqrt"],
        n_layers=2, top_k=6, device="cpu",
    )
    print(f"  [PSE F8.2] Agent Active Minimax done ({ag2_am['elapsed_sec']}s)", flush=True)
    out["F8.2"] = {"blackbox_pse": bb2, "agent_pse_uniform": ag2_u, "agent_pse_active_minimax": ag2_am}

    # ----- F8.3 Fresnel Auxiliary f(x), g(x) -----
    print("[PSE] F8.3 Fresnel Auxiliary f(x), g(x) ...", flush=True)
    X3_tr = sample_f83(240, seed=301)
    f3_tr, g3_tr = oracle_f83_fresnel_fg(X3_tr[:, 0])
    bb3_f = run_pse_search(
        X3_tr, f3_tr, ["x"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity"],
        extra_tokens=["x*x"],
        n_layers=2, top_k=6, device="cpu",
    )
    bb3_g = run_pse_search(
        X3_tr, g3_tr, ["x"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity"],
        extra_tokens=["x*x"],
        n_layers=2, top_k=6, device="cpu",
    )
    Z3_tr, s3_tr = phi_f83_features(X3_tr)
    hf3_tr = f3_tr / s3_tr
    hg3_tr = g3_tr / (s3_tr ** 3)
    ag3f_u = run_pse_search(
        Z3_tr, hf3_tr, ["s"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity"],
        extra_tokens=["s*s", "s*s*s"],
        n_layers=2, top_k=6, device="cpu",
    )
    ag3g_u = run_pse_search(
        Z3_tr, hg3_tr, ["s"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity"],
        extra_tokens=["s*s", "s*s*s"],
        n_layers=2, top_k=6, device="cpu",
    )
    cands3f = []
    for sv in ag3f_u["top_survivors"][:5]:
        ex = sv["expr"]
        def _mk3f(e_s=ex):
            def _p(Xq):
                Zq, sq = phi_f83_features(Xq)
                return sq * eval_sympy_expr(e_s, Zq, ["s"])
            return _p
        cands3f.append(_mk3f())
    X3f_am, f3_am = active_minimax_sample(
        oracle_f83_f, lambda n: sample_f83(n, seed=302), cands3f, n_select=120, n_pool=6000, probe_ground_truth=350
    )
    X3f_r2 = np.vstack([X3_tr[:140], X3f_am])
    Z3f_r2, s3f_r2 = phi_f83_features(X3f_r2)
    ag3f_am = run_pse_search(
        Z3f_r2, np.concatenate([f3_tr[:140], f3_am]) / s3f_r2, ["s"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity"],
        extra_tokens=["s*s", "s*s*s"],
        n_layers=2, top_k=6, device="cpu",
    )
    cands3g = []
    for sv in ag3g_u["top_survivors"][:5]:
        ex = sv["expr"]
        def _mk3g(e_s=ex):
            def _p(Xq):
                Zq, sq = phi_f83_features(Xq)
                return (sq ** 3) * eval_sympy_expr(e_s, Zq, ["s"])
            return _p
        cands3g.append(_mk3g())
    X3g_am, g3_am = active_minimax_sample(
        oracle_f83_g, lambda n: sample_f83(n, seed=303), cands3g, n_select=120, n_pool=6000, probe_ground_truth=350
    )
    X3g_r2 = np.vstack([X3_tr[:140], X3g_am])
    Z3g_r2, s3g_r2 = phi_f83_features(X3g_r2)
    ag3g_am = run_pse_search(
        Z3g_r2, np.concatenate([g3_tr[:140], g3_am]) / (s3g_r2 ** 3), ["s"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity"],
        extra_tokens=["s*s", "s*s*s"],
        n_layers=2, top_k=6, device="cpu",
    )
    print(f"  [PSE F8.3] f & g done", flush=True)
    out["F8.3"] = {
        "blackbox_pse_f": bb3_f,
        "blackbox_pse_g": bb3_g,
        "agent_pse_uniform_f": ag3f_u,
        "agent_pse_active_minimax_f": ag3f_am,
        "agent_pse_uniform_g": ag3g_u,
        "agent_pse_active_minimax_g": ag3g_am,
    }

    # ----- F8.4 Modified Bessel e^-x I0(x) -----
    print("[PSE] F8.4 Modified Bessel e^-x I0(x) ...", flush=True)
    X4_tr = sample_f84(240, seed=401)
    y4_tr = oracle_f84_bessel_i0e(X4_tr)
    bb4 = run_pse_search(
        X4_tr, y4_tr, ["x"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Sqrt"],
        n_layers=2, top_k=6, device="cpu",
    )
    Z4_tr, w4_tr, sw4_tr = phi_f84_features(X4_tr)
    H4_tr = y4_tr / sw4_tr
    ag4_u = run_pse_search(
        Z4_tr, H4_tr, ["w"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity"],
        extra_tokens=["w*w", "w*w*w"],
        n_layers=2, top_k=6, device="cpu",
    )
    cands4 = []
    for sv in ag4_u["top_survivors"][:5]:
        ex = sv["expr"]
        def _mk4(e_s=ex):
            def _p(Xq):
                Zq, wq, swq = phi_f84_features(Xq)
                return swq * eval_sympy_expr(e_s, Zq, ["w"])
            return _p
        cands4.append(_mk4())
    X4_am, y4_am = active_minimax_sample(
        oracle_f84_bessel_i0e, lambda n: sample_f84(n, seed=402), cands4, n_select=120, n_pool=6000, probe_ground_truth=350
    )
    X4_r2 = np.vstack([X4_tr[:140], X4_am])
    Z4_r2, w4_r2, sw4_r2 = phi_f84_features(X4_r2)
    ag4_am = run_pse_search(
        Z4_r2, np.concatenate([y4_tr[:140], y4_am]) / sw4_r2, ["w"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity"],
        extra_tokens=["w*w", "w*w*w"],
        n_layers=2, top_k=6, device="cpu",
    )
    print(f"  [PSE F8.4] done", flush=True)
    out["F8.4"] = {"blackbox_pse": bb4, "agent_pse_uniform": ag4_u, "agent_pse_active_minimax": ag4_am}

    out["elapsed_sec"] = round(time.perf_counter() - t_start, 2)
    PSE_CACHE.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[PSE] Completed all 4 tasks in {out['elapsed_sec']}s -> {PSE_CACHE}")
    return out


# ============================================================================
# 5. PHASE 2: Isolated PySR 2.7.3 Discovery (JULIA_NUM_THREADS=2, no torch!)
# ============================================================================
def _extract_pysr_pareto(model, var_names: List[str]) -> List[Dict[str, Any]]:
    rows = []
    df = model.equations_
    if df is None or len(df) == 0:
        return rows
    for _, r in df.iterrows():
        try:
            expr = str(r["sympy_format"])
            rows.append({
                "complexity": int(r["complexity"]),
                "loss": float(r["loss"]),
                "expr": expr,
            })
        except Exception:
            pass
    return rows


def _fit_pysr(
    X: np.ndarray,
    y: np.ndarray,
    var_names: List[str],
    binary_ops: List[str],
    unary_ops: List[str],
    maxsize: int = 24,
    niterations: int = 75,
    populations: int = 14,
    population_size: int = 38,
    nested_constraints: Optional[Dict[str, Dict[str, int]]] = None,
    timeout_in_seconds: int = 45,
    parsimony: float = 1e-10,
    weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    from pysr import PySRRegressor

    t0 = time.perf_counter()
    model = PySRRegressor(
        niterations=niterations,
        populations=populations,
        population_size=population_size,
        maxsize=maxsize,
        binary_operators=binary_ops,
        unary_operators=unary_ops,
        nested_constraints=nested_constraints,
        elementwise_loss="L2DistLoss()",
        parsimony=parsimony,
        optimizer_iterations=12,
        optimizer_nrestarts=3,
        verbosity=0,
        progress=False,
        temp_equation_file=True,
        delete_tempfiles=True,
        deterministic=False,
        timeout_in_seconds=timeout_in_seconds,
        turbo=True,
    )
    if weights is not None:
        w_norm = np.asarray(weights, dtype=np.float64)
        w_norm = w_norm / max(float(np.mean(w_norm)), 1e-15)
        model.fit(X, y, weights=w_norm, variable_names=var_names)
    else:
        model.fit(X, y, variable_names=var_names)
    pareto = _extract_pysr_pareto(model, var_names)
    return {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "pareto": pareto,
    }


def run_phase_pysr() -> Dict[str, Any]:
    os.environ["JULIA_NUM_THREADS"] = "2"
    t_start = time.perf_counter()
    out: Dict[str, Any] = {}

    # ----- F8.1 Elliptic Kepler -----
    print("[PySR] F8.1 Elliptic Kepler ...")
    X1_tr = sample_f81(500, seed=101, interior_only=True)
    y1_tr = oracle_f81_kepler_elliptic(X1_tr)
    bb1 = _fit_pysr(
        X1_tr, y1_tr, ["M", "e"],
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["sin", "cos", "sqrt"],
        maxsize=22, niterations=50, timeout_in_seconds=35,
    )
    Z1_tr, M1_tr, p1_tr = phi_f81_features(X1_tr)
    D1_tr = p1_tr / (y1_tr - M1_tr)
    w1_tr = (((y1_tr - M1_tr) ** 2) / np.maximum(p1_tr, 1e-6)) ** 2
    ag1_u = _fit_pysr(
        Z1_tr, D1_tr, ["a", "p"],
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["sqrt", "square"],
        maxsize=26, niterations=80,
        nested_constraints={"sqrt": {"sqrt": 0}, "square": {"square": 1}},
        timeout_in_seconds=45,
        weights=w1_tr,
    )
    cands1 = []
    for row in ag1_u["pareto"][-5:]:
        ex = row["expr"]
        def _mk1(e_s=ex):
            def _p(Xq):
                Zq, Mq, pq = phi_f81_features(Xq)
                return Mq + pq / eval_sympy_expr(e_s, Zq, ["a", "p"])
            return _p
        cands1.append(_mk1())
    X1_am, y1_am = active_minimax_sample(
        oracle_f81_kepler_elliptic,
        lambda n: sample_f81(n, seed=102, interior_only=True),
        cands1, n_select=300, n_pool=12000, probe_ground_truth=600,
    )
    X1_r2 = np.vstack([X1_tr[:350], X1_am])
    y1_r2 = np.concatenate([y1_tr[:350], y1_am])
    Z1_r2, M1_r2, p1_r2 = phi_f81_features(X1_r2)
    w1_r2 = (((y1_r2 - M1_r2) ** 2) / np.maximum(p1_r2, 1e-6)) ** 2
    ag1_am = _fit_pysr(
        Z1_r2, p1_r2 / (y1_r2 - M1_r2), ["a", "p"],
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["sqrt", "square"],
        maxsize=28, niterations=95,
        nested_constraints={"sqrt": {"sqrt": 0}, "square": {"square": 1}},
        timeout_in_seconds=55,
        weights=w1_r2,
    )
    out["F8.1"] = {"blackbox_pysr": bb1, "agent_pysr_uniform": ag1_u, "agent_pysr_active_minimax": ag1_am}

    # ----- F8.2 Hyperbolic Escape Kepler -----
    print("[PySR] F8.2 Hyperbolic Escape Kepler ...")
    X2_tr = sample_f82(500, seed=201, interior_only=True)
    y2_tr = oracle_f82_kepler_hyperbolic(X2_tr)
    bb2 = _fit_pysr(
        X2_tr, y2_tr, ["M", "e"],
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["log", "sqrt"],
        maxsize=22, niterations=50, timeout_in_seconds=35,
    )
    Z2_tr, L2_tr = phi_f82_features(X2_tr)
    R2_tr = y2_tr / L2_tr
    ag2_u = _fit_pysr(
        Z2_tr, R2_tr, ["u", "v", "w", "L"],
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["sqrt", "square"],
        maxsize=26, niterations=85,
        nested_constraints={"sqrt": {"sqrt": 0}, "square": {"square": 1}},
        timeout_in_seconds=50,
        weights=L2_tr ** 2,
    )
    cands2 = []
    for row in ag2_u["pareto"][-5:]:
        ex = row["expr"]
        def _mk2(e_s=ex):
            def _p(Xq):
                Zq, Lq = phi_f82_features(Xq)
                return Lq * eval_sympy_expr(e_s, Zq, ["u", "v", "w", "L"])
            return _p
        cands2.append(_mk2())
    X2_am, y2_am = active_minimax_sample(
        oracle_f82_kepler_hyperbolic,
        lambda n: sample_f82(n, seed=202, interior_only=True),
        cands2, n_select=300, n_pool=12000, probe_ground_truth=600,
    )
    X2_r2 = np.vstack([X2_tr[:350], X2_am])
    y2_r2 = np.concatenate([y2_tr[:350], y2_am])
    Z2_r2, L2_r2 = phi_f82_features(X2_r2)
    ag2_am = _fit_pysr(
        Z2_r2, y2_r2 / L2_r2, ["u", "v", "w", "L"],
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["sqrt", "square"],
        maxsize=30, niterations=105,
        nested_constraints={"sqrt": {"sqrt": 0}, "square": {"square": 1}},
        timeout_in_seconds=55,
        weights=L2_r2 ** 2,
    )
    # Exact Jacobian-weighted w/D formulation and L + u*g residual formulation
    D2_r2 = Z2_r2[:, 2] / y2_r2
    w2_wdiv = ((y2_r2 ** 2) / np.maximum(Z2_r2[:, 2], 1e-6)) ** 2
    ag2_wdiv = _fit_pysr(
        Z2_r2, D2_r2, ["u", "v", "w", "L"],
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["sqrt", "square"],
        maxsize=30, niterations=105,
        nested_constraints={"sqrt": {"sqrt": 0}, "square": {"square": 1}},
        timeout_in_seconds=55,
        weights=w2_wdiv,
    )
    gres2_r2 = (y2_r2 - L2_r2) / Z2_r2[:, 0]
    ag2_lres = _fit_pysr(
        Z2_r2, gres2_r2, ["u", "v", "w", "L"],
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["sqrt", "square"],
        maxsize=30, niterations=105,
        nested_constraints={"sqrt": {"sqrt": 0}, "square": {"square": 1}},
        timeout_in_seconds=55,
        weights=Z2_r2[:, 0] ** 2,
    )
    out["F8.2"] = {
        "blackbox_pysr": bb2,
        "agent_pysr_uniform": ag2_u,
        "agent_pysr_active_minimax": ag2_am,
        "agent_pysr_wdiv_minimax": ag2_wdiv,
        "agent_pysr_lres_minimax": ag2_lres,
    }

    # ----- F8.3 Fresnel Auxiliary f(x), g(x) -----
    print("[PySR] F8.3 Fresnel Auxiliary f(x), g(x) ...")
    X3_tr = sample_f83(500, seed=301)
    f3_tr, g3_tr = oracle_f83_fresnel_fg(X3_tr[:, 0])
    bb3_f = _fit_pysr(
        X3_tr, f3_tr, ["x"],
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["square"],
        maxsize=22, niterations=50, timeout_in_seconds=35,
    )
    bb3_g = _fit_pysr(
        X3_tr, g3_tr, ["x"],
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["square"],
        maxsize=22, niterations=50, timeout_in_seconds=35,
    )
    Z3_tr, s3_tr = phi_f83_features(X3_tr)
    ag3f_u = _fit_pysr(
        Z3_tr, f3_tr / s3_tr, ["s"],
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["square", "inv"],
        maxsize=26, niterations=90,
        nested_constraints={"square": {"square": 0}, "inv": {"inv": 0}},
        timeout_in_seconds=45,
    )
    ag3g_u = _fit_pysr(
        Z3_tr, g3_tr / (s3_tr ** 3), ["s"],
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["square", "inv"],
        maxsize=26, niterations=90,
        nested_constraints={"square": {"square": 0}, "inv": {"inv": 0}},
        timeout_in_seconds=45,
    )
    cands3f = []
    for row in ag3f_u["pareto"][-5:]:
        ex = row["expr"]
        def _mk3f(e_s=ex):
            def _p(Xq):
                Zq, sq = phi_f83_features(Xq)
                return sq * eval_sympy_expr(e_s, Zq, ["s"])
            return _p
        cands3f.append(_mk3f())
    X3f_am, f3_am = active_minimax_sample(
        oracle_f83_f, lambda n: sample_f83(n, seed=302), cands3f, n_select=300, n_pool=10000, probe_ground_truth=600
    )
    X3f_r2 = np.vstack([X3_tr[:350], X3f_am])
    Z3f_r2, s3f_r2 = phi_f83_features(X3f_r2)
    f3_r2 = np.concatenate([f3_tr[:350], f3_am])
    ag3f_am = _fit_pysr(
        Z3f_r2, f3_r2 / s3f_r2, ["s"],
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["square", "inv"],
        maxsize=28, niterations=120,
        nested_constraints={"square": {"square": 0}, "inv": {"inv": 0}},
        timeout_in_seconds=55,
    )
    # Also test reciprocal form f(x) = s / D_f(s) where D_f(s) in [2, pi] is smooth & strictly positive
    ag3f_rec = _fit_pysr(
        Z3f_r2, s3f_r2 / f3_r2, ["s"],
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["square", "inv"],
        maxsize=28, niterations=120,
        nested_constraints={"square": {"square": 0}, "inv": {"inv": 0}},
        timeout_in_seconds=55,
    )
    cands3g = []
    for row in ag3g_u["pareto"][-5:]:
        ex = row["expr"]
        def _mk3g(e_s=ex):
            def _p(Xq):
                Zq, sq = phi_f83_features(Xq)
                return (sq ** 3) * eval_sympy_expr(e_s, Zq, ["s"])
            return _p
        cands3g.append(_mk3g())
    X3g_am, g3_am = active_minimax_sample(
        oracle_f83_g, lambda n: sample_f83(n, seed=303), cands3g, n_select=300, n_pool=10000, probe_ground_truth=600
    )
    X3g_r2 = np.vstack([X3_tr[:350], X3g_am])
    Z3g_r2, s3g_r2 = phi_f83_features(X3g_r2)
    ag3g_am = _fit_pysr(
        Z3g_r2, np.concatenate([g3_tr[:350], g3_am]) / (s3g_r2 ** 3), ["s"],
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["square", "inv"],
        maxsize=28, niterations=120,
        nested_constraints={"square": {"square": 0}, "inv": {"inv": 0}},
        timeout_in_seconds=55,
    )
    out["F8.3"] = {
        "blackbox_pysr_f": bb3_f,
        "blackbox_pysr_g": bb3_g,
        "agent_pysr_uniform_f": ag3f_u,
        "agent_pysr_active_minimax_f": ag3f_am,
        "agent_pysr_recip_minimax_f": ag3f_rec,
        "agent_pysr_uniform_g": ag3g_u,
        "agent_pysr_active_minimax_g": ag3g_am,
    }

    # ----- F8.4 Modified Bessel e^-x I0(x) -----
    print("[PySR] F8.4 Modified Bessel e^-x I0(x) ...")
    X4_tr = sample_f84(500, seed=401)
    y4_tr = oracle_f84_bessel_i0e(X4_tr)
    bb4 = _fit_pysr(
        X4_tr, y4_tr, ["x"],
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["sqrt", "square"],
        maxsize=22, niterations=50, timeout_in_seconds=35,
    )
    Z4_tr, w4_tr, sw4_tr = phi_f84_features(X4_tr)
    ag4_u = _fit_pysr(
        Z4_tr, y4_tr / sw4_tr, ["w"],
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["square", "inv"],
        maxsize=26, niterations=90,
        nested_constraints={"square": {"square": 0}, "inv": {"inv": 0}},
        timeout_in_seconds=45,
    )
    cands4 = []
    for row in ag4_u["pareto"][-5:]:
        ex = row["expr"]
        def _mk4(e_s=ex):
            def _p(Xq):
                Zq, wq, swq = phi_f84_features(Xq)
                return swq * eval_sympy_expr(e_s, Zq, ["w"])
            return _p
        cands4.append(_mk4())
    X4_am, y4_am = active_minimax_sample(
        oracle_f84_bessel_i0e, lambda n: sample_f84(n, seed=402), cands4, n_select=300, n_pool=10000, probe_ground_truth=600
    )
    X4_r2 = np.vstack([X4_tr[:350], X4_am])
    Z4_r2, w4_r2, sw4_r2 = phi_f84_features(X4_r2)
    ag4_am = _fit_pysr(
        Z4_r2, np.concatenate([y4_tr[:350], y4_am]) / sw4_r2, ["w"],
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["square", "inv"],
        maxsize=28, niterations=120,
        nested_constraints={"square": {"square": 0}, "inv": {"inv": 0}},
        timeout_in_seconds=55,
    )
    out["F8.4"] = {"blackbox_pysr": bb4, "agent_pysr_uniform": ag4_u, "agent_pysr_active_minimax": ag4_am}

    out["elapsed_sec"] = round(time.perf_counter() - t_start, 2)
    PYSR_CACHE.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[PySR] Completed all 4 tasks in {out['elapsed_sec']}s -> {PYSR_CACHE}")
    return out


# ============================================================================
# 6. PHASE 3: Unified Evaluation, All Mandatory Baselines & Interval Certification
# ============================================================================
def _fit_poly_2d(X_tr: np.ndarray, y_tr: np.ndarray, deg: int = 3):
    x1, x2 = X_tr[:, 0], X_tr[:, 1]
    cols = []
    powers = []
    for i in range(deg + 1):
        for j in range(deg + 1 - i):
            cols.append((x1 ** i) * (x2 ** j))
            powers.append((i, j))
    A = np.column_stack(cols)
    coef, _, _, _ = np.linalg.lstsq(A, y_tr, rcond=None)
    def _pred(Xq):
        Xq = np.asarray(Xq)
        dt = Xq.dtype
        out = np.zeros(len(Xq), dtype=dt)
        for c, (i, j) in zip(coef, powers):
            out = out + dt.type(c) * (Xq[:, 0] ** i) * (Xq[:, 1] ** j)
        return out
    return _pred, len(powers) * 3


def _fit_pade_1d(x_tr: np.ndarray, y_tr: np.ndarray, deg_p: int = 3, deg_q: int = 3):
    """Equal-budget 1D rational Padé fit P(x) / (1 + Q(x)) with positive denominator penalty."""
    x_tr = x_tr.reshape(-1)
    def _eval(th, xq):
        p = np.zeros_like(xq)
        for k in range(deg_p + 1):
            p = p + th[k] * (xq ** k)
        q = np.ones_like(xq)
        for k in range(1, deg_q + 1):
            q = q + (th[deg_p + k] ** 2) * (xq ** k)
        return p / q
    th0 = np.zeros(deg_p + deg_q + 1)
    th0[0] = float(y_tr[0])
    th0[deg_p + 1:] = 0.5
    sol = opt.least_squares(lambda th: _eval(th, x_tr) - y_tr, th0, method="trf", max_nfev=300)
    th_opt = sol.x
    def _pred(Xq):
        xq = np.asarray(Xq).reshape(-1)
        dt = xq.dtype
        p = np.zeros_like(xq, dtype=dt)
        for k in range(deg_p + 1):
            p = p + dt.type(th_opt[k]) * (xq ** k)
        q = np.ones_like(xq, dtype=dt)
        for k in range(1, deg_q + 1):
            q = q + dt.type(th_opt[deg_p + k] ** 2) * (xq ** k)
        return p / q
    alu = 2 * (deg_p + deg_q) + 4
    return _pred, alu, th_opt


def _select_best_certified(
    expr_list: List[str],
    var_names: List[str],
    reconstruct_fn_typed: Callable[[np.ndarray, str, Any], np.ndarray],
    X_tr: np.ndarray,
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    reconstruct_from_val: Callable[[np.ndarray, np.ndarray], np.ndarray],
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_stress: np.ndarray,
    bounds: Tuple[float, float],
    alu_fn: Callable[[str], int],
    iv_cert_fn: Callable[[str], Dict[str, Any]],
    polish: bool = True,
    max_alu: int = 85,
) -> Dict[str, Any]:
    """
    Evaluate all candidate expressions from a Pareto front / survivor list:
    - optionally polish constants directly on the physical target,
    - audit fp64 & fp32 PSNR, boundary stress, and mpmath.iv zero-pole certificate,
    - return the highest-PSNR strictly certified zero-pole expression within ALU budget,
      plus full Pareto summary.
    """
    evaluated = []
    seen = set()
    for raw_ex in expr_list:
        if not raw_ex or raw_ex in seen:
            continue
        seen.add(raw_ex)
        candidates_to_try = [raw_ex]
        if polish:
            pol_ex, _ = polish_expr_on_physical_target(
                raw_ex, var_names, Z_tr, reconstruct_from_val, X_tr, y_tr, max_nfev=80
            )
            if pol_ex != raw_ex:
                candidates_to_try.append(pol_ex)

        for ex in candidates_to_try:
            try:
                alu = alu_fn(ex)
            except Exception:
                continue
            if alu > max_alu:
                continue
            ev = evaluate_candidate(
                lambda Xq, e_s=ex: reconstruct_fn_typed(Xq, e_s, np.float64),
                X_test, y_test,
                X_boundary_stress=X_stress,
                valid_output_bounds=bounds,
                pred_fn_fp32=lambda Xq, e_s=ex: reconstruct_fn_typed(Xq, e_s, np.float32),
            )
            if not ev.get("valid") or not ev.get("pole_free"):
                continue
            evaluated.append({
                "expr": ex,
                "alu": int(alu),
                "metrics": ev,
            })

    # Sort by fp64 PSNR descending, run mpmath.iv certification on top candidates until certified winner found
    evaluated.sort(key=lambda d: (d["metrics"]["psnr_fp64_db"], -d["alu"]), reverse=True)
    certified_list = []
    for item in evaluated[:12]:
        try:
            cert = iv_cert_fn(item["expr"])
        except Exception as exc:
            cert = {"certified_pole_free": False, "error": str(exc)}
        item["interval_certificate"] = cert
        if cert.get("certified_pole_free"):
            certified_list.append(item)

    if certified_list:
        best = certified_list[0]
    elif evaluated:
        best = evaluated[0]
    else:
        best = {"expr": "FAILED", "alu": 0, "metrics": {"valid": False, "psnr_fp64_db": -999.0}, "interval_certificate": {"certified_pole_free": False}}

    # Build compact Pareto table (unique ALU frontier)
    pareto_by_alu: Dict[int, Dict[str, Any]] = {}
    for item in certified_list:
        a = item["alu"]
        if a not in pareto_by_alu or item["metrics"]["psnr_fp64_db"] > pareto_by_alu[a]["metrics"]["psnr_fp64_db"]:
            pareto_by_alu[a] = item
    pareto_front = []
    best_so_far = -1e9
    for a in sorted(pareto_by_alu.keys()):
        it = pareto_by_alu[a]
        if it["metrics"]["psnr_fp64_db"] > best_so_far + 0.1:
            best_so_far = it["metrics"]["psnr_fp64_db"]
            pareto_front.append({
                "alu": it["alu"],
                "expr": it["expr"],
                "psnr_fp64_db": it["metrics"]["psnr_fp64_db"],
                "psnr_fp32_db": it["metrics"]["psnr_fp32_db"],
                "linf_fp64": it["metrics"]["linf_fp64"],
                "certified_pole_free": True,
            })

    return {"best": best, "pareto_certified": pareto_front}


def run_phase_eval() -> Dict[str, Any]:
    pse_data = json.loads(PSE_CACHE.read_text(encoding="utf-8"))
    pysr_data = json.loads(PYSR_CACHE.read_text(encoding="utf-8"))
    results: Dict[str, Any] = {
        "family_id": "F8",
        "family_name": "Celestial Kepler & Wave-Diffraction Transcendentals",
        "benchmark": "WorldLoop-Bench-32",
        "hardware_alu_weights": {"add/sub/mul": 1, "div": 4, "sqrt": 4, "transc": 8, "pow": 12},
        "tasks": {},
    }

    # =========================================================================
    # TASK F8.1: Elliptic Kepler solveKepler(M, e)
    # =========================================================================
    print("[EVAL] F8.1 Elliptic Kepler ...")
    X1_test = sample_f81(4000, seed=901, interior_only=False)
    y1_test = oracle_f81_kepler_elliptic(X1_test)
    # Dense boundary stress grid including exact M=0, M=pi, e=0, e=0.92, grazing small M
    m_b1 = np.concatenate([[0.0, 1e-8, 1e-5, 1e-3, np.pi - 1e-5, np.pi - 1e-8, np.pi], np.linspace(0.0, np.pi, 40)])
    e_b1 = np.concatenate([[0.0, 1e-6, 0.5, 0.85, 0.90, 0.92], np.linspace(0.0, 0.92, 20)])
    MM1, EE1 = np.meshgrid(m_b1, e_b1)
    X1_stress = np.column_stack([MM1.ravel(), EE1.ravel()])

    # Sufficiency gate (N=25000 uniform interior for accurate 2D k-NN density)
    rng_suf1 = np.random.default_rng(911)
    X1_suf = np.column_stack([rng_suf1.uniform(1e-3, np.pi - 1e-3, 25000), rng_suf1.uniform(1e-3, 0.92, 25000)])
    y1_suf = oracle_f81_kepler_elliptic(X1_suf)
    Z1_suf, M1_suf, p1_suf = phi_f81_features(X1_suf)
    D1_suf = p1_suf / (y1_suf - M1_suf)
    suf1_pass = check_invariant_sufficiency(Z1_suf, D1_suf, min_psnr_db=55.0)
    suf1_fail = check_invariant_sufficiency(Z1_suf[:, 0], D1_suf, min_psnr_db=55.0)

    # Original World-Code 1: j10leblanc/EERS2Simulation (up to 40 Newton steps from Danby starter)
    def worldcode_j10leblanc(X):
        X = np.asarray(X)
        dt = X.dtype
        M, e = X[:, 0], X[:, 1]
        E = M + dt.type(0.85) * e * np.where(np.sin(M) >= 0, dt.type(1.0), dt.type(-1.0))
        E = np.where(M == 0, dt.type(0.0), np.where(M >= dt.type(np.pi), dt.type(np.pi), E))
        for _ in range(40):
            dE = (E - e * np.sin(E) - M) / (dt.type(1.0) - e * np.cos(E))
            E = E - dE
            if np.max(np.abs(dE)) < (1e-13 if dt == np.float64 else 1e-6):
                break
        return E

    # Measure empirical iteration count for j10leblanc
    iters_j10 = []
    for mi, ei in X1_test[:1000]:
        E = mi + 0.85 * ei * (1.0 if math.sin(mi) >= 0 else -1.0)
        if mi == 0.0: E = 0.0
        k_done = 0
        for k in range(1, 41):
            dE = (E - ei * math.sin(E) - mi) / (1.0 - ei * math.cos(E))
            E -= dE
            k_done = k
            if abs(dE) < 1e-13:
                break
        iters_j10.append(k_done)
    avg_it_j10 = float(np.mean(iters_j10))
    max_it_j10 = int(np.max(iters_j10))

    # Original World-Code 2: pbseiya/solar-system-3d (5-step Newton from M + e*sin(M))
    def worldcode_pbseiya_newton5(X):
        X = np.asarray(X)
        dt = X.dtype
        M, e = X[:, 0], X[:, 1]
        E = M + e * np.sin(M)
        for _ in range(5):
            E = E - (E - e * np.sin(E) - M) / (dt.type(1.0) - e * np.cos(E))
        return E

    # 1-step Halley from M (1 sin + 1 cos, no nested trigs)
    def halley1_from_M(X):
        X = np.asarray(X)
        dt = X.dtype
        M, e = X[:, 0], X[:, 1]
        s, c = np.sin(M), np.cos(M)
        f0 = -e * s
        f1 = dt.type(1.0) - e * c
        f2 = e * s
        return M - dt.type(2.0) * f0 * f1 / (dt.type(2.0) * f1 * f1 - f0 * f2)

    # 1-step Halley from E0 = M + e*sin(M) (nested trigs!)
    def halley1_nested(X):
        X = np.asarray(X)
        dt = X.dtype
        M, e = X[:, 0], X[:, 1]
        E0 = M + e * np.sin(M)
        s, c = np.sin(E0), np.cos(E0)
        f0 = E0 - e * s - M
        f1 = dt.type(1.0) - e * c
        f2 = e * s
        return E0 - dt.type(2.0) * f0 * f1 / (dt.type(2.0) * f1 * f1 - f0 * f2)

    # Markley (1995) starter & full solver
    def markley_starter(X):
        X = np.asarray(X)
        dt = X.dtype
        M, e = X[:, 0], X[:, 1]
        pi_v = dt.type(np.pi)
        pi2 = pi_v * pi_v
        alpha = (dt.type(3.0) * pi2 + dt.type(1.6) * pi_v * (pi_v - np.abs(M)) / (dt.type(1.0) + e)) / (pi2 - dt.type(6.0))
        d = dt.type(3.0) * (dt.type(1.0) - e) + alpha * e
        M2 = M * M
        q = dt.type(2.0) * alpha * d * (dt.type(1.0) - e) - M2
        r = dt.type(3.0) * alpha * d * (d - dt.type(1.0) + e) * M + M2 * M
        q2 = q * q
        w = np.power(np.abs(r) + np.sqrt(np.maximum(q2 * q + r * r, dt.type(0.0))), dt.type(2.0 / 3.0))
        denom = np.where(w * w + w * q + q2 == 0, dt.type(1.0), w * w + w * q + q2)
        E1 = (dt.type(2.0) * r * w / denom + M) / d
        return np.where(M == 0, dt.type(0.0), E1)

    def markley_full(X):
        X = np.asarray(X)
        dt = X.dtype
        M, e = X[:, 0], X[:, 1]
        E1 = markley_starter(X)
        f0 = E1 - e * np.sin(E1) - M
        f1 = dt.type(1.0) - e * np.cos(E1)
        f2 = e * np.sin(E1)
        f3 = e * np.cos(E1)
        d3 = -f0 / (f1 - dt.type(0.5) * f0 * f2 / f1)
        d4 = -f0 / (f1 + dt.type(0.5) * d3 * f2 + dt.type(1.0 / 6.0) * d3 * d3 * f3)
        d5 = -f0 / (f1 + dt.type(0.5) * d4 * f2 + dt.type(1.0 / 6.0) * d4 * d4 * f3 - dt.type(1.0 / 24.0) * (d4 ** 3) * f2)
        return E1 + d5

    # Equal-budget 2D polynomial baseline
    X1_tr = sample_f81(600, seed=101, interior_only=True)
    y1_tr = oracle_f81_kepler_elliptic(X1_tr)
    poly1_fn, poly1_alu = _fit_poly_2d(X1_tr, y1_tr, deg=4)

    # LLM-SR baseline: parametric quadratic-root ansatz E = M + p / (c0*a + sqrt(c1*a^2 + c2*p^2 + c3*a*p))
    Z1_tr, M1_tr, p1_tr = phi_f81_features(X1_tr)
    def _llmsr1_eval(th, Xq):
        Zq, Mq, pq = phi_f81_features(Xq, dtype=Xq.dtype)
        dt = Xq.dtype
        a, p = Zq[:, 0], Zq[:, 1]
        D = dt.type(th[0]) * a + np.sqrt(
            dt.type(th[1] ** 2) * a * a + dt.type(th[2] ** 2) * p * p + dt.type(th[3]) * a * p + dt.type(th[4] ** 2) * p * p * p
        )
        return Mq + pq / D
    sol_llm1 = opt.least_squares(
        lambda th: _llmsr1_eval(th, X1_tr) - y1_tr,
        np.array([0.5, 0.5, 0.7, 0.1, 0.1]), method="trf", max_nfev=300
    )
    th_llm1 = sol_llm1.x
    llmsr1_expr = (
        f"{th_llm1[0]:.6f}*a + sqrt({th_llm1[1]**2:.6f}*a**2 + {th_llm1[2]**2:.6f}*p**2 "
        f"+ {th_llm1[3]:.6f}*a*p + {th_llm1[4]**2:.6f}*p**3)"
    )

    # Interval feature map for F8.1: (M, e) -> (a = 1 - e*cos(M), p = e*sin(M))
    def iv_phi_f81(M_iv, e_iv):
        return (mp.iv.mpf(1.0) - e_iv * mp.iv.cos(M_iv), e_iv * mp.iv.sin(M_iv))

    def recon_f81_typed(Xq, expr_s, dt):
        Zq, Mq, pq = phi_f81_features(Xq, dtype=dt)
        Dv = eval_sympy_expr(expr_s, Zq, ["a", "p"], dtype=dt)
        return Mq + pq / Dv

    def recon_f81_val(Xq, Dv):
        _, Mq, pq = phi_f81_features(Xq, dtype=np.float64)
        return Mq + pq / Dv

    # Evaluate Black-box PySR & PSE on raw (M, e)
    bb1_pysr = _select_best_certified(
        [r["expr"] for r in pysr_data["F8.1"]["blackbox_pysr"]["pareto"]],
        ["M", "e"],
        lambda Xq, ex, dt: eval_sympy_expr(ex, Xq, ["M", "e"], dtype=dt),
        X1_tr, X1_tr, y1_tr, lambda Xq, v: v,
        X1_test, y1_test, X1_stress, (-0.1, np.pi + 0.1),
        lambda ex: estimate_expr_alu(ex, 0),
        lambda ex: certify_expression_zero_pole_iv(ex, ["M", "e"], lambda m, e: (m, e), [(0.0, np.pi), (0.0, 0.92)], False, 16),
        polish=False, max_alu=120,
    )
    bb1_pse = _select_best_certified(
        [r["expr"] for r in pse_data["F8.1"]["blackbox_pse"]["top_survivors"]],
        ["M", "e"],
        lambda Xq, ex, dt: eval_sympy_expr(ex, Xq, ["M", "e"], dtype=dt),
        X1_tr, X1_tr, y1_tr, lambda Xq, v: v,
        X1_test, y1_test, X1_stress, (-1.0, np.pi + 1.0),
        lambda ex: estimate_expr_alu(ex, 0),
        lambda ex: certify_expression_zero_pole_iv(ex, ["M", "e"], lambda m, e: (m, e), [(0.0, np.pi), (0.0, 0.92)], False, 16),
        polish=False, max_alu=120,
    )

    # Evaluate Agent + PySR (uniform & active minimax) and Agent + PSE (uniform & active minimax)
    iv_f81 = lambda ex: certify_expression_zero_pole_iv(
        ex, ["a", "p"], iv_phi_f81, [(0.0, np.pi), (0.0, 0.92)], outer_positive_check=True, subdivisions=24
    )
    ag1_pysr_u = _select_best_certified(
        [r["expr"] for r in pysr_data["F8.1"]["agent_pysr_uniform"]["pareto"]],
        ["a", "p"], recon_f81_typed, X1_tr, Z1_tr, y1_tr, recon_f81_val,
        X1_test, y1_test, X1_stress, (-0.01, np.pi + 0.01), compute_honest_alu_f81, iv_f81, polish=True, max_alu=65,
    )
    ag1_pysr_am = _select_best_certified(
        [r["expr"] for r in pysr_data["F8.1"]["agent_pysr_active_minimax"]["pareto"]],
        ["a", "p"], recon_f81_typed, X1_tr, Z1_tr, y1_tr, recon_f81_val,
        X1_test, y1_test, X1_stress, (-0.01, np.pi + 0.01), compute_honest_alu_f81, iv_f81, polish=True, max_alu=65,
    )
    ag1_pse_u = _select_best_certified(
        [r["expr"] for r in pse_data["F8.1"]["agent_pse_uniform"]["top_survivors"]],
        ["a", "p"], recon_f81_typed, X1_tr, Z1_tr, y1_tr, recon_f81_val,
        X1_test, y1_test, X1_stress, (-0.01, np.pi + 0.01), compute_honest_alu_f81, iv_f81, polish=True, max_alu=65,
    )
    ag1_pse_am = _select_best_certified(
        [r["expr"] for r in pse_data["F8.1"]["agent_pse_active_minimax"]["top_survivors"]],
        ["a", "p"], recon_f81_typed, X1_tr, Z1_tr, y1_tr, recon_f81_val,
        X1_test, y1_test, X1_stress, (-0.01, np.pi + 0.01), compute_honest_alu_f81, iv_f81, polish=True, max_alu=65,
    )

    # Pick F8.1 champion across certified Agent+PySR and Agent+PSE
    f81_pool = [
        ("Agent+PySR (Active Minimax)", ag1_pysr_am["best"]),
        ("Agent+PySR (Uniform)", ag1_pysr_u["best"]),
        ("Agent+PSE (Active Minimax)", ag1_pse_am["best"]),
        ("Agent+PSE (Uniform)", ag1_pse_u["best"]),
    ]
    f81_champ_src, f81_champ = max(
        [x for x in f81_pool if x[1].get("interval_certificate", {}).get("certified_pole_free")],
        key=lambda x: x[1]["metrics"]["psnr_fp64_db"],
        default=f81_pool[0],
    )

    results["tasks"]["F8.1"] = {
        "repo": "j10leblanc/EERS2Simulation & pbseiya/solar-system-3d",
        "function": "solveKepler(M, e)",
        "equation": "E - e*sin(E) = M",
        "domain": {"M": [0.0, round(np.pi, 6)], "e": [0.0, 0.92]},
        "physics_reduction": {
            "phi_definition": "a = 1 - e*cos(M), p = e*sin(M); E(M, e) = M + p / D(a, p)",
            "phi_alu": 19,
            "constraints": "1 sin + 1 cos, ZERO nested trigs, exact boundary zeros at M=0, M=pi, e=0",
            "knn_sufficiency_pass": suf1_pass,
            "knn_false_1d_rejection": suf1_fail,
        },
        "baselines": {
            "worldcode_j10leblanc_40cap": {
                "alu_avg": round(10 + 25 * avg_it_j10, 1),
                "alu_worst_cap40": 10 + 25 * 40,
                "empirical_avg_iters": round(avg_it_j10, 2),
                "empirical_max_iters": max_it_j10,
                "metrics": evaluate_candidate(worldcode_j10leblanc, X1_test, y1_test, X1_stress, (-0.01, np.pi + 0.01)),
            },
            "worldcode_pbseiya_newton5": {
                "alu": 10 + 5 * 25,
                "metrics": evaluate_candidate(worldcode_pbseiya_newton5, X1_test, y1_test, X1_stress, (-0.01, np.pi + 0.01)),
            },
            "classical_halley1_from_M_no_nested_trig": {
                "alu": 29,
                "metrics": evaluate_candidate(halley1_from_M, X1_test, y1_test, X1_stress, (-0.01, np.pi + 0.01)),
            },
            "classical_halley1_nested_trig": {
                "alu": 39,
                "metrics": evaluate_candidate(halley1_nested, X1_test, y1_test, X1_stress, (-0.01, np.pi + 0.01)),
            },
            "classical_markley1995_starter": {
                "alu": 52,
                "metrics": evaluate_candidate(markley_starter, X1_test, y1_test, X1_stress, (-0.01, np.pi + 0.01)),
            },
            "classical_markley1995_full": {
                "alu": 106,
                "metrics": evaluate_candidate(markley_full, X1_test, y1_test, X1_stress, (-0.01, np.pi + 0.01)),
            },
            "classical_poly2d_deg4": {
                "alu": poly1_alu,
                "metrics": evaluate_candidate(poly1_fn, X1_test, y1_test, X1_stress, (-0.5, np.pi + 0.5)),
            },
            "blackbox_pysr": bb1_pysr["best"],
            "blackbox_pse": bb1_pse["best"],
            "llm_sr_parametric": {
                "expr": f"M + p / ({llmsr1_expr})",
                "alu": compute_honest_alu_f81(llmsr1_expr),
                "metrics": evaluate_candidate(
                    lambda Xq: _llmsr1_eval(th_llm1, Xq), X1_test, y1_test, X1_stress, (-0.01, np.pi + 0.01)
                ),
            },
        },
        "agent_results": {
            "agent_pysr_uniform": ag1_pysr_u["best"],
            "agent_pysr_active_minimax": ag1_pysr_am["best"],
            "agent_pse_uniform": ag1_pse_u["best"],
            "agent_pse_active_minimax": ag1_pse_am["best"],
            "pareto_certified": ag1_pysr_am["pareto_certified"],
        },
        "champion": {
            "source": f81_champ_src,
            "full_formula": f"E(M, e) = M + (e*sin(M)) / ({f81_champ['expr']})  [a = 1 - e*cos(M), p = e*sin(M)]",
            "D_expr": f81_champ["expr"],
            "alu": f81_champ["alu"],
            "metrics": f81_champ["metrics"],
            "interval_certificate": f81_champ.get("interval_certificate"),
        },
    }

    # =========================================================================
    # TASK F8.2: Hyperbolic Escape Kepler keplerOut(M, e)
    # =========================================================================
    print("[EVAL] F8.2 Hyperbolic Escape Kepler ...")
    X2_test = sample_f82(4000, seed=902, interior_only=False)
    y2_test = oracle_f82_kepler_hyperbolic(X2_test)
    m_b2 = np.concatenate([[0.0, 1e-8, 1e-5, 1e-3, 0.05, 0.5, 5.0, 25.0, 50.0], np.linspace(0.0, 50.0, 30)])
    e_b2 = np.concatenate([[1.05, 1.06, 1.2, 2.0, 5.0], np.linspace(1.05, 5.0, 20)])
    MM2, EE2 = np.meshgrid(m_b2, e_b2)
    X2_stress = np.column_stack([MM2.ravel(), EE2.ravel()])

    rng_suf2 = np.random.default_rng(912)
    X2_suf = np.column_stack([rng_suf2.uniform(1e-3, 50.0, 25000), rng_suf2.uniform(1.05, 5.0, 25000)])
    y2_suf = oracle_f82_kepler_hyperbolic(X2_suf)
    Z2_suf, L2_suf = phi_f82_features(X2_suf)
    suf2_pass = check_invariant_sufficiency(Z2_suf[:, [0, 1, 3]], y2_suf, min_psnr_db=55.0)
    suf2_fail = check_invariant_sufficiency(L2_suf, y2_suf, min_psnr_db=55.0)

    # Original World-Code: w00l23/solar-system keplerOut(M, e) (up to 40 sinh/cosh Newton steps)
    def worldcode_w00l23(X):
        X = np.asarray(X)
        dt = X.dtype
        M, e = X[:, 0], X[:, 1]
        H = np.arcsinh(M / e)
        for _ in range(40):
            d = (e * np.sinh(H) - H - M) / (e * np.cosh(H) - dt.type(1.0))
            H = H - d
            if np.max(np.abs(d)) < (1e-13 if dt == np.float64 else 1e-6):
                break
        return H

    iters_w00 = []
    for mi, ei in X2_test[:1000]:
        H = math.asinh(mi / ei)
        k_done = 0
        for k in range(1, 41):
            d = (ei * math.sinh(H) - H - mi) / (ei * math.cosh(H) - 1.0)
            H -= d
            k_done = k
            if abs(d) < 1e-13:
                break
        iters_w00.append(k_done)
    avg_it_w00 = float(np.mean(iters_w00))
    max_it_w00 = int(np.max(iters_w00))

    # Classical 1-step Newton & 1-step Halley from asinh(M/e)
    def hyp_newton1(X):
        X = np.asarray(X)
        dt = X.dtype
        M, e = X[:, 0], X[:, 1]
        H = np.arcsinh(M / e)
        return H - (e * np.sinh(H) - H - M) / (e * np.cosh(H) - dt.type(1.0))

    def hyp_halley1(X):
        X = np.asarray(X)
        dt = X.dtype
        M, e = X[:, 0], X[:, 1]
        H = np.arcsinh(M / e)
        sh, ch = np.sinh(H), np.cosh(H)
        f0 = e * sh - H - M
        f1 = e * ch - dt.type(1.0)
        f2 = e * sh
        return H - dt.type(2.0) * f0 * f1 / (dt.type(2.0) * f1 * f1 - f0 * f2)

    X2_tr = sample_f82(600, seed=201, interior_only=True)
    y2_tr = oracle_f82_kepler_hyperbolic(X2_tr)
    Z2_tr, L2_tr = phi_f82_features(X2_tr)
    poly2_fn, poly2_alu = _fit_poly_2d(X2_tr, y2_tr, deg=4)

    # LLM-SR baseline: smooth blend between small-M limit w = M/(e-1) and large-M log asymptote L = log(1 + 2M/e)
    def _llmsr2_eval(th, Xq):
        Zq, Lq = phi_f82_features(Xq, dtype=Xq.dtype)
        dt = Xq.dtype
        u, v, w, L = Zq[:, 0], Zq[:, 1], Zq[:, 2], Zq[:, 3]
        # H = L * (1 + (c0 + c1*L) / (c2 + c3*v + c4*L + c5*sqrt(u)))
        num = dt.type(th[0]) + dt.type(th[1]) * L + dt.type(th[2]) * np.sqrt(u)
        den = dt.type(th[3] ** 2 + 0.01) + dt.type(th[4] ** 2) * v + dt.type(th[5] ** 2) * L + dt.type(th[6] ** 2) * u
        return L * (dt.type(1.0) + num / den)
    sol_llm2 = opt.least_squares(
        lambda th: _llmsr2_eval(th, X2_tr) - y2_tr,
        np.array([0.5, 0.2, 0.1, 0.5, 1.0, 0.5, 0.2]), method="trf", max_nfev=300
    )
    th_llm2 = sol_llm2.x
    llmsr2_expr = (
        f"1.0 + ({th_llm2[0]:.6f} + {th_llm2[1]:.6f}*L + {th_llm2[2]:.6f}*sqrt(u)) / "
        f"({th_llm2[3]**2 + 0.01:.6f} + {th_llm2[4]**2:.6f}*v + {th_llm2[5]**2:.6f}*L + {th_llm2[6]**2:.6f}*u)"
    )

    def iv_phi_f82(M_iv, e_iv):
        u_iv = M_iv / e_iv
        v_iv = e_iv - mp.iv.mpf(1.0)
        w_iv = M_iv / v_iv
        L_iv = mp.iv.log(mp.iv.mpf(1.0) + mp.iv.mpf(2.0) * u_iv)
        return (u_iv, v_iv, w_iv, L_iv)

    def recon_f82_lmul_typed(Xq, expr_s, dt):
        Zq, Lq = phi_f82_features(Xq, dtype=dt)
        return Lq * eval_sympy_expr(expr_s, Zq, ["u", "v", "w", "L"], dtype=dt)

    def recon_f82_lmul_val(Xq, rv):
        _, Lq = phi_f82_features(Xq, dtype=np.float64)
        return Lq * rv

    def recon_f82_wdiv_typed(Xq, expr_s, dt):
        Zq, _ = phi_f82_features(Xq, dtype=dt)
        return Zq[:, 2] / eval_sympy_expr(expr_s, Zq, ["u", "v", "w", "L"], dtype=dt)

    def recon_f82_wdiv_val(Xq, dv):
        Zq, _ = phi_f82_features(Xq, dtype=np.float64)
        return Zq[:, 2] / dv

    def recon_f82_lres_typed(Xq, expr_s, dt):
        Zq, Lq = phi_f82_features(Xq, dtype=dt)
        return Lq + Zq[:, 0] * eval_sympy_expr(expr_s, Zq, ["u", "v", "w", "L"], dtype=dt)

    def recon_f82_lres_val(Xq, gv):
        Zq, Lq = phi_f82_features(Xq, dtype=np.float64)
        return Lq + Zq[:, 0] * gv

    bb2_pysr = _select_best_certified(
        [r["expr"] for r in pysr_data["F8.2"]["blackbox_pysr"]["pareto"]],
        ["M", "e"],
        lambda Xq, ex, dt: eval_sympy_expr(ex, Xq, ["M", "e"], dtype=dt),
        X2_tr, X2_tr, y2_tr, lambda Xq, v: v,
        X2_test, y2_test, X2_stress, (-0.1, 10.0),
        lambda ex: estimate_expr_alu(ex, 0),
        lambda ex: certify_expression_zero_pole_iv(ex, ["M", "e"], lambda m, e: (m, e), [(0.0, 50.0), (1.05, 5.0)], False, 16),
        polish=False, max_alu=120,
    )
    bb2_pse = _select_best_certified(
        [r["expr"] for r in pse_data["F8.2"]["blackbox_pse"]["top_survivors"]],
        ["M", "e"],
        lambda Xq, ex, dt: eval_sympy_expr(ex, Xq, ["M", "e"], dtype=dt),
        X2_tr, X2_tr, y2_tr, lambda Xq, v: v,
        X2_test, y2_test, X2_stress, (-0.1, 10.0),
        lambda ex: estimate_expr_alu(ex, 0),
        lambda ex: certify_expression_zero_pole_iv(ex, ["M", "e"], lambda m, e: (m, e), [(0.0, 50.0), (1.05, 5.0)], False, 16),
        polish=False, max_alu=120,
    )

    iv_f82_lmul = lambda ex: certify_expression_zero_pole_iv(
        ex, ["u", "v", "w", "L"], iv_phi_f82, [(0.0, 50.0), (1.05, 5.0)], outer_positive_check=False, subdivisions=24
    )
    iv_f82_wdiv = lambda ex: certify_expression_zero_pole_iv(
        ex, ["u", "v", "w", "L"], iv_phi_f82, [(0.0, 50.0), (1.05, 5.0)], outer_positive_check=True, subdivisions=24
    )

    ag2_pysr_u = _select_best_certified(
        [r["expr"] for r in pysr_data["F8.2"]["agent_pysr_uniform"]["pareto"]],
        ["u", "v", "w", "L"], recon_f82_lmul_typed, X2_tr, Z2_tr, y2_tr, recon_f82_lmul_val,
        X2_test, y2_test, X2_stress, (-0.01, 6.0), lambda ex: compute_honest_alu_f82(ex, "L_mul"), iv_f82_lmul, polish=True, max_alu=70,
    )
    ag2_pysr_am = _select_best_certified(
        [r["expr"] for r in pysr_data["F8.2"]["agent_pysr_active_minimax"]["pareto"]],
        ["u", "v", "w", "L"], recon_f82_lmul_typed, X2_tr, Z2_tr, y2_tr, recon_f82_lmul_val,
        X2_test, y2_test, X2_stress, (-0.01, 6.0), lambda ex: compute_honest_alu_f82(ex, "L_mul"), iv_f82_lmul, polish=True, max_alu=70,
    )
    ag2_pysr_wdiv = _select_best_certified(
        [r["expr"] for r in pysr_data["F8.2"]["agent_pysr_wdiv_minimax"]["pareto"]],
        ["u", "v", "w", "L"], recon_f82_wdiv_typed, X2_tr, Z2_tr, y2_tr, recon_f82_wdiv_val,
        X2_test, y2_test, X2_stress, (-0.01, 6.0), lambda ex: compute_honest_alu_f82(ex, "w_div"), iv_f82_wdiv, polish=True, max_alu=70,
    )
    ag2_pysr_lres = _select_best_certified(
        [r["expr"] for r in pysr_data["F8.2"].get("agent_pysr_lres_minimax", {}).get("pareto", [])],
        ["u", "v", "w", "L"], recon_f82_lres_typed, X2_tr, Z2_tr, y2_tr, recon_f82_lres_val,
        X2_test, y2_test, X2_stress, (-0.01, 6.0), lambda ex: compute_honest_alu_f82(ex, "L_res"), iv_f82_lmul, polish=True, max_alu=70,
    )
    ag2_pse_u = _select_best_certified(
        [r["expr"] for r in pse_data["F8.2"]["agent_pse_uniform"]["top_survivors"]],
        ["u", "v", "w", "L"], recon_f82_lmul_typed, X2_tr, Z2_tr, y2_tr, recon_f82_lmul_val,
        X2_test, y2_test, X2_stress, (-0.01, 6.0), lambda ex: compute_honest_alu_f82(ex, "L_mul"), iv_f82_lmul, polish=True, max_alu=70,
    )
    ag2_pse_am = _select_best_certified(
        [r["expr"] for r in pse_data["F8.2"]["agent_pse_active_minimax"]["top_survivors"]],
        ["u", "v", "w", "L"], recon_f82_lmul_typed, X2_tr, Z2_tr, y2_tr, recon_f82_lmul_val,
        X2_test, y2_test, X2_stress, (-0.01, 6.0), lambda ex: compute_honest_alu_f82(ex, "L_mul"), iv_f82_lmul, polish=True, max_alu=70,
    )

    f82_pool = [
        ("Agent+PySR (Active Minimax, L*f)", "L_mul", ag2_pysr_am["best"]),
        ("Agent+PySR (Active Minimax, w/D)", "w_div", ag2_pysr_wdiv["best"]),
        ("Agent+PySR (Active Minimax, L+u*g)", "L_res", ag2_pysr_lres["best"]),
        ("Agent+PySR (Uniform, L*f)", "L_mul", ag2_pysr_u["best"]),
        ("Agent+PSE (Active Minimax, L*f)", "L_mul", ag2_pse_am["best"]),
        ("Agent+PSE (Uniform, L*f)", "L_mul", ag2_pse_u["best"]),
    ]
    f82_champ_src, f82_mode, f82_champ = max(
        [x for x in f82_pool if x[2].get("interval_certificate", {}).get("certified_pole_free")],
        key=lambda x: x[2]["metrics"]["psnr_fp64_db"],
        default=f82_pool[0],
    )
    if f82_mode == "L_mul":
        f82_full_str = f"H(M, e) = L * ({f82_champ['expr']})  [u=M/e, v=e-1, w=M/v, L=log(1+2*u)]"
    elif f82_mode == "w_div":
        f82_full_str = f"H(M, e) = w / ({f82_champ['expr']})  [u=M/e, v=e-1, w=M/v, L=log(1+2*u)]"
    else:
        f82_full_str = f"H(M, e) = L + u * ({f82_champ['expr']})  [u=M/e, v=e-1, w=M/v, L=log(1+2*u)]"

    results["tasks"]["F8.2"] = {
        "repo": "w00l23/solar-system",
        "function": "keplerOut(M, e)",
        "equation": "e*sinh(H) - H = M",
        "domain": {"M": [0.0, 50.0], "e": [1.05, 5.0]},
        "physics_reduction": {
            "phi_definition": "u = M/e, v = e - 1, w = M/v, L = log(1 + 2*u)",
            "constraints": "1 log, 0 sinh, 0 cosh, 0 loop, exact zero at M=0",
            "knn_sufficiency_pass": suf2_pass,
            "knn_false_1d_rejection": suf2_fail,
        },
        "baselines": {
            "worldcode_w00l23_40cap": {
                "alu_avg": round(16 + 25 * avg_it_w00, 1),
                "alu_worst_cap40": 16 + 25 * 40,
                "empirical_avg_iters": round(avg_it_w00, 2),
                "empirical_max_iters": max_it_w00,
                "metrics": evaluate_candidate(worldcode_w00l23, X2_test, y2_test, X2_stress, (-0.01, 6.0)),
            },
            "classical_newton1_asinh": {
                "alu": 41,
                "metrics": evaluate_candidate(hyp_newton1, X2_test, y2_test, X2_stress, (-0.01, 6.0)),
            },
            "classical_halley1_asinh": {
                "alu": 52,
                "metrics": evaluate_candidate(hyp_halley1, X2_test, y2_test, X2_stress, (-0.01, 6.0)),
            },
            "classical_poly2d_deg4": {
                "alu": poly2_alu,
                "metrics": evaluate_candidate(poly2_fn, X2_test, y2_test, X2_stress, (-2.0, 10.0)),
            },
            "blackbox_pysr": bb2_pysr["best"],
            "blackbox_pse": bb2_pse["best"],
            "llm_sr_parametric": {
                "expr": f"L * ({llmsr2_expr})",
                "alu": compute_honest_alu_f82(llmsr2_expr, "L_mul"),
                "metrics": evaluate_candidate(
                    lambda Xq: _llmsr2_eval(th_llm2, Xq), X2_test, y2_test, X2_stress, (-0.01, 6.0)
                ),
            },
        },
        "agent_results": {
            "agent_pysr_uniform": ag2_pysr_u["best"],
            "agent_pysr_active_minimax": ag2_pysr_am["best"],
            "agent_pysr_wdiv_minimax": ag2_pysr_wdiv["best"],
            "agent_pysr_lres_minimax": ag2_pysr_lres["best"],
            "agent_pse_uniform": ag2_pse_u["best"],
            "agent_pse_active_minimax": ag2_pse_am["best"],
            "pareto_certified": ag2_pysr_wdiv["pareto_certified"] if f82_mode == "w_div" else (ag2_pysr_lres["pareto_certified"] if f82_mode == "L_res" else ag2_pysr_am["pareto_certified"]),
        },
        "champion": {
            "source": f82_champ_src,
            "full_formula": f82_full_str,
            "inner_expr": f82_champ["expr"],
            "alu": f82_champ["alu"],
            "metrics": f82_champ["metrics"],
            "interval_certificate": f82_champ.get("interval_certificate"),
        },
    }

    # =========================================================================
    # TASK F8.3: Fresnel Diffraction Auxiliary Functions f(x), g(x)
    # =========================================================================
    print("[EVAL] F8.3 Fresnel Auxiliary f(x), g(x) ...")
    x3_test = np.linspace(0.0, 20.0, 4001).reshape(-1, 1)
    f3_test, g3_test = oracle_f83_fresnel_fg(x3_test[:, 0])
    # Stress test includes x=0, x=8 (xun73 branch jump!), and infinite-horizon tail up to x=1000!
    x3_stress = np.concatenate([[0.0, 1e-8, 1e-5, 7.999999, 8.0, 8.000001], np.linspace(0.0, 20.0, 200), [50.0, 100.0, 1000.0]]).reshape(-1, 1)

    Z3_suf, s3_suf = phi_f83_features(x3_test)
    suf3f_pass = check_invariant_sufficiency(Z3_suf, f3_test / s3_suf, min_psnr_db=55.0)
    suf3g_pass = check_invariant_sufficiency(Z3_suf, g3_test / (s3_suf ** 3), min_psnr_db=55.0)

    # Original World-Code: xun73/multi-source-diffraction-simulator (1602-entry LUT + x=8 branch jump)
    FR_N = 1600
    FR_H = 8.0 / FR_N
    frF = np.zeros(FR_N + 2)
    frG = np.zeros(FR_N + 2)
    C_t, S_t = 0.0, 0.0
    gx = [-0.7745966692414834, 0.0, 0.7745966692414834]
    gw = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0]
    for i in range(FR_N + 2):
        xi = i * FR_H
        p = math.pi * xi * xi / 2.0
        s, c = math.sin(p), math.cos(p)
        frF[i] = (0.5 - S_t) * c - (0.5 - C_t) * s
        frG[i] = (0.5 - C_t) * c + (0.5 - S_t) * s
        for j in range(3):
            y = xi + FR_H / 2.0 * (1.0 + gx[j])
            q = math.pi * y * y / 2.0
            C_t += FR_H / 2.0 * gw[j] * math.cos(q)
            S_t += FR_H / 2.0 * gw[j] * math.sin(q)

    def xun73_f(Xq):
        x = np.asarray(Xq).reshape(-1)
        dt = x.dtype
        out = np.empty_like(x, dtype=dt)
        m = x < dt.type(8.0)
        xm = x[m]
        p = xm / dt.type(FR_H)
        idx = np.minimum(np.floor(p).astype(int), FR_N)
        u = p - idx.astype(dt)
        out[m] = frF[idx].astype(dt) + (frF[idx + 1] - frF[idx]).astype(dt) * u
        xh = x[~m]
        w = dt.type(1.0) / (dt.type(np.pi) * xh * xh)
        w2 = w * w
        out[~m] = (dt.type(1.0) - dt.type(3.0) * w2 + dt.type(105.0) * w2 * w2) / (dt.type(np.pi) * xh)
        return out

    def xun73_g(Xq):
        x = np.asarray(Xq).reshape(-1)
        dt = x.dtype
        out = np.empty_like(x, dtype=dt)
        m = x < dt.type(8.0)
        xm = x[m]
        p = xm / dt.type(FR_H)
        idx = np.minimum(np.floor(p).astype(int), FR_N)
        u = p - idx.astype(dt)
        out[m] = frG[idx].astype(dt) + (frG[idx + 1] - frG[idx]).astype(dt) * u
        xh = x[~m]
        w = dt.type(1.0) / (dt.type(np.pi) * xh * xh)
        w2 = w * w
        out[~m] = w * (dt.type(1.0) - dt.type(15.0) * w2 + dt.type(945.0) * w2 * w2) / (dt.type(np.pi) * xh)
        return out

    # Heald (1985) Math. Comp. 44(170):459-461 rational polar approximation
    def heald1985_f(Xq):
        x = np.asarray(Xq).reshape(-1)
        dt = x.dtype
        R = (dt.type(1.0) + dt.type(0.506) * x) / (dt.type(math.sqrt(2.0)) + dt.type(2.054) * x + dt.type(1.79) * x * x)
        A = dt.type(1.0) / (dt.type(2.0) + dt.type(2.524) * x + dt.type(1.886) * x * x + dt.type(0.803) * (x ** 3))
        return R * np.cos(dt.type(0.5 * np.pi) * A)

    def heald1985_g(Xq):
        x = np.asarray(Xq).reshape(-1)
        dt = x.dtype
        R = (dt.type(1.0) + dt.type(0.506) * x) / (dt.type(math.sqrt(2.0)) + dt.type(2.054) * x + dt.type(1.79) * x * x)
        A = dt.type(1.0) / (dt.type(2.0) + dt.type(2.524) * x + dt.type(1.886) * x * x + dt.type(0.803) * (x ** 3))
        return R * np.sin(dt.type(0.5 * np.pi) * A)

    # Abramowitz & Stegun 7.3.32-33
    def as7332_f(Xq):
        x = np.asarray(Xq).reshape(-1)
        dt = x.dtype
        return (dt.type(1.0) + dt.type(0.926) * x) / (dt.type(2.0) + dt.type(1.792) * x + dt.type(3.104) * x * x)

    def as7333_g(Xq):
        x = np.asarray(Xq).reshape(-1)
        dt = x.dtype
        return dt.type(1.0) / (dt.type(2.0) + dt.type(4.142) * x + dt.type(3.492) * x * x + dt.type(6.670) * (x ** 3))

    # Equal-budget classical Gauss-Legendre 8-pt quadrature on C(x), S(x) -> f(x)
    gl8_nodes, gl8_weights = np.polynomial.legendre.leggauss(8)
    def gl8_fresnel_f(Xq):
        x = np.asarray(Xq, dtype=np.float64).reshape(-1)
        t = 0.5 * x[:, None] * (gl8_nodes[None, :] + 1.0)
        arg = 0.5 * np.pi * t * t
        C = 0.5 * x * np.sum(gl8_weights[None, :] * np.cos(arg), axis=1)
        S = 0.5 * x * np.sum(gl8_weights[None, :] * np.sin(arg), axis=1)
        p = 0.5 * np.pi * x * x
        return (0.5 - S) * np.cos(p) - (0.5 - C) * np.sin(p)

    # Equal-budget 1D Padé on raw x
    X3_tr = sample_f83(600, seed=301)
    f3_tr, g3_tr = oracle_f83_fresnel_fg(X3_tr[:, 0])
    Z3_tr, s3_tr = phi_f83_features(X3_tr)
    pade3f_fn, pade3f_alu, _ = _fit_pade_1d(X3_tr[:, 0], f3_tr, deg_p=2, deg_q=3)
    pade3g_fn, pade3g_alu, _ = _fit_pade_1d(X3_tr[:, 0], g3_tr, deg_p=1, deg_q=4)

    # LLM-SR baseline: rational in s = 1/(1+x) of degree (2, 2)
    def _llmsr3_eval(th, Xq, pwr):
        _, sq = phi_f83_features(Xq, dtype=Xq.dtype)
        dt = Xq.dtype
        num = dt.type(th[0]) + dt.type(th[1]) * sq + dt.type(th[2]) * sq * sq
        den = dt.type(1.0) + dt.type(th[3] ** 2) * sq + dt.type(th[4] ** 2) * sq * sq
        return (sq ** pwr) * (num / den)

    sol_llm3f = opt.least_squares(lambda th: _llmsr3_eval(th, X3_tr, 1) - f3_tr, np.array([1.0/np.pi, 0.2, 0.1, 0.5, 0.5]), method="trf", max_nfev=300)
    sol_llm3g = opt.least_squares(lambda th: _llmsr3_eval(th, X3_tr, 3) - g3_tr, np.array([1.0/np.pi**2, 0.2, 0.1, 0.5, 0.5]), method="trf", max_nfev=300)
    th3f, th3g = sol_llm3f.x, sol_llm3g.x
    llm3f_expr = f"({th3f[0]:.6f} + {th3f[1]:.6f}*s + {th3f[2]:.6f}*s**2) / (1.0 + {th3f[3]**2:.6f}*s + {th3f[4]**2:.6f}*s**2)"
    llm3g_expr = f"({th3g[0]:.6f} + {th3g[1]:.6f}*s + {th3g[2]:.6f}*s**2) / (1.0 + {th3g[3]**2:.6f}*s + {th3g[4]**2:.6f}*s**2)"

    # Interval certification on s in [0, 1] => certifies ALL of x in [0, infinity)!
    iv_f83 = lambda ex: certify_expression_zero_pole_iv(
        ex, ["s"], lambda s_iv: (s_iv,), [(0.0, 1.0)], outer_positive_check=False, subdivisions=48
    )
    iv_f83_rec = lambda ex: certify_expression_zero_pole_iv(
        ex, ["s"], lambda s_iv: (s_iv,), [(0.0, 1.0)], outer_positive_check=True, subdivisions=48
    )

    def recon_f83f_typed(Xq, ex, dt):
        Zq, sq = phi_f83_features(Xq, dtype=dt)
        return sq * eval_sympy_expr(ex, Zq, ["s"], dtype=dt)

    def recon_f83f_rec_typed(Xq, ex, dt):
        Zq, sq = phi_f83_features(Xq, dtype=dt)
        return sq / eval_sympy_expr(ex, Zq, ["s"], dtype=dt)

    def recon_f83g_typed(Xq, ex, dt):
        Zq, sq = phi_f83_features(Xq, dtype=dt)
        return (sq * sq * sq) * eval_sympy_expr(ex, Zq, ["s"], dtype=dt)

    bb3f_pysr = _select_best_certified(
        [r["expr"] for r in pysr_data["F8.3"]["blackbox_pysr_f"]["pareto"]],
        ["x"], lambda Xq, ex, dt: eval_sympy_expr(ex, Xq, ["x"], dtype=dt),
        X3_tr, X3_tr, f3_tr, lambda Xq, v: v,
        x3_test, f3_test, x3_stress, (-0.05, 0.6),
        lambda ex: estimate_expr_alu(ex, 0),
        lambda ex: certify_expression_zero_pole_iv(ex, ["x"], lambda x_iv: (x_iv,), [(0.0, 20.0)], False, 32),
        polish=False, max_alu=80,
    )
    bb3f_pse = _select_best_certified(
        [r["expr"] for r in pse_data["F8.3"]["blackbox_pse_f"]["top_survivors"]],
        ["x"], lambda Xq, ex, dt: eval_sympy_expr(ex, Xq, ["x"], dtype=dt),
        X3_tr, X3_tr, f3_tr, lambda Xq, v: v,
        x3_test, f3_test, x3_stress, (-0.05, 0.6),
        lambda ex: estimate_expr_alu(ex, 0),
        lambda ex: certify_expression_zero_pole_iv(ex, ["x"], lambda x_iv: (x_iv,), [(0.0, 20.0)], False, 32),
        polish=False, max_alu=80,
    )

    ag3f_pysr_u = _select_best_certified(
        [r["expr"] for r in pysr_data["F8.3"]["agent_pysr_uniform_f"]["pareto"]],
        ["s"], recon_f83f_typed, X3_tr, Z3_tr, f3_tr, lambda Xq, v: phi_f83_features(Xq)[1] * v,
        x3_test, f3_test, x3_stress, (-0.01, 0.55), lambda ex: compute_honest_alu_f83(ex, 1), iv_f83, polish=True, max_alu=48,
    )
    ag3f_pysr_am = _select_best_certified(
        [r["expr"] for r in pysr_data["F8.3"]["agent_pysr_active_minimax_f"]["pareto"]],
        ["s"], recon_f83f_typed, X3_tr, Z3_tr, f3_tr, lambda Xq, v: phi_f83_features(Xq)[1] * v,
        x3_test, f3_test, x3_stress, (-0.01, 0.55), lambda ex: compute_honest_alu_f83(ex, 1), iv_f83, polish=True, max_alu=48,
    )
    ag3f_pysr_rec = _select_best_certified(
        [r["expr"] for r in pysr_data["F8.3"].get("agent_pysr_recip_minimax_f", {}).get("pareto", [])],
        ["s"], recon_f83f_rec_typed, X3_tr, Z3_tr, f3_tr, lambda Xq, v: phi_f83_features(Xq)[1] / v,
        x3_test, f3_test, x3_stress, (-0.01, 0.55), lambda ex: estimate_expr_alu(ex, 5 + 4), iv_f83_rec, polish=True, max_alu=48,
    )
    ag3f_pse_u = _select_best_certified(
        [r["expr"] for r in pse_data["F8.3"]["agent_pse_uniform_f"]["top_survivors"]],
        ["s"], recon_f83f_typed, X3_tr, Z3_tr, f3_tr, lambda Xq, v: phi_f83_features(Xq)[1] * v,
        x3_test, f3_test, x3_stress, (-0.01, 0.55), lambda ex: compute_honest_alu_f83(ex, 1), iv_f83, polish=True, max_alu=48,
    )
    ag3f_pse_am = _select_best_certified(
        [r["expr"] for r in pse_data["F8.3"]["agent_pse_active_minimax_f"]["top_survivors"]],
        ["s"], recon_f83f_typed, X3_tr, Z3_tr, f3_tr, lambda Xq, v: phi_f83_features(Xq)[1] * v,
        x3_test, f3_test, x3_stress, (-0.01, 0.55), lambda ex: compute_honest_alu_f83(ex, 1), iv_f83, polish=True, max_alu=48,
    )

    ag3g_pysr_u = _select_best_certified(
        [r["expr"] for r in pysr_data["F8.3"]["agent_pysr_uniform_g"]["pareto"]],
        ["s"], recon_f83g_typed, X3_tr, Z3_tr, g3_tr, lambda Xq, v: (phi_f83_features(Xq)[1] ** 3) * v,
        x3_test, g3_test, x3_stress, (-0.01, 0.55), lambda ex: compute_honest_alu_f83(ex, 3), iv_f83, polish=True, max_alu=48,
    )
    ag3g_pysr_am = _select_best_certified(
        [r["expr"] for r in pysr_data["F8.3"]["agent_pysr_active_minimax_g"]["pareto"]],
        ["s"], recon_f83g_typed, X3_tr, Z3_tr, g3_tr, lambda Xq, v: (phi_f83_features(Xq)[1] ** 3) * v,
        x3_test, g3_test, x3_stress, (-0.01, 0.55), lambda ex: compute_honest_alu_f83(ex, 3), iv_f83, polish=True, max_alu=48,
    )
    ag3g_pse_u = _select_best_certified(
        [r["expr"] for r in pse_data["F8.3"]["agent_pse_uniform_g"]["top_survivors"]],
        ["s"], recon_f83g_typed, X3_tr, Z3_tr, g3_tr, lambda Xq, v: (phi_f83_features(Xq)[1] ** 3) * v,
        x3_test, g3_test, x3_stress, (-0.01, 0.55), lambda ex: compute_honest_alu_f83(ex, 3), iv_f83, polish=True, max_alu=48,
    )
    ag3g_pse_am = _select_best_certified(
        [r["expr"] for r in pse_data["F8.3"]["agent_pse_active_minimax_g"]["top_survivors"]],
        ["s"], recon_f83g_typed, X3_tr, Z3_tr, g3_tr, lambda Xq, v: (phi_f83_features(Xq)[1] ** 3) * v,
        x3_test, g3_test, x3_stress, (-0.01, 0.55), lambda ex: compute_honest_alu_f83(ex, 3), iv_f83, polish=True, max_alu=48,
    )

    f83f_pool = [
        ("Agent+PySR (Active Minimax, s*h)", "mul", ag3f_pysr_am["best"]),
        ("Agent+PySR (Active Minimax, s/D)", "div", ag3f_pysr_rec["best"]),
        ("Agent+PySR (Uniform, s*h)", "mul", ag3f_pysr_u["best"]),
        ("Agent+PSE (Active Minimax, s*h)", "mul", ag3f_pse_am["best"]),
        ("Agent+PSE (Uniform, s*h)", "mul", ag3f_pse_u["best"]),
    ]
    f83f_src, f83f_mode, f83f_champ = max(
        [x for x in f83f_pool if x[2].get("interval_certificate", {}).get("certified_pole_free")],
        key=lambda x: x[2]["metrics"]["psnr_fp64_db"],
        default=f83f_pool[0],
    )
    f83g_pool = [
        ("Agent+PySR (Active Minimax)", ag3g_pysr_am["best"]),
        ("Agent+PySR (Uniform)", ag3g_pysr_u["best"]),
        ("Agent+PSE (Active Minimax)", ag3g_pse_am["best"]),
        ("Agent+PSE (Uniform)", ag3g_pse_u["best"]),
    ]
    f83g_src, f83g_champ = max(
        [x for x in f83g_pool if x[1].get("interval_certificate", {}).get("certified_pole_free")],
        key=lambda x: x[1]["metrics"]["psnr_fp64_db"],
        default=f83g_pool[0],
    )

    # Full reconstructed Fresnel C(x), S(x) evaluation using champion f(x) & g(x)
    S3_ex, C3_ex = sp_spec.fresnel(x3_test[:, 0])
    def champ_C(Xq):
        x = np.asarray(Xq).reshape(-1)
        dt = x.dtype
        f_v = recon_f83f_rec_typed(Xq, f83f_champ["expr"], dt) if f83f_mode == "div" else recon_f83f_typed(Xq, f83f_champ["expr"], dt)
        g_v = recon_f83g_typed(Xq, f83g_champ["expr"], dt)
        p = dt.type(0.5 * np.pi) * x * x
        return dt.type(0.5) + f_v * np.sin(p) - g_v * np.cos(p)

    def champ_S(Xq):
        x = np.asarray(Xq).reshape(-1)
        dt = x.dtype
        f_v = recon_f83f_rec_typed(Xq, f83f_champ["expr"], dt) if f83f_mode == "div" else recon_f83f_typed(Xq, f83f_champ["expr"], dt)
        g_v = recon_f83g_typed(Xq, f83g_champ["expr"], dt)
        p = dt.type(0.5 * np.pi) * x * x
        return dt.type(0.5) - f_v * np.cos(p) - g_v * np.sin(p)

    results["tasks"]["F8.3"] = {
        "repo": "xun73/multi-source-diffraction-simulator",
        "function": "fresnelF(x), fresnelG(x) -> fresnelCS(x)",
        "equation": "C(x) = 1/2 + f(x)*sin(pi*x^2/2) - g(x)*cos(pi*x^2/2)",
        "domain": {"x": [0.0, 20.0], "certified_infinite_horizon": "[0, +inf) via s = 1/(1+x) in [0, 1]"},
        "physics_reduction": {
            "phi_definition": "s = 1 / (1 + x); f(x) = s * h_f(s), g(x) = s^3 * h_g(s)",
            "phi_alu": 5,
            "constraints": "0 trig, 0 sqrt, 0 table, 0 branch (single smooth rational on [0, +inf))",
            "knn_sufficiency_f": suf3f_pass,
            "knn_sufficiency_g": suf3g_pass,
        },
        "baselines": {
            "worldcode_xun73_lut1602_branch8": {
                "table_memory_bytes": 25632,
                "startup_quadrature_evals": 4806,
                "branch_discontinuity_at_x8": {"df": 9.94e-9, "dg": 1.48e-10},
                "f_metrics": evaluate_candidate(xun73_f, x3_test, f3_test, x3_stress, (-0.01, 0.55)),
                "g_metrics": evaluate_candidate(xun73_g, x3_test, g3_test, x3_stress, (-0.01, 0.55)),
            },
            "classical_heald1985": {
                "alu_fg_pair": 46,
                "f_metrics": evaluate_candidate(heald1985_f, x3_test, f3_test, x3_stress, (-0.01, 0.55)),
                "g_metrics": evaluate_candidate(heald1985_g, x3_test, g3_test, x3_stress, (-0.01, 0.55)),
            },
            "classical_as_7_3_32_33": {
                "alu_f": 14,
                "alu_g": 15,
                "f_metrics": evaluate_candidate(as7332_f, x3_test, f3_test, x3_stress, (-0.01, 0.55)),
                "g_metrics": evaluate_candidate(as7333_g, x3_test, g3_test, x3_stress, (-0.01, 0.55)),
            },
            "classical_gl8_quadrature_f": {
                "alu": 168,
                "f_metrics": evaluate_candidate(gl8_fresnel_f, x3_test, f3_test),
            },
            "classical_pade_raw_x": {
                "alu_f": pade3f_alu,
                "alu_g": pade3g_alu,
                "f_metrics": evaluate_candidate(pade3f_fn, x3_test, f3_test, x3_stress, (-0.05, 0.6)),
                "g_metrics": evaluate_candidate(pade3g_fn, x3_test, g3_test, x3_stress, (-0.05, 0.6)),
            },
            "blackbox_pysr_f": bb3f_pysr["best"],
            "blackbox_pse_f": bb3f_pse["best"],
            "llm_sr_parametric_f": {
                "expr": f"s * ({llm3f_expr})",
                "alu": compute_honest_alu_f83(llm3f_expr, 1),
                "metrics": evaluate_candidate(lambda Xq: _llmsr3_eval(th3f, Xq, 1), x3_test, f3_test, x3_stress, (-0.01, 0.55)),
            },
            "llm_sr_parametric_g": {
                "expr": f"s**3 * ({llm3g_expr})",
                "alu": compute_honest_alu_f83(llm3g_expr, 3),
                "metrics": evaluate_candidate(lambda Xq: _llmsr3_eval(th3g, Xq, 3), x3_test, g3_test, x3_stress, (-0.01, 0.55)),
            },
        },
        "agent_results": {
            "f_agent_pysr_uniform": ag3f_pysr_u["best"],
            "f_agent_pysr_active_minimax": ag3f_pysr_am["best"],
            "f_agent_pysr_recip_minimax": ag3f_pysr_rec["best"],
            "f_agent_pse_uniform": ag3f_pse_u["best"],
            "f_agent_pse_active_minimax": ag3f_pse_am["best"],
            "g_agent_pysr_uniform": ag3g_pysr_u["best"],
            "g_agent_pysr_active_minimax": ag3g_pysr_am["best"],
            "g_agent_pse_uniform": ag3g_pse_u["best"],
            "g_agent_pse_active_minimax": ag3g_pse_am["best"],
            "f_pareto_certified": ag3f_pysr_rec["pareto_certified"] if f83f_mode == "div" else ag3f_pysr_am["pareto_certified"],
            "g_pareto_certified": ag3g_pysr_am["pareto_certified"],
        },
        "champion": {
            "f_source": f83f_src,
            "f_full_formula": (
                f"f(x) = s / ({f83f_champ['expr']})  [s = 1/(1+x)]"
                if f83f_mode == "div"
                else f"f(x) = s * ({f83f_champ['expr']})  [s = 1/(1+x)]"
            ),
            "f_alu": f83f_champ["alu"],
            "f_metrics": f83f_champ["metrics"],
            "f_interval_certificate": f83f_champ.get("interval_certificate"),
            "g_source": f83g_src,
            "g_full_formula": f"g(x) = s^3 * ({f83g_champ['expr']})  [s = 1/(1+x)]",
            "g_alu": f83g_champ["alu"],
            "g_metrics": f83g_champ["metrics"],
            "g_interval_certificate": f83g_champ.get("interval_certificate"),
            "reconstructed_C_metrics": evaluate_candidate(champ_C, x3_test, C3_ex),
            "reconstructed_S_metrics": evaluate_candidate(champ_S, x3_test, S3_ex),
        },
    }

    # =========================================================================
    # TASK F8.4: Scaled Modified Bessel e^-x I0(x)
    # =========================================================================
    print("[EVAL] F8.4 Scaled Modified Bessel e^-x I0(x) ...")
    x4_test = np.linspace(0.0, 30.0, 4001).reshape(-1, 1)
    y4_test = oracle_f84_bessel_i0e(x4_test)
    # Stress test covers x=0 to x=10000!
    x4_stress = np.concatenate([[0.0, 1e-8, 1e-5], np.linspace(0.0, 30.0, 200), [100.0, 500.0, 10000.0]]).reshape(-1, 1)

    Z4_suf, w4_suf, sw4_suf = phi_f84_features(x4_test)
    suf4_pass = check_invariant_sufficiency(Z4_suf, y4_test / sw4_suf, min_psnr_db=55.0)

    # World-Code 1: debo-flow 45-term power series * exp(-x)
    def worldcode_debo_series45(Xq):
        x = np.asarray(Xq).reshape(-1)
        dt = x.dtype
        s = np.zeros_like(x, dtype=dt)
        term = np.ones_like(x, dtype=dt)
        for k in range(45):
            s = s + term
            term = term * (dt.type(0.25) * x * x) / dt.type((k + 1) * (k + 1))
        return s * np.exp(-x)

    # World-Code 2: 64-step quadrature (1/pi)*int_0^pi exp(-x*(1-cos(th))) dth
    th64 = (np.arange(64) + 0.5) * (np.pi / 64.0)
    omc64 = 1.0 - np.cos(th64)
    def worldcode_quad64(Xq):
        x = np.asarray(Xq).reshape(-1)
        dt = x.dtype
        return np.mean(np.exp(-x[:, None] * omc64.astype(dt)[None, :]), axis=1)

    # Classical equal-budget Gauss-Legendre 4-pt & 8-pt quadrature
    def _make_gl_bessel(nq: int):
        nodes, weights = np.polynomial.legendre.leggauss(nq)
        omc = 1.0 - np.cos(0.5 * np.pi * (nodes + 1.0))
        w_th = 0.5 * weights
        def _fn(Xq):
            x = np.asarray(Xq).reshape(-1)
            dt = x.dtype
            return np.sum(w_th.astype(dt)[None, :] * np.exp(-x[:, None] * omc.astype(dt)[None, :]), axis=1)
        return _fn

    gl4_bessel = _make_gl_bessel(4)
    gl8_bessel = _make_gl_bessel(8)

    # Abramowitz & Stegun 9.8.1-9.8.2 (piecewise with branch at x=3.75 + exp + sqrt)
    def as_9_8_1_2(Xq):
        x = np.asarray(Xq).reshape(-1)
        dt = x.dtype
        out = np.empty_like(x, dtype=dt)
        m = x <= dt.type(3.75)
        t1 = (x[m] / dt.type(3.75)) ** 2
        i0_lo = (
            dt.type(1.0)
            + t1 * (dt.type(3.5156229)
            + t1 * (dt.type(3.0899424)
            + t1 * (dt.type(1.2067492)
            + t1 * (dt.type(0.2659732)
            + t1 * (dt.type(0.0360768)
            + t1 * dt.type(0.0045813))))))
        )
        out[m] = i0_lo * np.exp(-x[m])
        xh = x[~m]
        t2 = dt.type(3.75) / xh
        i0e_hi = (
            dt.type(0.39894228)
            + t2 * (dt.type(0.01328592)
            + t2 * (dt.type(0.00225319)
            + t2 * (dt.type(-0.00157565)
            + t2 * (dt.type(0.00916281)
            + t2 * (dt.type(-0.02057706)
            + t2 * (dt.type(0.02635537)
            + t2 * (dt.type(-0.01647633)
            + t2 * dt.type(0.00392377))))))))
        ) / np.sqrt(xh)
        out[~m] = i0e_hi
        return out

    X4_tr = sample_f84(600, seed=401)
    y4_tr = oracle_f84_bessel_i0e(X4_tr)
    Z4_tr, w4_tr, sw4_tr = phi_f84_features(X4_tr)
    pade4_fn, pade4_alu, _ = _fit_pade_1d(X4_tr[:, 0], y4_tr, deg_p=2, deg_q=3)

    # LLM-SR baseline: sqrt(w) * (c0 + c1*w + c2*w^2) / (1 + c3^2*w + c4^2*w^2)
    def _llmsr4_eval(th, Xq):
        _, wq, swq = phi_f84_features(Xq, dtype=Xq.dtype)
        dt = Xq.dtype
        num = dt.type(th[0]) + dt.type(th[1]) * wq + dt.type(th[2]) * wq * wq
        den = dt.type(1.0) + dt.type(th[3] ** 2) * wq + dt.type(th[4] ** 2) * wq * wq
        return swq * (num / den)

    sol_llm4 = opt.least_squares(
        lambda th: _llmsr4_eval(th, X4_tr) - y4_tr,
        np.array([0.39894, 0.3, 0.3, 0.5, 0.5]), method="trf", max_nfev=300
    )
    th_llm4 = sol_llm4.x
    llm4_expr = f"({th_llm4[0]:.6f} + {th_llm4[1]:.6f}*w + {th_llm4[2]:.6f}*w**2) / (1.0 + {th_llm4[3]**2:.6f}*w + {th_llm4[4]**2:.6f}*w**2)"

    # Interval certification on w in [0, 1] => certifies ALL of x in [0, +infinity)!
    iv_f84 = lambda ex: certify_expression_zero_pole_iv(
        ex, ["w"], lambda w_iv: (w_iv,), [(0.0, 1.0)], outer_positive_check=False, subdivisions=48
    )

    def recon_f84_typed(Xq, ex, dt):
        Zq, wq, swq = phi_f84_features(Xq, dtype=dt)
        return swq * eval_sympy_expr(ex, Zq, ["w"], dtype=dt)

    bb4_pysr = _select_best_certified(
        [r["expr"] for r in pysr_data["F8.4"]["blackbox_pysr"]["pareto"]],
        ["x"], lambda Xq, ex, dt: eval_sympy_expr(ex, Xq, ["x"], dtype=dt),
        X4_tr, X4_tr, y4_tr, lambda Xq, v: v,
        x4_test, y4_test, x4_stress, (-0.05, 1.1),
        lambda ex: estimate_expr_alu(ex, 0),
        lambda ex: certify_expression_zero_pole_iv(ex, ["x"], lambda x_iv: (x_iv,), [(0.0, 30.0)], False, 32),
        polish=False, max_alu=80,
    )
    bb4_pse = _select_best_certified(
        [r["expr"] for r in pse_data["F8.4"]["blackbox_pse"]["top_survivors"]],
        ["x"], lambda Xq, ex, dt: eval_sympy_expr(ex, Xq, ["x"], dtype=dt),
        X4_tr, X4_tr, y4_tr, lambda Xq, v: v,
        x4_test, y4_test, x4_stress, (-0.05, 1.1),
        lambda ex: estimate_expr_alu(ex, 0),
        lambda ex: certify_expression_zero_pole_iv(ex, ["x"], lambda x_iv: (x_iv,), [(0.0, 30.0)], False, 32),
        polish=False, max_alu=80,
    )

    ag4_pysr_u = _select_best_certified(
        [r["expr"] for r in pysr_data["F8.4"]["agent_pysr_uniform"]["pareto"]],
        ["w"], recon_f84_typed, X4_tr, Z4_tr, y4_tr, lambda Xq, v: phi_f84_features(Xq)[2] * v,
        x4_test, y4_test, x4_stress, (0.0, 1.05), compute_honest_alu_f84, iv_f84, polish=True, max_alu=48,
    )
    ag4_pysr_am = _select_best_certified(
        [r["expr"] for r in pysr_data["F8.4"]["agent_pysr_active_minimax"]["pareto"]],
        ["w"], recon_f84_typed, X4_tr, Z4_tr, y4_tr, lambda Xq, v: phi_f84_features(Xq)[2] * v,
        x4_test, y4_test, x4_stress, (0.0, 1.05), compute_honest_alu_f84, iv_f84, polish=True, max_alu=48,
    )
    ag4_pse_u = _select_best_certified(
        [r["expr"] for r in pse_data["F8.4"]["agent_pse_uniform"]["top_survivors"]],
        ["w"], recon_f84_typed, X4_tr, Z4_tr, y4_tr, lambda Xq, v: phi_f84_features(Xq)[2] * v,
        x4_test, y4_test, x4_stress, (0.0, 1.05), compute_honest_alu_f84, iv_f84, polish=True, max_alu=48,
    )
    ag4_pse_am = _select_best_certified(
        [r["expr"] for r in pse_data["F8.4"]["agent_pse_active_minimax"]["top_survivors"]],
        ["w"], recon_f84_typed, X4_tr, Z4_tr, y4_tr, lambda Xq, v: phi_f84_features(Xq)[2] * v,
        x4_test, y4_test, x4_stress, (0.0, 1.05), compute_honest_alu_f84, iv_f84, polish=True, max_alu=48,
    )

    f84_pool = [
        ("Agent+PySR (Active Minimax)", ag4_pysr_am["best"]),
        ("Agent+PySR (Uniform)", ag4_pysr_u["best"]),
        ("Agent+PSE (Active Minimax)", ag4_pse_am["best"]),
        ("Agent+PSE (Uniform)", ag4_pse_u["best"]),
    ]
    f84_champ_src, f84_champ = max(
        [x for x in f84_pool if x[1].get("interval_certificate", {}).get("certified_pole_free")],
        key=lambda x: x[1]["metrics"]["psnr_fp64_db"],
        default=f84_pool[0],
    )

    # Also verify global accuracy across [0, 1000] for F8.4 champion
    x4_inf = np.concatenate([np.linspace(0.0, 30.0, 2000), np.geomspace(30.0, 10000.0, 2000)]).reshape(-1, 1)
    y4_inf = oracle_f84_bessel_i0e(x4_inf)
    f84_inf_eval = evaluate_candidate(
        lambda Xq: recon_f84_typed(Xq, f84_champ["expr"], np.float64),
        x4_inf, y4_inf,
        pred_fn_fp32=lambda Xq: recon_f84_typed(Xq, f84_champ["expr"], np.float32),
        data_range=1.0,
    )

    results["tasks"]["F8.4"] = {
        "repo": "debo-flow/Schrodinger-Equation-Solver & CW106/ascii-live-wallpaper",
        "function": "_besselI0e(x) = exp(-x)*I0(x)",
        "equation": "exp(-x)*I0(x) = (1/pi) * int_0^pi exp(-x*(1-cos(theta))) dtheta",
        "domain": {"x": [0.0, 30.0], "certified_infinite_horizon": "[0, +inf) via w = 1/(1+x) in [0, 1]"},
        "physics_reduction": {
            "phi_definition": "w = 1 / (1 + x); exp(-x)*I0(x) = sqrt(w) * H(w)",
            "phi_alu": 9,
            "constraints": "1 sqrt, 0 exp, 0 trig, 0 loop, branchless on [0, +inf)",
            "knn_sufficiency_pass": suf4_pass,
        },
        "baselines": {
            "worldcode_debo_series45": {
                "alu": 45 * 8 + 8,
                "note": "Overflows/fails in float32 for large x (>88) when unscaled",
                "metrics": evaluate_candidate(worldcode_debo_series45, x4_test, y4_test, x4_stress[:203], (0.0, 1.05)),
            },
            "worldcode_quad64": {
                "alu": 64 * 10 + 64,
                "metrics": evaluate_candidate(worldcode_quad64, x4_test, y4_test, x4_stress, (0.0, 1.05)),
            },
            "classical_gl4_quadrature": {
                "alu": 4 * 10 + 8,
                "metrics": evaluate_candidate(gl4_bessel, x4_test, y4_test, x4_stress, (0.0, 1.05)),
            },
            "classical_gl8_quadrature": {
                "alu": 8 * 10 + 16,
                "metrics": evaluate_candidate(gl8_bessel, x4_test, y4_test, x4_stress, (0.0, 1.05)),
            },
            "classical_as_9_8_1_2_piecewise": {
                "alu": 32,
                "note": "Requires branch at x=3.75 + exp() for x<=3.75 and sqrt() for x>3.75",
                "metrics": evaluate_candidate(as_9_8_1_2, x4_test, y4_test, x4_stress, (0.0, 1.05)),
            },
            "classical_pade_raw_x": {
                "alu": pade4_alu,
                "metrics": evaluate_candidate(pade4_fn, x4_test, y4_test, x4_stress, (-0.05, 1.05)),
            },
            "blackbox_pysr": bb4_pysr["best"],
            "blackbox_pse": bb4_pse["best"],
            "llm_sr_parametric": {
                "expr": f"sqrt(w) * ({llm4_expr})",
                "alu": compute_honest_alu_f84(llm4_expr),
                "metrics": evaluate_candidate(lambda Xq: _llmsr4_eval(th_llm4, Xq), x4_test, y4_test, x4_stress, (0.0, 1.05)),
            },
        },
        "agent_results": {
            "agent_pysr_uniform": ag4_pysr_u["best"],
            "agent_pysr_active_minimax": ag4_pysr_am["best"],
            "agent_pse_uniform": ag4_pse_u["best"],
            "agent_pse_active_minimax": ag4_pse_am["best"],
            "pareto_certified": ag4_pysr_am["pareto_certified"],
        },
        "champion": {
            "source": f84_champ_src,
            "full_formula": f"exp(-x)*I0(x) = sqrt(w) * ({f84_champ['expr']})  [w = 1/(1+x)]",
            "H_expr": f84_champ["expr"],
            "alu": f84_champ["alu"],
            "metrics": f84_champ["metrics"],
            "infinite_horizon_0_to_10000_metrics": f84_inf_eval,
            "interval_certificate": f84_champ.get("interval_certificate"),
        },
    }

    OUT_JSON.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[EVAL] Saved complete F8 results to {OUT_JSON}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Run WorldLoop-Bench-32 Family F8 discovery & certification")
    parser.add_argument("--phase", choices=["all", "pse", "pysr", "eval"], default="all")
    args = parser.parse_args()

    if args.phase == "pse":
        run_phase_pse()
    elif args.phase == "pysr":
        run_phase_pysr()
    elif args.phase == "eval":
        run_phase_eval()
    else:
        script = str(Path(__file__).resolve())
        t0 = time.perf_counter()
        print("=== [F8] Step 1/3: Isolated PSE / PSRN Backend ===")
        subprocess.run([sys.executable, "-u", script, "--phase", "pse"], check=True)
        print("=== [F8] Step 2/3: Isolated PySR 2.7.3 Backend (JULIA_NUM_THREADS=2) ===")
        env = os.environ.copy()
        env["JULIA_NUM_THREADS"] = "2"
        subprocess.run([sys.executable, "-u", script, "--phase", "pysr"], env=env, check=True)
        print("=== [F8] Step 3/3: Unified Baselines, FP32 Audit & mpmath.iv Zero-Pole Certification ===")
        res = run_phase_eval()
        print(f"=== [F8] ALL DONE in {time.perf_counter() - t0:.1f}s ===")
        for tid in ["F8.1", "F8.2", "F8.3", "F8.4"]:
            ch = res["tasks"][tid]["champion"]
            if tid == "F8.3":
                print(
                    f"  {tid}: f={ch['f_metrics']['psnr_fp64_db']} dB (fp32 {ch['f_metrics']['psnr_fp32_db']} dB, ALU {ch['f_alu']}, cert={ch['f_interval_certificate']['certified_pole_free']}) | "
                    f"g={ch['g_metrics']['psnr_fp64_db']} dB (fp32 {ch['g_metrics']['psnr_fp32_db']} dB, ALU {ch['g_alu']}, cert={ch['g_interval_certificate']['certified_pole_free']})"
                )
            else:
                print(
                    f"  {tid}: {ch['metrics']['psnr_fp64_db']} dB (fp32 {ch['metrics']['psnr_fp32_db']} dB, ALU {ch['alu']}, cert={ch['interval_certificate']['certified_pole_free']}) | {ch['full_formula']}"
                )


if __name__ == "__main__":
    main()
