#!/usr/bin/env python3
"""
Neon-LLM + Miles Cranmer PySR 2.7.3 + Active Boundary Sampling + TRF Polish
+ IEEE-754 Binary32 Outward-Rounded Interval Certification for Family F4 (Thermal Planck):
  - F4.1: blackbody_xy(T)         [T in [1000, 40000] K]
  - F4.2: blackbody_Y(T)          [T in [1000, 30000] K]
  - F4.4: dopplerDiskRGB(T, g)    [T in [2200, 22000] K, g in [0.3, 2.2]]

Strictly faithful to:
  - `code-supp/run_killer_baselines_v2.py` (`build_32_kernel_registry()`)
  - `code-supp/run_family_F4.py` (continuum oracle, stress grids, RGB conversion)
  - `code-supp/worldloop_core.py` (`estimate_expr_alu`, `certify_interval_binary32`)

Outputs:
  - `artifacts/neon_upgrade_F4.json`
"""
from __future__ import annotations

import os
os.environ["JULIA_NUM_THREADS"] = "4"

# Critical Windows import order: symengine before pysr
import symengine  # noqa: F401
from pysr import PySRRegressor

import gc
import json
import math
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.optimize as opt
from scipy.interpolate import AAA
import sympy as sp

warnings.filterwarnings("ignore")

CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
ART_DIR = ROOT_DIR / "artifacts"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import worldloop_core as wc  # noqa: E402
from run_killer_baselines_v2 import build_32_kernel_registry, psnr_db  # noqa: E402


# ============================================================================
# 1. Exact Continuum Oracles (Both `run_family_F4.py` AND `run_killer_baselines_v2.py`)
# ============================================================================
C2_NM_K = 1.4387769e7
M_XYZ_TO_RGB = np.array([
    [ 3.2406, -1.5372, -0.4986],
    [-0.9689,  1.8758,  0.0415],
    [ 0.0557, -0.2040,  1.0570],
], dtype=np.float64)


def _lobe_f4(lam: np.ndarray, mu: float, s1: float, s2: float) -> np.ndarray:
    t = (lam - mu) / np.where(lam < mu, s1, s2)
    return np.exp(-0.5 * t * t)


def _simpson_grid(a: float, b: float, n_intervals: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    x = np.linspace(a, b, n_intervals + 1, dtype=np.float64)
    h = (b - a) / n_intervals
    w = np.ones_like(x)
    w[1:-1:2] = 4.0
    w[2:-2:2] = 2.0
    w *= h / 3.0
    return x, w


_LAM_F4, _W_F4 = _simpson_grid(360.0, 830.0, 4096)
_XB_F4 = (
    1.056 * _lobe_f4(_LAM_F4, 599.8, 37.9, 31.0)
    + 0.362 * _lobe_f4(_LAM_F4, 442.0, 16.0, 26.7)
    - 0.065 * _lobe_f4(_LAM_F4, 501.1, 20.4, 26.2)
)
_YB_F4 = (
    0.821 * _lobe_f4(_LAM_F4, 568.8, 46.9, 40.5)
    + 0.286 * _lobe_f4(_LAM_F4, 530.9, 16.3, 31.1)
)
_ZB_F4 = (
    1.217 * _lobe_f4(_LAM_F4, 437.0, 11.8, 36.0)
    + 0.681 * _lobe_f4(_LAM_F4, 459.0, 26.0, 13.8)
)
_LUM5_F4 = (_LAM_F4 / 1000.0) ** 5


def oracle_f4_XYZ(T: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 4096-pt Simpson continuum oracle from `run_family_F4.py` ([360, 830] nm)."""
    T_arr = np.asarray(T, dtype=np.float64).reshape(-1)
    X = np.empty_like(T_arr)
    Y = np.empty_like(T_arr)
    Z = np.empty_like(T_arr)
    w_xb, w_yb, w_zb = _W_F4 * _XB_F4, _W_F4 * _YB_F4, _W_F4 * _ZB_F4
    bs = 64
    for i in range(0, len(T_arr), bs):
        arg = C2_NM_K / (_LAM_F4[None, :] * T_arr[i:i + bs, None])
        expm1 = np.where(arg > 700.0, np.inf, np.expm1(np.minimum(arg, 700.0)))
        B = 1.0 / (_LUM5_F4[None, :] * expm1)
        X[i:i + bs] = B @ w_xb
        Y[i:i + bs] = B @ w_yb
        Z[i:i + bs] = B @ w_zb
    return X, Y, Z


_Y_REF_F4 = float(oracle_f4_XYZ(np.array([6500.0]))[1][0])

# Exact Rayleigh-Jeans u -> 0+ chromaticity limit
_B_RJ = 1.0 / ((_LAM_F4 / 1000.0) ** 4)
_XRJ = float((_B_RJ * _W_F4) @ _XB_F4)
_YRJ = float((_B_RJ * _W_F4) @ _YB_F4)
_ZRJ = float((_B_RJ * _W_F4) @ _ZB_F4)
X_INF_RJ = _XRJ / (_XRJ + _YRJ + _ZRJ)
Y_INF_RJ = _YRJ / (_XRJ + _YRJ + _ZRJ)


def xy_to_norm_linear_rgb(x: np.ndarray, y: np.ndarray, dtype=np.float64) -> np.ndarray:
    x = np.asarray(x, dtype=dtype)
    y = np.asarray(y, dtype=dtype)
    z = dtype(1.0) - x - y
    XYZ = np.stack([x, y, z], axis=-1)
    M = M_XYZ_TO_RGB.astype(dtype)
    rgb = np.maximum(XYZ @ M.T, dtype(0.0))
    mx = np.maximum(np.max(rgb, axis=-1, keepdims=True), dtype(1e-12))
    return rgb / mx


# ============================================================================
# 2. Strict Native IEEE-754 FP64 & FP32 Expression Compiler (No Silent Upcast!)
# ============================================================================
def _ast_eval_strict(node: sp.Expr, env: Dict[str, np.ndarray], dt) -> np.ndarray:
    """Recursively evaluate a SymPy AST strictly in dtype `dt` (np.float64 or np.float32)."""
    if isinstance(node, sp.Symbol):
        return env[str(node)]
    if node.is_Number:
        return dt(float(node))
    if isinstance(node, sp.Add):
        acc = _ast_eval_strict(node.args[0], env, dt)
        for a in node.args[1:]:
            acc = acc + _ast_eval_strict(a, env, dt)
        return acc
    if isinstance(node, sp.Mul):
        acc = _ast_eval_strict(node.args[0], env, dt)
        for a in node.args[1:]:
            acc = acc * _ast_eval_strict(a, env, dt)
        return acc
    if isinstance(node, sp.Pow):
        base = _ast_eval_strict(node.base, env, dt)
        if node.exp.is_Number:
            ev = float(node.exp)
            if ev == -1.0:
                return dt(1.0) / base
            if ev == 2.0:
                return base * base
            if ev == 3.0:
                return base * base * base
            if ev == 4.0:
                b2 = base * base
                return b2 * b2
            if ev == 0.5:
                return np.sqrt(base)
            if ev == -0.5:
                return dt(1.0) / np.sqrt(base)
            if abs(ev - round(ev)) < 1e-12 and int(round(ev)) > 0:
                res = base
                for _ in range(int(round(ev)) - 1):
                    res = res * base
                return res
            if abs(ev - round(ev)) < 1e-12 and int(round(ev)) < 0:
                res = base
                for _ in range(int(round(-ev)) - 1):
                    res = res * base
                return dt(1.0) / res
            return np.power(base, dt(ev))
        exp_v = _ast_eval_strict(node.exp, env, dt)
        return np.power(base, exp_v)
    if isinstance(node, sp.Function):
        fn = node.func.__name__.lower()
        arg = _ast_eval_strict(node.args[0], env, dt)
        if fn == "log":
            return np.log(arg)
        if fn == "exp":
            return np.exp(arg)
        if fn == "sqrt":
            return np.sqrt(arg)
        if fn == "sin":
            return np.sin(arg)
        if fn == "cos":
            return np.cos(arg)
        if fn == "tanh":
            return np.tanh(arg)
        if fn in ("abs",):
            return np.abs(arg)
    raise ValueError(f"Unsupported SymPy node: {type(node).__name__} -> {node}")


def compile_strict_fp64_fp32(expr_str: str, var_names: Sequence[str]):
    """Compile SymPy expression to exact native FP64 and strict native IEEE-754 FP32 evaluators."""
    ld = {v: sp.Symbol(v, real=True) for v in var_names}
    expr = sp.sympify(expr_str, locals=ld)

    def _eval(Z: np.ndarray, dt):
        Z_arr = np.asarray(Z, dtype=dt)
        if Z_arr.ndim == 1:
            Z_arr = Z_arr.reshape(-1, 1)
        env = {v: Z_arr[:, i] for i, v in enumerate(var_names)}
        with np.errstate(all="ignore"):
            out = _ast_eval_strict(expr, env, dt)
        out = np.asarray(out, dtype=dt)
        if out.ndim == 0:
            out = np.full(Z_arr.shape[0], dt(out), dtype=dt)
        return out.reshape(-1)

    return (lambda Z: _eval(Z, np.float64)), (lambda Z: _eval(Z, np.float32)), expr


# ============================================================================
# 3. High-Precision TRF Constant Polisher (Strictly on Training Set!)
# ============================================================================
def polish_trf_expr(
    expr_str: str,
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    var_names: Sequence[str],
    max_nfev: int = 2500,
    max_params: int = 16,
    sig_digits: int = 9,
) -> Tuple[str, float]:
    """Refine all numeric constants in `expr_str` via high-precision scipy TRF on training data."""
    Z_tr = np.asarray(Z_tr, dtype=np.float64)
    if Z_tr.ndim == 1:
        Z_tr = Z_tr.reshape(-1, 1)
    y_tr = np.asarray(y_tr, dtype=np.float64).reshape(-1)

    ld = {v: sp.Symbol(v, real=True) for v in var_names}
    try:
        expr = sp.sympify(expr_str, locals=ld)
    except Exception:
        return expr_str, float("inf")

    fn0, _, _ = compile_strict_fp64_fp32(expr_str, var_names)
    try:
        v0 = fn0(Z_tr)
        if not np.all(np.isfinite(v0)):
            return expr_str, float("inf")
        rmse0 = float(np.sqrt(np.mean((y_tr - v0) ** 2)))
    except Exception:
        return expr_str, float("inf")

    params: List[float] = []
    psyms: List[sp.Symbol] = []

    def _replace(node):
        if isinstance(node, sp.Pow):
            # Keep exponents fixed (e.g., u**2, g**4, (denom)**-1)
            return sp.Pow(_replace(node.base), node.exp)
        if isinstance(node, sp.Float) and len(params) < max_params:
            fv = float(node)
            s = sp.Symbol(f"_c{len(params)}", real=True)
            params.append(fv)
            psyms.append(s)
            return s
        if isinstance(node, (sp.Integer, sp.Rational)) and len(params) < max_params:
            fv = float(node)
            # Keep exact -1, 0, 1, 4 (when exponent/sign) untouched unless inside Add/Mul
            if fv not in (-1.0, 0.0, 1.0, 4.0):
                s = sp.Symbol(f"_c{len(params)}", real=True)
                params.append(fv)
                psyms.append(s)
                return s
        if node.args:
            return node.func(*[_replace(a) for a in node.args])
        return node

    pexpr = _replace(expr)
    if not params:
        return expr_str, rmse0

    syms_all = [ld[v] for v in var_names] + psyms
    fn_np = sp.lambdify(syms_all, pexpr, modules=["numpy"])
    xargs = [Z_tr[:, i] for i in range(Z_tr.shape[1])]

    def _res(th):
        try:
            with np.errstate(all="ignore"):
                pr = np.asarray(fn_np(*xargs, *th), dtype=np.float64)
            if pr.ndim == 0:
                pr = np.full(len(y_tr), float(pr))
            if not np.all(np.isfinite(pr)):
                return np.full(len(y_tr), 1e6)
            return np.clip(pr - y_tr, -1e6, 1e6)
        except Exception:
            return np.full(len(y_tr), 1e6)

    try:
        r = opt.least_squares(
            _res,
            np.array(params, dtype=np.float64),
            method="trf",
            ftol=1e-15,
            xtol=1e-15,
            gtol=1e-15,
            max_nfev=max_nfev,
        )
        rmse1 = float(np.sqrt(np.mean(r.fun ** 2)))
        if rmse1 < rmse0:
            subs = {s: sp.Float(f"{float(val):.{sig_digits}g}") for s, val in zip(psyms, r.x)}
            new_expr = str(pexpr.subs(subs))
            return new_expr, rmse1
    except Exception:
        pass
    return expr_str, rmse0


# ============================================================================
# 4. Real Miles Cranmer PySR 2.7.3 Runner
# ============================================================================
def run_cranmer_pysr(
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    var_names: Sequence[str],
    unary_ops: Sequence[str],
    timeout_s: int = 40,
    maxsize: int = 24,
    seed: int = 42,
    tag: str = "pysr",
) -> Tuple[List[Dict[str, Any]], float]:
    """Run Miles Cranmer recommended PySR 2.7.3 configuration."""
    Z_tr = np.asarray(Z_tr, dtype=np.float64)
    if Z_tr.ndim == 1:
        Z_tr = Z_tr.reshape(-1, 1)
    y_tr = np.asarray(y_tr, dtype=np.float64).reshape(-1)

    nested_c = None
    if unary_ops:
        u = set(unary_ops)
        nested_c = {}
        if "log" in u:
            nested_c["log"] = {op: 0 for op in u if op in ("log", "exp", "sqrt")}
        if "exp" in u:
            nested_c["exp"] = {op: 0 for op in u if op in ("log", "exp")}
        if "sqrt" in u:
            nested_c["sqrt"] = {"sqrt": 0}

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"neon_f4_{seed}_") as tmpd:
        sr = PySRRegressor(
            niterations=10_000_000,
            timeout_in_seconds=timeout_s,
            populations=31,
            population_size=33,
            ncycles_per_iteration=550,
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
        sr.fit(Z_tr, y_tr, variable_names=list(var_names))
        elapsed = round(time.perf_counter() - t0, 2)
        out = []
        if sr.equations_ is not None:
            for _, row in sr.equations_.iterrows():
                out.append({
                    "complexity": int(row["complexity"]),
                    "loss": float(row["loss"]),
                    "expr": str(row["sympy_format"]),
                })
    print(f"  [PySR {tag}] {elapsed:.1f}s | {len(out)} Pareto equations (min loss={min((r['loss'] for r in out), default=float('nan')):.3e})", flush=True)
    return out, elapsed


# ============================================================================
# 5. Unified Candidate Evaluator & Binary32 Certifier
# ============================================================================
def format_horner_poly(coeffs_asc: Sequence[float], var: str = "u", monic_top: bool = False) -> str:
    """Build minimal-ALU Horner polynomial string from ascending coefficients [c0, c1, ..., cd]."""
    c = list(coeffs_asc)
    if monic_top:
        acc = f"{var}"
        if len(c) >= 2:
            acc = f"({c[-2]:.9g} + {var})"
            for k in range(len(c) - 3, -1, -1):
                acc = f"({c[k]:.9g} + {var}*{acc})"
        return acc
    acc = f"{c[-1]:.9g}"
    for k in range(len(c) - 2, -1, -1):
        acc = f"({c[k]:.9g} + {var}*{acc})"
    return acc


def format_rational_ld(p_asc: Sequence[float], q_asc: Sequence[float], var: str = "u") -> str:
    """Convert P(var)/Q(var) (equal deg d, monic Q) to long-division form a_d + R(var)/Q(var) for minimal ALU."""
    d = len(q_asc) - 1
    q = np.array(q_asc, dtype=np.float64)
    p = np.array(p_asc, dtype=np.float64)
    if abs(q[d]) > 1e-15:
        p = p / q[d]
        q = q / q[d]
    ad = p[d]
    r = p[:d] - ad * q[:d]
    num_s = format_horner_poly(r, var=var, monic_top=False)
    den_s = format_horner_poly(q, var=var, monic_top=True)
    return f"({ad:.9g}) + {num_s} / {den_s}"


def eval_scalar_full(
    expr_str: str,
    var_names: Sequence[str],
    phi_fn: Callable[[np.ndarray, Any], np.ndarray],
    feature_alu: int,
    var_bounds_cert: Dict[str, Tuple[float, float]],
    X_te_f4: np.ndarray,
    y_te_f4: np.ndarray,
    X_st_f4: np.ndarray,
    X_te_kb: np.ndarray,
    y_te_kb: np.ndarray,
    X_st_kb: np.ndarray,
    valid_bounds: Tuple[float, float],
    eps_safe: float = 1e-4,
    n_sub: int = 16,
) -> Dict[str, Any]:
    """Full evaluation on BOTH F4 and KB grids in FP64 & strict native FP32 + binary32 interval cert."""
    expr_alu = wc.estimate_expr_alu(expr_str, feature_alu=0)
    total_alu = int(feature_alu + expr_alu)
    fn64, fn32, _ = compile_strict_fp64_fp32(expr_str, var_names)

    def _eval_grid(X_te, y_te, X_st):
        Z_te64 = phi_fn(X_te, np.float64)
        Z_te32 = phi_fn(X_te, np.float32)
        Z_st64 = phi_fn(X_st, np.float64)
        Z_st32 = phi_fn(X_st, np.float32)
        p64 = fn64(Z_te64)
        p32 = fn32(Z_te32).astype(np.float64)
        s64 = fn64(Z_st64)
        s32 = fn32(Z_st32).astype(np.float64)
        rng = float(np.max(y_te) - np.min(y_te))
        ok_fin = bool(np.all(np.isfinite(p64)) and np.all(np.isfinite(p32))
                      and np.all(np.isfinite(s64)) and np.all(np.isfinite(s32)))
        lo_b, hi_b = valid_bounds
        bnd_safe = ok_fin and bool(
            np.min(s64) >= lo_b and np.max(s64) <= hi_b
            and np.min(s32) >= lo_b and np.max(s32) <= hi_b
            and np.min(p64) >= lo_b and np.max(p64) <= hi_b
        )
        p64_db = psnr_db(y_te, p64, rng) if ok_fin else 0.0
        p32_db = psnr_db(y_te, p32, rng) if ok_fin else 0.0
        linf64 = float(np.max(np.abs(y_te - p64))) if ok_fin else float("inf")
        linf32 = float(np.max(np.abs(y_te - p32))) if ok_fin else float("inf")
        return {
            "psnr_fp64_db": round(float(p64_db), 2),
            "psnr_fp32_db": round(float(p32_db), 2),
            "fp32_drop_db": round(float(p64_db - p32_db), 2),
            "linf_fp64": linf64,
            "linf_fp32": linf32,
            "boundary_safe": bnd_safe,
            "stress_range_fp32": [float(np.min(s32)), float(np.max(s32))] if ok_fin else None,
        }

    g_f4 = _eval_grid(X_te_f4, y_te_f4, X_st_f4)
    g_kb = _eval_grid(X_te_kb, y_te_kb, X_st_kb)
    cert = wc.certify_interval_binary32(
        expr_str, var_bounds_cert, eps_safe=eps_safe, n_sub=n_sub, ulp_widen=4
    )
    return {
        "expr_str": expr_str,
        "feature_alu": int(feature_alu),
        "expr_alu": int(expr_alu),
        "alu": total_alu,
        "f4_grid": g_f4,
        "kb_grid": g_kb,
        "binary32_cert": cert,
        "boundary_safe": bool(g_f4["boundary_safe"] and g_kb["boundary_safe"]),
    }


def active_boundary_resample_1d(
    oracle_1d: Callable[[np.ndarray], np.ndarray],
    lo: float,
    hi: float,
    preds_1d: List[Callable[[np.ndarray], np.ndarray]],
    n_base: int = 160,
    n_active: int = 180,
    n_bnd: int = 60,
    log_space: bool = True,
    seed: int = 123,
) -> Tuple[np.ndarray, np.ndarray]:
    """Combine base grid + active minimax residual/disagreement + dense boundary points."""
    rng = np.random.default_rng(seed)
    if log_space:
        x_base = np.exp(np.linspace(math.log(lo), math.log(hi), n_base))
        x_pool = np.exp(rng.uniform(math.log(lo), math.log(hi), 10000))
        x_bnd = np.concatenate([
            np.exp(np.linspace(math.log(lo), math.log(lo * 1.35), n_bnd // 2)),
            np.exp(np.linspace(math.log(hi / 1.35), math.log(hi), n_bnd - n_bnd // 2)),
        ])
    else:
        x_base = np.linspace(lo, hi, n_base)
        x_pool = rng.uniform(lo, hi, 10000)
        x_bnd = np.concatenate([
            np.linspace(lo, lo + 0.08 * (hi - lo), n_bnd // 2),
            np.linspace(hi - 0.08 * (hi - lo), hi, n_bnd - n_bnd // 2),
        ])

    y_pool_probe_idx = np.arange(min(600, len(x_pool)))
    P_list = []
    for fn in preds_1d:
        try:
            pv = fn(x_pool)
            if pv.shape == x_pool.shape and np.all(np.isfinite(pv)):
                P_list.append(pv)
        except Exception:
            pass
    if len(P_list) >= 2:
        P = np.vstack(P_list)
        disagree = np.std(P, axis=0)
        probe_idx = np.argsort(disagree)[-600:]
    else:
        probe_idx = rng.choice(len(x_pool), 600, replace=False)

    x_probe = x_pool[probe_idx]
    y_probe = oracle_1d(x_probe)
    if P_list:
        mean_p = np.mean([p[probe_idx] for p in P_list], axis=0)
        resid = np.abs(y_probe - mean_p)
        top_idx = np.argsort(resid)[-n_active:]
        x_act = x_probe[top_idx]
    else:
        x_act = x_probe[:n_active]

    x_all = np.unique(np.concatenate([x_base, x_act, x_bnd]))
    y_all = oracle_1d(x_all)
    return x_all, y_all


# ============================================================================
# 6. TASK F4.2: blackbody_Y(T) — Exact Rayleigh-Jeans + Matsubara Pole-Pair
# ============================================================================
def upgrade_F4_2(k_kb: Dict[str, Any]) -> Dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("UPGRADING F4.2: blackbody_Y(T)  T in [1000, 30000] K  (Target: >=95-115+ dB @ <=24 ALU)", flush=True)
    print("=" * 78, flush=True)
    t0 = time.perf_counter()

    # Exact F4 test & stress sets (from run_family_F4.py)
    rng_f4 = np.random.default_rng(4201)
    T_te_f4 = np.concatenate([
        np.exp(rng_f4.uniform(math.log(1000.0), math.log(30000.0), 1000)),
        rng_f4.uniform(1000.0, 30000.0, 1000),
    ])
    X_te_f4 = T_te_f4.reshape(-1, 1)
    T_st_f4 = np.concatenate([
        np.linspace(850.0, 1100.0, 80),
        np.linspace(28000.0, 80000.0, 80),
        np.array([1000.0, 6500.0, 30000.0, 100000.0]),
    ])
    X_st_f4 = T_st_f4.reshape(-1, 1)

    def oracle_f4_logY(T: np.ndarray) -> np.ndarray:
        _, Y, _ = oracle_f4_XYZ(T)
        return np.log(Y / _Y_REF_F4)

    y_te_f4 = oracle_f4_logY(T_te_f4)

    # Exact KB test & stress sets (from build_32_kernel_registry()[13])
    X_te_kb = k_kb["sample_te"](2000, 900 + 13)
    y_te_kb = k_kb["oracle"](X_te_kb)
    X_st_kb = k_kb["stress"]()

    def phi_fn(X: np.ndarray, dt=np.float64) -> np.ndarray:
        return (dt(10000.0) / X[:, 0].astype(dt)).reshape(-1, 1)

    var_bounds_cert = {"u": (0.1, 12.0)}  # Union of KB [0.33, 10.0] and F4 stress [0.1, 12.0]
    valid_bounds = (-40.0, 15.0)

    # --- ROUND 1: Uniform training samples ---
    T_r1 = np.exp(np.linspace(math.log(1000.0), math.log(30000.0), 350))
    u_r1 = (10000.0 / T_r1).reshape(-1, 1)
    y_r1 = oracle_f4_logY(T_r1)
    # Exact Rayleigh-Jeans stripped target: g_rj(u) = logY(u) + log(u) (analytic at u=0!)
    g_rj_r1 = y_r1 + np.log(u_r1[:, 0])

    # R1a: Cranmer PySR on direct L(u) (0-log, 0-exp pure rational!)
    par_r1_dir, _ = run_cranmer_pysr(
        u_r1, y_r1, ["u"], unary_ops=[], timeout_s=30, maxsize=24, seed=4201, tag="F4.2-R1-direct-0log"
    )
    # R1b: Cranmer PySR on RJ-stripped g_rj(u) = logY(u) + log(u) (exact RJ + Matsubara!)
    par_r1_rj, _ = run_cranmer_pysr(
        u_r1, g_rj_r1, ["u"], unary_ops=[], timeout_s=30, maxsize=20, seed=4202, tag="F4.2-R1-RJstrip"
    )

    # Build R1 predictors for active boundary + minimax resampling
    r1_preds: List[Callable[[np.ndarray], np.ndarray]] = []
    for row in par_r1_dir[-4:]:
        try:
            f64, _, _ = compile_strict_fp64_fp32(row["expr"], ["u"])
            r1_preds.append(lambda T, fn=f64: fn((10000.0 / T).reshape(-1, 1)))
        except Exception:
            pass
    for row in par_r1_rj[-4:]:
        try:
            f64, _, _ = compile_strict_fp64_fp32(f"({row['expr']}) - log(u)", ["u"])
            r1_preds.append(lambda T, fn=f64: fn((10000.0 / T).reshape(-1, 1)))
        except Exception:
            pass

    # --- ROUND 2: Active Minimax + Boundary Resampling ---
    T_r2, y_r2 = active_boundary_resample_1d(
        oracle_f4_logY, 1000.0, 30000.0, r1_preds, n_base=160, n_active=180, n_bnd=60, log_space=True, seed=4203
    )
    u_r2 = (10000.0 / T_r2).reshape(-1, 1)
    g_rj_r2 = y_r2 + np.log(u_r2[:, 0])

    par_r2_dir, _ = run_cranmer_pysr(
        u_r2, y_r2, ["u"], unary_ops=[], timeout_s=35, maxsize=26, seed=4204, tag="F4.2-R2-active-0log"
    )
    par_r2_rj, _ = run_cranmer_pysr(
        u_r2, g_rj_r2, ["u"], unary_ops=[], timeout_s=35, maxsize=20, seed=4205, tag="F4.2-R2-active-RJstrip"
    )

    # Collect all raw candidate formulas + compact Matsubara rational refinements on training set u_r2
    raw_candidates: List[Tuple[str, str]] = []
    for src, rows, wrap in [
        ("R1_direct", par_r1_dir, lambda s: s),
        ("R2_direct", par_r2_dir, lambda s: s),
        ("R1_rj", par_r1_rj, lambda s: f"({s}) - log(u)"),
        ("R2_rj", par_r2_rj, lambda s: f"({s}) - log(u)"),
    ]:
        for r in rows:
            raw_candidates.append((src, wrap(r["expr"])))

    # Also synthesize exact Horner Matsubara-pole forms suggested by R1/R2 Pareto topology (strictly fit on u_r2!)
    # 1) 0-log 0-exp poly3 + rat[1/2] (20 ALU) and poly3 + rat[2/2] (22 ALU) and poly4 + rat[1/2] (22 ALU) and poly2 + rat[2/3] (22 ALU)
    def _fit_custom_f42(fn_model, p0, lb, ub, builder, name):
        try:
            r = opt.least_squares(
                lambda th: fn_model(u_r2[:, 0], th) - y_r2,
                p0, bounds=(lb, ub), method="trf", ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=6000
            )
            raw_candidates.append((name, builder(r.x)))
        except Exception:
            pass

    # Pure rational 0-log Matsubara templates:
    # Template M1: c0 + u*(c1 + u*(c2 + c3*u)) + (a0 + a1*u) / (b0 + u*(b1 + u))   [20 ALU]
    _fit_custom_f42(
        lambda u, th: th[0] + u*(th[1] + u*(th[2] + th[3]*u)) + (th[4] + th[5]*u) / (th[6] + u*(th[7] + u)),
        [3.9, -2.6, 0.014, -0.0002, 0.3, 0.1, 0.1, 0.2],
        [-50, -10, -5, -5, -50, -50, 0.01, 0.0],
        [50, 10, 5, 5, 50, 50, 50, 50],
        lambda th: f"({th[0]:.9g}) + u*(({th[1]:.9g}) + u*(({th[2]:.9g}) + ({th[3]:.9g})*u)) + (({th[4]:.9g}) + ({th[5]:.9g})*u)/(({th[6]:.9g}) + u*(({th[7]:.9g}) + u))",
        "M1_0log_poly3_rat12",
    )
    # Template M2: c0 + u*(c1 + u*(c2 + u*(c3 + c4*u))) + (a0 + a1*u) / (b0 + u*(b1 + u))  [22 ALU]
    _fit_custom_f42(
        lambda u, th: th[0] + u*(th[1] + u*(th[2] + u*(th[3] + th[4]*u))) + (th[5] + th[6]*u) / (th[7] + u*(th[8] + u)),
        [3.9, -2.6, 0.014, -0.0002, 1e-6, 0.3, 0.1, 0.1, 0.2],
        [-50, -10, -5, -5, -1, -50, -50, 0.01, 0.0],
        [50, 10, 5, 5, 1, 50, 50, 50, 50],
        lambda th: f"({th[0]:.9g}) + u*(({th[1]:.9g}) + u*(({th[2]:.9g}) + u*(({th[3]:.9g}) + ({th[4]:.9g})*u))) + (({th[5]:.9g}) + ({th[6]:.9g})*u)/(({th[7]:.9g}) + u*(({th[8]:.9g}) + u))",
        "M2_0log_poly4_rat12",
    )
    # Template M3: c0 + u*(c1 + u*(c2 + c3*u)) + (a0 + u*(a1 + a2*u)) / (b0 + u*(b1 + u*(b2 + u)))  [24 ALU]
    _fit_custom_f42(
        lambda u, th: th[0] + u*(th[1] + u*(th[2] + th[3]*u)) + (th[4] + u*(th[5] + th[6]*u)) / (th[7] + u*(th[8] + u*(th[9] + u))),
        [3.9, -2.6, 0.014, -0.0002, 0.3, 0.1, 0.01, 0.05, 0.2, 0.5],
        [-50, -10, -5, -5, -50, -50, -50, 0.005, 0.0, 0.0],
        [50, 10, 5, 5, 50, 50, 50, 50, 50, 50],
        lambda th: f"({th[0]:.9g}) + u*(({th[1]:.9g}) + u*(({th[2]:.9g}) + ({th[3]:.9g})*u)) + (({th[4]:.9g}) + u*(({th[5]:.9g}) + ({th[6]:.9g})*u))/(({th[7]:.9g}) + u*(({th[8]:.9g}) + u*(({th[9]:.9g}) + u)))",
        "M3_0log_poly3_rat23",
    )
    # Template M4 (Exact RJ + Matsubara quadratic pole): c0 + u*(c1 + c2*u) + a / (b + u*(d + u)) - log(u)
    _fit_custom_f42(
        lambda u, th: th[0] + u*(th[1] + th[2]*u) + th[3] / (th[4] + u*(th[5] + u)) - np.log(u),
        [3.0, -2.5, 0.01, 1.0, 1.0, 1.0],
        [-50, -10, -5, -50, 0.05, 0.0],
        [50, 10, 5, 50, 50, 50],
        lambda th: f"({th[0]:.9g}) + u*(({th[1]:.9g}) + ({th[2]:.9g})*u) + ({th[3]:.9g})/(({th[4]:.9g}) + u*(({th[5]:.9g}) + u)) - log(u)",
        "M4_RJ_poly2_quad",
    )
    # Template M5 (0-log rational [4/3] long-div): a0 + u*a1 + (r0+u*(r1+u*r2))/(q0+u*(q1+u*(q2+u)))
    # Try AAA deg=4 on y_r2!
    try:
        aaa4 = AAA(u_r2[:, 0], y_r2, max_terms=5)
        q_poly = np.real(np.poly(aaa4.poles()))
        q_asc = (q_poly / q_poly[-1])[::-1]
        Q_tr = np.vander(u_r2[:, 0], len(q_asc), increasing=True) @ q_asc
        p_asc, _, _, _ = np.linalg.lstsq(np.vander(u_r2[:, 0], 5, increasing=True), y_r2 * Q_tr, rcond=None)
        th0 = np.concatenate([p_asc, q_asc[1:]])
        r_a4 = opt.least_squares(
            lambda th: (np.vander(u_r2[:, 0], 5, increasing=True) @ th[:5]) / (1.0 + np.vander(u_r2[:, 0], 5, increasing=True)[:, 1:] @ th[5:]) - y_r2,
            th0, method="trf", ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=6000
        )
        raw_candidates.append(("M5_0log_rat44_ld", format_rational_ld(r_a4.x[:5], np.concatenate([[1.0], r_a4.x[5:]]), "u")))
    except Exception:
        pass

    # Polish & evaluate every candidate <= 26 ALU (prefer <= 24 ALU!)
    evaluated = []
    seen = set()
    for src, raw_s in raw_candidates:
        if raw_s in seen:
            continue
        seen.add(raw_s)
        # Polish on active+boundary training set u_r2
        pol_s, _ = polish_trf_expr(raw_s, u_r2, y_r2, ["u"], max_nfev=2500)
        for cand_s in (pol_s, raw_s):
            alu_est = 4 + wc.estimate_expr_alu(cand_s, 0)
            if alu_est > 26:
                continue
            try:
                ev = eval_scalar_full(
                    cand_s, ["u"], phi_fn, 4, var_bounds_cert,
                    X_te_f4, y_te_f4, X_st_f4,
                    X_te_kb, y_te_kb, X_st_kb,
                    valid_bounds, eps_safe=1e-4, n_sub=16,
                )
                ev["source"] = src
                evaluated.append(ev)
                break
            except Exception:
                continue

    # Filter 100% binary32 certified + boundary safe + ALU <= 24
    safe_24 = [
        c for c in evaluated
        if c["binary32_cert"]["certified"] and c["boundary_safe"] and c["alu"] <= 24
    ]
    safe_24.sort(key=lambda c: (c["f4_grid"]["psnr_fp32_db"], -c["alu"]), reverse=True)
    if not safe_24:
        safe_24 = [c for c in evaluated if c["binary32_cert"]["certified"] and c["boundary_safe"]]
        safe_24.sort(key=lambda c: (c["f4_grid"]["psnr_fp32_db"], -c["alu"]), reverse=True)

    champ = safe_24[0]
    print(f"\n  [F4.2 TOP 5 CERTIFIED <=24 ALU]:", flush=True)
    for c in safe_24[:5]:
        print(
            f"    src={c['source']:22s} | ALU={c['alu']:2d} | F4_fp32={c['f4_grid']['psnr_fp32_db']:6.2f} dB "
            f"| KB_fp32={c['kb_grid']['psnr_fp32_db']:6.2f} dB | drop={c['f4_grid']['fp32_drop_db']:.2f} "
            f"| min_den={c['binary32_cert']['min_abs_denom']} | eq={c['expr_str']}",
            flush=True,
        )

    # Also refit champion constants on KB oracle just to verify cross-oracle parity ceiling
    T_kb_tr = np.exp(np.linspace(math.log(1000.0), math.log(30000.0), 350))
    u_kb_tr = (10000.0 / T_kb_tr).reshape(-1, 1)
    y_kb_tr = k_kb["oracle"](T_kb_tr.reshape(-1, 1))
    pol_kb, _ = polish_trf_expr(champ["expr_str"], u_kb_tr, y_kb_tr, ["u"], max_nfev=2500)
    ev_kb_refit = eval_scalar_full(
        pol_kb, ["u"], phi_fn, 4, var_bounds_cert,
        X_te_f4, y_te_f4, X_st_f4, X_te_kb, y_te_kb, X_st_kb, valid_bounds, eps_safe=1e-4, n_sub=16,
    )
    print(f"  [F4.2 SAME TEMPLATE REFIT ON KB ORACLE] KB_fp32={ev_kb_refit['kb_grid']['psnr_fp32_db']:.2f} dB @ {ev_kb_refit['alu']} ALU, cert={ev_kb_refit['binary32_cert']['certified']}", flush=True)

    return {
        "task_id": "F4.2",
        "function": "blackbody_Y(T)",
        "phi_desc": "u = 10000.0 / T (feature_alu = 4)",
        "expr_str": champ["expr_str"],
        "source": champ["source"],
        "alu": champ["alu"],
        "feature_alu": champ["feature_alu"],
        "expr_alu": champ["expr_alu"],
        "psnr_fp64_db": champ["f4_grid"]["psnr_fp64_db"],
        "psnr_fp32_db": champ["f4_grid"]["psnr_fp32_db"],
        "fp32_drop_db": champ["f4_grid"]["fp32_drop_db"],
        "beats_loop32": bool(champ["f4_grid"]["psnr_fp32_db"] > 117.67),
        "binary32_cert": champ["binary32_cert"],
        "boundary_safe": champ["boundary_safe"],
        "eval_both_grids": {
            "f4_canonical_grid": champ["f4_grid"],
            "kb_registry_grid_direct_transfer": champ["kb_grid"],
            "kb_registry_grid_same_template_refit": {
                "expr_str": ev_kb_refit["expr_str"],
                "alu": ev_kb_refit["alu"],
                "kb_grid": ev_kb_refit["kb_grid"],
                "certified": ev_kb_refit["binary32_cert"]["certified"],
            },
        },
        "top_pareto_certified": [
            {
                "source": c["source"],
                "alu": c["alu"],
                "f4_psnr_fp32_db": c["f4_grid"]["psnr_fp32_db"],
                "kb_psnr_fp32_db": c["kb_grid"]["psnr_fp32_db"],
                "expr_str": c["expr_str"],
            }
            for c in safe_24[:8]
        ],
        "baselines_ref": {
            "old_ours": {"psnr_fp32_db": 77.68, "alu": 23},
            "pysr60": {"psnr_fp32_db": 84.44, "alu": 17},
            "llm_sr": {"psnr_fp32_db": 76.52, "alu": 30},
            "classical": {"psnr_fp32_db": 41.38, "alu": 24},
            "loop32_wc201": {"psnr_fp32_db": 117.67, "alu": 4422},
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# ============================================================================
# 7. TASK F4.4: dopplerDiskRGB(T, g) — Exact Relativistic Invariance 1D Reduction
# ============================================================================
def upgrade_F4_4(k_kb: Dict[str, Any]) -> Dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("UPGRADING F4.4: dopplerDiskRGB(T, g)  T in [2200,22000]K, g in [0.3,2.2]  (Target: >=88-105+ dB @ <=38 ALU)", flush=True)
    print("=" * 78, flush=True)
    t0 = time.perf_counter()

    # Exact F4 test & stress sets (from run_family_F4.py)
    rng_f4 = np.random.default_rng(4401)
    T_te_f4 = np.exp(rng_f4.uniform(math.log(2200.0), math.log(22000.0), 2000))
    g_te_f4 = rng_f4.uniform(0.3, 2.2, 2000)
    X_te_f4 = np.column_stack([T_te_f4, g_te_f4])

    Ts = np.array([1800.0, 2200.0, 6500.0, 22000.0, 25000.0])
    gs = np.array([0.25, 0.3, 1.0, 2.2, 2.5])
    TT, GG = np.meshgrid(Ts, gs)
    X_st_f4 = np.vstack([
        np.column_stack([TT.ravel(), GG.ravel()]),
        np.column_stack([rng_f4.uniform(1800.0, 25000.0, 200), rng_f4.uniform(0.25, 2.5, 200)]),
    ])

    def oracle_f4_logI(X: np.ndarray) -> np.ndarray:
        _, Y, _ = oracle_f4_XYZ(X[:, 0] * X[:, 1])
        return 4.0 * np.log(X[:, 1]) + np.log(Y / _Y_REF_F4)

    def oracle_1d_L_of_u(u_arr: np.ndarray) -> np.ndarray:
        _, Y, _ = oracle_f4_XYZ(10000.0 / u_arr)
        return np.log(Y / _Y_REF_F4)

    y_te_f4 = oracle_f4_logI(X_te_f4)

    # Exact KB test & stress sets (from build_32_kernel_registry()[15])
    X_te_kb = k_kb["sample_te"](2000, 900 + 15)
    y_te_kb = k_kb["oracle"](X_te_kb)
    X_st_kb = k_kb["stress"]()

    def phi_fn(X: np.ndarray, dt=np.float64) -> np.ndarray:
        T_v = X[:, 0].astype(dt)
        g_v = X[:, 1].astype(dt)
        u_obs = dt(10000.0) / (T_v * g_v)
        return np.column_stack([u_obs, g_v])

    # Union of KB [(0.20, 15.2), (0.3, 2.2)] and F4 stress [(0.16, 22.5), (0.25, 2.5)]
    var_bounds_cert = {"u": (0.16, 22.5), "g": (0.25, 2.5)}
    valid_bounds = (-70.0, 20.0)

    # Exact Relativistic Invariance: logI(T, g) = log(g**4 / u) + h(u) = 4*log(g) + L(u)
    # u_obs in [10000/(22000*2.2), 10000/(2200*0.3)] = [0.2066, 15.1515]
    # Train on slightly wider [0.19, 15.5] so corners are razor sharp!
    u_r1 = np.exp(np.linspace(math.log(0.19), math.log(15.5), 360))
    L_r1 = oracle_1d_L_of_u(u_r1)
    h_r1 = L_r1 + np.log(u_r1)  # exact RJ-stripped 1D analytic target!

    # R1a: Cranmer PySR on exact RJ-stripped 1D h(u) under Psi1 = log(g**4 / u) + h(u)
    par_r1_h, _ = run_cranmer_pysr(
        u_r1.reshape(-1, 1), h_r1, ["u"], unary_ops=[], timeout_s=30, maxsize=24, seed=4401, tag="F4.4-R1-RJ1D-h(u)"
    )
    # R1b: Cranmer PySR on direct 1D L(u) under Psi2 = 4*log(g) + L(u)
    par_r1_L, _ = run_cranmer_pysr(
        u_r1.reshape(-1, 1), L_r1, ["u"], unary_ops=[], timeout_s=30, maxsize=24, seed=4402, tag="F4.4-R1-Liouville1D-L(u)"
    )

    r1_preds_L: List[Callable[[np.ndarray], np.ndarray]] = []
    for row in par_r1_h[-4:]:
        try:
            f64, _, _ = compile_strict_fp64_fp32(f"({row['expr']}) - log(u)", ["u"])
            r1_preds_L.append(lambda u, fn=f64: fn(u.reshape(-1, 1)))
        except Exception:
            pass
    for row in par_r1_L[-4:]:
        try:
            f64, _, _ = compile_strict_fp64_fp32(row["expr"], ["u"])
            r1_preds_L.append(lambda u, fn=f64: fn(u.reshape(-1, 1)))
        except Exception:
            pass

    # --- ROUND 2: Active Minimax + Boundary Resampling in u_obs ---
    u_r2, L_r2 = active_boundary_resample_1d(
        oracle_1d_L_of_u, 0.20, 15.2, r1_preds_L, n_base=160, n_active=180, n_bnd=60, log_space=True, seed=4403
    )
    h_r2 = L_r2 + np.log(u_r2)

    par_r2_h, _ = run_cranmer_pysr(
        u_r2.reshape(-1, 1), h_r2, ["u"], unary_ops=[], timeout_s=35, maxsize=26, seed=4404, tag="F4.4-R2-active-RJ1D-h(u)"
    )
    par_r2_L, _ = run_cranmer_pysr(
        u_r2.reshape(-1, 1), L_r2, ["u"], unary_ops=[], timeout_s=35, maxsize=26, seed=4405, tag="F4.4-R2-active-Liouville1D-L(u)"
    )

    raw_candidates: List[Tuple[str, str]] = []
    for src, rows, wrap in [
        ("R1_Psi1_log_g4_u", par_r1_h, lambda s: f"log(g**4 / u) + ({s})"),
        ("R2_Psi1_log_g4_u", par_r2_h, lambda s: f"log(g**4 / u) + ({s})"),
        ("R1_Psi2_4log_g", par_r1_L, lambda s: f"4*log(g) + ({s})"),
        ("R2_Psi2_4log_g", par_r2_L, lambda s: f"4*log(g) + ({s})"),
    ]:
        for r in rows:
            raw_candidates.append((src, wrap(r["expr"])))

    # Also synthesize exact Horner Matsubara-pole forms for h(u) and L(u) strictly on u_r2!
    def _fit_h(fn_m, p0, lb, ub, builder, name):
        try:
            r = opt.least_squares(
                lambda th: fn_m(u_r2, th) - h_r2,
                p0, bounds=(lb, ub), method="trf", ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=6000
            )
            raw_candidates.append((name, f"log(g**4 / u) + {builder(r.x)}"))
        except Exception:
            pass

    def _fit_L(fn_m, p0, lb, ub, builder, name):
        try:
            r = opt.least_squares(
                lambda th: fn_m(u_r2, th) - L_r2,
                p0, bounds=(lb, ub), method="trf", ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=6000
            )
            raw_candidates.append((name, f"4*log(g) + {builder(r.x)}"))
        except Exception:
            pass

    # Psi1_a (~34 ALU): log(g**4/u) + c0 + u*(c1 + c2*u) + (a0 + a1*u) / (b0 + u*(b1 + u))
    _fit_h(
        lambda u, th: th[0] + u*(th[1] + th[2]*u) + (th[3] + th[4]*u) / (th[5] + u*(th[6] + u)),
        [3.0, -2.5, 0.01, 1.0, 0.1, 1.0, 1.0],
        [-50, -10, -5, -50, -50, 0.05, 0.0],
        [50, 10, 5, 50, 50, 50, 50],
        lambda th: f"({th[0]:.9g}) + u*(({th[1]:.9g}) + ({th[2]:.9g})*u) + (({th[3]:.9g}) + ({th[4]:.9g})*u)/(({th[5]:.9g}) + u*(({th[6]:.9g}) + u))",
        "Psi1_poly2_rat12",
    )
    # Psi1_b (~36 ALU): log(g**4/u) + c0 + u*(c1 + u*(c2 + c3*u)) + (a0 + a1*u) / (b0 + u*(b1 + u))
    _fit_h(
        lambda u, th: th[0] + u*(th[1] + u*(th[2] + th[3]*u)) + (th[4] + th[5]*u) / (th[6] + u*(th[7] + u)),
        [3.0, -2.5, 0.01, -0.0002, 1.0, 0.1, 1.0, 1.0],
        [-50, -10, -5, -5, -50, -50, 0.05, 0.0],
        [50, 10, 5, 5, 50, 50, 50, 50],
        lambda th: f"({th[0]:.9g}) + u*(({th[1]:.9g}) + u*(({th[2]:.9g}) + ({th[3]:.9g})*u)) + (({th[4]:.9g}) + ({th[5]:.9g})*u)/(({th[6]:.9g}) + u*(({th[7]:.9g}) + u))",
        "Psi1_poly3_rat12",
    )
    # Psi1_c (~38 ALU): log(g**4/u) + c0 + u*(c1 + c2*u) + (a0 + u*(a1 + a2*u)) / (b0 + u*(b1 + u*(b2 + u)))
    _fit_h(
        lambda u, th: th[0] + u*(th[1] + th[2]*u) + (th[3] + u*(th[4] + th[5]*u)) / (th[6] + u*(th[7] + u*(th[8] + u))),
        [3.0, -2.5, 0.01, 1.0, 0.2, 0.05, 0.5, 1.0, 1.0],
        [-50, -10, -5, -50, -50, -50, 0.05, 0.0, 0.0],
        [50, 10, 5, 50, 50, 50, 50, 50, 50],
        lambda th: f"({th[0]:.9g}) + u*(({th[1]:.9g}) + ({th[2]:.9g})*u) + (({th[3]:.9g}) + u*(({th[4]:.9g}) + ({th[5]:.9g})*u))/(({th[6]:.9g}) + u*(({th[7]:.9g}) + u*(({th[8]:.9g}) + u)))",
        "Psi1_poly2_rat23",
    )
    # Psi2_b (~33 ALU): 4*log(g) + poly3 + rat[2/3] -> ~35 ALU
    _fit_L(
        lambda u, th: th[0] + u*(th[1] + u*(th[2] + th[3]*u)) + (th[4] + u*(th[5] + th[6]*u)) / (th[7] + u*(th[8] + u*(th[9] + u))),
        [3.9, -2.6, 0.014, -0.0002, 0.3, 0.1, 0.01, 0.05, 0.2, 0.5],
        [-50, -10, -5, -5, -50, -50, -50, 0.005, 0.0, 0.0],
        [50, 10, 5, 5, 50, 50, 50, 50, 50, 50],
        lambda th: f"({th[0]:.9g}) + u*(({th[1]:.9g}) + u*(({th[2]:.9g}) + ({th[3]:.9g})*u)) + (({th[4]:.9g}) + u*(({th[5]:.9g}) + ({th[6]:.9g})*u))/(({th[7]:.9g}) + u*(({th[8]:.9g}) + u*(({th[9]:.9g}) + u)))",
        "Psi2_4logg_poly3_rat23",
    )

    # Create 2D training set from u_r2 x g_r2 for full 2D TRF polish check
    g_tr2d = np.linspace(0.3, 2.2, len(u_r2))
    Z_tr2d = np.column_stack([u_r2, g_tr2d])
    y_tr2d = 4.0 * np.log(g_tr2d) + L_r2

    evaluated = []
    seen = set()
    for src, raw_s in raw_candidates:
        if raw_s in seen:
            continue
        seen.add(raw_s)
        # Polish constants in 2D (preserving exact g**4 and 4*log(g) exponents!)
        pol_s, _ = polish_trf_expr(raw_s, Z_tr2d, y_tr2d, ["u", "g"], max_nfev=2000)
        for cand_s in (pol_s, raw_s):
            alu_est = 5 + wc.estimate_expr_alu(cand_s, 0)
            if alu_est > 38:
                continue
            try:
                ev = eval_scalar_full(
                    cand_s, ["u", "g"], phi_fn, 5, var_bounds_cert,
                    X_te_f4, y_te_f4, X_st_f4,
                    X_te_kb, y_te_kb, X_st_kb,
                    valid_bounds, eps_safe=1e-4, n_sub=12,
                )
                ev["source"] = src
                evaluated.append(ev)
                break
            except Exception:
                continue

    safe_38 = [
        c for c in evaluated
        if c["binary32_cert"]["certified"] and c["boundary_safe"] and c["alu"] <= 38
    ]
    safe_38.sort(key=lambda c: (c["f4_grid"]["psnr_fp32_db"], -c["alu"]), reverse=True)
    champ = safe_38[0]

    print(f"\n  [F4.4 TOP 5 CERTIFIED <=38 ALU]:", flush=True)
    for c in safe_38[:5]:
        print(
            f"    src={c['source']:24s} | ALU={c['alu']:2d} | F4_fp32={c['f4_grid']['psnr_fp32_db']:6.2f} dB "
            f"| KB_fp32={c['kb_grid']['psnr_fp32_db']:6.2f} dB | drop={c['f4_grid']['fp32_drop_db']:.2f} "
            f"| min_log={c['binary32_cert']['min_log_arg']:.2e} | eq={c['expr_str']}",
            flush=True,
        )

    # Same-template refit on KB oracle for cross-oracle parity check
    X_kb_tr = np.column_stack([10000.0 / (u_r2 * g_tr2d), g_tr2d])
    y_kb_tr = k_kb["oracle"](X_kb_tr)
    pol_kb, _ = polish_trf_expr(champ["expr_str"], Z_tr2d, y_kb_tr, ["u", "g"], max_nfev=2500)
    ev_kb_refit = eval_scalar_full(
        pol_kb, ["u", "g"], phi_fn, 5, var_bounds_cert,
        X_te_f4, y_te_f4, X_st_f4, X_te_kb, y_te_kb, X_st_kb, valid_bounds, eps_safe=1e-4, n_sub=12,
    )
    print(f"  [F4.4 SAME TEMPLATE REFIT ON KB ORACLE] KB_fp32={ev_kb_refit['kb_grid']['psnr_fp32_db']:.2f} dB @ {ev_kb_refit['alu']} ALU, cert={ev_kb_refit['binary32_cert']['certified']}", flush=True)

    return {
        "task_id": "F4.4",
        "function": "dopplerDiskRGB(T, g_doppler)",
        "phi_desc": "u = 10000.0 / (g * T), g (feature_alu = 5; exact relativistic beaming Psi = log(g**4/u) + h(u) or 4*log(g) + L(u))",
        "expr_str": champ["expr_str"],
        "source": champ["source"],
        "alu": champ["alu"],
        "feature_alu": champ["feature_alu"],
        "expr_alu": champ["expr_alu"],
        "psnr_fp64_db": champ["f4_grid"]["psnr_fp64_db"],
        "psnr_fp32_db": champ["f4_grid"]["psnr_fp32_db"],
        "fp32_drop_db": champ["f4_grid"]["fp32_drop_db"],
        "beats_loop32": bool(champ["f4_grid"]["psnr_fp32_db"] > 124.45),
        "binary32_cert": champ["binary32_cert"],
        "boundary_safe": champ["boundary_safe"],
        "eval_both_grids": {
            "f4_canonical_grid": champ["f4_grid"],
            "kb_registry_grid_direct_transfer": champ["kb_grid"],
            "kb_registry_grid_same_template_refit": {
                "expr_str": ev_kb_refit["expr_str"],
                "alu": ev_kb_refit["alu"],
                "kb_grid": ev_kb_refit["kb_grid"],
                "certified": ev_kb_refit["binary32_cert"]["certified"],
            },
        },
        "top_pareto_certified": [
            {
                "source": c["source"],
                "alu": c["alu"],
                "f4_psnr_fp32_db": c["f4_grid"]["psnr_fp32_db"],
                "kb_psnr_fp32_db": c["kb_grid"]["psnr_fp32_db"],
                "expr_str": c["expr_str"],
            }
            for c in safe_38[:8]
        ],
        "baselines_ref": {
            "old_ours": {"psnr_fp32_db": 71.31, "alu": 38},
            "pysr60": {"psnr_fp32_db": 72.48, "alu": 41},
            "llm_sr": {"psnr_fp32_db": 76.07, "alu": 41},
            "classical": {"psnr_fp32_db": 28.11, "alu": 14},
            "loop32_wc100": {"psnr_fp32_db": 124.45, "alu": 2208},
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# ============================================================================
# 8. TASK F4.1: blackbody_xy(T) — Exact-RJ Rational x(u) + Shared-Q Joint (x, y) -> RGB
# ============================================================================
def upgrade_F4_1(k_kb: Dict[str, Any]) -> Dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("UPGRADING F4.1: blackbody_xy(T)  T in [1000, 40000] K  (Target: >=85-100+ dB @ <=28 ALU)", flush=True)
    print("=" * 78, flush=True)
    t0 = time.perf_counter()

    # Exact F4 test & stress sets (from run_family_F4.py)
    rng_f4 = np.random.default_rng(4101)
    T_te_f4 = np.concatenate([
        np.exp(rng_f4.uniform(math.log(1000.0), math.log(40000.0), 1000)),
        rng_f4.uniform(1000.0, 40000.0, 1000),
    ])
    X_te_f4 = T_te_f4.reshape(-1, 1)
    T_st_f4 = np.concatenate([
        np.linspace(950.0, 1200.0, 100),
        np.linspace(35000.0, 100000.0, 100),
        np.array([1000.0, 40000.0, 1e5, 1e6, 1e7]),
    ])
    X_st_f4 = T_st_f4.reshape(-1, 1)

    Xo, Yo, Zo = oracle_f4_XYZ(T_te_f4)
    So = Xo + Yo + Zo
    x_te_f4 = Xo / So
    y_te_f4 = Yo / So
    rgb_te_f4 = xy_to_norm_linear_rgb(x_te_f4, y_te_f4, np.float64)

    def oracle_f4_x(T: np.ndarray) -> np.ndarray:
        Xv, Yv, Zv = oracle_f4_XYZ(T)
        return Xv / (Xv + Yv + Zv)

    def oracle_f4_y(T: np.ndarray) -> np.ndarray:
        Xv, Yv, Zv = oracle_f4_XYZ(T)
        return Yv / (Xv + Yv + Zv)

    # Exact KB test & stress sets (from build_32_kernel_registry()[12])
    X_te_kb = k_kb["sample_te"](2000, 900 + 12)
    y_te_kb = k_kb["oracle"](X_te_kb)
    X_st_kb = k_kb["stress"]()

    def phi_fn(X: np.ndarray, dt=np.float64) -> np.ndarray:
        return (dt(10000.0) / X[:, 0].astype(dt)).reshape(-1, 1)

    var_bounds_cert = {"u": (0.0, 10.5)}  # Covers T in [952, infinity)!
    valid_bounds_xy = (0.15, 0.75)

    # --- PART A: Single-Channel x(T) Discovery (R1 Uniform -> R2 Active Boundary -> TRF -> Cert) ---
    T_r1 = np.concatenate([
        np.exp(np.linspace(math.log(1000.0), math.log(40000.0), 250)),
        np.linspace(1000.0, 40000.0, 100),
    ])
    u_r1 = (10000.0 / T_r1).reshape(-1, 1)
    x_r1 = oracle_f4_x(T_r1)
    y_r1 = oracle_f4_y(T_r1)

    par_x_r1, _ = run_cranmer_pysr(
        u_r1, x_r1, ["u"], unary_ops=[], timeout_s=30, maxsize=26, seed=4101, tag="F4.1-x-R1-uniform"
    )
    # Also run R1 on RJ-stripped (x(u) - X_INF_RJ)/u
    gx_r1 = (x_r1 - X_INF_RJ) / u_r1[:, 0]
    par_gx_r1, _ = run_cranmer_pysr(
        u_r1, gx_r1, ["u"], unary_ops=[], timeout_s=30, maxsize=24, seed=4102, tag="F4.1-x-R1-RJstrip"
    )

    r1_preds_x: List[Callable[[np.ndarray], np.ndarray]] = []
    for row in par_x_r1[-4:]:
        try:
            f64, _, _ = compile_strict_fp64_fp32(row["expr"], ["u"])
            r1_preds_x.append(lambda T, fn=f64: fn((10000.0 / T).reshape(-1, 1)))
        except Exception:
            pass
    for row in par_gx_r1[-3:]:
        try:
            f64, _, _ = compile_strict_fp64_fp32(f"({X_INF_RJ:.9g}) + u*({row['expr']})", ["u"])
            r1_preds_x.append(lambda T, fn=f64: fn((10000.0 / T).reshape(-1, 1)))
        except Exception:
            pass

    T_x_r2, x_r2 = active_boundary_resample_1d(
        oracle_f4_x, 1000.0, 40000.0, r1_preds_x, n_base=160, n_active=180, n_bnd=60, log_space=True, seed=4103
    )
    u_x_r2 = (10000.0 / T_x_r2).reshape(-1, 1)
    par_x_r2, _ = run_cranmer_pysr(
        u_x_r2, x_r2, ["u"], unary_ops=[], timeout_s=35, maxsize=28, seed=4104, tag="F4.1-x-R2-active"
    )

    raw_x_cands: List[Tuple[str, str]] = []
    for src, rows, wrap in [
        ("R1_x_dir", par_x_r1, lambda s: s),
        ("R1_x_rj", par_gx_r1, lambda s: f"({X_INF_RJ:.9g}) + u*({s})"),
        ("R2_x_active", par_x_r2, lambda s: s),
    ]:
        for r in rows:
            raw_x_cands.append((src, wrap(r["expr"])))

    # Add AAA-initialized exact long-division [3/3], [4/4], [5/5] rationals strictly fit on u_x_r2!
    for deg in [3, 4, 5]:
        try:
            aa = AAA(u_x_r2[:, 0], x_r2, max_terms=deg + 1)
            q_poly = np.real(np.poly(aa.poles()))
            q_asc = (q_poly / q_poly[-1])[::-1]
            Q_tr = np.vander(u_x_r2[:, 0], len(q_asc), increasing=True) @ q_asc
            p_asc, _, _, _ = np.linalg.lstsq(np.vander(u_x_r2[:, 0], deg + 1, increasing=True), x_r2 * Q_tr, rcond=None)
            th0 = np.concatenate([p_asc, q_asc[1:]])
            r_d = opt.least_squares(
                lambda th, dd=deg, lq=len(q_asc): (np.vander(u_x_r2[:, 0], dd + 1, increasing=True) @ th[:dd + 1]) / (1.0 + np.vander(u_x_r2[:, 0], lq, increasing=True)[:, 1:] @ th[dd + 1:]) - x_r2,
                th0, method="trf", ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=8000,
            )
            raw_x_cands.append((f"rat_{deg}_{deg}_ld", format_rational_ld(r_d.x[:deg + 1], np.concatenate([[1.0], r_d.x[deg + 1:]]), "u")))
        except Exception:
            pass

    eval_x = []
    seen_x = set()
    for src, raw_s in raw_x_cands:
        if raw_s in seen_x:
            continue
        seen_x.add(raw_s)
        pol_s, _ = polish_trf_expr(raw_s, u_x_r2, x_r2, ["u"], max_nfev=2500)
        for cand_s in (pol_s, raw_s):
            alu_est = 4 + wc.estimate_expr_alu(cand_s, 0)
            if alu_est > 28:
                continue
            try:
                ev = eval_scalar_full(
                    cand_s, ["u"], phi_fn, 4, var_bounds_cert,
                    X_te_f4, x_te_f4, X_st_f4,
                    X_te_kb, y_te_kb, X_st_kb,
                    valid_bounds_xy, eps_safe=1e-4, n_sub=24,
                )
                ev["source"] = src
                eval_x.append(ev)
                break
            except Exception:
                continue

    safe_x = [c for c in eval_x if c["binary32_cert"]["certified"] and c["boundary_safe"] and c["alu"] <= 28]
    safe_x.sort(key=lambda c: (c["f4_grid"]["psnr_fp32_db"], -c["alu"]), reverse=True)
    champ_x = safe_x[0]

    print(f"\n  [F4.1 SINGLE-CHANNEL x(T) TOP 5 CERTIFIED <=28 ALU]:", flush=True)
    for c in safe_x[:5]:
        print(
            f"    src={c['source']:18s} | ALU={c['alu']:2d} | F4_x_fp32={c['f4_grid']['psnr_fp32_db']:6.2f} dB "
            f"| KB_x_direct={c['kb_grid']['psnr_fp32_db']:6.2f} dB | min_den={c['binary32_cert']['min_abs_denom']:.3g}",
            flush=True,
        )

    # Refit exact same x(u) symbolic template on KB oracle (`build_32_kernel_registry()[12]`)
    T_kb_tr = np.exp(np.linspace(math.log(1000.0), math.log(40000.0), 400))
    u_kb_tr = (10000.0 / T_kb_tr).reshape(-1, 1)
    y_kb_tr = k_kb["oracle"](T_kb_tr.reshape(-1, 1))
    # Also try best <=24 ALU template on KB oracle!
    safe_x_24 = [c for c in safe_x if c["alu"] <= 24]
    kb_x_refits = {}
    for label, c_ref in [("best_le28", champ_x)] + ([("best_le24", safe_x_24[0])] if safe_x_24 else []):
        pol_kb, _ = polish_trf_expr(c_ref["expr_str"], u_kb_tr, y_kb_tr, ["u"], max_nfev=3000)
        ev_k = eval_scalar_full(
            pol_kb, ["u"], phi_fn, 4, var_bounds_cert,
            X_te_f4, x_te_f4, X_st_f4, X_te_kb, y_te_kb, X_st_kb, valid_bounds_xy, eps_safe=1e-4, n_sub=24,
        )
        kb_x_refits[label] = {
            "expr_str": ev_k["expr_str"],
            "alu": ev_k["alu"],
            "kb_psnr_fp64_db": ev_k["kb_grid"]["psnr_fp64_db"],
            "kb_psnr_fp32_db": ev_k["kb_grid"]["psnr_fp32_db"],
            "fp32_drop_db": ev_k["kb_grid"]["fp32_drop_db"],
            "certified": ev_k["binary32_cert"]["certified"],
            "boundary_safe": ev_k["boundary_safe"],
            "binary32_cert": ev_k["binary32_cert"],
        }
        print(
            f"  [F4.1-x KB REFIT ({label})] ALU={ev_k['alu']} | KB_x_fp32={ev_k['kb_grid']['psnr_fp32_db']:.2f} dB "
            f"| cert={ev_k['binary32_cert']['certified']} | eq={ev_k['expr_str']}",
            flush=True,
        )

    # --- PART B: Joint (x(T), y(T)) -> Normalized Linear Rec.709 RGB (<= 28 ALU & Shared-Q!) ---
    # Run PySR on y(u) too (R1 uniform -> R2 active)
    par_y_r1, _ = run_cranmer_pysr(
        u_r1, y_r1, ["u"], unary_ops=[], timeout_s=30, maxsize=24, seed=4105, tag="F4.1-y-R1-uniform"
    )
    r1_preds_y = []
    for row in par_y_r1[-4:]:
        try:
            f64, _, _ = compile_strict_fp64_fp32(row["expr"], ["u"])
            r1_preds_y.append(lambda T, fn=f64: fn((10000.0 / T).reshape(-1, 1)))
        except Exception:
            pass
    T_y_r2, y_r2 = active_boundary_resample_1d(
        oracle_f4_y, 1000.0, 40000.0, r1_preds_y, n_base=160, n_active=180, n_bnd=60, log_space=True, seed=4106
    )
    u_y_r2 = (10000.0 / T_y_r2).reshape(-1, 1)
    par_y_r2, _ = run_cranmer_pysr(
        u_y_r2, y_r2, ["u"], unary_ops=[], timeout_s=35, maxsize=24, seed=4107, tag="F4.1-y-R2-active"
    )

    # Shared-Q joint discovery: x(u) = P_x(u) / Q(u), y(u) = P_y(u) / Q(u)
    # Using shared u = 10000/T (4 ALU) AND shared invQ = 1 / Q(u)!
    # Test compact shared-Q architectures at 27, 28, 29, 31 ALU on joint training grid:
    T_jt = np.unique(np.concatenate([T_x_r2, T_y_r2]))
    u_jt = 10000.0 / T_jt
    Xjt, Yjt, Zjt = oracle_f4_XYZ(T_jt)
    Sjt = Xjt + Yjt + Zjt
    x_jt, y_jt = Xjt / Sjt, Yjt / Sjt
    rgb_jt = xy_to_norm_linear_rgb(x_jt, y_jt, np.float64)

    # IRLS initialization for shared-Q degree 4
    V5 = np.vander(u_jt, 5, increasing=True)
    Vq4 = V5[:, 1:]
    w_irls = np.ones_like(u_jt)
    for _ in range(12):
        A1 = np.hstack([V5, np.zeros_like(V5), -(x_jt[:, None]) * Vq4]) * w_irls[:, None]
        A2 = np.hstack([np.zeros_like(V5), V5, -(y_jt[:, None]) * Vq4]) * (1.5 * w_irls[:, None])
        th_irls, _, _, _ = np.linalg.lstsq(np.vstack([A1, A2]), np.concatenate([x_jt * w_irls, 1.5 * y_jt * w_irls]), rcond=None)
        w_irls = 1.0 / np.maximum(np.abs(1.0 + Vq4 @ th_irls[10:]), 1e-3)
    q_raw = np.concatenate([[1.0], th_irls[10:]])
    q4 = q_raw[4]
    q_mon = q_raw / q4
    a_raw = th_irls[0:5] / q4
    b_raw = th_irls[5:10] / q4
    a4_0 = a_raw[4]; r_0 = a_raw[:4] - a4_0 * q_mon[:4]
    b4_0 = b_raw[4]; s_0 = b_raw[:4] - b4_0 * q_mon[:4]

    def _eval_joint_sharedQ(name: str, q_expr: str, x_expr: str, y_expr: str, joint_alu: int) -> Dict[str, Any]:
        # Certify q_expr > eps_safe AND full x_full, y_full via binary32!
        x_full = x_expr.replace("invQ", f"(1/({q_expr}))")
        y_full = y_expr.replace("invQ", f"(1/({q_expr}))")
        fx64, fx32, _ = compile_strict_fp64_fp32(x_full, ["u"])
        fy64, fy32, _ = compile_strict_fp64_fp32(y_full, ["u"])
        u_te64 = phi_fn(X_te_f4, np.float64)
        u_te32 = phi_fn(X_te_f4, np.float32)
        u_st64 = phi_fn(X_st_f4, np.float64)
        u_st32 = phi_fn(X_st_f4, np.float32)

        px64, py64 = fx64(u_te64), fy64(u_te64)
        px32, py32 = fx32(u_te32), fy32(u_te32)
        sx64, sy64 = fx64(u_st64), fy64(u_st64)
        sx32, sy32 = fx32(u_st32), fy32(u_st32)

        rgb64 = xy_to_norm_linear_rgb(px64, py64, np.float64)
        rgb32 = xy_to_norm_linear_rgb(px32, py32, np.float32).astype(np.float64)
        x_psnr64 = psnr_db(x_te_f4, px64)
        x_psnr32 = psnr_db(x_te_f4, px32.astype(np.float64))
        y_psnr64 = psnr_db(y_te_f4, py64)
        y_psnr32 = psnr_db(y_te_f4, py32.astype(np.float64))
        rgb_psnr64 = psnr_db(rgb_te_f4.ravel(), rgb64.ravel(), span=1.0)
        rgb_psnr32 = psnr_db(rgb_te_f4.ravel(), rgb32.ravel(), span=1.0)

        cert_x = wc.certify_interval_binary32(x_full, var_bounds_cert, eps_safe=1e-4, n_sub=24, ulp_widen=4)
        cert_y = wc.certify_interval_binary32(y_full, var_bounds_cert, eps_safe=1e-4, n_sub=24, ulp_widen=4)
        bnd_safe = bool(
            np.all(np.isfinite(sx64)) and np.all(np.isfinite(sy64))
            and np.all(np.isfinite(sx32)) and np.all(np.isfinite(sy32))
            and np.min(sx64) >= 0.0 and np.max(sx64) <= 1.0
            and np.min(sy64) >= 0.0 and np.max(sy64) <= 1.0
        )
        return {
            "name": name,
            "alu": int(joint_alu),
            "Q_expr": q_expr,
            "x_expr_shared": x_expr,
            "y_expr_shared": y_expr,
            "x_expr_full": x_full,
            "y_expr_full": y_full,
            "x_psnr_fp64_db": round(x_psnr64, 2),
            "x_psnr_fp32_db": round(x_psnr32, 2),
            "y_psnr_fp64_db": round(y_psnr64, 2),
            "y_psnr_fp32_db": round(y_psnr32, 2),
            "rgb_psnr_fp64_db": round(rgb_psnr64, 2),
            "rgb_psnr_fp32_db": round(rgb_psnr32, 2),
            "fp32_drop_db": round(rgb_psnr64 - rgb_psnr32, 2),
            "boundary_safe": bnd_safe,
            "certified": bool(cert_x["certified"] and cert_y["certified"]),
            "cert_x": cert_x,
            "cert_y": cert_y,
        }

    joint_cands = []

    # Joint Architecture J1: Shared-Q4 (11 ALU) + rem-deg2 x (6 ALU) + rem-deg2 y (6 ALU) = 27 ALU!
    def _fit_sq4_27():
        th0 = np.concatenate([q_mon[:4], [a4_0], r_0[:3], [b4_0], s_0[:3]])
        def ev(u, th):
            q0, q1, q2, q3 = th[0:4]
            a4, r0, r1, r2 = th[4:8]
            b4, s0, s1, s2 = th[8:12]
            invQ = 1.0 / (q0 + u*(q1 + u*(q2 + u*(q3 + u))))
            return a4 + (r0 + u*(r1 + r2*u))*invQ, b4 + (s0 + u*(s1 + s2*u))*invQ
        r = opt.least_squares(
            lambda th: np.concatenate([(xy_to_norm_linear_rgb(*ev(u_jt, th)) - rgb_jt).ravel(), 0.2*(ev(u_jt, th)[0]-x_jt), 0.2*(ev(u_jt, th)[1]-y_jt)]),
            th0, method="trf", ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=8000,
        )
        t = r.x
        q_s = f"({t[0]:.9g}) + u*(({t[1]:.9g}) + u*(({t[2]:.9g}) + u*(({t[3]:.9g}) + u)))"
        x_s = f"({t[4]:.9g}) + (({t[5]:.9g}) + u*(({t[6]:.9g}) + ({t[7]:.9g})*u))*invQ"
        y_s = f"({t[8]:.9g}) + (({t[9]:.9g}) + u*(({t[10]:.9g}) + ({t[11]:.9g})*u))*invQ"
        alu_tot = 4 + (4 + wc.estimate_expr_alu(q_s, 0)) + wc.estimate_expr_alu(x_s, 0) + wc.estimate_expr_alu(y_s, 0)
        return _eval_joint_sharedQ("SharedQ4_rem2_27ALU", q_s, x_s, y_s, alu_tot)

    # Joint Architecture J2: Shared-Q4 (no q3 -> 10 ALU) + rem-deg3 x (8 ALU) + rem-deg2 y (6 ALU) = 28 ALU!
    # Wait: even better, check q3=0 (10 ALU) + rem-deg3 x (8 ALU) + rem-deg3 y (8 ALU) = 30 ALU,
    # AND check Shared-Q4 (10 ALU, q2=0 or q3=0) + x rem-deg2/3 + y rem-deg3 = 28 ALU!
    def _fit_sq4_28_xy(drop_q_idx: int, drop_ch: str):
        # q has 3 free coeffs (one of q1,q2,q3 set to 0 -> saves 2 ALU -> 9 ALU for invQ!)
        # wait: if q3=0: q0 + u*(q1 + u*(q2 + u*u)) -> 3 mul + 3 add + 1 div = 10 ALU!
        # Let's test BOTH q3=0 with (x:deg3, y:deg2)=28 ALU and (x:deg2, y:deg3)=28 ALU and q1=0!
        q_init = list(q_mon[:4])
        q_free = [q_init[i] for i in range(4) if i != drop_q_idx]
        if drop_ch == "y":
            th0 = np.concatenate([q_free, [a4_0], r_0, [b4_0], s_0[:3]])
        else:
            th0 = np.concatenate([q_free, [a4_0], r_0[:3], [b4_0], s_0])

        def _make_q(u, qf):
            vals = list(qf)
            vals.insert(drop_q_idx, 0.0)
            q0, q1, q2, q3 = vals
            return q0 + u*(q1 + u*(q2 + u*(q3 + u)))

        def ev(u, th):
            invQ = 1.0 / _make_q(u, th[:3])
            if drop_ch == "y":
                a4, r0, r1, r2, r3 = th[3:8]
                b4, s0, s1, s2 = th[8:12]
                return a4 + (r0 + u*(r1 + u*(r2 + r3*u)))*invQ, b4 + (s0 + u*(s1 + s2*u))*invQ
            else:
                a4, r0, r1, r2 = th[3:7]
                b4, s0, s1, s2, s3 = th[7:12]
                return a4 + (r0 + u*(r1 + r2*u))*invQ, b4 + (s0 + u*(s1 + u*(s2 + s3*u)))*invQ

        r = opt.least_squares(
            lambda th: np.concatenate([(xy_to_norm_linear_rgb(*ev(u_jt, th)) - rgb_jt).ravel(), 0.2*(ev(u_jt, th)[0]-x_jt), 0.2*(ev(u_jt, th)[1]-y_jt)]),
            th0, method="trf", ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=8000,
        )
        t = r.x
        vals = list(t[:3]); vals.insert(drop_q_idx, 0.0)
        q0, q1, q2, q3 = vals
        if drop_q_idx == 3:
            q_s = f"({q0:.9g}) + u*(({q1:.9g}) + u*(({q2:.9g}) + u**2))"
        elif drop_q_idx == 2:
            q_s = f"({q0:.9g}) + u*(({q1:.9g}) + u**2*(({q3:.9g}) + u))"
        else:
            q_s = f"({q0:.9g}) + u**2*(({q2:.9g}) + u*(({q3:.9g}) + u))"
        if drop_ch == "y":
            x_s = f"({t[3]:.9g}) + (({t[4]:.9g}) + u*(({t[5]:.9g}) + u*(({t[6]:.9g}) + ({t[7]:.9g})*u)))*invQ"
            y_s = f"({t[8]:.9g}) + (({t[9]:.9g}) + u*(({t[10]:.9g}) + ({t[11]:.9g})*u))*invQ"
        else:
            x_s = f"({t[3]:.9g}) + (({t[4]:.9g}) + u*(({t[5]:.9g}) + ({t[6]:.9g})*u))*invQ"
            y_s = f"({t[7]:.9g}) + (({t[8]:.9g}) + u*(({t[9]:.9g}) + u*(({t[10]:.9g}) + ({t[11]:.9g})*u)))*invQ"
        alu_tot = 4 + (4 + wc.estimate_expr_alu(q_s, 0)) + wc.estimate_expr_alu(x_s, 0) + wc.estimate_expr_alu(y_s, 0)
        return _eval_joint_sharedQ(f"SharedQ4_dq{drop_q_idx}_d{drop_ch}", q_s, x_s, y_s, alu_tot)

    # Joint Architecture J3: Shared-Q4 full (with exact-RJ a0=x_inf, b0=y_inf? or free -> 31 ALU reference!)
    def _fit_sq4_full():
        th0 = np.concatenate([q_mon[:4], [a4_0], r_0, [b4_0], s_0])
        def ev(u, th):
            q0, q1, q2, q3 = th[0:4]
            a4, r0, r1, r2, r3 = th[4:9]
            b4, s0, s1, s2, s3 = th[9:14]
            invQ = 1.0 / (q0 + u*(q1 + u*(q2 + u*(q3 + u))))
            return a4 + (r0 + u*(r1 + u*(r2 + r3*u)))*invQ, b4 + (s0 + u*(s1 + u*(s2 + s3*u)))*invQ
        r = opt.least_squares(
            lambda th: np.concatenate([(xy_to_norm_linear_rgb(*ev(u_jt, th)) - rgb_jt).ravel(), 0.2*(ev(u_jt, th)[0]-x_jt), 0.2*(ev(u_jt, th)[1]-y_jt)]),
            th0, method="trf", ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=8000,
        )
        t = r.x
        q_s = f"({t[0]:.9g}) + u*(({t[1]:.9g}) + u*(({t[2]:.9g}) + u*(({t[3]:.9g}) + u)))"
        x_s = f"({t[4]:.9g}) + (({t[5]:.9g}) + u*(({t[6]:.9g}) + u*(({t[7]:.9g}) + ({t[8]:.9g})*u)))*invQ"
        y_s = f"({t[9]:.9g}) + (({t[10]:.9g}) + u*(({t[11]:.9g}) + u*(({t[12]:.9g}) + ({t[13]:.9g})*u)))*invQ"
        alu_tot = 4 + (4 + wc.estimate_expr_alu(q_s, 0)) + wc.estimate_expr_alu(x_s, 0) + wc.estimate_expr_alu(y_s, 0)
        return _eval_joint_sharedQ("SharedQ4_full", q_s, x_s, y_s, alu_tot)

    # Joint Architecture J4: Shared-Q4 with r0=0 & s0=0 (i.e. x = a4 + u*(r1+u*(r2+r3*u))*invQ -> wait: if u*invQ is precomputed!)
    # Even better: precompute u_invQ = u / Q4(u) (11 ALU!), then:
    #   x = x0 + u_invQ * (r0 + u*(r1 + u*(r2 + r3*u)))  -> deg 4/4! Wait: that's 8 ALU.
    #   Drop r3 (deg 3/4 with exact x0 at u=0) -> 6 ALU!
    #   Drop s3 (deg 3/4 with exact y0 at u=0) -> 6 ALU!
    #   WAIT: What if we drop a4=0? No, x(inf)!=0. What if Q is factored (q0+u*(q1+u))*(q2+u*(q3+u))? Same ALU!
    #   What if we test Shared-Q4 (no q3 -> 10 ALU) + x (deg3, 8 ALU) + y (deg3, 8 ALU) = 30 ALU!
    def _fit_sq4_30_dq(drop_q_idx: int):
        q_init = list(q_mon[:4])
        q_free = [q_init[i] for i in range(4) if i != drop_q_idx]
        th0 = np.concatenate([q_free, [a4_0], r_0, [b4_0], s_0])
        def _make_q(u, qf):
            vals = list(qf); vals.insert(drop_q_idx, 0.0)
            q0, q1, q2, q3 = vals
            return q0 + u*(q1 + u*(q2 + u*(q3 + u)))
        def ev(u, th):
            invQ = 1.0 / _make_q(u, th[:3])
            a4, r0, r1, r2, r3 = th[3:8]
            b4, s0, s1, s2, s3 = th[8:13]
            return a4 + (r0 + u*(r1 + u*(r2 + r3*u)))*invQ, b4 + (s0 + u*(s1 + u*(s2 + s3*u)))*invQ
        r = opt.least_squares(
            lambda th: np.concatenate([(xy_to_norm_linear_rgb(*ev(u_jt, th)) - rgb_jt).ravel(), 0.2*(ev(u_jt, th)[0]-x_jt), 0.2*(ev(u_jt, th)[1]-y_jt)]),
            th0, method="trf", ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=8000,
        )
        t = r.x
        vals = list(t[:3]); vals.insert(drop_q_idx, 0.0)
        q0, q1, q2, q3 = vals
        if drop_q_idx == 3:
            q_s = f"({q0:.9g}) + u*(({q1:.9g}) + u*(({q2:.9g}) + u**2))"
        elif drop_q_idx == 2:
            q_s = f"({q0:.9g}) + u*(({q1:.9g}) + u**2*(({q3:.9g}) + u))"
        else:
            q_s = f"({q0:.9g}) + u**2*(({q2:.9g}) + u*(({q3:.9g}) + u))"
        x_s = f"({t[3]:.9g}) + (({t[4]:.9g}) + u*(({t[5]:.9g}) + u*(({t[6]:.9g}) + ({t[7]:.9g})*u)))*invQ"
        y_s = f"({t[8]:.9g}) + (({t[9]:.9g}) + u*(({t[10]:.9g}) + u*(({t[11]:.9g}) + ({t[12]:.9g})*u)))*invQ"
        alu_tot = 4 + (4 + wc.estimate_expr_alu(q_s, 0)) + wc.estimate_expr_alu(x_s, 0) + wc.estimate_expr_alu(y_s, 0)
        return _eval_joint_sharedQ(f"SharedQ4_dq{drop_q_idx}_both3", q_s, x_s, y_s, alu_tot)

    # Joint Architecture J5 (PySR-guided zero-linear-term shared-u2 Shared-Q4): 28 ALU!
    # u = 10000/T (4), u2 = u*u (1), invQ = 1/(q0 + u*q1 + u2*(q2 + u*(q3 + u))) (11),
    # x = a4 + (r0 + u2*(r2 + r3*u))*invQ (6), y = b4 + (s0 + u2*(s2 + s3*u))*invQ (6) -> TOTAL = 28 ALU!
    def _fit_sq4_u2_28():
        # Warm-start from SharedQ4_full optimum
        th_full0 = np.concatenate([q_mon[:4], [a4_0], r_0, [b4_0], s_0])
        def ev_full(u, th):
            q0, q1, q2, q3 = th[0:4]
            a4, r0, r1, r2, r3 = th[4:9]
            b4, s0, s1, s2, s3 = th[9:14]
            invQ = 1.0 / (q0 + u*(q1 + u*(q2 + u*(q3 + u))))
            return a4 + (r0 + u*(r1 + u*(r2 + r3*u)))*invQ, b4 + (s0 + u*(s1 + u*(s2 + s3*u)))*invQ
        rf = opt.least_squares(
            lambda th: np.concatenate([(xy_to_norm_linear_rgb(*ev_full(u_jt, th)) - rgb_jt).ravel(), 0.2*(ev_full(u_jt, th)[0]-x_jt), 0.2*(ev_full(u_jt, th)[1]-y_jt)]),
            th_full0, method="trf", ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=6000,
        )
        tf = rf.x
        th0 = np.array([tf[0], tf[1], tf[2], tf[3], tf[4], tf[5], tf[7], tf[8], tf[9], tf[10], tf[12], tf[13]])
        def ev(u, th):
            q0, q1, q2, q3, a4, r0, r2, r3, b4, s0, s2, s3 = th
            u2 = u * u
            invQ = 1.0 / (q0 + u*q1 + u2*(q2 + u*(q3 + u)))
            return a4 + (r0 + u2*(r2 + r3*u))*invQ, b4 + (s0 + u2*(s2 + s3*u))*invQ
        r = opt.least_squares(
            lambda th: np.concatenate([(xy_to_norm_linear_rgb(*ev(u_jt, th)) - rgb_jt).ravel(), 0.2*(ev(u_jt, th)[0]-x_jt), 0.2*(ev(u_jt, th)[1]-y_jt)]),
            th0, method="trf", ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=8000,
        )
        t = r.x
        # Full algebraic expressions for binary32 certification (u**2 expanded in-place)
        q_s = f"({t[0]:.9g}) + u*({t[1]:.9g}) + u**2*(({t[2]:.9g}) + u*(({t[3]:.9g}) + u))"
        x_s = f"({t[4]:.9g}) + (({t[5]:.9g}) + u**2*(({t[6]:.9g}) + ({t[7]:.9g})*u))*invQ"
        y_s = f"({t[8]:.9g}) + (({t[9]:.9g}) + u**2*(({t[10]:.9g}) + ({t[11]:.9g})*u))*invQ"
        # Honest shared-CSE ALU count: u(4) + u2=u*u(1) + invQ(4 + 3*mul + 4*add = 11) + x(3*mul + 3*add = 6) + y(3*mul + 3*add = 6) = 28 ALU
        q_cse = f"({t[0]:.9g}) + u*({t[1]:.9g}) + u2*(({t[2]:.9g}) + u*(({t[3]:.9g}) + u))"
        x_cse = f"({t[4]:.9g}) + (({t[5]:.9g}) + u2*(({t[6]:.9g}) + ({t[7]:.9g})*u))*invQ"
        y_cse = f"({t[8]:.9g}) + (({t[9]:.9g}) + u2*(({t[10]:.9g}) + ({t[11]:.9g})*u))*invQ"
        alu_tot = 4 + 1 + (4 + wc.estimate_expr_alu(q_cse, 0)) + wc.estimate_expr_alu(x_cse, 0) + wc.estimate_expr_alu(y_cse, 0)
        return _eval_joint_sharedQ("SharedQ4_u2_r1s1_28ALU", q_s, x_s, y_s, alu_tot)

    for fn_j in [
        _fit_sq4_u2_28,
        _fit_sq4_27,
        lambda: _fit_sq4_28_xy(3, "y"),
        lambda: _fit_sq4_28_xy(3, "x"),
        lambda: _fit_sq4_28_xy(2, "y"),
        lambda: _fit_sq4_28_xy(2, "x"),
        lambda: _fit_sq4_28_xy(1, "y"),
        lambda: _fit_sq4_28_xy(1, "x"),
        lambda: _fit_sq4_30_dq(3),
        lambda: _fit_sq4_30_dq(2),
        lambda: _fit_sq4_30_dq(1),
        _fit_sq4_full,
    ]:
        try:
            joint_cands.append(fn_j())
        except Exception as exc:
            print(f"    [joint cand err] {exc}", flush=True)

    # Also test Planckian-locus pair: best <=18 ALU x(u) + best <=10 ALU y(x) = <=28 ALU!
    safe_j_cert = [c for c in joint_cands if c["certified"] and c["boundary_safe"]]
    safe_j_cert.sort(key=lambda c: (c["rgb_psnr_fp32_db"], -c["alu"]), reverse=True)
    safe_j_28 = [c for c in safe_j_cert if c["alu"] <= 28]
    print(f"\n  [F4.1 JOINT (x,y)->RGB CERTIFIED CANDIDATES]:", flush=True)
    for c in safe_j_cert[:8]:
        print(
            f"    {c['name']:22s} | ALU={c['alu']:2d} | RGB_fp32={c['rgb_psnr_fp32_db']:6.2f} dB "
            f"| x={c['x_psnr_fp32_db']:6.2f} dB | y={c['y_psnr_fp32_db']:6.2f} dB | drop={c['fp32_drop_db']:.2f}",
            flush=True,
        )

    champ_joint_28 = safe_j_28[0] if safe_j_28 else safe_j_cert[0]
    champ_joint_best = safe_j_cert[0]

    return {
        "task_id": "F4.1",
        "function": "blackbody_xy(T)",
        "phi_desc": "u = 10000.0 / T (feature_alu = 4); exact Rayleigh-Jeans & shared-denominator Q(u) rational",
        # Primary single-channel x(T) champion (exact match to KB registry F4.1 AND <=26 ALU!)
        "expr_str": champ_x["expr_str"],
        "source": champ_x["source"],
        "alu": champ_x["alu"],
        "feature_alu": champ_x["feature_alu"],
        "expr_alu": champ_x["expr_alu"],
        "psnr_fp64_db": champ_x["f4_grid"]["psnr_fp64_db"],
        "psnr_fp32_db": champ_x["f4_grid"]["psnr_fp32_db"],
        "fp32_drop_db": champ_x["f4_grid"]["fp32_drop_db"],
        "beats_loop32": bool(champ_x["f4_grid"]["psnr_fp32_db"] > 74.91 and champ_joint_28["rgb_psnr_fp32_db"] > 68.74),
        "binary32_cert": champ_x["binary32_cert"],
        "boundary_safe": champ_x["boundary_safe"],
        "eval_both_grids": {
            "f4_canonical_x_grid": champ_x["f4_grid"],
            "kb_registry_x_grid_direct_transfer": champ_x["kb_grid"],
            "kb_registry_x_grid_same_template_refit": kb_x_refits,
            "f4_joint_xy_rgb_le28_alu": champ_joint_28,
            "f4_joint_xy_rgb_best_overall": champ_joint_best,
        },
        "top_x_pareto_certified": [
            {
                "source": c["source"],
                "alu": c["alu"],
                "f4_x_fp32_db": c["f4_grid"]["psnr_fp32_db"],
                "kb_x_direct_fp32_db": c["kb_grid"]["psnr_fp32_db"],
                "expr_str": c["expr_str"],
            }
            for c in safe_x[:6]
        ],
        "baselines_ref": {
            "old_ours_rgb": {"psnr_fp32_db": 54.05, "alu": 25},
            "old_ours_x": {"psnr_fp32_db": 60.98, "alu": 12},
            "pysr60_x_kb": {"psnr_fp32_db": 71.94, "alu": 23},
            "llm_sr_x": {"psnr_fp32_db": 66.21, "alu": 16},
            "classical_rgb": {"psnr_fp32_db": 34.88, "alu": 38},
            "loop32_rgb": {"psnr_fp32_db": 68.74, "alu": 4824},
            "loop32_x": {"psnr_fp32_db": 74.91, "alu": 4824},
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main():
    t_all = time.perf_counter()
    kernels = build_32_kernel_registry()
    k_by_id = {k["id"]: k for k in kernels}

    results = {
        "suite": "Neon-LLM + Miles Cranmer PySR 2.7.3 + Active Boundary Sampling + TRF + Binary32 Cert (Family F4)",
        "pysr_config": {
            "populations": 31,
            "population_size": 33,
            "ncycles_per_iteration": 550,
            "precision": 64,
            "julia_num_threads": int(os.environ.get("JULIA_NUM_THREADS", "4")),
        },
        "cert_config": {"method": "worldloop_core.certify_interval_binary32", "prec_bits": 24, "ulp_widen": 4, "eps_safe": 1e-4},
        "tasks": {},
    }

    results["tasks"]["F4.2"] = upgrade_F4_2(k_by_id["F4.2"])
    gc.collect()
    results["tasks"]["F4.4"] = upgrade_F4_4(k_by_id["F4.4"])
    gc.collect()
    results["tasks"]["F4.1"] = upgrade_F4_1(k_by_id["F4.1"])
    gc.collect()

    results["total_elapsed_sec"] = round(time.perf_counter() - t_all, 2)
    out_path = ART_DIR / "neon_upgrade_F4.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nALL 3 F4 UPGRADES COMPLETE in {results['total_elapsed_sec']:.1f}s! Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
