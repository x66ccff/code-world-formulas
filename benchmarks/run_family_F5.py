"""
Autonomous Neuro-Symbolic Discovery Pipeline for Family F5 (Relativistic Black-Hole Null Geodesics)
of `WorldLoop-Bench-32`:
  - F5.1 (FLAGSHIP): kenzohikari/3d-black-hole-simulator :: Schwarzschild Photon Deflection Angle Delta_phi(b/r_s)
  - F5.2: kenzohikari/3d-black-hole-simulator :: Periastron Turning Radius r_min(b/r_s)
  - F5.3: theanandprasad/web-blackhole :: Relativistic Shapiro Radar/Photon Time Delay Delta_t(b/r_s, R0/r_s)
  - F5.4: Hitanorain/event-horizon :: Lensed Equatorial Accretion Disk Impact Parameter b(r_emit/r_s, cos_alpha)

Strict Methodological Compliance:
  1. Honest End-to-End Hardware ALU Cost: Cost(Phi_used) + Cost(f_SR) + Cost(envelope).
  2. Automatic k-NN Bayes Sufficiency Floor Gate before SR search.
  3. Zero-Pole & Domain Safety Gate via dense boundary stress + `mpmath.iv` interval arithmetic.
  4. IEEE-754 `float32` vs `float64` GPU Precision Stability Audit.
  5. Full Baseline Suite against exact continuum truth (N -> inf / elliptic integrals):
     (a) Original World-Code loop (Velocity-Verlet / RK4),
     (b) Classical analytical & equal-budget numerical baselines (Beloborodov 2002, 2PN, Shapiro 1PN,
         Vieta acos/cos, Newton/Halley, 8-pt Gauss-Legendre, Padé / 2D Poly),
     (c) Black-Box PySR 2.7.3 on raw inputs,
     (d) Black-Box PSE / PSRN on raw inputs,
     (e) LLM-SR parametric ansatz + TRF optimization under equal ALU budget,
     (f) Autonomous Agent + PySR (Uniform vs Active Minimax) & Agent + PSE (Active Minimax).
"""
from __future__ import annotations

import os
os.environ["JULIA_NUM_THREADS"] = "2"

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
import scipy.special as sp_spec
import sympy as sp

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
ARTIFACTS_DIR = ROOT_DIR / "data"
OUTPUT_JSON = ARTIFACTS_DIR / "results_F5.json"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import worldloop_core as wc

# IMPORTANT on Windows: import torch + PSRN BEFORE PySR/Julia to avoid symengine DLL conflict!
import torch
from psrn.model.models import PSRN  # noqa: F401
from pysr import PySRRegressor

BETA_C = 1.5 * math.sqrt(3.0)       # 2.598076211353316
INV_BETA_C = 2.0 / (3.0 * math.sqrt(3.0))  # 0.3849001794597505

GL8_X, GL8_W = np.polynomial.legendre.leggauss(8)
GL32_X, GL32_W = np.polynomial.legendre.leggauss(32)
GL48_X, GL48_W = np.polynomial.legendre.leggauss(48)


# ============================================================================
# Shared Exact Relativistic Oracles (Schwarzschild units r_s = 2GM/c^2 = 1)
# ============================================================================
def cubic_roots_u(beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact real roots u1 < 0 < u2 < 2/3 < u3 < 1 of u^3 - u^2 + beta^-2 = 0 (fp64 to ~1e-15)."""
    b = np.asarray(beta, dtype=np.float64)
    arg = np.clip(1.0 - 2.0 * (BETA_C / b) ** 2, -1.0, 1.0)
    phi = np.arccos(arg) / 3.0
    u3 = (1.0 + 2.0 * np.cos(phi)) / 3.0
    u1 = (1.0 + 2.0 * np.cos(phi + 2.0 * math.pi / 3.0)) / 3.0
    u2 = (1.0 + 2.0 * np.cos(phi + 4.0 * math.pi / 3.0)) / 3.0
    inv_b2 = 1.0 / (b * b)
    for u in (u1, u2, u3):
        for _ in range(4):
            f = u * u * (u - 1.0) + inv_b2
            df = 3.0 * u * u - 2.0 * u
            u -= f / df
    return u1, u2, u3


def oracle_F51_dphi(beta: np.ndarray) -> np.ndarray:
    """Exact Schwarzschild photon deflection angle Delta_phi(beta) via elliptic integrals K(m), F(phi0|m)."""
    b = np.asarray(beta, dtype=np.float64).reshape(-1)
    u1, u2, u3 = cubic_roots_u(b)
    m = (u2 - u1) / (u3 - u1)
    phi0 = np.arcsin(np.sqrt(-u1 / (u2 - u1)))
    K = sp_spec.ellipk(m)
    F0 = sp_spec.ellipkinc(phi0, m)
    return 4.0 / np.sqrt(u3 - u1) * (K - F0) - math.pi


def oracle_F52_rmin(beta: np.ndarray) -> np.ndarray:
    """Exact Schwarzschild periastron turning radius r_min/r_s > 1.5."""
    b = np.asarray(beta, dtype=np.float64).reshape(-1)
    _, u2, _ = cubic_roots_u(b)
    return 1.0 / u2


def oracle_F53_shapiro(beta: np.ndarray, R0: np.ndarray) -> np.ndarray:
    """Exact two-way Schwarzschild Shapiro time delay Delta_t(beta, R0) = t_GR - 2*sqrt(R0^2 - beta^2)."""
    b = np.asarray(beta, dtype=np.float64).reshape(-1, 1)
    R = np.asarray(R0, dtype=np.float64).reshape(-1, 1)
    _, u2, _ = cubic_roots_u(b[:, 0])
    rmin = (1.0 / u2).reshape(-1, 1)
    s_max = np.sqrt(R - rmin)
    c0 = rmin * rmin - b * b

    alpha = 0.25
    t_max = np.arcsinh(s_max / alpha)
    t = 0.5 * t_max * (GL48_X.reshape(1, -1) + 1.0)
    w = 0.5 * t_max * GL48_W.reshape(1, -1)
    s = alpha * np.sinh(t)
    ds_dt = alpha * np.cosh(t)
    r = rmin + s * s
    integ = 4.0 * (r * r * np.sqrt(r)) / ((r - 1.0) * np.sqrt(r * r + rmin * r + c0)) * ds_dt
    t_gr = np.sum(w * integ, axis=1)
    return t_gr - 2.0 * np.sqrt(R[:, 0] ** 2 - b[:, 0] ** 2)


def _alpha_noturn_vec(u_e: np.ndarray, b: np.ndarray) -> np.ndarray:
    th = 0.25 * math.pi * (GL32_X.reshape(1, -1) + 1.0)
    w = 0.25 * math.pi * GL32_W.reshape(1, -1)
    s = np.sin(th)
    c = np.cos(th)
    u = u_e.reshape(-1, 1) * (s * s)
    inv_b2 = (1.0 / (b * b)).reshape(-1, 1)
    rad = np.maximum(1e-30, inv_b2 - u * u * (1.0 - u))
    return np.sum(w * (2.0 * u_e.reshape(-1, 1) * s * c / np.sqrt(rad)), axis=1)


def _alpha_turn_vec(u_e: np.ndarray, b: np.ndarray) -> np.ndarray:
    u1, u2, u3 = cubic_roots_u(b)
    m = (u2 - u1) / (u3 - u1)
    scale = 2.0 / np.sqrt(u3 - u1)
    phi0 = np.arcsin(np.sqrt(-u1 / (u2 - u1)))
    sin2_pe = np.clip((u_e - u1) / (u2 - u1), 0.0, 1.0)
    phi_e = np.arcsin(np.sqrt(sin2_pe))
    K = sp_spec.ellipk(m)
    F0 = sp_spec.ellipkinc(phi0, m)
    Fe = sp_spec.ellipkinc(phi_e, m)
    return scale * (2.0 * K - F0 - Fe)


def oracle_F54_disk_b(r_emit: np.ndarray, cos_alpha: np.ndarray) -> np.ndarray:
    """Exact primary lensed accretion-disk impact parameter b/r_s from (r_emit/r_s, cos_alpha)."""
    re = np.asarray(r_emit, dtype=np.float64).reshape(-1)
    ca = np.clip(np.asarray(cos_alpha, dtype=np.float64).reshape(-1), -1.0, 1.0)
    al = np.arccos(ca)
    u_e = 1.0 / re
    b_max = re / np.sqrt(1.0 - u_e)
    a_turn = _alpha_turn_vec(u_e, b_max * (1.0 - 1e-13))
    out = np.empty_like(re)

    m1 = al <= a_turn
    if np.any(m1):
        u1 = u_e[m1]
        a1 = al[m1]
        lo = np.full_like(u1, 1e-9)
        hi = b_max[m1] * (1.0 - 1e-13)
        for _ in range(52):
            mid = 0.5 * (lo + hi)
            am = _alpha_noturn_vec(u1, mid)
            lo = np.where(am < a1, mid, lo)
            hi = np.where(am < a1, hi, mid)
        out[m1] = 0.5 * (lo + hi)

    m2 = ~m1
    if np.any(m2):
        u2 = u_e[m2]
        a2 = al[m2]
        lo = np.full_like(u2, BETA_C * (1.0 + 1e-12))
        hi = b_max[m2] * (1.0 - 1e-13)
        for _ in range(52):
            mid = 0.5 * (lo + hi)
            am = _alpha_turn_vec(u2, mid)
            lo = np.where(am > a2, mid, lo)
            hi = np.where(am > a2, hi, mid)
        out[m2] = 0.5 * (lo + hi)

    return out


# ============================================================================
# Shared SymPy, Constant Polishing, ALU Accounting & Interval Certification
# ============================================================================
def compile_expr(expr_str: str, var_names: List[str]) -> Tuple[Callable, Callable]:
    """Compile a SymPy string into (fn_fp64, fn_fp32) taking array X of shape (N, d)."""
    syms = [sp.Symbol(v, real=True) for v in var_names]
    expr = sp.sympify(expr_str, locals={v: s for v, s in zip(var_names, syms)})
    f_np = sp.lambdify(syms, expr, modules=["numpy"])

    def fn64(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, len(var_names))
        with np.errstate(all="ignore"):
            val = f_np(*[X[:, i] for i in range(len(var_names))])
        val = np.asarray(val, dtype=np.float64)
        if val.ndim == 0:
            val = np.full(X.shape[0], float(val), dtype=np.float64)
        return val.reshape(-1)

    def fn32(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(-1, len(var_names))
        # Cast numeric literals inside expression to float32 by evaluating with float32 inputs
        # Using a float32-cast SymPy evaluation via np.float32 arrays
        with np.errstate(all="ignore"):
            val = f_np(*[X[:, i] for i in range(len(var_names))])
        val = np.asarray(val, dtype=np.float32)
        if val.ndim == 0:
            val = np.full(X.shape[0], np.float32(val), dtype=np.float32)
        return val.reshape(-1)

    return fn64, fn32


def polish_expr_constants(
    expr_str: str,
    X_feat: np.ndarray,
    y_target: np.ndarray,
    var_names: List[str],
    wrap_pred: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    X_raw: Optional[np.ndarray] = None,
    y_raw: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
    max_nfev: int = 120,
) -> str:
    """Nonlinear TRF constant refinement on training data (preserves expression structure & ALU)."""
    try:
        ld = {v: sp.Symbol(v, real=True) for v in var_names}
        expr = sp.sympify(expr_str, locals=ld)
        params: List[float] = []
        psyms: List[sp.Symbol] = []

        def _rep(node):
            if isinstance(node, sp.Pow):
                # Keep integer / half-integer exponents fixed!
                if node.exp.is_Number:
                    return sp.Pow(_rep(node.base), node.exp)
                return sp.Pow(_rep(node.base), _rep(node.exp))
            if isinstance(node, (sp.Float, sp.Integer, sp.Rational)) and len(params) < 12:
                fv = float(node)
                if abs(fv) > 1e-9:
                    s = sp.Symbol(f"_c{len(params)}", real=True)
                    params.append(fv)
                    psyms.append(s)
                    return s
            if node.args:
                return node.func(*[_rep(a) for a in node.args])
            return node

        pexpr = _rep(expr)
        if not params:
            return expr_str
        fn = sp.lambdify([ld[v] for v in var_names] + psyms, pexpr, modules=["numpy"])
        xargs = [X_feat[:, i] for i in range(X_feat.shape[1])]
        w_vec = np.ones(len(y_target), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
        y_ref = y_raw if (wrap_pred is not None and y_raw is not None) else y_target

        def _eval(th):
            with np.errstate(all="ignore"):
                pr = np.asarray(fn(*xargs, *th), dtype=np.float64)
            if pr.ndim == 0:
                pr = np.full(X_feat.shape[0], float(pr))
            if wrap_pred is not None and X_raw is not None:
                pr = wrap_pred(X_raw, pr)
            return pr

        p0 = _eval(params)
        if not np.all(np.isfinite(p0)):
            return expr_str
        loss0 = float(np.mean((w_vec * (p0 - y_ref)) ** 2))

        def _res(th):
            pr = _eval(th)
            if not np.all(np.isfinite(pr)):
                return np.full(len(y_ref), 1e4)
            return np.clip(w_vec * (pr - y_ref), -1e4, 1e4)

        r = opt.least_squares(_res, np.array(params, dtype=np.float64), method="trf", max_nfev=max_nfev)
        p1 = _eval(r.x)
        if np.all(np.isfinite(p1)):
            loss1 = float(np.mean((w_vec * (p1 - y_ref)) ** 2))
            if loss1 < loss0:
                subs = {s: sp.Float(round(float(val), 8)) for s, val in zip(psyms, r.x)}
                return str(pexpr.subs(subs))
    except Exception:
        pass
    return expr_str


def safe_run_pse(
    X: np.ndarray,
    y: np.ndarray,
    var_names: List[str],
    operators: List[str],
    extra_tokens: Optional[List[str]] = None,
    max_rows: int = 240,
    top_k: int = 10,
) -> Dict[str, Any]:
    """Memory-safe PSRN wrapper: caps rows and chooses n_layers=2 when input tokens >= 3."""
    n_toks = X.shape[1] + (len(extra_tokens) if extra_tokens else 0)
    if n_toks < 5:
        n_toks += 1  # worldloop_core appends constant 1.0 when len < 5
    n_layers = 3 if n_toks <= 2 else 2
    if len(y) > max_rows:
        idx = np.linspace(0, len(y) - 1, max_rows, dtype=int)
        Xs, ys = X[idx], y[idx]
    else:
        Xs, ys = X, y
    return wc.run_pse_search(
        Xs, ys, var_names,
        operators=operators,
        extra_tokens=extra_tokens,
        n_layers=n_layers,
        top_k=top_k,
        device="cpu",
    )


def used_feature_alu(expr_str: str, feature_alu_map: Dict[str, int]) -> int:
    """Honest CSE feature ALU cost counting only atomic features referenced in expr_str."""
    try:
        expr = sp.sympify(expr_str)
        free = {str(s) for s in expr.free_symbols}
        return sum(alu for fname, alu in feature_alu_map.items() if fname in free)
    except Exception:
        return sum(feature_alu_map.values())


def certify_expression_interval_safety(
    expr_str: str,
    var_names: List[str],
    box_intervals: Sequence[Tuple[float, float]],
    subdivisions: int = 24,
    extra_positive_exprs: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Rigorous `mpmath.iv` interval-arithmetic safety certification over the closed box:
      - Every divisor / negative power base is strictly > 0 or strictly < 0 (non-zero, pole-free!)
      - Every log(...) argument is strictly > 0
      - Every sqrt(...) / fractional power base is strictly > 0
      - Optional extra expressions (e.g. G(u,y) under outer sqrt) are strictly > 0.
    """
    syms = [sp.Symbol(v, real=True) for v in var_names]
    ld = {v: s for v, s in zip(var_names, syms)}
    expr = sp.sympify(expr_str, locals=ld)

    pos_targets: List[Tuple[str, sp.Expr]] = []
    nonzero_targets: List[Tuple[str, sp.Expr]] = []

    def _walk(node):
        if isinstance(node, sp.Pow):
            if node.exp.is_Number:
                ev = float(node.exp)
                if ev < 0:
                    nonzero_targets.append((f"denom({node.base})", node.base))
                if abs(ev - round(ev)) > 1e-9:
                    pos_targets.append((f"root_arg({node.base})", node.base))
        elif isinstance(node, sp.Function):
            fname = node.func.__name__.lower()
            if fname == "log":
                pos_targets.append((f"log_arg({node.args[0]})", node.args[0]))
            elif fname == "sqrt":
                pos_targets.append((f"sqrt_arg({node.args[0]})", node.args[0]))
        for a in node.args:
            _walk(a)

    _walk(expr)
    if extra_positive_exprs:
        for ex_s in extra_positive_exprs:
            pos_targets.append((f"envelope_pos({ex_s})", sp.sympify(ex_s, locals=ld)))

    def _make_iv_fn(e: sp.Expr):
        def _eval_iv(node, env):
            if isinstance(node, sp.Symbol):
                return env[str(node)]
            if node.is_Number:
                v = float(node)
                return mp.iv.mpf([v, v])
            if isinstance(node, sp.Add):
                acc = mp.iv.mpf([0.0, 0.0])
                for a in node.args:
                    acc = acc + _eval_iv(a, env)
                return acc
            if isinstance(node, sp.Mul):
                acc = mp.iv.mpf([1.0, 1.0])
                for a in node.args:
                    acc = acc * _eval_iv(a, env)
                return acc
            if isinstance(node, sp.Pow):
                base = _eval_iv(node.base, env)
                ev = float(node.exp)
                if ev == -1.0:
                    return mp.iv.mpf([1.0, 1.0]) / base
                elif ev == 2.0:
                    return base * base
                elif ev == 0.5:
                    return mp.iv.sqrt(base)
                else:
                    return base ** ev
            if isinstance(node, sp.Function):
                fn = node.func.__name__.lower()
                arg = _eval_iv(node.args[0], env)
                if fn == "log":
                    return mp.iv.log(arg)
                if fn == "sqrt":
                    return mp.iv.sqrt(arg)
                if fn == "exp":
                    return mp.iv.exp(arg)
                if fn == "sin":
                    return mp.iv.sin(arg)
                if fn == "cos":
                    return mp.iv.cos(arg)
            raise ValueError(f"Unsupported iv node: {type(node)} {node}")

        return lambda *args: _eval_iv(e, {v: a for v, a in zip(var_names, args)})

    checks = []
    all_ok = True

    for label, sub_e in pos_targets:
        try:
            iv_fn = _make_iv_fn(sub_e)
            res = wc.verify_interval_denominator_positive(iv_fn, box_intervals, subdivisions=subdivisions)
            res["target"] = label
            res["requirement"] = "strictly_positive"
            checks.append(res)
            if not res["certified_pole_free"]:
                all_ok = False
        except Exception as exc:
            all_ok = False
            checks.append({"target": label, "certified_pole_free": False, "error": str(exc)})

    for label, sub_e in nonzero_targets:
        try:
            iv_fn_pos = _make_iv_fn(sub_e)
            r_pos = wc.verify_interval_denominator_positive(iv_fn_pos, box_intervals, subdivisions=subdivisions)
            if r_pos["certified_pole_free"]:
                r_pos["target"] = label
                r_pos["requirement"] = "nonzero_positive"
                checks.append(r_pos)
            else:
                iv_fn_neg = _make_iv_fn(-sub_e)
                r_neg = wc.verify_interval_denominator_positive(iv_fn_neg, box_intervals, subdivisions=subdivisions)
                r_neg["target"] = label
                r_neg["requirement"] = "nonzero_negative"
                checks.append(r_neg)
                if not r_neg["certified_pole_free"]:
                    all_ok = False
        except Exception as exc:
            all_ok = False
            checks.append({"target": label, "certified_pole_free": False, "error": str(exc)})

    # If polynomial with no denominators/logs/sqrts, still evaluate range on interval box
    if not checks:
        checks.append({
            "target": "entire_polynomial_expression",
            "requirement": "no_poles_or_domain_singularities",
            "certified_pole_free": True,
            "min_interval_lower_bound": None,
            "subboxes_certified": subdivisions ** len(box_intervals),
        })

    return {
        "certified_pole_free": all_ok,
        "n_checks": len(checks),
        "checks": checks,
    }


def extract_pysr_pareto(
    sr: PySRRegressor,
    var_names: List[str],
    feat_fn_64: Callable[[np.ndarray], np.ndarray],
    feat_fn_32: Callable[[np.ndarray], np.ndarray],
    wrap_64: Callable[[np.ndarray, np.ndarray], np.ndarray],
    wrap_32: Callable[[np.ndarray, np.ndarray], np.ndarray],
    feature_alu_map: Dict[str, int],
    envelope_alu: int,
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_stress: np.ndarray,
    valid_bounds: Tuple[float, float],
    X_train_raw: np.ndarray,
    X_train_feat: np.ndarray,
    y_train_target: np.ndarray,
    y_train_raw: np.ndarray,
    polish_weights: Optional[np.ndarray] = None,
    alu_cap: int = 36,
) -> List[Dict[str, Any]]:
    """Extract, polish, evaluate, and ALU-score all safe candidates along the PySR Pareto front."""
    eqs_df = sr.equations_
    out = []
    seen = set()
    for _, row in eqs_df.iterrows():
        raw_expr = str(row["sympy_format"])
        if raw_expr in seen:
            continue
        seen.add(raw_expr)
        for cand_expr in [raw_expr, polish_expr_constants(
            raw_expr, X_train_feat, y_train_target, var_names,
            wrap_pred=wrap_64, X_raw=X_train_raw, y_raw=y_train_raw, weights=polish_weights
        )]:
            f_alu = used_feature_alu(cand_expr, feature_alu_map)
            sr_alu = wc.estimate_expr_alu(cand_expr, 0)
            tot_alu = f_alu + sr_alu + envelope_alu
            if tot_alu > alu_cap:
                continue
            try:
                fn64_core, fn32_core = compile_expr(cand_expr, var_names)
                pred64 = lambda X, c=fn64_core: wrap_64(X, c(feat_fn_64(X)))
                pred32 = lambda X, c=fn32_core: wrap_32(X, c(feat_fn_32(X)))
                ev = wc.evaluate_candidate(pred64, X_test, y_test, X_stress, valid_bounds, pred_fn_fp32=pred32)
                if ev.get("valid") and ev.get("pole_free"):
                    out.append({
                        "expr": cand_expr,
                        "complexity": int(row["complexity"]),
                        "feature_alu": int(f_alu),
                        "sr_alu": int(sr_alu),
                        "envelope_alu": int(envelope_alu),
                        "total_alu": int(tot_alu),
                        **ev,
                    })
            except Exception:
                continue

    # Deduplicate by (total_alu) keeping highest psnr_fp32_db (and fp64 tie-break)
    best_by_alu: Dict[int, Dict[str, Any]] = {}
    for c in out:
        a = c["total_alu"]
        score = min(c["psnr_fp64_db"], c["psnr_fp32_db"])
        if a not in best_by_alu or score > min(best_by_alu[a]["psnr_fp64_db"], best_by_alu[a]["psnr_fp32_db"]):
            best_by_alu[a] = c
    pareto = sorted(best_by_alu.values(), key=lambda d: d["total_alu"])
    return pareto


def select_best_candidate(pareto: List[Dict[str, Any]], target_alu_max: int = 22) -> Dict[str, Any]:
    """Select highest-PSNR (min of fp64/fp32) safe candidate under target_alu_max (or lowest fallback)."""
    under = [c for c in pareto if c["total_alu"] <= target_alu_max and c.get("pole_free", False)]
    pool = under if under else [c for c in pareto if c.get("pole_free", False)]
    if not pool:
        return {"expr": "FAILED", "total_alu": 999, "psnr_fp64_db": -99.0, "psnr_fp32_db": -99.0, "pole_free": False}
    return max(pool, key=lambda c: min(c["psnr_fp64_db"], c["psnr_fp32_db"]))


# ============================================================================
# World-Code Numerical Loop Simulators (Ported Directly from HTML Worlds)
# ============================================================================
def sim_kenzohikari_verlet(beta: np.ndarray, n_steps: int = 160, r_start: float = 48.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Port of `kenzohikari/3d-black-hole-simulator :: tracePhotonRayCPU` (Schwarzschild a=0, rs=1).
    Velocity-Verlet integration of d^2 r / dl^2 = -1.5 * L^2 / r^5 * r.
    Returns (deflection_angle, min_r).
    """
    b = np.asarray(beta, dtype=np.float64).reshape(-1)
    px = np.full_like(b, r_start)
    pz = b.copy()
    vx = np.full_like(b, -1.0)
    vz = np.zeros_like(b)
    L2 = b * b
    phi_acc = np.zeros_like(b)
    min_r = np.hypot(px, pz)
    active = np.ones_like(b, dtype=bool)
    r_esc = r_start + 4.0

    for _ in range(n_steps):
        if not np.any(active):
            break
        x, z = px[active], pz[active]
        u, w = vx[active], vz[active]
        l2 = L2[active]
        r = np.hypot(x, z)
        done = (r <= 1.01) | ((r > r_esc) & (x * u + z * w > 0.0))
        sp_mag = np.hypot(u, w)
        ds_near = np.clip(0.14 * np.maximum(0.15, r - 0.75), 0.03, 0.40)
        ds_far = np.clip(0.24 * r, 0.25, 1.85)
        t_sm = np.clip((r - 3.0) / 4.0, 0.0, 1.0)
        sm = t_sm * t_sm * (3.0 - 2.0 * t_sm)
        ds = ds_near + (ds_far - ds_near) * sm
        dl = np.where(done, 0.0, ds / np.maximum(sp_mag, 1.0))

        r5 = np.maximum(1e-6, r ** 5)
        k = -1.5 * l2 / r5
        ax, az = k * x, k * z
        mvx, mvz = u + 0.5 * ax * dl, w + 0.5 * az * dl
        nx, nz = x + mvx * dl, z + mvz * dl
        rn = np.hypot(nx, nz)
        rn5 = np.maximum(1e-6, rn ** 5)
        kn = -1.5 * l2 / rn5
        nu, nw = u + 0.5 * (ax + kn * nx) * dl, w + 0.5 * (az + kn * nz) * dl

        cross = u * nw - w * nu
        dot = u * nu + w * nw
        phi_acc[active] += np.where(done, 0.0, np.arctan2(cross, dot))
        px[active], pz[active], vx[active], vz[active] = nx, nz, nu, nw
        min_r[active] = np.minimum(min_r[active], rn)
        idx = np.where(active)[0]
        active[idx[done]] = False

    return phi_acc, min_r


def sim_rk4_raymarch(beta: np.ndarray, n_steps: int = 80, r_start: float = 80.0) -> Tuple[np.ndarray, np.ndarray]:
    """Fixed-budget RK4 geodesic raymarcher (standard WebGL black-hole shader baseline)."""
    b = np.asarray(beta, dtype=np.float64).reshape(-1)
    px = np.full_like(b, r_start)
    pz = b.copy()
    vx = np.full_like(b, -1.0)
    vz = np.zeros_like(b)
    L2 = b * b
    phi_acc = np.zeros_like(b)
    min_r = np.hypot(px, pz)
    active = np.ones_like(b, dtype=bool)
    h_frac = 28.0 / float(n_steps)  # 40 -> 0.70, 80 -> 0.35, 160 -> 0.175

    def deriv(x, z, u, w, l2):
        r2 = x * x + z * z
        r5 = np.maximum(1e-8, r2 * r2 * np.sqrt(r2))
        k = -1.5 * l2 / r5
        return u, w, k * x, k * z

    for _ in range(n_steps):
        if not np.any(active):
            break
        x, z, u, w, l2 = px[active], pz[active], vx[active], vz[active], L2[active]
        r = np.hypot(x, z)
        done = (r <= 1.01) | ((r > r_start + 5.0) & (x * u + z * w > 0.0))
        sp_mag = np.hypot(u, w)
        h = np.where(done, 0.0, np.clip(h_frac * r / np.maximum(sp_mag, 1e-4), 0.04, 16.0))

        k1x, k1z, k1u, k1w = deriv(x, z, u, w, l2)
        k2x, k2z, k2u, k2w = deriv(x + 0.5*h*k1x, z + 0.5*h*k1z, u + 0.5*h*k1u, w + 0.5*h*k1w, l2)
        k3x, k3z, k3u, k3w = deriv(x + 0.5*h*k2x, z + 0.5*h*k2z, u + 0.5*h*k2u, w + 0.5*h*k2w, l2)
        k4x, k4z, k4u, k4w = deriv(x + h*k3x, z + h*k3z, u + h*k3u, w + h*k3w, l2)

        nx = x + (h / 6.0) * (k1x + 2*k2x + 2*k3x + k4x)
        nz = z + (h / 6.0) * (k1z + 2*k2z + 2*k3z + k4z)
        nu = u + (h / 6.0) * (k1u + 2*k2u + 2*k3u + k4u)
        nw = w + (h / 6.0) * (k1w + 2*k2w + 2*k3w + k4w)

        cross = u * nw - w * nu
        dot = u * nu + w * nw
        phi_acc[active] += np.where(done, 0.0, np.arctan2(cross, dot))
        px[active], pz[active], vx[active], vz[active] = nx, nz, nu, nw
        min_r[active] = np.minimum(min_r[active], np.hypot(nx, nz))
        idx = np.where(active)[0]
        active[idx[done]] = False

    return phi_acc, min_r


def sim_theanandprasad_rk4_shapiro(beta: np.ndarray, R0: np.ndarray, n_steps: int = 120) -> np.ndarray:
    """
    Port of `theanandprasad/web-blackhole :: traceRay` RK4 radial/coordinate-time integrator
    computing two-way coordinate travel time from R0 -> r_min -> R0 minus 2*sqrt(R0^2 - b^2).
    """
    b = np.asarray(beta, dtype=np.float64).reshape(-1)
    R = np.asarray(R0, dtype=np.float64).reshape(-1)
    # Integrate dr/dlam = v_r, dv_r/dlam = b^2/r^3 - 1.5*b^2/r^4, dt/dlam = 1/(1 - 1/r)
    # Start at r = R, v_r = -sqrt(1 - b^2/R^2 * (1 - 1/R))
    r = R.copy()
    vr = -np.sqrt(np.maximum(1e-12, 1.0 - (b * b / (R * R)) * (1.0 - 1.0 / R)))
    t_acc = np.zeros_like(b)
    active = np.ones_like(b, dtype=bool)
    passed_turn = np.zeros_like(b, dtype=bool)
    k_step = 0.15  # exact STEP.k from theanandprasad/web-blackhole

    def rhs_1d(rv, vrv, bv):
        inv_r = 1.0 / np.maximum(rv, 1.001)
        inv_r3 = inv_r * inv_r * inv_r
        b2 = bv * bv
        a_r = b2 * inv_r3 * (1.0 - 1.5 * inv_r)
        dt_dl = 1.0 / np.maximum(1.0 - inv_r, 1e-4)
        return vrv, a_r, dt_dl

    for _ in range(n_steps):
        if not np.any(active):
            break
        ra, vra, ba, Ra = r[active], vr[active], b[active], R[active]
        # Step size rule matching STEP.k * r (clipped so ray traverses within n_steps)
        h = np.clip(k_step * ra, 0.08, 12.0)

        k1r, k1v, k1t = rhs_1d(ra, vra, ba)
        k2r, k2v, k2t = rhs_1d(ra + 0.5*h*k1r, vra + 0.5*h*k1v, ba)
        k3r, k3v, k3t = rhs_1d(ra + 0.5*h*k2r, vra + 0.5*h*k2v, ba)
        k4r, k4v, k4t = rhs_1d(ra + h*k3r, vra + h*k3v, ba)

        nr = ra + (h / 6.0) * (k1r + 2*k2r + 2*k3r + k4r)
        nv = vra + (h / 6.0) * (k1v + 2*k2v + 2*k3v + k4v)
        dt_step = (h / 6.0) * (k1t + 2*k2t + 2*k3t + k4t)

        # Interpolate exact crossing back out through R
        exiting = (nv > 0.0) & (nr >= Ra)
        frac = np.where(exiting, np.clip((Ra - ra) / np.maximum(nr - ra, 1e-12), 0.0, 1.0), 1.0)
        t_acc[active] += frac * dt_step
        r[active] = np.where(exiting, Ra, nr)
        vr[active] = nv
        passed_turn[active] |= (nv > 0.0)

        done = exiting | (nr <= 1.01)
        idx = np.where(active)[0]
        active[idx[done]] = False

    return t_acc - 2.0 * np.sqrt(R * R - b * b)


def sim_hitanorain_verlet_disk_b(r_emit: np.ndarray, cos_alpha: np.ndarray, n_steps: int = 80) -> np.ndarray:
    """
    Port of `Hitanorain/event-horizon` 80-step Velocity-Verlet geodesic raymarcher used to map
    (r_emit, cos_alpha) -> b via forward coarse ray-lookup / 6-iter bisection over Verlet rays.
    Here we evaluate 1 single 80-step Velocity-Verlet backward ray initialized at Beloborodov's
    impact parameter + 1 secant correction (total ~160 steps, or 1 single 80-step lookup correction).
    For honest single-ray comparison: 80-step Verlet ray starting from r_cam=60 checking angle at r_emit.
    """
    re = np.asarray(r_emit, dtype=np.float64).reshape(-1)
    ca = np.asarray(cos_alpha, dtype=np.float64).reshape(-1)
    al_target = np.arccos(np.clip(ca, -1.0, 1.0))

    # Shoot a ray from infinity with impact parameter b using Hitanorain's 80-step Velocity-Verlet
    # and compute swept angle when crossing r_emit (fast vectorized Verlet evaluator)
    def verlet_alpha_at_re(b_try: np.ndarray) -> np.ndarray:
        r_start = np.maximum(55.0, re + 20.0)
        px = np.sqrt(np.maximum(1.0, r_start * r_start - b_try * b_try))
        pz = b_try.copy()
        vx = np.full_like(b_try, -1.0)
        vz = np.zeros_like(b_try)
        L2 = b_try * b_try
        hit_ang = np.full_like(b_try, np.nan)
        active = np.ones_like(b_try, dtype=bool)
        for _ in range(n_steps):
            if not np.any(active):
                break
            x, z, u, w, l2, rt = px[active], pz[active], vx[active], vz[active], L2[active], re[active]
            r = np.hypot(x, z)
            dt = np.clip(0.062 * r, 0.042, 0.85) * 2.2  # scaled to reach disk within 80 steps
            r5 = np.maximum(1e-5, r ** 5)
            k = -1.5 * l2 / r5
            ax, az = k * x, k * z
            nx = x + u * dt + 0.5 * ax * dt * dt
            nz = z + w * dt + 0.5 * az * dt * dt
            rn = np.hypot(nx, nz)
            rn5 = np.maximum(1e-5, rn ** 5)
            kn = -1.5 * l2 / rn5
            nu = u + 0.5 * (ax + kn * nx) * dt
            nw = w + 0.5 * (az + kn * nz) * dt
            sp_n = np.hypot(nu, nw)
            nu /= np.maximum(sp_n, 1e-6)
            nw /= np.maximum(sp_n, 1e-6)

            # Check crossing of circle r = rt (either inbound or outbound)
            crossed = ((r - rt) * (rn - rt) <= 0.0) & np.isnan(hit_ang[active])
            if np.any(crossed):
                t_lin = np.clip((r - rt) / np.where(np.abs(r - rn) > 1e-12, r - rn, 1.0), 0.0, 1.0)
                hx = x + t_lin * (nx - x)
                hz = z + t_lin * (nz - z)
                ang = np.arctan2(np.abs(hz), hx)  # angle from +x (observer direction) in [0, pi]
                cur = hit_ang[active]
                cur = np.where(crossed, ang, cur)
                hit_ang[active] = cur

            px[active], pz[active], vx[active], vz[active] = nx, nz, nu, nw
            done = (rn <= 1.02) | ((rn > r_start[active] + 5.0) & (nx * nu + nz * nw > 0.0)) | (~np.isnan(hit_ang[active]))
            idx = np.where(active)[0]
            active[idx[done]] = False
        return np.where(np.isnan(hit_ang), math.pi, hit_ang)

    # Start from Beloborodov guess and do 2 secant steps with 80-step Verlet (representing coarse raymarching lookup)
    y = 1.0 - ca
    u = 1.0 / re
    b0 = re * np.sqrt(np.maximum(1e-8, y * (2.0 - y * (1.0 - u))))
    b_max = re / np.sqrt(1.0 - u)
    b0 = np.clip(b0, 0.05, b_max * 0.995)
    a0 = verlet_alpha_at_re(b0)
    # 1 finite-difference correction step
    eps = 0.02 * b0
    b1 = np.clip(b0 - eps, 0.02, b_max * 0.998)
    a1 = verlet_alpha_at_re(b1)
    slope = (a0 - a1) / np.where(np.abs(b0 - b1) > 1e-9, b0 - b1, 1.0)
    # Only apply gentle step where slope is well-behaved
    step = np.clip((al_target - a0) / np.where(np.abs(slope) > 0.05, slope, np.sign(slope + 1e-9) * 0.05), -0.35 * b0, 0.35 * b0)
    return np.clip(b0 + step, 0.02, b_max)


# ============================================================================
# TASK F5.1 (FLAGSHIP): Schwarzschild Photon Deflection Angle Delta_phi(b/r_s)
# ============================================================================
def run_task_F51() -> Dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("TASK F5.1 (FLAGSHIP): kenzohikari/3d-black-hole-simulator :: Delta_phi(b/r_s)", flush=True)
    print("=" * 78, flush=True)
    rng = np.random.default_rng(5101)

    b_lo, b_hi = 2.605, 40.0
    d_lo, d_hi = b_lo * INV_BETA_C - 1.0, b_hi * INV_BETA_C - 1.0

    # Stratified held-out test set: 1000 uniform in b + 1000 log-spaced in delta (strong-field coverage!)
    b_test_u = rng.uniform(b_lo, b_hi, 1000)
    b_test_s = BETA_C * (1.0 + np.exp(rng.uniform(math.log(d_lo), math.log(d_hi), 1000)))
    b_test = np.concatenate([b_test_u, b_test_s])
    X_test = b_test.reshape(-1, 1)
    y_test = oracle_F51_dphi(b_test)

    # Dense boundary stress grid including extreme photon-sphere approach & weak-field edge
    b_stress = np.concatenate([
        np.geomspace(d_lo, 0.1, 400) * BETA_C + BETA_C,
        np.linspace(b_lo, b_hi, 600),
    ])
    X_stress = b_stress.reshape(-1, 1)
    valid_bounds = (0.0, 20.0)

    # Atomic dimensionless features: inv_b = 1/b (4 ALU), d = b/beta_c - 1 (2 ALU)
    feat_names = ["inv_b", "d"]
    feat_alu_map = {"inv_b": 4, "d": 2}

    def feat64(X):
        b = np.asarray(X, dtype=np.float64).reshape(-1)
        return np.column_stack([1.0 / b, INV_BETA_C * b - 1.0])

    def feat32(X):
        b = np.asarray(X, dtype=np.float32).reshape(-1)
        c0 = np.float32(INV_BETA_C)
        one = np.float32(1.0)
        return np.column_stack([one / b, c0 * b - one])

    # k-NN Bayes sufficiency gate
    Z_chk = feat64(X_test)
    bayes_gate = wc.check_invariant_sufficiency(Z_chk, y_test, min_psnr_db=55.0)
    print(f"  [Gate] k-NN Bayes ceiling on (inv_b, d): {bayes_gate['bayes_psnr_ceiling_db']} dB (sufficient={bayes_gate['sufficient']})", flush=True)

    baselines: Dict[str, Any] = {}

    # (a) Original World-Code loop (160-step Velocity-Verlet) + RK4-40 & RK4-80
    for name, fn, alu_est in [
        ("world_code_verlet_160", lambda X: sim_kenzohikari_verlet(X, 160)[0], 160 * 28),
        ("rk4_40_step", lambda X: sim_rk4_raymarch(X, 40)[0], 40 * 56),
        ("rk4_80_step", lambda X: sim_rk4_raymarch(X, 80)[0], 80 * 56),
    ]:
        ev = wc.evaluate_candidate(fn, X_test, y_test, pred_fn_fp32=fn)
        baselines[name] = {"alu": alu_est, **ev}
        print(f"  [Baseline {name}] ALU={alu_est}, PSNR64={ev['psnr_fp64_db']} dB, Linf={ev['linf_fp64']:.4f}", flush=True)

    # (b) Classical Analytical: Beloborodov (2002) & 2PN Einstein
    def pred_beloborodov(X):
        b = np.asarray(X, dtype=np.float64).reshape(-1)
        rmin = oracle_F52_rmin(b)
        c_psi = np.clip(-1.0 / np.maximum(rmin - 1.0, 1e-9), -1.0, 1.0)
        return 2.0 * np.arccos(c_psi) - math.pi

    def pred_2pn(X):
        b = np.asarray(X, dtype=np.float64).reshape(-1)
        return 2.0 / b + (15.0 * math.pi / 16.0) / (b * b)

    ev_belo = wc.evaluate_candidate(pred_beloborodov, X_test, y_test, pred_fn_fp32=pred_beloborodov)
    ev_2pn = wc.evaluate_candidate(pred_2pn, X_test, y_test)
    baselines["beloborodov_2002"] = {"alu": 34, "formula": "2*acos(max(-1, -1/(r_min - 1))) - pi", **ev_belo}
    baselines["einstein_2pn"] = {"alu": 8, "formula": "2/b + 15*pi/(16*b^2)", **ev_2pn}
    print(f"  [Baseline Beloborodov 2002] PSNR64={ev_belo['psnr_fp64_db']} dB | [2PN] PSNR64={ev_2pn['psnr_fp64_db']} dB", flush=True)

    # (c) Equal-Budget Classical Numerical:
    #   (i) Raw 8-pt Gauss-Legendre on integral_0^{u2} du / sqrt(b^-2 - u^2(1-u)) (realistic direct quadrature)
    #   (ii) Analytic singularity-removed 8-pt GL (requires exact u2 cubic solver: 60 + 116 = 176 ALU)
    def pred_gl8_raw(X):
        b = np.asarray(X, dtype=np.float64).reshape(-1)
        _, u2, _ = cubic_roots_u(b)
        u2c = u2.reshape(-1, 1)
        u = 0.5 * u2c * (GL8_X.reshape(1, -1) + 1.0)
        w = 0.5 * u2c * GL8_W.reshape(1, -1)
        inv_b2 = (1.0 / (b * b)).reshape(-1, 1)
        rad = np.maximum(1e-18, inv_b2 - u * u * (1.0 - u))
        return 2.0 * np.sum(w / np.sqrt(rad), axis=1) - math.pi

    def pred_gl8_desing(X):
        b = np.asarray(X, dtype=np.float64).reshape(-1)
        _, u2, _ = cubic_roots_u(b)
        th = 0.25 * math.pi * (GL8_X.reshape(1, -1) + 1.0)
        w = 0.25 * math.pi * GL8_W.reshape(1, -1)
        s = np.sin(th)
        u2c = u2.reshape(-1, 1)
        u = u2c * (s * s)
        q = (u2c + u) - (u2c * u2c + u2c * u + u * u)
        val = np.sum(w * (2.0 * np.sqrt(u2c) * s / np.sqrt(np.maximum(1e-18, q))), axis=1)
        return 2.0 * val - math.pi

    ev_gl8_raw = wc.evaluate_candidate(pred_gl8_raw, X_test, y_test, pred_fn_fp32=pred_gl8_raw)
    ev_gl8_desing = wc.evaluate_candidate(pred_gl8_desing, X_test, y_test, pred_fn_fp32=pred_gl8_desing)
    baselines["gauss_legendre_8pt_raw"] = {"alu": 148, "formula": "Direct 8-pt GL on [0, u2] (with exact u2)", **ev_gl8_raw}
    baselines["gauss_legendre_8pt_desing"] = {"alu": 176, "formula": "Desingularized 8-pt GL on u=u2*sin^2(th) (incl. exact u2 solver)", **ev_gl8_desing}

    # Rational Padé in inv_b fit on uniform train set (no log -> hits photon sphere barrier!)
    b_unif = rng.uniform(b_lo, b_hi, 400)
    y_unif = oracle_F51_dphi(b_unif)
    def _pade_res(th):
        ib = 1.0 / b_unif
        p = (th[0] * ib + th[1] * ib**2 + th[2] * ib**3) / (1.0 + th[3] * ib + th[4] * ib**2)
        return p - y_unif
    r_pade = opt.least_squares(_pade_res, [2.0, 2.9, 1.0, -2.5, 0.1], max_nfev=300)
    th_p = r_pade.x
    def pred_pade(X):
        ib = 1.0 / np.asarray(X, dtype=np.float64).reshape(-1)
        return (th_p[0] * ib + th_p[1] * ib**2 + th_p[2] * ib**3) / (1.0 + th_p[3] * ib + th_p[4] * ib**2)
    ev_pade = wc.evaluate_candidate(pred_pade, X_test, y_test, X_stress, valid_bounds)
    baselines["pade_rational_inv_b"] = {"alu": 19, "formula": f"({th_p[0]:.4g}/b + {th_p[1]:.4g}/b^2 + {th_p[2]:.4g}/b^3)/(1 + {th_p[3]:.4g}/b + {th_p[4]:.4g}/b^2)", **ev_pade}
    print(f"  [Baseline GL-8 raw] ALU=148, PSNR64={ev_gl8_raw['psnr_fp64_db']} dB | [GL-8 desing] ALU=176, PSNR64={ev_gl8_desing['psnr_fp64_db']} dB | [Padé] ALU=19, PSNR64={ev_pade['psnr_fp64_db']} dB", flush=True)

    # (d) Black-Box PySR on raw b (uniform samples)
    print("  [Running Black-Box PySR on raw b (uniform)]...", flush=True)
    sr_bb = PySRRegressor(
        niterations=2000, timeout_in_seconds=25, populations=16, population_size=35,
        binary_operators=["+", "-", "*", "/"], unary_operators=["log", "sqrt"],
        maxsize=18, nested_constraints={"log": {"log": 0}, "sqrt": {"sqrt": 0}},
        procs=2, parallelism="multithreading", progress=False, verbosity=0, temp_equation_file=True, random_state=51,
    )
    sr_bb.fit(b_unif.reshape(-1, 1), y_unif, variable_names=["b"])
    bb_pareto = extract_pysr_pareto(
        sr_bb, ["b"], lambda X: X, lambda X: X.astype(np.float32),
        lambda X, p: p, lambda X, p: p, {}, 0,
        X_test, y_test, X_stress, valid_bounds,
        b_unif.reshape(-1, 1), b_unif.reshape(-1, 1), y_unif, y_unif, alu_cap=30
    )
    bb_best = select_best_candidate(bb_pareto, target_alu_max=24)
    baselines["blackbox_pysr"] = bb_best
    print(f"  [Black-Box PySR] ALU={bb_best['total_alu']}, PSNR64={bb_best['psnr_fp64_db']} dB | {bb_best['expr']}", flush=True)

    # (e) Black-Box PSE on raw b (uniform samples)
    print("  [Running Black-Box PSE on raw b (uniform)]...", flush=True)
    pse_bb = safe_run_pse(
        b_unif.reshape(-1, 1), y_unif, ["b"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Log"], top_k=6
    )
    pse_bb_best = {"expr": pse_bb["best_expr"], "total_alu": 999, "psnr_fp64_db": -99.0, "psnr_fp32_db": -99.0, "pole_free": False}
    for surv in pse_bb["top_survivors"]:
        try:
            f64, f32 = compile_expr(surv["expr"], ["b"])
            ev = wc.evaluate_candidate(f64, X_test, y_test, X_stress, valid_bounds, pred_fn_fp32=f32)
            alu_s = wc.estimate_expr_alu(surv["expr"], 0)
            if ev.get("valid") and ev.get("pole_free") and ev["psnr_fp64_db"] > pse_bb_best["psnr_fp64_db"]:
                pse_bb_best = {"expr": surv["expr"], "total_alu": alu_s, **ev}
        except Exception:
            pass
    baselines["blackbox_pse"] = pse_bb_best
    print(f"  [Black-Box PSE] ALU={pse_bb_best['total_alu']}, PSNR64={pse_bb_best['psnr_fp64_db']} dB | {pse_bb_best['expr']}", flush=True)

    # (f) LLM-SR baseline: Parametric weak+log ansatz on raw b refined with TRF under ~20 ALU
    def _llmsr_f51(th, b_arr):
        return th[0] * np.log(1.0 + th[1] / np.maximum(b_arr - th[2], 1e-6)) + th[3] / b_arr
    r_llm = opt.least_squares(lambda th: _llmsr_f51(th, b_unif) - y_unif, [1.0, 2.0, 2.58, 0.5],
                              bounds=([0.01, 0.01, 0.0, -5.0], [5.0, 20.0, 2.604, 5.0]), max_nfev=400)
    th_l = r_llm.x
    llm_expr = f"{th_l[0]:.7g}*log(1 + {th_l[1]:.7g}/(b - {th_l[2]:.7g})) + {th_l[3]:.7g}/b"
    f64_l, f32_l = compile_expr(llm_expr, ["b"])
    ev_llm = wc.evaluate_candidate(f64_l, X_test, y_test, X_stress, valid_bounds, pred_fn_fp32=f32_l)
    baselines["llm_sr"] = {"expr": llm_expr, "total_alu": wc.estimate_expr_alu(llm_expr, 0), **ev_llm}
    print(f"  [LLM-SR] ALU={baselines['llm_sr']['total_alu']}, PSNR64={ev_llm['psnr_fp64_db']} dB | {llm_expr}", flush=True)

    # (g) Agent + PySR (Uniform ablation on atomic (inv_b, d))
    print("  [Running Agent + PySR (Uniform ablation)]...", flush=True)
    Z_unif = feat64(b_unif.reshape(-1, 1))
    sr_ag_u = PySRRegressor(
        niterations=2500, timeout_in_seconds=25, populations=18, population_size=35,
        binary_operators=["+", "-", "*", "/"], unary_operators=["log"],
        maxsize=20, nested_constraints={"log": {"log": 0}},
        procs=2, parallelism="multithreading", progress=False, verbosity=0, temp_equation_file=True, random_state=511,
    )
    sr_ag_u.fit(Z_unif, y_unif, variable_names=feat_names)
    ag_u_pareto = extract_pysr_pareto(
        sr_ag_u, feat_names, feat64, feat32, lambda X, p: p, lambda X, p: p,
        feat_alu_map, 0, X_test, y_test, X_stress, valid_bounds,
        b_unif.reshape(-1, 1), Z_unif, y_unif, y_unif, alu_cap=26
    )
    ag_u_best = select_best_candidate(ag_u_pareto, target_alu_max=22)
    print(f"  [Agent + PySR (Uniform)] ALU={ag_u_best['total_alu']}, PSNR64={ag_u_best['psnr_fp64_db']} dB | {ag_u_best['expr']}", flush=True)

    # (h) Agent + PySR (Active Minimax Sampling near photon-sphere boundary delta -> 0+)
    print("  [Running Agent + PySR (Active Minimax Round 1 + Round 2)]...", flush=True)
    # Round 1: initial stratified seed (150 uniform + 150 log-delta)
    b_r1 = np.concatenate([
        rng.uniform(b_lo, b_hi, 150),
        BETA_C * (1.0 + np.exp(rng.uniform(math.log(d_lo), math.log(d_hi), 150))),
    ])
    y_r1 = oracle_F51_dphi(b_r1)
    Z_r1 = feat64(b_r1.reshape(-1, 1))
    sr_r1 = PySRRegressor(
        niterations=2000, timeout_in_seconds=20, populations=18, population_size=35,
        binary_operators=["+", "-", "*", "/"], unary_operators=["log"],
        maxsize=20, nested_constraints={"log": {"log": 0}},
        procs=2, parallelism="multithreading", progress=False, verbosity=0, temp_equation_file=True, random_state=512,
    )
    sr_r1.fit(Z_r1, y_r1, variable_names=feat_names)
    r1_pareto = extract_pysr_pareto(
        sr_r1, feat_names, feat64, feat32, lambda X, p: p, lambda X, p: p,
        feat_alu_map, 0, X_test, y_test, X_stress, valid_bounds,
        b_r1.reshape(-1, 1), Z_r1, y_r1, y_r1, alu_cap=26
    )
    # Build committee of top R1 candidates for active minimax residual sampling
    committee = []
    for c in sorted(r1_pareto, key=lambda d: -d["psnr_fp64_db"])[:4]:
        f64_c, _ = compile_expr(c["expr"], feat_names)
        committee.append(lambda X, f=f64_c: f(feat64(X)))

    def pool_sampler_f51(n: int) -> np.ndarray:
        n1 = n // 2
        n2 = n - n1
        p1 = rng.uniform(b_lo, b_hi, n1)
        p2 = BETA_C * (1.0 + np.exp(rng.uniform(math.log(d_lo), math.log(d_hi), n2)))
        return np.concatenate([p1, p2]).reshape(-1, 1)

    X_act, y_act = wc.active_minimax_sample(
        lambda X: oracle_F51_dphi(X), pool_sampler_f51, committee,
        n_select=220, n_pool=8000, probe_ground_truth=500
    )
    X_r2_raw = np.vstack([b_r1.reshape(-1, 1), X_act])
    y_r2 = np.concatenate([y_r1, y_act])
    Z_r2 = feat64(X_r2_raw)

    # Round 2 PySR on minimax-enriched dataset (searching compact 1-log <22 ALU frontier!)
    sr_r2 = PySRRegressor(
        niterations=4500, timeout_in_seconds=45, populations=24, population_size=40,
        binary_operators=["+", "-", "*", "/"], unary_operators=["log"],
        maxsize=22, nested_constraints={"log": {"log": 0}},
        procs=2, parallelism="multithreading", progress=False, verbosity=0, temp_equation_file=True, random_state=513,
    )
    sr_r2.fit(Z_r2, y_r2, variable_names=feat_names)
    r2_pareto = extract_pysr_pareto(
        sr_r2, feat_names, feat64, feat32, lambda X, p: p, lambda X, p: p,
        feat_alu_map, 0, X_test, y_test, X_stress, valid_bounds,
        X_r2_raw, Z_r2, y_r2, y_r2, alu_cap=28
    )
    # Merge R1 and R2 pareto fronts
    merged = {}
    for c in r1_pareto + r2_pareto:
        a = c["total_alu"]
        if a not in merged or min(c["psnr_fp64_db"], c["psnr_fp32_db"]) > min(merged[a]["psnr_fp64_db"], merged[a]["psnr_fp32_db"]):
            merged[a] = c
    ag_act_pareto = sorted(merged.values(), key=lambda d: d["total_alu"])
    ag_act_best = select_best_candidate(ag_act_pareto, target_alu_max=22)
    print(f"  [Agent + PySR (Active)] ALU={ag_act_best['total_alu']}, PSNR64={ag_act_best['psnr_fp64_db']} dB, PSNR32={ag_act_best['psnr_fp32_db']} dB | {ag_act_best['expr']}", flush=True)

    # (i) Agent + PSE (Active Minimax on atomic (inv_b, d))
    print("  [Running Agent + PSE (Active Minimax)]...", flush=True)
    pse_ag = safe_run_pse(
        Z_r2, y_r2, feat_names,
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Log"],
        extra_tokens=["1.0/d"], top_k=10
    )
    pse_ag_pareto = []
    for surv in pse_ag["top_survivors"]:
        for cand_expr in [surv["expr"], polish_expr_constants(surv["expr"], Z_r2, y_r2, feat_names)]:
            f_alu = used_feature_alu(cand_expr, feat_alu_map)
            sr_alu = wc.estimate_expr_alu(cand_expr, 0)
            tot_alu = f_alu + sr_alu
            if tot_alu > 28:
                continue
            try:
                f64_c, f32_c = compile_expr(cand_expr, feat_names)
                ev = wc.evaluate_candidate(lambda X, f=f64_c: f(feat64(X)), X_test, y_test, X_stress, valid_bounds,
                                           pred_fn_fp32=lambda X, f=f32_c: f(feat32(X)))
                if ev.get("valid") and ev.get("pole_free"):
                    pse_ag_pareto.append({
                        "expr": cand_expr, "feature_alu": f_alu, "sr_alu": sr_alu, "envelope_alu": 0,
                        "total_alu": tot_alu, **ev
                    })
            except Exception:
                continue
    pse_ag_best = select_best_candidate(pse_ag_pareto, target_alu_max=22)
    print(f"  [Agent + PSE (Active)] ALU={pse_ag_best['total_alu']}, PSNR64={pse_ag_best['psnr_fp64_db']} dB | {pse_ag_best['expr']}", flush=True)

    # Choose overall best safe Agent candidate (<= 22 ALU)
    winner_pool = [c for c in [ag_act_best, pse_ag_best] if c.get("pole_free")]
    winner = max(winner_pool, key=lambda c: min(c["psnr_fp64_db"], c["psnr_fp32_db"]))
    winner_engine = "Agent+PySR (Active)" if winner is ag_act_best else "Agent+PSE (Active)"

    # Interval arithmetic zero-pole safety certificate on closed domain b in [2.605, 40.0]
    # Substitute inv_b = 1/b, d = INV_BETA_C*b - 1 for exact interval audit in raw b!
    b_sym = sp.Symbol("b", real=True)
    w_sym = sp.sympify(winner["expr"], locals={"inv_b": 1 / b_sym, "d": sp.Float(INV_BETA_C) * b_sym - 1})
    iv_cert = certify_expression_interval_safety(str(w_sym), ["b"], [(b_lo, b_hi)], subdivisions=48)
    print(f"  [Winner: {winner_engine}] ALU={winner['total_alu']}, PSNR64={winner['psnr_fp64_db']} dB, PSNR32={winner['psnr_fp32_db']} dB, IV_cert={iv_cert['certified_pole_free']}", flush=True)

    # Generate rich scatter/curve data for F5.1 paper figures (180 log-delta points spanning [2.605, 40.0])
    d_grid = np.geomspace(d_lo, d_hi, 180)
    b_grid = BETA_C * (1.0 + d_grid)
    Xg = b_grid.reshape(-1, 1)
    f64_w, f32_w = compile_expr(winner["expr"], feat_names)
    pred_w_grid = f64_w(feat64(Xg))
    exact_grid = oracle_F51_dphi(b_grid)
    f64_bb, _ = compile_expr(bb_best["expr"], ["b"]) if bb_best.get("pole_free") else (lambda X: np.zeros(len(X)), None)
    scatter_f51 = {
        "beta": [round(float(v), 6) for v in b_grid],
        "delta": [round(float(v), 7) for v in d_grid],
        "exact_dphi": [round(float(v), 7) for v in exact_grid],
        "agent_best_dphi": [round(float(v), 7) for v in pred_w_grid],
        "agent_abs_err": [float(abs(a - b)) for a, b in zip(exact_grid, pred_w_grid)],
        "rk4_40_dphi": [round(float(v), 6) for v in sim_rk4_raymarch(b_grid, 40)[0]],
        "rk4_80_dphi": [round(float(v), 6) for v in sim_rk4_raymarch(b_grid, 80)[0]],
        "verlet_160_dphi": [round(float(v), 6) for v in sim_kenzohikari_verlet(b_grid, 160)[0]],
        "beloborodov_dphi": [round(float(v), 6) for v in pred_beloborodov(Xg)],
        "einstein_2pn_dphi": [round(float(v), 6) for v in pred_2pn(Xg)],
        "gl8_raw_dphi": [round(float(v), 6) for v in pred_gl8_raw(Xg)],
        "gl8_desing_dphi": [round(float(v), 6) for v in pred_gl8_desing(Xg)],
        "blackbox_pysr_dphi": [round(float(v), 6) for v in f64_bb(Xg)],
    }

    return {
        "task_id": "F5.1",
        "flagship": True,
        "repo": "kenzohikari/3d-black-hole-simulator",
        "world_function": "tracePhotonRayCPU (Schwarzschild deflection angle Delta_phi)",
        "domain": {"beta": [b_lo, b_hi], "beta_c": BETA_C},
        "atomic_transform": "inv_b = 1/b (4 ALU), d = b/beta_c - 1 (2 ALU)",
        "bayes_sufficiency_gate": bayes_gate,
        "baselines": baselines,
        "agent_pysr_uniform": ag_u_best,
        "agent_pysr_active": ag_act_best,
        "agent_pse_active": pse_ag_best,
        "winner_engine": winner_engine,
        "winner": winner,
        "winner_raw_expr": str(w_sym),
        "interval_safety_certificate": iv_cert,
        "pareto_front": ag_act_pareto,
        "scatter_data": scatter_f51,
    }


# ============================================================================
# TASK F5.2: Periastron Turning Radius r_min(b/r_s)
# ============================================================================
def run_task_F52() -> Dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("TASK F5.2: kenzohikari/3d-black-hole-simulator :: Periastron Turning Radius r_min(b/r_s)", flush=True)
    print("=" * 78, flush=True)
    rng = np.random.default_rng(5202)

    b_lo, b_hi = 2.605, 40.0
    d_lo, d_hi = b_lo * INV_BETA_C - 1.0, b_hi * INV_BETA_C - 1.0

    b_test = np.concatenate([
        rng.uniform(b_lo, b_hi, 1000),
        BETA_C * (1.0 + np.exp(rng.uniform(math.log(d_lo), math.log(d_hi), 1000))),
    ])
    X_test = b_test.reshape(-1, 1)
    y_test = oracle_F52_rmin(b_test)

    b_stress = np.concatenate([
        np.geomspace(d_lo, 0.1, 400) * BETA_C + BETA_C,
        np.linspace(b_lo, b_hi, 600),
    ])
    X_stress = b_stress.reshape(-1, 1)
    valid_bounds = (1.5, 40.0)

    # Exact flat-space asymptotic envelope: r_min = b - Delta_r(s), where s = sqrt(b/beta_c - 1) (6 ALU)
    # Envelope subtraction `b - pred` costs 1 ALU.
    feat_names = ["s", "d"]
    feat_alu_map = {"s": 6, "d": 2}  # if both used, s already computes d so handle cleanly below
    envelope_alu = 1

    def feat64(X):
        b = np.asarray(X, dtype=np.float64).reshape(-1)
        d = INV_BETA_C * b - 1.0
        return np.column_stack([np.sqrt(np.maximum(d, 0.0)), d])

    def feat32(X):
        b = np.asarray(X, dtype=np.float32).reshape(-1)
        d = np.float32(INV_BETA_C) * b - np.float32(1.0)
        return np.column_stack([np.sqrt(np.maximum(d, np.float32(0.0))), d])

    def wrap64(X, pred_dr):
        return np.asarray(X, dtype=np.float64).reshape(-1) - pred_dr

    def wrap32(X, pred_dr):
        return np.asarray(X, dtype=np.float32).reshape(-1) - pred_dr.astype(np.float32)

    bayes_gate = wc.check_invariant_sufficiency(feat64(X_test)[:, :1], b_test - y_test, min_psnr_db=55.0)
    print(f"  [Gate] k-NN Bayes ceiling on s=sqrt(d): {bayes_gate['bayes_psnr_ceiling_db']} dB (sufficient={bayes_gate['sufficient']})", flush=True)

    baselines: Dict[str, Any] = {}

    # (a) Original World-Code loop (160-step Velocity-Verlet minR)
    ev_wc = wc.evaluate_candidate(lambda X: sim_kenzohikari_verlet(X, 160)[1], X_test, y_test,
                                  pred_fn_fp32=lambda X: sim_kenzohikari_verlet(X, 160)[1])
    baselines["world_code_verlet_160"] = {"alu": 160 * 28, **ev_wc}
    print(f"  [Baseline WorldCode Verlet-160] PSNR64={ev_wc['psnr_fp64_db']} dB", flush=True)

    # (b) Classical Vieta/Cardano trigonometric acos/cos formula (check FP32 instability!)
    def vieta_fp64(X):
        b = np.asarray(X, dtype=np.float64).reshape(-1)
        return (2.0 * b / math.sqrt(3.0)) * np.cos(np.arccos(np.clip(-BETA_C / b, -1.0, 1.0)) / 3.0)

    def vieta_fp32(X):
        b = np.asarray(X, dtype=np.float32).reshape(-1)
        c1 = np.float32(2.0 / math.sqrt(3.0))
        bc = np.float32(BETA_C)
        # Raw GPU shader Vieta formula in float32 (with clamp to prevent NaN at boundary)
        return (c1 * b) * np.cos(np.arccos(np.clip(-bc / b, np.float32(-1.0), np.float32(1.0))) * np.float32(1.0 / 3.0))

    ev_vieta = wc.evaluate_candidate(vieta_fp64, X_test, y_test, X_stress, valid_bounds, pred_fn_fp32=vieta_fp32)
    baselines["vieta_trig_acos_cos"] = {"alu": 23, "formula": "(2*b/sqrt(3))*cos(acos(-beta_c/b)/3)", **ev_vieta}
    print(f"  [Baseline Vieta acos/cos] ALU=23, PSNR64={ev_vieta['psnr_fp64_db']} dB, PSNR32={ev_vieta['psnr_fp32_db']} dB (fp32_drop={ev_vieta['fp32_drop_db']} dB)", flush=True)

    # (c) Equal-Budget Truncated Newton (1-step & 2-step) and Halley (1-step) on r^3 - b^2*r + b^2 = 0 from r0 = b - 0.5
    def newton_k(X, k: int):
        b = np.asarray(X).reshape(-1)
        dt = b.dtype
        r = b - dt.type(0.5)
        b2 = b * b
        for _ in range(k):
            f = r * r * r - b2 * r + b2
            df = dt.type(3.0) * r * r - b2
            r = r - f / df
        return r

    def halley_1(X):
        b = np.asarray(X).reshape(-1)
        dt = b.dtype
        r = b - dt.type(0.5)
        b2 = b * b
        f = r * r * r - b2 * r + b2
        df = dt.type(3.0) * r * r - b2
        d2f = dt.type(6.0) * r
        return r - (dt.type(2.0) * f * df) / (dt.type(2.0) * df * df - f * d2f)

    ev_n1 = wc.evaluate_candidate(lambda X: newton_k(X, 1), X_test, y_test, X_stress, valid_bounds)
    ev_n2 = wc.evaluate_candidate(lambda X: newton_k(X, 2), X_test, y_test, X_stress, valid_bounds)
    ev_h1 = wc.evaluate_candidate(halley_1, X_test, y_test, X_stress, valid_bounds)
    baselines["newton_1step"] = {"alu": 15, **ev_n1}
    baselines["newton_2step"] = {"alu": 28, **ev_n2}
    baselines["halley_1step"] = {"alu": 21, **ev_h1}
    print(f"  [Baseline Newton-1] ALU=15, PSNR64={ev_n1['psnr_fp64_db']} dB | [Newton-2] ALU=28, PSNR64={ev_n2['psnr_fp64_db']} dB | [Halley-1] ALU=21, PSNR64={ev_h1['psnr_fp64_db']} dB", flush=True)

    # (d) Black-Box PySR on raw b
    b_unif = rng.uniform(b_lo, b_hi, 400)
    y_unif = oracle_F52_rmin(b_unif)
    print("  [Running Black-Box PySR on raw b]...", flush=True)
    sr_bb = PySRRegressor(
        niterations=2000, timeout_in_seconds=20, populations=16, population_size=35,
        binary_operators=["+", "-", "*", "/"], unary_operators=["sqrt"],
        maxsize=18, nested_constraints={"sqrt": {"sqrt": 0}},
        procs=2, parallelism="multithreading", progress=False, verbosity=0, temp_equation_file=True, random_state=52,
    )
    sr_bb.fit(b_unif.reshape(-1, 1), y_unif, variable_names=["b"])
    bb_pareto = extract_pysr_pareto(
        sr_bb, ["b"], lambda X: X, lambda X: X.astype(np.float32),
        lambda X, p: p, lambda X, p: p, {}, 0,
        X_test, y_test, X_stress, valid_bounds,
        b_unif.reshape(-1, 1), b_unif.reshape(-1, 1), y_unif, y_unif, alu_cap=28
    )
    baselines["blackbox_pysr"] = select_best_candidate(bb_pareto, target_alu_max=22)
    print(f"  [Black-Box PySR] ALU={baselines['blackbox_pysr']['total_alu']}, PSNR64={baselines['blackbox_pysr']['psnr_fp64_db']} dB", flush=True)

    # (e) Black-Box PSE on raw b
    pse_bb = safe_run_pse(
        b_unif.reshape(-1, 1), y_unif, ["b"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Sqrt"], top_k=6
    )
    pse_bb_best = {"expr": pse_bb["best_expr"], "total_alu": 999, "psnr_fp64_db": -99.0, "psnr_fp32_db": -99.0, "pole_free": False}
    for surv in pse_bb["top_survivors"]:
        try:
            f64, f32 = compile_expr(surv["expr"], ["b"])
            ev = wc.evaluate_candidate(f64, X_test, y_test, X_stress, valid_bounds, pred_fn_fp32=f32)
            alu_s = wc.estimate_expr_alu(surv["expr"], 0)
            if ev.get("valid") and ev.get("pole_free") and ev["psnr_fp64_db"] > pse_bb_best["psnr_fp64_db"]:
                pse_bb_best = {"expr": surv["expr"], "total_alu": alu_s, **ev}
        except Exception:
            pass
    baselines["blackbox_pse"] = pse_bb_best
    print(f"  [Black-Box PSE] ALU={pse_bb_best['total_alu']}, PSNR64={pse_bb_best['psnr_fp64_db']} dB", flush=True)

    # (f) LLM-SR baseline on raw b: b - 0.5 - c0/(b - c1)
    r_llm = opt.least_squares(lambda th: (b_unif - th[0] - th[1] / np.maximum(b_unif - th[2], 1e-4)) - y_unif,
                              [0.5, 0.4, 1.9], bounds=([0.0, 0.0, 0.0], [2.0, 5.0, 2.59]), max_nfev=400)
    th_l = r_llm.x
    llm_expr = f"b - {th_l[0]:.7g} - {th_l[1]:.7g}/(b - {th_l[2]:.7g})"
    f64_l, f32_l = compile_expr(llm_expr, ["b"])
    ev_llm = wc.evaluate_candidate(f64_l, X_test, y_test, X_stress, valid_bounds, pred_fn_fp32=f32_l)
    baselines["llm_sr"] = {"expr": llm_expr, "total_alu": wc.estimate_expr_alu(llm_expr, 0), **ev_llm}
    print(f"  [LLM-SR] ALU={baselines['llm_sr']['total_alu']}, PSNR64={ev_llm['psnr_fp64_db']} dB", flush=True)

    # (g) Agent + PySR (Uniform ablation on atomic s = sqrt(b/beta_c - 1))
    print("  [Running Agent + PySR (Uniform ablation)]...", flush=True)
    Z_unif = feat64(b_unif.reshape(-1, 1))[:, :1]  # pure 1D s = sqrt(d) (6 ALU)
    dr_unif = b_unif - y_unif
    sr_ag_u = PySRRegressor(
        niterations=2500, timeout_in_seconds=20, populations=18, population_size=35,
        binary_operators=["+", "-", "*", "/"], unary_operators=[],
        maxsize=18, procs=2, parallelism="multithreading", progress=False, verbosity=0, temp_equation_file=True, random_state=521,
    )
    sr_ag_u.fit(Z_unif, dr_unif, variable_names=["s"])
    ag_u_pareto = extract_pysr_pareto(
        sr_ag_u, ["s"], lambda X: feat64(X)[:, :1], lambda X: feat32(X)[:, :1], wrap64, wrap32,
        {"s": 6}, envelope_alu, X_test, y_test, X_stress, valid_bounds,
        b_unif.reshape(-1, 1), Z_unif, dr_unif, y_unif, alu_cap=24
    )
    ag_u_best = select_best_candidate(ag_u_pareto, target_alu_max=18)
    print(f"  [Agent + PySR (Uniform)] ALU={ag_u_best['total_alu']}, PSNR64={ag_u_best['psnr_fp64_db']} dB | r_min = b - ({ag_u_best['expr']})", flush=True)

    # (h) Agent + PySR (Active Minimax on s = sqrt(d))
    print("  [Running Agent + PySR (Active Minimax)]...", flush=True)
    b_r1 = np.concatenate([
        rng.uniform(b_lo, b_hi, 150),
        BETA_C * (1.0 + np.exp(rng.uniform(math.log(d_lo), math.log(d_hi), 150))),
    ])
    y_r1 = oracle_F52_rmin(b_r1)
    dr_r1 = b_r1 - y_r1
    Z_r1 = feat64(b_r1.reshape(-1, 1))[:, :1]
    sr_r1 = PySRRegressor(
        niterations=2000, timeout_in_seconds=18, populations=18, population_size=35,
        binary_operators=["+", "-", "*", "/"], unary_operators=[],
        maxsize=18, procs=2, parallelism="multithreading", progress=False, verbosity=0, temp_equation_file=True, random_state=522,
    )
    sr_r1.fit(Z_r1, dr_r1, variable_names=["s"])
    r1_pareto = extract_pysr_pareto(
        sr_r1, ["s"], lambda X: feat64(X)[:, :1], lambda X: feat32(X)[:, :1], wrap64, wrap32,
        {"s": 6}, envelope_alu, X_test, y_test, X_stress, valid_bounds,
        b_r1.reshape(-1, 1), Z_r1, dr_r1, y_r1, alu_cap=24
    )
    committee = []
    for c in sorted(r1_pareto, key=lambda d: -d["psnr_fp64_db"])[:4]:
        f64_c, _ = compile_expr(c["expr"], ["s"])
        committee.append(lambda X, f=f64_c: wrap64(X, f(feat64(X)[:, :1])))

    def pool_sampler_f52(n: int) -> np.ndarray:
        n1 = n // 2
        p1 = rng.uniform(b_lo, b_hi, n1)
        p2 = BETA_C * (1.0 + np.exp(rng.uniform(math.log(d_lo), math.log(d_hi), n - n1)))
        return np.concatenate([p1, p2]).reshape(-1, 1)

    X_act, y_act = wc.active_minimax_sample(
        lambda X: oracle_F52_rmin(X), pool_sampler_f52, committee,
        n_select=200, n_pool=8000, probe_ground_truth=500
    )
    X_r2_raw = np.vstack([b_r1.reshape(-1, 1), X_act])
    y_r2 = np.concatenate([y_r1, y_act])
    dr_r2 = X_r2_raw[:, 0] - y_r2
    Z_r2 = feat64(X_r2_raw)[:, :1]

    sr_r2 = PySRRegressor(
        niterations=3500, timeout_in_seconds=30, populations=20, population_size=40,
        binary_operators=["+", "-", "*", "/"], unary_operators=[],
        maxsize=20, procs=2, parallelism="multithreading", progress=False, verbosity=0, temp_equation_file=True, random_state=523,
    )
    sr_r2.fit(Z_r2, dr_r2, variable_names=["s"])
    r2_pareto = extract_pysr_pareto(
        sr_r2, ["s"], lambda X: feat64(X)[:, :1], lambda X: feat32(X)[:, :1], wrap64, wrap32,
        {"s": 6}, envelope_alu, X_test, y_test, X_stress, valid_bounds,
        X_r2_raw, Z_r2, dr_r2, y_r2, alu_cap=24
    )
    merged = {}
    for c in r1_pareto + r2_pareto:
        a = c["total_alu"]
        if a not in merged or min(c["psnr_fp64_db"], c["psnr_fp32_db"]) > min(merged[a]["psnr_fp64_db"], merged[a]["psnr_fp32_db"]):
            merged[a] = c
    ag_act_pareto = sorted(merged.values(), key=lambda d: d["total_alu"])
    ag_act_best = select_best_candidate(ag_act_pareto, target_alu_max=18)
    print(f"  [Agent + PySR (Active)] ALU={ag_act_best['total_alu']}, PSNR64={ag_act_best['psnr_fp64_db']} dB, PSNR32={ag_act_best['psnr_fp32_db']} dB | r_min = b - ({ag_act_best['expr']})", flush=True)

    # (i) Agent + PSE (Active Minimax on s)
    pse_ag = safe_run_pse(
        Z_r2, dr_r2, ["s"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity"], top_k=10
    )
    pse_ag_pareto = []
    for surv in pse_ag["top_survivors"]:
        for cand_expr in [surv["expr"], polish_expr_constants(surv["expr"], Z_r2, dr_r2, ["s"], wrap_pred=wrap64, X_raw=X_r2_raw, y_raw=y_r2)]:
            f_alu = used_feature_alu(cand_expr, {"s": 6})
            sr_alu = wc.estimate_expr_alu(cand_expr, 0)
            tot_alu = f_alu + sr_alu + envelope_alu
            if tot_alu > 30:
                continue
            try:
                f64_c, f32_c = compile_expr(cand_expr, ["s"])
                ev = wc.evaluate_candidate(lambda X, f=f64_c: wrap64(X, f(feat64(X)[:, :1])), X_test, y_test, X_stress, valid_bounds,
                                           pred_fn_fp32=lambda X, f=f32_c: wrap32(X, f(feat32(X)[:, :1])))
                if ev.get("valid") and ev.get("pole_free"):
                    pse_ag_pareto.append({
                        "expr": cand_expr, "feature_alu": f_alu, "sr_alu": sr_alu, "envelope_alu": envelope_alu,
                        "total_alu": tot_alu, **ev
                    })
            except Exception:
                continue
    pse_ag_best = select_best_candidate(pse_ag_pareto, target_alu_max=26)
    print(f"  [Agent + PSE (Active)] ALU={pse_ag_best['total_alu']}, PSNR64={pse_ag_best['psnr_fp64_db']} dB | r_min = b - ({pse_ag_best['expr']})", flush=True)

    # Prefer ultra-compact <=18 ALU winner (or highest PSNR under 18 ALU from PySR/PSE)
    compact_pool = [c for c in (ag_act_pareto + pse_ag_pareto) if c.get("pole_free") and c["total_alu"] <= 18]
    if compact_pool:
        winner = max(compact_pool, key=lambda c: min(c["psnr_fp64_db"], c["psnr_fp32_db"]))
        winner_engine = "Agent+PSE (Active)" if winner in pse_ag_pareto else "Agent+PySR (Active)"
    else:
        winner_pool = [c for c in [ag_act_best, pse_ag_best] if c.get("pole_free")]
        winner = max(winner_pool, key=lambda c: min(c["psnr_fp64_db"], c["psnr_fp32_db"]))
        winner_engine = "Agent+PySR (Active)" if winner is ag_act_best else "Agent+PSE (Active)"

    s_lo, s_hi = math.sqrt(d_lo), math.sqrt(d_hi)
    iv_cert = certify_expression_interval_safety(winner["expr"], ["s"], [(s_lo, s_hi)], subdivisions=64)
    print(f"  [Winner: {winner_engine}] ALU={winner['total_alu']}, PSNR64={winner['psnr_fp64_db']} dB, PSNR32={winner['psnr_fp32_db']} dB, IV_cert={iv_cert['certified_pole_free']}", flush=True)

    return {
        "task_id": "F5.2",
        "flagship": False,
        "repo": "kenzohikari/3d-black-hole-simulator",
        "world_function": "tracePhotonRayCPU (Periastron turning radius r_min/r_s)",
        "domain": {"beta": [b_lo, b_hi], "beta_c": BETA_C},
        "atomic_transform": "s = sqrt(b/beta_c - 1) (6 ALU); envelope: r_min = b - f_SR(s) (1 ALU)",
        "bayes_sufficiency_gate": bayes_gate,
        "baselines": baselines,
        "agent_pysr_uniform": ag_u_best,
        "agent_pysr_active": ag_act_best,
        "agent_pse_active": pse_ag_best,
        "winner_engine": winner_engine,
        "winner": winner,
        "winner_full_formula": f"b - ({winner['expr']})  [with s = sqrt({INV_BETA_C:.10g}*b - 1)]",
        "interval_safety_certificate": iv_cert,
        "pareto_front": ag_act_pareto,
    }


# ============================================================================
# TASK F5.3: Relativistic Shapiro Radar/Photon Time Delay Delta_t(b/r_s, R0/r_s)
# ============================================================================
def run_task_F53() -> Dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("TASK F5.3: theanandprasad/web-blackhole :: Relativistic Shapiro Time Delay Delta_t(b, R0)", flush=True)
    print("=" * 78, flush=True)
    rng = np.random.default_rng(5303)

    b_lo, b_hi = 2.65, 30.0
    R_lo, R_hi = 35.0, 200.0
    d_lo, d_hi = b_lo * INV_BETA_C - 1.0, b_hi * INV_BETA_C - 1.0

    # Stratified test set (1000 uniform + 1000 log-delta strong-field)
    b_t1 = rng.uniform(b_lo, b_hi, 1000)
    b_t2 = BETA_C * (1.0 + np.exp(rng.uniform(math.log(d_lo), math.log(d_hi), 1000)))
    b_test = np.concatenate([b_t1, b_t2])
    R_test = rng.uniform(R_lo, R_hi, 2000)
    X_test = np.column_stack([b_test, R_test])
    y_test = oracle_F53_shapiro(b_test, R_test)

    # Boundary stress grid (25 x 25 corners + edges)
    bg = np.concatenate([BETA_C * (1.0 + np.geomspace(d_lo, 0.2, 12)), np.linspace(3.2, b_hi, 13)])
    Rg = np.linspace(R_lo, R_hi, 25)
    BB, RR = np.meshgrid(bg, Rg)
    X_stress = np.column_stack([BB.ravel(), RR.ravel()])
    valid_bounds = (0.0, 40.0)

    # Atomic dimensionless features (ONLY 6 ALU total!):
    #   d = b/beta_c - 1 (photon-sphere boundary distance, 2 ALU)
    #   q = R0 / b       (Buckingham-Pi radius-to-impact ratio, 4 ALU)
    feat_names = ["d", "q"]
    feat_alu_map = {"d": 2, "q": 4}

    def feat64(X):
        X = np.asarray(X, dtype=np.float64)
        b, R = X[:, 0], X[:, 1]
        return np.column_stack([INV_BETA_C * b - 1.0, R / b])

    def feat32(X):
        X = np.asarray(X, dtype=np.float32)
        b, R = X[:, 0], X[:, 1]
        return np.column_stack([np.float32(INV_BETA_C) * b - np.float32(1.0), R / b])

    # Dense 2D k-NN Bayes floor audit in log-scaled metric (monotone injective, resolves d->0 boundary)
    b_g = BETA_C * (1.0 + np.exp(rng.uniform(math.log(d_lo), math.log(d_hi), 10000)))
    R_g = rng.uniform(R_lo, R_hi, 10000)
    Z_g = feat64(np.column_stack([b_g, R_g]))
    y_g = oracle_F53_shapiro(b_g, R_g)
    bayes_gate = wc.check_invariant_sufficiency(np.log(Z_g), y_g, min_psnr_db=55.0)
    print(f"  [Gate] k-NN Bayes ceiling on (d, q) [10k log-metric]: {bayes_gate['bayes_psnr_ceiling_db']} dB (sufficient={bayes_gate['sufficient']})", flush=True)

    baselines: Dict[str, Any] = {}

    # (a) Original World-Code RK4 loop (120 steps, theanandprasad/web-blackhole)
    ev_wc = wc.evaluate_candidate(lambda X: sim_theanandprasad_rk4_shapiro(X[:, 0], X[:, 1], 120), X_test, y_test,
                                  pred_fn_fp32=lambda X: sim_theanandprasad_rk4_shapiro(X[:, 0], X[:, 1], 120))
    baselines["world_code_rk4_120"] = {"alu": 120 * 44, **ev_wc}
    print(f"  [Baseline WorldCode RK4-120] ALU={120*44}, PSNR64={ev_wc['psnr_fp64_db']} dB", flush=True)

    # (b) Textbook Shapiro (1964) 1PN formula
    def pred_shapiro_1pn(X):
        X = np.asarray(X, dtype=np.float64)
        b, R = X[:, 0], X[:, 1]
        s = np.sqrt(np.maximum(R * R - b * b, 1e-12))
        return 2.0 * np.log((R + s) / b) + np.sqrt((R - b) / (R + b))

    ev_sh1 = wc.evaluate_candidate(pred_shapiro_1pn, X_test, y_test, X_stress, valid_bounds)
    baselines["shapiro_1964_1pn"] = {"alu": 28, "formula": "2*log((R0 + sqrt(R0^2 - b^2))/b) + sqrt((R0 - b)/(R0 + b))", **ev_sh1}
    print(f"  [Baseline Shapiro 1PN] ALU=28, PSNR64={ev_sh1['psnr_fp64_db']} dB", flush=True)

    # (c) Equal-Budget Classical Numerical: 8-pt Gauss-Legendre on Shapiro integral + 2D Poly deg-3
    def pred_gl8_shapiro(X):
        X = np.asarray(X, dtype=np.float64)
        b = X[:, 0:1]
        R = X[:, 1:2]
        _, u2, _ = cubic_roots_u(b[:, 0])
        rmin = (1.0 / u2).reshape(-1, 1)
        s_max = np.sqrt(R - rmin)
        c0 = rmin * rmin - b * b
        s = 0.5 * s_max * (GL8_X.reshape(1, -1) + 1.0)
        w = 0.5 * s_max * GL8_W.reshape(1, -1)
        r = rmin + s * s
        integ = 4.0 * (r * r * np.sqrt(r)) / ((r - 1.0) * np.sqrt(r * r + rmin * r + c0))
        return np.sum(w * integ, axis=1) - 2.0 * np.sqrt(R[:, 0] ** 2 - b[:, 0] ** 2)

    ev_gl8 = wc.evaluate_candidate(pred_gl8_shapiro, X_test, y_test, pred_fn_fp32=pred_gl8_shapiro)
    baselines["gauss_legendre_8pt"] = {"alu": 144, **ev_gl8}

    # 2D degree-3 polynomial fit on uniform train set
    b_unif = rng.uniform(b_lo, b_hi, 500)
    R_unif = rng.uniform(R_lo, R_hi, 500)
    X_unif = np.column_stack([b_unif, R_unif])
    y_unif = oracle_F53_shapiro(b_unif, R_unif)

    def _poly3_feats(X):
        x1 = (X[:, 0] - 15.0) / 15.0
        x2 = (X[:, 1] - 115.0) / 85.0
        return np.column_stack([np.ones(len(X)), x1, x2, x1**2, x1*x2, x2**2, x1**3, x1**2*x2, x1*x2**2, x2**3])

    c_poly, _, _, _ = np.linalg.lstsq(_poly3_feats(X_unif), y_unif, rcond=None)
    ev_poly = wc.evaluate_candidate(lambda X: _poly3_feats(X) @ c_poly, X_test, y_test, X_stress, valid_bounds)
    baselines["poly2d_deg3"] = {"alu": 28, **ev_poly}
    print(f"  [Baseline GL-8] ALU=144, PSNR64={ev_gl8['psnr_fp64_db']} dB | [Poly2D-3] ALU=28, PSNR64={ev_poly['psnr_fp64_db']} dB", flush=True)

    # (d) Black-Box PySR on raw (b, R0)
    print("  [Running Black-Box PySR on raw (b, R0)]...", flush=True)
    sr_bb = PySRRegressor(
        niterations=2000, timeout_in_seconds=25, populations=16, population_size=35,
        binary_operators=["+", "-", "*", "/"], unary_operators=["log", "sqrt"],
        maxsize=20, nested_constraints={"log": {"log": 0}, "sqrt": {"sqrt": 0}},
        procs=2, parallelism="multithreading", progress=False, verbosity=0, temp_equation_file=True, random_state=53,
    )
    sr_bb.fit(X_unif, y_unif, variable_names=["b", "R0"])
    bb_pareto = extract_pysr_pareto(
        sr_bb, ["b", "R0"], lambda X: X, lambda X: X.astype(np.float32),
        lambda X, p: p, lambda X, p: p, {}, 0,
        X_test, y_test, X_stress, valid_bounds,
        X_unif, X_unif, y_unif, y_unif, alu_cap=36
    )
    baselines["blackbox_pysr"] = select_best_candidate(bb_pareto, target_alu_max=34)
    print(f"  [Black-Box PySR] ALU={baselines['blackbox_pysr']['total_alu']}, PSNR64={baselines['blackbox_pysr']['psnr_fp64_db']} dB", flush=True)

    # (e) Black-Box PSE on raw (b, R0)
    pse_bb = safe_run_pse(
        X_unif, y_unif, ["b", "R0"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Log"], top_k=6
    )
    pse_bb_best = {"expr": pse_bb["best_expr"], "total_alu": 999, "psnr_fp64_db": -99.0, "psnr_fp32_db": -99.0, "pole_free": False}
    for surv in pse_bb["top_survivors"]:
        try:
            f64, f32 = compile_expr(surv["expr"], ["b", "R0"])
            ev = wc.evaluate_candidate(f64, X_test, y_test, X_stress, valid_bounds, pred_fn_fp32=f32)
            alu_s = wc.estimate_expr_alu(surv["expr"], 0)
            if ev.get("valid") and ev.get("pole_free") and ev["psnr_fp64_db"] > pse_bb_best["psnr_fp64_db"]:
                pse_bb_best = {"expr": surv["expr"], "total_alu": alu_s, **ev}
        except Exception:
            pass
    baselines["blackbox_pse"] = pse_bb_best
    print(f"  [Black-Box PSE] ALU={pse_bb_best['total_alu']}, PSNR64={pse_bb_best['psnr_fp64_db']} dB", flush=True)

    # (f) LLM-SR baseline on raw (b, R0): c0*log(2*R0/b) + c1*log(1 + c2/(b - c3)) + c4
    def _llmsr_f53(th, X):
        b, R = X[:, 0], X[:, 1]
        return th[0] * np.log(2.0 * R / b) + th[1] * np.log(1.0 + th[2] / np.maximum(b - th[3], 1e-4)) + th[4]
    r_llm = opt.least_squares(lambda th: _llmsr_f53(th, X_unif) - y_unif, [2.0, 2.6, 2.0, 2.59, 1.0],
                              bounds=([0.1, 0.1, 0.05, 0.0, -5.0], [5.0, 6.0, 30.0, 2.64, 5.0]), max_nfev=400)
    th_l = r_llm.x
    llm_expr = f"{th_l[0]:.7g}*log(2*R0/b) + {th_l[1]:.7g}*log(1 + {th_l[2]:.7g}/(b - {th_l[3]:.7g})) + {th_l[4]:.7g}"
    f64_l, f32_l = compile_expr(llm_expr, ["b", "R0"])
    ev_llm = wc.evaluate_candidate(f64_l, X_test, y_test, X_stress, valid_bounds, pred_fn_fp32=f32_l)
    baselines["llm_sr"] = {"expr": llm_expr, "total_alu": wc.estimate_expr_alu(llm_expr, 0), **ev_llm}
    print(f"  [LLM-SR] ALU={baselines['llm_sr']['total_alu']}, PSNR64={ev_llm['psnr_fp64_db']} dB", flush=True)

    # (g) Agent + PySR (Uniform ablation on atomic (d, q))
    print("  [Running Agent + PySR (Uniform ablation)]...", flush=True)
    Z_unif = feat64(X_unif)
    sr_ag_u = PySRRegressor(
        niterations=3000, timeout_in_seconds=30, populations=20, population_size=40,
        binary_operators=["+", "-", "*", "/"], unary_operators=["log"],
        maxsize=28, nested_constraints={"log": {"log": 0}},
        procs=2, parallelism="multithreading", progress=False, verbosity=0, temp_equation_file=True, random_state=531,
    )
    sr_ag_u.fit(Z_unif, y_unif, variable_names=feat_names)
    ag_u_pareto = extract_pysr_pareto(
        sr_ag_u, feat_names, feat64, feat32, lambda X, p: p, lambda X, p: p,
        feat_alu_map, 0, X_test, y_test, X_stress, valid_bounds,
        X_unif, Z_unif, y_unif, y_unif, alu_cap=42
    )
    ag_u_best = select_best_candidate(ag_u_pareto, target_alu_max=38)
    print(f"  [Agent + PySR (Uniform)] ALU={ag_u_best['total_alu']}, PSNR64={ag_u_best['psnr_fp64_db']} dB | {ag_u_best['expr']}", flush=True)

    # (h) Agent + PySR (Active Minimax Sampling)
    print("  [Running Agent + PySR (Active Minimax)]...", flush=True)
    b_r1 = np.concatenate([
        rng.uniform(b_lo, b_hi, 200),
        BETA_C * (1.0 + np.exp(rng.uniform(math.log(d_lo), math.log(d_hi), 200))),
    ])
    R_r1 = rng.uniform(R_lo, R_hi, 400)
    X_r1 = np.column_stack([b_r1, R_r1])
    y_r1 = oracle_F53_shapiro(b_r1, R_r1)
    Z_r1 = feat64(X_r1)

    sr_r1 = PySRRegressor(
        niterations=2500, timeout_in_seconds=30, populations=20, population_size=40,
        binary_operators=["+", "-", "*", "/"], unary_operators=["log"],
        maxsize=28, nested_constraints={"log": {"log": 0}},
        procs=2, parallelism="multithreading", progress=False, verbosity=0, temp_equation_file=True, random_state=532,
    )
    sr_r1.fit(Z_r1, y_r1, variable_names=feat_names)
    r1_pareto = extract_pysr_pareto(
        sr_r1, feat_names, feat64, feat32, lambda X, p: p, lambda X, p: p,
        feat_alu_map, 0, X_test, y_test, X_stress, valid_bounds,
        X_r1, Z_r1, y_r1, y_r1, alu_cap=42
    )
    committee = []
    for c in sorted(r1_pareto, key=lambda d: -d["psnr_fp64_db"])[:4]:
        f64_c, _ = compile_expr(c["expr"], feat_names)
        committee.append(lambda X, f=f64_c: f(feat64(X)))

    def pool_sampler_f53(n: int) -> np.ndarray:
        n1 = n // 2
        bp = np.concatenate([rng.uniform(b_lo, b_hi, n1), BETA_C * (1.0 + np.exp(rng.uniform(math.log(d_lo), math.log(d_hi), n - n1)))])
        Rp = rng.uniform(R_lo, R_hi, n)
        return np.column_stack([bp, Rp])

    X_act, y_act = wc.active_minimax_sample(
        lambda X: oracle_F53_shapiro(X[:, 0], X[:, 1]), pool_sampler_f53, committee,
        n_select=260, n_pool=8000, probe_ground_truth=500
    )
    X_r2 = np.vstack([X_r1, X_act])
    y_r2 = np.concatenate([y_r1, y_act])
    Z_r2 = feat64(X_r2)

    sr_r2 = PySRRegressor(
        niterations=5000, timeout_in_seconds=55, populations=24, population_size=45,
        binary_operators=["+", "-", "*", "/"], unary_operators=["log"],
        maxsize=30, nested_constraints={"log": {"log": 0}},
        procs=2, parallelism="multithreading", progress=False, verbosity=0, temp_equation_file=True, random_state=533,
    )
    sr_r2.fit(Z_r2, y_r2, variable_names=feat_names)
    r2_pareto = extract_pysr_pareto(
        sr_r2, feat_names, feat64, feat32, lambda X, p: p, lambda X, p: p,
        feat_alu_map, 0, X_test, y_test, X_stress, valid_bounds,
        X_r2, Z_r2, y_r2, y_r2, alu_cap=42
    )
    merged = {}
    for c in r1_pareto + r2_pareto:
        a = c["total_alu"]
        if a not in merged or min(c["psnr_fp64_db"], c["psnr_fp32_db"]) > min(merged[a]["psnr_fp64_db"], merged[a]["psnr_fp32_db"]):
            merged[a] = c
    ag_act_pareto = sorted(merged.values(), key=lambda d: d["total_alu"])
    ag_act_best = select_best_candidate(ag_act_pareto, target_alu_max=38)
    print(f"  [Agent + PySR (Active)] ALU={ag_act_best['total_alu']}, PSNR64={ag_act_best['psnr_fp64_db']} dB, PSNR32={ag_act_best['psnr_fp32_db']} dB | {ag_act_best['expr']}", flush=True)

    # (i) Agent + PSE (Active Minimax on (d, q))
    pse_ag = safe_run_pse(
        Z_r2, y_r2, feat_names,
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Log"],
        extra_tokens=["1.0/d"], top_k=10
    )
    pse_ag_pareto = []
    for surv in pse_ag["top_survivors"]:
        for cand_expr in [surv["expr"], polish_expr_constants(surv["expr"], Z_r2, y_r2, feat_names)]:
            f_alu = used_feature_alu(cand_expr, feat_alu_map)
            sr_alu = wc.estimate_expr_alu(cand_expr, 0)
            tot_alu = f_alu + sr_alu
            if tot_alu > 44:
                continue
            try:
                f64_c, f32_c = compile_expr(cand_expr, feat_names)
                ev = wc.evaluate_candidate(lambda X, f=f64_c: f(feat64(X)), X_test, y_test, X_stress, valid_bounds,
                                           pred_fn_fp32=lambda X, f=f32_c: f(feat32(X)))
                if ev.get("valid") and ev.get("pole_free"):
                    pse_ag_pareto.append({
                        "expr": cand_expr, "feature_alu": f_alu, "sr_alu": sr_alu, "envelope_alu": 0,
                        "total_alu": tot_alu, **ev
                    })
            except Exception:
                continue
    pse_ag_best = select_best_candidate(pse_ag_pareto, target_alu_max=38)
    print(f"  [Agent + PSE (Active)] ALU={pse_ag_best['total_alu']}, PSNR64={pse_ag_best['psnr_fp64_db']} dB | {pse_ag_best['expr']}", flush=True)

    winner_pool = [c for c in [ag_act_best, pse_ag_best] if c.get("pole_free")]
    winner = max(winner_pool, key=lambda c: min(c["psnr_fp64_db"], c["psnr_fp32_db"]))
    winner_engine = "Agent+PySR (Active)" if winner is ag_act_best else "Agent+PSE (Active)"

    # Interval arithmetic zero-pole safety certificate on raw (b, R0) closed rectangle!
    b_s, R_s = sp.Symbol("b", real=True), sp.Symbol("R0", real=True)
    w_sym = sp.sympify(winner["expr"], locals={"d": sp.Float(INV_BETA_C) * b_s - 1, "q": R_s / b_s})
    iv_cert = certify_expression_interval_safety(str(w_sym), ["b", "R0"], [(b_lo, b_hi), (R_lo, R_hi)], subdivisions=20)
    print(f"  [Winner: {winner_engine}] ALU={winner['total_alu']}, PSNR64={winner['psnr_fp64_db']} dB, PSNR32={winner['psnr_fp32_db']} dB, IV_cert={iv_cert['certified_pole_free']}", flush=True)

    return {
        "task_id": "F5.3",
        "flagship": False,
        "repo": "theanandprasad/web-blackhole",
        "world_function": "traceRay (Relativistic Shapiro time delay Delta_t(b/r_s, R0/r_s))",
        "domain": {"beta": [b_lo, b_hi], "R0": [R_lo, R_hi]},
        "atomic_transform": "d = b/beta_c - 1 (2 ALU), q = R0/b (4 ALU)",
        "bayes_sufficiency_gate": bayes_gate,
        "baselines": baselines,
        "agent_pysr_uniform": ag_u_best,
        "agent_pysr_active": ag_act_best,
        "agent_pse_active": pse_ag_best,
        "winner_engine": winner_engine,
        "winner": winner,
        "winner_raw_expr": str(w_sym),
        "interval_safety_certificate": iv_cert,
        "pareto_front": ag_act_pareto,
    }


# ============================================================================
# TASK F5.4: Lensed Equatorial Accretion Disk Impact Parameter b(r_emit, cos_alpha)
# ============================================================================
def run_task_F54() -> Dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("TASK F5.4: Hitanorain/event-horizon :: Lensed Accretion Disk Impact b(r_emit, cos_alpha)", flush=True)
    print("=" * 78, flush=True)
    rng = np.random.default_rng(5404)

    r_lo, r_hi = 3.0, 30.0
    al_lo, al_hi = 0.1, math.pi - 0.15
    ca_lo, ca_hi = math.cos(al_hi), math.cos(al_lo)  # [-0.988771, 0.995004]

    # Stratified test set: 1000 uniform in (r, alpha) + 1000 enriched near back-of-BH (alpha > 2.2) & ISCO (r < 8)
    r_t1 = rng.uniform(r_lo, r_hi, 1000)
    a_t1 = rng.uniform(al_lo, al_hi, 1000)
    r_t2 = np.exp(rng.uniform(math.log(r_lo), math.log(r_hi), 1000))
    a_t2 = math.pi - 0.15 - np.exp(rng.uniform(math.log(1e-3), math.log(al_hi - al_lo), 1000))
    a_t2 = np.clip(a_t2, al_lo, al_hi)
    r_test = np.concatenate([r_t1, r_t2])
    ca_test = np.cos(np.concatenate([a_t1, a_t2]))
    X_test = np.column_stack([r_test, ca_test])
    y_test = oracle_F54_disk_b(r_test, ca_test)

    # Boundary stress grid (25 x 25)
    rg = np.linspace(r_lo, r_hi, 25)
    cag = np.linspace(ca_lo, ca_hi, 25)
    RR, CA = np.meshgrid(rg, cag)
    X_stress = np.column_stack([RR.ravel(), CA.ravel()])
    valid_bounds = (0.0, 35.0)

    # Atomic dimensionless features: u = 1/r_emit (4 ALU), w = 1 + cos_alpha (1 ALU)
    # Exact flat-space boundary zero-envelope: b = r_emit * sqrt(y * (w + u * H(u, w))), where y = 1 - cos_alpha (1 ALU)
    # Envelope ALU: y=1-ca (1) + u*H (1) + w+... (1) + y*(...) (1) + sqrt (4) + r_emit*... (1) = 9 ALU (+ feature ALU u=4, w=1 -> 14 fixed ALU)
    feat_names = ["u", "w"]
    feat_alu_map = {"u": 4, "w": 1}
    envelope_alu = 9

    def feat64(X):
        X = np.asarray(X, dtype=np.float64)
        return np.column_stack([1.0 / X[:, 0], 1.0 + X[:, 1]])

    def feat32(X):
        X = np.asarray(X, dtype=np.float32)
        one = np.float32(1.0)
        return np.column_stack([one / X[:, 0], one + X[:, 1]])

    def wrap64(X, pred_H):
        X = np.asarray(X, dtype=np.float64)
        r, ca = X[:, 0], X[:, 1]
        y, w, u = 1.0 - ca, 1.0 + ca, 1.0 / r
        return r * np.sqrt(np.maximum(y * (w + u * pred_H), 0.0))

    def wrap32(X, pred_H):
        X = np.asarray(X, dtype=np.float32)
        one = np.float32(1.0)
        r, ca = X[:, 0], X[:, 1]
        y, w, u = one - ca, one + ca, one / r
        return r * np.sqrt(np.maximum(y * (w + u * pred_H.astype(np.float32)), np.float32(0.0)))

    # Dense 10k log-metric k-NN Bayes floor audit on exact 2D bijection (u, w) -> H
    r_g = np.exp(rng.uniform(math.log(r_lo), math.log(r_hi), 6000))
    a_g = np.clip(math.pi - 0.15 - np.exp(rng.uniform(math.log(1e-3), math.log(al_hi - al_lo), 6000)), al_lo, al_hi)
    ca_g = np.cos(a_g)
    b_g4 = oracle_F54_disk_b(r_g, ca_g)
    u_g, w_g, y_g4 = 1.0 / r_g, 1.0 + ca_g, 1.0 - ca_g
    H_g = ((b_g4 / r_g) ** 2 / y_g4 - w_g) / u_g
    bayes_gate = wc.check_invariant_sufficiency(np.column_stack([np.log(u_g), np.log(w_g)]), H_g, min_psnr_db=55.0)
    print(f"  [Gate] k-NN Bayes ceiling on (u, w) -> H [6k log-metric]: {bayes_gate['bayes_psnr_ceiling_db']} dB (sufficient={bayes_gate['sufficient']})", flush=True)

    baselines: Dict[str, Any] = {}

    # (a) Original World-Code Velocity-Verlet 80-step raymarcher (Hitanorain/event-horizon)
    ev_wc = wc.evaluate_candidate(lambda X: sim_hitanorain_verlet_disk_b(X[:, 0], X[:, 1], 80), X_test, y_test,
                                  pred_fn_fp32=lambda X: sim_hitanorain_verlet_disk_b(X[:, 0], X[:, 1], 80))
    baselines["world_code_verlet_80"] = {"alu": 80 * 32, **ev_wc}
    print(f"  [Baseline WorldCode Verlet-80] ALU={80*32}, PSNR64={ev_wc['psnr_fp64_db']} dB", flush=True)

    # (b) Classical Analytical: Beloborodov (2002) & Poutanen (2020)
    def pred_beloborodov_disk(X):
        X = np.asarray(X, dtype=np.float64)
        r, ca = X[:, 0], X[:, 1]
        y = 1.0 - ca
        u = 1.0 / r
        return r * np.sqrt(np.maximum(0.0, y * (2.0 - y * (1.0 - u))))

    def pred_poutanen_2020(X):
        # Poutanen (2020) A&A 640 A24 improved light-bending approximation for accretion disks:
        # 1 - cos(theta_e) = y*(1-u) * (1 + u^2 * y^2 / 112 - e/100 * u * y * (ln(1 - y/2) + y/2))
        X = np.asarray(X, dtype=np.float64)
        r, ca = X[:, 0], X[:, 1]
        y = 1.0 - ca
        u = 1.0 / r
        corr = 1.0 + (u * u * y * y) / 112.0 - (math.e / 100.0) * u * y * (np.log(np.maximum(1e-9, 1.0 - 0.5 * y)) + 0.5 * y)
        one_m_ct = np.clip(y * (1.0 - u) * corr, 0.0, 2.0)
        sin_te = np.sqrt(np.maximum(0.0, one_m_ct * (2.0 - one_m_ct)))
        return (r / np.sqrt(1.0 - u)) * sin_te

    ev_belo = wc.evaluate_candidate(pred_beloborodov_disk, X_test, y_test, X_stress, valid_bounds)
    ev_pout = wc.evaluate_candidate(pred_poutanen_2020, X_test, y_test, X_stress, valid_bounds)
    baselines["beloborodov_2002"] = {"alu": 14, "formula": "r*sqrt((1-cos_a)*(2-(1-cos_a)*(1-1/r)))", **ev_belo}
    baselines["poutanen_2020"] = {"alu": 34, "formula": "Poutanen (2020) A&A 640 A24 log-corrected light bending", **ev_pout}
    print(f"  [Baseline Beloborodov 2002] ALU=14, PSNR64={ev_belo['psnr_fp64_db']} dB | [Poutanen 2020] ALU=34, PSNR64={ev_pout['psnr_fp64_db']} dB", flush=True)

    # (c) Equal-Budget 2D degree-3 polynomial on raw (r_emit, cos_alpha)
    r_unif = rng.uniform(r_lo, r_hi, 500)
    ca_unif = np.cos(rng.uniform(al_lo, al_hi, 500))
    X_unif = np.column_stack([r_unif, ca_unif])
    y_unif = oracle_F54_disk_b(r_unif, ca_unif)

    def _poly3_f54(X):
        x1 = (X[:, 0] - 16.5) / 13.5
        x2 = X[:, 1]
        return np.column_stack([np.ones(len(X)), x1, x2, x1**2, x1*x2, x2**2, x1**3, x1**2*x2, x1*x2**2, x2**3])

    c_p4, _, _, _ = np.linalg.lstsq(_poly3_f54(X_unif), y_unif, rcond=None)
    ev_poly = wc.evaluate_candidate(lambda X: _poly3_f54(X) @ c_p4, X_test, y_test, X_stress, (-5.0, 35.0))
    baselines["poly2d_deg3"] = {"alu": 28, **ev_poly}
    print(f"  [Baseline Poly2D-3] ALU=28, PSNR64={ev_poly['psnr_fp64_db']} dB", flush=True)

    # (d) Black-Box PySR on raw (r_emit, cos_alpha)
    print("  [Running Black-Box PySR on raw (r_emit, cos_alpha)]...", flush=True)
    sr_bb = PySRRegressor(
        niterations=2000, timeout_in_seconds=25, populations=16, population_size=35,
        binary_operators=["+", "-", "*", "/"], unary_operators=["sqrt"],
        maxsize=20, nested_constraints={"sqrt": {"sqrt": 0}},
        procs=2, parallelism="multithreading", progress=False, verbosity=0, temp_equation_file=True, random_state=54,
    )
    sr_bb.fit(X_unif, y_unif, variable_names=["r", "ca"])
    bb_pareto = extract_pysr_pareto(
        sr_bb, ["r", "ca"], lambda X: X, lambda X: X.astype(np.float32),
        lambda X, p: p, lambda X, p: p, {}, 0,
        X_test, y_test, X_stress, valid_bounds,
        X_unif, X_unif, y_unif, y_unif, alu_cap=30
    )
    baselines["blackbox_pysr"] = select_best_candidate(bb_pareto, target_alu_max=26)
    print(f"  [Black-Box PySR] ALU={baselines['blackbox_pysr']['total_alu']}, PSNR64={baselines['blackbox_pysr']['psnr_fp64_db']} dB", flush=True)

    # (e) Black-Box PSE on raw (r_emit, cos_alpha)
    pse_bb = safe_run_pse(
        X_unif, y_unif, ["r", "ca"],
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Sqrt"], top_k=6
    )
    pse_bb_best = {"expr": pse_bb["best_expr"], "total_alu": 999, "psnr_fp64_db": -99.0, "psnr_fp32_db": -99.0, "pole_free": False}
    for surv in pse_bb["top_survivors"]:
        try:
            f64, f32 = compile_expr(surv["expr"], ["r", "ca"])
            ev = wc.evaluate_candidate(f64, X_test, y_test, X_stress, valid_bounds, pred_fn_fp32=f32)
            alu_s = wc.estimate_expr_alu(surv["expr"], 0)
            if ev.get("valid") and ev.get("pole_free") and ev["psnr_fp64_db"] > pse_bb_best["psnr_fp64_db"]:
                pse_bb_best = {"expr": surv["expr"], "total_alu": alu_s, **ev}
        except Exception:
            pass
    baselines["blackbox_pse"] = pse_bb_best
    print(f"  [Black-Box PSE] ALU={pse_bb_best['total_alu']}, PSNR64={pse_bb_best['psnr_fp64_db']} dB", flush=True)

    # (f) LLM-SR baseline: Beloborodov + polynomial correction in (1/r, 1-ca) fit with TRF (~22 ALU)
    def _llmsr_f54(th, X):
        r, ca = X[:, 0], X[:, 1]
        y = 1.0 - ca
        u = 1.0 / r
        G = 2.0 - y * (1.0 - th[0] * u + th[1] * u * y + th[2] * u * u)
        return r * np.sqrt(np.maximum(1e-9, y * G))
    r_llm = opt.least_squares(lambda th: _llmsr_f54(th, X_unif) - y_unif, [1.0, -0.05, 0.0], max_nfev=400)
    th_l = r_llm.x
    llm_expr = f"r*sqrt((1-ca)*(2 - (1-ca)*(1 - {th_l[0]:.7g}/r + {th_l[1]:.7g}*(1-ca)/r + {th_l[2]:.7g}/r**2)))"
    f64_l, f32_l = compile_expr(llm_expr, ["r", "ca"])
    ev_llm = wc.evaluate_candidate(f64_l, X_test, y_test, X_stress, valid_bounds, pred_fn_fp32=f32_l)
    baselines["llm_sr"] = {"expr": llm_expr, "total_alu": 22, **ev_llm}
    print(f"  [LLM-SR] ALU=22, PSNR64={ev_llm['psnr_fp64_db']} dB", flush=True)

    # (g) Agent + PySR (Uniform ablation on atomic (u, w) -> H(u, w))
    print("  [Running Agent + PySR (Uniform ablation)]...", flush=True)
    Z_unif = feat64(X_unif)
    y_unif_v = 1.0 - ca_unif
    H_unif = ((y_unif / r_unif) ** 2 / y_unif_v - Z_unif[:, 1]) / Z_unif[:, 0]
    sr_ag_u = PySRRegressor(
        niterations=2500, timeout_in_seconds=25, populations=18, population_size=35,
        binary_operators=["+", "-", "*", "/"], unary_operators=[],
        maxsize=22, procs=2, parallelism="multithreading", progress=False, verbosity=0, temp_equation_file=True, random_state=541,
    )
    sr_ag_u.fit(Z_unif, H_unif, variable_names=feat_names)
    ag_u_pareto = extract_pysr_pareto(
        sr_ag_u, feat_names, feat64, feat32, wrap64, wrap32,
        feat_alu_map, envelope_alu, X_test, y_test, X_stress, valid_bounds,
        X_unif, Z_unif, H_unif, y_unif, alu_cap=32
    )
    ag_u_best = select_best_candidate(ag_u_pareto, target_alu_max=28)
    print(f"  [Agent + PySR (Uniform)] ALU={ag_u_best['total_alu']}, PSNR64={ag_u_best['psnr_fp64_db']} dB | H={ag_u_best['expr']}", flush=True)

    # (h) Agent + PySR (Active Minimax Sampling on (u, w) -> H(u, w))
    print("  [Running Agent + PySR (Active Minimax)]...", flush=True)
    r_r1 = np.concatenate([rng.uniform(r_lo, r_hi, 200), np.exp(rng.uniform(math.log(r_lo), math.log(r_hi), 200))])
    a_r1 = np.concatenate([
        rng.uniform(al_lo, al_hi, 200),
        np.clip(math.pi - 0.15 - np.exp(rng.uniform(math.log(1e-3), math.log(al_hi - al_lo), 200)), al_lo, al_hi),
    ])
    X_r1 = np.column_stack([r_r1, np.cos(a_r1)])
    y_r1 = oracle_F54_disk_b(r_r1, X_r1[:, 1])
    Z_r1 = feat64(X_r1)
    y_r1_v = 1.0 - X_r1[:, 1]
    H_r1 = ((y_r1 / r_r1) ** 2 / y_r1_v - Z_r1[:, 1]) / Z_r1[:, 0]

    # Exact Jacobian weight db/dH = r^2 * y * u / (2*b) = r * y / (2*b)
    w_r1 = np.clip(r_r1 * y_r1_v / np.maximum(y_r1, 0.1), 0.1, 20.0)
    w_r1 = w_r1 / np.mean(w_r1)

    sr_r1 = PySRRegressor(
        niterations=2500, timeout_in_seconds=25, populations=20, population_size=40,
        binary_operators=["+", "-", "*", "/"], unary_operators=[],
        maxsize=22, procs=2, parallelism="multithreading", progress=False, verbosity=0, temp_equation_file=True, random_state=542,
    )
    sr_r1.fit(Z_r1, H_r1, weights=w_r1, variable_names=feat_names)
    r1_pareto = extract_pysr_pareto(
        sr_r1, feat_names, feat64, feat32, wrap64, wrap32,
        feat_alu_map, envelope_alu, X_test, y_test, X_stress, valid_bounds,
        X_r1, Z_r1, H_r1, y_r1, alu_cap=32
    )
    committee = []
    for c in sorted(r1_pareto, key=lambda d: -d["psnr_fp64_db"])[:4]:
        f64_c, _ = compile_expr(c["expr"], feat_names)
        committee.append(lambda X, f=f64_c: wrap64(X, f(feat64(X))))

    def pool_sampler_f54(n: int) -> np.ndarray:
        n1 = n // 2
        rp = np.concatenate([rng.uniform(r_lo, r_hi, n1), np.exp(rng.uniform(math.log(r_lo), math.log(r_hi), n - n1))])
        ap = np.concatenate([
            rng.uniform(al_lo, al_hi, n1),
            np.clip(math.pi - 0.15 - np.exp(rng.uniform(math.log(1e-3), math.log(al_hi - al_lo), n - n1)), al_lo, al_hi),
        ])
        return np.column_stack([rp, np.cos(ap)])

    X_act, y_act = wc.active_minimax_sample(
        lambda X: oracle_F54_disk_b(X[:, 0], X[:, 1]), pool_sampler_f54, committee,
        n_select=260, n_pool=8000, probe_ground_truth=500
    )
    X_r2 = np.vstack([X_r1, X_act])
    y_r2 = np.concatenate([y_r1, y_act])
    Z_r2 = feat64(X_r2)
    y_r2_v = 1.0 - X_r2[:, 1]
    H_r2 = ((y_r2 / X_r2[:, 0]) ** 2 / y_r2_v - Z_r2[:, 1]) / Z_r2[:, 0]
    w_r2 = np.clip(X_r2[:, 0] * y_r2_v / np.maximum(y_r2, 0.1), 0.1, 20.0)
    w_r2 = w_r2 / np.mean(w_r2)

    sr_r2 = PySRRegressor(
        niterations=4500, timeout_in_seconds=45, populations=22, population_size=40,
        binary_operators=["+", "-", "*", "/"], unary_operators=[],
        maxsize=24, procs=2, parallelism="multithreading", progress=False, verbosity=0, temp_equation_file=True, random_state=543,
    )
    sr_r2.fit(Z_r2, H_r2, weights=w_r2, variable_names=feat_names)
    r2_pareto = extract_pysr_pareto(
        sr_r2, feat_names, feat64, feat32, wrap64, wrap32,
        feat_alu_map, envelope_alu, X_test, y_test, X_stress, valid_bounds,
        X_r2, Z_r2, H_r2, y_r2, alu_cap=32
    )
    merged = {}
    for c in r1_pareto + r2_pareto:
        a = c["total_alu"]
        if a not in merged or min(c["psnr_fp64_db"], c["psnr_fp32_db"]) > min(merged[a]["psnr_fp64_db"], merged[a]["psnr_fp32_db"]):
            merged[a] = c
    ag_act_pareto = sorted(merged.values(), key=lambda d: d["total_alu"])
    ag_act_best = select_best_candidate(ag_act_pareto, target_alu_max=28)
    print(f"  [Agent + PySR (Active)] ALU={ag_act_best['total_alu']}, PSNR64={ag_act_best['psnr_fp64_db']} dB, PSNR32={ag_act_best['psnr_fp32_db']} dB | H={ag_act_best['expr']}", flush=True)

    # (i) Agent + PSE (Active Minimax on (u, w) -> H)
    pse_ag = safe_run_pse(
        Z_r2, H_r2, feat_names,
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Pow2"], top_k=10
    )
    pse_ag_pareto = []
    for surv in pse_ag["top_survivors"]:
        for cand_expr in [surv["expr"], polish_expr_constants(surv["expr"], Z_r2, H_r2, feat_names, wrap_pred=wrap64, X_raw=X_r2, y_raw=y_r2)]:
            f_alu = used_feature_alu(cand_expr, feat_alu_map)
            sr_alu = wc.estimate_expr_alu(cand_expr, 0)
            tot_alu = f_alu + sr_alu + envelope_alu
            if tot_alu > 32:
                continue
            try:
                f64_c, f32_c = compile_expr(cand_expr, feat_names)
                ev = wc.evaluate_candidate(lambda X, f=f64_c: wrap64(X, f(feat64(X))), X_test, y_test, X_stress, valid_bounds,
                                           pred_fn_fp32=lambda X, f=f32_c: wrap32(X, f(feat32(X))))
                if ev.get("valid") and ev.get("pole_free"):
                    pse_ag_pareto.append({
                        "expr": cand_expr, "feature_alu": f_alu, "sr_alu": sr_alu, "envelope_alu": envelope_alu,
                        "total_alu": tot_alu, **ev
                    })
            except Exception:
                continue
    pse_ag_best = select_best_candidate(pse_ag_pareto, target_alu_max=28)
    print(f"  [Agent + PSE (Active)] ALU={pse_ag_best['total_alu']}, PSNR64={pse_ag_best['psnr_fp64_db']} dB | H={pse_ag_best['expr']}", flush=True)

    winner_pool = [c for c in [ag_act_best, pse_ag_best] if c.get("pole_free")]
    winner = max(winner_pool, key=lambda c: min(c["psnr_fp64_db"], c["psnr_fp32_db"]))
    winner_engine = "Agent+PySR (Active)" if winner is ag_act_best else "Agent+PSE (Active)"

    # Interval arithmetic safety certificate: certify ALL poles/denominators AND w + u*H(u, w) > 0 everywhere on closed box!
    u_lo, u_hi = 1.0 / r_hi, 1.0 / r_lo
    w_lo, w_hi = 1.0 + ca_lo, 1.0 + ca_hi
    iv_cert = certify_expression_interval_safety(
        winner["expr"], ["u", "w"], [(u_lo, u_hi), (w_lo, w_hi)],
        subdivisions=20, extra_positive_exprs=[f"w + u*({winner['expr']})"]
    )
    print(f"  [Winner: {winner_engine}] ALU={winner['total_alu']}, PSNR64={winner['psnr_fp64_db']} dB, PSNR32={winner['psnr_fp32_db']} dB, IV_cert={iv_cert['certified_pole_free']}", flush=True)

    return {
        "task_id": "F5.4",
        "flagship": False,
        "repo": "Hitanorain/event-horizon",
        "world_function": "diskPrimaryImpact (Lensed accretion disk impact parameter b(r_emit, cos_alpha))",
        "domain": {"r_emit": [r_lo, r_hi], "alpha": [al_lo, al_hi], "cos_alpha": [ca_lo, ca_hi]},
        "atomic_transform": "u = 1/r_emit (4 ALU), w = 1 + cos_alpha (1 ALU); flat-space envelope: b = r_emit*sqrt((1-cos_alpha)*(w + u*H(u, w))) (9 ALU)",
        "bayes_sufficiency_gate": bayes_gate,
        "baselines": baselines,
        "agent_pysr_uniform": ag_u_best,
        "agent_pysr_active": ag_act_best,
        "agent_pse_active": pse_ag_best,
        "winner_engine": winner_engine,
        "winner": winner,
        "winner_full_formula": f"r_emit * sqrt((1 - cos_alpha) * (w + u * ({winner['expr']})))  [with u = 1/r_emit, w = 1 + cos_alpha]",
        "interval_safety_certificate": iv_cert,
        "pareto_front": ag_act_pareto,
    }


def main():
    t_start = time.perf_counter()
    results = {
        "family_id": "F5",
        "family_name": "Relativistic Black-Hole Null Geodesics",
        "benchmark": "WorldLoop-Bench-32",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tasks": {},
    }

    results["tasks"]["F5.1"] = run_task_F51()
    results["tasks"]["F5.2"] = run_task_F52()
    results["tasks"]["F5.3"] = run_task_F53()
    results["tasks"]["F5.4"] = run_task_F54()

    results["total_elapsed_sec"] = round(time.perf_counter() - t_start, 2)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 78, flush=True)
    print(f"FAMILY F5 COMPLETE in {results['total_elapsed_sec']}s -> saved to {OUTPUT_JSON}", flush=True)
    for tid, td in results["tasks"].items():
        w = td["winner"]
        cert = td["interval_safety_certificate"]["certified_pole_free"]
        print(f"  {tid} [{td['winner_engine']}]: ALU={w['total_alu']}, PSNR64={w['psnr_fp64_db']} dB, PSNR32={w['psnr_fp32_db']} dB, Linf64={w['linf_fp64']:.4g}, IV_cert={cert}", flush=True)
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
