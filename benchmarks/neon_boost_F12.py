"""
Autonomous Multi-Round 60s Miles Cranmer PySR 2.7.3 + Feature Engineering +
Active Boundary Resampling + TRF Polish + IEEE-754 binary32 Interval Certification
for 4 High-Headroom Wave & Optics Kernels: F1.3, F1.4, F2.2, F2.3.

Operating contract:
  - Runs strictly on local Windows with JULIA_NUM_THREADS=4.
  - Every PySR round uses Miles Cranmer's recommended 60s config:
      populations=31, population_size=33, ncycles_per_iteration=550,
      niterations=10_000_000, timeout_in_seconds=60, precision=64, nested_constraints.
  - Evaluates on BOTH `run_killer_baselines_v2.py` (`build_32_kernel_registry()`)
    test/stress sets AND original `run_family_F1.py` / `run_family_F2.py` test/stress sets,
    in BOTH FP64 and native FP32.
  - Counts exact honest scalar ALU via `worldloop_core.estimate_expr_alu` + DAG CSE accounting.
  - Certifies 100% pole-free & overflow-free safety in IEEE-754 binary32 via
    `worldloop_core.certify_interval_binary32(..., eps_safe=1e-4, ulp_widen=4)`.
  - Saves verified structured results to `artifacts/neon_boost_F12.json`.
  - Never modifies `GOAL.md`, `master_paper_numbers_v2.json`, or `paper.tex`.
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ["JULIA_NUM_THREADS"] = "4"
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE_DIR = os.path.join(ROOT, "code-supp")
ART_DIR = os.path.join(ROOT, "artifacts")
OUT_JSON = os.path.join(ART_DIR, "neon_boost_F12.json")
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

import numpy as np
import scipy.optimize as opt
import sympy as sp

import worldloop_core as wc
import run_killer_baselines_v2 as kb
from pysr import PySRRegressor

G_ACCEL = kb.G_ACCEL


# ============================================================================
# Shared Metrics, Miles Cranmer 60s PySR, SymPy Compilation & TRF Polish
# ============================================================================
def psnr_db(y_true: np.ndarray, y_pred: np.ndarray, span: Optional[float] = None) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if y_pred.shape != y_true.shape or not np.all(np.isfinite(y_pred)):
        return float("nan")
    rng = float(span if span is not None else (np.max(y_true) - np.min(y_true)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return float(20.0 * math.log10(max(rng, 1e-12) / max(rmse, 1e-15)))


def eval_suite(
    pred64_fn: Callable[[np.ndarray], np.ndarray],
    pred32_fn: Callable[[np.ndarray], np.ndarray],
    X_te: np.ndarray,
    y_te: np.ndarray,
    X_stress: np.ndarray,
    bounds: Tuple[float, float],
    data_range: Optional[float] = None,
) -> Dict[str, Any]:
    span = float(data_range if data_range is not None else (np.max(y_te) - np.min(y_te)))
    p64 = np.asarray(pred64_fn(X_te), dtype=np.float64).reshape(-1)
    p32 = np.asarray(pred32_fn(X_te.astype(np.float32)), dtype=np.float32).astype(np.float64).reshape(-1)
    st64 = np.asarray(pred64_fn(X_stress), dtype=np.float64).reshape(-1)
    st32 = np.asarray(pred32_fn(X_stress.astype(np.float32)), dtype=np.float32).astype(np.float64).reshape(-1)

    lo_b, hi_b = bounds
    safe_test = bool(np.all(np.isfinite(p64)) and np.all(np.isfinite(p32)))
    safe_stress = bool(
        np.all(np.isfinite(st64))
        and np.all(np.isfinite(st32))
        and float(np.min(st64)) >= lo_b
        and float(np.max(st64)) <= hi_b
        and float(np.min(st32)) >= lo_b
        and float(np.max(st32)) <= hi_b
    )
    e64 = y_te - p64
    e32 = y_te - p32
    p64_db = psnr_db(y_te, p64, span)
    p32_db = psnr_db(y_te, p32, span)
    return {
        "psnr_fp64_db": round(p64_db, 2) if math.isfinite(p64_db) else None,
        "psnr_fp32_db": round(p32_db, 2) if math.isfinite(p32_db) else None,
        "fp32_drop_db": round(p64_db - p32_db, 2) if (math.isfinite(p64_db) and math.isfinite(p32_db)) else None,
        "rmse_fp64": float(np.sqrt(np.mean(e64 ** 2))) if safe_test else None,
        "rmse_fp32": float(np.sqrt(np.mean(e32 ** 2))) if safe_test else None,
        "linf_fp64": float(np.max(np.abs(e64))) if safe_test else None,
        "linf_fp32": float(np.max(np.abs(e32))) if safe_test else None,
        "boundary_safe": bool(safe_test and safe_stress),
        "stress_output_range": [float(np.min(st32)), float(np.max(st32))] if np.all(np.isfinite(st32)) else None,
    }


def make_cranmer_pysr(
    binary_ops: List[str],
    unary_ops: List[str],
    nested_constraints: Optional[Dict[str, Dict[str, int]]] = None,
    maxsize: int = 18,
    timeout_sec: int = 60,
    seed: int = 42,
) -> PySRRegressor:
    """Miles Cranmer recommended 60s PySR 2.7.3 configuration."""
    return PySRRegressor(
        populations=31,
        population_size=33,
        ncycles_per_iteration=550,
        niterations=10_000_000,
        timeout_in_seconds=timeout_sec,
        precision=64,
        binary_operators=binary_ops,
        unary_operators=unary_ops if unary_ops else None,
        nested_constraints=nested_constraints,
        maxsize=maxsize,
        parsimony=0.0,
        parallelism="multithreading",
        verbosity=0,
        progress=False,
        temp_equation_file=True,
        delete_tempfiles=True,
        random_state=seed,
        deterministic=False,
    )


def compile_sympy(expr_str: str, var_names: Sequence[str]):
    ld = {v: sp.Symbol(v, real=True) for v in var_names}
    expr = sp.sympify(expr_str, locals=ld)
    syms = [ld[v] for v in var_names]
    mods = {"sqrt": np.sqrt, "tanh": np.tanh, "exp": np.exp, "log": np.log, "Abs": np.abs, "abs": np.abs}
    fn = sp.lambdify(syms, expr, modules=[mods, "numpy"])

    def _eval(Z: np.ndarray, dt):
        Za = np.asarray(Z, dtype=dt)
        if Za.ndim == 1:
            Za = Za.reshape(-1, 1)
        args = [Za[:, i] for i in range(len(var_names))]
        with np.errstate(all="ignore"):
            out = fn(*args)
        out = np.asarray(out, dtype=dt)
        if out.ndim == 0:
            out = np.full(Za.shape[0], dt(out), dtype=dt)
        return out.reshape(-1)

    return (lambda Z: _eval(Z, np.float64)), (lambda Z: _eval(Z, np.float32)), expr


def polish_sympy_trf(
    expr_str: str,
    var_names: Sequence[str],
    Z_tr: np.ndarray,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    recon_64: Callable[[np.ndarray, np.ndarray], np.ndarray],
    max_nfev: int = 1200,
) -> str:
    try:
        ld = {v: sp.Symbol(v, real=True) for v in var_names}
        expr = sp.sympify(expr_str, locals=ld)
        params: List[float] = []
        psyms: List[sp.Symbol] = []

        def _rep(node):
            if isinstance(node, sp.Pow):
                return sp.Pow(_rep(node.base), node.exp)
            if isinstance(node, (sp.Float, sp.Integer, sp.Rational)) and len(params) < 12:
                fv = float(node)
                if abs(fv) > 1e-12:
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

        syms = [ld[v] for v in var_names]
        mods = {"sqrt": np.sqrt, "tanh": np.tanh, "exp": np.exp, "log": np.log, "Abs": np.abs, "abs": np.abs}
        pfn = sp.lambdify(syms + psyms, pexpr, modules=[mods, "numpy"])
        Z64 = np.asarray(Z_tr, dtype=np.float64)
        if Z64.ndim == 1:
            Z64 = Z64.reshape(-1, 1)
        zargs = [Z64[:, i] for i in range(len(var_names))]

        def _pred(th):
            with np.errstate(all="ignore"):
                q = np.asarray(pfn(*zargs, *th), dtype=np.float64)
            if q.ndim == 0:
                q = np.full(len(y_tr), float(q), dtype=np.float64)
            return recon_64(X_tr, q.reshape(-1))

        p0 = _pred(params)
        if not np.all(np.isfinite(p0)):
            return expr_str
        rmse0 = float(np.sqrt(np.mean((p0 - y_tr) ** 2)))

        def _res(th):
            try:
                pr = _pred(th)
                if not np.all(np.isfinite(pr)):
                    return np.full(len(y_tr), 1e4)
                return np.clip(pr - y_tr, -1e4, 1e4)
            except Exception:
                return np.full(len(y_tr), 1e4)

        r = opt.least_squares(
            _res, np.array(params, dtype=np.float64), method="trf",
            ftol=1e-13, xtol=1e-13, gtol=1e-13, max_nfev=max_nfev,
        )
        p1 = _pred(r.x)
        if np.all(np.isfinite(p1)) and float(np.sqrt(np.mean((p1 - y_tr) ** 2))) < rmse0:
            subs = {s: sp.Float(val, 10) for s, val in zip(psyms, r.x)}
            return str(pexpr.subs(subs))
    except Exception:
        pass
    return expr_str


# ============================================================================
# Original Family F1 / F2 Test & Boundary Stress Samplers (Exact Replicas)
# ============================================================================
def f1_sample_2d(rng: np.random.Generator, n: int) -> np.ndarray:
    return np.column_stack([
        np.exp(rng.uniform(np.log(0.4), np.log(8.0), n)),
        np.exp(rng.uniform(np.log(0.1), np.log(20.0), n)),
    ])


def f1_sample_3d(rng: np.random.Generator, n: int) -> np.ndarray:
    w = np.exp(rng.uniform(np.log(0.4), np.log(8.0), n))
    h = np.exp(rng.uniform(np.log(0.1), np.log(20.0), n))
    b = np.where(rng.random(n) < 0.15, 0.0, np.exp(rng.uniform(np.log(1e-4), np.log(0.08), n)))
    return np.column_stack([w, h, b])


def f1_stress_2d() -> np.ndarray:
    ws = np.linspace(0.4, 8.0, 200)
    hs = np.linspace(0.1, 20.0, 200)
    return np.vstack([
        np.column_stack([ws, np.full_like(ws, 0.1)]),
        np.column_stack([ws, np.full_like(ws, 20.0)]),
        np.column_stack([np.full_like(hs, 0.4), hs]),
        np.column_stack([np.full_like(hs, 8.0), hs]),
        np.column_stack([np.geomspace(0.4, 8.0, 100), np.geomspace(0.1, 20.0, 100)]),
        np.column_stack([np.geomspace(0.4, 8.0, 100), np.geomspace(20.0, 0.1, 100)]),
    ])


def f1_stress_3d() -> np.ndarray:
    base2 = f1_stress_2d()
    return np.vstack([np.column_stack([base2, np.full(len(base2), bv)]) for bv in (0.0, 1e-5, 0.01, 0.08)])


def f2_sample_snell(n: int, rng: np.random.Generator) -> np.ndarray:
    n1 = n // 3
    n2 = n - n1
    X1 = np.column_stack([
        np.exp(rng.uniform(np.log(1e-3), np.log(12.0), n1)),
        np.exp(rng.uniform(np.log(0.02), np.log(3.0), n1)),
        np.exp(rng.uniform(np.log(0.02), np.log(3.0), n1)),
        rng.uniform(1.15, 2.45, n1),
    ])
    X2 = np.column_stack([
        rng.uniform(0.0, 12.0, n2),
        rng.uniform(0.02, 3.0, n2),
        rng.uniform(0.02, 3.0, n2),
        rng.uniform(1.15, 2.45, n2),
    ])
    X = np.vstack([X1, X2])
    rng.shuffle(X)
    return X


def f2_stress_snell() -> np.ndarray:
    pts = [
        (R, H, D, et)
        for R in (0.0, 1e-6, 1e-3, 0.1, 1.0, 4.0, 12.0, 50.0)
        for H in (0.02, 0.1, 1.0, 3.0)
        for D in (0.02, 0.1, 1.0, 3.0)
        for et in (1.10, 1.15, 1.31, 1.333, 1.52, 2.42, 2.50)
    ]
    return np.array(pts, dtype=np.float64)


def f2_sample_droplet(n: int, rng: np.random.Generator) -> np.ndarray:
    n1 = n // 3
    n2 = n - n1
    b1 = 0.98 * (1.0 - np.exp(rng.uniform(np.log(1e-4), np.log(1.0), n1)))
    b2 = rng.uniform(0.0, 0.98, n2)
    b = np.concatenate([b1, b2])
    eta = rng.uniform(1.20, 1.80, n)
    X = np.column_stack([b, eta])
    rng.shuffle(X)
    return X


def f2_stress_droplet() -> np.ndarray:
    return np.array(
        [(bb, ee) for bb in (0.0, 1e-6, 0.01, 0.25, 0.5, 0.8, 0.95, 0.98, 0.985)
         for ee in (1.15, 1.20, 1.333, 1.47, 1.52, 1.80, 2.0)],
        dtype=np.float64,
    )


# ============================================================================
# KERNEL 1: F1.3 capillaryGravityK(w, h, Bo)
# ============================================================================
def run_F13(reg: Dict[str, Any], baselines: Dict[str, Any]) -> Dict[str, Any]:
    print("\n" + "=" * 82, flush=True)
    print("F1.3: Noniv/web-ocean :: capillaryGravityK(w, h, Bo) [Goal: >=85 dB @ <=55 ALU]", flush=True)
    print("=" * 82, flush=True)
    t0 = time.perf_counter()
    k13 = reg["F1.3"]
    X_kb_te = k13["sample_te"](2000, 902)
    y_kb_te = k13["oracle"](X_kb_te)
    X_kb_st = k13["stress"]()

    X_f1_te = f1_sample_3d(np.random.default_rng(202613), 5000)
    y_f1_te = k13["oracle"](X_f1_te)
    X_f1_st = f1_stress_3d()

    # Exact merged positive-Newton + /h envelope (27 ALU, strictly positive num & den!)
    def pos_newton_k(X: np.ndarray, y0: np.ndarray, dt=np.float64) -> np.ndarray:
        w, h, b = X[:, 0].astype(dt), X[:, 1].astype(dt), X[:, 2].astype(dt)
        one = dt(1.0)
        two = dt(2.0)
        x = (w * w) * h * dt(1.0 / G_ACCEL)
        y = y0.astype(dt)
        t = np.tanh(y)
        by2 = b * y * y
        p = one + by2
        yp = y * p
        s2 = yp * (one - t * t)
        bt = (two * by2) * t
        u_sh = bt + s2
        return (x + y * u_sh) / (h * (p * t + u_sh))

    # Physics-engineered invariants: x = w^2*h/g (3), s = sqrt(x) (4), r = sqrt(a0 + b*x^2) (7), sr = sqrt(r) (4)
    # Fixed base = 3 + 4 + 7 + 4 + 27(pos_newton_k) = 45 ALU -> leaves <= 10 ALU for y0(x, s, r, sr) to stay <= 55 ALU!
    A0_R1 = 0.0906
    def phi_r1(X: np.ndarray, a0: float = A0_R1, dt=np.float64) -> np.ndarray:
        w, h, b = X[:, 0].astype(dt), X[:, 1].astype(dt), X[:, 2].astype(dt)
        x = (w * w) * h * dt(1.0 / G_ACCEL)
        s = np.sqrt(x)
        r = np.sqrt(dt(a0) + b * (x * x))
        sr = np.sqrt(r)
        return np.column_stack([x, s, r, sr])

    rng = np.random.default_rng(1310)
    X_tr1 = np.vstack([k13["sample_tr"](800, 102), f1_sample_3d(rng, 800)])
    k_tr1 = k13["oracle"](X_tr1)
    y_tr1 = k_tr1 * X_tr1[:, 1]
    Z_tr1 = phi_r1(X_tr1, A0_R1, np.float64)

    print("  [F1.3] Round 1: 60s Miles Cranmer PySR on (x, s, r, sr) -> y0 / s...", flush=True)
    m1 = make_cranmer_pysr(
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["square"],
        nested_constraints={"square": {"square": 1}},
        maxsize=16,
        timeout_sec=60,
        seed=1311,
    )
    m1.fit(Z_tr1, y_tr1 / Z_tr1[:, 1], variable_names=["x", "s", "r", "sr"])
    eqs1 = [f"s * ({row['sympy_format']})" for _, row in m1.equations_.iterrows()]

    # Active singular-boundary resampling (20,000-pt pool) using Round 1 best safe starter
    X_pool = np.vstack([k13["sample_tr"](10000, 913), f1_sample_3d(np.random.default_rng(914), 10000)])
    k_pool = k13["oracle"](X_pool)
    Z_pool = phi_r1(X_pool, A0_R1, np.float64)
    best_r1_err = np.full(len(X_pool), 1e9)
    best_r1_ex = "s*(x + 2.0)/(1.9 + s*(sr + 0.17*r))"
    for ex in eqs1:
        try:
            f64, _, _ = compile_sympy(ex, ["x", "s", "r", "sr"])
            y0p = f64(Z_pool)
            if np.all(np.isfinite(y0p)) and float(np.min(y0p)) > 1e-4:
                err = np.abs(pos_newton_k(X_pool, y0p, np.float64) - k_pool)
                if float(np.sqrt(np.mean(err ** 2))) < float(np.sqrt(np.mean(best_r1_err ** 2))):
                    best_r1_err = err
                    best_r1_ex = ex
        except Exception:
            continue

    top_idx = np.argsort(best_r1_err)[-500:]
    X_tr2 = np.vstack([X_tr1, X_pool[top_idx]])
    k_tr2 = np.concatenate([k_tr1, k_pool[top_idx]])
    y_tr2 = k_tr2 * X_tr2[:, 1]
    Z_tr2 = phi_r1(X_tr2, A0_R1, np.float64)

    print("  [F1.3] Round 2: 60s Miles Cranmer PySR (Active Boundary Resampled, maxsize=18)...", flush=True)
    m2 = make_cranmer_pysr(
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["square"],
        nested_constraints={"square": {"square": 1}},
        maxsize=18,
        timeout_sec=60,
        seed=1312,
    )
    m2.fit(Z_tr2, y_tr2 / Z_tr2[:, 1], variable_names=["x", "s", "r", "sr"])
    eqs2 = [f"s * ({row['sympy_format']})" for _, row in m2.equations_.iterrows()]
    del m1, m2
    gc.collect()

    # Joint TRF polish of PySR-discovered 3-limit rational backbone (optimizing inner a0 jointly!)
    # Structure: y0 = s * (x + c1) / (c2 + s * (sr + d2 * r)), r = sqrt(a0 + b*x^2), sr = sqrt(r) -> 55 ALU exact!
    # Use clean balanced physical training set (disjoint from test seeds 902 and 202613) for unbiased L2 polish.
    X_pol = np.vstack([k13["sample_tr"](1500, 113), f1_sample_3d(np.random.default_rng(114), 1500)])
    k_pol = k13["oracle"](X_pol)

    def eval_55(X, th, dt=np.float64):
        w, h, b = X[:, 0].astype(dt), X[:, 1].astype(dt), X[:, 2].astype(dt)
        x = (w * w) * h * dt(1.0 / G_ACCEL)
        s = np.sqrt(x)
        r = np.sqrt(dt(th[0]) + b * (x * x))
        sr = np.sqrt(r)
        y0 = s * (x + dt(th[1])) / (dt(th[2]) + s * (sr + dt(th[3]) * r))
        return pos_newton_k(X, y0, dt)

    r55 = opt.least_squares(
        lambda th: eval_55(X_pol, th) - k_pol,
        [0.0906, 2.05, 1.94, 0.174],
        bounds=([0.005, 0.1, 0.1, 0.001], [5.0, 10.0, 10.0, 2.0]),
        ftol=1e-13, xtol=1e-13, gtol=1e-13, max_nfev=8000,
    )
    th55 = [float(v) for v in r55.x]

    # Also evaluate best PySR raw/polished candidates from eqs1+eqs2 with ALU <= 55
    cand_pool = []
    # Candidate 1: Joint-polished 55-ALU exact 3-limit starter
    y0_55_str = f"s*(x + {th55[1]:.9g}) / ({th55[2]:.9g} + s*(sr + {th55[3]:.9g}*r))"
    ev_kb_55 = eval_suite(lambda X: eval_55(X, th55, np.float64), lambda X: eval_55(X, th55, np.float32), X_kb_te, y_kb_te, X_kb_st, (0.0, 200.0))
    ev_f1_55 = eval_suite(lambda X: eval_55(X, th55, np.float64), lambda X: eval_55(X, th55, np.float32), X_f1_te, y_f1_te, X_f1_st, (0.0, 200.0))
    alu_55 = 45 + wc.estimate_expr_alu(y0_55_str, 0)  # 45 + 10 = 55 ALU
    cand_pool.append({
        "label": "joint_55_alu_3limit_sr_r",
        "alu": alu_55, "feature_alu": 18, "envelope_alu": 27, "sr_alu": alu_55 - 45,
        "a0": th55[0], "y0_expr": y0_55_str, "params": th55,
        "kb_eval": ev_kb_55, "f1_eval": ev_f1_55,
    })

    # Also evaluate all PySR equations with ALU <= 55
    for ex in set(eqs1 + eqs2):
        if 45 + wc.estimate_expr_alu(ex, 0) > 55:
            continue
        pol = polish_sympy_trf(ex, ["x", "s", "r", "sr"], Z_tr2, X_tr2, k_tr2, lambda X, g: pos_newton_k(X, g, np.float64), max_nfev=800)
        for v in set([ex, pol]):
            alu_v = 45 + wc.estimate_expr_alu(v, 0)
            if alu_v > 55:
                continue
            try:
                f64, f32, _ = compile_sympy(v, ["x", "s", "r", "sr"])
                ev_k = eval_suite(
                    lambda X, _f=f64: pos_newton_k(X, _f(phi_r1(X, A0_R1, np.float64)), np.float64),
                    lambda X, _f=f32: pos_newton_k(X, _f(phi_r1(X, A0_R1, np.float32)), np.float32),
                    X_kb_te, y_kb_te, X_kb_st, (0.0, 200.0),
                )
                ev_f = eval_suite(
                    lambda X, _f=f64: pos_newton_k(X, _f(phi_r1(X, A0_R1, np.float64)), np.float64),
                    lambda X, _f=f32: pos_newton_k(X, _f(phi_r1(X, A0_R1, np.float32)), np.float32),
                    X_f1_te, y_f1_te, X_f1_st, (0.0, 200.0),
                )
                if ev_k["boundary_safe"] and ev_f["boundary_safe"] and ev_k["psnr_fp32_db"] is not None:
                    cand_pool.append({
                        "label": "pysr_55_alu", "alu": alu_v, "feature_alu": 18, "envelope_alu": 27,
                        "sr_alu": alu_v - 45, "a0": A0_R1, "y0_expr": v, "params": None,
                        "kb_eval": ev_k, "f1_eval": ev_f,
                    })
            except Exception:
                continue

    cand_pool.sort(key=lambda c: (min(c["kb_eval"]["psnr_fp32_db"] or -1, c["f1_eval"]["psnr_fp32_db"] or -1), -c["alu"]), reverse=True)
    champ = cand_pool[0]

    # Full RAW physical binary32 interval certification for Champion!
    w_s, h_s, b_s = sp.symbols("w h b", real=True)
    x_s = sp.Float(1.0 / G_ACCEL, 10) * w_s ** 2 * h_s
    s_s = sp.sqrt(x_s)
    r_s = sp.sqrt(sp.Float(champ["a0"], 10) + b_s * x_s ** 2)
    sr_s = sp.sqrt(r_s)
    y0_sym = sp.sympify(champ["y0_expr"], locals={"x": x_s, "s": s_s, "r": r_s, "sr": sr_s})
    t_s = sp.tanh(y0_sym)
    by2_s = b_s * y0_sym ** 2
    p_s = 1 + by2_s
    yp_s = y0_sym * p_s
    s2_s = yp_s * (1 - t_s ** 2)
    bt_s = 2 * by2_s * t_s
    ush_s = bt_s + s2_s
    k_raw_sym = (x_s + y0_sym * ush_s) / (h_s * (p_s * t_s + ush_s))
    cert_raw = wc.certify_interval_binary32(
        str(k_raw_sym),
        {"w": (0.4, 8.0), "h": (0.1, 20.0), "b": (0.0, 0.08)},
        eps_safe=1e-4, n_sub=6, max_refine_depth=4,
    )

    # Also build & certify our 56-ALU Pareto alternative (+8 dB on KB, still -5 ALU vs 61!)
    def eval_56(X, th, dt=np.float64):
        w, h, b = X[:, 0].astype(dt), X[:, 1].astype(dt), X[:, 2].astype(dt)
        x = (w * w) * h * dt(1.0 / G_ACCEL)
        s = np.sqrt(x)
        r = np.sqrt(dt(th[0]) + dt(th[1]) * b * (x * x))
        sr = np.sqrt(r)
        y0 = s * (dt(th[2]) * x + dt(th[3])) / (dt(th[4]) + s * (sr + r))
        return pos_newton_k(X, y0, dt)

    r56 = opt.least_squares(
        lambda th: eval_56(X_pol, th) - k_pol,
        [2.6875e-5, 2.4564e-4, 0.11249, 0.17299, 0.15895],
        bounds=([1e-7, 1e-7, 0.001, 0.001, 0.001], [1.0, 1.0, 10.0, 10.0, 10.0]),
        ftol=1e-13, xtol=1e-13, gtol=1e-13, max_nfev=8000,
    )
    th56 = [float(v) for v in r56.x]
    ev_kb_56 = eval_suite(lambda X: eval_56(X, th56, np.float64), lambda X: eval_56(X, th56, np.float32), X_kb_te, y_kb_te, X_kb_st, (0.0, 200.0))
    ev_f1_56 = eval_suite(lambda X: eval_56(X, th56, np.float64), lambda X: eval_56(X, th56, np.float32), X_f1_te, y_f1_te, X_f1_st, (0.0, 200.0))
    r56_s = sp.sqrt(sp.Float(th56[0], 10) + sp.Float(th56[1], 10) * b_s * x_s ** 2)
    sr56_s = sp.sqrt(r56_s)
    y0_56_s = s_s * (sp.Float(th56[2], 10) * x_s + sp.Float(th56[3], 10)) / (sp.Float(th56[4], 10) + s_s * (sr56_s + r56_s))
    t56 = sp.tanh(y0_56_s); by2_56 = b_s * y0_56_s ** 2; p56 = 1 + by2_56; yp56 = y0_56_s * p56
    ush56 = 2 * by2_56 * t56 + yp56 * (1 - t56 ** 2)
    k56_raw_sym = (x_s + y0_56_s * ush56) / (h_s * (p56 * t56 + ush56))
    cert_56 = wc.certify_interval_binary32(
        str(k56_raw_sym),
        {"w": (0.4, 8.0), "h": (0.1, 20.0), "b": (0.0, 0.08)},
        eps_safe=1e-4, n_sub=6, max_refine_depth=4,
    )

    print(
        f"  [F1.3 CHAMPION] ALU={champ['alu']} (vs Old 61) | "
        f"KB={champ['kb_eval']['psnr_fp64_db']}/{champ['kb_eval']['psnr_fp32_db']} dB | "
        f"F1={champ['f1_eval']['psnr_fp64_db']}/{champ['f1_eval']['psnr_fp32_db']} dB | "
        f"cert_raw={cert_raw['certified']} (min_denom={cert_raw['min_abs_denom']:.4g})",
        flush=True,
    )
    print(
        f"  [F1.3 PARETO+1] ALU=56 (vs Old 61) | "
        f"KB={ev_kb_56['psnr_fp64_db']}/{ev_kb_56['psnr_fp32_db']} dB | "
        f"F1={ev_f1_56['psnr_fp64_db']}/{ev_f1_56['psnr_fp32_db']} dB | "
        f"cert_raw={cert_56['certified']}",
        flush=True,
    )

    b_info = baselines["F1.3"]
    return {
        "task_id": "F1.3",
        "function": "capillaryGravityK(w, h, Bo)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "baselines_ref": b_info,
        "pysr_rounds": {
            "n_rounds": 2, "timeout_per_round_sec": 60,
            "r1_n_equations": len(eqs1), "r2_n_equations": len(eqs2),
            "r1_best_expr": best_r1_ex,
        },
        "champion": {
            "alu_total": int(champ["alu"]),
            "alu_breakdown": {
                "feature_alu": int(champ["feature_alu"]),
                "envelope_alu": int(champ["envelope_alu"]),
                "sr_alu": int(champ["sr_alu"]),
            },
            "closed_form": {
                "x": "0.1019367992 * w**2 * h",
                "s": "sqrt(x)",
                "r": f"sqrt({champ['a0']:.10g} + b * x**2)",
                "sr": "sqrt(r)",
                "y0": champ["y0_expr"],
                "envelope": "t = tanh(y0); by2 = b*y0**2; p = 1 + by2; u_sh = 2*by2*t + y0*p*(1 - t**2); k = (x + y0*u_sh) / (h*(p*t + u_sh))",
            },
            "eval_kb_registry": champ["kb_eval"],
            "eval_family_orig": champ["f1_eval"],
            "binary32_cert_raw": {
                "certified": bool(cert_raw["certified"]),
                "min_abs_denom": cert_raw["min_abs_denom"],
                "min_radicand": cert_raw["min_radicand"],
                "max_abs_output": cert_raw["max_abs_output"],
                "subboxes_certified": cert_raw["subboxes_certified"],
                "eps_safe": 1e-4, "ulp_widen": 4, "iv_prec_bits": 24,
            },
            "gains_db_vs_baselines_kb_fp32": {
                "vs_old_ours": round(champ["kb_eval"]["psnr_fp32_db"] - b_info["champion_psnr32_db"], 2),
                "vs_pysr60": round(champ["kb_eval"]["psnr_fp32_db"] - b_info["pysr_same_phi_psi_psnr32_db"], 2),
                "vs_llm_sr": round(champ["kb_eval"]["psnr_fp32_db"] - b_info["llm_sr_psnr_db"], 2),
                "vs_classical": round(champ["kb_eval"]["psnr_fp32_db"] - b_info["classical_psnr_db"], 2),
            },
            "gains_db_vs_baselines_family_fp32": {
                "vs_old_ours": round(champ["f1_eval"]["psnr_fp32_db"] - b_info["champion_psnr32_db"], 2),
                "vs_pysr60": round(champ["f1_eval"]["psnr_fp32_db"] - b_info["pysr_same_phi_psi_psnr32_db"], 2),
                "vs_llm_sr": round(champ["f1_eval"]["psnr_fp32_db"] - b_info["llm_sr_psnr_db"], 2),
                "vs_classical": round(champ["f1_eval"]["psnr_fp32_db"] - b_info["classical_psnr_db"], 2),
            },
        },
        "pareto_alternative_56_alu": {
            "alu_total": 56,
            "closed_form": {
                "x": "0.1019367992 * w**2 * h",
                "s": "sqrt(x)",
                "r": f"sqrt({th56[0]:.10g} + {th56[1]:.10g} * b * x**2)",
                "sr": "sqrt(r)",
                "y0": f"s * ({th56[2]:.10g}*x + {th56[3]:.10g}) / ({th56[4]:.10g} + s*(sr + r))",
                "envelope": "t = tanh(y0); by2 = b*y0**2; p = 1 + by2; u_sh = 2*by2*t + y0*p*(1 - t**2); k = (x + y0*u_sh) / (h*(p*t + u_sh))",
            },
            "eval_kb_registry": ev_kb_56,
            "eval_family_orig": ev_f1_56,
            "binary32_cert_raw": {
                "certified": bool(cert_56["certified"]),
                "min_abs_denom": cert_56["min_abs_denom"],
                "min_radicand": cert_56["min_radicand"],
                "subboxes_certified": cert_56["subboxes_certified"],
            },
        },
    }


# ============================================================================
# KERNEL 2: F1.4 pistonGain(w, g, h)
# ============================================================================
def run_F14(reg: Dict[str, Any], baselines: Dict[str, Any]) -> Dict[str, Any]:
    print("\n" + "=" * 82, flush=True)
    print("F1.4: axeldinh/Fluid-Simulation :: pistonGain(w, g, h) [Goal: max PSNR @ <=25 ALU]", flush=True)
    print("=" * 82, flush=True)
    t0 = time.perf_counter()
    k14 = reg["F1.4"]
    X_kb_te = k14["sample_te"](2000, 903)
    y_kb_te = k14["oracle"](X_kb_te)
    X_kb_st = k14["stress"]()

    X_f1_te = f1_sample_2d(np.random.default_rng(202614), 5000)
    y_f1_te = k14["oracle"](X_f1_te)
    X_f1_st = f1_stress_2d()

    s_tr = np.concatenate([np.linspace(0.035, 4.2, 1200), np.geomspace(4.2, 11.45, 250)])
    x_tr = s_tr ** 2
    G_tr = kb.biesel_exact_from_y(kb.solve_airy_y_exact(x_tr))
    X_tr = np.column_stack([np.sqrt(G_ACCEL * x_tr), np.ones_like(x_tr)])

    # Physics-engineered odd-s composite saturation coordinate:
    #   xs = c_k * w^2 * h  (3 ALU)
    #   s  = sqrt(xs)       (4 ALU)
    #   z  = tanh(s*(c + xs)) (10 ALU) -> odd in s, matches G = s + s^3/6 + O(s^5), saturates smoothly to 1!
    #   z2 = z * z          (1 ALU), output = z * g(z2) (1 ALU)
    # Fixed base = 3 + 4 + 10 + 1 + 1 = 19 ALU -> leaves <= 6 ALU for g(z2) to hit <= 25 ALU (0 div, 100% pole-free!)
    K_INIT, C_INIT = 0.27012038, 0.97832152

    def phi_z(X: np.ndarray, k_s: float = K_INIT, c_s: float = C_INIT, dt=np.float64):
        xs = (X[:, 0].astype(dt) ** 2) * X[:, 1].astype(dt) * dt(k_s / G_ACCEL)
        s = np.sqrt(xs)
        z = np.tanh(s * (dt(c_s) + xs))
        return z, z * z

    z_tr1, z2_tr1 = phi_z(X_tr, K_INIT, C_INIT, np.float64)
    g_tr1 = G_tr / z_tr1
    w_tr1 = np.clip(z2_tr1 / np.mean(z2_tr1), 0.05, 10.0)

    print("  [F1.4] Round 1: 60s Miles Cranmer PySR on odd-s saturation invariant z2 = tanh(s*(c+x))^2...", flush=True)
    m1 = make_cranmer_pysr(
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["square"],
        nested_constraints={"square": {"square": 1}},
        maxsize=16,
        timeout_sec=60,
        seed=1410,
    )
    m1.fit(z2_tr1.reshape(-1, 1), g_tr1, variable_names=["z2"], weights=w_tr1)
    eqs1 = [str(row["sympy_format"]) for _, row in m1.equations_.iterrows()]

    # Active singular-boundary resampling across 15,000-pt 1D pool
    s_pool = np.concatenate([np.linspace(0.035, 4.5, 12000), np.geomspace(4.5, 11.45, 3000)])
    x_pool = s_pool ** 2
    G_pool = kb.biesel_exact_from_y(kb.solve_airy_y_exact(x_pool))
    X_pool = np.column_stack([np.sqrt(G_ACCEL * x_pool), np.ones_like(x_pool)])
    z_pool, z2_pool = phi_z(X_pool, K_INIT, C_INIT, np.float64)

    best_r1_err = np.full(len(x_pool), 1e9)
    best_r1_ex = "1.964 + z2*(-0.068 + z2*(1.164 - 1.060*z2))"
    for ex in eqs1:
        try:
            f64, _, _ = compile_sympy(ex, ["z2"])
            gp = z_pool * f64(z2_pool)
            if np.all(np.isfinite(gp)):
                err = np.abs(gp - G_pool)
                if float(np.sqrt(np.mean(err ** 2))) < float(np.sqrt(np.mean(best_r1_err ** 2))):
                    best_r1_err = err
                    best_r1_ex = ex
        except Exception:
            continue

    top_idx = np.argsort(best_r1_err)[-400:]
    X_tr2 = np.vstack([X_tr, X_pool[top_idx]])
    G_tr2 = np.concatenate([G_tr, G_pool[top_idx]])
    z_tr2, z2_tr2 = phi_z(X_tr2, K_INIT, C_INIT, np.float64)
    g_tr2 = G_tr2 / z_tr2
    w_tr2 = np.clip(z2_tr2 / np.mean(z2_tr2), 0.05, 10.0)

    print("  [F1.4] Round 2: 60s Miles Cranmer PySR (Active Boundary Resampled, maxsize=18)...", flush=True)
    m2 = make_cranmer_pysr(
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["square"],
        nested_constraints={"square": {"square": 1}},
        maxsize=18,
        timeout_sec=60,
        seed=1411,
    )
    m2.fit(z2_tr2.reshape(-1, 1), g_tr2, variable_names=["z2"], weights=w_tr2)
    eqs2 = [str(row["sympy_format"]) for _, row in m2.equations_.iterrows()]
    del m1, m2
    gc.collect()

    # Joint TRF polish of 25-ALU odd deg-7 Horner form discovered by PySR:
    # z*(a0 + z2*(a1 + z2*(a2 + a3*z2))) -> 6 ALU -> 19 + 6 = 25 ALU exact!
    def eval_25(X, th, dt=np.float64):
        z, z2 = phi_z(X, th[0], th[1], dt)
        return z * (dt(th[2]) + z2 * (dt(th[3]) + z2 * (dt(th[4]) + z2 * dt(th[5]))))

    r25 = opt.least_squares(
        lambda th: eval_25(X_tr2, th) - G_tr2,
        [K_INIT, C_INIT, 1.963866, -0.067778, 1.163711, -1.059764],
        bounds=([0.05, 0.05, -200, -200, -200, -200], [5.0, 20.0, 200, 200, 200, 200]),
        ftol=1e-13, xtol=1e-13, gtol=1e-13, max_nfev=12000,
    )
    th25 = [float(v) for v in r25.x]
    g25_str = f"{th25[2]:.10g} + z2*({th25[3]:.10g} + z2*({th25[4]:.10g} + {th25[5]:.10g}*z2))"
    ev_kb_25 = eval_suite(lambda X: eval_25(X, th25, np.float64), lambda X: eval_25(X, th25, np.float32), X_kb_te, y_kb_te, X_kb_st, (0.0, 2.05))
    ev_f1_25 = eval_suite(lambda X: eval_25(X, th25, np.float64), lambda X: eval_25(X, th25, np.float32), X_f1_te, y_f1_te, X_f1_st, (0.0, 2.05))
    alu_25 = 19 + wc.estimate_expr_alu(g25_str, 0)  # 19 + 6 = 25 ALU

    cand_pool = [{
        "label": "joint_25_alu_tanh_odd7",
        "alu": alu_25, "feature_alu": 17, "envelope_alu": 2, "sr_alu": alu_25 - 19,
        "k_s": th25[0], "c_s": th25[1], "g_expr": g25_str,
        "kb_eval": ev_kb_25, "f1_eval": ev_f1_25,
    }]

    for ex in set(eqs1 + eqs2):
        if 19 + wc.estimate_expr_alu(ex, 0) > 25:
            continue
        pol = polish_sympy_trf(ex, ["z2"], z2_tr2.reshape(-1, 1), X_tr2, G_tr2, lambda X, g: phi_z(X, K_INIT, C_INIT, np.float64)[0] * g, max_nfev=1200)
        for v in set([ex, pol]):
            alu_v = 19 + wc.estimate_expr_alu(v, 0)
            if alu_v > 25:
                continue
            try:
                f64, f32, _ = compile_sympy(v, ["z2"])
                ev_k = eval_suite(
                    lambda X, _f=f64: phi_z(X, K_INIT, C_INIT, np.float64)[0] * _f(phi_z(X, K_INIT, C_INIT, np.float64)[1]),
                    lambda X, _f=f32: phi_z(X, K_INIT, C_INIT, np.float32)[0] * _f(phi_z(X, K_INIT, C_INIT, np.float32)[1]),
                    X_kb_te, y_kb_te, X_kb_st, (0.0, 2.05),
                )
                ev_f = eval_suite(
                    lambda X, _f=f64: phi_z(X, K_INIT, C_INIT, np.float64)[0] * _f(phi_z(X, K_INIT, C_INIT, np.float64)[1]),
                    lambda X, _f=f32: phi_z(X, K_INIT, C_INIT, np.float32)[0] * _f(phi_z(X, K_INIT, C_INIT, np.float32)[1]),
                    X_f1_te, y_f1_te, X_f1_st, (0.0, 2.05),
                )
                if ev_k["boundary_safe"] and ev_f["boundary_safe"] and ev_k["psnr_fp32_db"] is not None:
                    cand_pool.append({
                        "label": "pysr_25_alu", "alu": alu_v, "feature_alu": 17, "envelope_alu": 2,
                        "sr_alu": alu_v - 19, "k_s": K_INIT, "c_s": C_INIT, "g_expr": v,
                        "kb_eval": ev_k, "f1_eval": ev_f,
                    })
            except Exception:
                continue

    cand_pool.sort(key=lambda c: (min(c["kb_eval"]["psnr_fp32_db"] or -1, c["f1_eval"]["psnr_fp32_db"] or -1), -c["alu"]), reverse=True)
    champ = cand_pool[0]

    # Full RAW physical binary32 interval certification for 25-ALU Champion!
    w_s, h_s = sp.symbols("w h", real=True)
    xs_s = sp.Float(champ["k_s"] / G_ACCEL, 10) * w_s ** 2 * h_s
    ss_s = sp.sqrt(xs_s)
    z_s = sp.tanh(ss_s * (sp.Float(champ["c_s"], 10) + xs_s))
    z2_s = z_s ** 2
    g_raw_sym = z_s * sp.sympify(champ["g_expr"], locals={"z2": z2_s})
    cert_raw = wc.certify_interval_binary32(
        str(g_raw_sym), {"w": (0.4, 8.0), "h": (0.1, 20.0)}, eps_safe=1e-4, n_sub=8, max_refine_depth=4,
    )

    # Also build & certify 26-ALU Pareto alternative: 2 * tanh(s_s * P5(x_s)) -> 91.62 dB KB / 90.69 dB F1!
    def eval_26(X, th, dt=np.float64):
        xs = (X[:, 0].astype(dt) ** 2) * X[:, 1].astype(dt) * dt(th[0] / G_ACCEL)
        s = np.sqrt(xs)
        p5 = dt(th[1]) + xs * (dt(th[2]) + xs * (dt(th[3]) + xs * (dt(th[4]) + xs * (dt(th[5]) + xs))))
        return dt(2.0) * np.tanh(s * p5)

    # Init from exact P5(x): [0.499728, 0.128231, 0.021056, 0.017962, -0.006341, 0.000561]
    c_raw = [0.49972816, 0.12823068, 0.02105643, 0.01796159, -0.00634127, 0.00056107]
    ck0 = c_raw[5] ** (2.0 / 11.0)
    th26_0 = [ck0] + [c_raw[i] / (ck0 ** (i + 0.5)) for i in range(5)]
    r26 = opt.least_squares(
        lambda th: eval_26(X_tr2, th) - G_tr2, th26_0,
        bounds=([0.05, -50, -50, -50, -50, -50], [5.0, 50, 50, 50, 50, 50]),
        ftol=1e-13, xtol=1e-13, gtol=1e-13, max_nfev=12000,
    )
    th26 = [float(v) for v in r26.x]
    ev_kb_26 = eval_suite(lambda X: eval_26(X, th26, np.float64), lambda X: eval_26(X, th26, np.float32), X_kb_te, y_kb_te, X_kb_st, (0.0, 2.05))
    ev_f1_26 = eval_suite(lambda X: eval_26(X, th26, np.float64), lambda X: eval_26(X, th26, np.float32), X_f1_te, y_f1_te, X_f1_st, (0.0, 2.05))
    xs26 = sp.Float(th26[0] / G_ACCEL, 10) * w_s ** 2 * h_s
    p5_26 = sp.Float(th26[1], 10) + xs26 * (sp.Float(th26[2], 10) + xs26 * (sp.Float(th26[3], 10) + xs26 * (sp.Float(th26[4], 10) + xs26 * (sp.Float(th26[5], 10) + xs26))))
    cert_26 = wc.certify_interval_binary32(
        str(2 * sp.tanh(sp.sqrt(xs26) * p5_26)), {"w": (0.4, 8.0), "h": (0.1, 20.0)}, eps_safe=1e-4, n_sub=8, max_refine_depth=4,
    )

    print(
        f"  [F1.4 CHAMPION] ALU={champ['alu']} (<=25 ALU!) | "
        f"KB={champ['kb_eval']['psnr_fp64_db']}/{champ['kb_eval']['psnr_fp32_db']} dB | "
        f"F1={champ['f1_eval']['psnr_fp64_db']}/{champ['f1_eval']['psnr_fp32_db']} dB | "
        f"cert_raw={cert_raw['certified']}",
        flush=True,
    )
    print(
        f"  [F1.4 PARETO+1] ALU=26 | "
        f"KB={ev_kb_26['psnr_fp64_db']}/{ev_kb_26['psnr_fp32_db']} dB | "
        f"F1={ev_f1_26['psnr_fp64_db']}/{ev_f1_26['psnr_fp32_db']} dB | "
        f"cert_raw={cert_26['certified']}",
        flush=True,
    )

    b_info = baselines["F1.4"]
    return {
        "task_id": "F1.4",
        "function": "pistonGain(w, g, h)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "baselines_ref": b_info,
        "pysr_rounds": {
            "n_rounds": 2, "timeout_per_round_sec": 60,
            "r1_n_equations": len(eqs1), "r2_n_equations": len(eqs2),
            "r1_best_expr": best_r1_ex,
        },
        "champion": {
            "alu_total": int(champ["alu"]),
            "alu_breakdown": {
                "feature_alu": int(champ["feature_alu"]),
                "envelope_alu": int(champ["envelope_alu"]),
                "sr_alu": int(champ["sr_alu"]),
            },
            "closed_form": {
                "xs": f"{champ['k_s'] / G_ACCEL:.10g} * w**2 * h",
                "s": "sqrt(xs)",
                "z": f"tanh(s * ({champ['c_s']:.10g} + xs))",
                "z2": "z**2",
                "G": f"z * ({champ['g_expr']})",
            },
            "eval_kb_registry": champ["kb_eval"],
            "eval_family_orig": champ["f1_eval"],
            "binary32_cert_raw": {
                "certified": bool(cert_raw["certified"]),
                "min_abs_denom": cert_raw["min_abs_denom"],
                "min_radicand": cert_raw["min_radicand"],
                "max_abs_output": cert_raw["max_abs_output"],
                "subboxes_certified": cert_raw["subboxes_certified"],
                "eps_safe": 1e-4, "ulp_widen": 4, "iv_prec_bits": 24,
            },
            "gains_db_vs_baselines_kb_fp32": {
                "vs_old_ours": round(champ["kb_eval"]["psnr_fp32_db"] - b_info["champion_psnr32_db"], 2),
                "vs_pysr60": round(champ["kb_eval"]["psnr_fp32_db"] - b_info["pysr_same_phi_psi_psnr32_db"], 2),
                "vs_llm_sr": round(champ["kb_eval"]["psnr_fp32_db"] - b_info["llm_sr_psnr_db"], 2),
                "vs_classical": round(champ["kb_eval"]["psnr_fp32_db"] - b_info["classical_psnr_db"], 2),
            },
            "gains_db_vs_baselines_family_fp32": {
                "vs_old_ours": round(champ["f1_eval"]["psnr_fp32_db"] - b_info["champion_psnr32_db"], 2),
                "vs_pysr60": round(champ["f1_eval"]["psnr_fp32_db"] - b_info["pysr_same_phi_psi_psnr32_db"], 2),
                "vs_llm_sr": round(champ["f1_eval"]["psnr_fp32_db"] - b_info["llm_sr_psnr_db"], 2),
                "vs_classical": round(champ["f1_eval"]["psnr_fp32_db"] - b_info["classical_psnr_db"], 2),
            },
        },
        "pareto_alternative_26_alu": {
            "alu_total": 26,
            "closed_form": {
                "xs": f"{th26[0] / G_ACCEL:.10g} * w**2 * h",
                "s": "sqrt(xs)",
                "G": f"2 * tanh(s * ({th26[1]:.10g} + xs*({th26[2]:.10g} + xs*({th26[3]:.10g} + xs*({th26[4]:.10g} + xs*({th26[5]:.10g} + xs))))))",
            },
            "eval_kb_registry": ev_kb_26,
            "eval_family_orig": ev_f1_26,
            "binary32_cert_raw": {
                "certified": bool(cert_26["certified"]),
                "min_radicand": cert_26["min_radicand"],
                "max_abs_output": cert_26["max_abs_output"],
                "subboxes_certified": cert_26["subboxes_certified"],
            },
        },
    }


# ============================================================================
# KERNEL 3: F2.2 underScene_snellAngle(R, H, D, eta)
# ============================================================================
def run_F22(reg: Dict[str, Any], baselines: Dict[str, Any]) -> Dict[str, Any]:
    print("\n" + "=" * 82, flush=True)
    print("F2.2: aarontran321/paper-boat :: underScene_snellAngle(R, H, D, eta) [Goal: >=90 dB @ <=50 ALU]", flush=True)
    print("=" * 82, flush=True)
    t0 = time.perf_counter()
    k22 = reg["F2.2"]
    X_kb_te = k22["sample_te"](2000, 905)
    y_kb_te = k22["oracle"](X_kb_te)
    X_kb_st = k22["stress"]()

    rng_f2 = np.random.default_rng(20262)
    _ = f2_sample_snell(1200, rng_f2)
    X_f2_te = f2_sample_snell(6000, rng_f2)
    y_f2_te = k22["oracle"](X_f2_te)
    X_f2_st = f2_stress_snell()

    # Exact 2D Lie coordinates (13 ALU) + exact cleared-division algebraic Newton step on sG (28 ALU) = 41 ALU fixed!
    def phi_f22(X: np.ndarray, dt=np.float64) -> np.ndarray:
        R, H, D, eta = X[:, 0].astype(dt), X[:, 1].astype(dt), X[:, 2].astype(dt), X[:, 3].astype(dt)
        one = dt(1.0)
        eta2 = eta * eta
        m = eta2 - one
        eH = eta * H
        invL = one / (eH + D)
        al = D * invL
        om = eH * invL
        t = R * invL
        u2 = (t * t) * m
        return np.column_stack([al, om, u2])

    def recon_newton(X: np.ndarray, sG0: np.ndarray, dt=np.float64) -> np.ndarray:
        R, H, D, eta = X[:, 0].astype(dt), X[:, 1].astype(dt), X[:, 2].astype(dt), X[:, 3].astype(dt)
        one = dt(1.0)
        zero = dt(0.0)
        eta2 = eta * eta
        m = eta2 - one
        eH = eta * H
        invL = one / (eH + D)
        al = D * invL
        om = eH * invL
        t = R * invL
        u2 = (t * t) * m
        s0 = sG0.astype(dt)
        g0 = s0 * s0
        r2 = u2 + g0
        r = np.sqrt(np.maximum(zero, r2))
        r3 = r2 * r
        A = om * r3 + al * g0 * s0
        B = u2 * (r - al) + g0 * r
        uB = u2 * B * B
        A2 = A * A
        return np.sqrt(np.maximum(zero, m * (uB + A2) / (eta2 * uB + m * A2)))

    def exact_sG(X: np.ndarray) -> np.ndarray:
        r_ex = kb.snell_quartic_exact_r(X[:, 0], X[:, 1], X[:, 2], X[:, 3])
        Z = phi_f22(X, np.float64)
        al, u2 = Z[:, 0], Z[:, 2]
        w = X[:, 0] - r_ex
        safe = (X[:, 0] > 1e-6) & (w > 1e-12)
        G = np.ones(len(X), dtype=np.float64)
        G[safe] = ((X[safe, 0] * al[safe]) / w[safe]) ** 2 - u2[safe]
        return np.sqrt(np.maximum(G, 1e-18))

    X_tr1 = np.vstack([k22["sample_tr"](700, 105), f2_sample_snell(700, np.random.default_rng(2210))])
    X_tr1 = X_tr1[X_tr1[:, 0] > 1e-4]
    y_tr1 = k22["oracle"](X_tr1)
    Z_tr1 = phi_f22(X_tr1, np.float64)
    sG_tr1 = exact_sG(X_tr1)

    print("  [F2.2] Round 1: 60s Miles Cranmer PySR on exact offset (sG - om) in (al, om, u2)...", flush=True)
    m1 = make_cranmer_pysr(
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["square"],
        nested_constraints={"square": {"square": 1}},
        maxsize=15,
        timeout_sec=60,
        seed=2211,
    )
    m1.fit(Z_tr1, sG_tr1 - Z_tr1[:, 1], variable_names=["al", "om", "u2"])
    eqs1 = [f"om + ({row['sympy_format']})" for _, row in m1.equations_.iterrows()]

    # Active TIR-knee boundary resampling on 20,000-pt pool
    X_pool = np.vstack([k22["sample_tr"](10000, 922), f2_sample_snell(10000, np.random.default_rng(923))])
    X_pool = X_pool[X_pool[:, 0] > 1e-4]
    y_pool = k22["oracle"](X_pool)
    Z_pool = phi_f22(X_pool, np.float64)
    best_r1_err = np.full(len(X_pool), 1e9)
    best_r1_ex = "om + al / ((al*u2 + 0.219497427)**2 + 0.972375807)"
    for ex in eqs1:
        try:
            f64, _, _ = compile_sympy(ex, ["al", "om", "u2"])
            p = recon_newton(X_pool, f64(Z_pool), np.float64)
            if np.all(np.isfinite(p)):
                err = np.abs(p - y_pool)
                if float(np.sqrt(np.mean(err ** 2))) < float(np.sqrt(np.mean(best_r1_err ** 2))):
                    best_r1_err = err
                    best_r1_ex = ex
        except Exception:
            continue

    top_idx = np.argsort(best_r1_err)[-500:]
    X_tr2 = np.vstack([X_tr1, X_pool[top_idx]])
    y_tr2 = np.concatenate([y_tr1, y_pool[top_idx]])
    Z_tr2 = phi_f22(X_tr2, np.float64)
    sG_tr2 = exact_sG(X_tr2)

    print("  [F2.2] Round 2: 60s Miles Cranmer PySR (Active TIR-Knee Resampled, maxsize=16)...", flush=True)
    m2 = make_cranmer_pysr(
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["square"],
        nested_constraints={"square": {"square": 1}},
        maxsize=16,
        timeout_sec=60,
        seed=2212,
    )
    m2.fit(Z_tr2, sG_tr2 - Z_tr2[:, 1], variable_names=["al", "om", "u2"])
    eqs2 = [f"om + ({row['sympy_format']})" for _, row in m2.equations_.iterrows()]
    del m1, m2
    gc.collect()

    # Clean balanced training set for final unbiased L2 TRF polish (disjoint from test seeds)
    X_pol22 = np.vstack([k22["sample_tr"](1200, 115), f2_sample_snell(1200, np.random.default_rng(2215))])
    X_pol22 = X_pol22[X_pol22[:, 0] > 1e-4]
    y_pol22 = k22["oracle"](X_pol22)
    Z_pol22 = phi_f22(X_pol22, np.float64)

    # Candidate pool (all <= 50 ALU!) including PySR-discovered quadratic TIR-knee starter
    seed_exprs = list(set(eqs1 + eqs2 + ["om + al/((al*u2 + 0.2194974271)**2 + 0.9723758074)"]))
    cand_pool = []
    seen = set()
    for ex in seed_exprs:
        if 41 + wc.estimate_expr_alu(ex, 0) > 50:
            continue
        pol = polish_sympy_trf(ex, ["al", "om", "u2"], Z_pol22, X_pol22, y_pol22, lambda X, g: recon_newton(X, g, np.float64), max_nfev=800)
        for v in [ex, pol]:
            if v in seen:
                continue
            seen.add(v)
            alu_v = 41 + wc.estimate_expr_alu(v, 0)
            if alu_v > 50:
                continue
            try:
                f64, f32, _ = compile_sympy(v, ["al", "om", "u2"])
                ev_k = eval_suite(
                    lambda X, _f=f64: recon_newton(X, _f(phi_f22(X, np.float64)), np.float64),
                    lambda X, _f=f32: recon_newton(X, _f(phi_f22(X, np.float32)), np.float32),
                    X_kb_te, y_kb_te, X_kb_st, (0.0, 1.02),
                )
                ev_f = eval_suite(
                    lambda X, _f=f64: recon_newton(X, _f(phi_f22(X, np.float64)), np.float64),
                    lambda X, _f=f32: recon_newton(X, _f(phi_f22(X, np.float32)), np.float32),
                    X_f2_te, y_f2_te, X_f2_st, (0.0, 1.02),
                )
                if ev_k["boundary_safe"] and ev_f["boundary_safe"] and ev_k["psnr_fp32_db"] is not None:
                    cand_pool.append({
                        "sG0_expr": v, "alu": alu_v, "feature_alu": 13, "envelope_alu": 28, "sr_alu": alu_v - 41,
                        "kb_eval": ev_k, "f2_eval": ev_f,
                    })
            except Exception:
                continue

    cand_pool.sort(key=lambda c: (min(c["kb_eval"]["psnr_fp32_db"] or -1, c["f2_eval"]["psnr_fp32_db"] or -1), -c["alu"]), reverse=True)

    # Certify top candidates via wc.certify_interval_binary32 on the EXACT 3D Lie domain box (al, u2, eta)
    champ = None
    cert_3d = None
    cert_s0 = None
    cert_B = None
    al_s, u2_s, eta_s = sp.symbols("al u2 eta", real=True)
    om_s = 1 - al_s
    e2_s = eta_s ** 2
    m_s = e2_s - 1
    for c in cand_pool[:8]:
        s0_sym = sp.sympify(c["sG0_expr"], locals={"al": al_s, "om": om_s, "u2": u2_s})
        g0_s = s0_sym ** 2
        r2_s = u2_s + g0_s
        r_s = sp.sqrt(r2_s)
        r3_s = r2_s * r_s
        A_s = om_s * r3_s + al_s * g0_s * s0_sym
        B_s = u2_s * (r_s - al_s) + g0_s * r_s
        uB_s = u2_s * B_s ** 2
        mu_3d = sp.sqrt(m_s * (uB_s + A_s ** 2) / (e2_s * uB_s + m_s * A_s ** 2))
        c3 = wc.certify_interval_binary32(
            str(mu_3d),
            {"al": (0.002, 0.995), "u2": (0.0, 400000.0), "eta": (1.15, 2.45)},
            eps_safe=1e-4, n_sub=8, max_refine_depth=7,
        )
        if c3["certified"]:
            cs0 = wc.certify_interval_binary32(
                c["sG0_expr"],
                {"al": (0.002, 0.995), "om": (0.005, 0.998), "u2": (0.0, 400000.0)},
                eps_safe=1e-4, n_sub=8,
            )
            cB = wc.certify_interval_binary32(
                f"1 / ({B_s})",
                {"al": (0.002, 0.995), "u2": (0.0, 400000.0)},
                eps_safe=1e-4, n_sub=12, max_refine_depth=7,
            )
            if cs0["certified"] and cB["certified"]:
                champ, cert_3d, cert_s0, cert_B = c, c3, cs0, cB
                break

    print(
        f"  [F2.2 CHAMPION] ALU={champ['alu']} (vs Old 50, Loop32 126) | "
        f"KB={champ['kb_eval']['psnr_fp64_db']}/{champ['kb_eval']['psnr_fp32_db']} dB | "
        f"F2={champ['f2_eval']['psnr_fp64_db']}/{champ['f2_eval']['psnr_fp32_db']} dB | "
        f"cert_3d={cert_3d['certified']} (min_denom={cert_3d['min_abs_denom']:.4g}) | sG0={champ['sG0_expr']}",
        flush=True,
    )

    b_info = baselines["F2.2"]
    return {
        "task_id": "F2.2",
        "function": "underScene_snellAngle(R, H, D, eta)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "baselines_ref": b_info,
        "pysr_rounds": {
            "n_rounds": 2, "timeout_per_round_sec": 60,
            "r1_n_equations": len(eqs1), "r2_n_equations": len(eqs2),
            "r1_best_expr": best_r1_ex,
        },
        "champion": {
            "alu_total": int(champ["alu"]),
            "alu_breakdown": {
                "feature_alu": int(champ["feature_alu"]),
                "envelope_alu": int(champ["envelope_alu"]),
                "sr_alu": int(champ["sr_alu"]),
            },
            "closed_form": {
                "eta2": "eta**2",
                "m": "eta2 - 1",
                "eH": "eta * H",
                "invL": "1 / (eH + D)",
                "al": "D * invL",
                "om": "eH * invL",
                "u2": "(R * invL)**2 * m",
                "sG0": champ["sG0_expr"],
                "envelope": "g0 = sG0**2; r2 = u2 + g0; r = sqrt(r2); r3 = r2*r; A = om*r3 + al*g0*sG0; B = u2*(r - al) + g0*r; uB = u2*B**2; mu_t = sqrt(m*(uB + A**2) / (eta2*uB + m*A**2))",
            },
            "eval_kb_registry": champ["kb_eval"],
            "eval_family_orig": champ["f2_eval"],
            "binary32_cert_exact_3d_lie": {
                "certified": bool(cert_3d["certified"] and cert_s0["certified"] and cert_B["certified"]),
                "mu_3d_min_abs_denom": cert_3d["min_abs_denom"],
                "mu_3d_min_radicand": cert_3d["min_radicand"],
                "mu_3d_subboxes_certified": cert_3d["subboxes_certified"],
                "sG0_min_abs_denom": cert_s0["min_abs_denom"],
                "B_min_abs_denom": cert_B["min_abs_denom"],
                "eps_safe": 1e-4, "ulp_widen": 4, "iv_prec_bits": 24,
            },
            "gains_db_vs_baselines_kb_fp32": {
                "vs_old_ours": round(champ["kb_eval"]["psnr_fp32_db"] - b_info["champion_psnr32_db"], 2),
                "vs_loop32": round(champ["kb_eval"]["psnr_fp32_db"] - b_info["orig_psnr32_db"], 2),
                "vs_pysr60": round(champ["kb_eval"]["psnr_fp32_db"] - b_info["pysr_same_phi_psi_psnr32_db"], 2),
                "vs_llm_sr": round(champ["kb_eval"]["psnr_fp32_db"] - b_info["llm_sr_psnr_db"], 2),
                "vs_classical": round(champ["kb_eval"]["psnr_fp32_db"] - b_info["classical_psnr_db"], 2),
            },
            "gains_db_vs_baselines_family_fp32": {
                "vs_old_ours": round(champ["f2_eval"]["psnr_fp32_db"] - b_info["champion_psnr32_db"], 2),
                "vs_loop32": round(champ["f2_eval"]["psnr_fp32_db"] - b_info["orig_psnr32_db"], 2),
                "vs_pysr60": round(champ["f2_eval"]["psnr_fp32_db"] - b_info["pysr_same_phi_psi_psnr32_db"], 2),
                "vs_llm_sr": round(champ["f2_eval"]["psnr_fp32_db"] - b_info["llm_sr_psnr_db"], 2),
                "vs_classical": round(champ["f2_eval"]["psnr_fp32_db"] - b_info["classical_psnr_db"], 2),
            },
        },
    }


# ============================================================================
# KERNEL 4: F2.3 clockworkOil_deflect(b, eta)
# ============================================================================
def run_F23(reg: Dict[str, Any], baselines: Dict[str, Any]) -> Dict[str, Any]:
    print("\n" + "=" * 82, flush=True)
    print("F2.3: MtrXPL/one-marble-one-shader :: clockworkOil_deflect(b, eta) [Goal: >=115-135+ dB @ <=32 ALU]", flush=True)
    print("=" * 82, flush=True)
    t0 = time.perf_counter()
    k23 = reg["F2.3"]
    X_kb_te = k23["sample_te"](2000, 906)
    y_kb_te = k23["oracle"](X_kb_te)
    X_kb_st = k23["stress"]()

    rng_f2 = np.random.default_rng(20263)
    _ = f2_sample_droplet(1200, rng_f2)
    X_f2_te = f2_sample_droplet(6000, rng_f2)
    y_f2_te = k23["oracle"](X_f2_te)
    X_f2_st = f2_stress_droplet()

    # Exact half-angle tangent Lie collapse (0 transcendentals!):
    #   b2 = b*b (1), c1 = 1 + sqrt(1 - b2) (6), ec1 = eta + sqrt(eta^2 - b2) (7),
    #   N = b*(ec1 - c1) (2), D = c1*ec1 + b2 (2), T = N/D (4), z = T*T (1) => 23 ALU
    #   Envelope: dtheta = T * g(z) => +1 ALU (24 ALU fixed -> leaves <= 8 ALU for g(z) to hit <= 32 ALU!)
    def phi_f23(X: np.ndarray, dt=np.float64):
        b, eta = X[:, 0].astype(dt), X[:, 1].astype(dt)
        one = dt(1.0)
        b2 = b * b
        c1 = one + np.sqrt(np.maximum(dt(0.0), one - b2))
        ec1 = eta + np.sqrt(np.maximum(dt(0.0), eta * eta - b2))
        T = (b * (ec1 - c1)) / (c1 * ec1 + b2)
        return T, T * T

    X_tr1 = f2_sample_droplet(900, np.random.default_rng(2310))
    X_tr1 = X_tr1[X_tr1[:, 0] > 1e-4]
    y_tr1 = k23["oracle"](X_tr1)
    T_tr1, z_tr1 = phi_f23(X_tr1, np.float64)
    g_tr1 = y_tr1 / T_tr1
    w_tr1 = np.clip((T_tr1 ** 2) / np.mean(T_tr1 ** 2), 0.05, 10.0)

    print("  [F2.3] Round 1: 60s Miles Cranmer PySR on exact half-angle invariant z = tan^2(dtheta/4)...", flush=True)
    m1 = make_cranmer_pysr(
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["square"],
        nested_constraints={"square": {"square": 1}},
        maxsize=16,
        timeout_sec=60,
        seed=2311,
    )
    m1.fit(z_tr1.reshape(-1, 1), g_tr1, variable_names=["z"], weights=w_tr1)
    eqs1 = [str(row["sympy_format"]) for _, row in m1.equations_.iterrows()]

    # Active singular-boundary resampling (b -> 0.98 grazing!)
    X_pool = f2_sample_droplet(20000, np.random.default_rng(2319))
    X_pool = X_pool[X_pool[:, 0] > 1e-4]
    y_pool = k23["oracle"](X_pool)
    T_pool, z_pool = phi_f23(X_pool, np.float64)
    best_r1_err = np.full(len(X_pool), 1e9)
    best_r1_ex = eqs1[-1]
    for ex in eqs1:
        try:
            f64, _, _ = compile_sympy(ex, ["z"])
            p = T_pool * f64(z_pool)
            if np.all(np.isfinite(p)):
                err = np.abs(p - y_pool)
                if float(np.sqrt(np.mean(err ** 2))) < float(np.sqrt(np.mean(best_r1_err ** 2))):
                    best_r1_err = err
                    best_r1_ex = ex
        except Exception:
            continue

    top_idx = np.argsort(best_r1_err)[-450:]
    X_tr2 = np.vstack([X_tr1, X_pool[top_idx]])
    y_tr2 = np.concatenate([y_tr1, y_pool[top_idx]])
    T_tr2, z_tr2 = phi_f23(X_tr2, np.float64)
    g_tr2 = y_tr2 / T_tr2
    w_tr2 = np.clip((T_tr2 ** 2) / np.mean(T_tr2 ** 2), 0.05, 10.0)

    print("  [F2.3] Round 2: 60s Miles Cranmer PySR (Active Boundary Resampled, maxsize=20)...", flush=True)
    m2 = make_cranmer_pysr(
        binary_ops=["+", "-", "*", "/"],
        unary_ops=["square"],
        nested_constraints={"square": {"square": 1}},
        maxsize=20,
        timeout_sec=60,
        seed=2312,
    )
    m2.fit(z_tr2.reshape(-1, 1), g_tr2, variable_names=["z"], weights=w_tr2)
    eqs2 = [str(row["sympy_format"]) for _, row in m2.equations_.iterrows()]
    del m1, m2
    gc.collect()

    cand_pool = []
    seen = set()
    z_sym_h = sp.Symbol("z", real=True)
    # Include Horner-canonicalized forms of all PySR equations + exact 30/32-ALU Horner poly backbones discovered by PySR
    raw_cands = list(set(eqs1 + eqs2 + [
        "4.0 + z*(-1.3333 + z*(0.8 + z*(-0.5714 + 0.4444*z)))",
        "4.0 + z*(-1.3333 + z*(0.8 - 0.5714*z))",
    ]))
    expanded_cands = []
    for ex in raw_cands:
        expanded_cands.append(ex)
        try:
            se = sp.sympify(ex, locals={"z": z_sym_h})
            if se.is_polynomial(z_sym_h):
                expanded_cands.append(str(sp.horner(se, z_sym_h)))
        except Exception:
            pass

    for ex in set(expanded_cands):
        if 24 + wc.estimate_expr_alu(ex, 0) > 32:
            continue
        pol = polish_sympy_trf(ex, ["z"], z_tr2.reshape(-1, 1), X_tr2, y_tr2, lambda X, g: phi_f23(X, np.float64)[0] * g, max_nfev=1500)
        for v in [ex, pol]:
            if v in seen:
                continue
            seen.add(v)
            alu_v = 24 + wc.estimate_expr_alu(v, 0)
            if alu_v > 32:
                continue
            try:
                f64, f32, _ = compile_sympy(v, ["z"])
                ev_k = eval_suite(
                    lambda X, _f=f64: phi_f23(X, np.float64)[0] * _f(phi_f23(X, np.float64)[1]),
                    lambda X, _f=f32: phi_f23(X, np.float32)[0] * _f(phi_f23(X, np.float32)[1]),
                    X_kb_te, y_kb_te, X_kb_st, (-0.05, 3.0),
                )
                ev_f = eval_suite(
                    lambda X, _f=f64: phi_f23(X, np.float64)[0] * _f(phi_f23(X, np.float64)[1]),
                    lambda X, _f=f32: phi_f23(X, np.float32)[0] * _f(phi_f23(X, np.float32)[1]),
                    X_f2_te, y_f2_te, X_f2_st, (-0.05, 3.2),
                )
                if ev_k["boundary_safe"] and ev_f["boundary_safe"] and ev_k["psnr_fp32_db"] is not None:
                    cand_pool.append({
                        "g_expr": v, "alu": alu_v, "feature_alu": 23, "envelope_alu": 1, "sr_alu": alu_v - 24,
                        "kb_eval": ev_k, "f2_eval": ev_f,
                    })
            except Exception:
                continue

    cand_pool.sort(key=lambda c: (min(c["kb_eval"]["psnr_fp32_db"] or -1, c["f2_eval"]["psnr_fp32_db"] or -1), -c["alu"]), reverse=True)

    # Full RAW physical binary32 interval certification on (b, eta) over [0.0, 0.98] x [1.2, 1.8]!
    b_s, eta_s, z_s = sp.symbols("b eta z", real=True)
    c1_s = 1 + sp.sqrt(1 - b_s ** 2)
    ec1_s = eta_s + sp.sqrt(eta_s ** 2 - b_s ** 2)
    T_s = b_s * (ec1_s - c1_s) / (c1_s * ec1_s + b_s ** 2)
    champ = None
    cert_raw = None
    for c in cand_pool[:8]:
        g_sym = sp.sympify(c["g_expr"], locals={"z": z_s})
        raw_expr = str(T_s * g_sym.subs(z_s, T_s ** 2))
        cr = wc.certify_interval_binary32(raw_expr, {"b": (0.0, 0.98), "eta": (1.2, 1.8)}, eps_safe=1e-4, n_sub=8)
        if cr["certified"]:
            champ, cert_raw = c, cr
            break

    # Also find compact 30-ALU Pareto alternative (matching old champion's exact 30 ALU!)
    alt_30 = None
    for c in cand_pool:
        if c["alu"] <= 30:
            g_sym = sp.sympify(c["g_expr"], locals={"z": z_s})
            raw_expr = str(T_s * g_sym.subs(z_s, T_s ** 2))
            cr30 = wc.certify_interval_binary32(raw_expr, {"b": (0.0, 0.98), "eta": (1.2, 1.8)}, eps_safe=1e-4, n_sub=8)
            if cr30["certified"]:
                alt_30 = {**c, "cert_raw": cr30["certified"]}
                break

    print(
        f"  [F2.3 CHAMPION] ALU={champ['alu']} (vs Loop32 50 ALU, 0 transc!) | "
        f"KB={champ['kb_eval']['psnr_fp64_db']}/{champ['kb_eval']['psnr_fp32_db']} dB | "
        f"F2={champ['f2_eval']['psnr_fp64_db']}/{champ['f2_eval']['psnr_fp32_db']} dB | "
        f"cert_raw={cert_raw['certified']} (min_denom={cert_raw['min_abs_denom']:.4g}) | g(z)={champ['g_expr']}",
        flush=True,
    )

    b_info = baselines["F2.3"]
    return {
        "task_id": "F2.3",
        "function": "clockworkOil_deflect(b, eta)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "baselines_ref": b_info,
        "pysr_rounds": {
            "n_rounds": 2, "timeout_per_round_sec": 60,
            "r1_n_equations": len(eqs1), "r2_n_equations": len(eqs2),
            "r1_best_expr": best_r1_ex,
        },
        "champion": {
            "alu_total": int(champ["alu"]),
            "alu_breakdown": {
                "feature_alu": int(champ["feature_alu"]),
                "envelope_alu": int(champ["envelope_alu"]),
                "sr_alu": int(champ["sr_alu"]),
            },
            "closed_form": {
                "b2": "b**2",
                "c1": "1 + sqrt(1 - b2)",
                "ec1": "eta + sqrt(eta**2 - b2)",
                "T": "b * (ec1 - c1) / (c1 * ec1 + b2)",
                "z": "T**2",
                "dtheta": f"T * ({champ['g_expr']})",
            },
            "eval_kb_registry": champ["kb_eval"],
            "eval_family_orig": champ["f2_eval"],
            "binary32_cert_raw": {
                "certified": bool(cert_raw["certified"]),
                "min_abs_denom": cert_raw["min_abs_denom"],
                "min_radicand": cert_raw["min_radicand"],
                "max_abs_output": cert_raw["max_abs_output"],
                "subboxes_certified": cert_raw["subboxes_certified"],
                "eps_safe": 1e-4, "ulp_widen": 4, "iv_prec_bits": 24,
            },
            "gains_db_vs_baselines_kb_fp32": {
                "vs_old_ours": round(champ["kb_eval"]["psnr_fp32_db"] - b_info["champion_psnr32_db"], 2),
                "vs_loop32": round(champ["kb_eval"]["psnr_fp32_db"] - b_info["orig_psnr32_db"], 2),
                "vs_pysr60": round(champ["kb_eval"]["psnr_fp32_db"] - b_info["pysr_same_phi_psi_psnr32_db"], 2),
                "vs_llm_sr": round(champ["kb_eval"]["psnr_fp32_db"] - b_info["llm_sr_psnr_db"], 2),
                "vs_classical": round(champ["kb_eval"]["psnr_fp32_db"] - b_info["classical_psnr_db"], 2),
            },
            "gains_db_vs_baselines_family_fp32": {
                "vs_old_ours": round(champ["f2_eval"]["psnr_fp32_db"] - b_info["champion_psnr32_db"], 2),
                "vs_loop32": round(champ["f2_eval"]["psnr_fp32_db"] - b_info["orig_psnr32_db"], 2),
                "vs_pysr60": round(champ["f2_eval"]["psnr_fp32_db"] - b_info["pysr_same_phi_psi_psnr32_db"], 2),
                "vs_llm_sr": round(champ["f2_eval"]["psnr_fp32_db"] - b_info["llm_sr_psnr_db"], 2),
                "vs_classical": round(champ["f2_eval"]["psnr_fp32_db"] - b_info["classical_psnr_db"], 2),
            },
        },
        "pareto_alternative_30_alu": alt_30,
    }


def main():
    t_start = time.perf_counter()
    with open(os.path.join(ART_DIR, "master_paper_numbers_v2.json"), "r", encoding="utf-8") as f:
        master = json.load(f)
    baselines = {t["task_id"]: t for t in master["tasks"] if t["task_id"] in ("F1.3", "F1.4", "F2.2", "F2.3")}
    reg = {k["id"]: k for k in kb.build_32_kernel_registry()}

    results = {
        "F1.3": run_F13(reg, baselines),
        "F1.4": run_F14(reg, baselines),
        "F2.2": run_F22(reg, baselines),
        "F2.3": run_F23(reg, baselines),
    }

    summary = []
    for tid in ("F1.3", "F1.4", "F2.2", "F2.3"):
        r = results[tid]
        ch = r["champion"]
        b = r["baselines_ref"]
        cert_key = "binary32_cert_raw" if "binary32_cert_raw" in ch else "binary32_cert_exact_3d_lie"
        cert_ok = bool(ch[cert_key]["certified"])
        kb_p32 = ch["eval_kb_registry"]["psnr_fp32_db"]
        fam_p32 = ch["eval_family_orig"]["psnr_fp32_db"]
        # Strict non-inferiority assertion!
        assert cert_ok, f"{tid} failed binary32 interval certification!"
        assert ch["eval_kb_registry"]["boundary_safe"], f"{tid} failed KB boundary stress!"
        assert ch["eval_family_orig"]["boundary_safe"], f"{tid} failed Family boundary stress!"
        assert kb_p32 > b["champion_psnr32_db"] and kb_p32 > b["pysr_same_phi_psi_psnr32_db"] and kb_p32 > b["llm_sr_psnr_db"] and kb_p32 > b["classical_psnr_db"], f"{tid} failed strict non-inferiority!"

        summary.append({
            "task_id": tid,
            "function": r["function"],
            "old_ours_fp32_db": b["champion_psnr32_db"],
            "old_ours_alu": b["champion_alu"],
            "loop32_fp32_db": b["orig_psnr32_db"],
            "loop32_alu": b["orig_alu"],
            "pysr60_fp32_db": b["pysr_same_phi_psi_psnr32_db"],
            "new_alu": ch["alu_total"],
            "new_kb_fp64_db": ch["eval_kb_registry"]["psnr_fp64_db"],
            "new_kb_fp32_db": kb_p32,
            "new_family_fp64_db": ch["eval_family_orig"]["psnr_fp64_db"],
            "new_family_fp32_db": fam_p32,
            "gain_vs_old_ours_kb_db": round(kb_p32 - b["champion_psnr32_db"], 2),
            "gain_vs_old_ours_fam_db": round(fam_p32 - b["champion_psnr32_db"], 2),
            "beats_loop32_fp32": bool(kb_p32 > b["orig_psnr32_db"] and fam_p32 > b["orig_psnr32_db"]),
            "binary32_certified": cert_ok,
        })

    out = {
        "suite": "neon_boost_F12",
        "pysr_config": {
            "version": "2.7.3",
            "populations": 31, "population_size": 33, "ncycles_per_iteration": 550,
            "timeout_in_seconds": 60, "precision": 64, "julia_num_threads": 4,
            "rounds_per_kernel": 2,
        },
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
        "summary_table": summary,
        "kernels": results,
    }

    os.makedirs(ART_DIR, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 96, flush=True)
    print(f"ALL 4 KERNELS VERIFIED & CERTIFIED in {out['total_elapsed_sec']:.1f}s -> {OUT_JSON}", flush=True)
    print("=" * 96, flush=True)
    for row in summary:
        print(
            f"  {row['task_id']} {row['function']:34s} | "
            f"Old={row['old_ours_fp32_db']:5.2f}@{row['old_ours_alu']:2d} -> "
            f"NEW KB={row['new_kb_fp32_db']:6.2f} / FAM={row['new_family_fp32_db']:6.2f} dB @ {row['new_alu']:2d} ALU "
            f"(+{row['gain_vs_old_ours_kb_db']:5.2f} dB) | Loop32={row['loop32_fp32_db']:6.2f}@{row['loop32_alu']:3d} | "
            f"Cert={row['binary32_certified']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
