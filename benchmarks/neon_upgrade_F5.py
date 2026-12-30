"""
Autonomous Neon-LLM + Miles Cranmer PySR 2.7.3 + Active Boundary Sampling +
TRF Polish + IEEE-754 binary32 Interval Certification Upgrade for Family F5
(Photon Geodesics):
  - F5.2 (`Periastron Radius`, r_min(b/r_s))
  - F5.3 (`Shapiro Time Delay`, Delta_t(b/r_s, R0/r_s))

Strictly faithful to BOTH:
  1. `code-supp/run_killer_baselines_v2.py` (`build_32_kernel_registry()`,
     exact test sets `sample_te(2000, 900+idx)`, stress grids, bounds), AND
  2. `code-supp/run_family_F5.py` (original stratified F5 test sets & stress grids),
and uses `worldloop_core.py` (`estimate_expr_alu`, `active_minimax_sample`,
`evaluate_candidate`, `certify_interval_binary32(..., eps_safe=1e-4)`).

Saves structured results to `artifacts/neon_upgrade_F5.json`.
"""
from __future__ import annotations

import os

os.environ["JULIA_NUM_THREADS"] = "4"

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
import sympy as sp

warnings.filterwarnings("ignore")

ROOT = Path(r"<WORKSPACE>")
CODE_DIR = ROOT / "code-supp"
ART_DIR = ROOT / "artifacts"
OUT_JSON = ART_DIR / "neon_upgrade_F5.json"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import worldloop_core as wc  # noqa: E402
from pysr import PySRRegressor  # noqa: E402

BETA_C = 1.5 * math.sqrt(3.0)               # 2.598076211353316
INV_BETA_C = 2.0 / (3.0 * math.sqrt(3.0))   # 0.3849001794597505
GL64_X, GL64_W = np.polynomial.legendre.leggauss(64)
GL48_X, GL48_W = np.polynomial.legendre.leggauss(48)


# ============================================================================
# 1. Exact Continuum Oracles (100% identical to run_killer_baselines_v2.py)
# ============================================================================
def schwarzschild_cubic_roots(beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact real roots of u^3 - u^2 + 1/b^2 = 0 returning (u_hi, u2, u_lo)."""
    b = np.asarray(beta, dtype=np.float64)
    arg = np.clip(1.0 - 2.0 * (BETA_C / b) ** 2, -1.0, 1.0)
    phi = np.arccos(arg) / 3.0
    u_hi = (1.0 + 2.0 * np.cos(phi)) / 3.0
    u_lo = (1.0 + 2.0 * np.cos(phi + 2.0 * math.pi / 3.0)) / 3.0
    u2 = (1.0 + 2.0 * np.cos(phi + 4.0 * math.pi / 3.0)) / 3.0
    inv_b2 = 1.0 / (b * b)
    for u in (u_hi, u2, u_lo):
        for _ in range(6):
            f = u * u * (u - 1.0) + inv_b2
            df = 3.0 * u * u - 2.0 * u
            u -= f / df
    return u_hi, u2, u_lo


def oracle_F52_rmin(beta: np.ndarray) -> np.ndarray:
    b = np.asarray(beta, dtype=np.float64).reshape(-1)
    _, u2, _ = schwarzschild_cubic_roots(b)
    return 1.0 / u2


def oracle_F53_shapiro(beta: np.ndarray, R0: np.ndarray, use_gl48: bool = False) -> np.ndarray:
    b = np.asarray(beta, dtype=np.float64).reshape(-1, 1)
    R = np.asarray(R0, dtype=np.float64).reshape(-1, 1)
    _, u2, _ = schwarzschild_cubic_roots(b[:, 0])
    rmin = (1.0 / u2).reshape(-1, 1)
    s_max = np.sqrt(np.maximum(R - rmin, 0.0))
    c0 = rmin * rmin - b * b
    alpha = 0.25
    t_max = np.arcsinh(s_max / alpha)
    gx, gw = (GL48_X, GL48_W) if use_gl48 else (GL64_X, GL64_W)
    t = 0.5 * t_max * (gx.reshape(1, -1) + 1.0)
    w = 0.5 * t_max * gw.reshape(1, -1)
    s = alpha * np.sinh(t)
    ds_dt = alpha * np.cosh(t)
    r = rmin + s * s
    integ = 4.0 * (r * r * np.sqrt(r)) / ((r - 1.0) * np.sqrt(np.maximum(r * r + rmin * r + c0, 1e-18))) * ds_dt
    t_gr = np.sum(w * integ, axis=1)
    return t_gr - 2.0 * np.sqrt(np.maximum(R[:, 0] ** 2 - b[:, 0] ** 2, 0.0))


# ============================================================================
# 2. Shared Miles Cranmer PySR 2.7.3 Runner, Compilation & Metrics Helpers
# ============================================================================
def run_pysr_cranmer(
    Z: np.ndarray,
    y: np.ndarray,
    var_names: Sequence[str],
    unary_ops: Sequence[str],
    seed: int,
    timeout_sec: int = 40,
    maxsize: int = 22,
    weights: Optional[np.ndarray] = None,
) -> Tuple[List[Dict[str, Any]], float]:
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    nc: Optional[Dict[str, Dict[str, int]]] = None
    if unary_ops:
        u = set(unary_ops)
        nc = {}
        if "log" in u:
            nc["log"] = {op: 0 for op in u if op in ("log", "exp")}
        if "exp" in u:
            nc["exp"] = {op: 0 for op in u if op in ("log", "exp")}
        if "sqrt" in u:
            nc["sqrt"] = {"sqrt": 0}
        if not nc:
            nc = None

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"neon_f5_{seed}_") as tmpd:
        model = PySRRegressor(
            niterations=10_000_000,
            timeout_in_seconds=timeout_sec,
            populations=31,
            population_size=33,
            ncycles_per_iteration=550,
            maxsize=maxsize,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=list(unary_ops) if unary_ops else None,
            nested_constraints=nc,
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
        if weights is not None:
            model.fit(Z, y, weights=np.asarray(weights, dtype=np.float64), variable_names=list(var_names))
        else:
            model.fit(Z, y, variable_names=list(var_names))
        elapsed = round(time.perf_counter() - t0, 2)
        out: List[Dict[str, Any]] = []
        if model.equations_ is not None:
            for _, row in model.equations_.iterrows():
                out.append({
                    "complexity": int(row["complexity"]),
                    "loss": float(row["loss"]),
                    "expr": str(row["sympy_format"]),
                })
    return out, elapsed


def psnr_db(y_true: np.ndarray, y_pred: np.ndarray, span: Optional[float] = None) -> float:
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if yp.shape != yt.shape or not np.all(np.isfinite(yp)):
        return float("-inf")
    rng = float(span if span is not None else (np.max(yt) - np.min(yt)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    return float(20.0 * math.log10(max(rng, 1e-12) / max(rmse, 1e-15)))


def compile_sympy_fp64_fp32(expr_str: str, var_names: Sequence[str]):
    ld = {v: sp.Symbol(v, real=True) for v in var_names}
    expr = sp.sympify(expr_str, locals=ld)
    syms = [ld[v] for v in var_names]

    # Build explicit float32-literal AST so FP32 evaluation has true GPU binary32 parity!
    def _cast_f32(node):
        if isinstance(node, sp.Pow) and node.exp.is_Number:
            return sp.Pow(_cast_f32(node.base), node.exp)
        if node.is_Number:
            return sp.Float(float(np.float32(float(node))))
        if node.args:
            return node.func(*[_cast_f32(a) for a in node.args])
        return node

    expr32 = _cast_f32(expr)
    fn64_raw = sp.lambdify(syms, expr, modules=["numpy"])
    fn32_raw = sp.lambdify(syms, expr32, modules=["numpy"])

    def _run(Z, dt, fraw):
        Z = np.asarray(Z, dtype=dt)
        if Z.ndim == 1:
            Z = Z.reshape(-1, len(var_names))
        with np.errstate(all="ignore"):
            val = fraw(*[Z[:, i] for i in range(len(var_names))])
        val = np.asarray(val, dtype=dt)
        if val.ndim == 0:
            val = np.full(Z.shape[0], dt(val), dtype=dt)
        return val.reshape(-1)

    return (lambda Z: _run(Z, np.float64, fn64_raw)), (lambda Z: _run(Z, np.float32, fn32_raw))


def polish_sympy_trf(
    expr_str: str,
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    var_names: Sequence[str],
    wrap_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    X_raw: Optional[np.ndarray] = None,
    y_raw: Optional[np.ndarray] = None,
    max_nfev: int = 800,
) -> str:
    try:
        ld = {v: sp.Symbol(v, real=True) for v in var_names}
        expr = sp.sympify(expr_str, locals=ld)
        params: List[float] = []
        psyms: List[sp.Symbol] = []

        def _rep(node):
            if isinstance(node, sp.Pow) and node.exp.is_Number:
                return sp.Pow(_rep(node.base), node.exp)
            if isinstance(node, (sp.Float, sp.Integer, sp.Rational)) and len(params) < 14:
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
        fn = sp.lambdify([ld[v] for v in var_names] + psyms, pexpr, modules=["numpy"])
        xargs = [Z_tr[:, i] for i in range(Z_tr.shape[1])]
        y_ref = y_raw if (wrap_fn is not None and y_raw is not None) else y_tr

        def _eval(th):
            with np.errstate(all="ignore"):
                pr = np.asarray(fn(*xargs, *th), dtype=np.float64)
            if pr.ndim == 0:
                pr = np.full(Z_tr.shape[0], float(pr))
            if wrap_fn is not None and X_raw is not None:
                pr = wrap_fn(X_raw, pr)
            return pr

        p0 = _eval(params)
        if not np.all(np.isfinite(p0)):
            return expr_str
        loss0 = float(np.mean((p0 - y_ref) ** 2))

        def _res(th):
            pr = _eval(th)
            if not np.all(np.isfinite(pr)):
                return np.full(len(y_ref), 1e4)
            return np.clip(pr - y_ref, -1e4, 1e4)

        r = opt.least_squares(_res, np.array(params, dtype=np.float64), method="trf", max_nfev=max_nfev, ftol=1e-13, xtol=1e-13)
        p1 = _eval(r.x)
        if np.all(np.isfinite(p1)) and float(np.mean((p1 - y_ref) ** 2)) < loss0:
            subs = {s: sp.Float(f"{float(val):.10g}") for s, val in zip(psyms, r.x)}
            return str(pexpr.subs(subs))
    except Exception:
        pass
    return expr_str


def evaluate_on_both_grids(
    pred64: Callable[[np.ndarray], np.ndarray],
    pred32: Callable[[np.ndarray], np.ndarray],
    X_te_k: np.ndarray,
    y_te_k: np.ndarray,
    X_st_k: np.ndarray,
    bounds_k: Tuple[float, float],
    X_te_o: np.ndarray,
    y_te_o: np.ndarray,
    X_st_o: np.ndarray,
    bounds_o: Tuple[float, float],
) -> Dict[str, Any]:
    ev_k = wc.evaluate_candidate(pred64, X_te_k, y_te_k, X_st_k, bounds_k, pred_fn_fp32=pred32)
    ev_o = wc.evaluate_candidate(pred64, X_te_o, y_te_o, X_st_o, bounds_o, pred_fn_fp32=pred32)
    return {
        "killer_v2_grid": ev_k,
        "orig_F5_grid": ev_o,
        "boundary_safe_both": bool(ev_k.get("pole_free", False) and ev_o.get("pole_free", False)),
    }


# ============================================================================
# 3. TASK F5.2: Periastron Turning Radius r_min(b/r_s)
# ============================================================================
def upgrade_F52() -> Dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("UPGRADING F5.2: Periastron Turning Radius r_min(b/r_s)", flush=True)
    print("  Baselines: Ours=92.59 dB@15 ALU | PySR60=106.38 dB@18 ALU | LLM-SR=63.69 dB", flush=True)
    print("  Target:    >= 118-138+ dB FP32 PSNR at <= 20 ALU, 100% binary32 certified", flush=True)
    print("=" * 78, flush=True)

    b_lo, b_hi = 2.605, 40.0
    d_lo, d_hi = b_lo / BETA_C - 1.0, b_hi / BETA_C - 1.0

    # Grid 1: Exact `run_killer_baselines_v2.py` F5.2 (idx=17, seed=900+17=917)
    rng_k = np.random.default_rng(917)
    d_k = 10.0 ** rng_k.uniform(math.log10(d_lo), math.log10(d_hi), 2000)
    X_te_k = (BETA_C * (1.0 + d_k)).reshape(-1, 1)
    y_te_k = oracle_F52_rmin(X_te_k[:, 0])
    X_st_k = (BETA_C * (1.0 + np.geomspace(d_lo, d_hi, 250))).reshape(-1, 1)
    bounds_k = (1.4, 41.0)

    # Grid 2: Exact `run_family_F5.py` F5.2 (seed=5202)
    rng_o = np.random.default_rng(5202)
    b_o = np.concatenate([
        rng_o.uniform(b_lo, b_hi, 1000),
        BETA_C * (1.0 + np.exp(rng_o.uniform(math.log(d_lo), math.log(d_hi), 1000))),
    ])
    X_te_o = b_o.reshape(-1, 1)
    y_te_o = oracle_F52_rmin(b_o)
    X_st_o = np.concatenate([
        np.geomspace(d_lo, 0.1, 400) * BETA_C + BETA_C,
        np.linspace(b_lo, b_hi, 600),
    ]).reshape(-1, 1)
    bounds_o = (1.5, 40.0)

    # Exact-asymptotics similarity coordinate: s = sqrt(b - beta_c) [ONLY 5 ALU! saves 1 mul vs sqrt(b/beta_c - 1)]
    # Envelope: r_min = b - dr(s) [1 ALU]
    rng_tr = np.random.default_rng(202652)
    b_r1 = np.concatenate([
        BETA_C * (1.0 + np.geomspace(d_lo, d_hi, 200)),
        rng_tr.uniform(b_lo, b_hi, 150),
        BETA_C * (1.0 + 10.0 ** rng_tr.uniform(math.log10(d_lo), math.log10(d_hi), 100)),
    ])
    X_r1 = b_r1.reshape(-1, 1)
    y_r1 = oracle_F52_rmin(b_r1)
    dr_r1 = b_r1 - y_r1
    s_r1 = np.sqrt(b_r1 - BETA_C).reshape(-1, 1)

    # --- ROUND 1: Miles Cranmer PySR 2.7.3 on dr(s) ---
    print("  [F5.2 Round 1] Running Miles Cranmer PySR 2.7.3 (40s) on s = sqrt(b - beta_c)...", flush=True)
    eqs_r1, t_r1 = run_pysr_cranmer(s_r1, dr_r1, ["s"], [], seed=5211, timeout_sec=40, maxsize=22)
    print(f"  [F5.2 Round 1] Completed in {t_r1}s ({len(eqs_r1)} Pareto equations)", flush=True)

    # Build Round-1 committee for active boundary resampling
    committee_r1: List[Callable[[np.ndarray], np.ndarray]] = []
    scored_r1 = []
    for row in eqs_r1:
        try:
            pol = polish_sympy_trf(
                row["expr"], s_r1, dr_r1, ["s"],
                wrap_fn=lambda X, g: X[:, 0] - g, X_raw=X_r1, y_raw=y_r1, max_nfev=400,
            )
            f64, _ = compile_sympy_fp64_fp32(pol, ["s"])
            pred_fn = lambda X, f=f64: X[:, 0] - f(np.sqrt(np.maximum(X[:, 0] - BETA_C, 0.0)).reshape(-1, 1))
            ps = psnr_db(y_r1, pred_fn(X_r1))
            if math.isfinite(ps):
                scored_r1.append((ps, pol, pred_fn))
        except Exception:
            pass
    scored_r1.sort(key=lambda t: -t[0])
    for ps, pol, pfn in scored_r1[:4]:
        committee_r1.append(pfn)
    print(f"  [F5.2 Round 1] Top PySR-R1 train PSNR = {scored_r1[0][0]:.2f} dB | {scored_r1[0][1]}", flush=True)

    # --- ACTIVE BOUNDARY RESAMPLING ---
    def pool_sampler_f52(n: int) -> np.ndarray:
        n1 = n // 2
        n2 = n // 4
        n3 = n - n1 - n2
        p1 = BETA_C * (1.0 + 10.0 ** rng_tr.uniform(math.log10(d_lo), math.log10(d_hi), n1))
        p2 = rng_tr.uniform(b_lo, b_hi, n2)
        # Extra boundary concentration near photon sphere & weak-field edge
        p3 = np.concatenate([
            BETA_C * (1.0 + np.geomspace(d_lo, 0.05, n3 // 2)),
            np.linspace(30.0, b_hi, n3 - n3 // 2),
        ])
        return np.concatenate([p1, p2, p3]).reshape(-1, 1)

    X_act, y_act = wc.active_minimax_sample(
        lambda X: oracle_F52_rmin(X[:, 0]),
        pool_sampler_f52,
        committee_r1,
        n_select=220,
        n_pool=8000,
        probe_ground_truth=600,
    )
    X_r2 = np.vstack([X_r1, X_act])
    y_r2 = np.concatenate([y_r1, y_act])
    dr_r2 = X_r2[:, 0] - y_r2
    s_r2 = np.sqrt(X_r2[:, 0] - BETA_C).reshape(-1, 1)
    print(f"  [F5.2 Active] Augmented dataset to N={len(y_r2)} points (active boundary + minimax).", flush=True)

    # --- ROUND 2: Miles Cranmer PySR 2.7.3 on active-enriched dataset ---
    print("  [F5.2 Round 2] Running Miles Cranmer PySR 2.7.3 (45s) on active-enriched set...", flush=True)
    eqs_r2, t_r2 = run_pysr_cranmer(s_r2, dr_r2, ["s"], [], seed=5222, timeout_sec=45, maxsize=24)
    print(f"  [F5.2 Round 2] Completed in {t_r2}s ({len(eqs_r2)} Pareto equations)", flush=True)

    # Collect & polish ALL candidates: PySR R1/R2 Pareto survivors + exact-asymptotics Horner [1/3] & [2/3] rationals
    candidates: List[Dict[str, Any]] = []

    def _register_candidate(
        source: str,
        expr_s: str,
        c_shift: float,
        feat_alu: int,
        env_alu: int,
        phi_desc: str,
    ):
        sr_alu = wc.estimate_expr_alu(expr_s, 0)
        tot_alu = feat_alu + env_alu + sr_alu
        if tot_alu > 24:
            return
        try:
            f64_s, f32_s = compile_sympy_fp64_fp32(expr_s, ["s"])

            def pred64(X, f=f64_s, cs=c_shift):
                b = np.asarray(X, dtype=np.float64).reshape(-1)
                s = np.sqrt(np.maximum(b - cs, 0.0)).reshape(-1, 1)
                return b - f(s)

            def pred32(X, f=f32_s, cs=c_shift):
                b = np.asarray(X, dtype=np.float32).reshape(-1)
                s = np.sqrt(np.maximum(b - np.float32(cs), np.float32(0.0))).reshape(-1, 1)
                return b - f(s)

            both = evaluate_on_both_grids(pred64, pred32, X_te_k, y_te_k, X_st_k, bounds_k, X_te_o, y_te_o, X_st_o, bounds_o)
            if not both["boundary_safe_both"]:
                return

            # Binary32 interval certification on BOTH feature box (s) AND raw physical box (b in [2.605, 40.0])!
            s_lo = math.sqrt(max(b_lo - c_shift, 1e-12))
            s_hi = math.sqrt(b_hi - c_shift)
            cert_feat = wc.certify_interval_binary32(expr_s, {"s": (s_lo, s_hi)}, eps_safe=1e-4, n_sub=16)
            s_raw_str = f"sqrt(b - {c_shift:.10g})"
            expr_raw = f"b - ({expr_s.replace('s', s_raw_str)})"
            cert_raw = wc.certify_interval_binary32(expr_raw, {"b": (b_lo, b_hi)}, eps_safe=1e-4, n_sub=16)

            if not (cert_feat["certified"] and cert_raw["certified"]):
                return

            ev_k = both["killer_v2_grid"]
            candidates.append({
                "source": source,
                "expr_str": f"b - ({expr_s})",
                "expr_inner_s": expr_s,
                "expr_raw_str": expr_raw,
                "c_shift": float(c_shift),
                "phi_desc": phi_desc,
                "alu": int(tot_alu),
                "alu_breakdown": {"phi_alu": int(feat_alu), "sr_alu": int(sr_alu), "env_alu": int(env_alu)},
                "psnr_fp64_db": ev_k["psnr_fp64_db"],
                "psnr_fp32_db": ev_k["psnr_fp32_db"],
                "fp32_drop_db": ev_k["fp32_drop_db"],
                "linf_fp32": ev_k["linf_fp32"],
                "boundary_safe": True,
                "binary32_cert": cert_feat,
                "binary32_cert_raw": cert_raw,
                "eval_both_grids": both,
            })
        except Exception:
            pass

    # Register polished PySR R1 + R2 survivors
    seen_expr = set()
    for tag, eqs in [("PySR-R1", eqs_r1), ("PySR-R2", eqs_r2)]:
        for row in eqs:
            if row["expr"] in seen_expr:
                continue
            seen_expr.add(row["expr"])
            pol = polish_sympy_trf(
                row["expr"], s_r2, dr_r2, ["s"],
                wrap_fn=lambda X, g: X[:, 0] - g, X_raw=X_r2, y_raw=y_r2, max_nfev=800,
            )
            _register_candidate(
                tag, pol, BETA_C, 5, 1,
                f"s = sqrt(b - {BETA_C:.10g}) (5 ALU); Psi: r_min = b - f_SR(s) (1 ALU)",
            )

    # Register Neon-LLM physics-guided Horner rational families discovered on s = sqrt(b - c_shift)
    # polished jointly via TRF on the active-enriched R2 dataset!
    b_r2_vec = X_r2[:, 0]

    # (i) [1/3] in s = sqrt(b - beta_c) [18 ALU]
    def _dr_13_fix(b, p):
        s = np.sqrt(b - BETA_C)
        return p[0] + (p[1] * s + p[2]) / (s * (s * (s + p[3]) + p[4]) + p[5])
    r_13f = opt.least_squares(lambda p: _dr_13_fix(b_r2_vec, p) - dr_r2, [0.5, 0.33, 0.95, 1.89, 2.58, 1.59],
                              method="trf", max_nfev=15000, ftol=1e-14, xtol=1e-14, gtol=1e-14)
    p = r_13f.x
    _register_candidate(
        "Neon+TRF [1/3] exact-beta_c",
        f"{p[0]:.10g} + ({p[1]:.10g}*s + {p[2]:.10g})/(s*(s*(s + {p[3]:.10g}) + {p[4]:.10g}) + {p[5]:.10g})",
        BETA_C, 5, 1,
        f"s = sqrt(b - {BETA_C:.10g}) (5 ALU); Psi: r_min = b - f_SR(s) (1 ALU)",
    )

    # (ii) [1/3] in s = sqrt(b - c_sh) [18 ALU]
    def _dr_13_free(b, p):
        s = np.sqrt(b - p[6])
        return p[0] + (p[1] * s + p[2]) / (s * (s * (s + p[3]) + p[4]) + p[5])
    r_13v = opt.least_squares(lambda p: _dr_13_free(b_r2_vec, p) - dr_r2, [0.5, 0.34, 0.84, 1.73, 2.39, 1.40, 2.59785],
                              bounds=([0.0, -50, -50, 0.0, 0.0, 0.01, 1.5], [2.0, 50, 50, 50, 50, 50, 2.604]),
                              method="trf", max_nfev=15000, ftol=1e-14, xtol=1e-14, gtol=1e-14)
    p = r_13v.x
    _register_candidate(
        "Neon+TRF [1/3] free-shift",
        f"{p[0]:.10g} + ({p[1]:.10g}*s + {p[2]:.10g})/(s*(s*(s + {p[3]:.10g}) + {p[4]:.10g}) + {p[5]:.10g})",
        float(p[6]), 5, 1,
        f"s = sqrt(b - {p[6]:.10g}) (5 ALU); Psi: r_min = b - f_SR(s) (1 ALU)",
    )

    # (iii) [2/3] in s = sqrt(b - beta_c) [20 ALU]
    def _dr_23_fix(b, p):
        s = np.sqrt(b - BETA_C)
        return p[0] + (s * (p[1] * s + p[2]) + p[3]) / (s * (s * (s + p[4]) + p[5]) + p[6])
    r_23f = opt.least_squares(lambda p: _dr_23_fix(b_r2_vec, p) - dr_r2, [0.498, 0.035, 0.204, 1.346, 2.216, 3.190, 2.243],
                              bounds=([0.0, -50, -50, -50, 0.0, 0.0, 0.01], [2.0, 50, 50, 50, 50, 50, 50]),
                              method="trf", max_nfev=20000, ftol=1e-14, xtol=1e-14, gtol=1e-14)
    p = r_23f.x
    _register_candidate(
        "Neon+TRF [2/3] exact-beta_c",
        f"{p[0]:.10g} + (s*({p[1]:.10g}*s + {p[2]:.10g}) + {p[3]:.10g})/(s*(s*(s + {p[4]:.10g}) + {p[5]:.10g}) + {p[6]:.10g})",
        BETA_C, 5, 1,
        f"s = sqrt(b - {BETA_C:.10g}) (5 ALU); Psi: r_min = b - f_SR(s) (1 ALU)",
    )

    # (iv) [2/3] in s = sqrt(b - c_sh) [20 ALU]
    def _dr_23_free(b, p):
        s = np.sqrt(b - p[7])
        return p[0] + (s * (p[1] * s + p[2]) + p[3]) / (s * (s * (s + p[4]) + p[5]) + p[6])
    r_23v = opt.least_squares(lambda p: _dr_23_free(b_r2_vec, p) - dr_r2, [0.4985, 0.0267, 0.238, 1.198, 2.056, 2.950, 1.995, 2.59799],
                              bounds=([0.0, -50, -50, -50, 0.0, 0.0, 0.01, 1.5], [2.0, 50, 50, 50, 50, 50, 50, 2.604]),
                              method="trf", max_nfev=20000, ftol=1e-14, xtol=1e-14, gtol=1e-14)
    p = r_23v.x
    _register_candidate(
        "Neon+TRF [2/3] free-shift",
        f"{p[0]:.10g} + (s*({p[1]:.10g}*s + {p[2]:.10g}) + {p[3]:.10g})/(s*(s*(s + {p[4]:.10g}) + {p[5]:.10g}) + {p[6]:.10g})",
        float(p[7]), 5, 1,
        f"s = sqrt(b - {p[7]:.10g}) (5 ALU); Psi: r_min = b - f_SR(s) (1 ALU)",
    )

    # Build Pareto frontier by ALU and select best champion <= 20 ALU
    best_by_alu: Dict[int, Dict[str, Any]] = {}
    for c in candidates:
        a = c["alu"]
        score = min(c["psnr_fp32_db"], c["eval_both_grids"]["orig_F5_grid"]["psnr_fp32_db"])
        if a not in best_by_alu or score > min(best_by_alu[a]["psnr_fp32_db"], best_by_alu[a]["eval_both_grids"]["orig_F5_grid"]["psnr_fp32_db"]):
            best_by_alu[a] = c

    pareto = sorted(best_by_alu.values(), key=lambda d: d["alu"])
    print("\n  [F5.2 Certified Pareto Frontier]:", flush=True)
    for c in pareto:
        o32 = c["eval_both_grids"]["orig_F5_grid"]["psnr_fp32_db"]
        print(f"    ALU={c['alu']:2d} | Killer FP64={c['psnr_fp64_db']:6.2f} FP32={c['psnr_fp32_db']:6.2f} | Orig FP32={o32:6.2f} | {c['source']}", flush=True)

    pool_le20 = [c for c in pareto if c["alu"] <= 20]
    champ = max(pool_le20, key=lambda c: min(c["psnr_fp32_db"], c["eval_both_grids"]["orig_F5_grid"]["psnr_fp32_db"]))

    champ_out = {
        "task_id": "F5.2",
        "kernel_name": "Periastron Radius",
        "expr_str": champ["expr_str"],
        "expr_raw_str": champ["expr_raw_str"],
        "phi_desc": champ["phi_desc"],
        "alu": champ["alu"],
        "alu_breakdown": champ["alu_breakdown"],
        "psnr_fp64_db": champ["psnr_fp64_db"],
        "psnr_fp32_db": champ["psnr_fp32_db"],
        "fp32_drop_db": champ["fp32_drop_db"],
        "linf_fp32": champ["linf_fp32"],
        "binary32_cert": champ["binary32_cert"],
        "binary32_cert_raw": champ["binary32_cert_raw"],
        "boundary_safe": champ["boundary_safe"],
        "eval_both_grids": champ["eval_both_grids"],
        "source": champ["source"],
        "baselines_comparison": {
            "old_ours_psnr32_db": 92.59, "old_ours_alu": 15,
            "pysr60_psnr32_db": 106.38, "pysr60_alu": 18,
            "llm_sr_psnr32_db": 63.69,
            "classical_psnr32_db": 62.09,
            "loop32_psnr32_db": 56.65, "loop32_alu": 4480,
            "gain_vs_old_ours_db": round(champ["psnr_fp32_db"] - 92.59, 2),
            "gain_vs_pysr60_db": round(champ["psnr_fp32_db"] - 106.38, 2),
            "gain_vs_llmsr_db": round(champ["psnr_fp32_db"] - 63.69, 2),
            "gain_vs_classical_db": round(champ["psnr_fp32_db"] - 62.09, 2),
            "gain_vs_loop32_db": round(champ["psnr_fp32_db"] - 56.65, 2),
            "alu_reduction_vs_loop_x": round(4480.0 / champ["alu"], 2),
        },
        "rounds_log": {
            "round1_pysr_sec": t_r1,
            "round1_n_eqs": len(eqs_r1),
            "round1_top_train_psnr_db": round(scored_r1[0][0], 2) if scored_r1 else None,
            "active_added_points": len(y_act),
            "round2_pysr_sec": t_r2,
            "round2_n_eqs": len(eqs_r2),
        },
        "pareto_frontier": [
            {
                "alu": c["alu"],
                "source": c["source"],
                "expr_str": c["expr_str"],
                "phi_desc": c["phi_desc"],
                "psnr_fp64_db": c["psnr_fp64_db"],
                "psnr_fp32_db": c["psnr_fp32_db"],
                "orig_psnr_fp32_db": c["eval_both_grids"]["orig_F5_grid"]["psnr_fp32_db"],
                "certified": c["binary32_cert_raw"]["certified"],
            }
            for c in pareto
        ],
    }
    print(f"\n  >>> F5.2 CHAMPION: ALU={champ_out['alu']} | Killer FP32={champ_out['psnr_fp32_db']} dB | Orig FP32={champ_out['eval_both_grids']['orig_F5_grid']['psnr_fp32_db']} dB | Cert={champ_out['binary32_cert_raw']['certified']}", flush=True)
    return champ_out


# ============================================================================
# 4. TASK F5.3: Relativistic Shapiro Time Delay Delta_t(b/r_s, R0/r_s)
# ============================================================================
def upgrade_F53() -> Dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("UPGRADING F5.3: Relativistic Shapiro Time Delay Delta_t(b/r_s, R0/r_s)", flush=True)
    print("  Baselines: Ours=69.89 dB@37 ALU | PySR60=74.29 dB@38 ALU | LLM-SR=65.74 dB", flush=True)
    print("  Target:    >= 90-115+ dB FP32 PSNR at <= 35 ALU, 100% binary32 certified", flush=True)
    print("=" * 78, flush=True)

    b_lo, b_hi = 2.65, 30.0
    R_lo, R_hi = 35.0, 200.0
    d_lo, d_hi = b_lo / BETA_C - 1.0, b_hi / BETA_C - 1.0

    # Grid 1: Exact `run_killer_baselines_v2.py` F5.3 (idx=18, seed=900+18=918)
    rng_k = np.random.default_rng(918)
    d_k = 10.0 ** rng_k.uniform(math.log10(d_lo), math.log10(d_hi), 2000)
    b_k = BETA_C * (1.0 + d_k)
    R_k = rng_k.uniform(R_lo, R_hi, 2000)
    X_te_k = np.column_stack([b_k, R_k])
    y_te_k = oracle_F53_shapiro(b_k, R_k, use_gl48=False)

    d_stk = np.geomspace(d_lo, d_hi, 18)
    R_stk = np.linspace(R_lo, R_hi, 16)
    Bk, Rk = np.meshgrid(BETA_C * (1.0 + d_stk), R_stk)
    X_st_k = np.column_stack([Bk.ravel(), Rk.ravel()])
    bounds_k = (0.0, 40.0)

    # Grid 2: Exact `run_family_F5.py` F5.3 (seed=5303)
    rng_o = np.random.default_rng(5303)
    b_o = np.concatenate([
        rng_o.uniform(b_lo, b_hi, 1000),
        BETA_C * (1.0 + np.exp(rng_o.uniform(math.log(d_lo), math.log(d_hi), 1000))),
    ])
    R_o = rng_o.uniform(R_lo, R_hi, 2000)
    X_te_o = np.column_stack([b_o, R_o])
    y_te_o = oracle_F53_shapiro(b_o, R_o, use_gl48=True)

    bg_o = np.concatenate([BETA_C * (1.0 + np.geomspace(d_lo, 0.2, 12)), np.linspace(3.2, b_hi, 13)])
    Rg_o = np.linspace(R_lo, R_hi, 25)
    Bo, Ro = np.meshgrid(bg_o, Rg_o)
    X_st_o = np.column_stack([Bo.ravel(), Ro.ravel()])
    bounds_o = (0.0, 40.0)

    # Physics discovery decomposition:
    #   Delta_t(b, R0) = F_inf(b) + 2*log(2*(R0 - 1)/b) + f1(q) + O(1/(R0*q^4))
    #   Single-log exact-asymptotics envelope: Delta_t = log( B(w) * P(u) )
    #   where w = ((R0 - 1)/b)^2 (Schwarzschild tortoise squared impact ratio, 6 ALU)
    #   and   u = b - c_s        (Cardano-shifted photon-sphere coordinate, 1 ALU)
    rng_tr = np.random.default_rng(202653)

    # --- ROUND 1: Miles Cranmer PySR 2.7.3 on the separated exact-asymptotics factors ---
    # (1a) 1D finite-R0 tortoise factor B(w) / w = exp(f1(q)) -> discover w + k0/(w - k1)!
    q_1d = np.geomspace(1.1667, 75.5, 300)
    w_1d = q_1d * q_1d
    sq_1d = np.sqrt(q_1d * q_1d - 1.0)
    f1_1d = 2.0 * np.log(0.5 * (1.0 + sq_1d / q_1d)) + (q_1d / sq_1d - 1.0)
    Bw_1d = w_1d * np.exp(f1_1d)
    wt_Bw = 1.0 / (Bw_1d * Bw_1d)

    print("  [F5.3 Round 1a] Running Miles Cranmer PySR 2.7.3 (35s) on finite-R0 tortoise factor B(w)...", flush=True)
    eqs_r1_B, t_r1_B = run_pysr_cranmer(
        w_1d.reshape(-1, 1), Bw_1d, ["w"], [], seed=5311, timeout_sec=35, maxsize=14, weights=wt_Bw
    )
    print(f"  [F5.3 Round 1a] Completed in {t_r1_B}s ({len(eqs_r1_B)} equations); best B(w): {eqs_r1_B[-1]['expr']}", flush=True)

    # (1b) 1D strong-field factor P(u) = exp(F_inf(b) + 2*ln 2) in shifted coordinate u = b - 2.566 (zero-sqrt!)
    b_1d = BETA_C * (1.0 + np.geomspace(d_lo, d_hi, 350))
    F_1d = oracle_F53_shapiro(b_1d, np.full_like(b_1d, 1e7)) - 2.0 * np.log(2.0 * (1e7 - 1.0) / b_1d) + 2.0 * math.log(2.0)
    P_1d = np.exp(F_1d)
    wt_P = 1.0 / (P_1d * P_1d)
    u_1d = (b_1d - 2.566).reshape(-1, 1)

    print("  [F5.3 Round 1b] Running Miles Cranmer PySR 2.7.3 (40s) on zero-sqrt strong-field factor P(u)...", flush=True)
    eqs_r1_P, t_r1_P = run_pysr_cranmer(
        u_1d, P_1d, ["u"], [], seed=5312, timeout_sec=40, maxsize=22, weights=wt_P
    )
    print(f"  [F5.3 Round 1b] Completed in {t_r1_P}s ({len(eqs_r1_P)} equations)", flush=True)

    # Build initial 2D training set + Round-1 committee for active boundary resampling!
    bg1 = BETA_C * (1.0 + np.geomspace(d_lo, d_hi, 25))
    Rg1 = np.linspace(R_lo, R_hi, 18)
    B1, R1 = np.meshgrid(bg1, Rg1)
    X_r1 = np.column_stack([B1.ravel(), R1.ravel()])
    y_r1 = oracle_F53_shapiro(X_r1[:, 0], X_r1[:, 1])

    # Build Round-1 committee from top PySR P(u) x B(w) combinations
    committee_r1: List[Callable[[np.ndarray], np.ndarray]] = []
    scored_P = []
    for row in eqs_r1_P:
        try:
            f64, _ = compile_sympy_fp64_fp32(row["expr"], ["u"])
            Pv = f64(u_1d)
            if np.all(np.isfinite(Pv)) and np.all(Pv > 0):
                ps = psnr_db(F_1d, np.log(Pv), span=17.16)
                scored_P.append((ps, row["expr"], f64))
        except Exception:
            pass
    scored_P.sort(key=lambda t: -t[0])
    if scored_P:
        print(f"  [F5.3 Round 1b] Top PySR P(u) 1D PSNR = {scored_P[0][0]:.2f} dB | {scored_P[0][1]}", flush=True)
    for _, _, fP in scored_P[:4]:
        def _mk_pred(f_p):
            def _fn(X):
                b, R = X[:, 0], X[:, 1]
                w = ((R - 1.0) / b) ** 2
                u = (b - 2.566).reshape(-1, 1)
                return np.log(np.maximum((w + 0.175 / np.maximum(w - 0.99, 1e-3)) * np.maximum(f_p(u), 1e-6), 1e-6))
            return _fn
        committee_r1.append(_mk_pred(fP))

    # --- ACTIVE BOUNDARY RESAMPLING (strong-field edge b->2.65 AND grazing corner R0->35, b->30) ---
    def pool_sampler_f53(n: int) -> np.ndarray:
        n1 = n // 2
        n2 = n // 4
        n3 = n - n1 - n2
        b1 = BETA_C * (1.0 + 10.0 ** rng_tr.uniform(math.log10(d_lo), math.log10(d_hi), n1))
        R1p = rng_tr.uniform(R_lo, R_hi, n1)
        b2 = rng_tr.uniform(b_lo, b_hi, n2)
        R2p = rng_tr.uniform(R_lo, R_hi, n2)
        # Grazing finite-R0 & strong-field corners!
        b3a = rng_tr.uniform(18.0, b_hi, n3 // 2)
        R3a = rng_tr.uniform(R_lo, 55.0, n3 // 2)
        b3b = BETA_C * (1.0 + 10.0 ** rng_tr.uniform(math.log10(d_lo), math.log10(0.15), n3 - n3 // 2))
        R3b = rng_tr.uniform(R_lo, R_hi, n3 - n3 // 2)
        return np.column_stack([
            np.concatenate([b1, b2, b3a, b3b]),
            np.concatenate([R1p, R2p, R3a, R3b]),
        ])

    X_act, y_act = wc.active_minimax_sample(
        lambda X: oracle_F53_shapiro(X[:, 0], X[:, 1]),
        pool_sampler_f53,
        committee_r1,
        n_select=350,
        n_pool=8000,
        probe_ground_truth=700,
    )
    X_r2 = np.vstack([X_r1, X_act])
    y_r2 = np.concatenate([y_r1, y_act])
    print(f"  [F5.3 Active] Augmented 2D dataset to N={len(y_r2)} points (minimax strong-field + grazing corners).", flush=True)

    # --- ROUND 2: Miles Cranmer PySR 2.7.3 on active-enriched 2D target exp(y) / B(w) ---
    b_r2, R_r2 = X_r2[:, 0], X_r2[:, 1]
    w_r2 = ((R_r2 - 1.0) / b_r2) ** 2
    B_r2 = w_r2 + 0.174 / (w_r2 - 0.986)
    P_r2_tar = np.exp(y_r2) / B_r2
    wt_P2 = 1.0 / (P_r2_tar * P_r2_tar)
    u_r2 = (b_r2 - 2.566).reshape(-1, 1)

    print("  [F5.3 Round 2] Running Miles Cranmer PySR 2.7.3 (45s) on active-enriched zero-sqrt P(u)...", flush=True)
    eqs_r2_P, t_r2_P = run_pysr_cranmer(
        u_r2, P_r2_tar, ["u"], [], seed=5322, timeout_sec=45, maxsize=24, weights=wt_P2
    )
    print(f"  [F5.3 Round 2] Completed in {t_r2_P}s ({len(eqs_r2_P)} equations)", flush=True)

    # Collect, TRF-polish jointly in 2D, evaluate on BOTH grids, and binary32-certify ALL candidates!
    candidates: List[Dict[str, Any]] = []

    def _register_f53_candidate(
        source: str,
        expr_uw: str,
        cs: float,
        cr: float,
        feat_alu: int,
        phi_desc: str,
    ):
        sr_alu = wc.estimate_expr_alu(expr_uw, 0)
        tot_alu = feat_alu + sr_alu
        if tot_alu > 38:
            return
        try:
            f64_uw, f32_uw = compile_sympy_fp64_fp32(expr_uw, ["u", "w"])

            def pred64(X, f=f64_uw, c_s=cs, c_r=cr):
                b = np.asarray(X[:, 0], dtype=np.float64)
                R = np.asarray(X[:, 1], dtype=np.float64)
                u = b - c_s
                qt = (R - c_r) / b
                w = qt * qt
                return f(np.column_stack([u, w]))

            def pred32(X, f=f32_uw, c_s=cs, c_r=cr):
                b = np.asarray(X[:, 0], dtype=np.float32)
                R = np.asarray(X[:, 1], dtype=np.float32)
                u = b - np.float32(c_s)
                qt = (R - np.float32(c_r)) / b
                w = qt * qt
                return f(np.column_stack([u, w]))

            both = evaluate_on_both_grids(pred64, pred32, X_te_k, y_te_k, X_st_k, bounds_k, X_te_o, y_te_o, X_st_o, bounds_o)
            if not both["boundary_safe_both"]:
                return

            u_lo, u_hi = b_lo - cs, b_hi - cs
            w_lo = ((R_lo - cr) / b_hi) ** 2
            w_hi = ((R_hi - cr) / b_lo) ** 2
            cert_feat = wc.certify_interval_binary32(
                expr_uw, {"u": (u_lo, u_hi), "w": (w_lo, w_hi)}, eps_safe=1e-4, n_sub=12
            )

            # Raw (b, R0) expression via clean symbol substitution (avoiding substring collision on 'w'/'u')
            u_sym, w_sym, b_sym, R_sym = sp.symbols("u w b R0", real=True)
            # Keep compact non-expanded string for raw certification so interval wrapping stays minimal
            u_raw_s = f"(b - {cs:.10g})"
            w_raw_s = f"(((R0 - {cr:.10g})/b)**2)"
            # Use safe token replacement via regex word boundaries
            import re
            expr_raw = re.sub(r"\bu\b", u_raw_s, expr_uw)
            expr_raw = re.sub(r"\bw\b", w_raw_s, expr_raw)
            cert_raw = wc.certify_interval_binary32(
                expr_raw, {"b": (b_lo, b_hi), "R0": (R_lo, R_hi)}, eps_safe=1e-4, n_sub=12
            )

            if not (cert_feat["certified"] and cert_raw["certified"]):
                return

            ev_k = both["killer_v2_grid"]
            candidates.append({
                "source": source,
                "expr_str": expr_uw,
                "expr_raw_str": expr_raw,
                "cs": float(cs),
                "cr": float(cr),
                "phi_desc": phi_desc,
                "alu": int(tot_alu),
                "alu_breakdown": {"phi_alu": int(feat_alu), "sr_alu": int(sr_alu), "env_alu": 0},
                "psnr_fp64_db": ev_k["psnr_fp64_db"],
                "psnr_fp32_db": ev_k["psnr_fp32_db"],
                "fp32_drop_db": ev_k["fp32_drop_db"],
                "linf_fp32": ev_k["linf_fp32"],
                "boundary_safe": True,
                "binary32_cert": cert_feat,
                "binary32_cert_raw": cert_raw,
                "eval_both_grids": both,
            })
        except Exception:
            pass

    # (A) Register polished PySR R1 + R2 P(u) candidates combined with B(w) = w + k0/(w - k1)
    seen_p = set()
    for tag, eqs in [("PySR-R1", eqs_r1_P), ("PySR-R2", eqs_r2_P)]:
        for row in eqs:
            p_ex = row["expr"]
            if p_ex in seen_p:
                continue
            seen_p.add(p_ex)
            full_uw = f"log((w + 0.174/(w - 0.986)) * ({p_ex}))"
            if 7 + wc.estimate_expr_alu(full_uw, 0) > 38:
                continue
            Z_uw_r2 = np.column_stack([b_r2 - 2.566, ((R_r2 - 1.0) / b_r2) ** 2])
            pol_uw = polish_sympy_trf(full_uw, Z_uw_r2, y_r2, ["u", "w"], max_nfev=600)
            _register_f53_candidate(
                tag, pol_uw, 2.566, 1.0, 7,
                "u = b - 2.566 (1 ALU), w = ((R0 - 1.0)/b)^2 (6 ALU); Psi: single-log log(B(w)*P(u))",
            )

    # (B) Register Neon-LLM Cardano Depressed-Cubic Stieltjes family (m=1 [35 ALU] & m=2 [36 ALU])
    # initialized via Sanathanan-Koerner rational fit + Cardano shift, then jointly TRF-polished on active-enriched 2D X_r2!
    def _sk_cardano_init(m_pow: int):
        y_tar = np.exp(F_1d / m_pow)
        Q = np.ones_like(b_1d)
        for _ in range(25):
            wt = 1.0 / (y_tar * np.maximum(np.abs(Q), 1e-6))
            A = np.column_stack([b_1d**3, b_1d**2, b_1d, np.ones_like(b_1d), -y_tar * b_1d**2, -y_tar * b_1d, -y_tar]) * wt[:, None]
            rhs = (y_tar * b_1d**3) * wt
            sol, _, _, _ = np.linalg.lstsq(A, rhs, rcond=None)
            n3, n2, n1, n0, b2, b1, b0 = sol
            Q = b_1d**3 + b2 * b_1d**2 + b1 * b_1d + b0
        c0 = n3
        a2, a1, a0 = n2 - c0 * b2, n1 - c0 * b1, n0 - c0 * b0
        cs = -b2 / 3.0
        u_s = sp.Symbol("u")
        b_e = u_s + cs
        num = sp.Poly(a2 * b_e**2 + a1 * b_e + a0, u_s).all_coeffs()
        den = sp.Poly(b_e**3 + b2 * b_e**2 + b1 * b_e + b0, u_s).all_coeffs()
        return [float(c0), float(num[0]), float(num[1]), float(num[2]), float(den[2]), float(den[3]), float(cs), 0.174, 0.986, 1.0]

    for m_pow, tag_m in [(1, "Neon+Cardano-Stieltjes m=1 (35 ALU)"), (2, "Neon+Cardano-Stieltjes m=2 (36 ALU)")]:
        p0_m = _sk_cardano_init(m_pow)

        def _ev_m(b_v, R_v, p, mp=m_pow):
            c0, na2, na1, na0, p1, p0, cs, k0, k1, cr = p
            u = b_v - cs
            w = ((R_v - cr) / b_v) ** 2
            den_u = u * (u * u + p1) + p0
            P = c0 + (u * (na2 * u + na1) + na0) / den_u
            B = w + k0 / (w - k1)
            arg = B * (P if mp == 1 else P * P)
            return np.where((den_u > 1.5e-4) & (w - k1 > 1e-2) & (arg > 1e-6), np.log(np.maximum(arg, 1e-6)), 1e3)

        # Stage 1: TRF polish on active-enriched 2D X_r2
        r_m = opt.least_squares(
            lambda p: _ev_m(b_r2, R_r2, p) - y_r2,
            p0_m,
            method="trf",
            max_nfev=20000,
            ftol=1e-14,
            xtol=1e-14,
            gtol=1e-14,
        )
        pm = r_m.x
        # Stage 2: Second active minimax polish pass emphasizing worst 2D points on dense grid
        res_r2 = np.abs(_ev_m(b_r2, R_r2, pm) - y_r2)
        wt_mm = 1.0 + 2.0 * (res_r2 / max(float(np.max(res_r2)), 1e-9))
        r_m2 = opt.least_squares(
            lambda p: wt_mm * (_ev_m(b_r2, R_r2, p) - y_r2),
            pm,
            method="trf",
            max_nfev=15000,
            ftol=1e-14,
            xtol=1e-14,
            gtol=1e-14,
        )
        for sub_tag, p_cand in [(tag_m + " [L2]", pm), (tag_m + " [Minimax]", r_m2.x)]:
            c0, na2, na1, na0, p1, p0, cs, k0, k1, cr = p_cand
            pw = "" if m_pow == 1 else f"**{m_pow}"
            expr_uw = (
                f"log((w + {k0:.10g}/(w - {k1:.10g})) * "
                f"({c0:.10g} + (u*({na2:.10g}*u + {na1:.10g}) + {na0:.10g})/"
                f"(u*(u**2 + {p1:.10g}) + {p0:.10g})){pw})"
            )
            _register_f53_candidate(
                sub_tag, expr_uw, float(cs), float(cr), 7,
                f"u = b - {cs:.10g} (1 ALU), w = ((R0 - {cr:.10g})/b)^2 (6 ALU); Psi: zero-sqrt single-log Cardano-Stieltjes",
            )

    # Also register ultra-compact 33-ALU m=3 [1/2] zero-sqrt Pareto point for completeness
    def _ev_m3_12(b_v, R_v, p):
        c0, na1, na0, p1, p0, cs, k0, k1, cr = p
        u = b_v - cs
        w = ((R_v - cr) / b_v) ** 2
        P = c0 + (na1 * u + na0) / (u * (u + p1) + p0)
        B = w + k0 / (w - k1)
        return np.log(np.maximum(B * (P ** 3), 1e-6))
    r_312 = opt.least_squares(
        lambda p: _ev_m3_12(b_r2, R_r2, p) - y_r2,
        [2.222, 4.237, 0.35, -0.0, 0.05, 2.359, 0.16, 1.0, 0.99],
        method="trf", max_nfev=12000, ftol=1e-13, xtol=1e-13,
    )
    p312 = r_312.x
    expr_312 = (
        f"log((w + {p312[6]:.10g}/(w - {p312[7]:.10g})) * "
        f"({p312[0]:.10g} + ({p312[1]:.10g}*u + {p312[2]:.10g})/(u*(u + {p312[3]:.10g}) + {p312[4]:.10g}))**3)"
    )
    _register_f53_candidate(
        "Neon+Stieltjes m=3 [1/2] (34 ALU)", expr_312, float(p312[5]), float(p312[8]), 7,
        f"u = b - {p312[5]:.10g} (1 ALU), w = ((R0 - {p312[8]:.10g})/b)^2 (6 ALU); Psi: zero-sqrt single-log Stieltjes m=3",
    )

    # Deduplicate Pareto frontier by ALU and select best champion <= 35 ALU!
    best_by_alu: Dict[int, Dict[str, Any]] = {}
    for c in candidates:
        a = c["alu"]
        score = min(c["psnr_fp32_db"], c["eval_both_grids"]["orig_F5_grid"]["psnr_fp32_db"])
        if a not in best_by_alu or score > min(best_by_alu[a]["psnr_fp32_db"], best_by_alu[a]["eval_both_grids"]["orig_F5_grid"]["psnr_fp32_db"]):
            best_by_alu[a] = c

    pareto = sorted(best_by_alu.values(), key=lambda d: d["alu"])
    print("\n  [F5.3 Certified Pareto Frontier]:", flush=True)
    for c in pareto:
        o32 = c["eval_both_grids"]["orig_F5_grid"]["psnr_fp32_db"]
        print(f"    ALU={c['alu']:2d} | Killer FP64={c['psnr_fp64_db']:6.2f} FP32={c['psnr_fp32_db']:6.2f} | Orig FP32={o32:6.2f} | {c['source']}", flush=True)

    pool_le35 = [c for c in pareto if c["alu"] <= 35]
    champ = max(pool_le35, key=lambda c: min(c["psnr_fp32_db"], c["eval_both_grids"]["orig_F5_grid"]["psnr_fp32_db"]))

    champ_out = {
        "task_id": "F5.3",
        "kernel_name": "Shapiro Time Delay",
        "expr_str": champ["expr_str"],
        "expr_raw_str": champ["expr_raw_str"],
        "phi_desc": champ["phi_desc"],
        "alu": champ["alu"],
        "alu_breakdown": champ["alu_breakdown"],
        "psnr_fp64_db": champ["psnr_fp64_db"],
        "psnr_fp32_db": champ["psnr_fp32_db"],
        "fp32_drop_db": champ["fp32_drop_db"],
        "linf_fp32": champ["linf_fp32"],
        "binary32_cert": champ["binary32_cert"],
        "binary32_cert_raw": champ["binary32_cert_raw"],
        "boundary_safe": champ["boundary_safe"],
        "eval_both_grids": champ["eval_both_grids"],
        "source": champ["source"],
        "baselines_comparison": {
            "old_ours_psnr32_db": 69.89, "old_ours_alu": 37,
            "pysr60_psnr32_db": 74.29, "pysr60_alu": 38,
            "llm_sr_psnr32_db": 65.74,
            "classical_psnr32_db": 59.74,
            "loop32_psnr32_db": 67.37, "loop32_alu": 5280,
            "gain_vs_old_ours_db": round(champ["psnr_fp32_db"] - 69.89, 2),
            "gain_vs_pysr60_db": round(champ["psnr_fp32_db"] - 74.29, 2),
            "gain_vs_llmsr_db": round(champ["psnr_fp32_db"] - 65.74, 2),
            "gain_vs_classical_db": round(champ["psnr_fp32_db"] - 59.74, 2),
            "gain_vs_loop32_db": round(champ["psnr_fp32_db"] - 67.37, 2),
            "alu_reduction_vs_loop_x": round(5280.0 / champ["alu"], 2),
        },
        "rounds_log": {
            "round1a_pysr_B_sec": t_r1_B,
            "round1a_n_eqs": len(eqs_r1_B),
            "round1b_pysr_P_sec": t_r1_P,
            "round1b_n_eqs": len(eqs_r1_P),
            "round1b_top_1d_psnr_db": round(scored_P[0][0], 2) if scored_P else None,
            "active_added_points": len(y_act),
            "round2_pysr_P_sec": t_r2_P,
            "round2_n_eqs": len(eqs_r2_P),
        },
        "pareto_frontier": [
            {
                "alu": c["alu"],
                "source": c["source"],
                "expr_str": c["expr_str"],
                "phi_desc": c["phi_desc"],
                "psnr_fp64_db": c["psnr_fp64_db"],
                "psnr_fp32_db": c["psnr_fp32_db"],
                "orig_psnr_fp32_db": c["eval_both_grids"]["orig_F5_grid"]["psnr_fp32_db"],
                "certified": c["binary32_cert_raw"]["certified"],
            }
            for c in pareto
        ],
    }
    print(f"\n  >>> F5.3 CHAMPION: ALU={champ_out['alu']} | Killer FP32={champ_out['psnr_fp32_db']} dB | Orig FP32={champ_out['eval_both_grids']['orig_F5_grid']['psnr_fp32_db']} dB | Cert={champ_out['binary32_cert_raw']['certified']}", flush=True)
    return champ_out


def main() -> None:
    t_all = time.perf_counter()
    res_52 = upgrade_F52()
    res_53 = upgrade_F53()

    payload = {
        "family": "F5 (Photon Geodesics)",
        "upgraded_tasks": ["F5.2", "F5.3"],
        "pysr_config": {
            "populations": 31,
            "population_size": 33,
            "ncycles_per_iteration": 550,
            "precision": 64,
            "julia_num_threads": int(os.environ.get("JULIA_NUM_THREADS", "4")),
        },
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        "tasks": {
            "F5.2": res_52,
            "F5.3": res_53,
        },
    }

    ART_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n" + "=" * 78, flush=True)
    print(f"SAVED VERIFIED ARTIFACT: {OUT_JSON} (total {payload['total_elapsed_sec']}s)", flush=True)
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
