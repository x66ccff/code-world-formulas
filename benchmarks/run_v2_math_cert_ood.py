"""
Step 1 Verification Suite:
  1. IEEE-754 Binary32 Outward-Rounded Interval Certification (`certify_interval_binary32`)
     on our 4 flagship formulas (F1.1 upgraded Airy, F2.1 Snell, F3.1 Ozone chord poly,
     F5.1 upgraded Schwarzschild) + 32-kernel pole/overflow safety audit across all methods.
  2. Upgraded Exact-Asymptotics Flagship Formulas:
     - F1.1 Airy Dispersion: Option B (Zero-Transcendental Hunt-Opt, 27 ALU) &
       Option A (Exact-Exp [3/2], 35 ALU) vs Guo (2002), Fenton-McKee (1990),
       Hunt (1979) 6th-order Pade, and Old Eq. (7) on BOTH F1.1 benchmark grid AND x in [1e-6, 200].
     - F5.1 Schwarzschild Photon Deflection: GR-Fix3 (Exact Bozza SDL + Exact Einstein 1PN, 25 ALU)
       vs Beloborodov (2002), Poutanen (2020), Bozza (2002) pure SDL, and Old Eq. (10)
       against exact Darwin elliptic integral on canonical beta in [2.605, 40.0].
     - Fig. B1a Snell Quartic verbatim 3-step Newton code vs Eq. (8) on (R,H,D,eta)=(1,2,1,1.333)
       and full canonical grid.
  3. True Out-of-Box Extrapolation + Invariance-Preserving Constant Transfer:
     - Part A (Table 6 upgrade): Snell eta in {1.10, 1.31, 1.333, 1.52, 1.77, 2.42} &
       Planet Sky (Earth, Mars, Titan puffy atmosphere RE=2575, h_oz=120, dh=80, R/dh=32.2)
       comparing Loop, Raw SR (trained on Earth/water), LLM-SR (trained on Earth/water), and Ours.
     - Part B (True Out-of-Box Asymptotic Extrapolation):
       * Schwarzschild: GR-Fix3 vs Old Eq. 10 vs AAA([1e-2, 10]) vs LLM-SR on
         d in [1e-5, 1e-2] (ultra-strong) and d in [10, 1000] (far weak).
       * Airy: Option B & Option A vs Old Eq. 7 vs AAA([0.2, 5]) vs Hunt 1979 on
         x in [1e-4, 0.2] (ultra-shallow) and x in [5, 1000] (deep water).
       * Snell TIR Knee: train strictly on s in [0, 0.7], test strictly outside on s in (0.7, 0.999].

Outputs: artifacts/results_v2_math_cert_ood.json
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import scipy.interpolate as sp_interp
import scipy.optimize as opt
import scipy.special as sp_spec
import sympy as sp

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "code-supp"
ART = ROOT / "artifacts"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import worldloop_core as wc  # noqa: E402

G_AIRY = 9.81
BETA_C = 1.5 * math.sqrt(3.0)
INV_BETA_C = 2.0 / (3.0 * math.sqrt(3.0))
B_BAR_BOZZA = math.log(216.0 * (7.0 - 4.0 * math.sqrt(3.0))) - math.pi  # -0.4002300398...
EXP_B_BAR = math.exp(B_BAR_BOZZA)                                        #  0.6701658635...
A_REM_GR = 2.0 / BETA_C - EXP_B_BAR                                      #  0.0996344954...


# ============================================================================
# Exact Physical Oracles (fp64 machine precision ~1e-15)
# ============================================================================
def solve_airy_exact(x: np.ndarray) -> np.ndarray:
    """Exact converged root y > 0 of y * tanh(y) = x to fp64 machine precision."""
    x = np.asarray(x, dtype=np.float64)
    y = np.maximum(x, np.sqrt(np.maximum(x, 1e-30)))
    for _ in range(80):
        t = np.tanh(y)
        f = y * t - x
        df = t + y * (1.0 - t * t)
        step = f / df
        y = y - step
        if float(np.max(np.abs(step))) < 1e-15:
            break
    return y


def cubic_roots_u(beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact real roots u1 < 0 < u2 < 2/3 < u3 < 1 of u^3 - u^2 + beta^-2 = 0."""
    b = np.asarray(beta, dtype=np.float64)
    arg = np.clip(1.0 - 2.0 * (BETA_C / b) ** 2, -1.0, 1.0)
    phi = np.arccos(arg) / 3.0
    u3 = (1.0 + 2.0 * np.cos(phi)) / 3.0
    u1 = (1.0 + 2.0 * np.cos(phi + 2.0 * math.pi / 3.0)) / 3.0
    u2 = (1.0 + 2.0 * np.cos(phi + 4.0 * math.pi / 3.0)) / 3.0
    inv_b2 = 1.0 / (b * b)
    for u in (u1, u2, u3):
        for _ in range(6):
            f = u * u * (u - 1.0) + inv_b2
            df = 3.0 * u * u - 2.0 * u
            u -= f / df
    return u1, u2, u3


def oracle_schwarzschild_dphi(beta: np.ndarray) -> np.ndarray:
    """Exact Darwin elliptic-integral photon deflection angle Delta_phi(beta) for r_s = 1."""
    b = np.asarray(beta, dtype=np.float64).reshape(-1)
    u1, u2, u3 = cubic_roots_u(b)
    m = (u2 - u1) / (u3 - u1)
    phi0 = np.arcsin(np.sqrt(np.clip(-u1 / (u2 - u1), 0.0, 1.0)))
    K = sp_spec.ellipk(m)
    F0 = sp_spec.ellipkinc(phi0, m)
    return 4.0 / np.sqrt(u3 - u1) * (K - F0) - math.pi


def snell_quartic_exact_r(R: np.ndarray, H: np.ndarray, D: np.ndarray, eta: np.ndarray, n_iter: int = 80) -> np.ndarray:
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


def exact_arsinh_seg_fp64(a, b, p2, Rk, sign_h, dh):
    L = b - a
    p = np.sqrt(np.maximum(0.0, p2))
    ra = np.sqrt(p2 + a * a)
    rb = np.sqrt(p2 + b * b)
    with np.errstate(divide="ignore", invalid="ignore"):
        term_p = np.where(
            p > 1e-12,
            0.5 * p2 * (np.arcsinh(b / np.maximum(p, 1e-30)) - np.arcsinh(a / np.maximum(p, 1e-30))),
            0.0,
        )
    int_r = 0.5 * (b * rb - a * ra) + term_p
    val = sign_h * (int_r - Rk * L) / dh
    return np.where(L > 0.0, val, 0.0)


def exact_ozone_fp64(h0, mu, h_oz=25.0, dh=15.0, RE=6360.0):
    h0 = np.asarray(h0, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    h_lo, h_mid, h_hi = h_oz - dh, h_oz, h_oz + dh
    r0 = RE + h0
    u0 = r0 * mu
    w_lo = np.sqrt(np.maximum(0.0, u0 * u0 + (h_lo - h0) * (2.0 * RE + h_lo + h0)))
    w_mid = np.sqrt(np.maximum(0.0, u0 * u0 + (h_mid - h0) * (2.0 * RE + h_mid + h0)))
    w_hi = np.sqrt(np.maximum(0.0, u0 * u0 + (h_hi - h0) * (2.0 * RE + h_hi + h0)))
    p2 = np.maximum(0.0, r0 * r0 * (1.0 - mu * mu))
    R_lo, R_hi = RE + h_lo, RE + h_hi
    total = np.zeros_like(u0, dtype=np.float64)
    for left, right, sgn, Rk in (
        (-w_hi, -w_mid, -1.0, R_hi),
        (-w_mid, -w_lo, +1.0, R_lo),
        (w_lo, w_mid, +1.0, R_lo),
        (w_mid, w_hi, -1.0, R_hi),
    ):
        a = np.maximum(u0, left)
        b = np.maximum(a, right)
        total += exact_arsinh_seg_fp64(a, b, p2, Rk, sgn, dh)
    return total


def ozone_shader_loop(h0, mu, n_steps=12, RE=6360.0, RA=6420.0, h_oz=25.0, dh=15.0, quadratic=True):
    h0 = np.asarray(h0, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    r0 = RE + h0
    b_dot = r0 * mu
    D = b_dot * b_dot - r0 * r0 + RA * RA
    L = np.where(D < 0.0, 0.0, -b_dot + np.sqrt(np.maximum(D, 0.0)))
    od = np.zeros_like(L)
    a = np.zeros_like(L)
    for i in range(1, n_steps + 1):
        frac = i / float(n_steps)
        b = (frac * frac) * L if quadratic else frac * L
        smid = 0.5 * (a + b)
        h = np.sqrt(r0 * r0 + 2.0 * r0 * mu * smid + smid * smid) - RE
        od += np.maximum(0.0, 1.0 - np.abs(h - h_oz) / dh) * (b - a)
        a = b
    return od


# ============================================================================
# Metric Helper
# ============================================================================
def compute_metrics(
    y_true: np.ndarray,
    y_pred64: np.ndarray,
    y_pred32: Optional[np.ndarray] = None,
    data_range: Optional[float] = None,
) -> Dict[str, Any]:
    y_t = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p64 = np.asarray(y_pred64, dtype=np.float64).reshape(-1)
    rng = float(data_range if data_range is not None else (np.max(y_t) - np.min(y_t)))
    finite64 = np.isfinite(p64)
    nan_inf_rate64 = float(1.0 - np.mean(finite64))
    if not np.all(finite64):
        return {
            "finite": False,
            "nan_inf_rate_fp64": round(nan_inf_rate64, 6),
            "psnr_fp64_db": None,
            "psnr_fp32_db": None,
            "rmse_fp64": None,
            "linf_fp64": None,
            "max_rel_err_fp64": None,
            "mean_rel_err_fp64": None,
        }
    err64 = np.abs(y_t - p64)
    rmse64 = float(np.sqrt(np.mean(err64 ** 2)))
    linf64 = float(np.max(err64))
    psnr64 = float(20.0 * math.log10(max(rng, 1e-12) / max(rmse64, 1e-15)))
    rel64 = err64 / np.maximum(np.abs(y_t), 1e-15)
    max_rel64 = float(np.max(rel64))
    mean_rel64 = float(np.mean(rel64))

    out = {
        "finite": True,
        "nan_inf_rate_fp64": 0.0,
        "psnr_fp64_db": round(psnr64, 2),
        "rmse_fp64": rmse64,
        "linf_fp64": linf64,
        "max_rel_err_fp64": max_rel64,
        "mean_rel_err_fp64": mean_rel64,
    }
    if y_pred32 is not None:
        p32 = np.asarray(y_pred32, dtype=np.float32).astype(np.float64).reshape(-1)
        finite32 = np.isfinite(p32)
        if not np.all(finite32):
            out["finite_fp32"] = False
            out["nan_inf_rate_fp32"] = round(float(1.0 - np.mean(finite32)), 6)
            out["psnr_fp32_db"] = None
            out["linf_fp32"] = None
            out["max_rel_err_fp32"] = None
        else:
            err32 = np.abs(y_t - p32)
            rmse32 = float(np.sqrt(np.mean(err32 ** 2)))
            linf32 = float(np.max(err32))
            psnr32 = float(20.0 * math.log10(max(rng, 1e-12) / max(rmse32, 1e-15)))
            rel32 = err32 / np.maximum(np.abs(y_t), 1e-15)
            out["finite_fp32"] = True
            out["nan_inf_rate_fp32"] = 0.0
            out["psnr_fp32_db"] = round(psnr32, 2)
            out["rmse_fp32"] = rmse32
            out["linf_fp32"] = linf32
            out["max_rel_err_fp32"] = float(np.max(rel32))
            out["fp32_drop_db"] = round(psnr64 - psnr32, 2)
    return out


# ============================================================================
# DELIVERABLE 1: Binary32 Interval Certification & 32-Kernel Safety Audit
# ============================================================================
def run_deliverable_1() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("DELIVERABLE 1: Binary32 Interval Certification & 32-Kernel Safety Audit")
    print("=" * 78)

    # 1A. Certify 4 Flagship Formulas via certify_interval_binary32 (prec=24, +/-4 ULP)
    flagship_certs: Dict[str, Any] = {}

    f1_optB_expr = (
        "(1/h) * sqrt(x**2 + x / (1 + x*(2/3 + x*(0.3455009 + x*(0.1959019 "
        "+ x*(0.0431443 + 0.0249526*x**2))))))"
    )
    f1_optA_expr = (
        "(1/h) * sqrt(x**2 + x*exp(-2*x)*(1 + (0.0073402 + 4/3)*x "
        "+ 0.8493086*x**2 + 4*0.1042904*x**3) / (1 + 0.0073402*x + 0.1042904*x**2))"
    )
    f2_P_expr = "al*(al - 0.4870106)*4.9251738*(s - 0.19809926) + 0.55104655"
    f2_env_expr = (
        "1 / sqrt(u2 + ((1 - al) + al / (1 + u2 * (al*(al - 0.4870106)*4.9251738"
        "*((1 - 1/(1+u2)) - 0.19809926) + 0.55104655)))**2)"
    )
    f2_invL_expr = "1 / (eta*H + D)"
    f3_poly_expr = (
        "-0.01023865075*dD2 + (-0.003380399703*K + 0.01014108367*sD)"
        "*(K - 3.035971791*sD + 24.65140488) + 3.942604788e-8"
    )
    f5_grfix3_expr = (
        f"log(1 + {EXP_B_BAR:.10f}/d + ({A_REM_GR:.10f}*d + 0.0097248) "
        "/ (d**2 + 0.4298338*d + 0.0115343))"
    )

    specs = [
        ("F1.1_Airy_OptionB_canonical", f1_optB_expr, {"h": (0.1, 20.0), "x": (0.00163, 130.48)}, 1e-4, 8),
        ("F1.1_Airy_OptionB_extended", f1_optB_expr, {"h": (0.1, 20.0), "x": (1e-6, 200.0)}, 1e-4, 8),
        ("F1.1_Airy_OptionA_canonical", f1_optA_expr, {"h": (0.1, 20.0), "x": (0.00163, 130.48)}, 1e-4, 8),
        ("F1.1_Airy_OptionA_extended", f1_optA_expr, {"h": (0.1, 20.0), "x": (1e-6, 200.0)}, 1e-4, 8),
        ("F2.1_Snell_P_invariant", f2_P_expr, {"al": (0.0, 1.0), "s": (0.0, 1.0)}, 1e-4, 16),
        ("F2.1_Snell_invL_denom", f2_invL_expr, {"eta": (1.10, 2.50), "H": (0.02, 3.0), "D": (0.02, 3.0)}, 1e-4, 8),
        ("F2.1_Snell_full_envelope", f2_env_expr, {"al": (0.0, 1.0), "u2": (0.0, 4.0e5)}, 1e-4, 12),
        ("F3.1_Ozone_chord_poly_Earth_Mars_Titan", f3_poly_expr, {"sD": (0.0, 0.35), "K": (0.0, 0.35), "dD2": (0.0, 0.1225)}, 1e-4, 8),
        ("F5.1_Schwarzschild_GR_Fix3_canonical", f5_grfix3_expr, {"d": (2.605 * INV_BETA_C - 1.0, 40.0 * INV_BETA_C - 1.0)}, 1e-4, 8),
        ("F5.1_Schwarzschild_GR_Fix3_extended_ood", f5_grfix3_expr, {"d": (1e-5, 1000.0)}, 1e-6, 16),
    ]
    for name, expr, bnds, eps_s, ns in specs:
        res = wc.certify_interval_binary32(expr, bnds, eps_safe=eps_s, n_sub=ns, flt_max=3.4028235e38, ulp_widen=4)
        flagship_certs[name] = res
        print(
            f"  [{name:40s}] cert={str(res['certified']):5s} | "
            f"min_d={res['min_abs_denom']} | min_r={res['min_radicand']} | "
            f"min_l={res['min_log_arg']} | max_abs={res['max_abs_output']:.3e} | subs={res['subboxes_certified']}"
        )

    # 1B. Audit Pole / Overflow Safety Rates Across ALL 32 Kernels
    master = json.loads((ART / "master_paper_numbers.json").read_text(encoding="utf-8"))
    fam_data = {f"F{i}": json.loads((ART / f"results_F{i}.json").read_text(encoding="utf-8")) for i in range(1, 9)}

    # Per-task explicit variable domains for direct binary32 interval audit of saved Raw SR / LLM-SR formulas
    TASK_RAW_DOMAINS: Dict[str, Dict[str, Tuple[float, float]]] = {
        "F1.1": {"w": (0.4, 8.0), "h": (0.1, 20.0)},
        "F1.2": {"w": (0.4, 8.0), "h": (0.1, 20.0)},
        "F1.3": {"w": (0.4, 8.0), "h": (0.1, 20.0), "b": (0.0, 0.08)},
        "F1.4": {"w": (0.4, 8.0), "h": (0.1, 20.0)},
        "F2.1": {"R": (0.0, 12.0), "H": (0.02, 3.0), "D": (0.02, 3.0), "eta": (1.15, 2.45)},
        "F2.2": {"R": (0.0, 12.0), "H": (0.02, 3.0), "D": (0.02, 3.0), "eta": (1.15, 2.45)},
        "F2.3": {"b": (0.0, 0.98), "eta": (1.2, 1.8)},
        "F2.4": {"mu": (0.0, 1.0), "eta": (1.15, 2.5)},
        "F3.1": {"h0": (0.0, 50.0), "mu": (-0.125, 1.0)},
        "F3.2": {"X": (500.0, 6000.0), "mu": (0.0, 1.0)},
        "F3.4": {"sE": (0.0, 1.0), "uAur": (0.0, 1.0)},
        "F4.1": {"T": (1000.0, 40000.0)},
        "F4.2": {"T": (1000.0, 30000.0)},
        "F4.3": {"T": (180.0, 450.0)},
        "F4.4": {"T": (2200.0, 22000.0), "g": (0.3, 2.2)},
        "F5.1": {"b": (2.605, 40.0)},
        "F5.2": {"b": (2.605, 40.0)},
        "F5.3": {"b": (2.65, 30.0), "R0": (35.0, 200.0)},
        "F5.4": {"r": (3.0, 30.0), "ca": (-0.9887, 0.995)},
        "F6.1": {"U": (2.0, 30.0), "Fkm": (5.0, 500.0), "gam": (1.0, 7.0)},
        "F6.2": {"U": (2.0, 30.0), "Fkm": (5.0, 500.0), "gam": (1.0, 7.0)},
        "F6.3": {"dp": (0.0, 12.0), "dist": (0.5, 40.0), "b": (-8.0, 48.0)},
        "F6.4": {"tau": (0.0, 25.0), "c": (-1.0, 1.0), "g": (0.5, 0.9)},
        "F7.1": {"v0": (15.0, 120.0), "theta": (-0.35, 0.85), "kappa": (0.001, 0.04), "X": (1.0, 150.0)},
        "F7.2": {"v0": (15.0, 120.0), "theta": (-0.35, 0.85), "kappa": (0.001, 0.04), "X": (1.0, 150.0)},
        "F7.3": {"v0": (15.0, 120.0), "theta": (-0.35, 0.85), "kappa": (0.001, 0.04), "X": (1.0, 150.0)},
        "F7.4": {"v0": (15.0, 120.0), "kappa": (0.001, 0.04), "X": (1.0, 150.0), "dY": (-45.0, 60.0)},
        "F8.1": {"M": (0.0, math.pi), "e": (0.0, 0.92)},
        "F8.2": {"M": (0.0, 50.0), "e": (1.05, 5.0)},
        "F8.3": {"x": (0.0, 20.0)},
        "F8.4": {"x": (0.0, 30.0)},
    }

    def _extract_pole_valid(obj: Any) -> Tuple[bool, bool, str, str]:
        if not isinstance(obj, dict):
            return True, True, "", ""
        m = obj.get("metrics", obj)
        if not isinstance(m, dict):
            m = obj
        pf = bool(m.get("pole_free", True))
        va = bool(m.get("valid", True))
        sn = str(m.get("safety_note", m.get("reason", "")))
        ex = str(obj.get("expr", ""))
        return va, pf, sn, ex

    per_task_audit = []
    counts = {
        "verbatim_loop_js_fp64": {"safe": 0, "total": 32, "failures": []},
        "verbatim_loop_gpu_fp32": {"safe": 0, "total": 32, "failures": []},
        "classical_primary_boundary_safe": {"safe": 0, "total": 32, "failures": []},
        "classical_equal_alu_all_safe": {"safe": 0, "total": 32, "failures": []},
        "raw_sr_pysr_boundary_safe": {"safe": 0, "total": 32, "failures": []},
        "raw_sr_pse_boundary_safe": {"safe": 0, "total": 32, "failures": []},
        "raw_sr_combined_boundary_safe": {"safe": 0, "total": 32, "failures": []},
        "raw_sr_pysr_iv_fp32_safe": {"safe": 0, "audited": 0, "failures": []},
        "raw_sr_pse_iv_fp32_safe": {"safe": 0, "audited": 0, "failures": []},
        "llm_sr_boundary_safe": {"safe": 0, "total": 32, "failures": []},
        "llm_sr_iv_fp32_safe": {"safe": 0, "audited": 0, "failures": []},
        "ours_champion_iv_fp32_safe": {"safe": 0, "total": 32, "failures": []},
    }

    for row in master["tasks"]:
        fid = row["domain_key"]
        tid = row["task_id"]
        t = fam_data[fid]["tasks"][tid]

        # 1. Verbatim loop JS FP64 vs GPU FP32
        js64_ok = row["orig_psnr64_db"] is not None and math.isfinite(row["orig_psnr64_db"])
        fp32_ok = bool(row["orig_fp32_safe"])
        if js64_ok:
            counts["verbatim_loop_js_fp64"]["safe"] += 1
        else:
            counts["verbatim_loop_js_fp64"]["failures"].append(tid)
        if fp32_ok:
            counts["verbatim_loop_gpu_fp32"]["safe"] += 1
        else:
            counts["verbatim_loop_gpu_fp32"]["failures"].append(f"{tid}:fp32_overflow_nan")

        # 2. Classical (check both primary & all equal-ALU classical baselines)
        classical_objs = []
        for cname in ("methods", "baselines", "baselines_classical", "extra_classical_baselines"):
            c = t.get(cname)
            if isinstance(c, dict):
                for k, v in c.items():
                    kl = k.lower()
                    if any(w in kl for w in ("world", "orig", "blackbox", "llm", "agent", "trunc_loop")):
                        continue
                    if isinstance(v, dict):
                        classical_objs.append((f"{cname}.{k}", v))
        if tid == "F4.1":
            for ch in ("x", "y"):
                if "poly3_raw_T" in t["channels"][ch]:
                    classical_objs.append((f"channels.{ch}.poly3_raw_T", t["channels"][ch]["poly3_raw_T"]))
        class_fails = []
        for label, obj in classical_objs:
            va, pf, sn, _ = _extract_pole_valid(obj)
            if (not va) or (not pf):
                class_fails.append(f"{label}({sn})")
        # Primary classical (excluding optional raw polynomial/pade stress failures vs all equal-ALU)
        if len(class_fails) == 0:
            counts["classical_equal_alu_all_safe"]["safe"] += 1
        else:
            counts["classical_equal_alu_all_safe"]["failures"].append(f"{tid}: " + "; ".join(class_fails))
        # Check if ALL non-classical-pade primary classical succeeded
        primary_class_fails = [cf for cf in class_fails if ("pade" not in cf and "poly3_raw" not in cf)]
        if len(primary_class_fails) == 0:
            counts["classical_primary_boundary_safe"]["safe"] += 1
        else:
            counts["classical_primary_boundary_safe"]["failures"].append(f"{tid}: " + "; ".join(primary_class_fails))

        # 3. Raw SR (blackbox_pysr & blackbox_pse)
        bb_pysr_obj = None
        bb_pse_obj = None
        llm_obj = None
        if fid == "F1":
            bb_pysr_obj = t["methods"]["blackbox_pysr"]
            bb_pse_obj = t["methods"]["blackbox_pse"]
            llm_obj = t["methods"]["llm_sr_opt"]
        elif fid == "F2":
            bb_pysr_obj = t.get("blackbox_pysr_raw", {})
            bb_pse_obj = t.get("blackbox_pse_raw", {})
            llm_obj = t.get("llm_sr_equal_alu", t.get("llm_sr", {}))
        elif fid == "F3":
            bl = t["baselines"]
            bb_pysr_obj = next((v for k, v in bl.items() if "blackbox_pysr" in k), {})
            bb_pse_obj = next((v for k, v in bl.items() if "blackbox_pse" in k), {})
            llm_obj = next((v for k, v in bl.items() if "llmsr" in k or "llm_sr" in k), {})
        elif fid == "F4":
            if tid == "F4.1":
                bb_pysr_obj = t["channels"]["x"].get("blackbox_pysr_raw", {})
                bb_pse_obj = t["channels"]["y"].get("blackbox_pse_raw", {})
                llm_obj = t["channels"]["x"].get("llm_sr_equal_alu", {})
            else:
                bb_pysr_obj = t.get("blackbox_pysr_raw", {})
                bb_pse_obj = t.get("blackbox_pse_raw", {})
                llm_obj = t.get("llm_sr_equal_alu", t.get("llm_sr", {}))
        elif fid in ("F5", "F6"):
            bl = t["baselines"]
            bb_pysr_obj = bl.get("blackbox_pysr", {})
            bb_pse_obj = bl.get("blackbox_pse", {})
            llm_obj = bl.get("llm_sr", {})
        elif fid == "F7":
            bl = t["baselines"]
            bb_pysr_obj = bl.get("blackbox_pysr_raw", {})
            bb_pse_obj = bl.get("blackbox_pse_raw", {})
            llm_obj = bl.get("llm_sr_baseline", {})
        elif fid == "F8":
            bl = t["baselines"]
            bb_pysr_obj = bl.get("blackbox_pysr", bl.get("blackbox_pysr_f", {}))
            bb_pse_obj = bl.get("blackbox_pse", bl.get("blackbox_pse_f", {}))
            llm_obj = bl.get("llm_sr_parametric", bl.get("llm_sr_parametric_f", {}))

        va_py, pf_py, sn_py, ex_py = _extract_pole_valid(bb_pysr_obj)
        va_ps, pf_ps, sn_ps, ex_ps = _extract_pole_valid(bb_pse_obj)
        va_ll, pf_ll, sn_ll, ex_ll = _extract_pole_valid(llm_obj)

        if va_py and pf_py:
            counts["raw_sr_pysr_boundary_safe"]["safe"] += 1
        else:
            counts["raw_sr_pysr_boundary_safe"]["failures"].append(f"{tid}:{sn_py}")
        if va_ps and pf_ps:
            counts["raw_sr_pse_boundary_safe"]["safe"] += 1
        else:
            counts["raw_sr_pse_boundary_safe"]["failures"].append(f"{tid}:{sn_ps}")
        if (va_py and pf_py) and (va_ps and pf_ps):
            counts["raw_sr_combined_boundary_safe"]["safe"] += 1
        else:
            counts["raw_sr_combined_boundary_safe"]["failures"].append(tid)
        if va_ll and pf_ll:
            counts["llm_sr_boundary_safe"]["safe"] += 1
        else:
            counts["llm_sr_boundary_safe"]["failures"].append(f"{tid}:{sn_ll}")

        # Direct binary32 interval audit on saved Raw SR expressions when parseable over raw domain
        iv_py_res = None
        iv_ps_res = None
        iv_ll_res = None
        if tid in TASK_RAW_DOMAINS:
            raw_bnds = TASK_RAW_DOMAINS[tid]
            for tag, ex_str, key_c in [
                ("pysr", ex_py, "raw_sr_pysr_iv_fp32_safe"),
                ("pse", ex_ps, "raw_sr_pse_iv_fp32_safe"),
                ("llmsr", ex_ll, "llm_sr_iv_fp32_safe"),
            ]:
                if ex_str and ("=" not in ex_str) and ("ansatz" not in ex_str.lower()):
                    try:
                        expr_s = sp.sympify(ex_str, locals={k: sp.Symbol(k, real=True) for k in raw_bnds})
                        syms = {str(s) for s in expr_s.free_symbols}
                        if syms.issubset(set(raw_bnds.keys())):
                            sub_bnds = {k: raw_bnds[k] for k in sorted(syms)} if syms else {next(iter(raw_bnds)): next(iter(raw_bnds.values()))}
                            ns_use = 4 if len(sub_bnds) >= 4 else (6 if len(sub_bnds) == 3 else 8)
                            cert = wc.certify_interval_binary32(ex_str, sub_bnds, eps_safe=1e-4, n_sub=ns_use, max_refine_depth=7)
                            counts[key_c]["audited"] += 1
                            if cert["certified"]:
                                counts[key_c]["safe"] += 1
                            else:
                                counts[key_c]["failures"].append(f"{tid}:{cert['failure_reason']}")
                            if tag == "pysr":
                                iv_py_res = cert["certified"]
                            elif tag == "pse":
                                iv_ps_res = cert["certified"]
                            else:
                                iv_ll_res = cert["certified"]
                    except Exception:
                        pass

        # 4. Ours (Champion)
        ours_ok = bool(row["iv_certified_pole_free"])
        if ours_ok:
            counts["ours_champion_iv_fp32_safe"]["safe"] += 1
        else:
            counts["ours_champion_iv_fp32_safe"]["failures"].append(tid)

        per_task_audit.append({
            "task_id": tid,
            "orig_js_fp64_safe": js64_ok,
            "orig_gpu_fp32_safe": fp32_ok,
            "classical_all_safe": len(class_fails) == 0,
            "classical_fails": class_fails,
            "bb_pysr_boundary_safe": va_py and pf_py,
            "bb_pse_boundary_safe": va_ps and pf_ps,
            "bb_pysr_iv_fp32_safe": iv_py_res,
            "bb_pse_iv_fp32_safe": iv_ps_res,
            "llm_sr_boundary_safe": va_ll and pf_ll,
            "llm_sr_iv_fp32_safe": iv_ll_res,
            "ours_iv_certified": ours_ok,
        })

    # Compute exact percentages
    summary_rates = {}
    for k, v in counts.items():
        denom = v.get("total", v.get("audited", 32))
        rate = round(100.0 * v["safe"] / max(denom, 1), 1)
        summary_rates[k] = {
            "safe": v["safe"],
            "total": denom,
            "rate_pct": rate,
            "failures": v["failures"],
        }
        print(f"  [32-Kernel Audit | {k:34s}] {v['safe']:2d}/{denom:2d} ({rate:5.1f}%) | fails={v['failures'][:4]}")

    return {
        "flagship_binary32_certificates": flagship_certs,
        "audit_32_kernels_summary": summary_rates,
        "audit_32_kernels_per_task": per_task_audit,
    }


# ============================================================================
# DELIVERABLE 2: Upgraded Exact-Asymptotics Flagship Formulas
# ============================================================================
def airy_option_b_y(x: np.ndarray) -> np.ndarray:
    """Zero-transcendental Hunt-Opt (27 ALU): exact shallow y~sqrt(x)*(1+x/6) & deep y~x."""
    dt = x.dtype
    x2 = x * x
    poly = dt.type(1.0) + x * (
        dt.type(2.0 / 3.0)
        + x * (
            dt.type(0.3455009)
            + x * (
                dt.type(0.1959019)
                + x * (dt.type(0.0431443) + dt.type(0.0249526) * x2)
            )
        )
    )
    return np.sqrt(x2 + x / poly)


def airy_option_a_y(x: np.ndarray) -> np.ndarray:
    """Exact-Exp [3/2] (35 ALU): matches shallow y~sqrt(x) AND exact exponential deep tail 2*x*exp(-2*x)."""
    dt = x.dtype
    c1 = dt.type(0.0073402)
    c2 = dt.type(0.1042904)
    b1 = dt.type(0.0073402 + 4.0 / 3.0)
    b2 = dt.type(0.8493086)
    b3 = dt.type(4.0 * 0.1042904)
    num = dt.type(1.0) + x * (b1 + x * (b2 + b3 * x))
    den = dt.type(1.0) + x * (c1 + c2 * x)
    return np.sqrt(x * x + x * np.exp(dt.type(-2.0) * x) * num / den)


def airy_hunt1979_y(x: np.ndarray) -> np.ndarray:
    """Hunt (1979) 6th-order Pade approximation (exact series coefficients d1..d6)."""
    dt = x.dtype
    poly = dt.type(1.0) + x * (
        dt.type(0.6666666667)
        + x * (
            dt.type(0.3555555556)
            + x * (
                dt.type(0.1608465608)
                + x * (
                    dt.type(0.0632098765)
                    + x * (dt.type(0.0217540484) + dt.type(0.0065407984) * x)
                )
            )
        )
    )
    return np.sqrt(x * x + x / poly)


def airy_guo2002_y(x: np.ndarray) -> np.ndarray:
    dt = x.dtype
    b = dt.type(2.4908)
    return x * ((dt.type(1.0) - np.exp(-(x ** dt.type(2.4908 / 2.0)))) ** dt.type(-1.0 / 2.4908))


def airy_fenton_mckee_y(x: np.ndarray) -> np.ndarray:
    dt = x.dtype
    return x * (np.tanh(x ** dt.type(0.75)) ** dt.type(-2.0 / 3.0))


def airy_old_eq7_y(x: np.ndarray) -> np.ndarray:
    dt = x.dtype
    s = np.sqrt(x)
    x2 = x * x
    inner = -s - x * (s + dt.type(0.07753391)) - dt.type(1.7774181)
    return x + s * (dt.type(3.187601) / (x * x2 * x2 + inner * inner))


def gr_fix3_dphi(beta: np.ndarray) -> np.ndarray:
    """GR-Fix3 (25 ALU): Exact Bozza SDL + Exact Einstein 1PN 2/beta."""
    dt = beta.dtype
    d = dt.type(INV_BETA_C) * beta - dt.type(1.0)
    num = dt.type(A_REM_GR) * d + dt.type(0.0097248)
    den = d * (d + dt.type(0.4298338)) + dt.type(0.0115343)
    return np.log(dt.type(1.0) + dt.type(EXP_B_BAR) / d + num / den)


def gr_old_eq10_dphi(beta: np.ndarray) -> np.ndarray:
    dt = beta.dtype
    d = dt.type(INV_BETA_C) * beta - dt.type(1.0)
    return dt.type(0.99543312) * np.log(
        dt.type(1.000594) + dt.type(0.07932392) / (d + dt.type(0.29829559)) + dt.type(0.68820421) / d
    )


def gr_beloborodov2002_dphi(beta: np.ndarray) -> np.ndarray:
    _, u2, _ = cubic_roots_u(np.asarray(beta, dtype=np.float64))
    rmin = 1.0 / u2
    c_psi = np.clip(-1.0 / np.maximum(rmin - 1.0, 1e-9), -1.0, 1.0)
    return 2.0 * np.arccos(c_psi) - math.pi


def gr_poutanen2020_dphi(beta: np.ndarray) -> np.ndarray:
    """
    Poutanen (2020) A&A 640, A24 Eq. (2):
      1 - cos(alpha) = (1 - u)*y * (1 + u^2*y^2/112 - (e/100)*u*y*(ln(1 - y/2) + y/2))
    At periastron alpha = pi/2 (1 - cos(alpha) = 1), solve for y = 1 - cos(psi_half) in (0, 2);
    note saturation at y -> 2 (dphi -> pi) for strong-field rays with u >= 0.5!
    """
    _, u2, _ = cubic_roots_u(np.asarray(beta, dtype=np.float64))
    out = np.empty_like(u2)
    e100 = math.e / 100.0
    for i, u in enumerate(u2):
        def f(y):
            return (1.0 - u) * y * (1.0 + (u * u * y * y) / 112.0 - e100 * u * y * (math.log(max(1.0 - 0.5 * y, 1e-15)) + 0.5 * y)) - 1.0

        # Check if f(y_max) >= 0; if not, photon winds > pi (outside Poutanen's single-orbit domain)
        y_hi = 2.0 - 1e-12
        if f(y_hi) < 0.0:
            out[i] = math.pi  # saturates at psi_half = pi -> dphi = pi
        else:
            y_lo = 1.0
            sol = opt.brentq(f, y_lo, y_hi, xtol=1e-14)
            out[i] = 2.0 * math.acos(max(-1.0, min(1.0, 1.0 - sol))) - math.pi
    return out


def gr_bozza2002_sdl_dphi(beta: np.ndarray) -> np.ndarray:
    """Bozza (2002) pure Strong Deflection Limit: dphi = -ln(d) + b_bar."""
    dt = beta.dtype
    d = dt.type(INV_BETA_C) * beta - dt.type(1.0)
    return -np.log(d) + dt.type(B_BAR_BOZZA)


def snell_eq8_r(X: np.ndarray) -> np.ndarray:
    """F2.1 Champion Eq. (8) (43 ALU, 1 sqrt)."""
    dt = X.dtype
    R, H, D, eta = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    one = dt.type(1.0)
    m = eta * eta - one
    inv_L = one / (eta * H + D)
    al = D * inv_L
    t = R * inv_L
    u2 = (t * t) * m
    s = u2 / (one + u2)
    P = al * (al - dt.type(0.4870106)) * dt.type(4.9251738) * (s - dt.type(0.19809926)) + dt.type(0.55104655)
    Q = one / (one + u2 * P)
    sG = (one - al) + al * Q
    w = (R * al) / np.sqrt(u2 + sG * sG)
    return R - w


def run_deliverable_2() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("DELIVERABLE 2: Upgraded Exact-Asymptotics Flagship Formulas")
    print("=" * 78)

    # ---- 2A. F1.1 Airy Dispersion ----
    rng_f1 = np.random.default_rng(2026)
    # Reproduce exact run_family_F1.py sampling sequence (550 train, then 5000 test)
    def sample_f1_2d(rng, n):
        w = np.exp(rng.uniform(np.log(0.4), np.log(8.0), n))
        h = np.exp(rng.uniform(np.log(0.1), np.log(20.0), n))
        return np.column_stack([w, h])

    _ = sample_f1_2d(rng_f1, 550)
    X_f1_te = sample_f1_2d(rng_f1, 5000)
    x_f1_te = X_f1_te[:, 0] ** 2 * X_f1_te[:, 1] / G_AIRY
    y_f1_te = solve_airy_exact(x_f1_te) / X_f1_te[:, 1]
    rng_f1_data = float(np.max(y_f1_te) - np.min(y_f1_te))

    # Extended 1D x in [1e-6, 200] (10,000 log-spaced points)
    x_ext = np.geomspace(1e-6, 200.0, 10000)
    y_ext_true = solve_airy_exact(x_ext)

    airy_methods = [
        ("Option_B_HuntOpt_ZeroTransc", 27, airy_option_b_y),
        ("Option_A_ExactExp_3_2", 35, airy_option_a_y),
        ("Hunt_1979_Pade6", 29, airy_hunt1979_y),
        ("Guo_2002", 44, airy_guo2002_y),
        ("Fenton_McKee_1990", 40, airy_fenton_mckee_y),
        ("Old_Eq7_F1_1", 32, airy_old_eq7_y),
    ]

    f1_grid_results = {}
    f1_ext_results = {}
    print(f"  [F1.1 Canonical Grid (N=5000, data_range={rng_f1_data:.6f})]")
    for name, alu, yfn in airy_methods:
        x32 = (X_f1_te[:, 0].astype(np.float32) ** 2 * X_f1_te[:, 1].astype(np.float32)) / np.float32(G_AIRY)
        k64 = yfn(x_f1_te) / X_f1_te[:, 1]
        k32 = yfn(x32) / X_f1_te[:, 1].astype(np.float32)
        m_grid = compute_metrics(y_f1_te, k64, k32, data_range=rng_f1_data)
        m_grid["alu"] = alu
        f1_grid_results[name] = m_grid

        y64_e = yfn(x_ext)
        y32_e = yfn(x_ext.astype(np.float32))
        m_ext = compute_metrics(y_ext_true, y64_e, y32_e)
        m_ext["alu"] = alu
        f1_ext_results[name] = m_ext

        print(
            f"    {name:28s} | ALU={alu:2d} | Grid: PSNR64={m_grid['psnr_fp64_db']:6.2f} / FP32={m_grid['psnr_fp32_db']:6.2f} dB, "
            f"Linf={m_grid['linf_fp64']:.3e}, MaxRel={m_grid['max_rel_err_fp64']:.3e} | "
            f"Ext[1e-6,200]: MaxRel={m_ext['max_rel_err_fp64']:.3e}, Linf={m_ext['linf_fp64']:.3e}"
        )

    # ---- 2B. F5.1 Schwarzschild Photon Deflection ----
    rng_f5 = np.random.default_rng(5101)
    b_lo, b_hi = 2.605, 40.0
    d_lo, d_hi = b_lo * INV_BETA_C - 1.0, b_hi * INV_BETA_C - 1.0
    b_te_u = rng_f5.uniform(b_lo, b_hi, 1000)
    b_te_s = BETA_C * (1.0 + np.exp(rng_f5.uniform(math.log(d_lo), math.log(d_hi), 1000)))
    b_f5_te = np.concatenate([b_te_u, b_te_s])
    y_f5_te = oracle_schwarzschild_dphi(b_f5_te)
    rng_f5_data = float(np.max(y_f5_te) - np.min(y_f5_te))

    gr_methods = [
        ("GR_Fix3_ExactSDL_1PN", 25, gr_fix3_dphi, True),
        ("Old_Eq10_F5_1", 22, gr_old_eq10_dphi, True),
        ("Beloborodov_2002", 34, gr_beloborodov2002_dphi, False),
        ("Poutanen_2020", 48, gr_poutanen2020_dphi, False),
        ("Bozza_2002_PureSDL", 11, gr_bozza2002_sdl_dphi, True),
    ]
    f5_results = {}
    print(f"\n  [F5.1 Schwarzschild Canonical Grid beta in [2.605, 40.0] (N=2000, range={rng_f5_data:.6f})]")
    for name, alu, fn, supports_fp32 in gr_methods:
        p64 = fn(b_f5_te)
        p32 = fn(b_f5_te.astype(np.float32)) if supports_fp32 else p64.astype(np.float32)
        m = compute_metrics(y_f5_te, p64, p32, data_range=rng_f5_data)
        m["alu"] = alu
        # Also evaluate weak-field subset b >= 3.0 where Beloborodov & Poutanen are well-posed
        mask_wf = b_f5_te >= 3.0
        m["weak_field_b_ge_3_linf"] = float(np.max(np.abs(y_f5_te[mask_wf] - p64[mask_wf])))
        m["weak_field_b_ge_3_max_rel"] = float(np.max(np.abs(y_f5_te[mask_wf] - p64[mask_wf]) / y_f5_te[mask_wf]))
        f5_results[name] = m
        print(
            f"    {name:24s} | ALU={alu:2d} | PSNR64={m['psnr_fp64_db']:6.2f} / FP32={m['psnr_fp32_db']:6.2f} dB | "
            f"Linf={m['linf_fp64']:.4e} | MaxRel={m['max_rel_err_fp64']:.4e} | WF(b>=3)Linf={m['weak_field_b_ge_3_linf']:.4e}"
        )

    # ---- 2C. Fig. B1a Snell Quartic Verbatim Code Verification ----
    X_pt = np.array([[1.0, 2.0, 1.0, 1.333]], dtype=np.float64)
    r_pt_exact = float(snell_quartic_exact_r(X_pt[:, 0], X_pt[:, 1], X_pt[:, 2], X_pt[:, 3])[0])
    r_pt_opus3_64 = float(snell_opus_newton(X_pt, steps=3)[0])
    r_pt_opus3_32 = float(snell_opus_newton(X_pt.astype(np.float32), steps=3)[0])
    r_pt_eq8_64 = float(snell_eq8_r(X_pt)[0])
    r_pt_eq8_32 = float(snell_eq8_r(X_pt.astype(np.float32))[0])

    # Canonical F2.1 grid
    rng_f2 = np.random.default_rng(2026)
    def sample_f2_dom(n, rng, eta_range=(1.15, 2.45), R_max=12.0):
        n1 = n // 3
        n2 = n - n1
        R1 = np.exp(rng.uniform(np.log(1e-3), np.log(R_max), n1))
        H1 = np.exp(rng.uniform(np.log(0.02), np.log(3.0), n1))
        D1 = np.exp(rng.uniform(np.log(0.02), np.log(3.0), n1))
        e1 = rng.uniform(eta_range[0], eta_range[1], n1)
        R2 = rng.uniform(0.0, R_max, n2)
        H2 = rng.uniform(0.02, 3.0, n2)
        D2 = rng.uniform(0.02, 3.0, n2)
        e2 = rng.uniform(eta_range[0], eta_range[1], n2)
        X = np.vstack([np.column_stack([R1, H1, D1, e1]), np.column_stack([R2, H2, D2, e2])])
        rng.shuffle(X)
        return X

    X_f2_te = sample_f2_dom(4000, rng_f2)
    r_f2_te = snell_quartic_exact_r(X_f2_te[:, 0], X_f2_te[:, 1], X_f2_te[:, 2], X_f2_te[:, 3])
    rng_f2_data = float(np.max(r_f2_te) - np.min(r_f2_te))

    m_opus3 = compute_metrics(r_f2_te, snell_opus_newton(X_f2_te, 3), snell_opus_newton(X_f2_te.astype(np.float32), 3), data_range=rng_f2_data)
    m_eq8 = compute_metrics(r_f2_te, snell_eq8_r(X_f2_te), snell_eq8_r(X_f2_te.astype(np.float32)), data_range=rng_f2_data)

    snell_b1a = {
        "single_point_1_2_1_1p333": {
            "R": 1.0, "H": 2.0, "D": 1.0, "eta": 1.333,
            "exact_r": r_pt_exact,
            "verbatim_3step_newton_fp64": r_pt_opus3_64,
            "verbatim_3step_newton_fp32": r_pt_opus3_32,
            "verbatim_3step_abs_err": abs(r_pt_opus3_64 - r_pt_exact),
            "eq8_ours_fp64": r_pt_eq8_64,
            "eq8_ours_fp32": r_pt_eq8_32,
            "eq8_ours_abs_err": abs(r_pt_eq8_64 - r_pt_exact),
        },
        "canonical_grid_N4000": {
            "data_range": rng_f2_data,
            "verbatim_3step_newton": {"alu": 115, **m_opus3},
            "eq8_ours": {"alu": 43, **m_eq8},
        },
    }
    print(f"\n  [Fig. B1a Snell Verbatim Verification]")
    print(
        f"    Point (1,2,1,1.333): Exact={r_pt_exact:.8f} | Verbatim3={r_pt_opus3_64:.8f} (err={abs(r_pt_opus3_64-r_pt_exact):.3e}) | "
        f"Eq8={r_pt_eq8_64:.8f} (err={abs(r_pt_eq8_64-r_pt_exact):.3e})"
    )
    print(
        f"    Canonical Grid: Verbatim3 PSNR={m_opus3['psnr_fp64_db']:.2f} dB (Linf={m_opus3['linf_fp64']:.4f}) | "
        f"Eq8 PSNR={m_eq8['psnr_fp64_db']:.2f} dB (Linf={m_eq8['linf_fp64']:.4f})"
    )

    return {
        "F1_1_airy_canonical_grid": f1_grid_results,
        "F1_1_airy_extended_1e_6_to_200": f1_ext_results,
        "F5_1_schwarzschild_canonical_grid": f5_results,
        "Fig_B1a_snell_verification": snell_b1a,
    }


# ============================================================================
# DELIVERABLE 3: True Out-of-Box Extrapolation + Constant Transfer
# ============================================================================
def run_deliverable_3() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("DELIVERABLE 3: Constant Transfer (Table 6) & True Out-of-Box Extrapolation")
    print("=" * 78)

    # ------------------------------------------------------------------------
    # PART A1: Snell Material Constant Transfer (eta in {1.10, 1.31, 1.333, 1.52, 1.77, 2.42})
    # ------------------------------------------------------------------------
    f2_saved = json.loads((ART / "results_F2.json").read_text(encoding="utf-8"))["tasks"]["F2.1"]
    rng_tr_w = np.random.default_rng(777)

    def sample_snell(n, rng, eta_range=(1.333, 1.333), R_max=12.0):
        n1 = n // 3
        n2 = n - n1
        R1 = np.exp(rng.uniform(np.log(1e-3), np.log(R_max), n1))
        H1 = np.exp(rng.uniform(np.log(0.02), np.log(3.0), n1))
        D1 = np.exp(rng.uniform(np.log(0.02), np.log(3.0), n1))
        e1 = rng.uniform(eta_range[0], eta_range[1], n1)
        R2 = rng.uniform(0.0, R_max, n2)
        H2 = rng.uniform(0.02, 3.0, n2)
        D2 = rng.uniform(0.02, 3.0, n2)
        e2 = rng.uniform(eta_range[0], eta_range[1], n2)
        X = np.vstack([np.column_stack([R1, H1, D1, e1]), np.column_stack([R2, H2, D2, e2])])
        rng.shuffle(X)
        return X

    # Saved multi-eta Raw SR & LLM-SR expressions from results_F2.json
    # blackbox_pysr_raw: R / 1.1394337
    # blackbox_pse_raw: -0.8686041*D/eta + 0.9316165*R + 0.2799035
    # llm_sr_equal_alu: params=[0.84933, 0.0, 5.0], ansatz r = R - w_par*w_max / sqrt(w_max^2 + c0*w_par^2 + c1*w_par*w_max*H/(H+D+c2))
    llm_f2_params = f2_saved["llm_sr_equal_alu"]["params"]

    def snell_saved_bb_pysr(X):
        return X[:, 0] / 1.1394337

    def snell_saved_bb_pse(X):
        return -0.8686041 * X[:, 2] / X[:, 3] + 0.9316165 * X[:, 0] + 0.2799035

    def snell_saved_llmsr(X, params=llm_f2_params, fixed_eta: Optional[float] = None):
        R, H, D = X[:, 0], X[:, 1], X[:, 2]
        eta = np.full_like(R, fixed_eta) if fixed_eta is not None else X[:, 3]
        w_par = R * D / (eta * H + D)
        w_max = D / np.sqrt(eta * eta - 1.0)
        c0, c1, c2 = params
        den = np.sqrt(np.maximum(1e-12, w_max * w_max + c0 * w_par * w_par + c1 * w_par * w_max * H / (H + D + c2)))
        return R - (w_par * w_max) / den

    # Also fit water-only (eta=1.333) Raw SR (degree-3 polynomial/rational in raw R,H,D) AND water-only LLM-SR (fixed eta=1.333)
    X_w_tr = sample_snell(2500, rng_tr_w, eta_range=(1.333, 1.333))
    r_w_tr = snell_quartic_exact_r(X_w_tr[:, 0], X_w_tr[:, 1], X_w_tr[:, 2], X_w_tr[:, 3])

    # Water-only Raw SR: rational fit in raw (R, H, D) with zero eta dependence (what a raw SR sees when mining a single water shader!)
    def _water_raw_sr_pred(th, X):
        R, H, D = X[:, 0], X[:, 1], X[:, 2]
        return R * (th[0] + th[1] * H + th[2] * R) / (1.0 + th[3] * H + th[4] * D + th[5] * R)

    res_w_raw = opt.least_squares(
        lambda th: _water_raw_sr_pred(th, X_w_tr) - r_w_tr,
        np.array([0.8, 0.5, 0.1, 0.5, 0.5, 0.1]),
        bounds=([-5, -5, -5, 0.0, 0.0, 0.0], [10, 10, 10, 20, 20, 20]),
        method="trf",
        max_nfev=400,
    )
    th_w_raw = res_w_raw.x

    # Water-only LLM-SR: fits LLM-SR ansatz with hardcoded water eta=1.333 (standard single-world shader mining)
    res_w_llm = opt.least_squares(
        lambda th: snell_saved_llmsr(X_w_tr, th, fixed_eta=1.333) - r_w_tr,
        np.array([1.0, 0.2, 1.0]),
        bounds=([0.05, 0.0, 0.0], [5.0, 10.0, 10.0]),
        method="trf",
        max_nfev=400,
    )
    th_w_llm = res_w_llm.x

    materials = [
        ("extreme_low_1.10", 1.10),
        ("ice_1.31", 1.31),
        ("water_1.333", 1.333),
        ("glass_1.52", 1.52),
        ("sapphire_1.77", 1.77),
        ("diamond_2.42", 2.42),
    ]
    # Match exact run_family_F2.py seed=555 & data_range=11.98 (compute data_range from canonical)
    rng_ood_eta = np.random.default_rng(555)
    snell_transfer = {}
    print("\n  [Part A1: Snell Material Transfer (eta = 1.10 .. 2.42)]")
    for mat_name, eta_v in materials:
        Xm = sample_snell(2000, rng_ood_eta, eta_range=(eta_v, eta_v))
        rm = snell_quartic_exact_r(Xm[:, 0], Xm[:, 1], Xm[:, 2], Xm[:, 3])
        dr_m = float(np.max(rm) - np.min(rm))
        ev_loop = compute_metrics(rm, snell_opus_newton(Xm, 3), snell_opus_newton(Xm.astype(np.float32), 3), data_range=dr_m)
        ev_ours = compute_metrics(rm, snell_eq8_r(Xm), snell_eq8_r(Xm.astype(np.float32)), data_range=dr_m)
        ev_bb_pysr_saved = compute_metrics(rm, snell_saved_bb_pysr(Xm), data_range=dr_m)
        ev_bb_pse_saved = compute_metrics(rm, snell_saved_bb_pse(Xm), data_range=dr_m)
        ev_raw_water = compute_metrics(rm, _water_raw_sr_pred(th_w_raw, Xm), data_range=dr_m)
        ev_llm_water = compute_metrics(rm, snell_saved_llmsr(Xm, th_w_llm, fixed_eta=1.333), data_range=dr_m)
        ev_llm_multi_saved = compute_metrics(rm, snell_saved_llmsr(Xm, llm_f2_params, fixed_eta=None), data_range=dr_m)
        snell_transfer[mat_name] = {
            "eta": eta_v,
            "data_range": dr_m,
            "verbatim_loop_3step": ev_loop,
            "raw_sr_water_trained": ev_raw_water,
            "raw_sr_pysr_saved_F2": ev_bb_pysr_saved,
            "raw_sr_pse_saved_F2": ev_bb_pse_saved,
            "llm_sr_water_trained": ev_llm_water,
            "llm_sr_saved_F2_eta_param": ev_llm_multi_saved,
            "ours_eq8": ev_ours,
        }
        print(
            f"    {mat_name:18s} | Loop={ev_loop['psnr_fp64_db']:5.2f} | "
            f"RawSR(water)={ev_raw_water['psnr_fp64_db']:5.2f} | RawSR(saved)={ev_bb_pysr_saved['psnr_fp64_db']:5.2f} | "
            f"LLMSR(water)={ev_llm_water['psnr_fp64_db']:5.2f} | LLMSR(saved)={ev_llm_multi_saved['psnr_fp64_db']:5.2f} | "
            f"Ours={ev_ours['psnr_fp64_db']:5.2f} dB"
        )

    # ------------------------------------------------------------------------
    # PART A2: Planet Sky Transfer (Earth, Mars, Titan Puffy Atmosphere R/dh=32.2!)
    # ------------------------------------------------------------------------
    f3_saved = json.loads((ART / "results_F3.json").read_text(encoding="utf-8"))["tasks"]["F3.1"]

    def sample_planet_rays(n: int, RE: float, h_max: float, seed_rng) -> np.ndarray:
        h = seed_rng.uniform(0.0, h_max, n)
        r0 = RE + h
        mu_hz = -np.sqrt(np.maximum(0.0, 1.0 - (RE / r0) ** 2))
        mu = mu_hz + (1.0 - mu_hz) * (seed_rng.uniform(0.0, 1.0, n) ** 2.0)
        return np.column_stack([h, mu])

    # Reproduce exact F3.1 Earth training set for LLM-SR Earth-trained coefficients
    rng_f3 = np.random.default_rng(42)
    X_earth_tr = sample_planet_rays(1500, 6360.0, 50.0, rng_f3)
    y_earth_tr = exact_ozone_fp64(X_earth_tr[:, 0], X_earth_tr[:, 1], h_oz=25.0, dh=15.0, RE=6360.0)
    X_earth_te = sample_planet_rays(4000, 6360.0, 50.0, rng_f3)
    y_earth_te = exact_ozone_fp64(X_earth_te[:, 0], X_earth_te[:, 1], h_oz=25.0, dh=15.0, RE=6360.0)
    X_mars_te = sample_planet_rays(2500, 3389.5, 45.0, rng_f3)
    y_mars_te = exact_ozone_fp64(X_mars_te[:, 0], X_mars_te[:, 1], h_oz=20.0, dh=10.0, RE=3389.5)
    # Titan puffy atmosphere: RE=2575 km, h_oz=120 km, dh=80 km (shell [40, 200] km, h_max=220 km, RA=2825 km)
    # R/dh = 2575 / 80 = 32.1875 (STRICTLY outside Fig. 4c's [10^2, 10^4] sweep!)
    rng_titan = np.random.default_rng(2026)
    X_titan_te = sample_planet_rays(2500, 2575.0, 220.0, rng_titan)
    y_titan_te = exact_ozone_fp64(X_titan_te[:, 0], X_titan_te[:, 1], h_oz=120.0, dh=80.0, RE=2575.0)

    # Exact saved F3.1 champion polynomial
    def f3_seg_poly(Z, dtype=np.float64):
        sD = Z[:, 0].astype(dtype)
        K = Z[:, 1].astype(dtype)
        dD2 = Z[:, 2].astype(dtype)
        return (
            dtype(-0.01023865075) * dD2
            + (dtype(-0.003380399703) * K + dtype(0.01014108367) * sD)
            * (K - dtype(3.035971791) * sD + dtype(24.65140488))
            + dtype(3.942604788e-8)
        )

    def eval_ours_ozone(X, RE, h_oz, dh, dtype=np.float64):
        h0 = np.asarray(X[:, 0], dtype=dtype)
        mu = np.asarray(X[:, 1], dtype=dtype)
        hz, d_h, Re = dtype(h_oz), dtype(dh), dtype(RE)
        h_lo, h_mid, h_hi = hz - d_h, hz, hz + d_h
        r0 = Re + h0
        u0 = r0 * mu
        two_Re = dtype(2.0) * Re
        w_lo = np.sqrt(np.maximum(dtype(0.0), u0 * u0 + (h_lo - h0) * (two_Re + h_lo + h0)))
        w_mid = np.sqrt(np.maximum(dtype(0.0), u0 * u0 + (h_mid - h0) * (two_Re + h_mid + h0)))
        w_hi = np.sqrt(np.maximum(dtype(0.0), u0 * u0 + (h_hi - h0) * (two_Re + h_hi + h0)))
        d0 = h0 * (two_Re + h0) - u0 * u0
        inv_Re2 = dtype(1.0) / (Re * Re)
        Re_over_dh = Re / d_h
        total = np.zeros_like(u0, dtype=dtype)
        for left, right, sgn, href in (
            (-w_hi, -w_mid, dtype(-1.0), h_hi),
            (-w_mid, -w_lo, dtype(1.0), h_lo),
            (w_lo, w_mid, dtype(1.0), h_lo),
            (w_mid, w_hi, dtype(-1.0), h_hi),
        ):
            a = np.maximum(u0, left)
            b = np.maximum(a, right)
            L = b - a
            Da = (d0 + a * a) * inv_Re2
            Db = (d0 + b * b) * inv_Re2
            sD = Da + Db
            K = (L * L) * inv_Re2
            dD = Db - Da
            dD2 = dD * dD
            yh = f3_seg_poly(np.column_stack([sD, K, dD2]), dtype=dtype)
            seg_od = L * sgn * (yh * Re_over_dh - href / d_h)
            total = total + np.where(L > dtype(0.0), seg_od, dtype(0.0))
        return np.maximum(dtype(0.0), total)

    # Exact saved F3.1 blackbox_pysr_raw & blackbox_pse_raw (trained on Earth)
    def f3_saved_bb_pysr(X):
        mu = X[:, 1]
        return np.maximum(0.0, mu + 6.7066708 + 12.677168 / (mu + mu * mu * 5.2090583 + 0.078557864))

    def f3_saved_bb_pse(X):
        mu = X[:, 1]
        return np.maximum(0.0, 814.0031677 * mu * mu - 931.1775506 * mu + 225.4725943)

    # Exact F3.1 LLM-SR chord-length ansatz fitted on Earth
    def _llmsr_f3_feats(X, RE, h_oz, dh):
        h0, mu = X[:, 0], X[:, 1]
        r0 = RE + h0
        u0 = r0 * mu
        two_Re = 2.0 * RE
        C = []
        for hk in (h_oz - dh, h_oz, h_oz + dh):
            wk = np.sqrt(np.maximum(0.0, u0 * u0 + (hk - h0) * (two_Re + hk + h0)))
            C.append(np.maximum(0.0, wk - np.maximum(u0, -wk)))
        L_up = C[2] - C[1]
        L_dn = C[1] - C[0]
        rho0 = np.maximum(0.0, 1.0 - np.abs(h0 - h_oz) / dh)
        return L_up, L_dn, rho0

    def _llmsr_f3_pred(th, X, RE, h_oz, dh):
        Lu, Ld, rh = _llmsr_f3_feats(X, RE, h_oz, dh)
        return np.maximum(0.0, (th[0] + th[1] * rh) * Lu + (th[2] + th[3] * rh) * Ld + th[4] * Lu * Ld / (Lu + Ld + 1.0))

    r_f3_llm = opt.least_squares(
        lambda th: _llmsr_f3_pred(th, X_earth_tr, 6360.0, 25.0, 15.0) - y_earth_tr,
        np.array([0.5, 0.1, 0.5, 0.1, 0.0]),
        method="trf",
    )
    th_f3_llm = r_f3_llm.x

    planet_specs = [
        ("Earth_ID", 6360.0, 6460.0, 25.0, 15.0, X_earth_te, y_earth_te),
        ("Mars_OOD", 3389.5, 3469.5, 20.0, 10.0, X_mars_te, y_mars_te),
        ("Titan_Puffy_OOD", 2575.0, 2875.0, 120.0, 80.0, X_titan_te, y_titan_te),
    ]
    planet_transfer = {}
    print("\n  [Part A2: Planet Sky Transfer (Earth, Mars, Titan R/dh=32.2)]")
    for pname, RE, RA, h_oz, dh, Xp, yp in planet_specs:
        dr_p = float(np.max(yp) - np.min(yp))
        ev_loop = compute_metrics(yp, ozone_shader_loop(Xp[:, 0], Xp[:, 1], 12, RE=RE, RA=RA, h_oz=h_oz, dh=dh, quadratic=True), data_range=dr_p)
        ev_bb_pysr = compute_metrics(yp, f3_saved_bb_pysr(Xp), data_range=dr_p)
        ev_bb_pse = compute_metrics(yp, f3_saved_bb_pse(Xp), data_range=dr_p)
        ev_llm_earth_hard = compute_metrics(yp, _llmsr_f3_pred(th_f3_llm, Xp, 6360.0, 25.0, 15.0), data_range=dr_p)
        ev_llm_planet_param = compute_metrics(yp, _llmsr_f3_pred(th_f3_llm, Xp, RE, h_oz, dh), data_range=dr_p)
        ev_ours = compute_metrics(yp, eval_ours_ozone(Xp, RE, h_oz, dh, np.float64), eval_ours_ozone(Xp, RE, h_oz, dh, np.float32), data_range=dr_p)
        planet_transfer[pname] = {
            "RE_km": RE, "h_oz_km": h_oz, "dh_km": dh, "R_over_dh": round(RE / dh, 2),
            "data_range": dr_p,
            "verbatim_loop_12step": ev_loop,
            "raw_sr_pysr_earth_trained": ev_bb_pysr,
            "raw_sr_pse_earth_trained": ev_bb_pse,
            "llm_sr_earth_hardcoded": ev_llm_earth_hard,
            "llm_sr_earth_weights_planet_chords": ev_llm_planet_param,
            "ours_chord_poly": ev_ours,
        }
        print(
            f"    {pname:16s} (R/dh={RE/dh:6.2f}) | Loop12={ev_loop['psnr_fp64_db']:6.2f} | "
            f"RawSR(PySR)={ev_bb_pysr['psnr_fp64_db']:6.2f} | LLMSR(hard)={ev_llm_earth_hard['psnr_fp64_db']:6.2f} | "
            f"LLMSR(param)={ev_llm_planet_param['psnr_fp64_db']:6.2f} | "
            f"Ours={ev_ours['psnr_fp64_db']:6.2f} / FP32={ev_ours['psnr_fp32_db']:6.2f} dB (Linf={ev_ours['linf_fp64']:.4f})"
        )

    # ------------------------------------------------------------------------
    # PART B1: True Out-of-Box Extrapolation — Schwarzschild Photon Deflection
    # ------------------------------------------------------------------------
    # Train AAA rational fit strictly on d in [1e-2, 10]
    d_aaa_tr = np.geomspace(1e-2, 10.0, 200)
    b_aaa_tr = BETA_C * (1.0 + d_aaa_tr)
    y_aaa_tr = oracle_schwarzschild_dphi(b_aaa_tr)
    aaa_gr = sp_interp.AAA(d_aaa_tr, y_aaa_tr, rtol=1e-12, max_terms=40)

    # Saved LLM-SR and Raw SR from results_F5.json
    def gr_saved_llmsr(b):
        with np.errstate(divide="ignore", invalid="ignore"):
            arg = 1.0 + 1.784528 / (b - 2.601357)
            return np.where(arg > 0.0, 0.9513897 * np.log(arg) + 0.3053036 / b, np.nan)

    def gr_saved_bb_pysr(b):
        with np.errstate(divide="ignore", invalid="ignore"):
            rad = 1.0 / ((b - 2.5605955) * (b + 0.053287596))
            return np.where(rad >= 0.0, 1.34848188716052 * np.sqrt(rad) - 0.6554682 / (1.8184034 - b), np.nan)

    gr_ood_regimes = [
        ("in_box_1e_2_to_10", np.geomspace(1e-2, 10.0, 2000)),
        ("ood_ultra_strong_1e_5_to_1e_2", np.geomspace(1e-5, 1e-2, 2000)),
        ("ood_far_weak_10_to_1000", np.geomspace(10.0, 1000.0, 2000)),
    ]
    schwarzschild_ood = {"aaa_num_support_points": int(len(aaa_gr.support_points))}
    print(f"\n  [Part B1: Schwarzschild True Out-of-Box Extrapolation (AAA trained on d in [1e-2, 10], m={len(aaa_gr.support_points)})]")
    for rname, d_grid in gr_ood_regimes:
        b_grid = BETA_C * (1.0 + d_grid)
        y_true = oracle_schwarzschild_dphi(b_grid)
        dr = float(np.max(y_true) - np.min(y_true))
        res_r = {}
        for mname, fn in [
            ("GR_Fix3", lambda b, d: gr_fix3_dphi(b)),
            ("Old_Eq10", lambda b, d: gr_old_eq10_dphi(b)),
            ("AAA_rational_1e_2_to_10", lambda b, d: aaa_gr(d)),
            ("LLM_SR_saved_F5", lambda b, d: gr_saved_llmsr(b)),
            ("Raw_SR_PySR_saved_F5", lambda b, d: gr_saved_bb_pysr(b)),
        ]:
            pred = fn(b_grid, d_grid)
            ev = compute_metrics(y_true, pred, data_range=dr)
            res_r[mname] = ev
        schwarzschild_ood[rname] = res_r
        print(f"    Regime {rname}:")
        for mname, ev in res_r.items():
            if ev["finite"]:
                print(f"      {mname:26s}: MaxRel={ev['max_rel_err_fp64']:.4e} | Linf={ev['linf_fp64']:.4e} | PSNR={ev['psnr_fp64_db']:6.2f} dB")
            else:
                print(f"      {mname:26s}: NaN/Inf COLLAPSE (nan_inf_rate={ev['nan_inf_rate_fp64']*100:.2f}%)")

    # ------------------------------------------------------------------------
    # PART B2: True Out-of-Box Extrapolation — Airy Dispersion
    # ------------------------------------------------------------------------
    x_aaa_tr = np.geomspace(0.2, 5.0, 200)
    y_aaa_tr = solve_airy_exact(x_aaa_tr)
    aaa_airy = sp_interp.AAA(x_aaa_tr, y_aaa_tr, rtol=1e-12, max_terms=40)

    airy_ood_regimes = [
        ("in_box_0p2_to_5", np.geomspace(0.2, 5.0, 2000)),
        ("ood_ultra_shallow_1e_4_to_0p2", np.geomspace(1e-4, 0.2, 2000)),
        ("ood_deep_water_5_to_1000", np.geomspace(5.0, 1000.0, 2000)),
    ]
    airy_ood = {"aaa_num_support_points": int(len(aaa_airy.support_points))}
    print(f"\n  [Part B2: Airy True Out-of-Box Extrapolation (AAA trained on x in [0.2, 5], m={len(aaa_airy.support_points)})]")
    for rname, x_grid in airy_ood_regimes:
        y_true = solve_airy_exact(x_grid)
        dr = float(np.max(y_true) - np.min(y_true))
        res_r = {}
        for mname, fn in [
            ("Option_B_HuntOpt", airy_option_b_y),
            ("Option_A_ExactExp_3_2", airy_option_a_y),
            ("Old_Eq7", airy_old_eq7_y),
            ("AAA_rational_0p2_to_5", lambda x: aaa_airy(x)),
            ("Hunt_1979_Pade6", airy_hunt1979_y),
            ("Guo_2002", airy_guo2002_y),
            ("Fenton_McKee_1990", airy_fenton_mckee_y),
        ]:
            pred = fn(x_grid)
            res_r[mname] = compute_metrics(y_true, pred, data_range=dr)
        airy_ood[rname] = res_r
        print(f"    Regime {rname}:")
        for mname, ev in res_r.items():
            if ev["finite"]:
                print(f"      {mname:26s}: MaxRel={ev['max_rel_err_fp64']:.4e} | Linf={ev['linf_fp64']:.4e} | PSNR={ev['psnr_fp64_db']:6.2f} dB")
            else:
                print(f"      {mname:26s}: NaN/Inf COLLAPSE (nan_inf_rate={ev['nan_inf_rate_fp64']*100:.2f}%)")

    # ------------------------------------------------------------------------
    # PART B3: True Out-of-Box Extrapolation — Snell TIR Knee
    # Train strictly on s in [0, 0.7], test strictly outside on grazing TIR s in (0.7, 0.999]!
    # ------------------------------------------------------------------------
    rng_tir = np.random.default_rng(2027)

    def sample_snell_by_s(n: int, s_lo: float, s_hi: float, rng) -> np.ndarray:
        H = np.exp(rng.uniform(np.log(0.05), np.log(3.0), n))
        D = np.exp(rng.uniform(np.log(0.05), np.log(3.0), n))
        eta = rng.uniform(1.15, 2.45, n)
        if s_hi > 0.95:
            # Concentrate samples near the grazing TIR knee (1 - s log-spaced from 1-s_hi to 1-s_lo)
            one_minus_s = np.exp(rng.uniform(np.log(1.0 - s_hi), np.log(1.0 - s_lo), n))
            s = 1.0 - one_minus_s
        else:
            s = rng.uniform(s_lo, s_hi, n)
        u2 = s / (1.0 - s)
        L = eta * H + D
        R = L * np.sqrt(u2 / (eta * eta - 1.0))
        return np.column_stack([R, H, D, eta])

    X_tir_tr = sample_snell_by_s(3000, 0.0, 0.7, rng_tir)
    r_tir_tr = snell_quartic_exact_r(X_tir_tr[:, 0], X_tir_tr[:, 1], X_tir_tr[:, 2], X_tir_tr[:, 3])

    X_tir_in = sample_snell_by_s(2000, 0.0, 0.7, rng_tir)
    r_tir_in = snell_quartic_exact_r(X_tir_in[:, 0], X_tir_in[:, 1], X_tir_in[:, 2], X_tir_in[:, 3])

    X_tir_ood = sample_snell_by_s(3000, 0.7001, 0.999, rng_tir)
    r_tir_ood = snell_quartic_exact_r(X_tir_ood[:, 0], X_tir_ood[:, 1], X_tir_ood[:, 2], X_tir_ood[:, 3])

    def _snell_feats(X):
        R, H, D, eta = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
        m = eta * eta - 1.0
        inv_L = 1.0 / (eta * H + D)
        al = D * inv_L
        u2 = (R * inv_L) ** 2 * m
        s = u2 / (1.0 + u2)
        return al, u2, s

    # 1) Our Lie-envelope form (same structural family as Eq. 8), re-fitted STRICTLY on s in [0, 0.7]!
    def _ours_tir_pred(th, X):
        R = X[:, 0]
        al, u2, s = _snell_feats(X)
        P = th[0] + al * (th[1] + th[2] * al) * (s + th[3])
        P = np.maximum(P, 1e-4)
        Q = 1.0 / (1.0 + u2 * P)
        sG = (1.0 - al) + al * Q
        return R - (R * al) / np.sqrt(u2 + sG * sG)

    # Fit on relative error to match TIR knee scaling across large R
    res_ours_tir = opt.least_squares(
        lambda th: (_ours_tir_pred(th, X_tir_tr) - r_tir_tr) / np.maximum(X_tir_tr[:, 0], 0.1),
        np.array([0.55, -2.4, 4.9, -0.2]),
        method="trf",
        max_nfev=400,
    )
    th_ours_tir = res_ours_tir.x

    # 2) Unconstrained 2D polynomial on (al, s) for dimensionless ratio w/(R*al) trained strictly on s in [0, 0.7]
    #    (No TIR asymptotic envelope 1/sqrt(u2 + sG^2)!)
    def _poly2d_design(al, s):
        cols = []
        for deg in range(5):
            for i in range(deg + 1):
                cols.append((al ** i) * (s ** (deg - i)))
        return np.column_stack(cols)

    al_tr, u2_tr, s_tr = _snell_feats(X_tir_tr)
    w_ratio_tr = (X_tir_tr[:, 0] - r_tir_tr) / np.maximum(X_tir_tr[:, 0] * al_tr, 1e-12)
    coef_poly_tir, _, _, _ = np.linalg.lstsq(_poly2d_design(al_tr, s_tr), w_ratio_tr, rcond=None)

    def _poly_no_env_pred(X):
        al, _, s = _snell_feats(X)
        w_rat = _poly2d_design(al, s) @ coef_poly_tir
        return X[:, 0] * (1.0 - al * w_rat)

    # 3) Raw-coordinate rational SR trained strictly on s in [0, 0.7]
    def _raw_rat_tir(th, X):
        R, H, D, eta = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
        return R * (th[0] + th[1] * eta * H + th[2] * R) / (1.0 + th[3] * eta * H + th[4] * D + th[5] * R)

    res_raw_tir = opt.least_squares(
        lambda th: (_raw_rat_tir(th, X_tir_tr) - r_tir_tr) / np.maximum(X_tir_tr[:, 0], 0.1),
        np.array([0.8, 0.5, 0.1, 0.5, 0.5, 0.1]),
        bounds=([-5, -5, -5, 0, 0, 0], [10, 10, 10, 20, 20, 20]),
        method="trf",
        max_nfev=400,
    )
    th_raw_tir = res_raw_tir.x

    # 4) LLM-SR ansatz trained strictly on s in [0, 0.7]
    res_llm_tir = opt.least_squares(
        lambda th: (snell_saved_llmsr(X_tir_tr, th) - r_tir_tr) / np.maximum(X_tir_tr[:, 0], 0.1),
        np.array([1.0, 0.2, 1.0]),
        bounds=([0.05, 0.0, 0.0], [5.0, 10.0, 10.0]),
        method="trf",
        max_nfev=400,
    )
    th_llm_tir = res_llm_tir.x

    snell_tir_ood = {}
    print("\n  [Part B3: Snell TIR Knee True Out-of-Box Extrapolation (Train s in [0, 0.7], Test s in (0.7, 0.999])]")
    for rname, X_ev, r_ev in [
        ("in_box_s_0_to_0p7", X_tir_in, r_tir_in),
        ("ood_grazing_tir_s_0p7_to_0p999", X_tir_ood, r_tir_ood),
    ]:
        # Evaluate BOTH r error AND physical underwater offset w = R - r (which determines Snell angle!)
        w_ev = X_ev[:, 0] - r_ev
        dr_r = float(np.max(r_ev) - np.min(r_ev))
        dr_w = float(np.max(w_ev) - np.min(w_ev))
        reg_out = {}
        for mname, fn in [
            ("Ours_LieEnv_trained_s_le_0p7", lambda X: _ours_tir_pred(th_ours_tir, X)),
            ("Ours_Eq8_canonical", snell_eq8_r),
            ("Verbatim_3step_Newton", lambda X: snell_opus_newton(X, 3)),
            ("LLM_SR_trained_s_le_0p7", lambda X: snell_saved_llmsr(X, th_llm_tir)),
            ("Poly2D_deg4_no_env_s_le_0p7", _poly_no_env_pred),
            ("Raw_Rational_SR_s_le_0p7", lambda X: _raw_rat_tir(th_raw_tir, X)),
        ]:
            r_pr = fn(X_ev)
            w_pr = X_ev[:, 0] - r_pr
            ev_r = compute_metrics(r_ev, r_pr, data_range=dr_r)
            ev_w = compute_metrics(w_ev, w_pr, data_range=dr_w)
            oob_rate = float(np.mean((r_pr < -1e-6) | (r_pr > X_ev[:, 0] + 1e-6)))
            reg_out[mname] = {
                "r_metrics": ev_r,
                "w_offset_metrics": ev_w,
                "physical_bounds_violation_rate": round(oob_rate, 5),
            }
        snell_tir_ood[rname] = reg_out
        print(f"    Regime {rname}:")
        for mname, v in reg_out.items():
            er, ew = v["r_metrics"], v["w_offset_metrics"]
            print(
                f"      {mname:30s}: r_PSNR={er['psnr_fp64_db']:6.2f} dB (Linf={er['linf_fp64']:.4f}) | "
                f"w_PSNR={ew['psnr_fp64_db']:6.2f} dB (w_MaxRel={ew['max_rel_err_fp64']:.3e}) | OOB={v['physical_bounds_violation_rate']*100:.2f}%"
            )

    return {
        "part_A_constant_transfer": {
            "snell_eta_transfer": snell_transfer,
            "planet_sky_ozone_transfer": planet_transfer,
        },
        "part_B_true_out_of_box_extrapolation": {
            "schwarzschild_d_ood": schwarzschild_ood,
            "airy_x_ood": airy_ood,
            "snell_tir_knee_ood": snell_tir_ood,
        },
    }


def main():
    t0 = time.perf_counter()
    d1 = run_deliverable_1()
    d2 = run_deliverable_2()
    d3 = run_deliverable_3()

    payload = {
        "meta": {
            "script": "code-supp/run_v2_math_cert_ood.py",
            "python_exe": sys.executable,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "constants": {
                "G_AIRY": G_AIRY,
                "BETA_C": BETA_C,
                "B_BAR_BOZZA": B_BAR_BOZZA,
                "EXP_B_BAR": EXP_B_BAR,
                "A_REM_GR": A_REM_GR,
            },
        },
        "deliverable_1_binary32_cert_and_32kernel_audit": d1,
        "deliverable_2_upgraded_flagships": d2,
        "deliverable_3_transfer_and_true_ood": d3,
    }

    out_path = ART / "results_v2_math_cert_ood.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} in {payload['meta']['elapsed_sec']}s.")


if __name__ == "__main__":
    main()
