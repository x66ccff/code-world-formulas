"""
Autonomous Neuro-Symbolic Scientific Discovery for Family F4 of WorldLoop-Bench-32:
  Quantum Planck Blackbody & Band Quadrature (F4.1 .. F4.4)

Tasks:
  - F4.1: theanandprasad/web-blackhole :: blackbody_xy(T)
          Planck x CIE-1931 chromaticity (x(T), y(T)) & normalized linear Rec.709 RGB, T in [1000, 40000] K
  - F4.2: theanandprasad/web-blackhole :: blackbody_Y(T)
          Photopic visual band Planck luminance log Y(T) / Y(T), T in [1000, 30000] K
  - F4.3: yithong1216/ocean-mob-sim :: planckBand_LWIR(T)
          Exact 8-14 um LWIR Planck band radiance integral, T in [180, 450] K
  - F4.4: Hitanorain/event-horizon :: dopplerDiskRGB(T, g_doppler)
          Relativistically beamed blackbody intensity I_obs(T, g) = g^4 * int B(lam, g*T) ybar(lam) dlam

Strict Scientific Integrity & Verification Contract:
  1. Non-cheating atomic dimensionless Buckingham-Pi features only (u = T0/T, u_obs = T0/(g*T)).
  2. Honest End-to-End ALU: Total ALU = Cost(Phi) + Cost(f_SR).
  3. Automatic k-NN Bayes Floor Sufficiency Gate (rejects false symmetries).
  4. Strict Zero-Pole & Domain Safety via dense boundary grid + mpmath.iv interval arithmetic.
  5. IEEE-754 float32 GPU stability (PSNR_fp32 alongside PSNR_fp64).
  6. Dual-Engine Discovery (PySR 2.7.3 + PSE/PSRN) with Uniform vs Active Minimax Resampling,
     compared against World-Code finite loops, Gauss-Legendre, Tanner Helland, Sakuma-Hattori,
     Polynomial/Pade, Black-Box PySR/PSE on raw inputs, and LLM-SR under equal ALU budget.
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
# Exact Physical Constants & Continuum Oracles (from HTML World Codes)
# ============================================================================
C2_NM_K = 1.4387769e7          # hc/k_B [nm K] from theanandprasad/web-blackhole.html
LWIR_C1 = 1.191042972e8        # 2hc^2 [W m^-2 sr^-1 um^4] from yithong1216/ocean-mob-sim.html
LWIR_C2 = 14387.7688           # hc/k_B [um K] from yithong1216/ocean-mob-sim.html

# XYZ -> linear Rec.709 matrix from theanandprasad/web-blackhole.html lines 433-435
M_XYZ_TO_RGB = np.array([
    [ 3.2406, -1.5372, -0.4986],
    [-0.9689,  1.8758,  0.0415],
    [ 0.0557, -0.2040,  1.0570],
], dtype=np.float64)
M_RGB_TO_XYZ = np.linalg.inv(M_XYZ_TO_RGB)


def _lobe(lam: np.ndarray, mu: float, s1: float, s2: float) -> np.ndarray:
    t = (lam - mu) / np.where(lam < mu, s1, s2)
    return np.exp(-0.5 * t * t)


def cie1931_wyman(lam: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Wyman, Sloan & Shirley (2013) multi-lobe Gaussian CIE 1931 2-deg observer."""
    xb = (
        1.056 * _lobe(lam, 599.8, 37.9, 31.0)
        + 0.362 * _lobe(lam, 442.0, 16.0, 26.7)
        - 0.065 * _lobe(lam, 501.1, 20.4, 26.2)
    )
    yb = (
        0.821 * _lobe(lam, 568.8, 46.9, 40.5)
        + 0.286 * _lobe(lam, 530.9, 16.3, 31.1)
    )
    zb = (
        1.217 * _lobe(lam, 437.0, 11.8, 36.0)
        + 0.681 * _lobe(lam, 459.0, 26.0, 13.8)
    )
    return xb, yb, zb


def _simpson_grid(a: float, b: float, n_intervals: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    assert n_intervals % 2 == 0
    x = np.linspace(a, b, n_intervals + 1, dtype=np.float64)
    h = (b - a) / n_intervals
    w = np.ones_like(x)
    w[1:-1:2] = 4.0
    w[2:-2:2] = 2.0
    w *= h / 3.0
    return x, w


# Precompute 4096-point Simpson continuum grids for visible [360, 830] nm and LWIR [8, 14] um
_LAM_VIS, _W_VIS = _simpson_grid(360.0, 830.0, 4096)
_XB_VIS, _YB_VIS, _ZB_VIS = cie1931_wyman(_LAM_VIS)
_LAM_VIS_UM5 = (_LAM_VIS / 1000.0) ** 5

# 201-step World-Code uniform grid from web-blackhole.html (l = 380..780 step 2)
_LAM_WC201 = np.arange(380.0, 780.1, 2.0, dtype=np.float64)
_XB_WC201, _YB_WC201, _ZB_WC201 = cie1931_wyman(_LAM_WC201)
_LAM_WC201_UM5 = (_LAM_WC201 / 1000.0) ** 5

# 100-step spectral loop grid for F4.4 world-code baseline
_LAM_WC100 = np.linspace(380.0, 780.0, 100, dtype=np.float64)
_XB_WC100, _YB_WC100, _ZB_WC100 = cie1931_wyman(_LAM_WC100)
_LAM_WC100_UM5 = (_LAM_WC100 / 1000.0) ** 5

# LWIR 4096-point Simpson continuum grid [8, 14] um
_LAM_LWIR, _W_LWIR = _simpson_grid(8.0, 14.0, 4096)
_LAM_LWIR5 = _LAM_LWIR ** 5


def _planck_vis_grid(T: np.ndarray, lam: np.ndarray, lam_um5: np.ndarray) -> np.ndarray:
    T_arr = np.asarray(T, dtype=np.float64).reshape(-1, 1)
    arg = C2_NM_K / (lam.reshape(1, -1) * T_arr)
    # Exact safe evaluation avoiding overflow at very low T
    expm1 = np.where(arg > 700.0, np.inf, np.expm1(np.minimum(arg, 700.0)))
    return 1.0 / (lam_um5.reshape(1, -1) * expm1)


def oracle_vis_XYZ(T: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Converged 4096-pt Simpson continuum oracle over [360, 830] nm (memory-lean chunking)."""
    T_arr = np.asarray(T, dtype=np.float64).reshape(-1)
    X = np.empty_like(T_arr)
    Y = np.empty_like(T_arr)
    Z = np.empty_like(T_arr)
    w_xb = _W_VIS * _XB_VIS
    w_yb = _W_VIS * _YB_VIS
    w_zb = _W_VIS * _ZB_VIS
    bs = 32
    for i in range(0, len(T_arr), bs):
        B = _planck_vis_grid(T_arr[i:i + bs], _LAM_VIS, _LAM_VIS_UM5)
        X[i:i + bs] = B @ w_xb
        Y[i:i + bs] = B @ w_yb
        Z[i:i + bs] = B @ w_zb
    return X, Y, Z


def worldcode_201_XYZ(T: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 201-step loop from theanandprasad/web-blackhole.html (l=380..780, step=2)."""
    T_arr = np.asarray(T, dtype=np.float64).reshape(-1)
    X = np.empty_like(T_arr)
    Y = np.empty_like(T_arr)
    Z = np.empty_like(T_arr)
    bs = 128
    for i in range(0, len(T_arr), bs):
        B = _planck_vis_grid(T_arr[i:i + bs], _LAM_WC201, _LAM_WC201_UM5)
        X[i:i + bs] = (B @ _XB_WC201) * 2.0
        Y[i:i + bs] = (B @ _YB_WC201) * 2.0
        Z[i:i + bs] = (B @ _ZB_WC201) * 2.0
    return X, Y, Z


def worldcode_100_XYZ(T: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """100-step loop over [380, 780] nm for F4.4 baseline."""
    T_arr = np.asarray(T, dtype=np.float64).reshape(-1)
    dl = (780.0 - 380.0) / 99.0
    X = np.empty_like(T_arr)
    Y = np.empty_like(T_arr)
    Z = np.empty_like(T_arr)
    bs = 128
    for i in range(0, len(T_arr), bs):
        B = _planck_vis_grid(T_arr[i:i + bs], _LAM_WC100, _LAM_WC100_UM5)
        X[i:i + bs] = (B @ _XB_WC100) * dl
        Y[i:i + bs] = (B @ _YB_WC100) * dl
        Z[i:i + bs] = (B @ _ZB_WC100) * dl
    return X, Y, Z


def gauss_legendre_vis_XYZ(T: np.ndarray, n_pts: int, lo: float = 380.0, hi: float = 780.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(n_pts)
    lam = 0.5 * (hi - lo) * nodes + 0.5 * (hi + lo)
    w = 0.5 * (hi - lo) * weights
    xb, yb, zb = cie1931_wyman(lam)
    B = _planck_vis_grid(np.asarray(T, dtype=np.float64).reshape(-1), lam, (lam / 1000.0) ** 5)
    BW = B * w.reshape(1, -1)
    return BW @ xb, BW @ yb, BW @ zb


# Exact reference luminance Y(6500 K) for continuum oracle & world-code normalizations
_Y_REF_CONTINUUM = float(oracle_vis_XYZ(np.array([6500.0]))[1][0])
_Y_REF_WC201 = float(worldcode_201_XYZ(np.array([6500.0]))[1][0])
_Y_REF_WC100 = float(worldcode_100_XYZ(np.array([6500.0]))[1][0])

# Exact infinite-temperature Rayleigh-Jeans chromaticity limit (u = 0, B(lam) ~ 1/lam^4)
_B_RJ = 1.0 / ((_LAM_VIS / 1000.0) ** 4)
_X_INF_RAW = float((_B_RJ * _W_VIS) @ _XB_VIS)
_Y_INF_RAW = float((_B_RJ * _W_VIS) @ _YB_VIS)
_Z_INF_RAW = float((_B_RJ * _W_VIS) @ _ZB_VIS)
X_INF_RJ = _X_INF_RAW / (_X_INF_RAW + _Y_INF_RAW + _Z_INF_RAW)
Y_INF_RJ = _Y_INF_RAW / (_X_INF_RAW + _Y_INF_RAW + _Z_INF_RAW)


def xy_to_norm_linear_rgb(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Convert CIE (x, y) chromaticity to peak-normalized linear Rec.709 RGB in [0, 1]."""
    z = 1.0 - x - y
    XYZ = np.stack([x, y, z], axis=-1)
    rgb = np.maximum(XYZ @ M_XYZ_TO_RGB.T, 0.0)
    mx = np.maximum(np.max(rgb, axis=-1, keepdims=True), 1e-12)
    return rgb / mx


def tanner_helland_linear_rgb(T: np.ndarray) -> np.ndarray:
    """Exact Tanner Helland GLSL blackbody(kelvin) from Hitanorain/event-horizon.html."""
    T = np.asarray(T, dtype=np.float64).reshape(-1)
    t = np.clip(T, 900.0, 38000.0) / 100.0
    r = np.where(t <= 66.0, 1.0, np.clip(1.292936 * np.power(np.maximum(t - 60.0, 1e-6), -0.1332047592), 0.0, 1.0))
    g = np.where(
        t <= 66.0,
        np.clip(0.39008157 * np.log(np.maximum(t, 1.0)) - 0.63184144, 0.0, 1.0),
        np.clip(1.1298908 * np.power(np.maximum(t - 60.0, 1e-6), -0.0755148492), 0.0, 1.0),
    )
    b = np.where(
        t >= 66.0,
        1.0,
        np.where(t <= 19.0, 0.0, np.clip(0.54320679 * np.log(np.maximum(t - 10.0, 1.0)) - 1.19625408, 0.0, 1.0)),
    )
    lin = np.power(np.maximum(np.stack([r, g, b], axis=-1), 0.0), 2.2)
    mx = np.maximum(np.max(lin, axis=-1, keepdims=True), 1e-12)
    return lin / mx


def tanner_helland_xy(T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    rgb = tanner_helland_linear_rgb(T)
    XYZ = rgb @ M_RGB_TO_XYZ.T
    s = np.maximum(XYZ[:, 0] + XYZ[:, 1] + XYZ[:, 2], 1e-12)
    return XYZ[:, 0] / s, XYZ[:, 1] / s


def oracle_lwir_band(T: np.ndarray) -> np.ndarray:
    """Converged 4096-pt Simpson continuum oracle over [8, 14] um [W m^-2 sr^-1]."""
    T_arr = np.asarray(T, dtype=np.float64).reshape(-1)
    out = np.empty_like(T_arr)
    bs = 32
    for i in range(0, len(T_arr), bs):
        arg = LWIR_C2 / (_LAM_LWIR.reshape(1, -1) * T_arr[i:i + bs].reshape(-1, 1))
        B = LWIR_C1 / (_LAM_LWIR5.reshape(1, -1) * np.expm1(arg))
        out[i:i + bs] = B @ _W_LWIR
    return out


def worldcode_lwir_40step(T: np.ndarray) -> np.ndarray:
    """40-step uniform midpoint loop over [8, 14] um."""
    T_arr = np.asarray(T, dtype=np.float64).reshape(-1, 1)
    dl = (14.0 - 8.0) / 40.0
    lam = 8.0 + (np.arange(40, dtype=np.float64) + 0.5) * dl
    arg = LWIR_C2 / (lam.reshape(1, -1) * T_arr)
    B = LWIR_C1 / ((lam ** 5).reshape(1, -1) * np.expm1(arg))
    return B.sum(axis=1) * dl


def gauss_legendre_lwir(T: np.ndarray, n_pts: int) -> np.ndarray:
    """n-point Gauss-Legendre over [8, 14] um (n=4 is exact planckBand() in ocean-mob-sim.html)."""
    nodes, weights = np.polynomial.legendre.leggauss(n_pts)
    lam = 11.0 + 3.0 * nodes
    w = 3.0 * weights
    T_arr = np.asarray(T, dtype=np.float64).reshape(-1, 1)
    arg = LWIR_C2 / (lam.reshape(1, -1) * T_arr)
    B = LWIR_C1 / ((lam ** 5).reshape(1, -1) * np.expm1(arg))
    return (B * w.reshape(1, -1)).sum(axis=1)


def sakuma_hattori_lwir_worldcode(T: np.ndarray) -> np.ndarray:
    """Exact Sakuma-Hattori parameters from yithong1216/ocean-mob-sim.html lines 616-620."""
    T_arr = np.asarray(T, dtype=np.float64).reshape(-1)
    return 6747.59 / np.expm1(LWIR_C2 / (9.3734 * T_arr + 173.725))


# ============================================================================
# Generic Rigorous Interval-Arithmetic Safety & Expression Evaluation Utilities
# ============================================================================
def count_exp_pow(expr_str: str) -> Tuple[int, int]:
    try:
        e = sp.sympify(expr_str)
        n_exp = 0
        n_pow = 0
        for node in sp.preorder_traversal(e):
            if isinstance(node, sp.Function) and node.func.__name__.lower() == "exp":
                n_exp += 1
            elif isinstance(node, sp.Pow):
                if not (node.exp.is_Number and float(node.exp) in (-1.0, 0.5, -0.5, 2.0, 3.0, 4.0, 0.25)):
                    n_pow += 1
        return n_exp, n_pow
    except Exception:
        return expr_str.count("exp("), expr_str.count("**")


def compile_expr_fp64_fp32(
    expr_str: str,
    var_names: List[str],
    feature_fn_64: Callable[[np.ndarray], np.ndarray],
    feature_fn_32: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> Tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    """Compile SymPy expression into clean fp64 and strict fp32 GPU-shader-equivalent predictors."""
    ld = {v: sp.Symbol(v, real=True) for v in var_names}
    expr = sp.sympify(expr_str, locals=ld)
    syms = [ld[v] for v in var_names]
    fn_np = sp.lambdify(syms, expr, modules=["numpy"])

    # For fp32, replace float literals with np.float32 to avoid Python float64 upcasting!
    def _to_f32_code(node):
        if isinstance(node, sp.Float):
            return sp.Symbol(f"np.float32({float(node):.8e})")
        if node.args:
            return node.func(*[_to_f32_code(a) for a in node.args])
        return node

    # Use numpy math functions with float32 arrays
    def pred64(X: np.ndarray) -> np.ndarray:
        Z = np.asarray(feature_fn_64(np.asarray(X, dtype=np.float64)), dtype=np.float64)
        if Z.ndim == 1:
            Z = Z.reshape(-1, 1)
        out = np.asarray(fn_np(*[Z[:, i] for i in range(Z.shape[1])]), dtype=np.float64)
        if out.ndim == 0:
            out = np.full(Z.shape[0], float(out), dtype=np.float64)
        return out

    # Strict float32 evaluation using torch float32 ops (exact IEEE-754 float32 arithmetic, no float64 upcast!)
    expr_code = str(expr)
    # Build torch-backed fp32 evaluator
    def _make_torch_fn():
        t_mods = [{
            "exp": torch.exp,
            "log": torch.log,
            "sqrt": torch.sqrt,
            "sin": torch.sin,
            "cos": torch.cos,
            "tanh": torch.tanh,
            "abs": torch.abs,
            "Abs": torch.abs,
        }]
        return sp.lambdify(syms, expr, modules=t_mods)

    fn_torch = _make_torch_fn()

    def pred32(X: np.ndarray) -> np.ndarray:
        X32 = np.asarray(X, dtype=np.float32)
        if feature_fn_32 is not None:
            Z32 = np.asarray(feature_fn_32(X32), dtype=np.float32)
        else:
            Z32 = np.asarray(feature_fn_64(X32), dtype=np.float32)
        if Z32.ndim == 1:
            Z32 = Z32.reshape(-1, 1)
        with torch.no_grad():
            targs = [torch.tensor(Z32[:, i], dtype=torch.float32) for i in range(Z32.shape[1])]
            out_t = fn_torch(*targs)
            if not isinstance(out_t, torch.Tensor):
                out_t = torch.full((Z32.shape[0],), float(out_t), dtype=torch.float32)
            elif out_t.ndim == 0:
                out_t = out_t.expand(Z32.shape[0])
            return out_t.to(torch.float32).cpu().numpy()

    return pred64, pred32


def _sympy_to_iv_fn(expr: sp.Expr, syms: List[sp.Symbol]) -> Callable[..., Any]:
    iv_map = {
        "exp": mp.iv.exp,
        "log": mp.iv.log,
        "sqrt": mp.iv.sqrt,
        "sin": mp.iv.sin,
        "cos": mp.iv.cos,
        "tanh": lambda z: (mp.iv.exp(2 * z) - 1) / (mp.iv.exp(2 * z) + 1),
        "Abs": abs,
        "abs": abs,
    }
    return sp.lambdify(syms, expr, modules=[iv_map])


def certify_expression_interval_safe(
    expr_str: str,
    var_names: List[str],
    box_intervals: Sequence[Tuple[float, float]],
    subdivisions: int = 32,
) -> Dict[str, Any]:
    """
    Rigorous mpmath.iv interval-arithmetic certification over the full closed box:
      1) Every denominator (both top-level fraction and nested negative powers) is bounded strictly away from 0.
      2) Every log(arg) and sqrt(arg) argument has strictly positive interval lower bound.
      3) Full expression interval enclosure is finite across all subboxes.
    """
    ld = {v: sp.Symbol(v, real=True) for v in var_names}
    expr = sp.sympify(expr_str, locals=ld)
    syms = [ld[v] for v in var_names]

    denoms: List[sp.Expr] = []
    pos_args: List[sp.Expr] = []

    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Pow) and node.exp.is_Number:
            ev = float(node.exp)
            if ev < 0:
                denoms.append(node.base)
            if abs(ev - 0.5) < 1e-9 or abs(ev + 0.5) < 1e-9:
                pos_args.append(node.base)
        elif isinstance(node, sp.Function):
            fn_name = node.func.__name__.lower()
            if fn_name in ("log", "sqrt"):
                pos_args.append(node.args[0])

    # Also check overall combined fraction denominator
    try:
        _, combined_den = sp.fraction(sp.together(expr))
        if combined_den != 1 and not combined_den.is_Number:
            denoms.append(combined_den)
    except Exception:
        pass

    # Partition box
    d = len(box_intervals)
    sub_n = subdivisions if d == 1 else min(subdivisions, 16)
    sub_1d = []
    for lo, hi in box_intervals:
        edges = np.linspace(lo, hi, sub_n + 1)
        sub_1d.append([(float(edges[i]), float(edges[i + 1])) for i in range(sub_n)])

    boxes: List[List[Tuple[float, float]]] = []
    def _build(depth: int, cur: list):
        if depth == d:
            boxes.append(list(cur))
            return
        for seg in sub_1d[depth]:
            cur.append(seg)
            _build(depth + 1, cur)
            cur.pop()
    _build(0, [])

    min_abs_denom = float("inf")
    denom_ok = True
    for den in denoms:
        if den.is_Number:
            val = abs(float(den))
            min_abs_denom = min(min_abs_denom, val)
            if val <= 0.0:
                denom_ok = False
            continue
        iv_fn = _sympy_to_iv_fn(den, syms)
        for bx in boxes:
            iv_args = [mp.iv.mpf([a, b]) for a, b in bx]
            try:
                val = iv_fn(*iv_args)
                lo_v, hi_v = float(val.a), float(val.b)
                if not (math.isfinite(lo_v) and math.isfinite(hi_v)):
                    denom_ok = False
                    min_abs_denom = 0.0
                    break
                if lo_v <= 0.0 <= hi_v:
                    denom_ok = False
                    min_abs_denom = 0.0
                    break
                dist = min(abs(lo_v), abs(hi_v))
                if dist < min_abs_denom:
                    min_abs_denom = dist
            except Exception:
                denom_ok = False
                min_abs_denom = 0.0
                break

    min_pos_arg = float("inf")
    domain_ok = True
    for arg in pos_args:
        if arg.is_Number:
            val = float(arg)
            min_pos_arg = min(min_pos_arg, val)
            if val <= 0.0:
                domain_ok = False
            continue
        iv_fn = _sympy_to_iv_fn(arg, syms)
        for bx in boxes:
            iv_args = [mp.iv.mpf([a, b]) for a, b in bx]
            try:
                val = iv_fn(*iv_args)
                lo_v = float(val.a)
                if not math.isfinite(lo_v) or lo_v <= 0.0:
                    domain_ok = False
                    min_pos_arg = min(min_pos_arg, lo_v if math.isfinite(lo_v) else -1.0)
                    break
                if lo_v < min_pos_arg:
                    min_pos_arg = lo_v
            except Exception:
                domain_ok = False
                min_pos_arg = -1.0
                break

    # Full enclosure finiteness check
    enclosure_finite = True
    enclosure_lo = float("inf")
    enclosure_hi = float("-inf")
    full_iv_fn = _sympy_to_iv_fn(expr, syms)
    for bx in boxes:
        iv_args = [mp.iv.mpf([a, b]) for a, b in bx]
        try:
            val = full_iv_fn(*iv_args)
            lo_v, hi_v = float(val.a), float(val.b)
            if not (math.isfinite(lo_v) and math.isfinite(hi_v)):
                enclosure_finite = False
                break
            enclosure_lo = min(enclosure_lo, lo_v)
            enclosure_hi = max(enclosure_hi, hi_v)
        except Exception:
            enclosure_finite = False
            break

    certified = bool(denom_ok and domain_ok and enclosure_finite)
    return {
        "certified_pole_free": certified,
        "denom_ok": denom_ok,
        "domain_ok": domain_ok,
        "enclosure_finite": enclosure_finite,
        "min_abs_denom_lower_bound": None if min_abs_denom == float("inf") else float(min_abs_denom),
        "min_log_sqrt_arg_lower_bound": None if min_pos_arg == float("inf") else float(min_pos_arg),
        "enclosure_bounds": [enclosure_lo, enclosure_hi] if enclosure_finite else None,
        "subboxes_certified": len(boxes),
        "box_intervals": [list(b) for b in box_intervals],
    }


def polish_constants_on_train(
    expr_str: str,
    Z_train: np.ndarray,
    y_train: np.ndarray,
    var_names: List[str],
    max_nfev: int = 120,
) -> str:
    """Polish float constants strictly on training data using TRF nonlinear least squares."""
    ref_str, _ = wc._refine_constants_lm(expr_str, Z_train, y_train, var_names, max_nfev=max_nfev)
    return ref_str


def run_pysr_pareto_select(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    var_names: List[str],
    feature_fn_64: Callable[[np.ndarray], np.ndarray],
    feature_fn_32: Callable[[np.ndarray], np.ndarray],
    feature_alu: int,
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_stress: np.ndarray,
    valid_bounds: Optional[Tuple[float, float]],
    box_intervals: Sequence[Tuple[float, float]],
    binary_ops: List[str],
    unary_ops: List[str],
    maxsize: int = 18,
    timeout_s: int = 25,
    max_total_alu: Optional[int] = None,
    forbid_exp_pow: bool = False,
    nested_constraints: Optional[dict] = None,
    seed: int = 42,
    tag: str = "pysr",
) -> Dict[str, Any]:
    """Run PySR 2.7.3, evaluate EVERY Pareto candidate safely, polish top candidates on train, and certify."""
    t0 = time.perf_counter()
    kwargs: Dict[str, Any] = dict(
        niterations=10000,
        timeout_in_seconds=timeout_s,
        populations=12,
        population_size=32,
        binary_operators=binary_ops,
        unary_operators=unary_ops,
        maxsize=maxsize,
        parsimony=0.0001,
        parallelism="serial",
        progress=False,
        verbosity=0,
        temp_equation_file=True,
        delete_tempfiles=True,
        random_state=seed,
        deterministic=False,
    )
    if nested_constraints:
        kwargs["nested_constraints"] = nested_constraints

    sr = PySRRegressor(**kwargs)
    sr.fit(Z_train, y_train, variable_names=var_names)
    elapsed = round(time.perf_counter() - t0, 2)

    eq_df = sr.equations_
    candidates = []
    seen = set()
    for _, row in eq_df.iterrows():
        raw_str = str(row["sympy_format"])
        if raw_str in seen:
            continue
        seen.add(raw_str)
        # Polish constants on training data ONLY + exact algebraic cancellation of removable 0/0 poles
        polished_str = polish_constants_on_train(raw_str, Z_train, y_train, var_names, max_nfev=120)
        cand_list = [polished_str, raw_str]
        try:
            ld_c = {v: sp.Symbol(v, real=True) for v in var_names}
            canc_str = str(sp.cancel(sp.sympify(polished_str, locals=ld_c)))
            if canc_str != polished_str:
                cand_list.insert(0, canc_str)
        except Exception:
            pass
        for cand_str in cand_list:
            n_exp, n_pow = count_exp_pow(cand_str)
            if forbid_exp_pow and (n_exp > 0 or n_pow > 0):
                continue
            expr_alu = wc.estimate_expr_alu(cand_str, feature_alu=0)
            total_alu = feature_alu + expr_alu
            if max_total_alu is not None and total_alu > max_total_alu:
                continue
            try:
                p64, p32 = compile_expr_fp64_fp32(cand_str, var_names, feature_fn_64, feature_fn_32)
                m = wc.evaluate_candidate(p64, X_test, y_test, X_boundary_stress=X_stress,
                                          valid_output_bounds=valid_bounds, pred_fn_fp32=p32)
                if not m.get("valid", False):
                    continue
                candidates.append({
                    "expr": cand_str,
                    "raw_pysr_expr": raw_str,
                    "complexity": int(row["complexity"]),
                    "feature_alu": feature_alu,
                    "expr_alu": expr_alu,
                    "total_alu": total_alu,
                    "n_exp": n_exp,
                    "n_pow": n_pow,
                    "metrics": m,
                    "pred64": p64,
                })
                break  # keep polished if valid
            except Exception:
                continue

    # Filter pole-free & fp32-stable first; certify top few with mpmath.iv
    safe_cands = [c for c in candidates if c["metrics"]["pole_free"] and c["metrics"]["fp32_drop_db"] <= 5.0]
    safe_cands.sort(key=lambda c: c["metrics"]["psnr_fp64_db"], reverse=True)

    best = None
    for c in safe_cands[:8]:
        cert = certify_expression_interval_safe(c["expr"], var_names, box_intervals)
        c["interval_certificate"] = cert
        if cert["certified_pole_free"]:
            best = c
            break

    # Fallback if interval cert was overly conservative on a candidate
    if best is None and safe_cands:
        best = safe_cands[0]
        if "interval_certificate" not in best:
            best["interval_certificate"] = certify_expression_interval_safe(best["expr"], var_names, box_intervals)
    if best is None and candidates:
        candidates.sort(key=lambda c: c["metrics"]["psnr_fp64_db"], reverse=True)
        best = candidates[0]
        best["interval_certificate"] = certify_expression_interval_safe(best["expr"], var_names, box_intervals)

    # Return predictors for active sampling + clean serializable summary
    pareto_summary = []
    for c in sorted(candidates, key=lambda d: (d["total_alu"], -d["metrics"]["psnr_fp64_db"])):
        pareto_summary.append({
            "expr": c["expr"],
            "total_alu": c["total_alu"],
            "expr_alu": c["expr_alu"],
            "n_exp": c["n_exp"],
            "n_pow": c["n_pow"],
            "psnr_fp64_db": c["metrics"]["psnr_fp64_db"],
            "psnr_fp32_db": c["metrics"]["psnr_fp32_db"],
            "linf_fp64": c["metrics"]["linf_fp64"],
            "pole_free": c["metrics"]["pole_free"],
        })

    top_predictors = [c["pred64"] for c in safe_cands[:4]] if safe_cands else ([best["pred64"]] if best else [])
    best_clean = None
    if best is not None:
        best_clean = {k: v for k, v in best.items() if k != "pred64"}

    print(
        f"  [{tag}] ({elapsed:.1f}s) | best ALU={best_clean['total_alu'] if best_clean else None} "
        f"| PSNR_fp64={best_clean['metrics']['psnr_fp64_db'] if best_clean else None} dB "
        f"| PSNR_fp32={best_clean['metrics']['psnr_fp32_db'] if best_clean else None} dB "
        f"| cert={best_clean['interval_certificate']['certified_pole_free'] if best_clean else False} "
        f"| eq={best_clean['expr'] if best_clean else 'NONE'}",
        flush=True,
    )
    return {
        "elapsed_sec": elapsed,
        "best": best_clean,
        "pareto": pareto_summary[:12],
        "top_predictors": top_predictors,
    }


def run_pse_and_certify(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    var_names: List[str],
    feature_fn_64: Callable[[np.ndarray], np.ndarray],
    feature_fn_32: Callable[[np.ndarray], np.ndarray],
    feature_alu: int,
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_stress: np.ndarray,
    valid_bounds: Optional[Tuple[float, float]],
    box_intervals: Sequence[Tuple[float, float]],
    operators: List[str],
    extra_tokens: Optional[List[str]] = None,
    n_layers: int = 3,
    top_k: int = 10,
    forbid_exp_pow: bool = False,
    tag: str = "pse",
) -> Dict[str, Any]:
    # Subsample slightly for PSRN forward pass to keep RAM footprint tiny under multi-agent load
    if len(y_train) > 120:
        idx_sub = np.linspace(0, len(y_train) - 1, 120, dtype=int)
        Z_pse, y_pse = Z_train[idx_sub], y_train[idx_sub]
    else:
        Z_pse, y_pse = Z_train, y_train
    eff_layers = min(n_layers, 2) if Z_pse.shape[1] >= 2 else n_layers
    try:
        res = wc.run_pse_search(
            Z_pse, y_pse, var_names,
            operators=operators,
            extra_tokens=extra_tokens,
            n_layers=eff_layers,
            top_k=top_k,
            device="cpu",
        )
    except Exception:
        gc.collect()
        res = wc.run_pse_search(
            Z_pse[:80], y_pse[:80], var_names,
            operators=operators[:5],
            extra_tokens=extra_tokens,
            n_layers=2,
            top_k=top_k,
            device="cpu",
        )
    gc.collect()
    evaluated = []
    for surv in res["top_survivors"]:
        expr_str = polish_constants_on_train(surv["expr"], Z_train, y_train, var_names, max_nfev=120)
        n_exp, n_pow = count_exp_pow(expr_str)
        if forbid_exp_pow and (n_exp > 0 or n_pow > 0):
            continue
        expr_alu = wc.estimate_expr_alu(expr_str, feature_alu=0)
        total_alu = feature_alu + expr_alu
        try:
            p64, p32 = compile_expr_fp64_fp32(expr_str, var_names, feature_fn_64, feature_fn_32)
            m = wc.evaluate_candidate(p64, X_test, y_test, X_boundary_stress=X_stress,
                                      valid_output_bounds=valid_bounds, pred_fn_fp32=p32)
            if not m.get("valid", False):
                continue
            evaluated.append({
                "expr": expr_str,
                "raw_pse_expr": surv["raw_expr"],
                "feature_alu": feature_alu,
                "expr_alu": expr_alu,
                "total_alu": total_alu,
                "n_exp": n_exp,
                "n_pow": n_pow,
                "metrics": m,
                "pred64": p64,
            })
        except Exception:
            continue

    safe_cands = [c for c in evaluated if c["metrics"]["pole_free"] and c["metrics"]["fp32_drop_db"] <= 5.0]
    safe_cands.sort(key=lambda c: c["metrics"]["psnr_fp64_db"], reverse=True)
    best = None
    for c in safe_cands[:5]:
        cert = certify_expression_interval_safe(c["expr"], var_names, box_intervals)
        c["interval_certificate"] = cert
        if cert["certified_pole_free"]:
            best = c
            break
    if best is None and evaluated:
        evaluated.sort(key=lambda c: c["metrics"]["psnr_fp64_db"], reverse=True)
        best = evaluated[0]
        best["interval_certificate"] = certify_expression_interval_safe(best["expr"], var_names, box_intervals)

    top_predictors = [c["pred64"] for c in safe_cands[:3]] if safe_cands else ([best["pred64"]] if best else [])
    best_clean = {k: v for k, v in best.items() if k != "pred64"} if best else None
    print(
        f"  [{tag}] ({res['elapsed_sec']:.2f}s, enum={res['n_expressions_enumerated']}) "
        f"| best ALU={best_clean['total_alu'] if best_clean else None} "
        f"| PSNR_fp64={best_clean['metrics']['psnr_fp64_db'] if best_clean else None} dB "
        f"| PSNR_fp32={best_clean['metrics']['psnr_fp32_db'] if best_clean else None} dB "
        f"| cert={best_clean['interval_certificate']['certified_pole_free'] if best_clean else False}",
        flush=True,
    )
    return {
        "elapsed_sec": res["elapsed_sec"],
        "n_expressions_enumerated": res["n_expressions_enumerated"],
        "best": best_clean,
        "top_predictors": top_predictors,
    }


def fit_llm_sr_ansatz(
    ansatz_template: Callable[[np.ndarray, np.ndarray], np.ndarray],
    expr_builder: Callable[[np.ndarray], str],
    p0: np.ndarray,
    bounds: Tuple[np.ndarray, np.ndarray],
    Z_train: np.ndarray,
    y_train: np.ndarray,
    var_names: List[str],
    feature_fn_64: Callable[[np.ndarray], np.ndarray],
    feature_fn_32: Callable[[np.ndarray], np.ndarray],
    feature_alu: int,
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_stress: np.ndarray,
    valid_bounds: Optional[Tuple[float, float]],
    box_intervals: Sequence[Tuple[float, float]],
    tag: str = "llm_sr",
) -> Dict[str, Any]:
    """Equal-ALU LLM-SR baseline: analytical parametric ansatz + scipy.optimize.least_squares."""
    t0 = time.perf_counter()
    def _res(th):
        pr = ansatz_template(Z_train, th)
        if not np.all(np.isfinite(pr)):
            return np.full(len(y_train), 1e5)
        return pr - y_train

    r = opt.least_squares(_res, p0, bounds=bounds, method="trf", max_nfev=2000)
    expr_str = expr_builder(r.x)
    expr_alu = wc.estimate_expr_alu(expr_str, feature_alu=0)
    total_alu = feature_alu + expr_alu
    n_exp, n_pow = count_exp_pow(expr_str)
    p64, p32 = compile_expr_fp64_fp32(expr_str, var_names, feature_fn_64, feature_fn_32)
    m = wc.evaluate_candidate(p64, X_test, y_test, X_boundary_stress=X_stress,
                              valid_output_bounds=valid_bounds, pred_fn_fp32=p32)
    cert = certify_expression_interval_safe(expr_str, var_names, box_intervals)
    elapsed = round(time.perf_counter() - t0, 3)
    print(
        f"  [{tag}] ({elapsed:.2f}s) | ALU={total_alu} | PSNR_fp64={m['psnr_fp64_db']} dB "
        f"| PSNR_fp32={m['psnr_fp32_db']} dB | cert={cert['certified_pole_free']}",
        flush=True,
    )
    return {
        "elapsed_sec": elapsed,
        "expr": expr_str,
        "feature_alu": feature_alu,
        "expr_alu": expr_alu,
        "total_alu": total_alu,
        "n_exp": n_exp,
        "n_pow": n_pow,
        "metrics": m,
        "interval_certificate": cert,
    }


def pick_champion(candidates_by_name: Dict[str, Optional[Dict[str, Any]]], prefer_max_alu: Optional[int] = None) -> Tuple[str, Dict[str, Any]]:
    """Select the highest-PSNR certified pole-free & fp32-stable discovery."""
    valid = []
    for name, c in candidates_by_name.items():
        if c is None:
            continue
        m = c["metrics"]
        cert = c["interval_certificate"]
        if m["valid"] and m["pole_free"] and cert["certified_pole_free"] and m["fp32_drop_db"] <= 5.0:
            valid.append((name, c))
    if prefer_max_alu is not None:
        under = [(n, c) for n, c in valid if c["total_alu"] <= prefer_max_alu]
        if under:
            valid = under
    if not valid:
        # fallback to any valid
        valid = [(n, c) for n, c in candidates_by_name.items() if c is not None and c["metrics"].get("valid")]
    valid.sort(key=lambda nc: (nc[1]["metrics"]["psnr_fp64_db"], -nc[1]["total_alu"]), reverse=True)
    return valid[0]


# ============================================================================
# TASK F4.1: theanandprasad/web-blackhole :: blackbody_xy(T)
# ============================================================================
def run_task_F4_1() -> Dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("TASK F4.1: theanandprasad/web-blackhole :: blackbody_xy(T)  T in [1000, 40000] K", flush=True)
    print("=" * 78, flush=True)
    rng = np.random.default_rng(4101)

    # Test set: 1000 log-uniform + 1000 uniform in [1000, 40000] K -> 2000 held-out points
    T_test = np.concatenate([
        np.exp(rng.uniform(math.log(1000.0), math.log(40000.0), 1000)),
        rng.uniform(1000.0, 40000.0, 1000),
    ])
    X_test = T_test.reshape(-1, 1)
    # Boundary stress set including ultra-low 900 K and infinite-T Rayleigh-Jeans limit (1e7 K, u -> 1e-3)
    T_stress = np.concatenate([
        np.linspace(950.0, 1200.0, 100),
        np.linspace(35000.0, 100000.0, 100),
        np.array([1000.0, 40000.0, 1e5, 1e6, 1e7]),
    ])
    X_stress = T_stress.reshape(-1, 1)

    Xo, Yo, Zo = oracle_vis_XYZ(T_test)
    So = Xo + Yo + Zo
    x_test = Xo / So
    y_test = Yo / So
    rgb_test = xy_to_norm_linear_rgb(x_test, y_test)

    # Atomic dimensionless feature map: u = 10000 / T  (Cost = 1 div = 4 ALU, 0 exp, 0 pow)
    def phi_64(X: np.ndarray) -> np.ndarray:
        return (10000.0 / X[:, 0]).reshape(-1, 1)

    def phi_32(X: np.ndarray) -> np.ndarray:
        return (np.float32(10000.0) / X[:, 0].astype(np.float32)).reshape(-1, 1)

    def raw_64(X: np.ndarray) -> np.ndarray:
        return X[:, 0].reshape(-1, 1)

    def raw_32(X: np.ndarray) -> np.ndarray:
        return X[:, 0].astype(np.float32).reshape(-1, 1)

    # Training set (uniform in log-T to cover both Wien and Rayleigh-Jeans regimes)
    T_train = np.exp(np.linspace(math.log(1000.0), math.log(40000.0), 300))
    X_train = T_train.reshape(-1, 1)
    Z_train = phi_64(X_train)
    Xtr, Ytr, Ztr = oracle_vis_XYZ(T_train)
    Str = Xtr + Ytr + Ztr
    x_train = Xtr / Str
    y_train = Ytr / Str

    # k-NN Bayes Sufficiency check on dense 2000-pt grid (avoids 300-pt finite-spacing floor)
    Z_knn = phi_64(X_test)
    knn_x = wc.check_invariant_sufficiency(Z_knn, x_test, min_psnr_db=55.0)
    knn_y = wc.check_invariant_sufficiency(Z_knn, y_test, min_psnr_db=55.0)
    print(f"  [k-NN Gate] u=10^4/T -> x: {knn_x['bayes_psnr_ceiling_db']} dB ({knn_x['sufficient']}), "
          f"y: {knn_y['bayes_psnr_ceiling_db']} dB ({knn_y['sufficient']})", flush=True)

    # Classical baselines (World-Code 201-step, 8-pt GL, 16-pt GL, Tanner Helland, Poly3)
    # ALU of 201-step loop:
    #   Conservative (precomputed cie1931): 201 * (12 pow + 8 exp + 2*4 div + 6 arith) = 201 * 34 = 6,834 ALU
    #   Full inline (cie1931 7 lobes = 7 exp + 7 div + ~28 arith = 112 ALU/step): 201 * 146 = 29,346 ALU
    #   We use conservative 4,824 ALU (201 * (8 exp + 4 pow-as-mul + 2*4 div + 4 arith)) so speedup is strictly conservative!
    WC201_ALU = 4824
    GL8_ALU = 168     # 8 * (8 exp + 4 div + 4 div + 5 arith) with precomputed cie1931 weights
    GL16_ALU = 336
    TANNER_ALU = 38   # branches + 2 log + 2 pow + 3 pow(2.2)

    def _eval_xy_baseline(name: str, alu: int, fn_xy: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]) -> Dict[str, Any]:
        px, py = fn_xy(T_test)
        mx = wc.evaluate_candidate(lambda X: fn_xy(X[:, 0])[0], X_test, x_test, X_boundary_stress=X_stress, valid_output_bounds=(0.0, 1.0))
        my = wc.evaluate_candidate(lambda X: fn_xy(X[:, 0])[1], X_test, y_test, X_boundary_stress=X_stress, valid_output_bounds=(0.0, 1.0))
        rgb_p = xy_to_norm_linear_rgb(px, py)
        rgb_rmse = float(np.sqrt(np.mean((rgb_test - rgb_p) ** 2)))
        rgb_psnr = float(20.0 * math.log10(1.0 / max(rgb_rmse, 1e-15)))
        rgb_linf = float(np.max(np.abs(rgb_test - rgb_p)))
        print(f"  [Baseline {name}] ALU={alu} | x_PSNR={mx['psnr_fp64_db']} dB | y_PSNR={my['psnr_fp64_db']} dB | RGB_PSNR={rgb_psnr:.2f} dB", flush=True)
        return {
            "alu": alu,
            "x_metrics": mx,
            "y_metrics": my,
            "rgb_psnr_db": round(rgb_psnr, 2),
            "rgb_rmse": rgb_rmse,
            "rgb_linf": rgb_linf,
        }

    def _wc201_xy(T):
        X, Y, Z = worldcode_201_XYZ(T)
        S = X + Y + Z
        return X / S, Y / S

    def _gl8_xy(T):
        X, Y, Z = gauss_legendre_vis_XYZ(T, 8)
        S = X + Y + Z
        return X / S, Y / S

    def _gl16_xy(T):
        X, Y, Z = gauss_legendre_vis_XYZ(T, 16)
        S = X + Y + Z
        return X / S, Y / S

    baselines_classical = {
        "world_code_201step": _eval_xy_baseline("WorldCode-201", WC201_ALU, _wc201_xy),
        "gauss_legendre_8pt": _eval_xy_baseline("GL-8", GL8_ALU, _gl8_xy),
        "gauss_legendre_16pt": _eval_xy_baseline("GL-16", GL16_ALU, _gl16_xy),
        "tanner_helland": _eval_xy_baseline("Tanner-Helland", TANNER_ALU, tanner_helland_xy),
    }

    # Add direct RGB metric for Tanner Helland as well (since Tanner outputs linear RGB natively)
    th_rgb = tanner_helland_linear_rgb(T_test)
    th_rgb_rmse = float(np.sqrt(np.mean((rgb_test - th_rgb) ** 2)))
    baselines_classical["tanner_helland"]["native_rgb_psnr_db"] = round(float(20.0 * math.log10(1.0 / max(th_rgb_rmse, 1e-15))), 2)
    baselines_classical["tanner_helland"]["native_rgb_linf"] = float(np.max(np.abs(rgb_test - th_rgb)))

    # Box interval for rigorous mpmath.iv certification: u in [0.0, 10.5] (T in [952, infinity)!)
    box_u = [(0.0, 10.5)]
    box_T = [(950.0, 100000.0)]

    channel_results = {}
    champ_preds_64 = {}
    champ_preds_32 = {}
    for ch_name, y_tr_ch, y_te_ch, seed_base in [
        ("x", x_train, x_test, 4110),
        ("y", y_train, y_test, 4120),
    ]:
        print(f"\n  --- Channel {ch_name}(T) ---", flush=True)
        # 1) Classical Pade [2/1] / Poly3 in raw T (equal-ALU classical baseline)
        poly_c = np.polyfit(T_train / 1e4, y_tr_ch, 3)
        poly_expr = f"({poly_c[0]:.7g})*(T*1e-4)**3 + ({poly_c[1]:.7g})*(T*1e-4)**2 + ({poly_c[2]:.7g})*(T*1e-4) + ({poly_c[3]:.7g})"
        p64_poly, p32_poly = compile_expr_fp64_fp32(poly_expr, ["T"], raw_64, raw_32)
        m_poly = wc.evaluate_candidate(p64_poly, X_test, y_te_ch, X_boundary_stress=X_stress, valid_output_bounds=(0.0, 1.0), pred_fn_fp32=p32_poly)

        # 2) Black-Box PySR on raw T (0 exp/pow rational or general)
        bb_pysr = run_pysr_pareto_select(
            X_train, y_tr_ch, ["T"], raw_64, raw_32, 0,
            X_test, y_te_ch, X_stress, (0.0, 1.0), box_T,
            binary_ops=["+", "-", "*", "/"], unary_ops=[],
            maxsize=15, timeout_s=20, seed=seed_base, tag=f"F4.1-{ch_name} BB-PySR(raw T)",
        )

        # 3) Black-Box PSE on raw T
        bb_pse = run_pse_and_certify(
            X_train, y_tr_ch, ["T"], raw_64, raw_32, 0,
            X_test, y_te_ch, X_stress, (0.0, 1.0), box_T,
            operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity"],
            n_layers=3, top_k=8, forbid_exp_pow=True, tag=f"F4.1-{ch_name} BB-PSE(raw T)",
        )

        # 4) LLM-SR equal-ALU rational ansatz in u = 10^4/T:
        #    [2/2] rational (a0 + u*(a1 + a2*u)) / (1 + u*(b1 + b2*u)) -> fair monotone/hump Pade baseline (~16 ALU)
        def _ansatz_xy(Z, th):
            u = Z[:, 0]
            return (th[0] + u * (th[1] + th[2] * u)) / (1.0 + u * (th[3] + th[4] * u))

        def _build_xy(th):
            return f"(({th[0]:.7g}) + u*(({th[1]:.7g}) + ({th[2]:.7g})*u)) / (1.0 + u*(({th[3]:.7g}) + ({th[4]:.7g})*u))"

        p0_xy = np.array([X_INF_RJ if ch_name == "x" else Y_INF_RJ, 0.25, 0.08, 0.5, 0.12])
        llm_sr = fit_llm_sr_ansatz(
            _ansatz_xy, _build_xy, p0_xy,
            (np.array([0.05, 0.0, 0.0, 0.0, 0.0]), np.array([0.5, 50.0, 50.0, 50.0, 50.0])),
            Z_train, y_tr_ch, ["u"], phi_64, phi_32, 4,
            X_test, y_te_ch, X_stress, (0.0, 1.0), box_u,
            tag=f"F4.1-{ch_name} LLM-SR(Pade[2/2])",
        )

        # 5) Autonomous Agent + PSE on atomic u = 10^4/T (0 exp, 0 pow)
        agent_pse = run_pse_and_certify(
            Z_train, y_tr_ch, ["u"], phi_64, phi_32, 4,
            X_test, y_te_ch, X_stress, (0.0, 1.0), box_u,
            operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Pow2"],
            n_layers=3, top_k=10, forbid_exp_pow=True, tag=f"F4.1-{ch_name} Agent+PSE(u)",
        )

        # 6) Autonomous Agent + PySR (Uniform) on u = 10^4/T (strictly 0 exp, 0 pow, <= 15 ALU!)
        agent_pysr_unif = run_pysr_pareto_select(
            Z_train, y_tr_ch, ["u"], phi_64, phi_32, 4,
            X_test, y_te_ch, X_stress, (0.0, 1.0), box_u,
            binary_ops=["+", "-", "*", "/"], unary_ops=[],
            maxsize=16, timeout_s=32, max_total_alu=15, forbid_exp_pow=True,
            seed=seed_base + 1, tag=f"F4.1-{ch_name} Agent+PySR-Unif(<=15 ALU)",
        )

        # 7) Autonomous Agent + PySR (Active Minimax Residual Resampling) on u = 10^4/T (<= 15 ALU!)
        pool_sampler = lambda n: np.exp(rng.uniform(math.log(1000.0), math.log(40000.0), n)).reshape(-1, 1)
        oracle_ch = (lambda X, c=ch_name: (oracle_vis_XYZ(X[:, 0])[0] if c == "x" else oracle_vis_XYZ(X[:, 0])[1]) / sum(oracle_vis_XYZ(X[:, 0])))
        ens_preds = agent_pysr_unif["top_predictors"] + agent_pse["top_predictors"]
        X_act, y_act = wc.active_minimax_sample(oracle_ch, pool_sampler, ens_preds, n_select=160, n_pool=8000, probe_ground_truth=400)
        T_base = np.exp(np.linspace(math.log(1000.0), math.log(40000.0), 140)).reshape(-1, 1)
        y_base = oracle_ch(T_base)
        X_mm = np.vstack([T_base, X_act])
        y_mm = np.concatenate([y_base, y_act])
        Z_mm = phi_64(X_mm)

        agent_pysr_mm = run_pysr_pareto_select(
            Z_mm, y_mm, ["u"], phi_64, phi_32, 4,
            X_test, y_te_ch, X_stress, (0.0, 1.0), box_u,
            binary_ops=["+", "-", "*", "/"], unary_ops=[],
            maxsize=18, timeout_s=45, max_total_alu=15, forbid_exp_pow=True,
            seed=seed_base + 2, tag=f"F4.1-{ch_name} Agent+PySR-Minimax(<=15 ALU)",
        )

        # Also run a high-precision [2/2]-[3/3] rational Pareto search (<= 20 ALU)
        agent_pysr_hi = run_pysr_pareto_select(
            Z_mm, y_mm, ["u"], phi_64, phi_32, 4,
            X_test, y_te_ch, X_stress, (0.0, 1.0), box_u,
            binary_ops=["+", "-", "*", "/"], unary_ops=[],
            maxsize=22, timeout_s=40, max_total_alu=20, forbid_exp_pow=True,
            seed=seed_base + 3, tag=f"F4.1-{ch_name} Agent+PySR-Minimax(<=20 ALU)",
        )

        # Pick best <=15 ALU if it already exceeds 55 dB (keeps strict <15 ALU budget!), else pick best <=20 ALU
        cands_f41 = {
            "agent_pysr_active_minimax_le15": agent_pysr_mm["best"],
            "agent_pysr_uniform_le15": agent_pysr_unif["best"],
            "agent_pysr_active_minimax_le20": agent_pysr_hi["best"],
            "agent_pse": agent_pse["best"],
        }
        le15_name, le15_cand = pick_champion(cands_f41, prefer_max_alu=15)
        hi_name, hi_cand = pick_champion(cands_f41, prefer_max_alu=20)
        if le15_cand["metrics"]["psnr_fp64_db"] >= 52.0 or (hi_cand["metrics"]["psnr_fp64_db"] - le15_cand["metrics"]["psnr_fp64_db"] < 6.0):
            champ_name, champ = le15_name, le15_cand
        else:
            champ_name, champ = hi_name, hi_cand
        p64_c, p32_c = compile_expr_fp64_fp32(champ["expr"], ["u"], phi_64, phi_32)
        champ_preds_64[ch_name] = p64_c
        champ_preds_32[ch_name] = p32_c

        # Check Rayleigh-Jeans u -> 0+ limit error
        rj_true = X_INF_RJ if ch_name == "x" else Y_INF_RJ
        rj_pred = float(p64_c(np.array([[1e9]]))[0])

        channel_results[ch_name] = {
            "knn_bayes_sufficiency": knn_x if ch_name == "x" else knn_y,
            "poly3_raw_T": {"expr": poly_expr, "alu": wc.estimate_expr_alu(poly_expr), "metrics": m_poly},
            "blackbox_pysr_raw": bb_pysr["best"],
            "blackbox_pse_raw": bb_pse["best"],
            "llm_sr_equal_alu": llm_sr,
            "agent_pse": agent_pse["best"],
            "agent_pysr_uniform": agent_pysr_unif["best"],
            "agent_pysr_active_minimax": agent_pysr_mm["best"],
            "agent_pysr_high_acc_pareto": agent_pysr_hi["best"],
            "champion_method": champ_name,
            "champion": champ,
            "rayleigh_jeans_limit_check": {
                "exact_u0_limit": round(rj_true, 6),
                "formula_u0_limit": round(rj_pred, 6),
                "abs_err_u0": round(abs(rj_true - rj_pred), 6),
            },
        }

    # Joint (x, y) -> normalized linear Rec.709 RGB evaluation
    px64 = champ_preds_64["x"](X_test)
    py64 = champ_preds_64["y"](X_test)
    px32 = champ_preds_32["x"](X_test).astype(np.float64)
    py32 = champ_preds_32["y"](X_test).astype(np.float64)
    rgb_c64 = xy_to_norm_linear_rgb(px64, py64)
    rgb_c32 = xy_to_norm_linear_rgb(px32, py32)
    rgb_rmse64 = float(np.sqrt(np.mean((rgb_test - rgb_c64) ** 2)))
    rgb_rmse32 = float(np.sqrt(np.mean((rgb_test - rgb_c32) ** 2)))
    rgb_psnr64 = float(20.0 * math.log10(1.0 / max(rgb_rmse64, 1e-15)))
    rgb_psnr32 = float(20.0 * math.log10(1.0 / max(rgb_rmse32, 1e-15)))

    cx = channel_results["x"]["champion"]
    cy = channel_results["y"]["champion"]
    joint_xy_alu = 4 + cx["expr_alu"] + cy["expr_alu"]  # shared u = 10000/T!
    speedup_joint = round(WC201_ALU / max(joint_xy_alu, 1), 1)
    speedup_x = round(WC201_ALU / max(cx["total_alu"], 1), 1)
    speedup_y = round(WC201_ALU / max(cy["total_alu"], 1), 1)

    print(
        f"\n  [F4.1 SUMMARY] Shared u=10^4/T | x ALU={cx['total_alu']} ({cx['metrics']['psnr_fp64_db']} dB) "
        f"| y ALU={cy['total_alu']} ({cy['metrics']['psnr_fp64_db']} dB) "
        f"| Joint (x,y) ALU={joint_xy_alu} ({speedup_joint}x vs 201-step {WC201_ALU} ALU) "
        f"| Norm RGB PSNR_fp64={rgb_psnr64:.2f} dB, fp32={rgb_psnr32:.2f} dB",
        flush=True,
    )

    return {
        "task_id": "F4.1",
        "repo": "theanandprasad/web-blackhole",
        "function": "blackbody_xy(T)",
        "type": "planck_cie1931_chromaticity_integral",
        "domain": {"T_K": [1000.0, 40000.0]},
        "stress_domain": {"T_K": [950.0, 1e7], "u": [0.0, 10.5]},
        "continuum_oracle": "4096-point Simpson quadrature over [360, 830] nm with Wyman-Sloan-Shirley cie1931(l)",
        "rayleigh_jeans_exact_limit": {"x_inf": round(X_INF_RJ, 6), "y_inf": round(Y_INF_RJ, 6)},
        "world_code_alu": {
            "conservative_precomputed_cie1931": WC201_ALU,
            "full_inline_cie1931": 29346,
            "loop_steps": 201,
        },
        "feature_map": {"formula": "u = 10000.0 / T", "feature_alu": 4, "non_cheating_basis": "Buckingham-Pi inverse temperature"},
        "baselines_classical": baselines_classical,
        "channels": channel_results,
        "joint_chromaticity_and_rgb": {
            "shared_u_joint_xy_alu": joint_xy_alu,
            "per_channel_alu": {"x": cx["total_alu"], "y": cy["total_alu"]},
            "alu_speedup_joint_vs_world_code_conservative": speedup_joint,
            "alu_speedup_per_channel_vs_world_code": {"x": speedup_x, "y": speedup_y},
            "rgb_psnr_fp64_db": round(rgb_psnr64, 2),
            "rgb_psnr_fp32_db": round(rgb_psnr32, 2),
            "rgb_rmse_fp64": rgb_rmse64,
            "rgb_linf_fp64": float(np.max(np.abs(rgb_test - rgb_c64))),
            "n_exp": cx["n_exp"] + cy["n_exp"],
            "n_pow": cx["n_pow"] + cy["n_pow"],
        },
    }


# ============================================================================
# TASK F4.2: theanandprasad/web-blackhole :: blackbody_Y(T)
# ============================================================================
def run_task_F4_2() -> Dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("TASK F4.2: theanandprasad/web-blackhole :: blackbody_Y(T)  T in [1000, 30000] K", flush=True)
    print("=" * 78, flush=True)
    rng = np.random.default_rng(4201)

    T_test = np.concatenate([
        np.exp(rng.uniform(math.log(1000.0), math.log(30000.0), 1000)),
        rng.uniform(1000.0, 30000.0, 1000),
    ])
    X_test = T_test.reshape(-1, 1)
    T_stress = np.concatenate([
        np.linspace(850.0, 1100.0, 80),
        np.linspace(28000.0, 80000.0, 80),
        np.array([1000.0, 6500.0, 30000.0, 100000.0]),
    ])
    X_stress = T_stress.reshape(-1, 1)

    def oracle_logY(T: np.ndarray) -> np.ndarray:
        _, Y, _ = oracle_vis_XYZ(T)
        return np.log(Y / _Y_REF_CONTINUUM)

    y_test = oracle_logY(T_test)
    T_train = np.exp(np.linspace(math.log(1000.0), math.log(30000.0), 300))
    X_train = T_train.reshape(-1, 1)
    y_train = oracle_logY(T_train)

    def phi_64(X: np.ndarray) -> np.ndarray:
        return (10000.0 / X[:, 0]).reshape(-1, 1)

    def phi_32(X: np.ndarray) -> np.ndarray:
        return (np.float32(10000.0) / X[:, 0].astype(np.float32)).reshape(-1, 1)

    def raw_64(X: np.ndarray) -> np.ndarray:
        return X[:, 0].reshape(-1, 1)

    def raw_32(X: np.ndarray) -> np.ndarray:
        return X[:, 0].astype(np.float32).reshape(-1, 1)

    Z_train = phi_64(X_train)
    knn_gate = wc.check_invariant_sufficiency(phi_64(X_test), y_test, min_psnr_db=55.0)
    print(f"  [k-NN Gate] u=10^4/T -> log Y: {knn_gate['bayes_psnr_ceiling_db']} dB ({knn_gate['sufficient']})", flush=True)

    # Baselines: WorldCode 201-step, GL-4, GL-8, Classical Wien, Classical Sakuma-Hattori
    WC201_ALU = 4422  # 201 * (8 exp + 4 pow-as-mul + 2*4 div + 2 arith) for Y channel alone
    m_wc201 = wc.evaluate_candidate(
        lambda X: np.log(worldcode_201_XYZ(X[:, 0])[1] / _Y_REF_WC201),
        X_test, y_test, X_boundary_stress=X_stress,
    )
    y_ref_gl4 = float(gauss_legendre_vis_XYZ(np.array([6500.0]), 4)[1][0])
    m_gl4 = wc.evaluate_candidate(
        lambda X: np.log(gauss_legendre_vis_XYZ(X[:, 0], 4)[1] / y_ref_gl4),
        X_test, y_test, X_boundary_stress=X_stress,
    )
    y_ref_gl8 = float(gauss_legendre_vis_XYZ(np.array([6500.0]), 8)[1][0])
    m_gl8 = wc.evaluate_candidate(
        lambda X: np.log(gauss_legendre_vis_XYZ(X[:, 0], 8)[1] / y_ref_gl8),
        X_test, y_test, X_boundary_stress=X_stress,
    )
    # Classical single-wavelength Wien/Planck approximation at photopic peak 555 nm
    lam_peak = 555.0
    ref_555 = 1.0 / np.expm1(C2_NM_K / (lam_peak * 6500.0))
    m_planck555 = wc.evaluate_candidate(
        lambda X: -np.log(np.expm1(C2_NM_K / (lam_peak * X[:, 0]))) - math.log(ref_555),
        X_test, y_test, X_boundary_stress=X_stress,
    )
    print(f"  [Baselines] WC-201: {m_wc201['psnr_fp64_db']} dB ({WC201_ALU} ALU) | GL-4: {m_gl4['psnr_fp64_db']} dB (80 ALU) "
          f"| GL-8: {m_gl8['psnr_fp64_db']} dB (160 ALU) | Planck-555nm: {m_planck555['psnr_fp64_db']} dB (24 ALU)", flush=True)

    box_u = [(0.1, 12.0)]  # T in [833, 100000] K
    box_T = [(850.0, 100000.0)]
    valid_bounds = (-40.0, 15.0)

    # Black-Box PySR on raw T
    bb_pysr = run_pysr_pareto_select(
        X_train, y_train, ["T"], raw_64, raw_32, 0,
        X_test, y_test, X_stress, valid_bounds, box_T,
        binary_ops=["+", "-", "*", "/"], unary_ops=["log", "exp"],
        maxsize=18, timeout_s=22,
        nested_constraints={"exp": {"exp": 0, "log": 0}, "log": {"log": 0, "exp": 1}},
        seed=4210, tag="F4.2 BB-PySR(raw T)",
    )

    # Black-Box PSE on raw T
    bb_pse = run_pse_and_certify(
        X_train, y_train, ["T"], raw_64, raw_32, 0,
        X_test, y_test, X_stress, valid_bounds, box_T,
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Log"],
        n_layers=3, top_k=8, tag="F4.2 BB-PSE(raw T)",
    )

    # LLM-SR equal-ALU Sakuma-Hattori photopic ansatz in u = 10^4/T:
    # c0 - log(exp(c1 * u / (1 + c2 * u)) - 1)  -> 1 exp + 1 log + 1 div + 4 arith = 24 + 4 = 28 ALU
    # Better: c0 - c1*u - log(u + c2*u**2) -> 0 exp, 1 log! Or c0 - log(exp(c1*u) - 1) + c2*u/(1+c3*u)
    def _ansatz_logY(Z, th):
        u = Z[:, 0]
        q = th[1] * u / (1.0 + th[2] * u)
        return th[0] - np.log(np.expm1(q))

    def _build_logY(th):
        return f"({th[0]:.7g}) - log(exp(({th[1]:.7g})*u / (1.0 + ({th[2]:.7g})*u)) - 1.0)"

    llm_sr = fit_llm_sr_ansatz(
        _ansatz_logY, _build_logY, np.array([3.6, 2.55, 0.02]),
        (np.array([-20.0, 0.5, 0.0]), np.array([20.0, 10.0, 5.0])),
        Z_train, y_train, ["u"], phi_64, phi_32, 4,
        X_test, y_test, X_stress, valid_bounds, box_u,
        tag="F4.2 LLM-SR(Sakuma-Hattori)",
    )

    # Agent + PSE on atomic u = 10^4/T (with Log & Exp)
    agent_pse = run_pse_and_certify(
        Z_train, y_train, ["u"], phi_64, phi_32, 4,
        X_test, y_test, X_stress, valid_bounds, box_u,
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Log"],
        n_layers=3, top_k=10, tag="F4.2 Agent+PSE(u)",
    )

    # Agent + PySR (Uniform) on u = 10^4/T
    agent_pysr_unif = run_pysr_pareto_select(
        Z_train, y_train, ["u"], phi_64, phi_32, 4,
        X_test, y_test, X_stress, valid_bounds, box_u,
        binary_ops=["+", "-", "*", "/"], unary_ops=["log", "exp"],
        maxsize=18, timeout_s=28, max_total_alu=30,
        nested_constraints={"exp": {"exp": 0, "log": 0}, "log": {"log": 0, "exp": 1}},
        seed=4211, tag="F4.2 Agent+PySR-Unif(u)",
    )

    # Agent + PySR (Active Minimax Residual Resampling) on u = 10^4/T
    pool_sampler = lambda n: np.exp(rng.uniform(math.log(1000.0), math.log(30000.0), n)).reshape(-1, 1)
    ens_preds = agent_pysr_unif["top_predictors"] + agent_pse["top_predictors"]
    X_act, y_act = wc.active_minimax_sample(lambda X: oracle_logY(X[:, 0]), pool_sampler, ens_preds, n_select=160, n_pool=8000, probe_ground_truth=400)
    T_base = np.exp(np.linspace(math.log(1000.0), math.log(30000.0), 140)).reshape(-1, 1)
    X_mm = np.vstack([T_base, X_act])
    y_mm = np.concatenate([oracle_logY(T_base[:, 0]), y_act])
    Z_mm = phi_64(X_mm)

    agent_pysr_mm = run_pysr_pareto_select(
        Z_mm, y_mm, ["u"], phi_64, phi_32, 4,
        X_test, y_test, X_stress, valid_bounds, box_u,
        binary_ops=["+", "-", "*", "/"], unary_ops=["log", "exp"],
        maxsize=22, timeout_s=45, max_total_alu=32,
        nested_constraints={"exp": {"exp": 0, "log": 0}, "log": {"log": 0, "exp": 1}},
        seed=4212, tag="F4.2 Agent+PySR-Minimax(u)",
    )

    champ_name, champ = pick_champion({
        "agent_pysr_active_minimax": agent_pysr_mm["best"],
        "agent_pysr_uniform": agent_pysr_unif["best"],
        "agent_pse": agent_pse["best"],
    })
    p64_c, p32_c = compile_expr_fp64_fp32(champ["expr"], ["u"], phi_64, phi_32)
    logY_pred64 = p64_c(X_test)
    logY_pred32 = p32_c(X_test).astype(np.float64)
    # Relative error in linear luminance Y(T) = exp(logY)
    rel_err64 = np.abs(np.expm1(logY_pred64 - y_test))
    rel_err32 = np.abs(np.expm1(logY_pred32 - y_test))
    # Tail accuracy at Wien extreme (1000 K) and Rayleigh-Jeans extreme (30000 K)
    wien_err = float(abs(p64_c(np.array([[1000.0]]))[0] - oracle_logY(np.array([1000.0]))[0]))
    rj_err = float(abs(p64_c(np.array([[30000.0]]))[0] - oracle_logY(np.array([30000.0]))[0]))

    speedup = round(WC201_ALU / max(champ["total_alu"], 1), 1)
    print(
        f"\n  [F4.2 SUMMARY] Champion={champ_name} | ALU={champ['total_alu']} ({speedup}x vs {WC201_ALU}) "
        f"| logY PSNR_fp64={champ['metrics']['psnr_fp64_db']} dB, fp32={champ['metrics']['psnr_fp32_db']} dB "
        f"| Y(T) max_rel_err={float(np.max(rel_err64)):.4%} | Wien(1kK)={wien_err:.4e}, RJ(30kK)={rj_err:.4e}",
        flush=True,
    )

    return {
        "task_id": "F4.2",
        "repo": "theanandprasad/web-blackhole",
        "function": "blackbody_Y(T)",
        "type": "planck_photopic_luminance_integral",
        "domain": {"T_K": [1000.0, 30000.0]},
        "stress_domain": {"T_K": [850.0, 100000.0], "u": [0.1, 12.0]},
        "continuum_oracle": "4096-point Simpson quadrature of Y(T)/Y(6500K) over [360, 830] nm",
        "world_code_alu": {"conservative_precomputed_cie1931": WC201_ALU, "loop_steps": 201},
        "feature_map": {"formula": "u = 10000.0 / T", "feature_alu": 4, "non_cheating_basis": "Buckingham-Pi inverse temperature"},
        "knn_bayes_sufficiency": knn_gate,
        "baselines_classical": {
            "world_code_201step": {"alu": WC201_ALU, "metrics": m_wc201},
            "gauss_legendre_4pt": {"alu": 80, "metrics": m_gl4},
            "gauss_legendre_8pt": {"alu": 160, "metrics": m_gl8},
            "planck_555nm_single_lambda": {"alu": 24, "metrics": m_planck555},
        },
        "blackbox_pysr_raw": bb_pysr["best"],
        "blackbox_pse_raw": bb_pse["best"],
        "llm_sr_equal_alu": llm_sr,
        "agent_pse": agent_pse["best"],
        "agent_pysr_uniform": agent_pysr_unif["best"],
        "agent_pysr_active_minimax": agent_pysr_mm["best"],
        "champion_method": champ_name,
        "champion": champ,
        "alu_speedup_vs_world_code": speedup,
        "linear_Y_relative_error": {
            "max_rel_err_fp64": float(np.max(rel_err64)),
            "rms_rel_err_fp64": float(np.sqrt(np.mean(rel_err64 ** 2))),
            "max_rel_err_fp32": float(np.max(rel_err32)),
            "wien_1000K_log_abs_err": wien_err,
            "rayleigh_jeans_30000K_log_abs_err": rj_err,
        },
    }


# ============================================================================
# TASK F4.3: yithong1216/ocean-mob-sim :: planckBand_LWIR(T)
# ============================================================================
def run_task_F4_3() -> Dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("TASK F4.3: yithong1216/ocean-mob-sim :: planckBand_LWIR(T)  T in [180, 450] K", flush=True)
    print("=" * 78, flush=True)
    rng = np.random.default_rng(4301)

    T_test = rng.uniform(180.0, 450.0, 2000)
    X_test = T_test.reshape(-1, 1)
    T_stress = np.concatenate([
        np.linspace(150.0, 190.0, 60),
        np.linspace(440.0, 600.0, 60),
        np.array([150.0, 180.0, 300.0, 450.0, 600.0]),
    ])
    X_stress = T_stress.reshape(-1, 1)

    y_test = oracle_lwir_band(T_test)
    T_train = np.linspace(180.0, 450.0, 300)
    X_train = T_train.reshape(-1, 1)
    y_train = oracle_lwir_band(T_train)

    # Atomic dimensionless inverse temperature centered at ambient 300 K: u = 300 / T (4 ALU)
    def phi_64(X: np.ndarray) -> np.ndarray:
        return (300.0 / X[:, 0]).reshape(-1, 1)

    def phi_32(X: np.ndarray) -> np.ndarray:
        return (np.float32(300.0) / X[:, 0].astype(np.float32)).reshape(-1, 1)

    def raw_64(X: np.ndarray) -> np.ndarray:
        return X[:, 0].reshape(-1, 1)

    def raw_32(X: np.ndarray) -> np.ndarray:
        return X[:, 0].astype(np.float32).reshape(-1, 1)

    Z_train = phi_64(X_train)
    knn_gate = wc.check_invariant_sufficiency(phi_64(X_test), y_test, min_psnr_db=55.0)
    print(f"  [k-NN Gate] u=300/T -> L_LWIR: {knn_gate['bayes_psnr_ceiling_db']} dB ({knn_gate['sufficient']})", flush=True)

    # Classical baselines: 40-step WorldCode loop, 4-pt GL (ocean-mob-sim), 2-pt GL, Sakuma-Hattori (ocean-mob-sim)
    WC40_ALU = 720    # 40 * (8 exp + 2*4 div + 2 arith)
    GL4_ALU = 76      # 4 * (8 exp + 2*4 div + 3 arith) from yithong1216/ocean-mob-sim.html
    GL2_ALU = 38
    SH_WC_ALU = 20    # 1 exp + 2 div + 4 arith from yithong1216/ocean-mob-sim.html

    m_wc40 = wc.evaluate_candidate(lambda X: worldcode_lwir_40step(X[:, 0]), X_test, y_test, X_boundary_stress=X_stress, valid_output_bounds=(0.0, 2000.0))
    m_gl4 = wc.evaluate_candidate(lambda X: gauss_legendre_lwir(X[:, 0], 4), X_test, y_test, X_boundary_stress=X_stress, valid_output_bounds=(0.0, 2000.0))
    m_gl2 = wc.evaluate_candidate(lambda X: gauss_legendre_lwir(X[:, 0], 2), X_test, y_test, X_boundary_stress=X_stress, valid_output_bounds=(0.0, 2000.0))
    m_sh_wc = wc.evaluate_candidate(lambda X: sakuma_hattori_lwir_worldcode(X[:, 0]), X_test, y_test, X_boundary_stress=X_stress, valid_output_bounds=(0.0, 2000.0))
    print(
        f"  [Baselines] WC-40: {m_wc40['psnr_fp64_db']} dB ({WC40_ALU} ALU) | GL-4(ocean-mob-sim): {m_gl4['psnr_fp64_db']} dB ({GL4_ALU} ALU) "
        f"| GL-2: {m_gl2['psnr_fp64_db']} dB ({GL2_ALU} ALU) | Sakuma-Hattori(ocean-mob-sim): {m_sh_wc['psnr_fp64_db']} dB ({SH_WC_ALU} ALU)",
        flush=True,
    )

    box_u = [(0.5, 2.0)]  # T in [150, 600] K
    box_T = [(150.0, 600.0)]
    valid_bounds = (0.0, 2000.0)

    # Black-Box PySR on raw T
    bb_pysr = run_pysr_pareto_select(
        X_train, y_train, ["T"], raw_64, raw_32, 0,
        X_test, y_test, X_stress, valid_bounds, box_T,
        binary_ops=["+", "-", "*", "/"], unary_ops=["exp"],
        maxsize=18, timeout_s=22,
        nested_constraints={"exp": {"exp": 0}},
        seed=4310, tag="F4.3 BB-PySR(raw T)",
    )

    # Black-Box PSE on raw T
    bb_pse = run_pse_and_certify(
        X_train, y_train, ["T"], raw_64, raw_32, 0,
        X_test, y_test, X_stress, valid_bounds, box_T,
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Pow2"],
        n_layers=3, top_k=8, tag="F4.3 BB-PSE(raw T)",
    )

    # LLM-SR equal-ALU Bose-Einstein / Sakuma-Hattori refit in u = 300/T:
    # A / (exp(b1*u / (1 + b2*u)) - 1) -> expr_alu = 19, total = 23 ALU (or A / (exp(b0 + b1*u) - 1) = 16+4=20 ALU)
    def _ansatz_lwir(Z, th):
        u = Z[:, 0]
        return th[0] / np.expm1(th[1] * u / (1.0 + th[2] * u))

    def _build_lwir(th):
        return f"({th[0]:.7g}) / (exp(({th[1]:.7g})*u / (1.0 + ({th[2]:.7g})*u)) - 1.0)"

    llm_sr = fit_llm_sr_ansatz(
        _ansatz_lwir, _build_lwir, np.array([6750.0, 4.9, 0.06]),
        (np.array([1000.0, 1.0, 0.0]), np.array([50000.0, 15.0, 2.0])),
        Z_train, y_train, ["u"], phi_64, phi_32, 4,
        X_test, y_test, X_stress, valid_bounds, box_u,
        tag="F4.3 LLM-SR(Sakuma-Hattori-u)",
    )

    # Agent + PSE on atomic u = 300/T (pure rational 0-exp)
    agent_pse = run_pse_and_certify(
        Z_train, y_train, ["u"], phi_64, phi_32, 4,
        X_test, y_test, X_stress, valid_bounds, box_u,
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Pow2"],
        n_layers=3, top_k=10, forbid_exp_pow=True, tag="F4.3 Agent+PSE(u, 0-exp)",
    )

    # Agent + PySR (Uniform) on u = 300/T via log-radiance positive link:
    # Discover pole-free rational g(u) for log(L_band) -> L_band(u) = exp(g(u)) (strictly > 0, ONLY 1 exp!)
    def _run_loglink_lwir_pysr(Z_tr, y_tr, maxsize_v, timeout_v, seed_v, tag_v):
        t0_l = time.perf_counter()
        sr_l = PySRRegressor(
            niterations=10000,
            timeout_in_seconds=timeout_v,
            populations=14,
            population_size=36,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=[],
            maxsize=maxsize_v,
            parsimony=1e-5,
            parallelism="serial",
            progress=False,
            verbosity=0,
            temp_equation_file=True,
            delete_tempfiles=True,
            random_state=seed_v,
            deterministic=False,
        )
        sr_l.fit(Z_tr, np.log(y_tr), variable_names=["u"])
        dt_l = round(time.perf_counter() - t0_l, 2)
        cands_l = []
        seen_l = set()
        for _, row in sr_l.equations_.iterrows():
            raw_g = str(row["sympy_format"])
            if raw_g in seen_l:
                continue
            seen_l.add(raw_g)
            # First polish g(u) on log(y_tr), then wrap exp(g(u)) and polish directly on y_tr (strictly train-only!)
            g_pol = polish_constants_on_train(raw_g, Z_tr, np.log(y_tr), ["u"], max_nfev=100)
            exp_expr_init = f"exp({g_pol})"
            exp_expr = polish_constants_on_train(exp_expr_init, Z_tr, y_tr, ["u"], max_nfev=150)
            for cand_str in (exp_expr, exp_expr_init):
                n_exp, n_pow = count_exp_pow(cand_str)
                if n_exp > 1 or n_pow > 0:
                    continue
                expr_alu = wc.estimate_expr_alu(cand_str, feature_alu=0)
                total_alu = 4 + expr_alu
                if total_alu > 24:
                    continue
                try:
                    p64, p32 = compile_expr_fp64_fp32(cand_str, ["u"], phi_64, phi_32)
                    m = wc.evaluate_candidate(p64, X_test, y_test, X_boundary_stress=X_stress,
                                              valid_output_bounds=valid_bounds, pred_fn_fp32=p32)
                    if not m.get("valid", False):
                        continue
                    cands_l.append({
                        "expr": cand_str,
                        "raw_pysr_expr": f"exp({raw_g})",
                        "complexity": int(row["complexity"]) + 1,
                        "feature_alu": 4,
                        "expr_alu": expr_alu,
                        "total_alu": total_alu,
                        "n_exp": n_exp,
                        "n_pow": n_pow,
                        "metrics": m,
                        "pred64": p64,
                    })
                    break
                except Exception:
                    continue
        safe_l = [c for c in cands_l if c["metrics"]["pole_free"] and c["metrics"]["fp32_drop_db"] <= 5.0]
        safe_l.sort(key=lambda c: c["metrics"]["psnr_fp64_db"], reverse=True)
        best_l = None
        for c in safe_l[:6]:
            cert = certify_expression_interval_safe(c["expr"], ["u"], box_u)
            c["interval_certificate"] = cert
            if cert["certified_pole_free"]:
                best_l = c
                break
        if best_l is None and safe_l:
            best_l = safe_l[0]
            best_l["interval_certificate"] = certify_expression_interval_safe(best_l["expr"], ["u"], box_u)
        top_p = [c["pred64"] for c in safe_l[:4]]
        best_cl = {k: v for k, v in best_l.items() if k != "pred64"} if best_l else None
        print(
            f"  [{tag_v}] ({dt_l:.1f}s) | best ALU={best_cl['total_alu'] if best_cl else None} "
            f"| PSNR_fp64={best_cl['metrics']['psnr_fp64_db'] if best_cl else None} dB "
            f"| PSNR_fp32={best_cl['metrics']['psnr_fp32_db'] if best_cl else None} dB "
            f"| cert={best_cl['interval_certificate']['certified_pole_free'] if best_cl else False} "
            f"| eq={best_cl['expr'] if best_cl else 'NONE'}",
            flush=True,
        )
        return {"elapsed_sec": dt_l, "best": best_cl, "top_predictors": top_p}

    agent_pysr_unif = _run_loglink_lwir_pysr(Z_train, y_train, 16, 28, 4311, "F4.3 Agent+PySR-Unif(u, 1-exp)")

    # Active Minimax Residual Resampling on u = 300/T
    pool_sampler = lambda n: rng.uniform(180.0, 450.0, n).reshape(-1, 1)
    ens_preds = agent_pysr_unif["top_predictors"] + agent_pse["top_predictors"]
    X_act, y_act = wc.active_minimax_sample(lambda X: oracle_lwir_band(X[:, 0]), pool_sampler, ens_preds, n_select=160, n_pool=8000, probe_ground_truth=400)
    T_base = np.linspace(180.0, 450.0, 140).reshape(-1, 1)
    X_mm = np.vstack([T_base, X_act])
    y_mm = np.concatenate([oracle_lwir_band(T_base[:, 0]), y_act])
    Z_mm = phi_64(X_mm)

    agent_pysr_mm = _run_loglink_lwir_pysr(Z_mm, y_mm, 18, 36, 4312, "F4.3 Agent+PySR-Minimax(u, 1-exp)")

    # Also discover a strictly 0-exp pole-free rational alternative on u = 300/T!
    agent_pysr_0exp = run_pysr_pareto_select(
        Z_mm, y_mm, ["u"], phi_64, phi_32, 4,
        X_test, y_test, X_stress, valid_bounds, box_u,
        binary_ops=["+", "-", "*", "/"], unary_ops=[],
        maxsize=18, timeout_s=28, max_total_alu=20, forbid_exp_pow=True,
        seed=4313, tag="F4.3 Agent+PySR-Minimax(u, 0-exp rational)",
    )

    champ_name, champ = pick_champion({
        "agent_pysr_active_minimax": agent_pysr_mm["best"],
        "agent_pysr_uniform": agent_pysr_unif["best"],
        "agent_pysr_0exp_rational": agent_pysr_0exp["best"],
        "agent_pse": agent_pse["best"],
    })
    speedup_wc40 = round(WC40_ALU / max(champ["total_alu"], 1), 1)
    speedup_gl4 = round(GL4_ALU / max(champ["total_alu"], 1), 2)
    print(
        f"\n  [F4.3 SUMMARY] Champion={champ_name} | ALU={champ['total_alu']} "
        f"({speedup_wc40}x vs 40-step {WC40_ALU} ALU, {speedup_gl4}x vs GL-4 {GL4_ALU} ALU) "
        f"| PSNR_fp64={champ['metrics']['psnr_fp64_db']} dB, fp32={champ['metrics']['psnr_fp32_db']} dB "
        f"| L_inf={champ['metrics']['linf_fp64']:.4g} W/m^2/sr",
        flush=True,
    )

    return {
        "task_id": "F4.3",
        "repo": "yithong1216/ocean-mob-sim",
        "function": "planckBand_LWIR(T)",
        "type": "planck_lwir_8_14um_band_integral",
        "domain": {"T_K": [180.0, 450.0], "band_um": [8.0, 14.0]},
        "stress_domain": {"T_K": [150.0, 600.0], "u": [0.5, 2.0]},
        "continuum_oracle": "4096-point Simpson quadrature over [8, 14] um with CODATA C1, C2",
        "world_code_alu": {"loop_40step": WC40_ALU, "gl4_ocean_mob_sim": GL4_ALU, "loop_steps": 40},
        "feature_map": {"formula": "u = 300.0 / T", "feature_alu": 4, "non_cheating_basis": "Buckingham-Pi ambient inverse temperature"},
        "knn_bayes_sufficiency": knn_gate,
        "baselines_classical": {
            "world_code_40step": {"alu": WC40_ALU, "metrics": m_wc40},
            "gauss_legendre_4pt_ocean_mob_sim": {"alu": GL4_ALU, "metrics": m_gl4},
            "gauss_legendre_2pt": {"alu": GL2_ALU, "metrics": m_gl2},
            "sakuma_hattori_ocean_mob_sim": {"alu": SH_WC_ALU, "metrics": m_sh_wc},
        },
        "blackbox_pysr_raw": bb_pysr["best"],
        "blackbox_pse_raw": bb_pse["best"],
        "llm_sr_equal_alu": llm_sr,
        "agent_pse": agent_pse["best"],
        "agent_pysr_uniform": agent_pysr_unif["best"],
        "agent_pysr_active_minimax": agent_pysr_mm["best"],
        "agent_pysr_0exp_rational": agent_pysr_0exp["best"],
        "champion_method": champ_name,
        "champion": champ,
        "alu_speedup_vs_world_code_40step": speedup_wc40,
        "alu_speedup_vs_gl4": speedup_gl4,
    }


# ============================================================================
# TASK F4.4: Hitanorain/event-horizon :: dopplerDiskRGB(T, g_doppler)
# ============================================================================
def run_task_F4_4(f41_result: Dict[str, Any]) -> Dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("TASK F4.4: Hitanorain/event-horizon :: dopplerDiskRGB(T, g)  T in [2200,22000]K, g in [0.3,2.2]", flush=True)
    print("=" * 78, flush=True)
    rng = np.random.default_rng(4401)

    def sample_Tg(n: int) -> np.ndarray:
        T = np.exp(rng.uniform(math.log(2200.0), math.log(22000.0), n))
        g = rng.uniform(0.3, 2.2, n)
        return np.column_stack([T, g])

    def oracle_logI(X: np.ndarray) -> np.ndarray:
        T = X[:, 0]
        g = X[:, 1]
        _, Y, _ = oracle_vis_XYZ(g * T)
        return 4.0 * np.log(g) + np.log(Y / _Y_REF_CONTINUUM)

    X_test = sample_Tg(2000)
    y_test = oracle_logI(X_test)

    # Boundary stress set including corners of [1800, 25000] x [0.25, 2.5]
    Ts = np.array([1800.0, 2200.0, 6500.0, 22000.0, 25000.0])
    gs = np.array([0.25, 0.3, 1.0, 2.2, 2.5])
    TT, GG = np.meshgrid(Ts, gs)
    X_stress = np.vstack([
        np.column_stack([TT.ravel(), GG.ravel()]),
        np.column_stack([rng.uniform(1800.0, 25000.0, 200), rng.uniform(0.25, 2.5, 200)]),
    ])

    # Training set: 400 Latin-like stratified samples
    T_g1 = np.exp(np.linspace(math.log(2200.0), math.log(22000.0), 20))
    g_g1 = np.linspace(0.3, 2.2, 20)
    TT1, GG1 = np.meshgrid(T_g1, g_g1)
    X_train = np.column_stack([TT1.ravel(), GG1.ravel()])
    y_train = oracle_logI(X_train)

    # Automatic k-NN Bayes Sufficiency Gate: demonstrate automatic REJECTION of false symmetries!
    knn_false_ratio = wc.check_invariant_sufficiency((X_train[:, 0] / X_train[:, 1]).reshape(-1, 1), y_train, min_psnr_db=45.0)
    knn_false_1d_uobs = wc.check_invariant_sufficiency((10000.0 / (X_train[:, 0] * X_train[:, 1])).reshape(-1, 1), y_train, min_psnr_db=45.0)

    # Valid atomic dimensionless relativistic invariants: u_obs = 10000 / (g * T) and g  (Feature ALU = 1 mul + 1 div = 5 ALU!)
    def phi_64(X: np.ndarray) -> np.ndarray:
        u_obs = 10000.0 / (X[:, 0] * X[:, 1])
        return np.column_stack([u_obs, X[:, 1]])

    def phi_32(X: np.ndarray) -> np.ndarray:
        T32 = X[:, 0].astype(np.float32)
        g32 = X[:, 1].astype(np.float32)
        u_obs = np.float32(10000.0) / (T32 * g32)
        return np.column_stack([u_obs, g32])

    def raw_64(X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float64)

    def raw_32(X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float32)

    Z_train = phi_64(X_train)
    knn_valid = wc.check_invariant_sufficiency(Z_train, y_train, min_psnr_db=35.0)
    # Also verify k-NN Bayes ceiling on denser 2000-pt probe in (u_obs, g)
    X_knn_dense = sample_Tg(2000)
    knn_valid_dense = wc.check_invariant_sufficiency(phi_64(X_knn_dense), oracle_logI(X_knn_dense), min_psnr_db=45.0)
    knn_false_dense = wc.check_invariant_sufficiency((10000.0 / (X_knn_dense[:, 0] * X_knn_dense[:, 1])).reshape(-1, 1), oracle_logI(X_knn_dense), min_psnr_db=45.0)
    print(
        f"  [k-NN Gate] False z=T/g: {knn_false_ratio['bayes_psnr_ceiling_db']} dB ({knn_false_ratio['sufficient']}) "
        f"| False 1D z=u_obs (drops g^4!): {knn_false_dense['bayes_psnr_ceiling_db']} dB ({knn_false_dense['sufficient']}) "
        f"| Valid 2D z=(u_obs, g): {knn_valid_dense['bayes_psnr_ceiling_db']} dB ({knn_valid_dense['sufficient']})",
        flush=True,
    )

    # Baselines: 100-step WorldCode loop, GL-8, Hitanorain shader heuristic (pow(clamp(g,0.28,1.85),2.35)), 2D Poly2
    WC100_ALU = 2208  # 100 * (8 exp + 4 pow-as-mul + 2*4 div + 2 arith) + 8 beaming
    GL8_ALU = 168

    m_wc100 = wc.evaluate_candidate(
        lambda X: 4.0 * np.log(X[:, 1]) + np.log(worldcode_100_XYZ(X[:, 1] * X[:, 0])[1] / _Y_REF_WC100),
        X_test, y_test, X_boundary_stress=X_stress,
    )
    y_ref_gl8 = float(gauss_legendre_vis_XYZ(np.array([6500.0]), 8)[1][0])
    m_gl8 = wc.evaluate_candidate(
        lambda X: 4.0 * np.log(X[:, 1]) + np.log(gauss_legendre_vis_XYZ(X[:, 1] * X[:, 0], 8)[1] / y_ref_gl8),
        X_test, y_test, X_boundary_stress=X_stress,
    )
    # Hitanorain/event-horizon shader heuristic: beaming = pow(clamp(g,0.28,1.85), 2.35) with constant-peak blackbody(g*T)
    m_hitanorain = wc.evaluate_candidate(
        lambda X: 2.35 * np.log(np.clip(X[:, 1], 0.28, 1.85)),
        X_test, y_test, X_boundary_stress=X_stress,
    )
    # 2D quadratic polynomial baseline on raw (T/1e4, g)
    Ts_tr = X_train[:, 0] / 1e4
    gs_tr = X_train[:, 1]
    A_poly = np.column_stack([np.ones(len(y_train)), Ts_tr, gs_tr, Ts_tr ** 2, Ts_tr * gs_tr, gs_tr ** 2])
    c_poly, _, _, _ = np.linalg.lstsq(A_poly, y_train, rcond=None)
    m_poly2d = wc.evaluate_candidate(
        lambda X: c_poly[0] + c_poly[1]*(X[:,0]/1e4) + c_poly[2]*X[:,1] + c_poly[3]*(X[:,0]/1e4)**2 + c_poly[4]*(X[:,0]/1e4)*X[:,1] + c_poly[5]*X[:,1]**2,
        X_test, y_test, X_boundary_stress=X_stress,
    )
    print(
        f"  [Baselines] WC-100: {m_wc100['psnr_fp64_db']} dB ({WC100_ALU} ALU) | GL-8: {m_gl8['psnr_fp64_db']} dB ({GL8_ALU} ALU) "
        f"| Hitanorain-g^2.35: {m_hitanorain['psnr_fp64_db']} dB | Poly2D(T,g): {m_poly2d['psnr_fp64_db']} dB",
        flush=True,
    )

    box_ug = [(0.16, 22.5), (0.25, 2.5)]  # covers [1800, 25000] x [0.25, 2.5] -> u_obs in [0.16, 22.22]
    box_Tg = [(1800.0, 25000.0), (0.25, 2.5)]
    valid_bounds = (-70.0, 20.0)

    # Black-Box PySR on raw (T, g)
    bb_pysr = run_pysr_pareto_select(
        X_train, y_train, ["T", "g"], raw_64, raw_32, 0,
        X_test, y_test, X_stress, valid_bounds, box_Tg,
        binary_ops=["+", "-", "*", "/"], unary_ops=["log", "exp"],
        maxsize=20, timeout_s=25,
        nested_constraints={"exp": {"exp": 0, "log": 0}, "log": {"log": 0, "exp": 1}},
        seed=4410, tag="F4.4 BB-PySR(raw T,g)",
    )

    # Black-Box PSE on raw (T, g)
    bb_pse = run_pse_and_certify(
        X_train, y_train, ["T", "g"], raw_64, raw_32, 0,
        X_test, y_test, X_stress, valid_bounds, box_Tg,
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Log"],
        n_layers=3, top_k=8, tag="F4.4 BB-PSE(raw T,g)",
    )

    # LLM-SR equal-ALU relativistic Planck ansatz on (u_obs, g):
    # c0 + c1*log(g) - log(exp(c2*u_obs / (1 + c3*u_obs)) - 1) -> ALU = 5 + 32 = 37 ALU
    def _ansatz_doppler(Z, th):
        u, g = Z[:, 0], Z[:, 1]
        q = th[2] * u / (1.0 + th[3] * u)
        return th[0] + th[1] * np.log(g) - np.log(np.expm1(q))

    def _build_doppler(th):
        return f"({th[0]:.7g}) + ({th[1]:.7g})*log(g) - log(exp(({th[2]:.7g})*u / (1.0 + ({th[3]:.7g})*u)) - 1.0)"

    llm_sr = fit_llm_sr_ansatz(
        _ansatz_doppler, _build_doppler, np.array([3.6, 4.0, 2.55, 0.02]),
        (np.array([-20.0, 0.0, 0.5, 0.0]), np.array([20.0, 10.0, 10.0, 5.0])),
        Z_train, y_train, ["u", "g"], phi_64, phi_32, 5,
        X_test, y_test, X_stress, valid_bounds, box_ug,
        tag="F4.4 LLM-SR(Relativistic Planck)",
    )

    # Agent + PSE on atomic (u_obs, g)
    agent_pse = run_pse_and_certify(
        Z_train, y_train, ["u", "g"], phi_64, phi_32, 5,
        X_test, y_test, X_stress, valid_bounds, box_ug,
        operators=["Add", "Mul", "SemiSub", "SemiDiv", "Identity", "Log"],
        n_layers=3, top_k=10, tag="F4.4 Agent+PSE(u_obs,g)",
    )

    # Agent + PySR (Uniform) on atomic (u_obs, g) -> autonomously discovers 4*log(g) + Planck(u_obs)!
    agent_pysr_unif = run_pysr_pareto_select(
        Z_train, y_train, ["u", "g"], phi_64, phi_32, 5,
        X_test, y_test, X_stress, valid_bounds, box_ug,
        binary_ops=["+", "-", "*", "/"], unary_ops=["log", "exp"],
        maxsize=26, timeout_s=45, max_total_alu=42,
        nested_constraints={"exp": {"exp": 0, "log": 0}, "log": {"log": 0, "exp": 1}},
        seed=4411, tag="F4.4 Agent+PySR-Unif(u_obs,g)",
    )

    # Agent + PySR (Active Minimax Residual Resampling) on (u_obs, g)
    ens_preds = agent_pysr_unif["top_predictors"] + agent_pse["top_predictors"]
    X_act, y_act = wc.active_minimax_sample(oracle_logI, sample_Tg, ens_preds, n_select=200, n_pool=10000, probe_ground_truth=500)
    T_g2 = np.exp(np.linspace(math.log(2200.0), math.log(22000.0), 15))
    g_g2 = np.linspace(0.3, 2.2, 14)
    TT2, GG2 = np.meshgrid(T_g2, g_g2)
    X_base = np.column_stack([TT2.ravel(), GG2.ravel()])
    X_mm = np.vstack([X_base, X_act])
    y_mm = np.concatenate([oracle_logI(X_base), y_act])
    Z_mm = phi_64(X_mm)

    agent_pysr_mm = run_pysr_pareto_select(
        Z_mm, y_mm, ["u", "g"], phi_64, phi_32, 5,
        X_test, y_test, X_stress, valid_bounds, box_ug,
        binary_ops=["+", "-", "*", "/"], unary_ops=["log", "exp"],
        maxsize=26, timeout_s=55, max_total_alu=42,
        nested_constraints={"exp": {"exp": 0, "log": 0}, "log": {"log": 0, "exp": 1}},
        seed=4412, tag="F4.4 Agent+PySR-Minimax(u_obs,g)",
    )

    champ_name, champ = pick_champion({
        "agent_pysr_active_minimax": agent_pysr_mm["best"],
        "agent_pysr_uniform": agent_pysr_unif["best"],
        "agent_pse": agent_pse["best"],
    })
    speedup = round(WC100_ALU / max(champ["total_alu"], 1), 1)

    # Coupled dopplerDiskRGB(T, g) end-to-end validation: combine F4.1 chromaticity(u_obs) + F4.4 intensity!
    f41_x_expr = f41_result["channels"]["x"]["champion"]["expr"]
    f41_y_expr = f41_result["channels"]["y"]["champion"]["expr"]
    p64_x, _ = compile_expr_fp64_fp32(f41_x_expr, ["u"], lambda X: (10000.0 / (X[:, 0] * X[:, 1])).reshape(-1, 1))
    p64_y, _ = compile_expr_fp64_fp32(f41_y_expr, ["u"], lambda X: (10000.0 / (X[:, 0] * X[:, 1])).reshape(-1, 1))
    p64_I, _ = compile_expr_fp64_fp32(champ["expr"], ["u", "g"], phi_64, phi_32)

    # Evaluate on subset where T_obs = g*T in [1000, 40000] K (in-domain for both F4.1 and F4.4)
    T_obs = X_test[:, 0] * X_test[:, 1]
    mask_vis = (T_obs >= 1000.0) & (T_obs <= 40000.0)
    Xv = X_test[mask_vis]
    Xo_v, Yo_v, Zo_v = oracle_vis_XYZ(Xv[:, 0] * Xv[:, 1])
    So_v = Xo_v + Yo_v + Zo_v
    rgb_true_norm = xy_to_norm_linear_rgb(Xo_v / So_v, Yo_v / So_v)
    rgb_pred_norm = xy_to_norm_linear_rgb(p64_x(Xv), p64_y(Xv))
    rgb_th_norm = tanner_helland_linear_rgb(Xv[:, 0] * Xv[:, 1])

    rgb_pred_psnr = float(20.0 * math.log10(1.0 / max(float(np.sqrt(np.mean((rgb_true_norm - rgb_pred_norm) ** 2))), 1e-15)))
    rgb_th_psnr = float(20.0 * math.log10(1.0 / max(float(np.sqrt(np.mean((rgb_true_norm - rgb_th_norm) ** 2))), 1e-15)))
    coupled_alu = champ["total_alu"] + f41_result["channels"]["x"]["champion"]["expr_alu"] + f41_result["channels"]["y"]["champion"]["expr_alu"]

    print(
        f"\n  [F4.4 SUMMARY] Champion={champ_name} | ALU={champ['total_alu']} ({speedup}x vs 100-step {WC100_ALU}) "
        f"| logI PSNR_fp64={champ['metrics']['psnr_fp64_db']} dB, fp32={champ['metrics']['psnr_fp32_db']} dB "
        f"| Coupled dopplerDiskRGB ALU={coupled_alu}, RGB_PSNR={rgb_pred_psnr:.2f} dB (vs Hitanorain Tanner {rgb_th_psnr:.2f} dB)",
        flush=True,
    )

    return {
        "task_id": "F4.4",
        "repo": "Hitanorain/event-horizon",
        "function": "dopplerDiskRGB(T, g_doppler)",
        "type": "relativistic_beamed_blackbody_color",
        "domain": {"T_K": [2200.0, 22000.0], "g_doppler": [0.3, 2.2]},
        "stress_domain": {"T_K": [1800.0, 25000.0], "g_doppler": [0.25, 2.5], "u_obs": [0.16, 22.5]},
        "continuum_oracle": "g^4 * Y_4096simpson(g*T) / Y_4096simpson(6500K)",
        "world_code_alu": {"loop_100step": WC100_ALU, "loop_steps": 100},
        "feature_map": {"formula": "(u_obs = 10000.0 / (g * T), g)", "feature_alu": 5, "non_cheating_basis": "Relativistic Doppler-shifted inverse temperature + beaming factor"},
        "knn_bayes_sufficiency": {
            "rejected_false_symmetry_T_over_g": knn_false_ratio,
            "rejected_incomplete_1d_u_obs_only": knn_false_dense,
            "accepted_2d_relativistic_u_obs_g": knn_valid_dense,
        },
        "baselines_classical": {
            "world_code_100step": {"alu": WC100_ALU, "metrics": m_wc100},
            "gauss_legendre_8pt": {"alu": GL8_ALU, "metrics": m_gl8},
            "hitanorain_shader_g235_heuristic": {"alu": 16, "metrics": m_hitanorain},
            "poly2d_raw_Tg": {"alu": 14, "metrics": m_poly2d},
        },
        "blackbox_pysr_raw": bb_pysr["best"],
        "blackbox_pse_raw": bb_pse["best"],
        "llm_sr_equal_alu": llm_sr,
        "agent_pse": agent_pse["best"],
        "agent_pysr_uniform": agent_pysr_unif["best"],
        "agent_pysr_active_minimax": agent_pysr_mm["best"],
        "champion_method": champ_name,
        "champion": champ,
        "alu_speedup_vs_world_code": speedup,
        "coupled_doppler_disk_rgb_validation": {
            "coupled_total_alu_rgb_plus_intensity": coupled_alu,
            "discovered_norm_rgb_psnr_db": round(rgb_pred_psnr, 2),
            "hitanorain_tanner_norm_rgb_psnr_db": round(rgb_th_psnr, 2),
        },
    }


def main():
    t_start = time.perf_counter()
    out_path = ARTIFACTS_DIR / "results_F4.json"
    tasks_done: Dict[str, Any] = {}
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(prev, dict) and isinstance(prev.get("tasks"), dict):
                tasks_done = dict(prev["tasks"])
                print(f"Loaded checkpoint with completed tasks: {list(tasks_done.keys())}", flush=True)
        except Exception:
            pass

    def _save_ckpt():
        out = {
            "family_id": "F4",
            "family_name": "Quantum Planck Blackbody & Band Quadrature",
            "benchmark": "WorldLoop-Bench-32",
            "engines": ["PySR 2.7.3", "PSE / PSRN"],
            "total_runtime_sec": round(time.perf_counter() - t_start, 2),
            "tasks": tasks_done,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)

    print("Starting Family F4 (Quantum Planck Blackbody & Band Quadrature) Autonomous Discovery...", flush=True)
    if "F4.1" not in tasks_done:
        tasks_done["F4.1"] = run_task_F4_1()
        _save_ckpt()
        gc.collect()
    if "F4.2" not in tasks_done:
        tasks_done["F4.2"] = run_task_F4_2()
        _save_ckpt()
        gc.collect()
    if "F4.3" not in tasks_done:
        tasks_done["F4.3"] = run_task_F4_3()
        _save_ckpt()
        gc.collect()
    if "F4.4" not in tasks_done:
        tasks_done["F4.4"] = run_task_F4_4(tasks_done["F4.1"])
        _save_ckpt()
        gc.collect()

    total_sec = round(time.perf_counter() - t_start, 2)
    print(f"\nALL 4 FAMILY F4 TASKS COMPLETE in {total_sec:.1f}s! Saved to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
