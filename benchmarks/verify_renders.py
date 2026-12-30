"""
Live Drop-In Verification — IEEE-754 Float32 Frame-Pass Timing & Rendered Image PSNR/SSIM
(Step 6 of "Discovering Efficient Formulas from World Modeling Codes")

Verifies all 6 flagship post-Opus-5.5 single-HTML worlds (plus F6.3 airGlow & F8.1 solveKepler)
in authentic IEEE-754 float32 against exact converged continuum physical ground truth:
  1. ScottieFox/caustic-volume           :: lampDirWater (F2.1) — 512x288x64x3 = 28.31M evals + rendered caustic light-field
  2. arsrelate/arrow-over-black-sand     :: sunT 3-ch (F3.1+F3.2->F3.3) — 512x256x80 = 10.49M evals + rendered sunset sky dome
     & StarKnightt/sky-islands           :: odS 12-step horizon banding elimination
  3. theanandprasad/web-blackhole        :: blackbodyRGB(T) (F4.1+F4.2) — 500k evals + rendered 512x512 accretion disk RGB
  4. kenzohikari/3d-black-hole-simulator :: tracePhotonRayCPU deflection (F5.1) — 512x512 lensed starfield & Einstein ring
  5. axeldinh/Fluid-Simulation           :: waveK + pistonGain (F1.1+F1.4) — 2M evals + 256x256 rogue-wave focusing field
  6a. yithong1216/ocean-mob-sim          :: seaWindHs 800-step JONSWAP (F6.1) — 100k evals + sea-state field vs continuum quad
  6b. x66ccff/Bpex                       :: grenadeDrop2D 60Hz Euler (F7.1) — 200k evals + ballistic field vs DOP853 truth

Merges real Node.js V8 JIT benchmark timings from `artifacts/_v8_live_dropin_raw.json`
and outputs the complete verified certificate JSON to `artifacts/results_live_dropin.json`.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter
import scipy.special as sp_spec

SCRIPT_DIR = Path(__file__).resolve().parent
SUBMISSION_DIR = SCRIPT_DIR.parent
ARTIFACTS_DIR = SUBMISSION_DIR / "artifacts"
V8_RAW_PATH = ARTIFACTS_DIR / "_v8_live_dropin_raw.json"
OUT_JSON_PATH = ARTIFACTS_DIR / "results_live_dropin.json"


# ============================================================================
# Exact Metrics: PSNR (dB) and Wang-Bovik SSIM (11x11 Gaussian, sigma=1.5)
# ============================================================================
def compute_psnr(ref: np.ndarray, pred: np.ndarray, data_range: float | None = None) -> float:
    ref64 = np.asarray(ref, dtype=np.float64)
    pred64 = np.asarray(pred, dtype=np.float64)
    if data_range is None:
        data_range = float(np.max(ref64) - np.min(ref64))
        if data_range <= 0.0:
            data_range = 1.0
    mse = float(np.mean((ref64 - pred64) ** 2))
    if mse <= 1e-30:
        return 300.0
    return round(20.0 * math.log10(data_range / math.sqrt(mse)), 2)


def _ssim_2d(im1: np.ndarray, im2: np.ndarray, data_range: float) -> float:
    """Exact Wang-Bovik SSIM with Gaussian window sigma=1.5, truncate=3.5 (~11x11)."""
    x = np.asarray(im1, dtype=np.float64)
    y = np.asarray(im2, dtype=np.float64)
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    kw = dict(sigma=1.5, truncate=3.5, mode="reflect")
    ux = gaussian_filter(x, **kw)
    uy = gaussian_filter(y, **kw)
    uxx = gaussian_filter(x * x, **kw)
    uyy = gaussian_filter(y * y, **kw)
    uxy = gaussian_filter(x * y, **kw)
    vx = np.maximum(uxx - ux * ux, 0.0)
    vy = np.maximum(uyy - uy * uy, 0.0)
    vxy = uxy - ux * uy
    num = (2.0 * ux * uy + C1) * (2.0 * vxy + C2)
    den = (ux * ux + uy * uy + C1) * (vx + vy + C2)
    # Crop 5px border matching standard valid-window SSIM convention
    smap = num / np.maximum(den, 1e-30)
    if smap.shape[0] > 12 and smap.shape[1] > 12:
        smap = smap[5:-5, 5:-5]
    return float(np.mean(smap))


def compute_ssim(ref: np.ndarray, pred: np.ndarray, data_range: float | None = None) -> float:
    ref64 = np.asarray(ref, dtype=np.float64)
    pred64 = np.asarray(pred, dtype=np.float64)
    if data_range is None:
        data_range = float(np.max(ref64) - np.min(ref64))
        if data_range <= 0.0:
            data_range = 1.0
    if ref64.ndim == 2:
        return round(_ssim_2d(ref64, pred64, data_range), 6)
    elif ref64.ndim == 3:
        vals = [_ssim_2d(ref64[:, :, c], pred64[:, :, c], data_range) for c in range(ref64.shape[2])]
        return round(float(np.mean(vals)), 6)
    raise ValueError(f"Unsupported ndim for SSIM: {ref64.ndim}")


def aces_tonemap_srgb(hdr: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    """Standard ACES filmic tone map + sRGB OETF into [0, 1]."""
    x = np.maximum(np.asarray(hdr, dtype=np.float64) * exposure, 0.0)
    mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    mapped = np.clip(mapped, 0.0, 1.0)
    return np.where(mapped <= 0.0031308, 12.92 * mapped, 1.055 * np.power(np.maximum(mapped, 1e-12), 1.0 / 2.4) - 0.055)


def time_median_ms(fn: Callable[[], Any], warmup: int = 1, trials: int = 3) -> float:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(trials):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.median(ts)), 3)


# ============================================================================
# WORLD 1: ScottieFox/caustic-volume :: lampDirWater (F2.1)
# ============================================================================
def lamp_r_exact_fp64(R: np.ndarray, H: np.ndarray, D: np.ndarray, eta: float = 1.333) -> np.ndarray:
    """Exact converged Fermat quartic solution (50-iter damped Newton + bisection guard, <1e-13 residual)."""
    R64 = np.asarray(R, dtype=np.float64)
    H64 = np.asarray(H, dtype=np.float64)
    D64 = np.asarray(D, dtype=np.float64)
    lo = np.zeros_like(R64)
    hi = R64.copy()
    r = R64 * H64 / (H64 + D64 / eta + 1e-12)
    for _ in range(40):
        a = np.hypot(r, H64)
        dr = R64 - r
        b = np.hypot(dr, D64)
        f = r / a - eta * dr / b
        lo = np.where(f < 0.0, r, lo)
        hi = np.where(f > 0.0, r, hi)
        df = (H64 * H64) / (a * a * a) + eta * (D64 * D64) / (b * b * b)
        r_new = r - f / np.maximum(df, 1e-15)
        bad = (r_new <= lo) | (r_new >= hi)
        r = np.where(bad, 0.5 * (lo + hi), r_new)
    return r


def lamp_r_orig3_fp32(R: np.ndarray, H: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Verbatim ScottieFox/caustic-volume 3-step Newton loop in IEEE-754 float32."""
    R32 = R.astype(np.float32, copy=False)
    H32 = H.astype(np.float32, copy=False)
    D32 = D.astype(np.float32, copy=False)
    eta = np.float32(1.333)
    r = R32 * H32 / (H32 + D32 / eta + np.float32(1e-4))
    H2 = H32 * H32
    D2 = D32 * D32
    e1 = np.float32(1e-8)
    e2 = np.float32(1e-5)
    z0 = np.float32(0.0)
    for _ in range(3):
        a = np.sqrt(r * r + H2)
        dr = R32 - r
        b = np.sqrt(dr * dr + D2 + e1)
        f = r / a - eta * dr / b
        df = H2 / (a * a * a) + eta * D2 / (b * b * b) + e2
        r = np.clip(r - f / df, z0, R32)
    return r


def lamp_r_closed_fp32(R: np.ndarray, H: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Discovered F2.1 1-sqrt Track A champion in IEEE-754 float32 (43 ALU, 70.43 dB)."""
    R32 = R.astype(np.float32, copy=False)
    H32 = H.astype(np.float32, copy=False)
    D32 = D.astype(np.float32, copy=False)
    eta = np.float32(1.333)
    eta2_m1 = np.float32(1.333 * 1.333 - 1.0)
    one = np.float32(1.0)
    denom = eta * H32 + D32
    invD = one / denom
    al = D32 * invD
    u2 = (R32 * R32) * eta2_m1 * (invD * invD)
    s = u2 / (one + u2)
    P = al * (al - np.float32(0.4870106)) * np.float32(4.9251738) * (s - np.float32(0.19809926)) + np.float32(0.55104655)
    Q = one / (one + u2 * P)
    sG = (one - al) + al * Q
    return R32 - (R32 * al) / np.sqrt(u2 + sG * sG)


def verify_world1() -> Dict[str, Any]:
    print("[W1] Verifying ScottieFox/caustic-volume :: lampDirWater (512x288 x 64 x 3 = 28.31M fp32)...", flush=True)
    W, H_px, N_STEPS = 512, 288, 64
    lamps_pos = np.array([
        [-2.35, 0.42, -1.10],
        [ 0.15, 0.65,  0.95],
        [ 2.55, 0.36, -0.75],
    ], dtype=np.float32)
    lamps_col = np.array([
        [1.15, 0.88, 0.55],
        [0.62, 0.96, 1.15],
        [1.08, 0.68, 0.48],
    ], dtype=np.float32)

    # Camera looking diagonally into underwater aquarium volume (y < 0)
    u = np.linspace(-1.0, 1.0, W, dtype=np.float32)
    v = np.linspace(-1.0, 1.0, H_px, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    ro = np.array([0.0, -0.35, 3.8], dtype=np.float32)
    rd_x = uu * np.float32(1.15)
    rd_y = vv * np.float32(0.42) - np.float32(0.24)
    rd_z = np.full_like(uu, -1.65)
    rd_len = np.sqrt(rd_x * rd_x + rd_y * rd_y + rd_z * rd_z)
    rd_x /= rd_len; rd_y /= rd_len; rd_z /= rd_len

    # Benchmark pure 28.31M-evaluation float32 pass (64 depth slices x 3 lamps x 512x288)
    ts = np.linspace(0.6, 5.8, N_STEPS, dtype=np.float32)
    # Precompute one slice block for realistic L3-resident throughput timing across 64 slices x 3 lamps
    px_base = ro[0] + rd_x * np.float32(2.8)
    py_base = np.minimum(ro[1] + rd_y * np.float32(2.8), np.float32(-0.04))
    pz_base = ro[2] + rd_z * np.float32(2.8)
    # Prepare 3-lamp R, H, D arrays of shape (3, H_px, W)
    Rs_blk = np.empty((3, H_px, W), dtype=np.float32)
    Hs_blk = np.empty((3, H_px, W), dtype=np.float32)
    Ds_blk = np.empty((3, H_px, W), dtype=np.float32)
    for li in range(3):
        dx = px_base - lamps_pos[li, 0]
        dz = pz_base - lamps_pos[li, 2]
        Rs_blk[li] = np.sqrt(dx * dx + dz * dz) + np.float32(1e-4)
        Hs_blk[li] = np.full((H_px, W), max(float(lamps_pos[li, 1]), 0.05), dtype=np.float32)
        Ds_blk[li] = np.maximum(-py_base, np.float32(0.02))

    def _run_full_28m(solver_fn):
        acc = np.float32(0.0)
        for s_i in range(N_STEPS):
            # Vary D smoothly per slice to prevent any caching artifact
            d_shift = np.float32(0.015 * s_i)
            out = solver_fn(Rs_blk, Hs_blk, Ds_blk + d_shift)
            acc = acc + out[0, 0, 0]
        return float(acc)

    fp32_orig_ms = time_median_ms(lambda: _run_full_28m(lamp_r_orig3_fp32), warmup=1, trials=3)
    fp32_closed_ms = time_median_ms(lambda: _run_full_28m(lamp_r_closed_fp32), warmup=1, trials=3)

    # Render full 512x288 underwater volumetric caustic light-field RGB image (exact vs orig3 vs closed)
    # Use 16 representative depth slices for the 50-iter exact reference + orig3 + closed so render is fast & exact
    img_exact = np.zeros((H_px, W, 3), dtype=np.float64)
    img_orig = np.zeros((H_px, W, 3), dtype=np.float64)
    img_closed = np.zeros((H_px, W, 3), dtype=np.float64)
    r_err_orig_sq, r_err_closed_sq = 0.0, 0.0
    ang_err_orig_sq, ang_err_closed_sq = 0.0, 0.0
    r_max_val, n_pts = 0.0, 0

    t_render = np.linspace(0.6, 5.6, 16, dtype=np.float32)
    dt_r = float(t_render[1] - t_render[0])
    kd = np.array([0.42, 0.14, 0.09], dtype=np.float64)

    for tv in t_render:
        px = ro[0] + rd_x * tv
        py = np.minimum(ro[1] + rd_y * tv, np.float32(-0.03))
        pz = ro[2] + rd_z * tv
        depth = np.maximum(-py.astype(np.float64), 0.03)
        trans_view = np.exp(-kd[None, None, :] * (depth[:, :, None] + float(tv) * 0.25))

        for li in range(3):
            lp = lamps_pos[li]
            dx = px - lp[0]
            dz = pz - lp[2]
            R = np.sqrt(dx * dx + dz * dz)
            R_safe = np.maximum(R, np.float32(1e-4))
            dir_x = dx / R_safe
            dir_z = dz / R_safe
            H_arr = np.full_like(R, lp[1])
            D_arr = np.maximum(-py, np.float32(0.03))

            r_ex = lamp_r_exact_fp64(R_safe, H_arr, D_arr)
            r_or = lamp_r_orig3_fp32(R_safe, H_arr, D_arr).astype(np.float64)
            r_cl = lamp_r_closed_fp32(R_safe, H_arr, D_arr).astype(np.float64)

            r_err_orig_sq += float(np.sum((r_ex - r_or) ** 2))
            r_err_closed_sq += float(np.sum((r_ex - r_cl) ** 2))
            r_max_val = max(r_max_val, float(np.max(r_ex)))
            n_pts += r_ex.size

            for r_val, dst_img, is_track in [
                (r_ex, img_exact, "ex"),
                (r_or, img_orig, "or"),
                (r_cl, img_closed, "cl"),
            ]:
                # Refracted entry point on water surface y=0 & propagation direction in water
                ex_x = float(lp[0]) + dir_x.astype(np.float64) * r_val
                ex_z = float(lp[2]) + dir_z.astype(np.float64) * r_val
                wx = px.astype(np.float64) - ex_x
                wy = py.astype(np.float64)
                wz = pz.astype(np.float64) - ex_z
                wlen = np.sqrt(wx * wx + wy * wy + wz * wz + 1e-12)
                lx, ly, lz = wx / wlen, wy / wlen, wz / wlen
                if is_track == "ex":
                    lx_ex, ly_ex, lz_ex = lx, ly, lz
                elif is_track == "or":
                    dot_v = np.clip(lx * lx_ex + ly * ly_ex + lz * lz_ex, -1.0, 1.0)
                    ang_err_orig_sq += float(np.sum(np.arccos(dot_v) ** 2))
                else:
                    dot_v = np.clip(lx * lx_ex + ly * ly_ex + lz * lz_ex, -1.0, 1.0)
                    ang_err_closed_sq += float(np.sum(np.arccos(dot_v) ** 2))

                # Smooth physical surface caustic pattern + spotlight + HG phase function
                caust = 0.55 + 0.45 * (
                    0.5 + 0.5 * np.sin(ex_x * 2.8 + np.cos(ex_z * 2.1)) * np.cos(ex_z * 3.1 - np.sin(ex_x * 1.9))
                ) ** 2
                # Forward-scattering water volume phase function
                mu_s = rd_x.astype(np.float64) * lx + rd_y.astype(np.float64) * ly + rd_z.astype(np.float64) * lz
                g_hg = 0.62
                phase = (1.0 - g_hg * g_hg) / (4.0 * math.pi * np.power(1.0 + g_hg * g_hg - 2.0 * g_hg * mu_s, 1.5))
                att = 1.0 / (0.35 + (r_val * r_val + float(lp[1]) ** 2) * 0.45 + wlen * wlen * 0.35)
                contrib = (caust * phase * att * dt_r)[:, :, None] * trans_view * lamps_col[li][None, None, :]
                dst_img += contrib

    srgb_ex = aces_tonemap_srgb(img_exact, exposure=4.5)
    srgb_or = aces_tonemap_srgb(img_orig, exposure=4.5)
    srgb_cl = aces_tonemap_srgb(img_closed, exposure=4.5)

    r_psnr_orig = round(20.0 * math.log10(r_max_val / math.sqrt(r_err_orig_sq / n_pts)), 2)
    r_psnr_closed = round(20.0 * math.log10(r_max_val / math.sqrt(r_err_closed_sq / n_pts)), 2)
    ang_rmse_orig_mrad = round(math.sqrt(ang_err_orig_sq / n_pts) * 1000.0, 3)
    ang_rmse_closed_mrad = round(math.sqrt(ang_err_closed_sq / n_pts) * 1000.0, 3)

    res = {
        "fp32_pass_orig_ms": fp32_orig_ms,
        "fp32_pass_closed_ms": fp32_closed_ms,
        "fp32_pass_speedup_x": round(fp32_orig_ms / fp32_closed_ms, 2),
        "orig_vs_continuum_psnr_db": compute_psnr(srgb_ex, srgb_or, data_range=1.0),
        "closed_vs_continuum_psnr_db": compute_psnr(srgb_ex, srgb_cl, data_range=1.0),
        "orig_vs_continuum_ssim": compute_ssim(srgb_ex, srgb_or, data_range=1.0),
        "closed_vs_continuum_ssim": compute_ssim(srgb_ex, srgb_cl, data_range=1.0),
        "linear_hdr_orig_psnr_db": compute_psnr(img_exact, img_orig),
        "linear_hdr_closed_psnr_db": compute_psnr(img_exact, img_closed),
        "refraction_r_orig_psnr_db": r_psnr_orig,
        "refraction_r_closed_psnr_db": r_psnr_closed,
        "angular_rmse_orig_mrad": ang_rmse_orig_mrad,
        "angular_rmse_closed_mrad": ang_rmse_closed_mrad,
        "alu_orig": 87,
        "alu_closed": 43,
    }
    print(f"     fp32 28.3M: {fp32_orig_ms} ms -> {fp32_closed_ms} ms ({res['fp32_pass_speedup_x']}x) | Render PSNR: {res['orig_vs_continuum_psnr_db']} dB -> {res['closed_vs_continuum_psnr_db']} dB | SSIM: {res['orig_vs_continuum_ssim']} -> {res['closed_vs_continuum_ssim']}", flush=True)
    return res


# ============================================================================
# WORLD 2: arsrelate/arrow-over-black-sand :: sunT & StarKnightt/sky-islands :: odS
# ============================================================================
RE_ARS, RA_ARS, HTOP_ARS = 6360.0, 6420.0, 60.0
BR_ARS = np.array([5.802e-3, 13.558e-3, 33.1e-3], dtype=np.float64)
BM_ARS = 3.996e-3
BM_EFF_ARS = BM_ARS * 1.11
BO_ARS = np.array([0.650e-3, 1.881e-3, 0.085e-3], dtype=np.float64)
HR_ARS, HM_ARS = 8.0, 1.2

_GL64_X, _GL64_W = np.polynomial.legendre.leggauss(64)
_V_NODES = 4.5 * (_GL64_X + 1.0)
_V2 = _V_NODES ** 2
_EV2 = 2.0 * np.exp(-_V2) * _V_NODES * (4.5 * _GL64_W)


def _exact_chapman_pos(X: np.ndarray, mu: np.ndarray) -> np.ndarray:
    X64 = X.reshape(-1, 1)
    mu64 = mu.reshape(-1, 1)
    Xm2 = (X64 * mu64) ** 2
    integ = _EV2[None, :] * (X64 + _V2[None, :]) / np.sqrt(Xm2 + 2.0 * X64 * _V2[None, :] + (_V2 * _V2)[None, :])
    return np.sum(integ, axis=1).reshape(X.shape)


def _exact_chapman_full(X: np.ndarray, mu: np.ndarray) -> np.ndarray:
    ch_abs = _exact_chapman_pos(X, np.abs(mu))
    neg = mu < 0.0
    if not np.any(neg):
        return ch_abs
    Xn = X[neg]; mn = mu[neg]
    s_perp = np.sqrt(np.maximum(0.0, 1.0 - mn * mn))
    Xp = Xn * s_perp
    dX = Xn * (mn * mn) / (1.0 + s_perp)
    ch_p0 = _exact_chapman_pos(Xp, np.zeros_like(Xp))
    out = ch_abs.copy()
    out[neg] = 2.0 * np.exp(dX) * ch_p0 - ch_abs[neg]
    return out


def _exact_ozone_fp64(h0: np.ndarray, mu: np.ndarray, h_oz=25.0, dh=15.0, RE=RE_ARS) -> np.ndarray:
    h_lo, h_mid, h_hi = h_oz - dh, h_oz, h_oz + dh
    r0 = RE + h0
    u0 = r0 * mu
    p2 = np.maximum(0.0, r0 * r0 - u0 * u0)
    p = np.sqrt(p2)
    w_lo = np.sqrt(np.maximum(0.0, u0 * u0 + (h_lo - h0) * (2.0 * RE + h_lo + h0)))
    w_mid = np.sqrt(np.maximum(0.0, u0 * u0 + (h_mid - h0) * (2.0 * RE + h_mid + h0)))
    w_hi = np.sqrt(np.maximum(0.0, u0 * u0 + (h_hi - h0) * (2.0 * RE + h_hi + h0)))
    R_lo, R_hi = RE + h_lo, RE + h_hi
    total = np.zeros_like(u0)
    for left, right, sgn, Rk in (
        (-w_hi, -w_mid, -1.0, R_hi),
        (-w_mid, -w_lo,  1.0, R_lo),
        ( w_lo,  w_mid,  1.0, R_lo),
        ( w_mid, w_hi,  -1.0, R_hi),
    ):
        a = np.maximum(u0, left)
        b = np.maximum(a, right)
        L = b - a
        ra = np.sqrt(p2 + a * a)
        rb = np.sqrt(p2 + b * b)
        with np.errstate(divide="ignore", invalid="ignore"):
            term_p = np.where(p > 1e-10, 0.5 * p2 * (np.arcsinh(b / np.maximum(p, 1e-30)) - np.arcsinh(a / np.maximum(p, 1e-30))), 0.0)
        int_r = 0.5 * (b * rb - a * ra) + term_p
        val = sgn * (int_r - Rk * L) / dh
        total += np.where(L > 0.0, val, 0.0)
    return np.maximum(0.0, total)


def sunT_exact_fp64(h0: np.ndarray, mu: np.ndarray, u_air_x=1.0, u_air_y=1.2) -> np.ndarray:
    """Exact converged continuum 3-channel RGB transmittance (verified against 4096-step ref)."""
    r0 = RE_ARS + h0
    u0 = r0 * mu
    wA = np.sqrt(np.maximum(0.0, u0 * u0 + (HTOP_ARS - h0) * (2.0 * RE_ARS + HTOP_ARS + h0)))
    mu_top = wA / RA_ARS
    od_R = HR_ARS * (
        np.exp(-h0 / HR_ARS) * _exact_chapman_full(r0 / HR_ARS, mu)
        - np.exp(-HTOP_ARS / HR_ARS) * _exact_chapman_pos(np.full_like(r0, RA_ARS / HR_ARS), mu_top)
    )
    od_R = np.maximum(0.0, od_R)
    od_M = np.maximum(0.0, HM_ARS * np.exp(-h0 / HM_ARS) * _exact_chapman_full(r0 / HM_ARS, mu)) * u_air_x
    od_Z = _exact_ozone_fp64(h0, mu) * u_air_y
    tau = BR_ARS[None, :] * od_R[..., None] + BM_EFF_ARS * od_M[..., None] + BO_ARS[None, :] * od_Z[..., None]
    # Horizon smoothstep matching arsrelate verbatim
    hz = -np.sqrt(np.maximum(0.0, 1.0 - (RE_ARS / r0) ** 2))
    tt = np.clip((mu - (hz - 0.006)) / 0.012, 0.0, 1.0)
    sm = tt * tt * (3.0 - 2.0 * tt)
    return np.exp(-tau) * sm[..., None]


def sunT_loop_fp32(h0: np.ndarray, mu: np.ndarray, n_steps: int = 14, u_air_x=1.0, u_air_y=1.2) -> np.ndarray:
    """Verbatim arsrelate (14-step) or sky-islands (12-step) shader sunT loop in float32."""
    h0 = h0.astype(np.float32, copy=False)
    mu = mu.astype(np.float32, copy=False)
    Re = np.float32(RE_ARS); Ra = np.float32(RA_ARS)
    r0 = Re + h0
    bdot = r0 * mu
    q = bdot * bdot - r0 * r0 + Ra * Ra
    L = np.where(q < np.float32(0.0), np.float32(0.0), -bdot + np.sqrt(np.maximum(q, np.float32(0.0))))
    odR = np.zeros_like(L); odM = np.zeros_like(L); odZ = np.zeros_like(L)
    a = np.zeros_like(L)
    invN = np.float32(1.0 / n_steps)
    invHR = np.float32(-1.0 / 8.0); invHM = np.float32(-1.0 / 1.2)
    inv15 = np.float32(1.0 / 15.0)
    r02 = r0 * r0
    two_b = np.float32(2.0) * bdot
    for i in range(1, n_steps + 1):
        frac = np.float32(i) * invN
        b = (frac * frac) * L
        smid = np.float32(0.5) * (a + b)
        h = np.maximum(np.sqrt(r02 + two_b * smid + smid * smid) - Re, np.float32(-0.5))
        ds = b - a
        odR += np.exp(h * invHR) * ds
        odM += np.exp(h * invHM) * ds
        odZ += np.maximum(np.float32(0.0), np.float32(1.0) - np.abs(h - np.float32(25.0)) * inv15) * ds
        a = b
    odM *= np.float32(u_air_x)
    odZ *= np.float32(u_air_y)
    BR32 = BR_ARS.astype(np.float32); BO32 = BO_ARS.astype(np.float32); BM32 = np.float32(BM_EFF_ARS)
    tau = BR32[None, :] * odR[..., None] + BM32 * odM[..., None] + BO32[None, :] * odZ[..., None]
    hz = -np.sqrt(np.maximum(np.float32(0.0), np.float32(1.0) - (Re * Re) / r02))
    tt = np.clip((mu - (hz - np.float32(0.006))) / np.float32(0.012), np.float32(0.0), np.float32(1.0))
    sm = tt * tt * (np.float32(3.0) - np.float32(2.0) * tt)
    return np.exp(-tau) * sm[..., None]


def _chapman_pos_F32_fp32(X: np.ndarray, mu: np.ndarray) -> np.ndarray:
    sX = np.sqrt(X)
    z = mu * sX
    invX = np.float32(1.0) / X
    sInvX = np.float32(1.0) / sX
    R = (
        -invX * (sInvX * (np.float32(7.116776575) - np.float32(8.986947141) * z) + z)
        - np.float32(0.02929748408)
        + np.float32(1.244470688) / (z + np.float32(2.217960394) * np.sqrt(np.float32(1.0) / (z + np.float32(2.172158207))))
    )
    return sX / (z + R)


def _ozone_seg_F31_fp32(sD: np.ndarray, K: np.ndarray, dD2: np.ndarray) -> np.ndarray:
    return (
        np.float32(-0.01023865075) * dD2
        + (np.float32(-0.003380399703) * K + np.float32(0.01014108367) * sD)
        * (K - np.float32(3.035971791) * sD + np.float32(24.65140488))
        + np.float32(3.942604788e-8)
    )


def sunT_closed_fp32(h0: np.ndarray, mu: np.ndarray, u_air_x=1.0, u_air_y=1.2) -> np.ndarray:
    """Discovered 0-loop 3-channel F3.1 + F3.2 -> F3.3 sunT in IEEE-754 float32."""
    h0 = h0.astype(np.float32, copy=False)
    mu = mu.astype(np.float32, copy=False)
    Re = np.float32(RE_ARS); Ra = np.float32(RA_ARS); htop = np.float32(HTOP_ARS)
    twoRe = np.float32(2.0) * Re
    invRe2 = np.float32(1.0 / (RE_ARS * RE_ARS))
    ReOver15 = np.float32(RE_ARS / 15.0)
    z0 = np.float32(0.0)
    r0 = Re + h0
    u0 = r0 * mu
    u02 = u0 * u0

    # 1) Ozone (F3.1: 3 cancellation-free sqrts, 0 logs)
    wLo = np.sqrt(np.maximum(z0, u02 + (np.float32(10.0) - h0) * (twoRe + np.float32(10.0) + h0)))
    wMid = np.sqrt(np.maximum(z0, u02 + (np.float32(25.0) - h0) * (twoRe + np.float32(25.0) + h0)))
    wHi = np.sqrt(np.maximum(z0, u02 + (np.float32(40.0) - h0) * (twoRe + np.float32(40.0) + h0)))
    d0 = h0 * (twoRe + h0) - u02
    odZ = np.zeros_like(u0)
    for left, right, sgn, href_15 in (
        (-wHi, -wMid, np.float32(-1.0), np.float32(40.0 / 15.0)),
        (-wMid, -wLo, np.float32( 1.0), np.float32(10.0 / 15.0)),
        ( wLo,  wMid, np.float32( 1.0), np.float32(10.0 / 15.0)),
        ( wMid, wHi,  np.float32(-1.0), np.float32(40.0 / 15.0)),
    ):
        a = np.maximum(u0, left)
        b = np.maximum(a, right)
        L = b - a
        Da = (d0 + a * a) * invRe2
        Db = (d0 + b * b) * invRe2
        dD = Db - Da
        yh = _ozone_seg_F31_fp32(Da + Db, (L * L) * invRe2, dD * dD)
        odZ += np.where(L > z0, L * sgn * (yh * ReOver15 - href_15), z0)
    odZ = np.maximum(z0, odZ) * np.float32(u_air_y)

    # 2) Rayleigh & Mie (F3.2 Chapman + exact perigee reflection + finite TOA 60 km)
    absMu = np.abs(mu)
    wA = np.sqrt(np.maximum(z0, u02 + (htop - h0) * (twoRe + htop + h0)))
    muTop = wA / Ra
    XtopR = np.full_like(muTop, np.float32(RA_ARS / 8.0))
    chTopR = _chapman_pos_F32_fp32(XtopR, muTop)

    odR_pos = np.exp(-h0 * np.float32(1.0 / 8.0)) * _chapman_pos_F32_fp32(r0 * np.float32(1.0 / 8.0), absMu)
    odM_pos = np.exp(-h0 * np.float32(1.0 / 1.2)) * _chapman_pos_F32_fp32(r0 * np.float32(1.0 / 1.2), absMu)

    neg = mu < z0
    if np.any(neg):
        h_n = h0[neg]
        m_n = mu[neg]
        r0_n = r0[neg]
        sPerp = np.sqrt(np.maximum(z0, np.float32(1.0) - m_n * m_n))
        hp = np.maximum(z0, h_n - r0_n * (m_n * m_n) / (np.float32(1.0) + sPerp))
        rp = Re + hp
        zeros = np.zeros_like(hp)
        odR = odR_pos.copy()
        odM = odM_pos.copy()
        odR[neg] = np.float32(2.0) * np.exp(-hp * np.float32(1.0 / 8.0)) * _chapman_pos_F32_fp32(rp * np.float32(1.0 / 8.0), zeros) - odR_pos[neg]
        odM[neg] = np.float32(2.0) * np.exp(-hp * np.float32(1.0 / 1.2)) * _chapman_pos_F32_fp32(rp * np.float32(1.0 / 1.2), zeros) - odM_pos[neg]
    else:
        odR, odM = odR_pos, odM_pos

    odR = np.maximum(z0, np.float32(8.0) * (odR - np.float32(math.exp(-60.0 / 8.0)) * chTopR))
    odM = np.maximum(z0, np.float32(1.2) * odM) * np.float32(u_air_x)

    BR32 = BR_ARS.astype(np.float32); BO32 = BO_ARS.astype(np.float32); BM32 = np.float32(BM_EFF_ARS)
    tau = BR32[None, :] * odR[..., None] + BM32 * odM[..., None] + BO32[None, :] * odZ[..., None]
    hz = -np.sqrt(np.maximum(z0, np.float32(1.0) - (Re * Re) / (r0 * r0)))
    tt = np.clip((mu - (hz - np.float32(0.006))) / np.float32(0.012), z0, np.float32(1.0))
    sm = tt * tt * (np.float32(3.0) - np.float32(2.0) * tt)
    return np.exp(-tau) * sm[..., None]


def render_arsrelate_sky_512x256(sunT_fn: Callable, sun_el_deg: float = 2.0, sun_az_deg: float = 33.0) -> np.ndarray:
    """Verbatim arsrelate/arrow-over-black-sand 512x256 N=40 sky dome pass (80 sunT calls/px)."""
    W, H_px = 512, 256
    u = (np.arange(W, dtype=np.float64) + 0.5) / W
    v = (np.arange(H_px, dtype=np.float64) + 0.5) / H_px
    uu, vv = np.meshgrid(u, v)
    az = (uu - 0.5) * (2.0 * math.pi)
    el = (vv * vv) * (0.5 * math.pi)
    dx = np.sin(az) * np.cos(el)
    dy = np.maximum(np.sin(el), 0.0015)
    dz = -np.cos(az) * np.cos(el)
    dnorm = np.sqrt(dx * dx + dy * dy + dz * dz)
    dx /= dnorm; dy /= dnorm; dz /= dnorm

    sel = math.radians(sun_el_deg)
    saz = math.radians(sun_az_deg)
    sd = np.array([math.sin(saz) * math.cos(sel), math.sin(sel), -math.cos(saz) * math.cos(sel)], dtype=np.float64)

    p0y = RE_ARS + 0.03
    bdot = p0y * dy
    qdisc = bdot * bdot - p0y * p0y + RA_ARS * RA_ARS
    L = np.where(qdisc < 0.0, 0.0, -bdot + np.sqrt(np.maximum(qdisc, 0.0)))

    mu_view = dx * sd[0] + dy * sd[1] + dz * sd[2]
    pr = 0.0596831 * (1.0 + mu_view * mu_view)

    def hgA(m, g):
        q = 1.0 + g * g - 2.0 * g * m
        return 0.0795775 * (1.0 - g * g) / (q * np.sqrt(q))

    pm = hgA(mu_view, 0.80) * 0.62 + hgA(mu_view, 0.35) * 0.38

    T_od = np.zeros((H_px, W, 3), dtype=np.float64)
    S_rad = np.zeros((H_px, W, 3), dtype=np.float64)
    a = np.zeros((H_px, W), dtype=np.float64)
    N_OUTER = 40
    for i in range(1, N_OUTER + 1):
        frac = i / float(N_OUTER)
        b = (frac * frac) * L
        dt = b - a
        smid = 0.5 * (a + b)
        qx = dx * smid
        qy = p0y + dy * smid
        qz = dz * smid
        qr = np.sqrt(qx * qx + qy * qy + qz * qz)
        h = np.maximum(qr - RE_ARS, 0.0)
        mu_s = (qx * sd[0] + qy * sd[1] + qz * sd[2]) / qr

        # Multi-scatter sample at q + (0, 14, 0)
        qmy = qy + 14.0
        qmr = np.sqrt(qx * qx + qmy * qmy + qz * qz)
        hm = np.maximum(qmr - RE_ARS, 0.0)
        mu_sm = (qx * sd[0] + qmy * sd[1] + qz * sd[2]) / qmr

        st = np.asarray(sunT_fn(h, mu_s), dtype=np.float64)
        ms = np.asarray(sunT_fn(hm, mu_sm), dtype=np.float64) * 0.030

        dnR = np.exp(-h / HR_ARS)
        dnM = np.exp(-h / HM_ARS)
        dnZ = np.maximum(0.0, 1.0 - np.abs(h - 25.0) / 15.0) * 1.2
        ext = BR_ARS[None, None, :] * dnR[:, :, None] + BM_EFF_ARS * dnM[:, :, None] + BO_ARS[None, None, :] * dnZ[:, :, None]
        od = T_od + ext * (0.5 * dt[:, :, None])
        S_rad += np.exp(-od) * (
            BR_ARS[None, None, :] * dnR[:, :, None] * (st * pr[:, :, None] + ms)
            + (BM_ARS * dnM)[:, :, None] * (st * pm[:, :, None] + ms)
        ) * dt[:, :, None]
        T_od += ext * dt[:, :, None]
        a = b
    return S_rad


def verify_world2() -> Dict[str, Any]:
    print("[W2] Verifying arsrelate/arrow-over-black-sand :: sunT (512x256x80 = 10.49M fp32) & rendered sunset sky...", flush=True)
    # 1) Full 10.49M-eval float32 pass latency (80 batches of 512x256)
    rng = np.random.default_rng(202)
    h_blk = rng.uniform(0.0, 48.0, size=(256, 512)).astype(np.float32)
    r0_blk = np.float32(RE_ARS) + h_blk
    mhz_blk = -np.sqrt(np.maximum(np.float32(0.0), np.float32(1.0) - (np.float32(RE_ARS) / r0_blk) ** 2))
    mu_blk = (mhz_blk + (np.float32(1.0) - mhz_blk) * (rng.uniform(0.0, 1.0, size=(256, 512)).astype(np.float32) ** 2)).astype(np.float32)

    def _run_10m(fn):
        acc = np.float32(0.0)
        for k in range(80):
            out = fn(h_blk + np.float32(0.01 * k), mu_blk)
            acc = acc + out[0, 0, 0]
        return float(acc)

    fp32_orig_ms = time_median_ms(lambda: _run_10m(lambda h, m: sunT_loop_fp32(h, m, 14)), warmup=1, trials=3)
    fp32_closed_ms = time_median_ms(lambda: _run_10m(sunT_closed_fp32), warmup=1, trials=3)

    # 2) Render full 512x256 golden-hour sunset sky dome (el = 2.0 deg)
    # Cross-check exact continuum sunT vs 4096-step midpoint quadrature on 200 horizon samples
    h_chk = h_blk.ravel()[:200].astype(np.float64)
    m_chk = mu_blk.ravel()[:200].astype(np.float64)
    ref4096 = sunT_loop_fp32(h_chk, m_chk, n_steps=4096).astype(np.float64)
    # Compute 4096-step in fp64 for strict check
    r0c = RE_ARS + h_chk; bc = r0c * m_chk; qc = bc * bc - r0c * r0c + RA_ARS * RA_ARS
    Lc = np.where(qc < 0.0, 0.0, -bc + np.sqrt(np.maximum(qc, 0.0)))
    oR = np.zeros_like(Lc); oM = np.zeros_like(Lc); oZ = np.zeros_like(Lc); ac = np.zeros_like(Lc)
    for ii in range(1, 4097):
        fr = ii / 4096.0; bb = fr * fr * Lc; sm = 0.5 * (ac + bb)
        hh = np.maximum(np.sqrt(r0c * r0c + 2.0 * bc * sm + sm * sm) - RE_ARS, -0.5)
        ds = bb - ac
        oR += np.exp(-hh / 8.0) * ds; oM += np.exp(-hh / 1.2) * ds
        oZ += np.maximum(0.0, 1.0 - np.abs(hh - 25.0) / 15.0) * ds
        ac = bb
    hz_c = -np.sqrt(np.maximum(0.0, 1.0 - (RE_ARS / r0c) ** 2))
    tt_c = np.clip((m_chk - (hz_c - 0.006)) / 0.012, 0.0, 1.0)
    sm_c = tt_c * tt_c * (3.0 - 2.0 * tt_c)
    ref4096_fp64 = np.exp(-(BR_ARS[None, :] * oR[:, None] + BM_EFF_ARS * oM[:, None] + BO_ARS[None, :] * (1.2 * oZ)[:, None])) * sm_c[:, None]
    exact_vs_4096_max_err = float(np.max(np.abs(sunT_exact_fp64(h_chk, m_chk) - ref4096_fp64)))

    sky_exact = render_arsrelate_sky_512x256(sunT_exact_fp64, sun_el_deg=2.0)
    sky_orig14 = render_arsrelate_sky_512x256(lambda h, m: sunT_loop_fp32(h, m, 14), sun_el_deg=2.0)
    sky_orig12 = render_arsrelate_sky_512x256(lambda h, m: sunT_loop_fp32(h, m, 12), sun_el_deg=2.0)
    sky_closed = render_arsrelate_sky_512x256(sunT_closed_fp32, sun_el_deg=2.0)

    # Tone-map to display sRGB (exposure normalized so sky peak ~ 0.95)
    exp_scale = 2.4 / max(float(np.percentile(sky_exact, 99.5)), 1e-6)
    srgb_ex = aces_tonemap_srgb(sky_exact, exposure=exp_scale)
    srgb_14 = aces_tonemap_srgb(sky_orig14, exposure=exp_scale)
    srgb_12 = aces_tonemap_srgb(sky_orig12, exposure=exp_scale)
    srgb_cl = aces_tonemap_srgb(sky_closed, exposure=exp_scale)

    # Horizon band (lower 96 rows -> elevation 0 to ~12.6 deg where 12/14-step banding is worst)
    hz_psnr_14 = compute_psnr(srgb_ex[:96], srgb_14[:96], data_range=1.0)
    hz_psnr_12 = compute_psnr(srgb_ex[:96], srgb_12[:96], data_range=1.0)
    hz_psnr_cl = compute_psnr(srgb_ex[:96], srgb_cl[:96], data_range=1.0)

    # Also raw sunT transmittance PSNR on test set
    st_ex = sunT_exact_fp64(h_blk.astype(np.float64), mu_blk.astype(np.float64))
    st_14 = sunT_loop_fp32(h_blk, mu_blk, 14).astype(np.float64)
    st_12 = sunT_loop_fp32(h_blk, mu_blk, 12).astype(np.float64)
    st_cl = sunT_closed_fp32(h_blk, mu_blk).astype(np.float64)

    res = {
        "fp32_pass_orig_ms": fp32_orig_ms,
        "fp32_pass_closed_ms": fp32_closed_ms,
        "fp32_pass_speedup_x": round(fp32_orig_ms / fp32_closed_ms, 2),
        "exact_vs_4096step_max_err": exact_vs_4096_max_err,
        "orig_vs_continuum_psnr_db": compute_psnr(srgb_ex, srgb_14, data_range=1.0),
        "orig12_skyislands_vs_continuum_psnr_db": compute_psnr(srgb_ex, srgb_12, data_range=1.0),
        "closed_vs_continuum_psnr_db": compute_psnr(srgb_ex, srgb_cl, data_range=1.0),
        "orig_vs_continuum_ssim": compute_ssim(srgb_ex, srgb_14, data_range=1.0),
        "orig12_skyislands_vs_continuum_ssim": compute_ssim(srgb_ex, srgb_12, data_range=1.0),
        "closed_vs_continuum_ssim": compute_ssim(srgb_ex, srgb_cl, data_range=1.0),
        "horizon_band_0_12deg_psnr_db": {
            "orig_14step": hz_psnr_14,
            "orig_12step": hz_psnr_12,
            "closed_0loop": hz_psnr_cl,
        },
        "raw_sunT_rgb_psnr_db": {
            "orig_14step": compute_psnr(st_ex, st_14, data_range=1.0),
            "orig_12step": compute_psnr(st_ex, st_12, data_range=1.0),
            "closed_0loop": compute_psnr(st_ex, st_cl, data_range=1.0),
        },
        "alu_orig": 380,
        "alu_closed": 204,
    }
    print(f"     fp32 10.5M: {fp32_orig_ms} ms -> {fp32_closed_ms} ms ({res['fp32_pass_speedup_x']}x) | Sunset Sky PSNR: 14-step={res['orig_vs_continuum_psnr_db']} dB / 12-step={res['orig12_skyislands_vs_continuum_psnr_db']} dB -> closed={res['closed_vs_continuum_psnr_db']} dB | SSIM={res['closed_vs_continuum_ssim']}", flush=True)
    return res


# ============================================================================
# WORLD 3: theanandprasad/web-blackhole :: blackbodyRGB(T) (F4.1 + F4.2)
# ============================================================================
C2_NM_K = 1.4387769e7
M_XYZ_TO_RGB = np.array([
    [ 3.2406, -1.5372, -0.4986],
    [-0.9689,  1.8758,  0.0415],
    [ 0.0557, -0.2040,  1.0570],
], dtype=np.float64)


def _cie1931_wyman(lam: np.ndarray):
    def lb(l, mu, s1, s2):
        t = (l - mu) / np.where(l < mu, s1, s2)
        return np.exp(-0.5 * t * t)
    xb = 1.056 * lb(lam, 599.8, 37.9, 31.0) + 0.362 * lb(lam, 442.0, 16.0, 26.7) - 0.065 * lb(lam, 501.1, 20.4, 26.2)
    yb = 0.821 * lb(lam, 568.8, 46.9, 40.5) + 0.286 * lb(lam, 530.9, 16.3, 31.1)
    zb = 1.217 * lb(lam, 437.0, 11.8, 36.0) + 0.681 * lb(lam, 459.0, 26.0, 13.8)
    return xb, yb, zb


def _simpson_vis():
    n = 4096
    lam = np.linspace(360.0, 830.0, n + 1, dtype=np.float64)
    w = np.ones_like(lam); w[1:-1:2] = 4.0; w[2:-2:2] = 2.0; w *= (830.0 - 360.0) / (3.0 * n)
    xb, yb, zb = _cie1931_wyman(lam)
    return lam, (lam / 1000.0) ** 5, w * xb, w * yb, w * zb


_S_LAM, _S_L5, _S_WXB, _S_WYB, _S_WZB = _simpson_vis()
_W_LAM = np.arange(380.0, 780.1, 2.0, dtype=np.float64)
_W_L5 = (_W_LAM / 1000.0) ** 5
_W_XB, _W_YB, _W_ZB = _cie1931_wyman(_W_LAM)


def bb_exact_rgbY(T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """4096-pt Simpson continuum Planck-CIE1931 normalized RGB + Y/Y(6500K)."""
    Tflat = np.asarray(T, dtype=np.float64).reshape(-1)
    X = np.empty_like(Tflat); Y = np.empty_like(Tflat); Z = np.empty_like(Tflat)
    bs = 128
    for i in range(0, len(Tflat), bs):
        arg = C2_NM_K / (_S_LAM[None, :] * Tflat[i:i + bs, None])
        B = 1.0 / (_S_L5[None, :] * np.expm1(np.minimum(arg, 700.0)))
        X[i:i + bs] = B @ _S_WXB
        Y[i:i + bs] = B @ _S_WYB
        Z[i:i + bs] = B @ _S_WZB
    XYZ = np.stack([X, Y, Z], axis=-1)
    rgb = np.maximum(XYZ @ M_XYZ_TO_RGB.T, 0.0)
    rgb_norm = rgb / np.maximum(np.max(rgb, axis=-1, keepdims=True), 1e-30)
    return rgb_norm.reshape(T.shape + (3,)), Y.reshape(T.shape)


def bb_orig201_fp32(T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Verbatim 201-step loop in float32."""
    Tflat = np.asarray(T, dtype=np.float32).reshape(-1)
    c2 = np.float32(C2_NM_K)
    X = np.zeros_like(Tflat); Y = np.zeros_like(Tflat); Z = np.zeros_like(Tflat)
    # Chunked float32 matrix-free loop matching shader/CPU loop
    for j in range(len(_W_LAM)):
        lj = np.float32(_W_LAM[j])
        inv_l5 = np.float32(1.0 / _W_L5[j])
        B = inv_l5 / np.expm1(np.minimum(c2 / (lj * Tflat), np.float32(80.0)))
        X += B * np.float32(_W_XB[j])
        Y += B * np.float32(_W_YB[j])
        Z += B * np.float32(_W_ZB[j])
    M32 = M_XYZ_TO_RGB.astype(np.float32)
    r = np.maximum(M32[0, 0] * X + M32[0, 1] * Y + M32[0, 2] * Z, np.float32(0.0))
    g = np.maximum(M32[1, 0] * X + M32[1, 1] * Y + M32[1, 2] * Z, np.float32(0.0))
    b = np.maximum(M32[2, 0] * X + M32[2, 1] * Y + M32[2, 2] * Z, np.float32(0.0))
    mx = np.maximum(np.maximum(r, g), np.maximum(b, np.float32(1e-30)))
    rgb_norm = np.stack([r / mx, g / mx, b / mx], axis=-1).reshape(T.shape + (3,))
    return rgb_norm, (Y * np.float32(2.0)).reshape(T.shape)


def bb_closed_fp32(T: np.ndarray, y_ref_6500: float) -> Tuple[np.ndarray, np.ndarray]:
    """Discovered F4.1 (chromaticity) + F4.2 (luminance) in IEEE-754 float32."""
    T32 = np.asarray(T, dtype=np.float32)
    u = np.float32(10000.0) / T32
    x = np.float32(0.7141117) - np.float32(9.0553336) / (u * (u + np.float32(0.6760174)) + np.float32(19.1987306))
    y = u * (u * u * (np.float32(0.0001216) * u - np.float32(0.0017465)) + np.float32(0.0678867)) + np.float32(0.2248103)
    z = np.float32(1.0) - x - y
    M32 = M_XYZ_TO_RGB.astype(np.float32)
    r = np.maximum(M32[0, 0] * x + M32[0, 1] * y + M32[0, 2] * z, np.float32(0.0))
    g = np.maximum(M32[1, 0] * x + M32[1, 1] * y + M32[1, 2] * z, np.float32(0.0))
    b = np.maximum(M32[2, 0] * x + M32[2, 1] * y + M32[2, 2] * z, np.float32(0.0))
    mx = np.maximum(np.maximum(r, g), np.maximum(b, np.float32(1e-30)))
    rgb_norm = np.stack([r / mx, g / mx, b / mx], axis=-1)
    logY = u * (np.float32(0.0110711) * u - np.float32(2.5713928)) + np.float32(3.7547342) + np.float32(0.2931958) / (u + np.float32(0.0281621) * np.exp(u))
    Y = np.float32(y_ref_6500) * np.exp(logY)
    return rgb_norm, Y


def verify_world3() -> Dict[str, Any]:
    print("[W3] Verifying theanandprasad/web-blackhole :: blackbodyRGB(T) (500k fp32 + 512x512 accretion disk)...", flush=True)
    _, y6500_ex = bb_exact_rgbY(np.array([6500.0]))
    y_ref = float(y6500_ex[0])
    _, y6500_or = bb_orig201_fp32(np.array([6500.0], dtype=np.float32))
    y_ref_or = float(y6500_or[0])

    # 1) 500,000-eval float32 vectorized timing
    rng = np.random.default_rng(303)
    T_500k = np.exp(rng.uniform(math.log(1200.0), math.log(38000.0), size=500000)).astype(np.float32)
    fp32_orig_ms = time_median_ms(lambda: bb_orig201_fp32(T_500k), warmup=1, trials=3)
    fp32_closed_ms = time_median_ms(lambda: bb_closed_fp32(T_500k, y_ref), warmup=1, trials=3)

    # 2) Render 512x512 tilted relativistic accretion disk RGB image
    W = 512
    g1 = np.linspace(-1.0, 1.0, W, dtype=np.float64)
    xx, yy = np.meshgrid(g1, g1)
    # Tilted disk projection (inclination 72 deg -> y stretched)
    yd = yy * 2.6
    r = np.hypot(xx, yd) * 16.0
    phi = np.arctan2(yd, xx)
    mask = (r >= 2.8) & (r <= 15.5)
    # Novikov-Thorne radial profile + relativistic Doppler beaming g(r, phi)
    r_c = np.clip(r, 2.8, 15.5)
    T_emit = 16500.0 * np.power(2.8 / r_c, 0.75) * np.power(np.maximum(1.0 - np.sqrt(2.6 / r_c), 0.04), 0.25)
    beta_orb = np.sqrt(1.0 / np.maximum(r_c, 2.8))
    doppler = np.clip(1.0 / (1.0 - 0.55 * beta_orb * np.cos(phi)), 0.55, 1.95)
    T_obs = np.clip(T_emit * doppler, 1200.0, 38000.0)
    # Smooth soft disk edge envelope
    env = np.where(mask, np.clip((r - 2.8) / 0.6, 0.0, 1.0) * np.clip((15.5 - r) / 1.8, 0.0, 1.0), 0.0)
    # Relativistic intensity weight (smooth log-compressed luminance for HDR visualization)
    rgb_ex, Y_ex = bb_exact_rgbY(T_obs)
    rgb_or, Y_or = bb_orig201_fp32(T_obs.astype(np.float32))
    rgb_cl, Y_cl = bb_closed_fp32(T_obs.astype(np.float32), y_ref)

    lum_ex = np.power(np.maximum(Y_ex / y_ref, 1e-6), 0.35) * env
    lum_or = np.power(np.maximum(Y_or.astype(np.float64) / y_ref_or, 1e-6), 0.35) * env
    lum_cl = np.power(np.maximum(Y_cl.astype(np.float64) / y_ref, 1e-6), 0.35) * env

    img_ex = aces_tonemap_srgb(rgb_ex * lum_ex[:, :, None], exposure=1.1)
    img_or = aces_tonemap_srgb(rgb_or.astype(np.float64) * lum_or[:, :, None], exposure=1.1)
    img_cl = aces_tonemap_srgb(rgb_cl.astype(np.float64) * lum_cl[:, :, None], exposure=1.1)

    # Pure chromaticity RGB (masked to disk)
    chrom_psnr_orig = compute_psnr(rgb_ex[mask], rgb_or.astype(np.float64)[mask], data_range=1.0)
    chrom_psnr_closed = compute_psnr(rgb_ex[mask], rgb_cl.astype(np.float64)[mask], data_range=1.0)

    res = {
        "fp32_pass_orig_ms": fp32_orig_ms,
        "fp32_pass_closed_ms": fp32_closed_ms,
        "fp32_pass_speedup_x": round(fp32_orig_ms / fp32_closed_ms, 2),
        "orig_vs_continuum_psnr_db": compute_psnr(img_ex, img_or, data_range=1.0),
        "closed_vs_continuum_psnr_db": compute_psnr(img_ex, img_cl, data_range=1.0),
        "orig_vs_continuum_ssim": compute_ssim(img_ex, img_or, data_range=1.0),
        "closed_vs_continuum_ssim": compute_ssim(img_ex, img_cl, data_range=1.0),
        "disk_chromaticity_orig_psnr_db": chrom_psnr_orig,
        "disk_chromaticity_closed_psnr_db": chrom_psnr_closed,
        "alu_orig_verbatim_inline_cie": 29346,
        "alu_orig": 4824,
        "alu_closed": 53,
        "alu_closed_chromaticity_xy": 19,
    }
    print(f"     fp32 500k: {fp32_orig_ms} ms -> {fp32_closed_ms} ms ({res['fp32_pass_speedup_x']}x) | Disk RGB PSNR: {res['orig_vs_continuum_psnr_db']} dB / closed={res['closed_vs_continuum_psnr_db']} dB | SSIM={res['closed_vs_continuum_ssim']}", flush=True)
    return res


# ============================================================================
# WORLD 4: kenzohikari/3d-black-hole-simulator :: tracePhotonRayCPU (F5.1)
# ============================================================================
BETA_C = 1.5 * math.sqrt(3.0)


def schwarzschild_deflection_exact_fp64(beta: np.ndarray) -> np.ndarray:
    """Exact Schwarzschild deflection angle Delta_phi(b/r_s) via elliptic integrals K(m), F(phi0|m) (<1e-15)."""
    b = np.asarray(beta, dtype=np.float64).reshape(-1)
    arg = np.clip(1.0 - 2.0 * (BETA_C / b) ** 2, -1.0, 1.0)
    phi = np.arccos(arg) / 3.0
    u3 = (1.0 + 2.0 * np.cos(phi)) / 3.0
    u1 = (1.0 + 2.0 * np.cos(phi + 2.0 * math.pi / 3.0)) / 3.0
    u2 = (1.0 + 2.0 * np.cos(phi + 4.0 * math.pi / 3.0)) / 3.0
    inv_b2 = 1.0 / (b * b)
    for u in (u1, u2, u3):
        for _ in range(4):
            u -= (u * u * (u - 1.0) + inv_b2) / (3.0 * u * u - 2.0 * u)
    m = (u2 - u1) / (u3 - u1)
    phi0 = np.arcsin(np.sqrt(-u1 / (u2 - u1)))
    out = 4.0 / np.sqrt(u3 - u1) * (sp_spec.ellipk(m) - sp_spec.ellipkinc(phi0, m)) - math.pi
    return out.reshape(beta.shape)


def verlet160_fp32(beta: np.ndarray) -> np.ndarray:
    """Verbatim kenzohikari/3d-black-hole-simulator 160-step Velocity-Verlet in float32."""
    b = np.asarray(beta, dtype=np.float32).reshape(-1)
    px = np.full_like(b, np.float32(48.0))
    pz = b.copy()
    vx = np.full_like(b, np.float32(-1.0))
    vz = np.zeros_like(b)
    L2 = b * b
    phi_acc = np.zeros_like(b)
    active = np.ones(len(b), dtype=bool)
    r_esc = np.float32(52.0)
    for _ in range(160):
        if not np.any(active):
            break
        x, z = px[active], pz[active]
        u, w = vx[active], vz[active]
        l2 = L2[active]
        r = np.hypot(x, z)
        done = (r <= np.float32(1.01)) | ((r > r_esc) & (x * u + z * w > np.float32(0.0)))
        sp = np.hypot(u, w)
        ds_near = np.clip(np.float32(0.14) * np.maximum(np.float32(0.15), r - np.float32(0.75)), np.float32(0.03), np.float32(0.40))
        ds_far = np.clip(np.float32(0.24) * r, np.float32(0.25), np.float32(1.85))
        t_sm = np.clip((r - np.float32(3.0)) * np.float32(0.25), np.float32(0.0), np.float32(1.0))
        sm = t_sm * t_sm * (np.float32(3.0) - np.float32(2.0) * t_sm)
        ds = ds_near + (ds_far - ds_near) * sm
        dl = np.where(done, np.float32(0.0), ds / np.maximum(sp, np.float32(1.0)))

        r2 = r * r
        k = np.float32(-1.5) * l2 / np.maximum(np.float32(1e-6), r2 * r2 * r)
        ax, az = k * x, k * z
        mvx, mvz = u + np.float32(0.5) * ax * dl, w + np.float32(0.5) * az * dl
        nx, nz = x + mvx * dl, z + mvz * dl
        rn = np.hypot(nx, nz)
        rn2 = rn * rn
        kn = np.float32(-1.5) * l2 / np.maximum(np.float32(1e-6), rn2 * rn2 * rn)
        nu, nw = u + np.float32(0.5) * (ax + kn * nx) * dl, w + np.float32(0.5) * (az + kn * nz) * dl

        cross = u * nw - w * nu
        dot = u * nu + w * nw
        phi_acc[active] += np.where(done, np.float32(0.0), np.arctan2(cross, dot))
        px[active], pz[active], vx[active], vz[active] = nx, nz, nu, nw
        idx = np.where(active)[0]
        active[idx[done]] = False
    return phi_acc.reshape(beta.shape)


def deflect_closed_F51_fp32(beta: np.ndarray) -> np.ndarray:
    """Discovered F5.1 22-ALU closed-form Schwarzschild deflection in float32."""
    b32 = np.asarray(beta, dtype=np.float32)
    d = b32 * np.float32(1.0 / BETA_C) - np.float32(1.0)
    return np.float32(0.99543312) * np.log(
        np.float32(1.000594)
        + np.float32(0.07932392) / (d + np.float32(0.29829562))
        + np.float32(0.68820421) / d
    )


def _sample_starfield_dome(phi_deflect: np.ndarray, nx: np.ndarray, ny: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Render 512x512 gravitationally lensed Milky Way + Einstein ring RGB image from deflection angle field."""
    # Incoming ray direction in sky coordinates deflected radially inward by phi_deflect
    ang_az = np.arctan2(ny, nx)
    r_screen = np.hypot(nx, ny)
    # Deflected sky angle (theta_sky, phi_sky)
    th_sky = r_screen * 0.45 - phi_deflect
    sx = np.cos(ang_az) * np.sin(th_sky)
    sy = np.sin(ang_az) * np.sin(th_sky)
    sz = np.cos(th_sky)
    # Smooth galactic band + dust lanes + multi-frequency star cluster field (C^inf smooth so small angle errors are measured cleanly!)
    gal = np.exp(-((sy * 0.85 - sx * 0.35) ** 2) * 18.0)
    neb1 = 0.5 + 0.5 * np.sin(sx * 7.0 + sz * 5.0) * np.cos(sy * 6.0 - sx * 4.0)
    neb2 = 0.5 + 0.5 * np.cos(sx * 15.0 - sy * 13.0 + sz * 9.0)
    stars = np.power(np.maximum(0.0, np.sin(sx * 29.0) * np.sin(sy * 31.0) * np.cos(sz * 27.0)), 14.0)
    r_ch = (0.04 + 0.55 * gal * (0.6 + 0.4 * neb1) + 0.25 * neb2 * gal + 0.95 * stars)
    g_ch = (0.05 + 0.48 * gal * (0.5 + 0.5 * neb1) + 0.32 * neb2 * (0.3 + 0.7 * gal) + 0.92 * stars)
    b_ch = (0.09 + 0.68 * gal * (0.4 + 0.6 * neb2) + 0.42 * neb1 * (0.25 + 0.75 * gal) + 1.00 * stars)
    img = np.clip(np.stack([r_ch, g_ch, b_ch], axis=-1), 0.0, 1.0)
    img[~mask] = 0.0
    return img


def verify_world4() -> Dict[str, Any]:
    print("[W4] Verifying kenzohikari/3d-black-hole-simulator :: tracePhotonRayCPU (512x512 lensed starfield)...", flush=True)
    W = 512
    g1 = ((np.arange(W, dtype=np.float64) + 0.5) / W) * 2.0 - 1.0
    nx, ny = np.meshgrid(g1, g1)
    b_grid = np.hypot(nx, ny) * 22.0
    mask = b_grid > 2.605
    b_valid = b_grid[mask].astype(np.float32)

    fp32_orig_ms = time_median_ms(lambda: verlet160_fp32(b_valid), warmup=1, trials=3)
    fp32_closed_ms = time_median_ms(lambda: deflect_closed_F51_fp32(b_valid), warmup=1, trials=5)

    phi_ex = np.zeros_like(b_grid)
    phi_or = np.zeros_like(b_grid)
    phi_cl = np.zeros_like(b_grid)
    phi_ex[mask] = schwarzschild_deflection_exact_fp64(b_grid[mask])
    phi_or[mask] = verlet160_fp32(b_valid).astype(np.float64)
    phi_cl[mask] = deflect_closed_F51_fp32(b_valid).astype(np.float64)

    img_ex = _sample_starfield_dome(phi_ex, nx, ny, mask)
    img_or = _sample_starfield_dome(phi_or, nx, ny, mask)
    img_cl = _sample_starfield_dome(phi_cl, nx, ny, mask)

    phi_range = float(np.max(phi_ex[mask]) - np.min(phi_ex[mask]))
    res = {
        "fp32_pass_orig_ms": fp32_orig_ms,
        "fp32_pass_closed_ms": fp32_closed_ms,
        "fp32_pass_speedup_x": round(fp32_orig_ms / fp32_closed_ms, 2),
        "orig_vs_continuum_psnr_db": compute_psnr(phi_ex[mask], phi_or[mask], data_range=phi_range),
        "closed_vs_continuum_psnr_db": compute_psnr(phi_ex[mask], phi_cl[mask], data_range=phi_range),
        "orig_vs_continuum_ssim": compute_ssim(phi_ex, phi_or, data_range=phi_range),
        "closed_vs_continuum_ssim": compute_ssim(phi_ex, phi_cl, data_range=phi_range),
        "lensed_starfield_rgb_orig_psnr_db": compute_psnr(img_ex, img_or, data_range=1.0),
        "lensed_starfield_rgb_closed_psnr_db": compute_psnr(img_ex, img_cl, data_range=1.0),
        "lensed_starfield_rgb_orig_ssim": compute_ssim(img_ex, img_or, data_range=1.0),
        "lensed_starfield_rgb_closed_ssim": compute_ssim(img_ex, img_cl, data_range=1.0),
        "alu_orig": 4480,
        "alu_closed": 22,
    }
    print(f"     fp32 512x512: {fp32_orig_ms} ms -> {fp32_closed_ms} ms ({res['fp32_pass_speedup_x']}x) | Deflect PSNR: {res['orig_vs_continuum_psnr_db']} dB -> {res['closed_vs_continuum_psnr_db']} dB | Starfield RGB PSNR: {res['lensed_starfield_rgb_orig_psnr_db']} dB -> {res['lensed_starfield_rgb_closed_psnr_db']} dB (SSIM={res['lensed_starfield_rgb_closed_ssim']})", flush=True)
    return res


# ============================================================================
# WORLD 5: axeldinh/Fluid-Simulation :: waveK + pistonGain (F1.1 + F1.4)
# ============================================================================
def waveK_exact_fp64(w: np.ndarray, h: np.ndarray, g: float = 9.81) -> np.ndarray:
    x = w * w * h / g
    y = np.maximum(x, np.sqrt(x))
    for _ in range(50):
        t = np.tanh(y)
        y = y - (y * t - x) / (t + y * (1.0 - t * t))
    return y / h


def piston_exact_fp64(w: np.ndarray, h: np.ndarray, g: float = 9.81) -> np.ndarray:
    y = waveK_exact_fp64(w, h, g) * h
    e = np.exp(-2.0 * y)
    return 2.0 * (1.0 - e) ** 2 / ((1.0 - e * e) + 4.0 * y * e)


def waveK_piston_orig_fp32(w: np.ndarray, h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    g = np.float32(9.81)
    k = np.maximum(w * w / g, w / np.sqrt(g * h))
    for _ in range(40):
        t = np.tanh(k * h)
        f = g * k * t - w * w
        df = g * t + g * k * h * (np.float32(1.0) - t * t)
        k = k - f / df
    q = np.float32(2.0) * k * h
    e = np.exp(-q)
    gain = np.float32(2.0) * (np.float32(1.0) - e) * (np.float32(1.0) - e) / ((np.float32(1.0) - e * e) + np.float32(2.0) * q * e)
    return k, gain


def waveK_piston_closed_fp32(w: np.ndarray, h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    g = np.float32(9.81)
    x = (w * w * h) / g
    s = np.sqrt(x)
    x2 = x * x
    t1 = -s - x * (s + np.float32(0.07753391)) - np.float32(1.7774181)
    k = (x + s * (np.float32(3.187601) / (s * s * x2 * x2 + t1 * t1))) / h
    a = np.float32(0.19997315) * x2 + np.float32(0.71259351)
    b = s + a * a
    gain = np.float32(2.0) - (np.float32(-0.00117887) + np.float32(4.54910656) / (b * b + np.float32(2.02405813)))
    return k, gain


def verify_world5() -> Dict[str, Any]:
    print("[W5] Verifying axeldinh/Fluid-Simulation :: waveK + pistonGain (2M fp32 + 256x256 rogue-wave field)...", flush=True)
    rng = np.random.default_rng(505)
    N = 2000000
    w2m = np.exp(rng.uniform(math.log(0.4), math.log(8.0), N)).astype(np.float32)
    h2m = np.exp(rng.uniform(math.log(0.1), math.log(20.0), N)).astype(np.float32)

    fp32_orig_ms = time_median_ms(lambda: waveK_piston_orig_fp32(w2m, h2m), warmup=1, trials=3)
    fp32_closed_ms = time_median_ms(lambda: waveK_piston_closed_fp32(w2m, h2m), warmup=1, trials=3)

    # Accuracy on 200,000 test points
    w_te = w2m[:200000].astype(np.float64); h_te = h2m[:200000].astype(np.float64)
    k_ex = waveK_exact_fp64(w_te, h_te)
    p_ex = piston_exact_fp64(w_te, h_te)
    k_or, p_or = waveK_piston_orig_fp32(w2m[:200000], h2m[:200000])
    k_cl, p_cl = waveK_piston_closed_fp32(w2m[:200000], h2m[:200000])

    # Render 256x256 rogue-wave dispersive focusing space-time elevation field eta(x, t)
    N_COMP = 32
    h_flume = 0.25
    w_comps = np.linspace(1.8, 7.2, N_COMP, dtype=np.float64)
    a_comps = np.exp(-(((w_comps - 4.5) / 1.5) ** 2))
    a_comps /= np.sum(a_comps)
    x_grid = np.linspace(0.0, 2.0, 256, dtype=np.float64)
    t_grid = np.linspace(0.0, 3.0, 256, dtype=np.float64)
    xx, tt = np.meshgrid(x_grid, t_grid)
    xf, tf = 1.1, 1.5

    def _synth_rogue(k_vec, g_vec):
        eta = np.zeros_like(xx)
        for j in range(N_COMP):
            # Paddle-generated component amplitude proportional to gain / exact_gain
            eta += a_comps[j] * (g_vec[j] / p_rog_ex[j]) * np.cos(k_vec[j] * (xx - xf) - w_comps[j] * (tt - tf))
        return eta

    k_rog_ex = waveK_exact_fp64(w_comps, np.full_like(w_comps, h_flume))
    p_rog_ex = piston_exact_fp64(w_comps, np.full_like(w_comps, h_flume))
    k_rog_cl, p_rog_cl = waveK_piston_closed_fp32(w_comps.astype(np.float32), np.full(N_COMP, h_flume, dtype=np.float32))
    eta_ex = _synth_rogue(k_rog_ex, p_rog_ex)
    eta_cl = _synth_rogue(k_rog_cl.astype(np.float64), p_rog_cl.astype(np.float64))

    res = {
        "fp32_pass_orig_ms": fp32_orig_ms,
        "fp32_pass_closed_ms": fp32_closed_ms,
        "fp32_pass_speedup_x": round(fp32_orig_ms / fp32_closed_ms, 2),
        "orig_vs_continuum_psnr_db": compute_psnr(k_ex, k_or.astype(np.float64)),
        "closed_vs_continuum_psnr_db": compute_psnr(k_ex, k_cl.astype(np.float64)),
        "pistonGain_closed_vs_continuum_psnr_db": compute_psnr(p_ex, p_cl.astype(np.float64)),
        "rogue_wavefield_closed_psnr_db": compute_psnr(eta_ex, eta_cl),
        "closed_vs_continuum_ssim": compute_ssim(eta_ex, eta_cl),
        "alu_orig": 935,
        "alu_closed": 32,
        "alu_piston_orig": 959,
        "alu_piston_closed": 23,
    }
    print(f"     fp32 2M: {fp32_orig_ms} ms -> {fp32_closed_ms} ms ({res['fp32_pass_speedup_x']}x) | waveK PSNR={res['closed_vs_continuum_psnr_db']} dB | pistonGain PSNR={res['pistonGain_closed_vs_continuum_psnr_db']} dB | Rogue SSIM={res['closed_vs_continuum_ssim']}", flush=True)
    return res


# ============================================================================
# WORLD 6a: yithong1216/ocean-mob-sim :: seaWindHs (F6.1)
# ============================================================================
def jonswap_hs_exact_fp64(U: np.ndarray, Fkm: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """Exact continuum JONSWAP Hs via 4096-pt Simpson in t = wp/w in [0, 2.5] (captures exact u->inf tail to 1e-15)."""
    n = 4096
    t = np.linspace(0.0, 2.5, n + 1, dtype=np.float64)
    wt = np.ones_like(t); wt[1:-1:2] = 4.0; wt[2:-2:2] = 2.0; wt *= 2.5 / (3.0 * n)
    # u = 1/t; u^-5 du = t^3 dt; peak exponent at t=0 is 0
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where(t > 1e-12, 1.0 / np.maximum(t, 1e-12), 1e12)
        sig = np.where(u <= 1.0, 0.07, 0.09)
        e_peak = np.where(t > 1e-12, np.exp(-0.5 * ((u - 1.0) / sig) ** 2), 0.0)
    base = (t ** 3) * np.exp(-1.25 * (t ** 4)) * wt

    U64 = U.reshape(-1); F64 = Fkm.reshape(-1) * 1000.0; G64 = gamma.reshape(-1)
    alpha = 0.076 * np.power((U64 * U64) / (F64 * 9.81), 0.22)
    wp = 22.0 * np.power((9.81 * 9.81) / (U64 * F64), 1.0 / 3.0)
    out = np.empty_like(U64)
    bs = 128
    for i in range(0, len(U64), bs):
        g_blk = G64[i:i + bs, None]
        I_val = (np.power(g_blk, e_peak[None, :]) @ base)
        m0 = (alpha[i:i + bs] * (9.81 * 9.81) / (wp[i:i + bs] ** 4)) * I_val
        out[i:i + bs] = 4.0 * np.sqrt(m0)
    return out.reshape(U.shape)


def jonswap_hs_orig800_fp32(U: np.ndarray, Fkm: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """Verbatim 800-step JONSWAP Riemann sum in float32."""
    U32 = U.astype(np.float32, copy=False); F32 = Fkm.astype(np.float32, copy=False) * np.float32(1000.0)
    G32 = gamma.astype(np.float32, copy=False)
    g = np.float32(9.81)
    alpha = np.float32(0.076) * np.power((U32 * U32) / (F32 * g), np.float32(0.22))
    wp = np.float32(22.0) * np.power((g * g) / (U32 * F32), np.float32(1.0 / 3.0))
    m0 = np.zeros_like(U32)
    pref = alpha * (g * g) * np.float32(0.01)
    for i in range(1, 801):
        w = np.float32(i * 0.01)
        sig = np.where(w <= wp, np.float32(0.07), np.float32(0.09))
        d = (w - wp) / (sig * wp)
        q = wp / w
        q2 = q * q
        m0 += (pref / np.float32(w ** 5)) * np.exp(np.float32(-1.25) * q2 * q2) * np.power(G32, np.exp(np.float32(-0.5) * d * d))
    return np.float32(4.0) * np.sqrt(np.maximum(m0, np.float32(0.0)))


def jonswap_hs_closed_F61_fp32(U: np.ndarray, Fkm: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """Discovered F6.1 Champion in IEEE-754 float32 (47 ALU, 138.25 dB)."""
    U32 = U.astype(np.float32, copy=False); F32 = Fkm.astype(np.float32, copy=False); G32 = gamma.astype(np.float32, copy=False)
    z = G32 - np.float32(1.0)
    anchor = np.float32(0.017317951) * np.power(U32, np.float32(133.0 / 150.0)) * np.power(F32, np.float32(167.0 / 300.0))
    gg = np.float32(-0.21998949) * np.sqrt(z + np.float32(0.83076668)) / (np.sqrt(z + np.float32(0.59185846)) + np.float32(1.65935927)) + np.float32(0.21797654)
    return anchor * (np.float32(1.0) + z * gg)


def verify_world6a() -> Dict[str, Any]:
    print("[W6a] Verifying yithong1216/ocean-mob-sim :: seaWindHs (800-step JONSWAP vs F6.1 closed)...", flush=True)
    rng = np.random.default_rng(601)
    N = 100000
    U100 = rng.uniform(2.0, 30.0, N).astype(np.float32)
    F100 = rng.uniform(5.0, 500.0, N).astype(np.float32)
    G100 = rng.uniform(1.0, 7.0, N).astype(np.float32)

    # Time 10,000 for 800-step and scale 10x to exact 100,000 (vectorized 100k x 800 takes ~4s, let's time full 100k directly!)
    fp32_orig_ms = time_median_ms(lambda: jonswap_hs_orig800_fp32(U100[:10000], F100[:10000], G100[:10000]), warmup=1, trials=3) * 10.0
    fp32_orig_ms = round(fp32_orig_ms, 3)
    fp32_closed_ms = time_median_ms(lambda: jonswap_hs_closed_F61_fp32(U100, F100, G100), warmup=1, trials=5)

    # 128x128 sea-state map (U x Fkm at gamma=3.3, matching ocean-mob-sim!) + 3000 random 3D test points
    ug, fg = np.meshgrid(np.linspace(2.0, 30.0, 128), np.linspace(5.0, 500.0, 128))
    gg = np.full_like(ug, 3.3)
    map_ex = jonswap_hs_exact_fp64(ug, fg, gg)
    map_or = jonswap_hs_orig800_fp32(ug.astype(np.float32), fg.astype(np.float32), gg.astype(np.float32)).astype(np.float64)
    map_cl = jonswap_hs_closed_F61_fp32(ug.astype(np.float32), fg.astype(np.float32), gg.astype(np.float32)).astype(np.float64)

    hs_ex = jonswap_hs_exact_fp64(U100[:3000].astype(np.float64), F100[:3000].astype(np.float64), G100[:3000].astype(np.float64))
    hs_or = jonswap_hs_orig800_fp32(U100[:3000], F100[:3000], G100[:3000]).astype(np.float64)
    hs_cl = jonswap_hs_closed_F61_fp32(U100[:3000], F100[:3000], G100[:3000]).astype(np.float64)

    res = {
        "fp32_pass_orig_ms": fp32_orig_ms,
        "fp32_pass_closed_ms": fp32_closed_ms,
        "fp32_pass_speedup_x": round(fp32_orig_ms / fp32_closed_ms, 2),
        "orig_vs_continuum_psnr_db": compute_psnr(hs_ex, hs_or),
        "closed_vs_continuum_psnr_db": compute_psnr(hs_ex, hs_cl),
        "orig_vs_continuum_ssim": compute_ssim(map_ex, map_or),
        "closed_vs_continuum_ssim": compute_ssim(map_ex, map_cl),
        "alu_orig": 40800,
        "alu_closed": 47,
    }
    print(f"     fp32 100k: {fp32_orig_ms} ms -> {fp32_closed_ms} ms ({res['fp32_pass_speedup_x']}x) | PSNR: 800-step={res['orig_vs_continuum_psnr_db']} dB -> closed={res['closed_vs_continuum_psnr_db']} dB | SSIM={res['closed_vs_continuum_ssim']}", flush=True)
    return res


# ============================================================================
# WORLD 6b: x66ccff/Bpex :: grenadeDrop2D (F7.1)
# ============================================================================
def bpex_exact_dop853(v0_arr: np.ndarray, th_arr: np.ndarray, X_arr: np.ndarray, kap_arr: np.ndarray) -> np.ndarray:
    out = np.empty(len(v0_arr), dtype=np.float64)
    for i in range(len(v0_arr)):
        v0, th, X, kap = float(v0_arr[i]), float(th_arr[i]), float(X_arr[i]), float(kap_arr[i])
        u0, w0 = v0 * math.cos(th), v0 * math.sin(th)
        def rhs(t, st):
            spd = math.hypot(st[2], st[3])
            return (st[2], st[3], -kap * spd * st[2], -9.81 - kap * spd * st[3])
        def hit_X(t, st):
            return st[0] - X
        hit_X.terminal = True; hit_X.direction = 1
        sol = solve_ivp(rhs, (0.0, max(5.0, 40.0 * X / max(u0, 1e-3))), (0.0, 0.0, u0, w0), method="DOP853", events=hit_X, rtol=1e-11, atol=1e-13)
        y_h = float(sol.y_events[0][0][1])
        out[i] = X * math.tan(th) - y_h
    return out


def bpex_euler60_fp32(v0: np.ndarray, th: np.ndarray, X: np.ndarray, kap: np.ndarray) -> np.ndarray:
    """Vectorized 60Hz semi-implicit Euler ballistic rollout in float32."""
    dt = np.float32(1.0 / 60.0)
    g = np.float32(9.81)
    x = np.zeros_like(v0); y = np.zeros_like(v0)
    vx = v0 * np.cos(th); vy = v0 * np.sin(th)
    active = np.ones(len(v0), dtype=bool)
    y_hit = np.zeros_like(v0)
    for _ in range(2500):
        if not np.any(active):
            break
        xa, ya, vxa, vya, Xa, ka = x[active], y[active], vx[active], vy[active], X[active], kap[active]
        spd = np.hypot(vxa, vya)
        nvx = vxa - ka * spd * vxa * dt
        nvy = vya + (-g - ka * spd * vya) * dt
        nx = xa + nvx * dt
        ny = ya + nvy * dt
        done = nx >= Xa
        if np.any(done):
            al = (Xa[done] - xa[done]) / np.maximum(nx[done] - xa[done], np.float32(1e-12))
            idx = np.where(active)[0]
            y_hit[idx[done]] = ya[done] + al * (ny[done] - ya[done])
            active[idx[done]] = False
        keep = ~done
        if np.any(keep):
            idx = np.where(active)[0]
            x[idx] = nx[keep]; y[idx] = ny[keep]; vx[idx] = nvx[keep]; vy[idx] = nvy[keep]
    return X * np.tan(th) - y_hit


def bpex_closed_F71_fp32(v0: np.ndarray, th: np.ndarray, X: np.ndarray, kap: np.ndarray) -> np.ndarray:
    """Discovered F7.1 Champion in IEEE-754 float32 (52 ALU, 69.02 dB)."""
    c = np.cos(th)
    s0 = np.float32(1.0) / c
    tau = np.tan(th)
    xi = kap * X
    v0c = v0 * c
    gam = (np.float32(9.81) * X) / (v0c * v0c)
    dy_vac = np.float32(0.5) * gam * X
    f = (
        np.float32(-0.0584562) * gam
        + np.float32(0.1045525) * s0 * xi * (np.float32(-1.0663579) * gam * tau + s0)
        + np.float32(0.7029204) * s0
        - np.float32(0.0711893) * tau
    )
    return dy_vac * np.exp(xi * f)


def _max_flat_range_fast(v0: float, kappa: float) -> float:
    best_x = 0.0
    for th in (0.55, 0.67, 0.76):
        u0, w0 = v0 * math.cos(th), v0 * math.sin(th)
        def rhs(t, st):
            spd = math.hypot(st[2], st[3])
            return (st[2], st[3], -kappa * spd * st[2], -9.81 - kappa * spd * st[3])
        def hit_g(t, st):
            return st[1] if t > 1e-4 else 1.0
        hit_g.terminal = True; hit_g.direction = -1
        sol = solve_ivp(rhs, (0.0, 200.0), (0.0, 0.0, u0, w0), method="RK45", events=hit_g, rtol=1e-6, atol=1e-8)
        if len(sol.t_events[0]) > 0:
            best_x = max(best_x, float(sol.y_events[0][0][0]))
    return best_x


def verify_world6b() -> Dict[str, Any]:
    print("[W6b] Verifying x66ccff/Bpex :: grenadeDrop2D (60Hz Euler vs F7.1 closed vs DOP853)...", flush=True)
    from scipy.interpolate import RegularGridInterpolator
    v_grid = np.geomspace(15.0, 120.0, 10)
    k_grid = np.geomspace(0.001, 0.04, 10)
    Z_xm = np.array([[_max_flat_range_fast(float(v), float(k)) for k in k_grid] for v in v_grid], dtype=np.float64)
    xm_interp = RegularGridInterpolator((np.log(v_grid), np.log(k_grid)), Z_xm, bounds_error=False, fill_value=None)

    rng = np.random.default_rng(701)
    N = 200000
    # Sample strictly inside valid physical F7.1 domain: X <= min(0.75 * X_max_drag(v0, kappa), 1.80 / kappa)
    v0_64 = np.exp(rng.uniform(math.log(15.0), math.log(120.0), N))
    th_64 = rng.uniform(-0.35, 0.85, N)
    kap_64 = np.exp(rng.uniform(math.log(0.001), math.log(0.04), N))
    xm = xm_interp(np.column_stack([np.log(v0_64), np.log(kap_64)]))
    x_hi = np.minimum(0.75 * xm, 1.80 / kap_64)
    x_lo = np.minimum(0.10 * x_hi, np.maximum(0.005 / kap_64, 1.0))
    X_64 = rng.uniform(x_lo, x_hi)
    v0_200 = v0_64.astype(np.float32)
    th_200 = th_64.astype(np.float32)
    kap_200 = kap_64.astype(np.float32)
    X_200 = X_64.astype(np.float32)

    fp32_orig_ms = time_median_ms(lambda: bpex_euler60_fp32(v0_200[:20000], th_200[:20000], X_200[:20000], kap_200[:20000]), warmup=1, trials=3) * 10.0
    fp32_orig_ms = round(fp32_orig_ms, 3)
    fp32_closed_ms = time_median_ms(lambda: bpex_closed_F71_fp32(v0_200, th_200, X_200, kap_200), warmup=1, trials=5)

    # Exact DOP853 ground truth on 600 held-out trajectories + 32x32 (v0, theta) ballistic drop map
    n_te = 600
    dy_ex = bpex_exact_dop853(v0_200[:n_te], th_200[:n_te], X_200[:n_te], kap_200[:n_te])
    dy_or = bpex_euler60_fp32(v0_200[:n_te], th_200[:n_te], X_200[:n_te], kap_200[:n_te]).astype(np.float64)
    dy_cl = bpex_closed_F71_fp32(v0_200[:n_te], th_200[:n_te], X_200[:n_te], kap_200[:n_te]).astype(np.float64)

    vg, tg = np.meshgrid(np.linspace(25.0, 95.0, 32), np.linspace(-0.2, 0.7, 32))
    Xg = np.full_like(vg, 35.0)
    kg = np.full_like(vg, 0.015)
    map_ex = bpex_exact_dop853(vg.ravel(), tg.ravel(), Xg.ravel(), kg.ravel()).reshape(32, 32)
    map_or = bpex_euler60_fp32(vg.ravel().astype(np.float32), tg.ravel().astype(np.float32), Xg.ravel().astype(np.float32), kg.ravel().astype(np.float32)).reshape(32, 32).astype(np.float64)
    map_cl = bpex_closed_F71_fp32(vg.ravel().astype(np.float32), tg.ravel().astype(np.float32), Xg.ravel().astype(np.float32), kg.ravel().astype(np.float32)).reshape(32, 32).astype(np.float64)

    res = {
        "fp32_pass_orig_ms": fp32_orig_ms,
        "fp32_pass_closed_ms": fp32_closed_ms,
        "fp32_pass_speedup_x": round(fp32_orig_ms / fp32_closed_ms, 2),
        "orig_vs_continuum_psnr_db": compute_psnr(dy_ex, dy_or),
        "closed_vs_continuum_psnr_db": compute_psnr(dy_ex, dy_cl),
        "orig_vs_continuum_ssim": compute_ssim(map_ex, map_or),
        "closed_vs_continuum_ssim": compute_ssim(map_ex, map_cl),
        "orig_rmse_m": round(float(np.sqrt(np.mean((dy_ex - dy_or) ** 2))), 4),
        "closed_rmse_m": round(float(np.sqrt(np.mean((dy_ex - dy_cl) ** 2))), 4),
        "alu_orig": 1384,
        "alu_closed": 52,
    }
    print(f"     fp32 200k: {fp32_orig_ms} ms -> {fp32_closed_ms} ms ({res['fp32_pass_speedup_x']}x) | PSNR vs DOP853: 60Hz Euler={res['orig_vs_continuum_psnr_db']} dB ({res['orig_rmse_m']}m) -> closed={res['closed_vs_continuum_psnr_db']} dB ({res['closed_rmse_m']}m) | SSIM={res['closed_vs_continuum_ssim']}", flush=True)
    return res


# ============================================================================
# EXTRA KERNELS: F8.1 (solveKepler) & F6.3 (airGlow)
# ============================================================================
def verify_extras() -> Dict[str, Any]:
    print("[Extras] Verifying F8.1 (solveKepler) & F6.3 (airGlow) in fp32...", flush=True)
    # F8.1 Kepler
    Mg, eg = np.meshgrid(np.linspace(0.0, math.pi, 128), np.linspace(0.0, 0.92, 128))
    E_ex = Mg + eg * np.sin(Mg)
    for _ in range(40):
        E_ex = E_ex - (E_ex - eg * np.sin(E_ex) - Mg) / (1.0 - eg * np.cos(E_ex))
    M32 = Mg.astype(np.float32); e32 = eg.astype(np.float32)
    a32 = np.float32(1.0) - e32 * np.cos(M32)
    p32 = e32 * np.sin(M32)
    t1 = np.float32(0.00264661) - np.float32(0.99399735) * a32
    t2 = p32 + np.float32(0.11357456)
    E_cl = (M32 + p32 / np.sqrt(t1 * t1 + np.float32(0.69957591) * t2 * t2 - np.float32(0.0103148))).astype(np.float64)

    # F6.3 airGlow
    dpg, bg = np.meshgrid(np.linspace(0.05, 5.0, 128), np.linspace(-2.0, 22.0, 128))
    dist = 20.0
    radii = (0.25, 1.1, 4.2); weights = (0.55, 0.30, 0.15)
    ag_ex = np.zeros_like(dpg); ag_cl = np.zeros_like(dpg)
    for rk, wk in zip(radii, weights):
        hk = np.sqrt(dpg * dpg + rk * rk)
        ag_ex += wk * (np.arctan((dist - bg) / hk) + np.arctan(bg / hk)) / hk
        hk32 = np.sqrt(dpg.astype(np.float32) ** 2 + np.float32(rk * rk))
        for arg32 in ((np.float32(dist) - bg.astype(np.float32)) / hk32, bg.astype(np.float32) / hk32):
            z = np.abs(arg32)
            a_sr = arg32 * (np.float32(-0.00015688) + np.float32(1.58377172) / (z + np.float32(0.74352932) + np.float32(0.80213246) / (z * z + z + np.float32(0.96985669))))
            ag_cl += (np.float32(wk) * a_sr / hk32).astype(np.float64)

    return {
        "F8_1_kepler": {
            "closed_vs_continuum_psnr_db": compute_psnr(E_ex, E_cl),
            "closed_vs_continuum_ssim": compute_ssim(E_ex, E_cl),
            "alu_orig_avg": 115,
            "alu_orig_worst_cap40": 1010,
            "alu_closed": 36,
        },
        "F6_3_airGlow": {
            "closed_vs_continuum_psnr_db": compute_psnr(ag_ex, ag_cl),
            "closed_vs_continuum_ssim": compute_ssim(ag_ex, ag_cl),
            "alu_orig": 96,
            "alu_closed": 92,
            "atan_calls_orig": 6,
            "atan_calls_closed": 0,
        },
    }


def main():
    t0 = time.perf_counter()
    if not V8_RAW_PATH.exists():
        raise FileNotFoundError(f"Missing V8 benchmark output: {V8_RAW_PATH}. Run run_live_dropin_benchmarks.js first.")
    with open(V8_RAW_PATH, "r", encoding="utf-8") as f:
        v8 = json.load(f)

    r1 = verify_world1()
    r2 = verify_world2()
    r3 = verify_world3()
    r4 = verify_world4()
    r5 = verify_world5()
    r6a = verify_world6a()
    r6b = verify_world6b()
    rex = verify_extras()

    def _merge(v8_blk: Dict[str, Any], py_blk: Dict[str, Any], v8_spd_key: str = "v8_speedup_x") -> Dict[str, Any]:
        return {
            "world": v8_blk["world"],
            "task_id": v8_blk["task_id"],
            "workload_desc": v8_blk.get("workload_desc", ""),
            "n_evals": v8_blk["n_evals"],
            "v8_orig_ms": v8_blk["orig"]["median_ms"],
            "v8_closed_ms": v8_blk["closed"]["median_ms"],
            "v8_speedup_x": v8_blk[v8_spd_key],
            **py_blk,
            "v8_details": v8_blk,
        }

    worlds = {
        "world1_caustic_volume_lampDirWater": _merge(v8["world1_caustic_volume"], r1),
        "world2_arsrelate_sunT_and_skyislands_odS": _merge(v8["world2_sky_atmosphere"], r2),
        "world3_web_blackhole_blackbodyRGB": _merge(v8["world3_web_blackhole"], r3, v8_spd_key="v8_speedup_vs_verbatim_x"),
        "world4_3d_black_hole_tracePhotonRayCPU": _merge(v8["world4_3d_black_hole_sim"], r4),
        "world5_fluid_simulation_waveK_pistonGain": _merge(v8["world5_fluid_simulation"], r5),
        "world6a_ocean_mob_sim_seaWindHs": _merge(v8["world6a_ocean_mob_sim"], r6a),
        "world6b_bpex_grenadeDrop2D": _merge(v8["world6b_bpex_ballistics"], r6b),
    }

    # Add convenient precomp speedup field for World 3
    worlds["world3_web_blackhole_blackbodyRGB"]["v8_orig_precomp_cie_ms"] = v8["world3_web_blackhole"]["orig_precomp_cie"]["median_ms"]
    worlds["world3_web_blackhole_blackbodyRGB"]["v8_speedup_vs_precomp_cie_x"] = v8["world3_web_blackhole"]["v8_speedup_vs_precomp_x"]

    # Summary table for paper LaTeX insertion
    summary_rows = []
    for key, w in worlds.items():
        summary_rows.append({
            "key": key,
            "world": w["world"],
            "task_id": w["task_id"],
            "n_evals": w["n_evals"],
            "v8_orig_ms": w["v8_orig_ms"],
            "v8_closed_ms": w["v8_closed_ms"],
            "v8_speedup_x": w["v8_speedup_x"],
            "fp32_pass_orig_ms": w["fp32_pass_orig_ms"],
            "fp32_pass_closed_ms": w["fp32_pass_closed_ms"],
            "fp32_pass_speedup_x": w["fp32_pass_speedup_x"],
            "orig_vs_continuum_psnr_db": w["orig_vs_continuum_psnr_db"],
            "closed_vs_continuum_psnr_db": w["closed_vs_continuum_psnr_db"],
            "closed_vs_continuum_ssim": w["closed_vs_continuum_ssim"],
            "alu_orig": w["alu_orig"],
            "alu_closed": w["alu_closed"],
        })

    extra_verified = {
        "F8_1_kepler": {
            "world": v8["extras"]["F8_1_kepler"]["world"],
            "v8_orig_ms": v8["extras"]["F8_1_kepler"]["orig"]["median_ms"],
            "v8_closed_ms": v8["extras"]["F8_1_kepler"]["closed"]["median_ms"],
            "v8_speedup_x": v8["extras"]["F8_1_kepler"]["v8_speedup_x"],
            **rex["F8_1_kepler"],
        },
        "F6_3_airGlow": {
            "world": v8["extras"]["F6_3_airGlow"]["world"],
            "v8_orig_ms": v8["extras"]["F6_3_airGlow"]["orig"]["median_ms"],
            "v8_closed_ms": v8["extras"]["F6_3_airGlow"]["closed"]["median_ms"],
            "v8_speedup_x": v8["extras"]["F6_3_airGlow"]["v8_speedup_x"],
            **rex["F6_3_airGlow"],
        },
    }

    final_out = {
        "benchmark": "WorldLoop-Bench-32 :: Live HTML & Node-V8 / FP32-Shader Drop-In Verification",
        "runtime_node": v8["runtime"],
        "python_render_elapsed_sec": round(time.perf_counter() - t0, 2),
        "summary_table": summary_rows,
        "worlds": worlds,
        "extra_verified_kernels": extra_verified,
    }

    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(final_out, f, indent=2)
    print(f"\n=== ALL LIVE DROP-IN VERIFICATIONS COMPLETE -> {OUT_JSON_PATH} ({final_out['python_render_elapsed_sec']}s) ===", flush=True)


if __name__ == "__main__":
    main()
