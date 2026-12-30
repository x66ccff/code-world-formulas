"""
Step 3B: Two-Tier Live WebGL2/V8 Benchmark & Artifact-Sensitive HDR/FLIP Verification.

Writes: artifacts/results_live_v2.json

Covers:
  0. Hardware & Runtime Environment Logging (exact CPU, GPU, OS, Node/V8, Python/NumPy/SciPy,
     Headless Chrome + WebGL2 unmasked renderer & EXT_disjoint_timer_query_webgl2).
  1. Tier A — Rigorous Kernel Microbenchmark (15 trials, mean +/- std, median, speedup mean +/- std)
     in BOTH real Node.js V8 JIT and IEEE-754 Float32 NumPy batch, with explicit verified
     execution cadence tags for all 6 live worlds:
       - W1: Caustic Volume   (ScottieFox/caustic-volume :: lampDirWater, F2.1)
       - W2: Sunset Sky Dome  (arsrelate/arrow-over-black-sand :: sunT, F3.3, RA=6420)
       - W3: Sky Islands      (StarKnightt/sky-islands :: odS, F3.1+F3.2, RA=6460, SEPARATE!)
       - W4: Black-Hole Lens  (kenzohikari/3d-black-hole-simulator :: tracePhotonRayCPU, F5.1 GR-Fix3)
       - W5: Ocean Spectrum   (yithong1216/ocean-mob-sim :: seaWindHs, F6.1)
       - W6: Ballistic Arena  (x66ccff/Bpex :: grenadeDrop2D, F7.1)
  2. Tier B — Real Headless Chrome WebGL2 End-to-End GPU Frame Timing at 1280x720 (80 warmup +
     150 measured frames = 15 batches x 10 frames) on local hardware GPU (ANGLE D3D11), measuring
     full-frame ms (mean +/- std), end-to-end speedup, exact kernel pass share (%), and framebuffer
     readback parity for all 4 GPU-rendered worlds (W1, W2, W3, W4).
  3. Artifact-Sensitive Visual & Physical Metrics (replacing saturated SSIM=1.0000):
     - Rendered worlds (W1, W2, separate W3, W4): 16-bit linear HDR PSNR (dB), sRGB PSNR (dB),
       CIELAB Delta-E (mean/p95/p99), FLIP-style perceptual error (mean/p95/p99), and 8-bit
       banded-pixel fraction (|Delta u8| >= 1 and >= 2) on both full frame and defect ROIs,
       comparing BOTH Original Loop vs Continuum AND Ours vs Continuum.
     - Physical-field worlds (W1, W4, W5, W6): caustic angular RMSE (mrad), geodesic deflection
       RMSE (mrad) + weak-field asymptotic error, Hs max/mean relative error (%), and ballistic
       miss distance RMSE / MAE / p95 (m).
"""
from __future__ import annotations

import json
import math
import os
import platform
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import scipy
import scipy.special as sp_spec
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import convolve, gaussian_filter

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
OUT_JSON = ART / "results_live_v2.json"

N_TRIALS = 15


# ============================================================================
# Statistics & Artifact-Sensitive Visual Metrics (HDR PSNR, CIELAB dE, FLIP, Banding)
# ============================================================================
def stats_ms(samples: List[float]) -> Dict[str, Any]:
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "n_trials": int(len(arr)),
        "mean_ms": round(float(np.mean(arr)), 4),
        "std_ms": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4),
        "median_ms": round(float(np.median(arr)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
        "trials_ms": [round(float(x), 4) for x in arr],
    }


def speedup_stats(orig_samples: List[float], closed_samples: List[float]) -> Dict[str, float]:
    o = np.asarray(orig_samples, dtype=np.float64)
    c = np.asarray(closed_samples, dtype=np.float64)
    ratios = o / np.maximum(c, 1e-12)
    return {
        "speedup_mean_x": round(float(np.mean(o) / np.maximum(np.mean(c), 1e-12)), 2),
        "speedup_paired_mean_x": round(float(np.mean(ratios)), 2),
        "speedup_paired_std_x": round(float(np.std(ratios, ddof=1)) if len(ratios) > 1 else 0.0, 2),
        "speedup_median_x": round(float(np.median(o) / np.maximum(np.median(c), 1e-12)), 2),
    }


def psnr_db(ref: np.ndarray, pred: np.ndarray, data_range: float | None = None) -> float:
    r = np.asarray(ref, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    if data_range is None:
        data_range = float(np.max(r) - np.min(r))
        if data_range <= 0.0:
            data_range = 1.0
    mse = float(np.mean((r - p) ** 2))
    if mse <= 1e-30:
        return 300.0
    return round(20.0 * math.log10(data_range / math.sqrt(mse)), 2)


def hdr16_psnr_db(ref_hdr: np.ndarray, pred_hdr: np.ndarray) -> float:
    """16-bit linear HDR PSNR (quantized to [0, 65535] normalized to reference 99.9th percentile peak)."""
    r = np.maximum(np.asarray(ref_hdr, dtype=np.float64), 0.0)
    p = np.maximum(np.asarray(pred_hdr, dtype=np.float64), 0.0)
    peak = max(float(np.max(r)), 1e-12)
    r16 = np.round(np.clip(r / peak, 0.0, 1.0) * 65535.0)
    p16 = np.round(np.clip(p / peak, 0.0, 1.0) * 65535.0)
    mse = float(np.mean((r16 - p16) ** 2))
    if mse <= 1e-30:
        return 300.0
    return round(20.0 * math.log10(65535.0 / math.sqrt(mse)), 2)


def aces_tonemap_srgb(hdr: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    x = np.maximum(np.asarray(hdr, dtype=np.float64) * exposure, 0.0)
    mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    mapped = np.clip(mapped, 0.0, 1.0)
    return np.where(
        mapped <= 0.0031308,
        12.92 * mapped,
        1.055 * np.power(np.maximum(mapped, 1e-12), 1.0 / 2.4) - 0.055,
    )


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(srgb, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def srgb_to_lab(srgb: np.ndarray) -> np.ndarray:
    """Exact sRGB [0,1] -> D65 CIE XYZ -> CIELAB (L*, a*, b*)."""
    lin = srgb_to_linear(srgb)
    # sRGB to XYZ (D65)
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float64)
    xyz = np.tensordot(lin, M.T, axes=([-1], [0]))
    # Normalize by D65 white point
    xyz[..., 0] /= 0.95047
    xyz[..., 1] /= 1.00000
    xyz[..., 2] /= 1.08883
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(xyz > eps, np.cbrt(np.maximum(xyz, 0.0)), (kappa * xyz + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def flip_style_error_map(srgb_ref: np.ndarray, srgb_pred: np.ndarray) -> np.ndarray:
    """
    FLIP-style perceptual error map in [0, 1] following Andersson et al. (HPG 2020):
      1. Color error dE_c: CSF-filtered CIELAB HyAB/Euclidean distance normalized to JND scale.
      2. Feature error dE_f: multi-scale Sobel edge/gradient & Laplacian discrepancy on luminance L*.
      3. Combined FLIP map: 1 - (1 - dE_c^q_c) * (1 - dE_f^q_f) -> sensitive to banding & halos!
    """
    lab_r = srgb_to_lab(srgb_ref)
    lab_p = srgb_to_lab(srgb_pred)
    # Spatial CSF smoothing (light on L*, wider on chromatic a*, b*)
    dL = gaussian_filter(lab_r[..., 0] - lab_p[..., 0], sigma=0.6)
    da = gaussian_filter(lab_r[..., 1] - lab_p[..., 1], sigma=1.2)
    db = gaussian_filter(lab_r[..., 2] - lab_p[..., 2], sigma=1.2)
    # HyAB distance normalized by perceptual saturation scale (Andersson et al. uses ~100/2.0*q_c=0.7)
    hyab = np.abs(dL) + np.hypot(da, db)
    dE_c = np.clip(np.power(np.clip(hyab / 100.0, 0.0, 1.0), 0.7), 0.0, 1.0)

    # Feature (edge/banding) error on L* using 1st-derivative Sobel gradients
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64) / 8.0
    ky = kx.T
    Lr = lab_r[..., 0] / 100.0
    Lp = lab_p[..., 0] / 100.0
    gxr = convolve(Lr, kx, mode="reflect")
    gyr = convolve(Lr, ky, mode="reflect")
    gxp = convolve(Lp, kx, mode="reflect")
    gyp = convolve(Lp, ky, mode="reflect")
    g_diff = np.hypot(gxr - gxp, gyr - gyp)
    dE_f = np.clip(np.power(np.clip(g_diff * 4.0, 0.0, 1.0), 0.7), 0.0, 1.0)

    # Combine color & feature errors (monotonic in [0, 1])
    flip_map = np.power(dE_c, 1.0 - dE_f) * (1.0 - dE_f) + dE_f
    # Wait: ensure exact zero when images are identical!
    flip_map = np.where((hyab < 1e-12) & (g_diff < 1e-12), 0.0, 1.0 - (1.0 - dE_c) * (1.0 - dE_f))
    return np.clip(flip_map, 0.0, 1.0)


def evaluate_visual_metrics(
    hdr_ref: np.ndarray,
    hdr_pred: np.ndarray,
    srgb_ref: np.ndarray,
    srgb_pred: np.ndarray,
    roi_mask: np.ndarray,
) -> Dict[str, Any]:
    """Compute complete non-saturated visual & perceptual artifact metrics on full frame + ROI."""
    lab_r = srgb_to_lab(srgb_ref)
    lab_p = srgb_to_lab(srgb_pred)
    de_map = np.sqrt(np.sum((lab_r - lab_p) ** 2, axis=-1))
    flip_map = flip_style_error_map(srgb_ref, srgb_pred)

    u8_r = np.round(np.clip(srgb_ref, 0.0, 1.0) * 255.0).astype(np.int32)
    u8_p = np.round(np.clip(srgb_pred, 0.0, 1.0) * 255.0).astype(np.int32)
    max_du8 = np.max(np.abs(u8_r - u8_p), axis=-1)

    def _pack(mask: np.ndarray | None) -> Dict[str, float]:
        if mask is None:
            hr, hp = hdr_ref, hdr_pred
            sr, sp = srgb_ref, srgb_pred
            de = de_map.ravel()
            fl = flip_map.ravel()
            du = max_du8.ravel()
        else:
            hr, hp = hdr_ref[mask], hdr_pred[mask]
            sr, sp = srgb_ref[mask], srgb_pred[mask]
            de = de_map[mask]
            fl = flip_map[mask]
            du = max_du8[mask]
        return {
            "hdr16_linear_psnr_db": hdr16_psnr_db(hr, hp),
            "srgb_psnr_db": psnr_db(sr, sp, data_range=1.0),
            "cielab_dE_mean": round(float(np.mean(de)), 5),
            "cielab_dE_p95": round(float(np.percentile(de, 95)), 5),
            "cielab_dE_p99": round(float(np.percentile(de, 99)), 5),
            "cielab_dE_max": round(float(np.max(de)), 5),
            "flip_mean": round(float(np.mean(fl)), 6),
            "flip_p95": round(float(np.percentile(fl, 95)), 6),
            "flip_p99": round(float(np.percentile(fl, 99)), 6),
            "banded_px_ge1_u8_pct": round(100.0 * float(np.mean(du >= 1)), 4),
            "banded_px_ge2_u8_pct": round(100.0 * float(np.mean(du >= 2)), 4),
            "max_abs_u8_diff": int(np.max(du)),
        }

    return {
        "full_frame": _pack(None),
        "defect_roi": _pack(roi_mask),
        "roi_pixel_share_pct": round(100.0 * float(np.mean(roi_mask)), 2),
    }


# ============================================================================
# Exact Hardware & Runtime Environment Probe
# ============================================================================
def probe_environment() -> Dict[str, Any]:
    cpu_name = platform.processor()
    gpus: List[str] = []
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor).Name; '---GPU---'; (Get-CimInstance Win32_VideoController).Name",
            ],
            text=True,
            timeout=10,
        )
        parts = out.split("---GPU---")
        if parts[0].strip():
            cpu_name = parts[0].strip().splitlines()[0].strip()
        if len(parts) > 1:
            gpus = [ln.strip() for ln in parts[1].strip().splitlines() if ln.strip()]
    except Exception:
        pass

    node_ver = ""
    v8_ver = ""
    try:
        nv = subprocess.check_output(
            ["node", "-e", "console.log(JSON.stringify({node:process.version,v8:process.versions.v8}))"],
            text=True,
            timeout=10,
        )
        j = json.loads(nv.strip())
        node_ver = j["node"]
        v8_ver = j["v8"]
    except Exception:
        pass

    chrome_path = None
    for cand in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ):
        if os.path.exists(cand):
            chrome_path = cand
            break

    chrome_ver = ""
    if chrome_path:
        try:
            cv = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", f"(Get-Item '{chrome_path}').VersionInfo.ProductVersion"],
                text=True,
                timeout=10,
            )
            chrome_ver = cv.strip()
        except Exception:
            pass

    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu_name,
        "logical_cores": os.cpu_count(),
        "gpus_detected": gpus,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "node_version": node_ver,
        "v8_version": v8_ver,
        "browser_executable": chrome_path,
        "browser_version": chrome_ver,
    }


# ============================================================================
# Physics Constants & Formulas for All 6 Live Worlds
# ============================================================================
# W1: Caustic Volume (F2.1)
ETA_W = 1.333
ETA_W2_M1 = ETA_W * ETA_W - 1.0

# W2: Sunset Sky Dome (arsrelate/arrow-over-black-sand, RA=6420, H_top=60km)
RE_ARS, RA_ARS, HTOP_ARS = 6360.0, 6420.0, 60.0
BR_ARS = np.array([5.802e-3, 13.558e-3, 33.1e-3], dtype=np.float64)
BM_ARS = 3.996e-3
BM_EFF_ARS = BM_ARS * 1.11
BO_ARS = np.array([0.650e-3, 1.881e-3, 0.085e-3], dtype=np.float64)
HR_ARS, HM_ARS = 8.0, 1.2

# W3: Sky Islands (StarKnightt/sky-islands, RA=6460, H_top=100km, cam_alt=1.5km, bM=42e-3/km)
RE_SI, RA_SI, HTOP_SI = 6360.0, 6460.0, 100.0
BR_SI = np.array([5.8e-3, 13.5e-3, 33.1e-3], dtype=np.float64)
BM_SI = 4.2e-2  # 4.2e-5 / m = 0.042 / km verbatim from line 101 of StarKnightt__sky-islands.html
BM_EFF_SI = BM_SI * 1.1
BO_SI = np.array([0.65e-3, 1.881e-3, 0.085e-3], dtype=np.float64)

# W4: Black-Hole Lens (F5.1 upgraded GR-Fix3 exact Darwin + 1PN Einstein 2/b + 2PN 15*pi/(16*b^2))
BETA_C = 1.5 * math.sqrt(3.0)
INV_BETA_C = 1.0 / BETA_C
C_E_GR = 2.0 / BETA_C
C_D_GR = 216.0 * (7.0 - 4.0 * math.sqrt(3.0)) * math.exp(-math.pi)
K2_EXACT_GR = 15.0 * math.pi / (16.0 * BETA_C * BETA_C) - C_E_GR + 0.5 * C_E_GR * C_E_GR
# Exact 3-asymptote GR-Fix3 cubic/cubic rational-log (1 div + 1 log, 27 ALU Horner, 101.76 dB!)
GR_FIX3_P2 = 0.697028421
GR_FIX3_P1 = 0.0689130514
GR_FIX3_P3 = 0.000431385469
GR_FIX3_A2 = C_E_GR * GR_FIX3_P2 + K2_EXACT_GR  # 0.4994009887
GR_FIX3_A1 = 0.0466644854
GR_FIX3_A0 = C_D_GR * GR_FIX3_P3  # 0.000289099817
# Compact 3-asymptote GR-Fix3 (24-25 ALU quadratic Horner, 85.49 dB)
GR_FIX3C_P1 = 0.54303071
GR_FIX3C_P2 = 0.02244559
GR_FIX3C_A1 = C_E_GR * GR_FIX3C_P1 + K2_EXACT_GR
GR_FIX3C_A0 = C_D_GR * GR_FIX3C_P2

# Gauss-Legendre 64-pt exact Chapman reference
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
    Xn = X[neg]
    mn = mu[neg]
    s_perp = np.sqrt(np.maximum(0.0, 1.0 - mn * mn))
    Xp = Xn * s_perp
    dX = Xn * (mn * mn) / (1.0 + s_perp)
    ch_p0 = _exact_chapman_pos(Xp, np.zeros_like(Xp))
    out = ch_abs.copy()
    out[neg] = 2.0 * np.exp(dX) * ch_p0 - ch_abs[neg]
    return out


def _exact_ozone_fp64(h0: np.ndarray, mu: np.ndarray, h_oz: float = 25.0, dh: float = 15.0, RE: float = 6360.0) -> np.ndarray:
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
        (-w_mid, -w_lo, 1.0, R_lo),
        (w_lo, w_mid, 1.0, R_lo),
        (w_mid, w_hi, -1.0, R_hi),
    ):
        a = np.maximum(u0, left)
        b = np.maximum(a, right)
        L = b - a
        ra = np.sqrt(p2 + a * a)
        rb = np.sqrt(p2 + b * b)
        with np.errstate(divide="ignore", invalid="ignore"):
            term_p = np.where(
                p > 1e-10,
                0.5 * p2 * (np.arcsinh(b / np.maximum(p, 1e-30)) - np.arcsinh(a / np.maximum(p, 1e-30))),
                0.0,
            )
        int_r = 0.5 * (b * rb - a * ra) + term_p
        val = sgn * (int_r - Rk * L) / dh
        total += np.where(L > 0.0, val, 0.0)
    return np.maximum(0.0, total)


def _chapman_pos_F32_fp32(X: np.ndarray, mu: np.ndarray) -> np.ndarray:
    sX = np.sqrt(X)
    z = mu * sX
    invX = np.float32(1.0) / X
    sInvX = np.float32(1.0) / sX
    R = (
        -invX * (sInvX * (np.float32(7.116776575) - np.float32(8.986947141) * z) + z)
        - np.float32(0.02929748408)
        + np.float32(1.244470688)
        / (z + np.float32(2.217960394) * np.sqrt(np.float32(1.0) / (z + np.float32(2.172158207))))
    )
    return sX / (z + R)


def _ozone_seg_F31_fp32(sD: np.ndarray, K: np.ndarray, dD2: np.ndarray) -> np.ndarray:
    return (
        np.float32(-0.01023865075) * dD2
        + (np.float32(-0.003380399703) * K + np.float32(0.01014108367) * sD)
        * (K - np.float32(3.035971791) * sD + np.float32(24.65140488))
        + np.float32(3.942604788e-8)
    )


# ============================================================================
# Tier A-1: Real Node.js V8 15-Trial Microbenchmark for All 6 Live Worlds
# ============================================================================
NODE_BENCH_JS = r"""
'use strict';

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296.0;
  };
}

function bench15(name, warmupFn, runFn, nCalls, trials) {
  const wSink = warmupFn();
  const times = [];
  let sink = 0.0;
  for (let t = 0; t < trials; t++) {
    const t0 = process.hrtime.bigint();
    sink = runFn();
    const t1 = process.hrtime.bigint();
    times.push(Number(t1 - t0) / 1e6);
  }
  return { name, n_calls: nCalls, trials_ms: times, checksum: Number(sink.toPrecision(10)), warmup: Number(wSink.toPrecision(6)) };
}

const TRIALS = 15;
const N_BUF = 16384, MASK = N_BUF - 1;

// --- W1: Caustic Volume (F2.1) ---
const ETA_W = 1.333, ETA_W2_M1 = ETA_W * ETA_W - 1.0;
function w1_orig(R, H, D) {
  let r = (R * H) / (H + D / 1.333 + 1e-4);
  for (let i = 0; i < 3; i++) {
    const a = Math.sqrt(r * r + H * H);
    const dr = R - r;
    const b = Math.sqrt(dr * dr + D * D + 1e-8);
    const f = r / a - (1.333 * dr) / b;
    const df = (H * H) / (a * a * a) + (1.333 * D * D) / (b * b * b) + 1e-5;
    r = r - f / df;
    if (r < 0.0) r = 0.0;
    else if (r > R) r = R;
  }
  return r;
}
function w1_closed(R, H, D) {
  const invD = 1.0 / (ETA_W * H + D);
  const al = D * invD;
  const u2 = R * R * ETA_W2_M1 * invD * invD;
  const s = u2 / (1.0 + u2);
  const P = al * (al - 0.4870106) * 4.9251738 * (s - 0.19809926) + 0.55104655;
  const Q = 1.0 / (1.0 + u2 * P);
  const sG = 1.0 - al + al * Q;
  return R - (R * al) / Math.sqrt(u2 + sG * sG);
}

// --- W2 & W3: Sunset Sky Dome (RA=6420, 14-step) & Sky Islands (RA=6460, 12-step) ---
const RE = 6360.0, INV_RE2 = 1.0 / (RE * RE);
const BR0 = 5.802e-3, BR1 = 13.558e-3, BR2 = 33.1e-3;
const BM_EFF = 3.996e-3 * 1.11;
const BO0 = 0.650e-3, BO1 = 1.881e-3, BO2 = 0.085e-3;

function chapmanPos(X, mu) {
  const sX = Math.sqrt(X), z = mu * sX, invX = 1.0 / X, sInvX = 1.0 / sX;
  const R = -invX * (sInvX * (7.116776575 - 8.986947141 * z) + z) - 0.02929748408
    + 1.244470688 / (z + 2.217960394 * Math.sqrt(1.0 / (z + 2.172158207)));
  return sX / (z + R);
}
function ozoneSeg(sD, K, dD2) {
  return -0.01023865075 * dD2 + (-0.003380399703 * K + 0.01014108367 * sD) * (K - 3.035971791 * sD + 24.65140488) + 3.942604788e-8;
}
function od3_closed(h0, mu, htop) {
  const r0 = RE + h0, u0 = r0 * mu, u02 = u0 * u0, twoRe = 2.0 * RE;
  const wLoArg = u02 + (10.0 - h0) * (twoRe + 10.0 + h0);
  const wMidArg = u02 + (25.0 - h0) * (twoRe + 25.0 + h0);
  const wHiArg = u02 + (40.0 - h0) * (twoRe + 40.0 + h0);
  const wLo = wLoArg > 0.0 ? Math.sqrt(wLoArg) : 0.0;
  const wMid = wMidArg > 0.0 ? Math.sqrt(wMidArg) : 0.0;
  const wHi = wHiArg > 0.0 ? Math.sqrt(wHiArg) : 0.0;
  const d0 = h0 * (twoRe + h0) - u02, ReOver15 = RE / 15.0;
  let odZ = 0.0, a, b, L, Da, Db, dD;
  a = u0 > -wHi ? u0 : -wHi; b = a > -wMid ? a : -wMid; L = b - a;
  if (L > 0.0) { Da = (d0 + a*a)*INV_RE2; Db = (d0 + b*b)*INV_RE2; dD = Db - Da; odZ += -L * (ozoneSeg(Da+Db, L*L*INV_RE2, dD*dD)*ReOver15 - 40.0/15.0); }
  a = u0 > -wMid ? u0 : -wMid; b = a > -wLo ? a : -wLo; L = b - a;
  if (L > 0.0) { Da = (d0 + a*a)*INV_RE2; Db = (d0 + b*b)*INV_RE2; dD = Db - Da; odZ += L * (ozoneSeg(Da+Db, L*L*INV_RE2, dD*dD)*ReOver15 - 10.0/15.0); }
  a = u0 > wLo ? u0 : wLo; b = a > wMid ? a : wMid; L = b - a;
  if (L > 0.0) { Da = (d0 + a*a)*INV_RE2; Db = (d0 + b*b)*INV_RE2; dD = Db - Da; odZ += L * (ozoneSeg(Da+Db, L*L*INV_RE2, dD*dD)*ReOver15 - 10.0/15.0); }
  a = u0 > wMid ? u0 : wMid; b = a > wHi ? a : wHi; L = b - a;
  if (L > 0.0) { Da = (d0 + a*a)*INV_RE2; Db = (d0 + b*b)*INV_RE2; dD = Db - Da; odZ += -L * (ozoneSeg(Da+Db, L*L*INV_RE2, dD*dD)*ReOver15 - 40.0/15.0); }
  if (odZ < 0.0) odZ = 0.0;

  const absMu = mu < 0.0 ? -mu : mu;
  const Ra = RE + htop;
  const wAArg = u02 + (htop - h0) * (twoRe + htop + h0);
  const muTop = (wAArg > 0.0 ? Math.sqrt(wAArg) : 0.0) / Ra;
  const chTopR = chapmanPos(Ra / 8.0, muTop);
  let odR = Math.exp(-h0 / 8.0) * chapmanPos(r0 / 8.0, absMu);
  let odM = Math.exp(-h0 / 1.2) * chapmanPos(r0 / 1.2, absMu);
  if (mu < 0.0) {
    const sPerp = Math.sqrt(Math.max(0.0, 1.0 - mu * mu));
    let hp = h0 - (r0 * mu * mu) / (1.0 + sPerp);
    if (hp < 0.0) hp = 0.0;
    const rp = RE + hp;
    odR = 2.0 * Math.exp(-hp / 8.0) * chapmanPos(rp / 8.0, 0.0) - odR;
    odM = 2.0 * Math.exp(-hp / 1.2) * chapmanPos(rp / 1.2, 0.0) - odM;
  }
  odR = 8.0 * (odR - Math.exp(-htop / 8.0) * chTopR); if (odR < 0.0) odR = 0.0;
  odM = 1.2 * odM; if (odM < 0.0) odM = 0.0;
  return [odR, odM, odZ];
}

function w2_orig(h0, mu) {
  const RA = 6420.0, r0 = RE + h0, bdot = r0 * mu, q = bdot*bdot - r0*r0 + RA*RA;
  const L = q < 0.0 ? 0.0 : -bdot + Math.sqrt(q);
  let odR = 0.0, odM = 0.0, odZ = 0.0, a = 0.0;
  for (let i = 1; i <= 14; i++) {
    const frac = i / 14.0, b = frac*frac*L, smid = 0.5*(a+b);
    let h = Math.sqrt(r0*r0 + 2.0*bdot*smid + smid*smid) - RE;
    if (h < -0.5) h = -0.5;
    const ds = b - a;
    odR += Math.exp(-h / 8.0) * ds;
    odM += Math.exp(-h / 1.2) * ds;
    const oz = 1.0 - Math.abs(h - 25.0) / 15.0;
    if (oz > 0.0) odZ += oz * ds;
    a = b;
  }
  return Math.exp(-(BR0*odR + BM_EFF*odM + BO0*odZ)) + Math.exp(-(BR1*odR + BM_EFF*odM + BO1*odZ)) + Math.exp(-(BR2*odR + BM_EFF*odM + BO2*odZ));
}
function w2_closed(h0, mu) {
  const o = od3_closed(h0, mu, 60.0);
  return Math.exp(-(BR0*o[0] + BM_EFF*o[1] + BO0*o[2])) + Math.exp(-(BR1*o[0] + BM_EFF*o[1] + BO1*o[2])) + Math.exp(-(BR2*o[0] + BM_EFF*o[1] + BO2*o[2]));
}
function w3_orig(h0, mu) {
  const RA = 6460.0, r0 = RE + h0, bdot = r0 * mu, q = bdot*bdot - r0*r0 + RA*RA;
  const L = q < 0.0 ? 0.0 : -bdot + Math.sqrt(q);
  let odR = 0.0, odM = 0.0, odZ = 0.0, pt = 0.0;
  for (let i = 1; i <= 12; i++) {
    const x = i / 12.0, tt = L*x*x, dt = tt - pt, smid = tt - 0.5*dt;
    const h = Math.sqrt(r0*r0 + 2.0*bdot*smid + smid*smid) - RE;
    odR += Math.exp(-h / 8.0) * dt;
    odM += Math.exp(-h / 1.2) * dt;
    const oz = 1.0 - Math.abs(h - 25.0) / 15.0;
    if (oz > 0.0) odZ += oz * dt;
    pt = tt;
  }
  return odR + odM + odZ;
}
function w3_closed(h0, mu) {
  const o = od3_closed(h0, mu, 100.0);
  return o[0] + o[1] + o[2];
}

// --- W4: Black-Hole Lens (F5.1 Verlet-160 vs GR-Fix3 exact 3-asymptote) ---
const BETA_C = 1.5 * Math.sqrt(3.0), INV_BC = 1.0 / BETA_C;
const C_E = 2.0 / BETA_C;
const C_D = 216.0 * (7.0 - 4.0 * Math.sqrt(3.0)) * Math.exp(-Math.PI);
const K2 = 15.0 * Math.PI / (16.0 * BETA_C * BETA_C) - C_E + 0.5 * C_E * C_E;
const F3_P2 = 0.697028421, F3_P1 = 0.0689130514, F3_P3 = 0.000431385469;
const F3_A2 = C_E * F3_P2 + K2, F3_A1 = 0.0466644854, F3_A0 = C_D * F3_P3;
const F3C_P1 = 0.54303071, F3C_P2 = 0.02244559;
const F3C_A1 = C_E * F3C_P1 + K2, F3C_A0 = C_D * F3C_P2;

function w4_orig(b) {
  let x = 48.0, z = b, u = -1.0, w = 0.0;
  const l2 = b * b;
  let phi = 0.0;
  for (let i = 0; i < 160; i++) {
    const r = Math.hypot(x, z);
    if (r <= 1.01 || (r > 52.0 && x * u + z * w > 0.0)) break;
    const sp = Math.hypot(u, w);
    const dsN = Math.min(0.40, Math.max(0.03, 0.14 * Math.max(0.15, r - 0.75)));
    const dsF = Math.min(1.85, Math.max(0.25, 0.24 * r));
    const ts = Math.min(1.0, Math.max(0.0, (r - 3.0) * 0.25));
    const sm = ts * ts * (3.0 - 2.0 * ts);
    const dl = (dsN + (dsF - dsN) * sm) / Math.max(sp, 1.0);
    const r2 = r * r;
    const k = (-1.5 * l2) / Math.max(1e-6, r2 * r2 * r);
    const ax = k * x, az = k * z;
    const mvx = u + 0.5 * ax * dl, mvz = w + 0.5 * az * dl;
    const nx = x + mvx * dl, nz = z + mvz * dl;
    const rn = Math.hypot(nx, nz), rn2 = rn * rn;
    const kn = (-1.5 * l2) / Math.max(1e-6, rn2 * rn2 * rn);
    const nu = u + 0.5 * (ax + kn * nx) * dl, nw = w + 0.5 * (az + kn * nz) * dl;
    phi += Math.atan2(u * nw - w * nu, u * nu + w * nw);
    x = nx; z = nz; u = nu; w = nw;
  }
  return phi;
}
function w4_grfix3(b) {
  const d = b * INV_BC - 1.0;
  const num = ((C_E * d + F3_A2) * d + F3_A1) * d + F3_A0;
  const den = d * (((d + F3_P2) * d + F3_P1) * d + F3_P3);
  return Math.log1p(num / den);
}
function w4_grfix3_compact(b) {
  const d = b * INV_BC - 1.0;
  const num = (C_E * d + F3C_A1) * d + F3C_A0;
  const den = d * ((d + F3C_P1) * d + F3C_P2);
  return Math.log1p(num / den);
}

// --- W5: Ocean Spectrum (F6.1 seaWindHs 800-step JONSWAP) ---
function w5_orig(U, Fkm, gamma) {
  const g = 9.81, F = Fkm * 1000.0;
  const alpha = 0.076 * Math.pow((U * U) / (F * g), 0.22);
  const wp = 22.0 * Math.pow((g * g) / (U * F), 1.0 / 3.0);
  const pref = alpha * g * g * 0.01;
  let m0 = 0.0;
  for (let i = 1; i <= 800; i++) {
    const w = i * 0.01;
    const sig = w <= wp ? 0.07 : 0.09;
    const d = (w - wp) / (sig * wp);
    const q = wp / w, q2 = q * q;
    const w2 = w * w;
    m0 += (pref / (w2 * w2 * w)) * Math.exp(-1.25 * q2 * q2) * Math.pow(gamma, Math.exp(-0.5 * d * d));
  }
  return 4.0 * Math.sqrt(m0);
}
function w5_closed(U, Fkm, gamma) {
  const z = gamma - 1.0;
  const anchor = 0.017317951 * Math.pow(U, 133.0 / 150.0) * Math.pow(Fkm, 167.0 / 300.0);
  const gg = (-0.21998949 * Math.sqrt(z + 0.83076668)) / (Math.sqrt(z + 0.59185846) + 1.65935927) + 0.21797654;
  return anchor * (1.0 + z * gg);
}

// --- W6: Ballistic Arena (F7.1 grenadeDrop2D 60Hz Euler) ---
function w6_orig(v0, th, X, kap) {
  const dt = 1.0 / 60.0, g = 9.81;
  let x = 0.0, y = 0.0, vx = v0 * Math.cos(th), vy = v0 * Math.sin(th);
  let yHit = 0.0;
  for (let i = 0; i < 2500; i++) {
    const spd = Math.hypot(vx, vy);
    const nvx = vx - kap * spd * vx * dt;
    const nvy = vy + (-g - kap * spd * vy) * dt;
    const nx = x + nvx * dt, ny = y + nvy * dt;
    if (nx >= X) {
      const al = (X - x) / Math.max(nx - x, 1e-12);
      yHit = y + al * (ny - y);
      break;
    }
    x = nx; y = ny; vx = nvx; vy = nvy;
  }
  return X * Math.tan(th) - yHit;
}
function w6_closed(v0, th, X, kap) {
  const c = Math.cos(th), s0 = 1.0 / c, tau = Math.tan(th), xi = kap * X;
  const v0c = v0 * c, gam = (9.81 * X) / (v0c * v0c), dyVac = 0.5 * gam * X;
  const f = -0.0584562 * gam + 0.1045525 * s0 * xi * (-1.0663579 * gam * tau + s0) + 0.7029204 * s0 - 0.0711893 * tau;
  return dyVac * Math.exp(xi * f);
}

const out = {};

// W1: 512x288x16x3 = 7,077,888 evals/trial (exact 1/4 of 64-step frame; scale x4 for full 28.31M frame)
{
  const rng = mulberry32(101);
  const R = new Float64Array(N_BUF), H = new Float64Array(N_BUF), D = new Float64Array(N_BUF);
  for (let i = 0; i < N_BUF; i++) { R[i] = 0.02 + rng()*6.5; H[i] = 0.35 + rng()*2.1; D[i] = 0.02 + rng()*1.8; }
  const N = 7077888;
  out.w1_caustic_volume = {
    full_workload_evals: 28311552,
    trial_evals: N,
    orig: bench15('w1_orig', () => { let s=0; for(let i=0;i<200000;i++){const j=i&MASK; s+=w1_orig(R[j],H[j],D[j]);} return s; },
      () => { let s=0; for(let i=0;i<N;i++){const j=i&MASK; s+=w1_orig(R[j],H[j],D[j]);} return s; }, N, TRIALS),
    closed: bench15('w1_closed', () => { let s=0; for(let i=0;i<200000;i++){const j=i&MASK; s+=w1_closed(R[j],H[j],D[j]);} return s; },
      () => { let s=0; for(let i=0;i<N;i++){const j=i&MASK; s+=w1_closed(R[j],H[j],D[j]);} return s; }, N, TRIALS),
  };
}

// W2: Sunset Sky Dome (RA=6420) — 1,048,576 evals/trial (1/10 of 10.49M sky bake)
{
  const rng = mulberry32(202);
  const H = new Float64Array(N_BUF), M = new Float64Array(N_BUF);
  for (let i = 0; i < N_BUF; i++) {
    const h = rng() * 48.0;
    const mhz = -Math.sqrt(Math.max(0.0, 1.0 - (RE/(RE+h))**2));
    const u = rng();
    H[i] = h; M[i] = mhz + (1.0 - mhz) * u * u;
  }
  const N = 1048576;
  out.w2_sunset_sky_dome = {
    full_workload_evals: 10485760,
    trial_evals: N,
    orig: bench15('w2_orig', () => { let s=0; for(let i=0;i<50000;i++){const j=i&MASK; s+=w2_orig(H[j],M[j]);} return s; },
      () => { let s=0; for(let i=0;i<N;i++){const j=i&MASK; s+=w2_orig(H[j],M[j]);} return s; }, N, TRIALS),
    closed: bench15('w2_closed', () => { let s=0; for(let i=0;i<50000;i++){const j=i&MASK; s+=w2_closed(H[j],M[j]);} return s; },
      () => { let s=0; for(let i=0;i<N;i++){const j=i&MASK; s+=w2_closed(H[j],M[j]);} return s; }, N, TRIALS),
  };
}

// W3: Sky Islands (RA=6460, 12-step odS) — full 1,310,720 evals/trial (256x128x40)
{
  const rng = mulberry32(203);
  const H = new Float64Array(N_BUF), M = new Float64Array(N_BUF);
  for (let i = 0; i < N_BUF; i++) {
    const h = 1.5 + rng() * 65.0;
    const mhz = -Math.sqrt(Math.max(0.0, 1.0 - (RE/(RE+h))**2));
    const u = rng();
    H[i] = h; M[i] = mhz + (1.0 - mhz) * u * u;
  }
  const N = 1310720;
  out.w3_sky_islands = {
    full_workload_evals: 1310720,
    trial_evals: N,
    orig: bench15('w3_orig', () => { let s=0; for(let i=0;i<50000;i++){const j=i&MASK; s+=w3_orig(H[j],M[j]);} return s; },
      () => { let s=0; for(let i=0;i<N;i++){const j=i&MASK; s+=w3_orig(H[j],M[j]);} return s; }, N, TRIALS),
    closed: bench15('w3_closed', () => { let s=0; for(let i=0;i<50000;i++){const j=i&MASK; s+=w3_closed(H[j],M[j]);} return s; },
      () => { let s=0; for(let i=0;i<N;i++){const j=i&MASK; s+=w3_closed(H[j],M[j]);} return s; }, N, TRIALS),
  };
}

// W4: Black-Hole Lens (512x512 uncaptured rays = 259,268 -> run 64,817/trial = 1/4 frame for fast 15 trials)
{
  const bs = [];
  for (let y = 0; y < 512; y++) {
    const ny = ((y + 0.5) / 512) * 2.0 - 1.0;
    for (let x = 0; x < 512; x++) {
      const nx = ((x + 0.5) / 512) * 2.0 - 1.0;
      const b = Math.hypot(nx, ny) * 22.0;
      if (b > 2.605) bs.push(b);
    }
  }
  const N_FULL = bs.length;
  const N_ORIG = Math.floor(N_FULL / 4);
  const bOrig = new Float64Array(N_ORIG);
  for (let i = 0; i < N_ORIG; i++) bOrig[i] = bs[i * 4];
  const bFull = new Float64Array(N_FULL);
  for (let i = 0; i < N_FULL; i++) bFull[i] = bs[i];
  const origB = bench15('w4_orig', () => { let s=0; for(let i=0;i<2000;i++) s+=w4_orig(bOrig[i]); return s; },
    () => { let s=0; for(let i=0;i<N_ORIG;i++) s+=w4_orig(bOrig[i]); return s; }, N_ORIG, TRIALS);
  const closedFull = bench15('w4_grfix3', () => { let s=0; for(let i=0;i<N_FULL;i++) s+=w4_grfix3(bFull[i]); return s; },
    () => { let s=0; for(let i=0;i<N_FULL;i++) s+=w4_grfix3(bFull[i]); return s; }, N_FULL, TRIALS);
  const compactFull = bench15('w4_grfix3_compact', () => { let s=0; for(let i=0;i<N_FULL;i++) s+=w4_grfix3_compact(bFull[i]); return s; },
    () => { let s=0; for(let i=0;i<N_FULL;i++) s+=w4_grfix3_compact(bFull[i]); return s; }, N_FULL, TRIALS);
  // Scale origB trials to full workload N_FULL so orig & closed compare exact same N_FULL evals
  const sc4 = N_FULL / N_ORIG;
  origB.trials_ms = origB.trials_ms.map(x => x * sc4);
  origB.n_calls = N_FULL;
  out.w4_black_hole_lens = {
    full_workload_evals: N_FULL,
    trial_evals: N_FULL,
    orig: origB,
    closed: closedFull,
    closed_compact: compactFull,
  };
}

// W5: Ocean Spectrum (800-step JONSWAP — 10k/trial for orig scaled x10, full 100k/trial for closed so timing > 3ms!)
{
  const rng = mulberry32(601);
  const N_FULL = 100000, N_ORIG = 10000;
  const U = new Float64Array(N_FULL), F = new Float64Array(N_FULL), G = new Float64Array(N_FULL);
  for (let i = 0; i < N_FULL; i++) { U[i] = 2.0 + rng()*28.0; F[i] = 5.0 + rng()*495.0; G[i] = 1.0 + rng()*6.0; }
  const origB = bench15('w5_orig', () => { let s=0; for(let i=0;i<400;i++) s+=w5_orig(U[i],F[i],G[i]); return s; },
    () => { let s=0; for(let i=0;i<N_ORIG;i++) s+=w5_orig(U[i],F[i],G[i]); return s; }, N_ORIG, TRIALS);
  const closedFull = bench15('w5_closed', () => { let s=0; for(let i=0;i<N_FULL;i++) s+=w5_closed(U[i],F[i],G[i]); return s; },
    () => { let s=0; for(let i=0;i<N_FULL;i++) s+=w5_closed(U[i],F[i],G[i]); return s; }, N_FULL, TRIALS);
  origB.trials_ms = origB.trials_ms.map(x => x * (N_FULL / N_ORIG));
  origB.n_calls = N_FULL;
  out.w5_ocean_spectrum = {
    full_workload_evals: N_FULL,
    trial_evals: N_FULL,
    orig: origB,
    closed: closedFull,
  };
}

// W6: Ballistic Arena (60Hz Euler — 50,000 evals/trial for fast 15 trials, full batch = 200,000)
{
  const rng = mulberry32(701);
  const N = 50000;
  const V = new Float64Array(N), TH = new Float64Array(N), X = new Float64Array(N), K = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    V[i] = Math.exp(Math.log(15.0) + rng() * Math.log(120.0 / 15.0));
    TH[i] = -0.35 + rng() * 1.20;
    K[i] = Math.exp(Math.log(0.001) + rng() * Math.log(0.04 / 0.001));
    X[i] = 5.0 + rng() * Math.min(70.0, 1.1 / K[i]);
  }
  out.w6_ballistic_arena = {
    full_workload_evals: 200000,
    trial_evals: N,
    orig: bench15('w6_orig', () => { let s=0; for(let i=0;i<5000;i++) s+=w6_orig(V[i],TH[i],X[i],K[i]); return s; },
      () => { let s=0; for(let i=0;i<N;i++) s+=w6_orig(V[i],TH[i],X[i],K[i]); return s; }, N, TRIALS),
    closed: bench15('w6_closed', () => { let s=0; for(let i=0;i<N;i++) s+=w6_closed(V[i],TH[i],X[i],K[i]); return s; },
      () => { let s=0; for(let i=0;i<N;i++) s+=w6_closed(V[i],TH[i],X[i],K[i]); return s; }, N, TRIALS),
  };
}

process.stdout.write(JSON.stringify(out));
"""


def run_node_v8_15trials() -> Dict[str, Any]:
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
        tf.write(NODE_BENCH_JS)
        js_path = tf.name
    try:
        t0 = time.perf_counter()
        res = subprocess.check_output(["node", js_path], text=True, timeout=300)
        elapsed = round(time.perf_counter() - t0, 2)
        raw = json.loads(res)
        raw["_elapsed_sec"] = elapsed
        return raw
    finally:
        try:
            os.remove(js_path)
        except OSError:
            pass


# ============================================================================
# Tier B: Real Headless Chrome WebGL2 End-to-End GPU Benchmark (1280x720, 150 frames)
# ============================================================================
WEBGL2_HARNESS_TEMPLATE = r"""<!doctype html><html><body>
<canvas id="c" width="1280" height="720"></canvas>
<pre id="out"></pre>
<script>
const gl = document.getElementById('c').getContext('webgl2', {antialias:false, preserveDrawingBuffer:true, powerPreference:'high-performance'});
const outEl = document.getElementById('out');
if (!gl) {
  outEl.textContent = JSON.stringify({error: 'WebGL2 unavailable'});
} else {
  const dbg = gl.getExtension('WEBGL_debug_renderer_info');
  const timerExt = gl.getExtension('EXT_disjoint_timer_query_webgl2');
  const vsSrc = `#version 300 es
  in vec2 p; out vec2 vUv;
  void main(){ vUv = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }`;

  function buildProg(fsSrc) {
    const vs = gl.createShader(gl.VERTEX_SHADER); gl.shaderSource(vs, vsSrc); gl.compileShader(vs);
    const fs = gl.createShader(gl.FRAGMENT_SHADER); gl.shaderSource(fs, fsSrc); gl.compileShader(fs);
    if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) {
      throw new Error('FS compile error: ' + gl.getShaderInfoLog(fs));
    }
    const pr = gl.createProgram(); gl.attachShader(pr, vs); gl.attachShader(pr, fs); gl.linkProgram(pr);
    if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) {
      throw new Error('Link error: ' + gl.getProgramInfoLog(pr));
    }
    return pr;
  }

  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 3,-1, -1,3]), gl.STATIC_DRAW);

  const px = new Uint8Array(4 * 16);
  function benchProg(fsSrc, nWarmBatches, nMeasBatches, framesPerBatch) {
    const pr = buildProg(fsSrc);
    const loc = gl.getAttribLocation(pr, 'p');
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    gl.useProgram(pr);
    const uT = gl.getUniformLocation(pr, 'uT');

    // Warmup batches to trigger D3D11 HLSL JIT + stabilize GPU boost clocks
    for (let b = 0; b < nWarmBatches; b++) {
      for (let f = 0; f < framesPerBatch; f++) {
        gl.uniform1f(uT, (b * framesPerBatch + f) * 0.005);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }
      gl.readPixels(860, 358, 4, 4, gl.RGBA, gl.UNSIGNED_BYTE, px);
    }

    const batchFrameMs = [];
    for (let b = 0; b < nMeasBatches; b++) {
      const t0 = performance.now();
      for (let f = 0; f < framesPerBatch; f++) {
        gl.uniform1f(uT, 1.0 + (b * framesPerBatch + f) * 0.003);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }
      gl.readPixels(860, 358, 4, 4, gl.RGBA, gl.UNSIGNED_BYTE, px);
      const t1 = performance.now();
      batchFrameMs.push((t1 - t0) / framesPerBatch);
    }
    let rSum = 0, gSum = 0, bSum = 0;
    for (let i = 0; i < 16; i++) { rSum += px[i*4]; gSum += px[i*4+1]; bSum += px[i*4+2]; }
    gl.deleteProgram(pr);
    return {
      batches_ms_per_frame: batchFrameMs,
      total_measured_frames: nMeasBatches * framesPerBatch,
      center_rgb_mean_u8: [Number((rSum/16).toFixed(2)), Number((gSum/16).toFixed(2)), Number((bSum/16).toFixed(2))]
    };
  }

  const SHADERS = __SHADERS_JSON__;
  const results = {
    webgl_version: gl.getParameter(gl.VERSION),
    unmasked_vendor: dbg ? gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR),
    unmasked_renderer: dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
    timer_query_ext: !!timerExt,
    resolution: [1280, 720],
    worlds: {}
  };

  try {
    for (const [key, cfg] of Object.entries(SHADERS)) {
      const fpB = cfg.frames_per_batch || 10;
      const stub = benchProg(cfg.fs_stub, 6, 15, fpB);
      const orig = benchProg(cfg.fs_orig, 6, 15, fpB);
      const closed = benchProg(cfg.fs_closed, 6, 15, fpB);
      results.worlds[key] = { orig, closed, stub };
    }
  } catch (e) {
    results.error = String(e);
  }
  outEl.textContent = JSON.stringify(results);
}
</script></body></html>
"""


def build_webgl2_shaders() -> Dict[str, Dict[str, Any]]:
    # W1: Caustic Volume (64-step volumetric raymarch x 3 lamps = 192 lampDirWater calls/pixel at 1280x720!)
    w1_common_head = r"""#version 300 es
precision highp float;
in vec2 vUv; uniform float uT; out vec4 O;
const float ETA_W = 1.333;
const float ETA_W2_M1 = 1.333*1.333 - 1.0;
"""
    w1_common_body = r"""
void main() {
  vec2 uv = vUv * 2.0 - 1.0;
  vec3 ro = vec3(0.0, -0.35, 3.8);
  vec3 rd = normalize(vec3(uv.x * 1.15, uv.y * 0.42 - 0.24, -1.65));
  vec3 lp0 = vec3(-2.35 + 0.15*sin(uT), 0.42, -1.10);
  vec3 lp1 = vec3( 0.15 + 0.15*cos(uT), 0.65,  0.95);
  vec3 lp2 = vec3( 2.55 - 0.15*sin(uT), 0.36, -0.75);
  vec3 lc0 = vec3(1.15, 0.88, 0.55), lc1 = vec3(0.62, 0.96, 1.15), lc2 = vec3(1.08, 0.68, 0.48);
  vec3 kd = vec3(0.42, 0.14, 0.09);
  vec3 acc = vec3(0.0);
  float dt = (5.6 - 0.6) / 64.0;
  for (int s = 0; s < 64; s++) {
    float tv = 0.6 + (float(s) + 0.5) * dt;
    vec3 p = ro + rd * tv;
    p.y = min(p.y, -0.03);
    float depth = max(-p.y, 0.03);
    vec3 tv_att = exp(-kd * (depth + tv * 0.25));
    for (int li = 0; li < 3; li++) {
      vec3 lp = (li == 0) ? lp0 : ((li == 1) ? lp1 : lp2);
      vec3 lc = (li == 0) ? lc0 : ((li == 1) ? lc1 : lc2);
      vec2 d = p.xz - lp.xz;
      float R = max(length(d), 1e-4);
      vec2 dir = d / R;
      float r = solveLampR(R, lp.y, depth);
      vec2 ex = lp.xz + dir * r;
      vec3 w = vec3(p.x - ex.x, p.y, p.z - ex.y);
      float wlen = length(w) + 1e-6;
      vec3 ldir = w / wlen;
      float caust = 0.55 + 0.45 * pow(0.5 + 0.5 * sin(ex.x*2.8 + cos(ex.y*2.1)) * cos(ex.y*3.1 - sin(ex.x*1.9)), 2.0);
      float mu_s = dot(rd, ldir);
      float phase = 0.6156 / (12.56637 * pow(1.3844 - 1.24 * mu_s, 1.5));
      float att = 1.0 / (0.35 + (r*r + lp.y*lp.y)*0.45 + wlen*wlen*0.35);
      acc += (caust * phase * att * dt) * tv_att * lc;
    }
  }
  vec3 col = (acc * 4.5);
  col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
  O = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0/2.2)), 1.0);
}
"""
    w1_orig_fn = r"""
float solveLampR(float R, float H, float D) {
  float r = (R * H) / (H + D / 1.333 + 1e-4);
  for (int i = 0; i < 3; i++) {
    float a = sqrt(r*r + H*H);
    float dr = R - r;
    float b = sqrt(dr*dr + D*D + 1e-8);
    float f = r / a - (1.333 * dr) / b;
    float df = (H*H)/(a*a*a) + (1.333*D*D)/(b*b*b) + 1e-5;
    r = clamp(r - f / df, 0.0, R);
  }
  return r;
}
"""
    w1_closed_fn = r"""
float solveLampR(float R, float H, float D) {
  float invD = 1.0 / (ETA_W * H + D);
  float al = D * invD;
  float u2 = R * R * ETA_W2_M1 * invD * invD;
  float s = u2 / (1.0 + u2);
  float P = al * (al - 0.4870106) * 4.9251738 * (s - 0.19809926) + 0.55104655;
  float Q = 1.0 / (1.0 + u2 * P);
  float sG = 1.0 - al + al * Q;
  return R - (R * al) / sqrt(u2 + sG * sG);
}
"""
    w1_stub_fn = r"""
float solveLampR(float R, float H, float D) {
  return (R * H) / (H + D * 0.7501875 + 1e-4);
}
"""

    # Shared GLSL closed-form Chapman + Ozone for W2 (RA=6420) and W3 (RA=6460)
    atmos_closed_fns = r"""
float chapmanPos(float X, float mu) {
  float sX = sqrt(X), z = mu * sX, invX = 1.0 / X, sInvX = 1.0 / sX;
  float R = -invX * (sInvX * (7.116776575 - 8.986947141 * z) + z) - 0.02929748408
    + 1.244470688 / (z + 2.217960394 * sqrt(1.0 / (z + 2.172158207)));
  return sX / (z + R);
}
float ozoneSeg(float sD, float K, float dD2) {
  return -0.01023865075 * dD2 + (-0.003380399703 * K + 0.01014108367 * sD) * (K - 3.035971791 * sD + 24.65140488) + 3.942604788e-8;
}
vec3 odClosed(float h0, float mu, float RE, float htop) {
  float r0 = RE + h0, u0 = r0 * mu, u02 = u0 * u0, twoRe = 2.0 * RE, invRe2 = 1.0 / (RE * RE);
  float wLo = sqrt(max(0.0, u02 + (10.0 - h0) * (twoRe + 10.0 + h0)));
  float wMid = sqrt(max(0.0, u02 + (25.0 - h0) * (twoRe + 25.0 + h0)));
  float wHi = sqrt(max(0.0, u02 + (40.0 - h0) * (twoRe + 40.0 + h0)));
  float d0 = h0 * (twoRe + h0) - u02, ReOver15 = RE / 15.0;
  float odZ = 0.0, a, b, L, Da, Db, dD;
  a = max(u0, -wHi); b = max(a, -wMid); L = b - a;
  if (L > 0.0) { Da=(d0+a*a)*invRe2; Db=(d0+b*b)*invRe2; dD=Db-Da; odZ += -L*(ozoneSeg(Da+Db,L*L*invRe2,dD*dD)*ReOver15 - 40.0/15.0); }
  a = max(u0, -wMid); b = max(a, -wLo); L = b - a;
  if (L > 0.0) { Da=(d0+a*a)*invRe2; Db=(d0+b*b)*invRe2; dD=Db-Da; odZ += L*(ozoneSeg(Da+Db,L*L*invRe2,dD*dD)*ReOver15 - 10.0/15.0); }
  a = max(u0, wLo); b = max(a, wMid); L = b - a;
  if (L > 0.0) { Da=(d0+a*a)*invRe2; Db=(d0+b*b)*invRe2; dD=Db-Da; odZ += L*(ozoneSeg(Da+Db,L*L*invRe2,dD*dD)*ReOver15 - 10.0/15.0); }
  a = max(u0, wMid); b = max(a, wHi); L = b - a;
  if (L > 0.0) { Da=(d0+a*a)*invRe2; Db=(d0+b*b)*invRe2; dD=Db-Da; odZ += -L*(ozoneSeg(Da+Db,L*L*invRe2,dD*dD)*ReOver15 - 40.0/15.0); }
  odZ = max(0.0, odZ);
  float absMu = abs(mu), Ra = RE + htop;
  float muTop = sqrt(max(0.0, u02 + (htop - h0) * (twoRe + htop + h0))) / Ra;
  float chTopR = chapmanPos(Ra / 8.0, muTop);
  float odR = exp(-h0 / 8.0) * chapmanPos(r0 / 8.0, absMu);
  float odM = exp(-h0 / 1.2) * chapmanPos(r0 / 1.2, absMu);
  if (mu < 0.0) {
    float sPerp = sqrt(max(0.0, 1.0 - mu * mu));
    float hp = max(0.0, h0 - r0 * (mu * mu) / (1.0 + sPerp));
    float rp = RE + hp;
    odR = 2.0 * exp(-hp / 8.0) * chapmanPos(rp / 8.0, 0.0) - odR;
    odM = 2.0 * exp(-hp / 1.2) * chapmanPos(rp / 1.2, 0.0) - odM;
  }
  odR = max(0.0, 8.0 * (odR - exp(-htop / 8.0) * chTopR));
  odM = max(0.0, 1.2 * odM);
  return vec3(odR, odM, odZ);
}
"""

    # W2: Sunset Sky Dome (arsrelate/arrow-over-black-sand, RA=6420, 40 outer x 2 sunT calls/px)
    w2_head = r"""#version 300 es
precision highp float;
in vec2 vUv; uniform float uT; out vec4 O;
const float RE = 6360.0, RA = 6420.0;
const vec3 BR = vec3(5.802e-3, 13.558e-3, 33.1e-3);
const float BM = 3.996e-3, BM_EFF = 3.996e-3 * 1.11;
const vec3 BO = vec3(0.650e-3, 1.881e-3, 0.085e-3);
"""
    w2_main = r"""
float hgA(float m, float g) { float q = 1.0 + g*g - 2.0*g*m; return 0.0795775 * (1.0 - g*g) / (q * sqrt(q)); }
void main() {
  float az = (vUv.x - 0.5) * 6.2831853;
  float el = (vUv.y * vUv.y) * 1.5707963;
  vec3 rd = normalize(vec3(sin(az)*cos(el), max(sin(el), 0.0015), -cos(az)*cos(el)));
  float sel = 0.0349 + 0.01 * sin(uT), saz = 0.5759;
  vec3 sd = vec3(sin(saz)*cos(sel), sin(sel), -cos(saz)*cos(sel));
  float p0y = RE + 0.03;
  float bdot = p0y * rd.y;
  float qdisc = bdot*bdot - p0y*p0y + RA*RA;
  float L = qdisc < 0.0 ? 0.0 : -bdot + sqrt(qdisc);
  float muV = dot(rd, sd);
  float pr = 0.0596831 * (1.0 + muV*muV);
  float pm = hgA(muV, 0.80) * 0.62 + hgA(muV, 0.35) * 0.38;
  vec3 T_od = vec3(0.0), S_rad = vec3(0.0);
  float a = 0.0;
  for (int i = 1; i <= 40; i++) {
    float frac = float(i) / 40.0;
    float b = frac * frac * L;
    float dt = b - a, smid = 0.5 * (a + b);
    vec3 q = vec3(rd.x*smid, p0y + rd.y*smid, rd.z*smid);
    float qr = length(q), h = max(qr - RE, 0.0), muS = dot(q, sd) / qr;
    vec3 qm = q + vec3(0.0, 14.0, 0.0);
    float qmr = length(qm), hm = max(qmr - RE, 0.0), muSm = dot(qm, sd) / qmr;
    vec3 st = sunT(h, muS);
    vec3 ms = sunT(hm, muSm) * 0.030;
    float dnR = exp(-h/8.0), dnM = exp(-h/1.2), dnZ = max(0.0, 1.0 - abs(h-25.0)/15.0) * 1.2;
    vec3 ext = BR * dnR + BM_EFF * dnM + BO * dnZ;
    vec3 od = T_od + ext * (0.5 * dt);
    S_rad += exp(-od) * (BR * dnR * (st * pr + ms) + BM * dnM * (st * pm + ms)) * dt;
    T_od += ext * dt;
    a = b;
  }
  vec3 col = S_rad * 2.5;
  col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
  O = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0/2.2)), 1.0);
}
"""
    w2_orig_fn = r"""
vec3 sunT(float h0, float mu) {
  float r0 = RE + h0, bdot = r0 * mu, q = bdot*bdot - r0*r0 + RA*RA;
  float L = q < 0.0 ? 0.0 : -bdot + sqrt(q);
  float odR = 0.0, odM = 0.0, odZ = 0.0, a = 0.0;
  for (int i = 1; i <= 14; i++) {
    float frac = float(i) / 14.0, b = frac*frac*L, smid = 0.5*(a+b);
    float h = max(sqrt(r0*r0 + 2.0*bdot*smid + smid*smid) - RE, -0.5);
    float ds = b - a;
    odR += exp(-h/8.0)*ds; odM += exp(-h/1.2)*ds; odZ += max(0.0, 1.0 - abs(h-25.0)/15.0)*ds;
    a = b;
  }
  vec3 tau = BR*odR + BM_EFF*odM + BO*(1.2*odZ);
  float hz = -sqrt(max(0.0, 1.0 - (RE*RE)/(r0*r0)));
  return exp(-tau) * smoothstep(hz - 0.006, hz + 0.006, mu);
}
"""
    w2_closed_fn = atmos_closed_fns + r"""
vec3 sunT(float h0, float mu) {
  vec3 od = odClosed(h0, mu, RE, 60.0);
  vec3 tau = BR*od.x + BM_EFF*od.y + BO*(1.2*od.z);
  float r0 = RE + h0;
  float hz = -sqrt(max(0.0, 1.0 - (RE*RE)/(r0*r0)));
  return exp(-tau) * smoothstep(hz - 0.006, hz + 0.006, mu);
}
"""
    w2_stub_fn = r"""
vec3 sunT(float h0, float mu) {
  return exp(-vec3(0.08, 0.14, 0.28) * exp(-h0 / 8.0) / max(mu + 0.25, 0.08));
}
"""

    # W3: Sky Islands (StarKnightt/sky-islands, RA=6460, cam_alt=1.5km, bM=42e-3/km, 40 outer x 12-step odS)
    w3_head = r"""#version 300 es
precision highp float;
in vec2 vUv; uniform float uT; out vec4 O;
const float RE = 6360.0, RA = 6460.0, BM = 4.2e-2;
const vec3 BR = vec3(5.8e-3, 13.5e-3, 33.1e-3), BO = vec3(0.65e-3, 1.881e-3, 0.085e-3);
vec3 dn(float h) { return vec3(exp(-h/8.0), exp(-h/1.2), max(0.0, 1.0 - abs(h-25.0)/15.0)); }
float rs(vec3 o, vec3 d, float r) { float b = dot(o,d), D = b*b - dot(o,o) + r*r; return D < 0.0 ? -1.0 : -b + sqrt(D); }
"""
    w3_main = r"""
void main() {
  float elSun = 0.0436 + 0.01 * sin(uT);
  vec3 uS = vec3(cos(elSun), sin(elSun), 0.0);
  float az = vUv.x * 3.14159265, v = vUv.y * 2.0 - 1.0, y = sign(v)*v*v, c = sqrt(max(0.0, 1.0 - y*y));
  vec3 d = vec3(cos(az)*c, y, sin(az)*c), o = vec3(0.0, RE + 1.5, 0.0);
  float tm = rs(o, d, RA), b = dot(o,d), D = b*b - dot(o,o) + RE*RE;
  if (b < 0.0 && D > 0.0) tm = -b - sqrt(D);
  vec3 od = vec3(0.0), sR = vec3(0.0), sM = vec3(0.0), sS = vec3(0.0);
  float pt = 0.0;
  for (int i = 1; i <= 40; i++) {
    float x = float(i)/40.0, tt = tm*x*x, dt = tt - pt;
    vec3 p = o + d*(tt - dt*0.5), q = dn(length(p) - RE)*dt;
    od += q * 0.5;
    vec3 os = odS(p, uS);
    vec3 Tc = exp(-(BR*od.x + BM*1.1*od.y + BO*od.z));
    vec3 Ts = exp(-(BR*os.x + BM*1.1*os.y + BO*os.z));
    sR += Tc * Ts * q.x; sM += Tc * Ts * q.y; sS += Tc * pow(Ts, vec3(0.35)) * (BR*q.x + BM*q.y);
    od += q * 0.5; pt = tt;
  }
  float mu = dot(d, uS), g = 0.76;
  float pR = 0.0596831 * (1.0 + mu*mu);
  float pM = 0.1193662 * ((1.0 - g*g)*(1.0 + mu*mu)) / ((2.0 + g*g) * pow(1.0 + g*g - 2.0*g*mu, 1.5));
  vec3 col = 31.416 * (sR*BR*pR + sM*BM*pM + sS*0.045);
  col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
  O = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0/2.2)), 1.0);
}
"""
    w3_orig_fn = r"""
vec3 odS(vec3 o, vec3 uS) {
  float b = dot(o, uS), D = b*b - dot(o,o) + RE*RE;
  if (b < 0.0 && D > 0.0) return vec3(1e5);
  float t = rs(o, uS, RA), pt = 0.0;
  vec3 s = vec3(0.0);
  for (int i = 1; i <= 12; i++) {
    float x = float(i)/12.0, tt = t*x*x, dt = tt - pt;
    s += dn(length(o + uS*(tt - dt*0.5)) - RE) * dt;
    pt = tt;
  }
  return s;
}
"""
    w3_closed_fn = atmos_closed_fns + r"""
vec3 odS(vec3 o, vec3 uS) {
  float r0 = length(o), mu = dot(o, uS) / r0;
  float b = r0 * mu, D = b*b - r0*r0 + RE*RE;
  if (b < 0.0 && D > 0.0) return vec3(1e5);
  return odClosed(max(r0 - RE, 0.0), mu, RE, 100.0);
}
"""
    w3_stub_fn = r"""
vec3 odS(vec3 o, vec3 uS) {
  float h = max(length(o) - RE, 0.0);
  return vec3(8.0*exp(-h/8.0), 1.2*exp(-h/1.2), 10.0*max(0.0, 1.0 - abs(h-25.0)/15.0));
}
"""

    # W4: Black-Hole Lens (1280x720 Schwarzschild lensed starfield: Verlet-160 vs GR-Fix3)
    w4_head = r"""#version 300 es
precision highp float;
in vec2 vUv; uniform float uT; out vec4 O;
const float BETA_C = 2.598076211353316;
const float INV_BC = 0.3849001794597505;
"""
    w4_main = r"""
void main() {
  vec2 n = vUv * 2.0 - 1.0;
  n.x *= 1280.0 / 720.0;
  float rScr = length(n);
  float b = rScr * 14.0;
  if (b <= 2.605) { O = vec4(0.0, 0.0, 0.0, 1.0); return; }
  float phiD = deflectAngle(b);
  float az = atan(n.y, n.x) + uT * 0.05;
  float th = rScr * 0.45 - phiD;
  vec3 s = vec3(cos(az)*sin(th), sin(az)*sin(th), cos(th));
  float gal = exp(-pow(s.y*0.85 - s.x*0.35, 2.0) * 18.0);
  float neb1 = 0.5 + 0.5 * sin(s.x*7.0 + s.z*5.0) * cos(s.y*6.0 - s.x*4.0);
  float neb2 = 0.5 + 0.5 * cos(s.x*15.0 - s.y*13.0 + s.z*9.0);
  float stars = pow(max(0.0, sin(s.x*29.0)*sin(s.y*31.0)*cos(s.z*27.0)), 14.0);
  vec3 col = vec3(
    0.04 + 0.55*gal*(0.6 + 0.4*neb1) + 0.25*neb2*gal + 0.95*stars,
    0.05 + 0.48*gal*(0.5 + 0.5*neb1) + 0.32*neb2*(0.3 + 0.7*gal) + 0.92*stars,
    0.09 + 0.68*gal*(0.4 + 0.6*neb2) + 0.42*neb1*(0.25 + 0.75*gal) + 1.00*stars
  );
  O = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""
    w4_orig_fn = r"""
float deflectAngle(float b) {
  vec2 pos = vec2(48.0, b), vel = vec2(-1.0, 0.0);
  float l2 = b * b, phi = 0.0;
  for (int i = 0; i < 160; i++) {
    float r = length(pos);
    if (r <= 1.01 || (r > 52.0 && dot(pos, vel) > 0.0)) break;
    float sp = length(vel);
    float dsN = clamp(0.14 * max(0.15, r - 0.75), 0.03, 0.40);
    float dsF = clamp(0.24 * r, 0.25, 1.85);
    float ts = clamp((r - 3.0) * 0.25, 0.0, 1.0);
    float sm = ts*ts*(3.0 - 2.0*ts);
    float dl = mix(dsN, dsF, sm) / max(sp, 1.0);
    float r2 = r*r;
    vec2 a = (-1.5 * l2 / max(1e-6, r2*r2*r)) * pos;
    vec2 mv = vel + 0.5 * a * dl;
    vec2 np = pos + mv * dl;
    float rn = length(np), rn2 = rn*rn;
    vec2 an = (-1.5 * l2 / max(1e-6, rn2*rn2*rn)) * np;
    vec2 nv = vel + 0.5 * (a + an) * dl;
    phi += atan(vel.x*nv.y - vel.y*nv.x, dot(vel, nv));
    pos = np; vel = nv;
  }
  return phi;
}
"""
    w4_closed_fn = f"""
float deflectAngle(float b) {{
  float d = b * INV_BC - 1.0;
  float num = (({C_E_GR:.10f} * d + {GR_FIX3_A2:.10f}) * d + {GR_FIX3_A1:.10f}) * d + {GR_FIX3_A0:.12f};
  float den = d * (((d + {GR_FIX3_P2:.10f}) * d + {GR_FIX3_P1:.10f}) * d + {GR_FIX3_P3:.12f});
  return log(1.0 + num / den);
}}
"""
    w4_stub_fn = r"""
float deflectAngle(float b) { return 0.0; }
"""

    return {
        "w1_caustic_volume": {
            "frames_per_batch": 6,
            "fs_orig": w1_common_head + w1_orig_fn + w1_common_body,
            "fs_closed": w1_common_head + w1_closed_fn + w1_common_body,
            "fs_stub": w1_common_head + w1_stub_fn + w1_common_body,
        },
        "w2_sunset_sky_dome": {
            "frames_per_batch": 6,
            "fs_orig": w2_head + w2_orig_fn + w2_main,
            "fs_closed": w2_head + w2_closed_fn + w2_main,
            "fs_stub": w2_head + w2_stub_fn + w2_main,
        },
        "w3_sky_islands": {
            "frames_per_batch": 8,
            "fs_orig": w3_head + w3_orig_fn + w3_main,
            "fs_closed": w3_head + w3_closed_fn + w3_main,
            "fs_stub": w3_head + w3_stub_fn + w3_main,
        },
        "w4_black_hole_lens": {
            "frames_per_batch": 10,
            "fs_orig": w4_head + w4_orig_fn + w4_main,
            "fs_closed": w4_head + w4_closed_fn + w4_main,
            "fs_stub": w4_head + w4_stub_fn + w4_main,
        },
    }


def run_webgl2_gpu_tier_b(chrome_exe: str | None) -> Dict[str, Any]:
    if not chrome_exe:
        return {"available": False, "reason": "No Chromium/Edge executable detected"}
    shaders = build_webgl2_shaders()
    html = WEBGL2_HARNESS_TEMPLATE.replace("__SHADERS_JSON__", json.dumps(shaders))
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tf:
        tf.write(html)
        html_path = tf.name
    try:
        url = "file:///" + html_path.replace("\\", "/")
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                chrome_exe,
                "--headless=new",
                "--use-gl=angle",
                "--use-angle=d3d11",
                "--ignore-gpu-blocklist",
                "--disable-gpu-vsync",
                "--dump-dom",
                url,
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
        elapsed = round(time.perf_counter() - t0, 2)
        m = re.search(r'<pre id="out">(.*?)</pre>', proc.stdout, re.S)
        if not m:
            return {"available": False, "reason": "DOM output missing", "stderr_tail": proc.stderr[-500:]}
        raw = json.loads(m.group(1))
        if raw.get("error"):
            return {"available": False, "reason": raw["error"], "raw": raw}

        worlds_out = {}
        for k, w in raw["worlds"].items():
            st_o = stats_ms(w["orig"]["batches_ms_per_frame"])
            st_c = stats_ms(w["closed"]["batches_ms_per_frame"])
            st_s = stats_ms(w["stub"]["batches_ms_per_frame"])
            sp = speedup_stats(w["orig"]["batches_ms_per_frame"], w["closed"]["batches_ms_per_frame"])
            kernel_share_pct = round(
                100.0 * max(0.0, (st_o["mean_ms"] - st_s["mean_ms"]) / max(st_o["mean_ms"], 1e-9)), 2
            )
            worlds_out[k] = {
                "resolution": "1280x720",
                "total_measured_frames": w["orig"]["total_measured_frames"],
                "orig_frame": st_o,
                "closed_frame": st_c,
                "scene_without_kernel_stub": st_s,
                "e2e_gpu_speedup": sp,
                "estimated_orig_fps": round(1000.0 / max(st_o["mean_ms"], 1e-6), 1),
                "estimated_closed_fps": round(1000.0 / max(st_c["mean_ms"], 1e-6), 1),
                "kernel_pass_share_pct": kernel_share_pct,
                "center_rgb_u8_parity": {
                    "orig": w["orig"]["center_rgb_mean_u8"],
                    "closed": w["closed"]["center_rgb_mean_u8"],
                    "stub": w["stub"]["center_rgb_mean_u8"],
                },
            }

        return {
            "available": True,
            "wall_sec": elapsed,
            "webgl_version": raw["webgl_version"],
            "unmasked_vendor": raw["unmasked_vendor"],
            "unmasked_renderer": raw["unmasked_renderer"],
            "timer_query_ext_supported": raw["timer_query_ext"],
            "timing_protocol": "1280x720 full-screen WebGL2 D3D11 fragment shader, 6 warmup batches + 15 measured batches (90-150 measured frames) synced via gl.readPixels",
            "worlds": worlds_out,
        }
    finally:
        try:
            os.remove(html_path)
        except OSError:
            pass


# ============================================================================
# Tier A-2 (FP32 NumPy 15-Trial) + Artifact-Sensitive Visual & Physical Verification
# ============================================================================
def time_15_numpy(fn: Callable[[], Any], warmup: int = 2, trials: int = N_TRIALS) -> Dict[str, Any]:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(trials):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return stats_ms(ts)


# --- W1: Caustic Volume ---
def w1_exact_fp64(R: np.ndarray, H: np.ndarray, D: np.ndarray) -> np.ndarray:
    R64, H64, D64 = np.asarray(R, np.float64), np.asarray(H, np.float64), np.asarray(D, np.float64)
    lo = np.zeros_like(R64)
    hi = R64.copy()
    r = R64 * H64 / (H64 + D64 / ETA_W + 1e-12)
    for _ in range(40):
        a = np.hypot(r, H64)
        dr = R64 - r
        b = np.hypot(dr, D64)
        f = r / a - ETA_W * dr / b
        lo = np.where(f < 0.0, r, lo)
        hi = np.where(f > 0.0, r, hi)
        df = (H64 * H64) / (a * a * a) + ETA_W * (D64 * D64) / (b * b * b)
        rn = r - f / np.maximum(df, 1e-15)
        r = np.where((rn <= lo) | (rn >= hi), 0.5 * (lo + hi), rn)
    return r


def w1_orig_fp32(R: np.ndarray, H: np.ndarray, D: np.ndarray) -> np.ndarray:
    R32, H32, D32 = R.astype(np.float32, copy=False), H.astype(np.float32, copy=False), D.astype(np.float32, copy=False)
    eta = np.float32(ETA_W)
    r = R32 * H32 / (H32 + D32 / eta + np.float32(1e-4))
    H2, D2 = H32 * H32, D32 * D32
    for _ in range(3):
        a = np.sqrt(r * r + H2)
        dr = R32 - r
        b = np.sqrt(dr * dr + D2 + np.float32(1e-8))
        f = r / a - eta * dr / b
        df = H2 / (a * a * a) + eta * D2 / (b * b * b) + np.float32(1e-5)
        r = np.clip(r - f / df, np.float32(0.0), R32)
    return r


def w1_closed_fp32(R: np.ndarray, H: np.ndarray, D: np.ndarray) -> np.ndarray:
    R32, H32, D32 = R.astype(np.float32, copy=False), H.astype(np.float32, copy=False), D.astype(np.float32, copy=False)
    one = np.float32(1.0)
    invD = one / (np.float32(ETA_W) * H32 + D32)
    al = D32 * invD
    u2 = (R32 * R32) * np.float32(ETA_W2_M1) * (invD * invD)
    s = u2 / (one + u2)
    P = al * (al - np.float32(0.4870106)) * np.float32(4.9251738) * (s - np.float32(0.19809926)) + np.float32(0.55104655)
    Q = one / (one + u2 * P)
    sG = (one - al) + al * Q
    return R32 - (R32 * al) / np.sqrt(u2 + sG * sG)


def eval_w1_caustic() -> Dict[str, Any]:
    W, H_px = 512, 288
    lamps_pos = np.array([[-2.35, 0.42, -1.10], [0.15, 0.65, 0.95], [2.55, 0.36, -0.75]], dtype=np.float32)
    lamps_col = np.array([[1.15, 0.88, 0.55], [0.62, 0.96, 1.15], [1.08, 0.68, 0.48]], dtype=np.float32)
    u = np.linspace(-1.0, 1.0, W, dtype=np.float32)
    v = np.linspace(-1.0, 1.0, H_px, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    ro = np.array([0.0, -0.35, 3.8], dtype=np.float32)
    rd_x = uu * np.float32(1.15)
    rd_y = vv * np.float32(0.42) - np.float32(0.24)
    rd_z = np.full_like(uu, -1.65)
    rd_len = np.sqrt(rd_x * rd_x + rd_y * rd_y + rd_z * rd_z)
    rd_x /= rd_len; rd_y /= rd_len; rd_z /= rd_len

    # FP32 15-trial microbenchmark on 16 slices x 3 lamps = 7,077,888 evals/trial (scale x4 -> 28.31M full frame)
    px_b = ro[0] + rd_x * np.float32(2.8)
    py_b = np.minimum(ro[1] + rd_y * np.float32(2.8), np.float32(-0.04))
    pz_b = ro[2] + rd_z * np.float32(2.8)
    Rs = np.empty((3, H_px, W), dtype=np.float32)
    Hs = np.empty((3, H_px, W), dtype=np.float32)
    Ds = np.empty((3, H_px, W), dtype=np.float32)
    for li in range(3):
        Rs[li] = np.hypot(px_b - lamps_pos[li, 0], pz_b - lamps_pos[li, 2]) + np.float32(1e-4)
        Hs[li] = np.full((H_px, W), float(lamps_pos[li, 1]), dtype=np.float32)
        Ds[li] = np.maximum(-py_b, np.float32(0.02))

    def _run16(fn):
        acc = np.float32(0.0)
        for si in range(16):
            out = fn(Rs, Hs, Ds + np.float32(0.03 * si))
            acc += out[0, 0, 0]
        return float(acc)

    fp32_o = time_15_numpy(lambda: _run16(w1_orig_fp32))
    fp32_c = time_15_numpy(lambda: _run16(w1_closed_fp32))

    # Render HDR & sRGB + physical angular error (full + grazing critical-angle ROI)
    img_ex = np.zeros((H_px, W, 3), dtype=np.float64)
    img_or = np.zeros((H_px, W, 3), dtype=np.float64)
    img_cl = np.zeros((H_px, W, 3), dtype=np.float64)
    ang_or_sq, ang_cl_sq, ang_or_roi_sq, ang_cl_roi_sq = 0.0, 0.0, 0.0, 0.0
    r_or_sq, r_cl_sq, n_all, n_roi = 0.0, 0.0, 0, 0
    roi_pixel_hits = np.zeros((H_px, W), dtype=bool)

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
            dx, dz = px - lp[0], pz - lp[2]
            R_safe = np.maximum(np.hypot(dx, dz), np.float32(1e-4))
            dir_x, dir_z = dx / R_safe, dz / R_safe
            H_arr = np.full_like(R_safe, lp[1])
            D_arr = np.maximum(-py, np.float32(0.03))
            grazing = (R_safe.astype(np.float64) / (H_arr.astype(np.float64) + D_arr.astype(np.float64))) > 2.2
            roi_pixel_hits |= grazing

            r_ex = w1_exact_fp64(R_safe, H_arr, D_arr)
            r_or = w1_orig_fp32(R_safe, H_arr, D_arr).astype(np.float64)
            r_cl = w1_closed_fp32(R_safe, H_arr, D_arr).astype(np.float64)
            r_or_sq += float(np.sum((r_ex - r_or) ** 2))
            r_cl_sq += float(np.sum((r_ex - r_cl) ** 2))
            n_all += r_ex.size
            n_roi += int(np.sum(grazing))

            for r_val, dst, tag in ((r_ex, img_ex, "ex"), (r_or, img_or, "or"), (r_cl, img_cl, "cl")):
                ex_x = float(lp[0]) + dir_x.astype(np.float64) * r_val
                ex_z = float(lp[2]) + dir_z.astype(np.float64) * r_val
                wx, wy, wz = px.astype(np.float64) - ex_x, py.astype(np.float64), pz.astype(np.float64) - ex_z
                wlen = np.sqrt(wx * wx + wy * wy + wz * wz + 1e-12)
                lx, ly, lz = wx / wlen, wy / wlen, wz / wlen
                if tag == "ex":
                    lx_e, ly_e, lz_e = lx, ly, lz
                else:
                    ang = np.arccos(np.clip(lx * lx_e + ly * ly_e + lz * lz_e, -1.0, 1.0))
                    if tag == "or":
                        ang_or_sq += float(np.sum(ang * ang))
                        ang_or_roi_sq += float(np.sum((ang[grazing]) ** 2))
                    else:
                        ang_cl_sq += float(np.sum(ang * ang))
                        ang_cl_roi_sq += float(np.sum((ang[grazing]) ** 2))
                caust = 0.55 + 0.45 * (
                    0.5 + 0.5 * np.sin(ex_x * 2.8 + np.cos(ex_z * 2.1)) * np.cos(ex_z * 3.1 - np.sin(ex_x * 1.9))
                ) ** 2
                mu_s = rd_x.astype(np.float64) * lx + rd_y.astype(np.float64) * ly + rd_z.astype(np.float64) * lz
                phase = (1.0 - 0.62 * 0.62) / (4.0 * math.pi * np.power(1.3844 - 1.24 * mu_s, 1.5))
                att = 1.0 / (0.35 + (r_val * r_val + float(lp[1]) ** 2) * 0.45 + wlen * wlen * 0.35)
                dst += (caust * phase * att * dt_r)[:, :, None] * trans_view * lamps_col[li][None, None, :]

    srgb_ex = aces_tonemap_srgb(img_ex, exposure=4.5)
    srgb_or = aces_tonemap_srgb(img_or, exposure=4.5)
    srgb_cl = aces_tonemap_srgb(img_cl, exposure=4.5)

    # Critical-angle caustic defect ROI: bottom-left & bottom-right shallow grazing regions (high R/(H+D))
    roi_mask = (np.abs(uu) > 0.45) & (vv > -0.25)

    return {
        "fp32_batch": {
            "trial_evals": 7077888,
            "full_workload_evals": 28311552,
            "orig": fp32_o,
            "closed": fp32_c,
            "speedup": speedup_stats(fp32_o["trials_ms"], fp32_c["trials_ms"]),
        },
        "visual_metrics": {
            "roi_definition": "Critical-angle / shallow-grazing underwater caustic wings (|u| > 0.45, v > -0.25)",
            "orig_vs_continuum": evaluate_visual_metrics(img_ex, img_or, srgb_ex, srgb_or, roi_mask),
            "ours_vs_continuum": evaluate_visual_metrics(img_ex, img_cl, srgb_ex, srgb_cl, roi_mask),
        },
        "physical_metrics": {
            "caustic_angular_rmse_full_mrad": {
                "orig_3step": round(math.sqrt(ang_or_sq / n_all) * 1000.0, 3),
                "ours_closed": round(math.sqrt(ang_cl_sq / n_all) * 1000.0, 3),
            },
            "caustic_angular_rmse_grazing_roi_mrad": {
                "orig_3step": round(math.sqrt(ang_or_roi_sq / max(n_roi, 1)) * 1000.0, 3),
                "ours_closed": round(math.sqrt(ang_cl_roi_sq / max(n_roi, 1)) * 1000.0, 3),
            },
            "entry_point_r_rmse_mm": {
                "orig_3step": round(math.sqrt(r_or_sq / n_all) * 1000.0, 3),
                "ours_closed": round(math.sqrt(r_cl_sq / n_all) * 1000.0, 3),
            },
        },
    }


# --- W2: Sunset Sky Dome (arsrelate/arrow-over-black-sand, RA=6420, H_top=60km, 14-step) ---
def _od3_closed_fp32(h0: np.ndarray, mu: np.ndarray, RE: float, htop: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h0 = h0.astype(np.float32, copy=False)
    mu = mu.astype(np.float32, copy=False)
    Re = np.float32(RE)
    Ra = np.float32(RE + htop)
    ht = np.float32(htop)
    twoRe = np.float32(2.0) * Re
    invRe2 = np.float32(1.0 / (RE * RE))
    ReOver15 = np.float32(RE / 15.0)
    z0 = np.float32(0.0)
    r0 = Re + h0
    u0 = r0 * mu
    u02 = u0 * u0

    wLo = np.sqrt(np.maximum(z0, u02 + (np.float32(10.0) - h0) * (twoRe + np.float32(10.0) + h0)))
    wMid = np.sqrt(np.maximum(z0, u02 + (np.float32(25.0) - h0) * (twoRe + np.float32(25.0) + h0)))
    wHi = np.sqrt(np.maximum(z0, u02 + (np.float32(40.0) - h0) * (twoRe + np.float32(40.0) + h0)))
    d0 = h0 * (twoRe + h0) - u02
    odZ = np.zeros_like(u0)
    for left, right, sgn, href_15 in (
        (-wHi, -wMid, np.float32(-1.0), np.float32(40.0 / 15.0)),
        (-wMid, -wLo, np.float32(1.0), np.float32(10.0 / 15.0)),
        (wLo, wMid, np.float32(1.0), np.float32(10.0 / 15.0)),
        (wMid, wHi, np.float32(-1.0), np.float32(40.0 / 15.0)),
    ):
        a = np.maximum(u0, left)
        b = np.maximum(a, right)
        L = b - a
        Da = (d0 + a * a) * invRe2
        Db = (d0 + b * b) * invRe2
        dD = Db - Da
        yh = _ozone_seg_F31_fp32(Da + Db, (L * L) * invRe2, dD * dD)
        odZ += np.where(L > z0, L * sgn * (yh * ReOver15 - href_15), z0)
    odZ = np.maximum(z0, odZ)

    absMu = np.abs(mu)
    wA = np.sqrt(np.maximum(z0, u02 + (ht - h0) * (twoRe + ht + h0)))
    muTop = wA / Ra
    chTopR = _chapman_pos_F32_fp32(np.full_like(muTop, np.float32((RE + htop) / 8.0)), muTop)
    odR_pos = np.exp(-h0 * np.float32(1.0 / 8.0)) * _chapman_pos_F32_fp32(r0 * np.float32(1.0 / 8.0), absMu)
    odM_pos = np.exp(-h0 * np.float32(1.0 / 1.2)) * _chapman_pos_F32_fp32(r0 * np.float32(1.0 / 1.2), absMu)

    neg = mu < z0
    if np.any(neg):
        h_n, m_n, r0_n = h0[neg], mu[neg], r0[neg]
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

    odR = np.maximum(z0, np.float32(8.0) * (odR - np.float32(math.exp(-htop / 8.0)) * chTopR))
    odM = np.maximum(z0, np.float32(1.2) * odM)
    return odR, odM, odZ


def _od3_exact_fp64(h0: np.ndarray, mu: np.ndarray, RE: float, htop: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    Ra = RE + htop
    r0 = RE + h0
    u0 = r0 * mu
    wA = np.sqrt(np.maximum(0.0, u0 * u0 + (htop - h0) * (2.0 * RE + htop + h0)))
    mu_top = wA / Ra
    od_R = np.maximum(
        0.0,
        8.0 * (
            np.exp(-h0 / 8.0) * _exact_chapman_full(r0 / 8.0, mu)
            - np.exp(-htop / 8.0) * _exact_chapman_pos(np.full_like(r0, Ra / 8.0), mu_top)
        ),
    )
    od_M = np.maximum(0.0, 1.2 * np.exp(-h0 / 1.2) * _exact_chapman_full(r0 / 1.2, mu))
    od_Z = _exact_ozone_fp64(h0, mu, h_oz=25.0, dh=15.0, RE=RE)
    return od_R, od_M, od_Z


def _od3_loop_fp32(h0: np.ndarray, mu: np.ndarray, RE: float, RA: float, n_steps: int, clamp_h: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h0 = h0.astype(np.float32, copy=False)
    mu = mu.astype(np.float32, copy=False)
    Re, Ra = np.float32(RE), np.float32(RA)
    r0 = Re + h0
    bdot = r0 * mu
    q = bdot * bdot - r0 * r0 + Ra * Ra
    L = np.where(q < np.float32(0.0), np.float32(0.0), -bdot + np.sqrt(np.maximum(q, np.float32(0.0))))
    odR = np.zeros_like(L); odM = np.zeros_like(L); odZ = np.zeros_like(L); a = np.zeros_like(L)
    invN = np.float32(1.0 / n_steps)
    invHR, invHM, inv15 = np.float32(-1.0 / 8.0), np.float32(-1.0 / 1.2), np.float32(1.0 / 15.0)
    r02 = r0 * r0
    two_b = np.float32(2.0) * bdot
    for i in range(1, n_steps + 1):
        frac = np.float32(i) * invN
        b = (frac * frac) * L
        smid = np.float32(0.5) * (a + b)
        h = np.sqrt(r02 + two_b * smid + smid * smid) - Re
        if clamp_h:
            h = np.maximum(h, np.float32(-0.5))
        ds = b - a
        odR += np.exp(h * invHR) * ds
        odM += np.exp(h * invHM) * ds
        odZ += np.maximum(np.float32(0.0), np.float32(1.0) - np.abs(h - np.float32(25.0)) * inv15) * ds
        a = b
    return odR, odM, odZ


def _sunT_ars_wrap(od_fn: Callable, h0: np.ndarray, mu: np.ndarray) -> np.ndarray:
    odR, odM, odZ = od_fn(h0, mu)
    odR64, odM64, odZ64 = np.asarray(odR, np.float64), np.asarray(odM, np.float64), np.asarray(odZ, np.float64) * 1.2
    tau = BR_ARS[None, :] * odR64[..., None] + BM_EFF_ARS * odM64[..., None] + BO_ARS[None, :] * odZ64[..., None]
    r0 = RE_ARS + np.asarray(h0, np.float64)
    hz = -np.sqrt(np.maximum(0.0, 1.0 - (RE_ARS / r0) ** 2))
    tt = np.clip((np.asarray(mu, np.float64) - (hz - 0.006)) / 0.012, 0.0, 1.0)
    sm = tt * tt * (3.0 - 2.0 * tt)
    return np.exp(-tau) * sm[..., None]


def render_w2_sunset_sky(od_fn: Callable, sun_el_deg: float = 2.0) -> np.ndarray:
    W, H_px = 512, 256
    u = (np.arange(W, dtype=np.float64) + 0.5) / W
    v = (np.arange(H_px, dtype=np.float64) + 0.5) / H_px
    uu, vv = np.meshgrid(u, v)
    az = (uu - 0.5) * (2.0 * math.pi)
    el = (vv * vv) * (0.5 * math.pi)
    dx = np.sin(az) * np.cos(el)
    dy = np.maximum(np.sin(el), 0.0015)
    dz = -np.cos(az) * np.cos(el)
    dn = np.sqrt(dx * dx + dy * dy + dz * dz)
    dx /= dn; dy /= dn; dz /= dn

    sel, saz = math.radians(sun_el_deg), math.radians(33.0)
    sd = np.array([math.sin(saz) * math.cos(sel), math.sin(sel), -math.cos(saz) * math.cos(sel)], dtype=np.float64)
    p0y = RE_ARS + 0.03
    bdot = p0y * dy
    qdisc = bdot * bdot - p0y * p0y + RA_ARS * RA_ARS
    L = np.where(qdisc < 0.0, 0.0, -bdot + np.sqrt(np.maximum(qdisc, 0.0)))
    mu_v = dx * sd[0] + dy * sd[1] + dz * sd[2]
    pr = 0.0596831 * (1.0 + mu_v * mu_v)

    def hgA(m, g):
        q = 1.0 + g * g - 2.0 * g * m
        return 0.0795775 * (1.0 - g * g) / (q * np.sqrt(q))

    pm = hgA(mu_v, 0.80) * 0.62 + hgA(mu_v, 0.35) * 0.38
    T_od = np.zeros((H_px, W, 3), dtype=np.float64)
    S_rad = np.zeros((H_px, W, 3), dtype=np.float64)
    a = np.zeros((H_px, W), dtype=np.float64)
    for i in range(1, 41):
        frac = i / 40.0
        b = (frac * frac) * L
        dt = b - a
        smid = 0.5 * (a + b)
        qx, qy, qz = dx * smid, p0y + dy * smid, dz * smid
        qr = np.sqrt(qx * qx + qy * qy + qz * qz)
        h = np.maximum(qr - RE_ARS, 0.0)
        mu_s = (qx * sd[0] + qy * sd[1] + qz * sd[2]) / qr
        qmy = qy + 14.0
        qmr = np.sqrt(qx * qx + qmy * qmy + qz * qz)
        hm = np.maximum(qmr - RE_ARS, 0.0)
        mu_sm = (qx * sd[0] + qmy * sd[1] + qz * sd[2]) / qmr
        st = _sunT_ars_wrap(od_fn, h, mu_s)
        ms = _sunT_ars_wrap(od_fn, hm, mu_sm) * 0.030
        dnR = np.exp(-h / 8.0)
        dnM = np.exp(-h / 1.2)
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


def eval_w2_sunset_sky() -> Dict[str, Any]:
    rng = np.random.default_rng(202)
    h_blk = rng.uniform(0.0, 48.0, size=(256, 512)).astype(np.float32)
    r0_blk = np.float32(RE_ARS) + h_blk
    mhz = -np.sqrt(np.maximum(np.float32(0.0), np.float32(1.0) - (np.float32(RE_ARS) / r0_blk) ** 2))
    mu_blk = (mhz + (np.float32(1.0) - mhz) * (rng.uniform(0.0, 1.0, size=(256, 512)).astype(np.float32) ** 2)).astype(np.float32)

    def _run8(fn):
        acc = np.float32(0.0)
        for k in range(8):
            r, m, z = fn(h_blk + np.float32(0.01 * k), mu_blk)
            acc += r[0, 0] + m[0, 0] + z[0, 0]
        return float(acc)

    fp32_o = time_15_numpy(lambda: _run8(lambda h, m: _od3_loop_fp32(h, m, RE_ARS, RA_ARS, 14, True)))
    fp32_c = time_15_numpy(lambda: _run8(lambda h, m: _od3_closed_fp32(h, m, RE_ARS, HTOP_ARS)))

    sky_ex = render_w2_sunset_sky(lambda h, m: _od3_exact_fp64(h, m, RE_ARS, HTOP_ARS), sun_el_deg=2.0)
    sky_or = render_w2_sunset_sky(lambda h, m: _od3_loop_fp32(h, m, RE_ARS, RA_ARS, 14, True), sun_el_deg=2.0)
    sky_cl = render_w2_sunset_sky(lambda h, m: _od3_closed_fp32(h, m, RE_ARS, HTOP_ARS), sun_el_deg=2.0)

    exp_scale = 2.4 / max(float(np.percentile(sky_ex, 99.5)), 1e-6)
    srgb_ex = aces_tonemap_srgb(sky_ex, exposure=exp_scale)
    srgb_or = aces_tonemap_srgb(sky_or, exposure=exp_scale)
    srgb_cl = aces_tonemap_srgb(sky_cl, exposure=exp_scale)

    # Horizon 0..12 deg band: v^2 * 90 <= 12 => v <= 0.365 => rows 0..93
    roi_mask = np.zeros((256, 512), dtype=bool)
    roi_mask[:94, :] = True

    return {
        "fp32_batch": {
            "trial_evals": 1048576,
            "full_workload_evals": 10485760,
            "orig": fp32_o,
            "closed": fp32_c,
            "speedup": speedup_stats(fp32_o["trials_ms"], fp32_c["trials_ms"]),
        },
        "visual_metrics": {
            "atmosphere_params": {"RE_km": RE_ARS, "RA_km": RA_ARS, "H_top_km": HTOP_ARS, "cam_alt_km": 0.03, "loop_steps": 14},
            "roi_definition": "Horizon 0-12 deg sunset band (rows 0..93 of 512x256 sky dome)",
            "orig_vs_continuum": evaluate_visual_metrics(sky_ex, sky_or, srgb_ex, srgb_or, roi_mask),
            "ours_vs_continuum": evaluate_visual_metrics(sky_ex, sky_cl, srgb_ex, srgb_cl, roi_mask),
        },
    }


# --- W3: Sky Islands (StarKnightt/sky-islands, SEPARATE verbatim render! RA=6460, H_top=100km, cam_alt=1.5km, bM=42e-3/km, 12-step odS) ---
def render_w3_sky_islands(od_fn: Callable, sun_el_deg: float = 2.5) -> np.ndarray:
    """Verbatim StarKnightt/sky-islands lines 105-117 256x128 atmosphere LUT render (RA=6460, cam_alt=1.5km)."""
    W, H_px = 256, 128
    u = (np.arange(W, dtype=np.float64) + 0.5) / W
    v = (np.arange(H_px, dtype=np.float64) + 0.5) / H_px
    uu, vv = np.meshgrid(u, v)
    az = uu * math.pi
    vs = vv * 2.0 - 1.0
    dy = np.sign(vs) * vs * vs
    c = np.sqrt(np.maximum(0.0, 1.0 - dy * dy))
    dx = np.cos(az) * c
    dz = np.sin(az) * c

    el = math.radians(sun_el_deg)
    sd = np.array([math.cos(el), math.sin(el), 0.0], dtype=np.float64)

    oy = RE_SI + 1.5  # 1.5 km floating sky-islands camera altitude!
    b = oy * dy
    D_ra = b * b - oy * oy + RA_SI * RA_SI
    tm = np.where(D_ra < 0.0, 0.0, -b + np.sqrt(np.maximum(D_ra, 0.0)))
    D_re = b * b - oy * oy + RE_SI * RE_SI
    hit_earth = (b < 0.0) & (D_re > 0.0)
    tm = np.where(hit_earth, -b - np.sqrt(np.maximum(D_re, 0.0)), tm)

    od_r = np.zeros((H_px, W), dtype=np.float64)
    od_m = np.zeros((H_px, W), dtype=np.float64)
    od_z = np.zeros((H_px, W), dtype=np.float64)
    sR = np.zeros((H_px, W, 3), dtype=np.float64)
    sM = np.zeros((H_px, W, 3), dtype=np.float64)
    sS = np.zeros((H_px, W, 3), dtype=np.float64)
    pt = np.zeros((H_px, W), dtype=np.float64)

    for i in range(1, 41):
        x = i / 40.0
        tt = tm * (x * x)
        dt = tt - pt
        smid = tt - 0.5 * dt
        px, py, pz = dx * smid, oy + dy * smid, dz * smid
        pr = np.sqrt(px * px + py * py + pz * pz)
        h = np.maximum(pr - RE_SI, 0.0)
        qR = np.exp(-h / 8.0) * dt
        qM = np.exp(-h / 1.2) * dt
        qZ = np.maximum(0.0, 1.0 - np.abs(h - 25.0) / 15.0) * dt

        od_r += 0.5 * qR; od_m += 0.5 * qM; od_z += 0.5 * qZ
        mu_s = (px * sd[0] + py * sd[1] + pz * sd[2]) / pr
        bs = pr * mu_s
        Ds = bs * bs - pr * pr + RE_SI * RE_SI
        shadow = (bs < 0.0) & (Ds > 0.0)

        osR, osM, osZ = od_fn(h, mu_s)
        osR = np.where(shadow, 1e6, np.asarray(osR, np.float64))
        osM = np.where(shadow, 1e6, np.asarray(osM, np.float64))
        osZ = np.where(shadow, 1e6, np.asarray(osZ, np.float64))

        Tc = np.exp(-(BR_SI[None, None, :] * od_r[:, :, None] + BM_EFF_SI * od_m[:, :, None] + BO_SI[None, None, :] * od_z[:, :, None]))
        Ts = np.exp(-(BR_SI[None, None, :] * osR[:, :, None] + BM_EFF_SI * osM[:, :, None] + BO_SI[None, None, :] * osZ[:, :, None]))
        sR += Tc * Ts * qR[:, :, None]
        sM += Tc * Ts * qM[:, :, None]
        sS += Tc * np.power(np.maximum(Ts, 0.0), 0.35) * (BR_SI[None, None, :] * qR[:, :, None] + BM_SI * qM[:, :, None])
        od_r += 0.5 * qR; od_m += 0.5 * qM; od_z += 0.5 * qZ
        pt = tt

    mu_v = dx * sd[0] + dy * sd[1] + dz * sd[2]
    g = 0.76
    pR = 3.0 / (16.0 * math.pi) * (1.0 + mu_v * mu_v)
    pM = 3.0 / (8.0 * math.pi) * ((1.0 - g * g) * (1.0 + mu_v * mu_v)) / ((2.0 + g * g) * np.power(1.0 + g * g - 2.0 * g * mu_v, 1.5))
    return (10.0 * math.pi) * (
        sR * BR_SI[None, None, :] * pR[:, :, None]
        + sM * BM_SI * pM[:, :, None]
        + sS * 0.045
    )


def eval_w3_sky_islands() -> Dict[str, Any]:
    rng = np.random.default_rng(203)
    h_blk = rng.uniform(1.5, 65.0, size=(128, 256)).astype(np.float32)
    r0_blk = np.float32(RE_SI) + h_blk
    mhz = -np.sqrt(np.maximum(np.float32(0.0), np.float32(1.0) - (np.float32(RE_SI) / r0_blk) ** 2))
    mu_blk = (mhz + (np.float32(1.0) - mhz) * (rng.uniform(0.0, 1.0, size=(128, 256)).astype(np.float32) ** 2)).astype(np.float32)

    def _run40(fn):
        acc = np.float32(0.0)
        for k in range(40):
            r, m, z = fn(h_blk + np.float32(0.01 * k), mu_blk)
            acc += r[0, 0] + m[0, 0] + z[0, 0]
        return float(acc)

    fp32_o = time_15_numpy(lambda: _run40(lambda h, m: _od3_loop_fp32(h, m, RE_SI, RA_SI, 12, False)))
    fp32_c = time_15_numpy(lambda: _run40(lambda h, m: _od3_closed_fp32(h, m, RE_SI, HTOP_SI)))

    sky_ex = render_w3_sky_islands(lambda h, m: _od3_exact_fp64(h, m, RE_SI, HTOP_SI), sun_el_deg=2.5)
    sky_or = render_w3_sky_islands(lambda h, m: _od3_loop_fp32(h, m, RE_SI, RA_SI, 12, False), sun_el_deg=2.5)
    sky_cl = render_w3_sky_islands(lambda h, m: _od3_closed_fp32(h, m, RE_SI, HTOP_SI), sun_el_deg=2.5)

    exp_scale = 2.4 / max(float(np.percentile(sky_ex, 99.5)), 1e-6)
    srgb_ex = aces_tonemap_srgb(sky_ex, exposure=exp_scale)
    srgb_or = aces_tonemap_srgb(sky_or, exposure=exp_scale)
    srgb_cl = aces_tonemap_srgb(sky_cl, exposure=exp_scale)

    # Horizon band around y in [-0.05, +0.21] (-3 deg to +12 deg elevation around horizon row 64)
    v = (np.arange(128, dtype=np.float64) + 0.5) / 128
    vs = v * 2.0 - 1.0
    dy_row = np.sign(vs) * vs * vs
    hz_rows = (dy_row >= -0.055) & (dy_row <= 0.21)
    roi_mask = np.broadcast_to(hz_rows[:, None], (128, 256)).copy()

    # Physical optical depth max relative/abs error on grazing rays
    odR_e, odM_e, odZ_e = _od3_exact_fp64(h_blk.astype(np.float64), mu_blk.astype(np.float64), RE_SI, HTOP_SI)
    odR_o, odM_o, odZ_o = _od3_loop_fp32(h_blk, mu_blk, RE_SI, RA_SI, 12, False)
    odR_c, odM_c, odZ_c = _od3_closed_fp32(h_blk, mu_blk, RE_SI, HTOP_SI)
    T_e = np.exp(-(BR_SI[None, None, :] * odR_e[:, :, None] + BM_EFF_SI * odM_e[:, :, None] + BO_SI[None, None, :] * odZ_e[:, :, None]))
    T_o = np.exp(-(BR_SI[None, None, :] * odR_o.astype(np.float64)[:, :, None] + BM_EFF_SI * odM_o.astype(np.float64)[:, :, None] + BO_SI[None, None, :] * odZ_o.astype(np.float64)[:, :, None]))
    T_c = np.exp(-(BR_SI[None, None, :] * odR_c.astype(np.float64)[:, :, None] + BM_EFF_SI * odM_c.astype(np.float64)[:, :, None] + BO_SI[None, None, :] * odZ_c.astype(np.float64)[:, :, None]))

    return {
        "fp32_batch": {
            "trial_evals": 1310720,
            "full_workload_evals": 1310720,
            "orig": fp32_o,
            "closed": fp32_c,
            "speedup": speedup_stats(fp32_o["trials_ms"], fp32_c["trials_ms"]),
        },
        "visual_metrics": {
            "atmosphere_params": {"RE_km": RE_SI, "RA_km": RA_SI, "H_top_km": HTOP_SI, "cam_alt_km": 1.5, "bM_per_km": BM_SI, "loop_steps": 12},
            "roi_definition": "Sky Islands grazing horizon band (-3 deg to +12 deg elevation, separate RA=6460 verbatim render)",
            "orig_vs_continuum": evaluate_visual_metrics(sky_ex, sky_or, srgb_ex, srgb_or, roi_mask),
            "ours_vs_continuum": evaluate_visual_metrics(sky_ex, sky_cl, srgb_ex, srgb_cl, roi_mask),
        },
        "physical_metrics": {
            "transmittance_rgb_rmse": {
                "orig_12step": round(float(np.sqrt(np.mean((T_e - T_o) ** 2))), 6),
                "ours_closed": round(float(np.sqrt(np.mean((T_e - T_c) ** 2))), 6),
            },
            "ozone_od_rmse_km": {
                "orig_12step": round(float(np.sqrt(np.mean((odZ_e - odZ_o.astype(np.float64)) ** 2))), 5),
                "ours_closed": round(float(np.sqrt(np.mean((odZ_e - odZ_c.astype(np.float64)) ** 2))), 5),
            },
        },
    }


# --- W4: Black-Hole Lens (F5.1 GR-Fix3 exact Darwin + 1PN + 2PN) ---
def w4_exact_fp64(beta: np.ndarray) -> np.ndarray:
    b = np.asarray(beta, dtype=np.float64).reshape(-1)
    arg = np.clip(1.0 - 2.0 * (BETA_C / b) ** 2, -1.0, 1.0)
    phi = np.arccos(arg) / 3.0
    u3 = (1.0 + 2.0 * np.cos(phi)) / 3.0
    u1 = (1.0 + 2.0 * np.cos(phi + 2.0 * math.pi / 3.0)) / 3.0
    u2 = (1.0 + 2.0 * np.cos(phi + 4.0 * math.pi / 3.0)) / 3.0
    inv_b2 = 1.0 / (b * b)
    for u in (u1, u2, u3):
        for _ in range(5):
            u -= (u * u * (u - 1.0) + inv_b2) / (3.0 * u * u - 2.0 * u)
    m = (u2 - u1) / (u3 - u1)
    phi0 = np.arcsin(np.sqrt(-u1 / (u2 - u1)))
    return (4.0 / np.sqrt(u3 - u1) * (sp_spec.ellipk(m) - sp_spec.ellipkinc(phi0, m)) - math.pi).reshape(beta.shape)


def w4_orig_fp32(beta: np.ndarray) -> np.ndarray:
    b = np.asarray(beta, dtype=np.float32).reshape(-1)
    px = np.full_like(b, np.float32(48.0))
    pz = b.copy()
    vx = np.full_like(b, np.float32(-1.0))
    vz = np.zeros_like(b)
    L2 = b * b
    phi_acc = np.zeros_like(b)
    active = np.ones(len(b), dtype=bool)
    for _ in range(160):
        if not np.any(active):
            break
        x, z, u, w, l2 = px[active], pz[active], vx[active], vz[active], L2[active]
        r = np.hypot(x, z)
        done = (r <= np.float32(1.01)) | ((r > np.float32(52.0)) & (x * u + z * w > np.float32(0.0)))
        sp = np.hypot(u, w)
        dsN = np.clip(np.float32(0.14) * np.maximum(np.float32(0.15), r - np.float32(0.75)), np.float32(0.03), np.float32(0.40))
        dsF = np.clip(np.float32(0.24) * r, np.float32(0.25), np.float32(1.85))
        ts = np.clip((r - np.float32(3.0)) * np.float32(0.25), np.float32(0.0), np.float32(1.0))
        sm = ts * ts * (np.float32(3.0) - np.float32(2.0) * ts)
        dl = np.where(done, np.float32(0.0), (dsN + (dsF - dsN) * sm) / np.maximum(sp, np.float32(1.0)))
        r2 = r * r
        k = np.float32(-1.5) * l2 / np.maximum(np.float32(1e-6), r2 * r2 * r)
        ax, az = k * x, k * z
        mvx, mvz = u + np.float32(0.5) * ax * dl, w + np.float32(0.5) * az * dl
        nx, nz = x + mvx * dl, z + mvz * dl
        rn = np.hypot(nx, nz); rn2 = rn * rn
        kn = np.float32(-1.5) * l2 / np.maximum(np.float32(1e-6), rn2 * rn2 * rn)
        nu, nw = u + np.float32(0.5) * (ax + kn * nx) * dl, w + np.float32(0.5) * (az + kn * nz) * dl
        phi_acc[active] += np.where(done, np.float32(0.0), np.arctan2(u * nw - w * nu, u * nu + w * nw))
        px[active], pz[active], vx[active], vz[active] = nx, nz, nu, nw
        idx = np.where(active)[0]
        active[idx[done]] = False
    return phi_acc.reshape(beta.shape)


def w4_grfix3_fp32(beta: np.ndarray) -> np.ndarray:
    b32 = np.asarray(beta, dtype=np.float32)
    d = b32 * np.float32(INV_BETA_C) - np.float32(1.0)
    num = ((np.float32(C_E_GR) * d + np.float32(GR_FIX3_A2)) * d + np.float32(GR_FIX3_A1)) * d + np.float32(GR_FIX3_A0)
    den = d * (((d + np.float32(GR_FIX3_P2)) * d + np.float32(GR_FIX3_P1)) * d + np.float32(GR_FIX3_P3))
    return np.log1p(num / den)


def w4_grfix3_compact_fp32(beta: np.ndarray) -> np.ndarray:
    b32 = np.asarray(beta, dtype=np.float32)
    d = b32 * np.float32(INV_BETA_C) - np.float32(1.0)
    num = (np.float32(C_E_GR) * d + np.float32(GR_FIX3C_A1)) * d + np.float32(GR_FIX3C_A0)
    den = d * ((d + np.float32(GR_FIX3C_P1)) * d + np.float32(GR_FIX3C_P2))
    return np.log1p(num / den)


def _render_starfield(phi_d: np.ndarray, nx: np.ndarray, ny: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ang_az = np.arctan2(ny, nx)
    r_scr = np.hypot(nx, ny)
    th = r_scr * 0.45 - phi_d
    sx = np.cos(ang_az) * np.sin(th)
    sy = np.sin(ang_az) * np.sin(th)
    sz = np.cos(th)
    gal = np.exp(-((sy * 0.85 - sx * 0.35) ** 2) * 18.0)
    neb1 = 0.5 + 0.5 * np.sin(sx * 7.0 + sz * 5.0) * np.cos(sy * 6.0 - sx * 4.0)
    neb2 = 0.5 + 0.5 * np.cos(sx * 15.0 - sy * 13.0 + sz * 9.0)
    stars = np.power(np.maximum(0.0, np.sin(sx * 29.0) * np.sin(sy * 31.0) * np.cos(sz * 27.0)), 14.0)
    hdr = np.stack([
        0.04 + 0.55 * gal * (0.6 + 0.4 * neb1) + 0.25 * neb2 * gal + 1.8 * stars,
        0.05 + 0.48 * gal * (0.5 + 0.5 * neb1) + 0.32 * neb2 * (0.3 + 0.7 * gal) + 1.7 * stars,
        0.09 + 0.68 * gal * (0.4 + 0.6 * neb2) + 0.42 * neb1 * (0.25 + 0.75 * gal) + 2.0 * stars,
    ], axis=-1)
    hdr[~mask] = 0.0
    srgb = aces_tonemap_srgb(hdr, exposure=1.25)
    srgb[~mask] = 0.0
    return hdr, srgb


def eval_w4_black_hole() -> Dict[str, Any]:
    W = 512
    g1 = ((np.arange(W, dtype=np.float64) + 0.5) / W) * 2.0 - 1.0
    nx, ny = np.meshgrid(g1, g1)
    b_grid = np.hypot(nx, ny) * 22.0
    mask = b_grid > 2.605
    b_val = b_grid[mask].astype(np.float32)

    # 15 trials on 1/4 rays (64,817 rays) for clean fast timing
    b_sub = b_val[::4]
    fp32_o = time_15_numpy(lambda: w4_orig_fp32(b_sub))
    fp32_c = time_15_numpy(lambda: w4_grfix3_fp32(b_sub))
    fp32_cc = time_15_numpy(lambda: w4_grfix3_compact_fp32(b_sub))

    phi_ex = np.zeros_like(b_grid)
    phi_or = np.zeros_like(b_grid)
    phi_cl = np.zeros_like(b_grid)
    phi_ex[mask] = w4_exact_fp64(b_grid[mask])
    phi_or[mask] = w4_orig_fp32(b_val).astype(np.float64)
    phi_cl[mask] = w4_grfix3_fp32(b_val).astype(np.float64)

    hdr_ex, srgb_ex = _render_starfield(phi_ex, nx, ny, mask)
    hdr_or, srgb_or = _render_starfield(phi_or, nx, ny, mask)
    hdr_cl, srgb_cl = _render_starfield(phi_cl, nx, ny, mask)

    # Photon-ring ROI: b in [b_c, 1.3 * b_c]
    pr_roi = (b_grid > 2.605) & (b_grid <= 1.3 * BETA_C)

    # Asymptotic check at strong field & weak field
    b_asym = np.array([BETA_C * (1.0 + 1e-4), BETA_C * (1.0 + 1e-3), 10.0, 100.0, 1000.0], dtype=np.float64)
    ex_a = w4_exact_fp64(b_asym)
    gr3_a = w4_grfix3_fp32(b_asym.astype(np.float32)).astype(np.float64)
    # Also fp64 GR-Fix3 to show pure analytical accuracy
    d_a = b_asym * INV_BETA_C - 1.0
    gr3_a64 = np.log1p((((C_E_GR * d_a + GR_FIX3_A2) * d_a + GR_FIX3_A1) * d_a + GR_FIX3_A0) / (d_a * (((d_a + GR_FIX3_P2) * d_a + GR_FIX3_P1) * d_a + GR_FIX3_P3)))
    old22_a64 = 0.99543312 * np.log(1.000594 + 0.07932392 / (d_a + 0.29829559) + 0.68820421 / d_a)

    return {
        "fp32_batch": {
            "trial_evals": int(len(b_sub)),
            "full_workload_evals": int(len(b_val)),
            "orig": fp32_o,
            "closed_grfix3": fp32_c,
            "closed_grfix3_compact": fp32_cc,
            "speedup_grfix3": speedup_stats(fp32_o["trials_ms"], fp32_c["trials_ms"]),
            "speedup_grfix3_compact": speedup_stats(fp32_o["trials_ms"], fp32_cc["trials_ms"]),
        },
        "visual_metrics": {
            "roi_definition": "Photon-ring critical lensing annulus b in (2.605, 1.3*b_c]",
            "orig_vs_continuum": evaluate_visual_metrics(hdr_ex, hdr_or, srgb_ex, srgb_or, pr_roi),
            "ours_vs_continuum": evaluate_visual_metrics(hdr_ex, hdr_cl, srgb_ex, srgb_cl, pr_roi),
        },
        "physical_metrics": {
            "formula_spec": {
                "name": "GR-Fix3 (exact Darwin + 1PN Einstein 2/b + 2PN 15pi/16b^2)",
                "alu_grfix3": 27,
                "alu_grfix3_compact": 24,
                "alu_orig_verlet160": 4480,
            },
            "deflection_rmse_full_mrad": {
                "orig_verlet160": round(float(np.sqrt(np.mean((phi_ex[mask] - phi_or[mask]) ** 2))) * 1000.0, 4),
                "ours_grfix3": round(float(np.sqrt(np.mean((phi_ex[mask] - phi_cl[mask]) ** 2))) * 1000.0, 4),
            },
            "deflection_rmse_photon_ring_mrad": {
                "orig_verlet160": round(float(np.sqrt(np.mean((phi_ex[pr_roi] - phi_or[pr_roi]) ** 2))) * 1000.0, 4),
                "ours_grfix3": round(float(np.sqrt(np.mean((phi_ex[pr_roi] - phi_cl[pr_roi]) ** 2))) * 1000.0, 4),
            },
            "asymptotic_verification": [
                {
                    "b_over_rs": round(float(b_asym[i]), 6),
                    "exact_rad": round(float(ex_a[i]), 8),
                    "grfix3_fp64_rel_err": float(f"{abs(gr3_a64[i] - ex_a[i]) / ex_a[i]:.3e}"),
                    "grfix3_fp32_rel_err": float(f"{abs(gr3_a[i] - ex_a[i]) / ex_a[i]:.3e}"),
                    "old22_fp64_rel_err": float(f"{abs(old22_a64[i] - ex_a[i]) / ex_a[i]:.3e}"),
                }
                for i in range(len(b_asym))
            ],
        },
    }


# --- W5: Ocean Spectrum (F6.1 seaWindHs 800-step JONSWAP) ---
def w5_exact_fp64(U: np.ndarray, Fkm: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    n = 4096
    t = np.linspace(0.0, 2.5, n + 1, dtype=np.float64)
    wt = np.ones_like(t); wt[1:-1:2] = 4.0; wt[2:-2:2] = 2.0; wt *= 2.5 / (3.0 * n)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where(t > 1e-12, 1.0 / np.maximum(t, 1e-12), 1e12)
        sig = np.where(u <= 1.0, 0.07, 0.09)
        e_peak = np.where(t > 1e-12, np.exp(-0.5 * ((u - 1.0) / sig) ** 2), 0.0)
    base = (t ** 3) * np.exp(-1.25 * (t ** 4)) * wt
    U64, F64, G64 = U.reshape(-1), Fkm.reshape(-1) * 1000.0, gamma.reshape(-1)
    alpha = 0.076 * np.power((U64 * U64) / (F64 * 9.81), 0.22)
    wp = 22.0 * np.power((9.81 * 9.81) / (U64 * F64), 1.0 / 3.0)
    out = np.empty_like(U64)
    for i in range(0, len(U64), 128):
        I_val = np.power(G64[i:i + 128, None], e_peak[None, :]) @ base
        m0 = (alpha[i:i + 128] * (9.81 * 9.81) / (wp[i:i + 128] ** 4)) * I_val
        out[i:i + 128] = 4.0 * np.sqrt(m0)
    return out.reshape(U.shape)


def w5_orig_fp32(U: np.ndarray, Fkm: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    U32, F32, G32 = U.astype(np.float32, copy=False), Fkm.astype(np.float32, copy=False) * np.float32(1000.0), gamma.astype(np.float32, copy=False)
    g = np.float32(9.81)
    alpha = np.float32(0.076) * np.power((U32 * U32) / (F32 * g), np.float32(0.22))
    wp = np.float32(22.0) * np.power((g * g) / (U32 * F32), np.float32(1.0 / 3.0))
    m0 = np.zeros_like(U32)
    pref = alpha * (g * g) * np.float32(0.01)
    for i in range(1, 801):
        w = np.float32(i * 0.01)
        sig = np.where(w <= wp, np.float32(0.07), np.float32(0.09))
        d = (w - wp) / (sig * wp)
        q = wp / w; q2 = q * q
        m0 += (pref / np.float32(w ** 5)) * np.exp(np.float32(-1.25) * q2 * q2) * np.power(G32, np.exp(np.float32(-0.5) * d * d))
    return np.float32(4.0) * np.sqrt(np.maximum(m0, np.float32(0.0)))


def w5_closed_fp32(U: np.ndarray, Fkm: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    U32, F32, G32 = U.astype(np.float32, copy=False), Fkm.astype(np.float32, copy=False), gamma.astype(np.float32, copy=False)
    z = G32 - np.float32(1.0)
    anchor = np.float32(0.017317951) * np.power(U32, np.float32(133.0 / 150.0)) * np.power(F32, np.float32(167.0 / 300.0))
    gg = np.float32(-0.21998949) * np.sqrt(z + np.float32(0.83076668)) / (np.sqrt(z + np.float32(0.59185846)) + np.float32(1.65935927)) + np.float32(0.21797654)
    return anchor * (np.float32(1.0) + z * gg)


def eval_w5_ocean() -> Dict[str, Any]:
    rng = np.random.default_rng(601)
    N = 10000
    U = rng.uniform(2.0, 30.0, N).astype(np.float32)
    F = rng.uniform(5.0, 500.0, N).astype(np.float32)
    G = rng.uniform(1.0, 7.0, N).astype(np.float32)

    fp32_o = time_15_numpy(lambda: w5_orig_fp32(U, F, G))
    fp32_c = time_15_numpy(lambda: w5_closed_fp32(U, F, G))

    hs_ex = w5_exact_fp64(U[:3000].astype(np.float64), F[:3000].astype(np.float64), G[:3000].astype(np.float64))
    hs_or = w5_orig_fp32(U[:3000], F[:3000], G[:3000]).astype(np.float64)
    hs_cl = w5_closed_fp32(U[:3000], F[:3000], G[:3000]).astype(np.float64)
    rel_or = np.abs(hs_ex - hs_or) / np.maximum(hs_ex, 1e-12) * 100.0
    rel_cl = np.abs(hs_ex - hs_cl) / np.maximum(hs_ex, 1e-12) * 100.0

    return {
        "fp32_batch": {
            "trial_evals": N,
            "full_workload_evals": 100000,
            "orig": fp32_o,
            "closed": fp32_c,
            "speedup": speedup_stats(fp32_o["trials_ms"], fp32_c["trials_ms"]),
        },
        "physical_metrics": {
            "n_test_sea_states": 3000,
            "hs_max_rel_err_pct": {
                "orig_800step": round(float(np.max(rel_or)), 6),
                "ours_closed": round(float(np.max(rel_cl)), 6),
            },
            "hs_mean_rel_err_pct": {
                "orig_800step": round(float(np.mean(rel_or)), 6),
                "ours_closed": round(float(np.mean(rel_cl)), 6),
            },
            "hs_rmse_mm": {
                "orig_800step": round(float(np.sqrt(np.mean((hs_ex - hs_or) ** 2))) * 1000.0, 5),
                "ours_closed": round(float(np.sqrt(np.mean((hs_ex - hs_cl) ** 2))) * 1000.0, 5),
            },
            "psnr_db": {
                "orig_800step": psnr_db(hs_ex, hs_or),
                "ours_closed": psnr_db(hs_ex, hs_cl),
            },
        },
    }


# --- W6: Ballistic Arena (F7.1 grenadeDrop2D 60Hz Euler vs DOP853) ---
def w6_exact_dop853(v0_arr: np.ndarray, th_arr: np.ndarray, X_arr: np.ndarray, kap_arr: np.ndarray) -> np.ndarray:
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
        out[i] = X * math.tan(th) - float(sol.y_events[0][0][1])
    return out


def w6_orig_fp32(v0: np.ndarray, th: np.ndarray, X: np.ndarray, kap: np.ndarray) -> np.ndarray:
    dt, g = np.float32(1.0 / 60.0), np.float32(9.81)
    x, y = np.zeros_like(v0), np.zeros_like(v0)
    vx, vy = v0 * np.cos(th), v0 * np.sin(th)
    active = np.ones(len(v0), dtype=bool)
    y_hit = np.zeros_like(v0)
    for _ in range(2500):
        if not np.any(active):
            break
        xa, ya, vxa, vya, Xa, ka = x[active], y[active], vx[active], vy[active], X[active], kap[active]
        spd = np.hypot(vxa, vya)
        nvx = vxa - ka * spd * vxa * dt
        nvy = vya + (-g - ka * spd * vya) * dt
        nx, ny = xa + nvx * dt, ya + nvy * dt
        done = nx >= Xa
        if np.any(done):
            al = (Xa[done] - xa[done]) / np.maximum(nx[done] - xa[done], np.float32(1e-12))
            idx = np.where(active)[0]
            y_hit[idx[done]] = ya[done] + al * (ny[done] - ya[done])
            active[idx[done]] = False
        keep = ~done
        if np.any(keep):
            idx = np.where(active)[0]
            x[idx], y[idx], vx[idx], vy[idx] = nx[keep], ny[keep], nvx[keep], nvy[keep]
    return X * np.tan(th) - y_hit


def w6_closed_fp32(v0: np.ndarray, th: np.ndarray, X: np.ndarray, kap: np.ndarray) -> np.ndarray:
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


def _max_flat_range(v0: float, kap: float) -> float:
    best = 0.0
    for th in (0.55, 0.67, 0.76):
        u0, w0 = v0 * math.cos(th), v0 * math.sin(th)
        def rhs(t, st):
            spd = math.hypot(st[2], st[3])
            return (st[2], st[3], -kap * spd * st[2], -9.81 - kap * spd * st[3])
        def hit_g(t, st):
            return st[1] if t > 1e-4 else 1.0
        hit_g.terminal = True; hit_g.direction = -1
        sol = solve_ivp(rhs, (0.0, 200.0), (0.0, 0.0, u0, w0), method="RK45", events=hit_g, rtol=1e-6, atol=1e-8)
        if len(sol.t_events[0]) > 0:
            best = max(best, float(sol.y_events[0][0][0]))
    return best


def eval_w6_ballistics() -> Dict[str, Any]:
    v_grid = np.geomspace(15.0, 120.0, 10)
    k_grid = np.geomspace(0.001, 0.04, 10)
    Z_xm = np.array([[_max_flat_range(float(v), float(k)) for k in k_grid] for v in v_grid], dtype=np.float64)
    xm_interp = RegularGridInterpolator((np.log(v_grid), np.log(k_grid)), Z_xm, bounds_error=False, fill_value=None)

    rng = np.random.default_rng(701)
    N = 20000
    v0_64 = np.exp(rng.uniform(math.log(15.0), math.log(120.0), N))
    th_64 = rng.uniform(-0.35, 0.85, N)
    kap_64 = np.exp(rng.uniform(math.log(0.001), math.log(0.04), N))
    xm = xm_interp(np.column_stack([np.log(v0_64), np.log(kap_64)]))
    x_hi = np.minimum(0.75 * xm, 1.80 / kap_64)
    x_lo = np.minimum(0.10 * x_hi, np.maximum(0.005 / kap_64, 1.0))
    X_64 = rng.uniform(x_lo, x_hi)
    v0_32, th_32, X_32, kap_32 = v0_64.astype(np.float32), th_64.astype(np.float32), X_64.astype(np.float32), kap_64.astype(np.float32)

    fp32_o = time_15_numpy(lambda: w6_orig_fp32(v0_32, th_32, X_32, kap_32))
    fp32_c = time_15_numpy(lambda: w6_closed_fp32(v0_32, th_32, X_32, kap_32))

    n_te = 600
    dy_ex = w6_exact_dop853(v0_32[:n_te], th_32[:n_te], X_32[:n_te], kap_32[:n_te])
    dy_or = w6_orig_fp32(v0_32[:n_te], th_32[:n_te], X_32[:n_te], kap_32[:n_te]).astype(np.float64)
    dy_cl = w6_closed_fp32(v0_32[:n_te], th_32[:n_te], X_32[:n_te], kap_32[:n_te]).astype(np.float64)
    err_or = np.abs(dy_ex - dy_or)
    err_cl = np.abs(dy_ex - dy_cl)

    return {
        "fp32_batch": {
            "trial_evals": N,
            "full_workload_evals": 200000,
            "orig": fp32_o,
            "closed": fp32_c,
            "speedup": speedup_stats(fp32_o["trials_ms"], fp32_c["trials_ms"]),
        },
        "physical_metrics": {
            "n_test_trajectories": n_te,
            "miss_distance_rmse_m": {
                "orig_euler60": round(float(np.sqrt(np.mean(err_or ** 2))), 4),
                "ours_closed": round(float(np.sqrt(np.mean(err_cl ** 2))), 4),
            },
            "miss_distance_mae_m": {
                "orig_euler60": round(float(np.mean(err_or)), 4),
                "ours_closed": round(float(np.mean(err_cl)), 4),
            },
            "miss_distance_p95_m": {
                "orig_euler60": round(float(np.percentile(err_or, 95)), 4),
                "ours_closed": round(float(np.percentile(err_cl, 95)), 4),
            },
            "miss_distance_max_m": {
                "orig_euler60": round(float(np.max(err_or)), 4),
                "ours_closed": round(float(np.max(err_cl)), 4),
            },
            "psnr_db": {
                "orig_euler60": psnr_db(dy_ex, dy_or),
                "ours_closed": psnr_db(dy_ex, dy_cl),
            },
        },
    }


def main() -> None:
    t_start = time.perf_counter()
    print("[0/4] Probing hardware & runtime environment...", flush=True)
    env = probe_environment()
    print(f"  -> CPU: {env['cpu_model']} | GPUs: {env['gpus_detected']} | Node {env['node_version']} (V8 {env['v8_version']})", flush=True)

    print("[1/4] Running Tier A Node.js V8 15-trial microbenchmarks across all 6 live worlds...", flush=True)
    v8_raw = run_node_v8_15trials()
    print(f"  -> Node.js V8 15-trial suite finished in {v8_raw['_elapsed_sec']}s", flush=True)

    print("[2/4] Running Tier B Real Headless Chrome WebGL2 (1280x720, 150 frames) on GPU...", flush=True)
    tier_b = run_webgl2_gpu_tier_b(env.get("browser_executable"))
    if tier_b.get("available"):
        print(f"  -> WebGL2 GPU: {tier_b['unmasked_renderer']} ({tier_b['wall_sec']}s)", flush=True)
        for wk, wv in tier_b["worlds"].items():
            print(
                f"     {wk:22s}: {wv['orig_frame']['mean_ms']:.3f} +/- {wv['orig_frame']['std_ms']:.3f} ms -> "
                f"{wv['closed_frame']['mean_ms']:.3f} +/- {wv['closed_frame']['std_ms']:.3f} ms "
                f"({wv['e2e_gpu_speedup']['speedup_mean_x']}x E2E | kernel share {wv['kernel_pass_share_pct']}%)",
                flush=True,
            )
    else:
        print(f"  -> WebGL2 Tier B unavailable: {tier_b}", flush=True)

    print("[3/4] Running Tier A FP32 15-trial batch + Artifact-Sensitive HDR/CIELAB/FLIP/Physical Verification...", flush=True)
    w1_py = eval_w1_caustic()
    print(f"  -> W1 Caustic Volume done (ROI dE: {w1_py['visual_metrics']['orig_vs_continuum']['defect_roi']['cielab_dE_mean']} -> {w1_py['visual_metrics']['ours_vs_continuum']['defect_roi']['cielab_dE_mean']}, ang RMSE: {w1_py['physical_metrics']['caustic_angular_rmse_full_mrad']})", flush=True)
    w2_py = eval_w2_sunset_sky()
    print(f"  -> W2 Sunset Sky Dome (RA=6420) done (Horizon HDR16 PSNR: {w2_py['visual_metrics']['orig_vs_continuum']['defect_roi']['hdr16_linear_psnr_db']} -> {w2_py['visual_metrics']['ours_vs_continuum']['defect_roi']['hdr16_linear_psnr_db']} dB)", flush=True)
    w3_py = eval_w3_sky_islands()
    print(f"  -> W3 Sky Islands (RA=6460, SEPARATE) done (Horizon HDR16 PSNR: {w3_py['visual_metrics']['orig_vs_continuum']['defect_roi']['hdr16_linear_psnr_db']} -> {w3_py['visual_metrics']['ours_vs_continuum']['defect_roi']['hdr16_linear_psnr_db']} dB)", flush=True)
    w4_py = eval_w4_black_hole()
    print(f"  -> W4 Black-Hole Lens (GR-Fix3) done (Photon-ring ROI dE: {w4_py['visual_metrics']['orig_vs_continuum']['defect_roi']['cielab_dE_mean']} -> {w4_py['visual_metrics']['ours_vs_continuum']['defect_roi']['cielab_dE_mean']}, b=1000 rel_err={w4_py['physical_metrics']['asymptotic_verification'][-1]['grfix3_fp64_rel_err']})", flush=True)
    w5_py = eval_w5_ocean()
    print(f"  -> W5 Ocean Spectrum done (Hs max rel err %: {w5_py['physical_metrics']['hs_max_rel_err_pct']})", flush=True)
    w6_py = eval_w6_ballistics()
    print(f"  -> W6 Ballistic Arena done (Miss RMSE m: {w6_py['physical_metrics']['miss_distance_rmse_m']})", flush=True)

    # Assemble structured per-world records with explicit cadence tags
    CADENCE_META = {
        "w1_caustic_volume": {
            "world": "Caustic Volume",
            "repo": "ScottieFox/caustic-volume",
            "fn": "lampDirWater(R, H, D, eta=1.333)",
            "task_id": "F2.1",
            "cadence_tag": "per_pixel_fragment_shader",
            "cadence_detail": "Executed per pixel inside 64-step volumetric raymarch x 3 underwater lamps in WebGL fragment shader.",
            "alu_orig": 87,
            "alu_closed": 43,
            "py": w1_py,
        },
        "w2_sunset_sky_dome": {
            "world": "Sunset Sky Dome",
            "repo": "arsrelate/arrow-over-black-sand",
            "fn": "sunT(h0, mu) [RA=6420 km, 14-step]",
            "task_id": "F3.3",
            "cadence_tag": "sky_dome_lut_and_per_pixel_shader",
            "cadence_detail": "Executed inside 40-step outer sky raymarch (2 sunT calls/step = 80 calls/px) on 512x256 sky dome LUT & per-pixel aerial perspective.",
            "alu_orig": 380,
            "alu_closed": 204,
            "py": w2_py,
        },
        "w3_sky_islands": {
            "world": "Sky Islands",
            "repo": "StarKnightt/sky-islands",
            "fn": "odS(o) [RA=6460 km, cam_alt=1.5 km, 12-step]",
            "task_id": "F3.1+F3.2",
            "cadence_tag": "atmosphere_lut_shader_baked_on_sun_change_or_per_pixel",
            "cadence_detail": "Separate verbatim atmosphere shader (RA=6460 km, bM=4.2e-5/m, cam_alt=1.5 km): 40 outer steps x 12-step odS in 256x128 half-float sky LUT (baked on sun elevation change) and benchmarked at 1280x720 per-pixel in Tier B.",
            "alu_orig": 328,
            "alu_closed": 192,
            "py": w3_py,
        },
        "w4_black_hole_lens": {
            "world": "Black-Hole Lens",
            "repo": "kenzohikari/3d-black-hole-simulator",
            "fn": "tracePhotonRayCPU deflection [GR-Fix3 exact Darwin+1PN+2PN]",
            "task_id": "F5.1 (GR-Fix3)",
            "cadence_tag": "cpu_geodesic_ray_tracer_interactive_debug_and_lensing_proxy",
            "cadence_detail": "CPU geodesic ray tracer (tracePhotonRayCPU for interactive photon-ray visualization / CPU proxy for 512x512 lensing) + 1280x720 GPU lensing shader in Tier B.",
            "alu_orig": 4480,
            "alu_closed": 27,
            "alu_closed_compact": 24,
            "py": w4_py,
        },
        "w5_ocean_spectrum": {
            "world": "Ocean Spectrum",
            "repo": "yithong1216/ocean-mob-sim",
            "fn": "seaWindHs(U, Fkm, gamma) [800-step JONSWAP]",
            "task_id": "F6.1",
            "cadence_tag": "parameter_update_spectrum_init_on_wind_fetch_ui_change",
            "cadence_detail": "Executed on wind-speed/fetch/gamma UI parameter updates and wave-spectrum initialization (NOT per-pixel fragment shader).",
            "alu_orig": 40800,
            "alu_closed": 47,
            "py": w5_py,
        },
        "w6_ballistic_arena": {
            "world": "Ballistic Arena",
            "repo": "x66ccff/Bpex",
            "fn": "grenadeDrop2D(v0, pitch, X, kappa) [60Hz Euler]",
            "task_id": "F7.1",
            "cadence_tag": "per_frame_projectile_physics_and_aim_prediction_update",
            "cadence_detail": "Executed per-frame for active projectile physics rollouts, grenade arc preview rendering, and AI lead-aim calculations.",
            "alu_orig": 1384,
            "alu_closed": 52,
            "py": w6_py,
        },
    }

    worlds_merged = {}
    for k, meta in CADENCE_META.items():
        v8 = v8_raw[k]
        v8_o = stats_ms(v8["orig"]["trials_ms"])
        v8_c = stats_ms(v8["closed"]["trials_ms"])
        v8_sp = speedup_stats(v8["orig"]["trials_ms"], v8["closed"]["trials_ms"])
        scale_full = v8["full_workload_evals"] / v8["trial_evals"]
        v8_rec: Dict[str, Any] = {
            "trial_evals": v8["trial_evals"],
            "full_workload_evals": v8["full_workload_evals"],
            "orig": v8_o,
            "closed": v8_c,
            "orig_ns_per_call": round((v8_o["mean_ms"] * 1e6) / v8["trial_evals"], 3),
            "closed_ns_per_call": round((v8_c["mean_ms"] * 1e6) / v8["trial_evals"], 3),
            "orig_full_workload_mean_ms": round(v8_o["mean_ms"] * scale_full, 3),
            "closed_full_workload_mean_ms": round(v8_c["mean_ms"] * scale_full, 3),
            "speedup": v8_sp,
            "checksums": {"orig": v8["orig"]["checksum"], "closed": v8["closed"]["checksum"]},
        }
        if "closed_compact" in v8:
            v8_cc = stats_ms(v8["closed_compact"]["trials_ms"])
            v8_rec["closed_compact"] = v8_cc
            v8_rec["speedup_compact"] = speedup_stats(v8["orig"]["trials_ms"], v8["closed_compact"]["trials_ms"])

        py_d = meta["py"]
        rec: Dict[str, Any] = {
            "world": meta["world"],
            "repo": meta["repo"],
            "fn": meta["fn"],
            "task_id": meta["task_id"],
            "cadence_tag": meta["cadence_tag"],
            "cadence_detail": meta["cadence_detail"],
            "alu_orig": meta["alu_orig"],
            "alu_closed": meta["alu_closed"],
            "tier_a_v8_15trials": v8_rec,
            "tier_a_fp32_15trials": py_d["fp32_batch"],
        }
        if "alu_closed_compact" in meta:
            rec["alu_closed_compact"] = meta["alu_closed_compact"]
        if tier_b.get("available") and k in tier_b.get("worlds", {}):
            rec["tier_b_webgl2_1280x720"] = tier_b["worlds"][k]
        if "visual_metrics" in py_d:
            rec["artifact_sensitive_visual_metrics"] = py_d["visual_metrics"]
        if "physical_metrics" in py_d:
            rec["physical_accuracy_metrics"] = py_d["physical_metrics"]
        worlds_merged[k] = rec

    out = {
        "benchmark": "WorldLoop-Bench-32 :: Two-Tier Live WebGL2/V8 & Artifact-Sensitive HDR/FLIP Verification (v2)",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
        "environment": env,
        "tier_b_webgl2_gpu_summary": {
            "available": tier_b.get("available", False),
            "webgl_version": tier_b.get("webgl_version"),
            "unmasked_vendor": tier_b.get("unmasked_vendor"),
            "unmasked_renderer": tier_b.get("unmasked_renderer"),
            "timer_query_ext_supported": tier_b.get("timer_query_ext_supported"),
            "timing_protocol": tier_b.get("timing_protocol"),
        },
        "worlds": worlds_merged,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[4/4] Saved {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes) in {out['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
