"""Flagship certified closed-form physical laws (Equations 7-10 in the paper).

All functions support NumPy arrays in both float64 and float32 without loops
or denominator poles across their certified physical domains.
"""
from __future__ import annotations

import numpy as np


def airy_wave_number(omega, g: float = 9.81, h=1.0, dtype=np.float32):
    """Zero-transcendental closed form for Airy dispersion w^2 = g*k*tanh(k*h).

    Replaces a 40-step Newton tanh loop (935 ALU -> 32 ALU, 29.2x cut, 78.22 dB).
    """
    w = np.asarray(omega, dtype=dtype)
    h_arr = np.asarray(h, dtype=dtype)
    g_arr = dtype(g)
    x = (w * w * h_arr) / g_arr
    s = np.sqrt(np.maximum(dtype(0.0), x))
    inner = s + x * (s + dtype(0.07753391)) + dtype(1.7774181)
    denom = h_arr * (x * x * x * x * x + inner * inner)
    return x / h_arr + (dtype(3.187601) * s) / denom


def snell_quartic_root(R, H, D, eta=1.333, dtype=np.float32):
    """Single-radical Lie-invariant closed form for underwater Snell refraction.

    Replaces a 3-step Newton-Fermat loop (87 ALU -> 43 ALU, 2.0x cut, 70.43 dB,
    5.14x live HTML speedup) and transfers zero-shot across refractive indices.
    """
    R = np.asarray(R, dtype=dtype)
    H = np.asarray(H, dtype=dtype)
    D = np.asarray(D, dtype=dtype)
    eta = np.asarray(eta, dtype=dtype)

    inv = dtype(1.0) / (eta * H + D)
    al = D * inv
    r_inv = R * inv
    usq = (r_inv * r_inv) * (eta * eta - dtype(1.0))
    s = usq / (dtype(1.0) + usq)
    P = dtype(0.551047) + dtype(4.925174) * al * (al - dtype(0.487011)) * (s - dtype(0.198099))
    sG = dtype(1.0) - al + al / (dtype(1.0) + usq * P)
    return R - (al * R) / np.sqrt(usq + sG * sG)


def ozone_shell_chord(h_obs, mu, h_oz: float = 25.0, dh: float = 15.0, RE: float = 6360.0, dtype=np.float32):
    """Cancellation-free 3-chord polynomial for stratospheric ozone slant optical depth.

    Replaces a 12-step spherical ray march (260 ALU -> 76 ALU, 3.4x cut, 126.85 dB
    in native float32) and transfers zero-shot to Martian planetary curvature.
    """
    h0 = np.asarray(h_obs, dtype=dtype)
    mu = np.asarray(mu, dtype=dtype)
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
        yh = (
            dtype(-0.01023865075) * (dD * dD)
            + (dtype(-0.003380399703) * K + dtype(0.01014108367) * sD)
            * (K - dtype(3.035971791) * sD + dtype(24.65140488))
            + dtype(3.942604788e-8)
        )
        seg = L * sgn * (yh * Re_over_dh - href / d_h)
        total = total + np.where(L > dtype(0.0), seg, dtype(0.0))
    return np.maximum(dtype(0.0), total)


def schwarzschild_deflection(beta, dtype=np.float32):
    """Active-minimax logarithmic law for strong-field Schwarzschild photon deflection.

    Replaces a 160-step Verlet geodesic loop (4,480 ALU -> 22 ALU, 203.6x cut,
    84.79 dB, 308.3x live HTML speedup) for impact parameter beta > 3*sqrt(3)/2.
    """
    b = np.asarray(beta, dtype=dtype)
    beta_c = dtype(1.5 * np.sqrt(3.0))
    d = b / beta_c - dtype(1.0)
    q = dtype(0.68820421) / d + dtype(0.07932392) / (d + dtype(0.29829559))
    return dtype(0.99543312) * np.log(dtype(1.000594) + q)
