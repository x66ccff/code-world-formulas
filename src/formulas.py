"""Flagship certified closed-form physical surrogates (Equations 7-10 in the paper).

All functions support NumPy arrays in both float64 and float32 without loops
or denominator poles across their IEEE-754 binary32 certified domains.
"""
from __future__ import annotations

import numpy as np


def airy_wave_number(omega, g: float = 9.81, h=1.0, dtype=np.float32):
    """Zero-transcendental exact-asymptotics surrogate for Airy dispersion w^2 = g*k*tanh(k*h).

    Locks exact O(x^{3/2}) shallow-water and deep-water limits without tanh or exp.
    Replaces a 40-step Newton tanh loop (935 ALU -> 27 ALU, 34.6x cut, 92.74 dB FP32 PSNR).
    """
    w = np.asarray(omega, dtype=dtype)
    h_arr = np.asarray(h, dtype=dtype)
    g_arr = dtype(g)
    x = (w * w * h_arr) / g_arr
    p4 = dtype(0.3455009) + x * (
        dtype(0.1959019) + x * (dtype(0.0431443) + dtype(0.0249526) * x * x)
    )
    denom = dtype(1.0) + x * (dtype(2.0 / 3.0) + x * p4)
    return np.sqrt(x * x + x / denom) / h_arr


def snell_quartic_root(R, H, D, eta=1.333, dtype=np.float32):
    """Single-radical exact-similarity surrogate for underwater Snell refraction.

    Replaces a 3-step Newton-Fermat loop (87 ALU -> 43 ALU, 2.0x cut, 70.43 dB,
    5.14x live JS speedup) and transfers across refractive indices eta in [1.10, 2.42].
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
    P = dtype(0.55104655) + dtype(4.9251738) * al * (al - dtype(0.4870106)) * (s - dtype(0.19809926))
    sG = dtype(1.0) - al + al / (dtype(1.0) + usq * P)
    return R - (al * R) / np.sqrt(usq + sG * sG)


def grazing_snell_quartic_v2(R, H, D, eta=1.333, dtype=np.float32):
    """Exact-similarity grazing Snell quartic surrogate (arXiv v2, Eq. 9).

    Pairs a rational starter with two fixed-point updates in (alpha, omega, u^2),
    achieving 124.57 dB in-box FP32 PSNR and 160.33 dB grazing True-OOD (58 ALU,
    replacing an 87-ALU 3-step shader Newton loop with zero branching).
    """
    R = np.asarray(R, dtype=dtype)
    H = np.asarray(H, dtype=dtype)
    D = np.asarray(D, dtype=dtype)
    eta = np.asarray(eta, dtype=dtype)

    inv = dtype(1.0) / (eta * H + D)
    al = D * inv
    om = dtype(1.0) - al
    r_inv = R * inv
    usq = (r_inv * r_inv) * (eta * eta - dtype(1.0))

    t = al * usq + dtype(0.43)
    s0 = om + al / (t * t + dtype(0.61))
    rho0 = np.sqrt(usq + s0 * s0)
    rho0_3 = rho0 * rho0 * rho0
    s1 = (om * rho0_3 + al * s0 * s0 * s0) / (rho0_3 - al * usq)
    rho1 = np.sqrt(usq + s1 * s1)
    rho1_3 = rho1 * rho1 * rho1
    return (R * om * (rho1_3 - al * usq)) / (om * rho1_3 + al * s1 * s1 * s1)


def ozone_shell_chord(h_obs, mu, h_oz: float = 25.0, dh: float = 15.0, RE: float = 6360.0, dtype=np.float32):
    """Cancellation-free 3-chord polynomial for stratospheric ozone slant optical depth.

    Replaces a 12-step spherical ray march (260 ALU -> 76 ALU, 3.4x cut, 126.85 dB
    in native float32) and transfers across Earth, Mars, and Titan planetary curvatures.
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
    """Exact-limit logarithmic surrogate for Schwarzschild photon deflection (GR-Fix3).

    Locks Bozza's strong-deflection limit (-ln d + b_bar) and Einstein's weak-field
    2/beta limit with zero residual offset at infinity. Replaces a 160-step Verlet
    loop (4,480 ALU -> 25 ALU, 179.2x cut, 86.89 dB FP32 PSNR) for beta > 3*sqrt(3)/2.
    """
    b = np.asarray(beta, dtype=dtype)
    beta_c = dtype(1.5 * np.sqrt(3.0))
    d = b / beta_c - dtype(1.0)
    num = dtype(0.0996344954) * d + dtype(0.0097248)
    den = d * d + dtype(0.4298338) * d + dtype(0.0115343)
    return np.log(dtype(1.0) + dtype(0.6701658635) / d + num / den)
