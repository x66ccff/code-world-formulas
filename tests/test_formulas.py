"""Unit tests verifying accuracy, pole-safety, and float32 parity of certified closed forms."""
import numpy as np
from src.formulas import (
    airy_wave_number,
    snell_quartic_root,
    ozone_shell_chord,
    schwarzschild_deflection,
)


def test_airy_wave_number_residual():
    rng = np.random.default_rng(0)
    w = rng.uniform(0.4, 8.0, 500)
    h = rng.uniform(0.1, 20.0, 500)
    g = 9.81
    k32 = airy_wave_number(w, g=g, h=h, dtype=np.float32).astype(np.float64)
    assert np.all(np.isfinite(k32)) and np.all(k32 > 0)
    # Check Airy dispersion relation w^2 = g * k * tanh(k * h)
    rel_err = np.abs(g * k32 * np.tanh(k32 * h) - w * w) / (w * w)
    assert np.max(rel_err) < 5e-3


def test_snell_quartic_root_fermat_and_ood():
    rng = np.random.default_rng(1)
    R = rng.uniform(0.05, 12.0, 400)
    H = rng.uniform(0.05, 3.0, 400)
    D = rng.uniform(0.05, 3.0, 400)
    for eta in (1.10, 1.333, 1.52, 2.42):
        r = snell_quartic_root(R, H, D, eta=eta, dtype=np.float32).astype(np.float64)
        assert np.all(np.isfinite(r))
        assert np.all((r >= 0.0) & (r <= R + 1e-5))
        # Snell law residual: sin(theta_air) - eta * sin(theta_water) = 0
        # where H is lamp height in air and D is caustic depth in water
        sin_a = r / np.sqrt(r * r + H * H)
        sin_w = (R - r) / np.sqrt((R - r) ** 2 + D * D)
        assert np.mean(np.abs(sin_a - eta * sin_w)) < 5e-3


def test_ozone_shell_chord_earth_and_mars():
    rng = np.random.default_rng(2)
    h0 = rng.uniform(0.0, 50.0, 400)
    mu = rng.uniform(-0.08, 0.5, 400)
    earth_32 = ozone_shell_chord(h0, mu, h_oz=25.0, dh=15.0, RE=6360.0, dtype=np.float32)
    earth_64 = ozone_shell_chord(h0, mu, h_oz=25.0, dh=15.0, RE=6360.0, dtype=np.float64)
    mars_32 = ozone_shell_chord(h0, mu, h_oz=20.0, dh=10.0, RE=3389.5, dtype=np.float32)
    assert np.all(np.isfinite(earth_32)) and np.all(earth_32 >= 0.0)
    assert np.all(np.isfinite(mars_32)) and np.all(mars_32 >= 0.0)
    assert np.max(np.abs(earth_32.astype(np.float64) - earth_64)) < 1e-3


def test_schwarzschild_deflection_weak_and_strong():
    beta = np.geomspace(2.605, 40.0, 300)
    dphi = schwarzschild_deflection(beta, dtype=np.float32).astype(np.float64)
    assert np.all(np.isfinite(dphi)) and np.all(dphi > 0.0)
    # Weak-field Einstein limit: Delta_phi ~ 2 / beta at large beta
    assert abs(dphi[-1] - 2.0 / beta[-1]) / (2.0 / beta[-1]) < 0.05
    # Strong-field divergence near photon sphere
    assert dphi[0] > 5.0
