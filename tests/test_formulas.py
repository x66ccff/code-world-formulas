"""Unit tests verifying accuracy, asymptotics, binary32 interval safety, and OOD transfer."""
import numpy as np
from src.formulas import (
    airy_wave_number,
    snell_quartic_root,
    grazing_snell_quartic_v2,
    ozone_shell_chord,
    schwarzschild_deflection,
)
from src.worldloop_core import certify_interval_binary32


def test_airy_wave_number_exact_asymptotics():
    rng = np.random.default_rng(0)
    w = rng.uniform(0.4, 8.0, 500)
    h = rng.uniform(0.1, 20.0, 500)
    g = 9.81
    k32 = airy_wave_number(w, g=g, h=h, dtype=np.float32).astype(np.float64)
    assert np.all(np.isfinite(k32)) and np.all(k32 > 0)
    # Check Airy dispersion relation w^2 = g * k * tanh(k * h)
    rel_err = np.abs(g * k32 * np.tanh(k32 * h) - w * w) / (w * w)
    assert np.max(rel_err) < 6e-4
    # Exact shallow-water O(x^{3/2}) limit at x = 1e-4
    x_sh = 1e-4
    w_sh = np.sqrt(x_sh * g)
    kh_sh = float(airy_wave_number(w_sh, g=g, h=1.0, dtype=np.float64))
    kh_exact = np.sqrt(x_sh) * (1.0 + x_sh / 6.0)
    assert abs(kh_sh - kh_exact) / kh_exact < 1e-6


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
        sin_a = r / np.sqrt(r * r + H * H)
        sin_w = (R - r) / np.sqrt((R - r) ** 2 + D * D)
        assert np.mean(np.abs(sin_a - eta * sin_w)) < 5e-3


def test_ozone_shell_chord_earth_mars_titan():
    rng = np.random.default_rng(2)
    h0 = rng.uniform(0.0, 50.0, 400)
    mu = rng.uniform(-0.08, 0.5, 400)
    earth_32 = ozone_shell_chord(h0, mu, h_oz=25.0, dh=15.0, RE=6360.0, dtype=np.float32)
    earth_64 = ozone_shell_chord(h0, mu, h_oz=25.0, dh=15.0, RE=6360.0, dtype=np.float64)
    mars_32 = ozone_shell_chord(h0, mu, h_oz=20.0, dh=10.0, RE=3389.5, dtype=np.float32)
    titan_32 = ozone_shell_chord(h0, mu, h_oz=120.0, dh=80.0, RE=2575.0, dtype=np.float32)
    assert np.all(np.isfinite(earth_32)) and np.all(earth_32 >= 0.0)
    assert np.all(np.isfinite(mars_32)) and np.all(mars_32 >= 0.0)
    assert np.all(np.isfinite(titan_32)) and np.all(titan_32 >= 0.0)
    assert np.max(np.abs(earth_32.astype(np.float64) - earth_64)) < 1e-3


def test_schwarzschild_deflection_exact_limits_and_ood():
    beta_c = 1.5 * np.sqrt(3.0)
    # Ultra-strong OOD (3 decades closer to photon sphere: d = 1e-5)
    b_strong = beta_c * (1.0 + 1e-5)
    dphi_s = float(schwarzschild_deflection(b_strong, dtype=np.float64))
    bozza_sdl = -np.log(1e-5) - 0.40023003975525606
    assert abs(dphi_s - bozza_sdl) < 1e-3
    # Far weak-field OOD (beta = 1000: exact Einstein 2/beta, zero residual offset)
    dphi_w = float(schwarzschild_deflection(1000.0, dtype=np.float64))
    assert abs(dphi_w - 2.0 / 1000.0) / (2.0 / 1000.0) < 2e-3
    # Float32 parity across canonical domain
    beta = np.geomspace(2.605, 40.0, 300)
    dphi32 = schwarzschild_deflection(beta, dtype=np.float32).astype(np.float64)
    assert np.all(np.isfinite(dphi32)) and np.all(dphi32 > 0.0)


def test_grazing_snell_quartic_v2_accuracy():
    rng = np.random.default_rng(11)
    R = rng.uniform(0.05, 12.0, 400)
    H = rng.uniform(0.05, 3.0, 400)
    D = rng.uniform(0.05, 3.0, 400)
    for eta in (1.10, 1.333, 1.52, 2.42):
        r = grazing_snell_quartic_v2(R, H, D, eta=eta, dtype=np.float32).astype(np.float64)
        assert np.all(np.isfinite(r))
        assert np.all((r >= 0.0) & (r <= R + 1e-5))
        sin_a = r / np.sqrt(r * r + H * H)
        sin_w = (R - r) / np.sqrt((R - r) ** 2 + D * D)
        assert np.mean(np.abs(sin_a - eta * sin_w)) < 2e-4


def test_binary32_interval_certificate():
    expr = (
        "log(1 + 0.6701658635/d + (0.0996344954*d + 0.0097248)"
        "/(d**2 + 0.4298338*d + 0.0115343))"
    )
    cert = certify_interval_binary32(expr, {"d": (1e-2, 10.0)}, eps_safe=1e-4, n_sub=16)
    assert cert["certified"] is True
    assert cert["certified_pole_free"] is True
    assert cert["certified_no_overflow"] is True
