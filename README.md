# Discovering Efficient Formulas from Code World Models

[![arXiv](https://img.shields.io/badge/arXiv-2612.47064-b31b1b.svg)](https://arxiv.org/abs/2612.47064)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)

Official code, IEEE-754 binary32-certified closed-form surrogates, and 32-kernel benchmark suite for [**Discovering Efficient Formulas from Code World Models**](https://arxiv.org/abs/2612.47064) (Kai Ruan, Hao Sun).

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Method overview, ozone horizon fidelity, and 21-kernel cost-accuracy shift">
</p>

## Overview

Interactive 3D worlds, games, and procedural videos are increasingly distributed as single-entry HTML programs in Three.js, WebGL2, and GLSL. Without bundled binary lookup textures, these code world models evaluate classical, radiative, and relativistic physics at runtime—falling back to numerical loops (Newton iteration, spherical ray marching, Planck sums, and fixed-step ODE integrators) that inflate ALU cost and introduce horizon staircases, grazing-angle defects, and secular drift.

We mine **3,183 single-entry HTML repositories** from GitHub (plus an unbiased stratified 100-loop prevalence inspection) and distill **32 executable physical kernels across 8 domains** into compact, **IEEE-754 binary32-certified closed-form surrogates** via:

1. **Continuum reference synthesis** from extracted simulation loops (converged adaptive quadrature & DOP853),
2. **Delta-Gamma dependency screening** (ROC-AUC 0.990) of similarity and cancellation-free chord invariants,
3. **Zero-oracle active committee boundary sampling** along singular manifolds (8× oracle query reduction),
4. **Iterative neuro-symbolic feature construction & candidate inheritance** (`PySR` / `PSRN` with 60 s Miles Cranmer tuning + trust-region least-squares polish), **outward-rounded IEEE-754 binary32 interval certification** (`±4 ULP`, `eps_safe = 1e-4`), and cross-repository symbolic memory.

Across all **32 physical kernels**, our certified closed forms **surpass even the verbatim loops' overall continuum accuracy (107.03 vs. 89.17 dB)** at **22.6× lower geometric-mean ALU cost** with **100% binary32 pole safety**, strictly outperforming every symbolic and classical baseline across all 8 domains and all 32 tasks:
- **Regime I (21 discretization-limited loops + 2 GLSL FP32-overflow rescues = 71.9%):** **36.9×** geometric-mean ALU cut while *improving* mean 32-bit continuum accuracy over verbatim loops by **+47 dB** (62.62 → 109.83 dB).
- **Regime II (8 over-iterated loops + 1 exact algebraic control):** **8.0×** ALU compression at **106.20 dB** mean fidelity, while automatically flagging the already-exact Fresnel control as do-not-replace.

## Code-to-Formula Distillation Examples

<p align="center">
  <img src="assets/code_to_formula_demo.png" width="100%" alt="Three verbatim HTML loops distilled into certified closed-form surrogates and drop-in code">
</p>

## Main Benchmark Summary (32 Kernels, 8 Domains)

`PySR+Φ` uses Miles Cranmer's recommended PySR 2.7.3 configuration (`populations=31`, `population_size=33`, `ncycles_per_iteration=550`, `maxsize=26`, `precision=64`, **60 s per kernel**) on our exact same verified invariants $\Phi$ and envelopes $\Psi$.

| Domain / Regime | Loop ALU | Ours ALU | ALU Cut | Loop32 (dB) | Classical (dB) | Raw SR (dB) | PySR+$\Phi$ 60s (dB) | LLM-SR (dB) | Ours FP32 (dB) | Binary32 Safe |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wave Dispersion | 832.2 | 34.0 | 25.4× | 154.66 | 53.68 | 35.58 | 62.35 | 43.94 | **94.06** | 100% |
| Drag Ballistics | 3,182.0 | 81.8 | 26.9× | 51.47 | 59.67 | 29.45 | 51.97 | 54.48 | **91.40** | 100% |
| Interface Optics | 73.2 | 37.8 | 1.7× | 90.53 | 55.37 | 30.67 | 58.86 | 39.83 | **88.08** | 100% |
| Orbital Fresnel | 1,358.0 | 41.8 | 10.1× | 126.72 | 63.75 | 51.33 | 64.68 | 46.24 | **128.29** | 100% |
| Atmospheric Sky | 720.0 | 66.0 | 10.4× | 54.71 | 69.22 | 32.78 | 74.97 | 45.65 | **131.75** | 100% |
| Thermal Planck | 3,043.5 | 27.2 | 90.0× | 103.98 | 44.03 | 58.27 | 83.86 | 78.94 | **108.78** | 100% |
| Photon Geodesics | 4,200.0 | 27.5 | 150.8× | 44.84 | 56.75 | 52.14 | 83.43 | 53.79 | **102.00** | 100% |
| Ocean Spectra | 20,899.2 | 77.2 | 40.3× | 112.18 | 22.19 | 40.13 | 86.48 | 57.65 | **111.92** | 100% |
| *Regime I: Discretized (21)* | *6,221.1* | *49.4* | *38.7×* | *62.62* | *55.82* | *43.20* | *75.10* | *55.19* | ***109.83*** | *100%* |
| *Regime I: GLSL Ovf. (2)* | *663.5* | *26.5* | *22.4×* | *NaN* | *59.87* | *43.31* | *65.61* | *45.92* | ***110.50*** | *100%* |
| *Regime II: Converged (8)* | *654.1* | *57.0* | *8.0×* | *150.28* | *46.12* | *38.17* | *64.02* | *49.43* | ***106.20*** | *100%* |
| *Regime II: Exact Control (1)* | *30.0* | *26.0* | *1.2×* | *157.76* | *37.73* | *22.39* | *45.95* | *35.88* | ***48.12*** | *100%* |
| **Overall (32 Kernels)** | **4,288.5** | **49.2** | **22.6×** | **89.17** | **53.08** | **41.29** | **70.83** *(75% safe)* | **52.56** | **107.03** | **100%** |

## Quickstart

```bash
git clone https://github.com/x66ccff/code-world-formulas.git
cd code-world-formulas
pip install -r requirements.txt
pytest tests/test_formulas.py
```

### Using Flagship Certified Closed Forms in Python

```python
import numpy as np
from src.formulas import (
    airy_wave_number,
    snell_quartic_root,
    ozone_shell_chord,
    schwarzschild_deflection,
)
from src.worldloop_core import certify_interval_binary32

# Zero-transcendental Airy wave dispersion with exact O(x^{3/2}) shallow limit (935 -> 27 ALU, 92.74 dB)
k = airy_wave_number(omega=2.5, g=9.81, h=4.0)

# Single-radical exact-similarity underwater Snell refraction (transfers across eta in [1.10, 2.42])
r = snell_quartic_root(R=3.0, H=1.2, D=0.8, eta=1.333)

# Cancellation-free spherical ozone optical depth (transfers zero-shot to Mars & Titan)
tau_mars = ozone_shell_chord(h_obs=10.0, mu=0.05, h_oz=20.0, dh=10.0, RE=3389.5)

# Exact-limit Schwarzschild photon deflection locking Bozza SDL & Einstein 2/beta (4,480 -> 25 ALU, 86.89 dB)
dphi = schwarzschild_deflection(beta=2.65)
```

### Running Benchmarks, Binary32 Certification & Live Verification

```bash
# Run binary32 interval certification & out-of-box extrapolation suite
python benchmarks/run_v2_math_cert_ood.py

# Run 60s Miles Cranmer PySR+Phi baseline, AAA, Chebyshev, Load-Time LUT & Herbie comparisons
python benchmarks/run_killer_baselines_v2.py
python benchmarks/run_pysr_cranmer60s_v2.py --timeout 60

# Run component removal, zero-oracle active committee sampling & 16-pair memory transfer ablations
python benchmarks/run_ablation_suite_v2.py

# Run live JavaScript & headless WebGL2 HDR verification
node benchmarks/run_live_dropin.js
python benchmarks/run_live_v2_verify.py
```

## Repository Structure

```text
code-world-formulas/
├── assets/                   # Overview and verbatim code-to-formula figures
├── benchmarks/               # 8-domain suites, 60s PySR/AAA/LUT/Herbie baselines, multi-round boost scripts & WebGL2 checks
├── data/                     # 32-kernel manifest, 3,183-world & N=100 audit summaries, certified results JSONs
├── src/
│   ├── formulas.py           # NumPy float32/float64 implementations of exact-asymptotics flagship surrogates
│   └── worldloop_core.py     # ALU cost model, Delta-Gamma screening, & binary32 interval certification
└── tests/
    └── test_formulas.py      # Accuracy, exact-limit OOD, float32 parity, & binary32 certificate unit tests
```

## Citation

If you find this work useful, please cite:

```bibtex
@article{ruan2026codeworldformulas,
  title         = {Discovering Efficient Formulas from Code World Models},
  author        = {Ruan, Kai and Sun, Hao},
  journal       = {arXiv preprint arXiv:2612.47064},
  year          = {2026},
  eprint        = {2612.47064},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.47064}
}
```
