# Discovering Efficient Formulas from Code World Models

[![arXiv](https://img.shields.io/badge/arXiv-2612.47064-b31b1b.svg)](https://arxiv.org/abs/2612.47064)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)

Official code, certified closed-form formulas, and benchmark suite for [**Discovering Efficient Formulas from Code World Models**](https://arxiv.org/abs/2612.47064) (Kai Ruan, Hao Sun).

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Method overview, ozone horizon fidelity, and 18-kernel cost-accuracy shift">
</p>

## Overview

Modern coding agents increasingly synthesize interactive 3D worlds, games, and procedural videos as standalone single-file HTML programs in Three.js, WebGL2, and GLSL. Without external asset textures or precomputed lookup tables, these code world models fall back to coarse runtime loops (Newton iteration, spherical ray marching, Planck sums, and fixed-step ODE integrators) that inflate ALU cost and introduce discretization artifacts.

We distill executable simulation loops from **3,183 standalone single-HTML repositories** into compact, 32-bit-stable closed-form physical laws by combining:

1. **Continuum reference synthesis** from extracted simulation loops,
2. **Non-parametric k-NN sufficiency verification** of dimensionless and cancellation-free coordinate invariants,
3. **Active minimax boundary sampling** along curved singular manifolds,
4. **Symbolic regression with outward-rounded interval pole certification** and cross-repository symbolic memory.

Across **32 physical kernels in 8 domains**, our discovered closed forms reduce geometric-mean hardware ALU cost by **23.3x** while reaching **76.74 dB** mean 32-bit continuum PSNR, surpassing the original finite-step loops in continuum accuracy on over half of all tasks and achieving **100% pole safety**.

## Code-to-Formula Distillation Examples

<p align="center">
  <img src="assets/code_to_formula_demo.png" width="100%" alt="Three real HTML loop to closed-form formula and drop-in code examples">
</p>

## Main Benchmark Summary (32 Kernels, 8 Domains)

| Physical Domain | Loop ALU | Ours ALU | ALU Cut | Classical (dB) | Raw SR (dB) | LLM-SR (dB) | Ours FP32 (dB) | Pole-Safe |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wave Dispersion | 832.2 | 42.5 | 20.7x | 47.91 | 35.58 | 43.94 | **66.00** | 100% |
| Interface Optics | 73.2 | 37.2 | 1.8x | 55.38 | 30.67 | 39.83 | **63.64** | 100% |
| Atmospheric Sky | 720.0 | 89.0 | 8.6x | 69.22 | 32.78 | 45.65 | **96.23** | 100% |
| Thermal Planck | 3,043.5 | 27.0 | 91.7x | 44.03 | 58.27 | **78.94** | 78.82 | 100% |
| Photon Geodesics | 4,200.0 | 25.5 | 167.8x | 56.75 | 52.15 | 53.80 | **79.54** | 100% |
| Ocean Spectra | 20,899.2 | 65.0 | 47.8x | 22.19 | 40.13 | 57.65 | **94.58** | 100% |
| Drag Ballistics | 3,182.0 | 58.0 | 38.0x | 59.67 | 29.45 | 54.48 | **65.49** | 100% |
| Orbital Fresnel | 1,358.0 | 43.0 | 10.0x | 63.75 | 51.33 | 46.24 | **69.63** | 100% |
| **Overall (32 Kernels)** | **4,288.5** | **48.4** | **23.3x** | **52.36** | **41.29** | **52.56** | **76.74** | **100%** |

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

# Zero-transcendental Airy wave dispersion (935 ALU -> 32 ALU)
k = airy_wave_number(omega=2.5, g=9.81, h=4.0)

# Single-radical Lie-invariant underwater Snell refraction (zero-shot across media)
r = snell_quartic_root(R=3.0, H=1.2, D=0.8, eta=1.333)

# Cancellation-free spherical ozone optical depth (transfers zero-shot to Mars)
tau_mars = ozone_shell_chord(h_obs=10.0, mu=0.05, h_oz=20.0, dh=10.0, RE=3389.5)

# Strong-field Schwarzschild photon deflection (4,480 ALU -> 22 ALU)
dphi = schwarzschild_deflection(beta=2.65)
```

### Running Domain Benchmarks & Live Runtime Verification

```bash
# Run any of the 8 physical domain benchmark families (F1..F8)
python benchmarks/run_family_F1.py

# Run mechanism ablations (sufficiency, active boundary sampling, symbolic memory)
python benchmarks/run_ablations.py

# Run standalone JavaScript / V8 drop-in speed benchmarks (requires Node.js)
node benchmarks/run_live_dropin.js
```

## Repository Structure

```text
code-world-formulas/
├── assets/                   # Overview and code-to-formula showcase figures
├── benchmarks/               # 8-domain benchmark runners, ablations, & live JS/render verification
├── data/                     # 32-kernel manifest, 3,183-world summary, & aggregated benchmark metrics
├── src/
│   ├── formulas.py           # Ready-to-use NumPy implementations of flagship certified closed forms
│   └── worldloop_core.py     # ALU cost model, k-NN sufficiency test, & interval pole certification
└── tests/
    └── test_formulas.py      # Accuracy, float32 parity, pole-safety, & OOD transfer unit tests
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
