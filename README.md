# Discovering Efficient Formulas from Code World Models

[![arXiv](https://img.shields.io/badge/arXiv-2612.47064-b31b1b.svg)](https://arxiv.org/abs/2612.47064)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)

Official code, pure native single-precision certified closed-form surrogates, purified corpus summaries, demo video, and 32-loop multi-physics benchmark for [**Discovering Efficient Formulas from Code World Models**](https://arxiv.org/abs/2612.47064) (Kai Ruan, Hao Sun).

## Demo Video (1080p · 60fps)

<p align="center">
  <a href="https://github.com/x66ccff/code-world-formulas/raw/main/assets/demo_video.mp4">
    <img src="assets/demo_cover.png" width="100%" alt="Watch the 54-second 1080p 60fps Demo Video — Discovering Efficient Formulas from Code World Models">
  </a>
</p>

> **Watch / Download:** [`assets/demo_video.mp4`](assets/demo_video.mp4) (`1920×1080`, `60 fps`, `54 s`, H.264 + AAC) — click the cover image above or [download directly](https://github.com/x66ccff/code-world-formulas/raw/main/assets/demo_video.mp4).

## Overview

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Continuum-grounded distillation overview, ozone horizon fidelity, and 17-loop Regime I cost-accuracy shift">
</p>

Interactive 3D worlds, physical simulations, and procedural scenes are increasingly shipped as standalone HTML programs in Three.js, WebGL2, WebGPU, and JavaScript. Without precomputed lookup textures, these code world models evaluate radiative transfer, optics, aerodynamics, plasma transport, and quantum mechanics directly at runtime—falling back to iterative loops (ray marches, linear panel solves, root finders, and long trajectory integrators) that inflate arithmetic cost and introduce horizon banding, lensing distortion, and integration drift.

We present a neuro-symbolic agent (implemented with **Gemini 4 Neon** inside the **Antigravity** harness alongside **PySR** and **PSRN**) that distills compact, verified single-precision closed-form expressions directly from executable world code:

1. **AST corpus purification & prior-art screening:** **6,807** verified standalone worlds curated from **7,971** repositories via a frozen syntax-tree classifier (`0.975` Auto / `0.968` Adjudicated ROC-AUC across six disjoint cohorts totaling `N = 750` audited worlds, `DeLong p < 10^-4`; **`61.04%`** explicit permissive open-source licenses; **`136,742`** loops and **`61,455`** governing physics solvers), yielding **32 completely independent physical solver loops** across **30 distinct repositories** (`30/32 = 93.75%` under explicit MIT, BSD-3-Clause, or Apache-2.0 licenses, screened against prior closed-form literature, plus an extended pool of **85 certified closed-form laws**).
2. **Continuum oracle synthesis & coordinate screening:** Converged double-precision continuum solvers paired with nearest-neighbor variance analysis (the Delta test, `100%` separation across all 32 loops).
3. **Zero-oracle active committee sampling:** Disagreement-driven boundary refinement along curved singular manifolds.
4. **Pure native single-precision interval certification & symbolic memory:** Outward-rounded 24-bit single-precision interval bounds (`±4 ULP`, `eps_safe = 1e-4`) guaranteeing pole-free, overflow-free `highp float` execution with **zero** double-float/Dekker emulation, plus cross-repository structural transfer (`p < 10^-10`).

Across all **32 independent solver loops**, a fixed display-fidelity threshold (`80 dB`) separates two operating regimes:
- **Regime I (17 discretization-limited loops):** **75.9×** geometric-mean ALU cut while *improving* mean single-precision continuum accuracy by **+105.3 dB** (`43.56 → 148.86 dB`, fresh-seed `148.72 dB`).
- **Regime II (15 over-iterated solvers):** **277.6×** geometric-mean ALU compression while still surpassing the verbatim loops (`129.99 → 149.30 dB`, fresh-seed `149.46 dB`).
- **Overall (32 independent loops):** **139.4×** geometric-mean (**182.8×** median) ALU cut (`32,454 → 233 ALU`), **149.07 dB** mean pure native single-precision PSNR (**149.07 dB** untouched fresh-seed — `0.00 dB` generalization gap, sitting within **`3.88 dB`** of the exact **`152.95 dB`** single-precision hardware quantization ceiling!), **`32/32 >= 140.41 dB`** in-box floor, **`32/32`** undefeated sweep over every approximation baseline, **`100%`** numerical safety, and **`137.63 dB`** paired true out-of-distribution extrapolation (`32/32 >= 100.88 dB` floor vs. `30.13 dB` for high-degree Chebyshev tensors — a **`+107.50 dB`** margin!).

## Code-to-Formula Distillation Examples

<p align="center">
  <img src="assets/code_to_formula_demo.png" width="100%" alt="Verbatim HTML simulation loops distilled into compact closed-form surrogates and drop-in code">
</p>

## Main Benchmark Summary (32 Independent Loops, 8 Domains)

Every candidate is selected strictly on a disjoint validation split before held-out test (`FP32`) and untouched fresh-seed (`Fresh`) evaluation. `Cheb-H` and `LUT` are fitted generously inside the same base invariants $\Phi_0$.

| Code | Domain / Regime | Loop ALU | Ours ALU | ALU Cut | Loop32 (dB) | Classical (dB) | PySR+$\Phi_0$ (dB) | Cheb-H (dB) | LUT (dB) | Ours FP32 / Fresh (dB) | Safe |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D1 | Radiative Sky | 3,724 | 232 | 16.1× | 32.05 | 44.68 | 76.36 | 99.21 | 74.71 | **148.87 / 148.59** | 100% |
| D2 | Optics & Kerr | 2,232 | 167 | 13.4× | 79.86 | 50.24 | 59.73 | 60.61 | 65.14 | **146.92 / 147.90** | 100% |
| D3 | Waves, Fluids & Aerostats | 7,042 | 190 | 37.0× | 120.94 | 30.74 | 61.91 | 70.86 | 76.50 | **151.95 / 152.85** | 100% |
| D4 | Quantum & Materials | 12,945 | 275 | 47.1× | 78.51 | 19.38 | 47.30 | 58.18 | 60.77 | **149.62 / 149.13** | 100% |
| D5 | Aero, Prop. & Mechanics | 150,645 | 329 | 457.5× | 107.87 | 26.51 | 53.78 | 100.08 | 75.23 | **148.13 / 148.26** | 100% |
| D6 | Plasma, Gravity & Astro | 783,026 | 206 | 3,793× | 81.42 | 25.51 | 51.84 | 91.29 | 70.01 | **146.51 / 146.37** | 100% |
| D7 | Circuits, Control & Rel. | 78,978 | 215 | 368.2× | 83.09 | 26.98 | 61.06 | 66.00 | 60.71 | **150.42 / 150.15** | 100% |
| D8 | Photonics, Ion & QED | 174,325 | 292 | 596.9× | 88.89 | 20.50 | 55.93 | 80.44 | 72.78 | **150.11 / 149.28** | 100% |
| *Regimes* | *Regime I (17)* | *17,724* | *233* | *75.9×* | *43.56* | *34.83* | *58.19* | *79.25* | *69.91* | ***148.86 / 148.72*** | *100%* |
| *Regimes* | *Regime II (15)* | *64,417* | *232* | *277.6×* | *129.99* | *25.74* | *58.82* | *77.29* | *69.00* | ***149.30 / 149.46*** | *100%* |
| **Overall** | **All 32 Loops** | **32,454** | **233** | **139.4×** | **84.08** | **30.57** | **58.49** | **78.33** | **69.48** | **149.07 / 149.07** | **100%** |

## Live Browser Verification (10 Unmodified Worlds)

Patched directly into ten unmodified standalone worlds (3 WebGL2 hardware-timed GPU worlds + 7 JavaScript CPU physics engines), all worlds execute with zero NaN, Inf, or WebGL errors:

- **WebGL2 GPU passes (`1280×720`):** Ocean Sky (MIT) **7.31×** kernel / **4.61×** full-frame speedup (`89.0 dB` sRGB, `148.6 dB` continuum), Caustic Volume (MIT) **2.99×** kernel / **1.63×** full (`101.6 dB` sRGB, `149.5 dB` continuum), Sky Islands **1.53×** kernel / **1.38×** full (`88.5 dB` sRGB, `147.1 dB` continuum).
- **JavaScript CPU engines:** Ion Stopping (MIT) **23,648×** kernel / **2,522×** full (`152.3 dB`), GW Observatory (MIT) **9,097×** / **105.6×** (`147.0 dB`), Plasma Explorer **7,375×** / **381.6×** (`152.6 dB`), Orbital Precession (MIT) **2,618×** / **55.9×** (`146.1 dB`), Reliability Lab (MIT) **1,467×** / **116.1×** (`159.7 dB`), Airfoil Bench (MIT) **487.3×** / **99.5×** (`155.6 dB`), Quantum Scattering (BSD-3) **155.5×** / **122.6×** (`150.5 dB`).

## Quickstart

```bash
git clone https://github.com/x66ccff/code-world-formulas.git
cd code-world-formulas
pip install -r requirements.txt
pytest tests/test_formulas.py
```

### Using Certified Closed Forms in Python

```python
import numpy as np
from src.formulas import (
    grazing_snell_quartic_v2,
    ozone_shell_chord,
    airy_wave_number,
    schwarzschild_deflection,
)
from src.worldloop_core import certify_interval_binary32

# Grazing Snell quartic surrogate (compact native FP32, certified pole-free)
r = grazing_snell_quartic_v2(R=3.0, H=1.2, D=0.8, eta=1.333)

# Cancellation-free spherical ozone optical depth (transfers across Mars & Titan)
tau_mars = ozone_shell_chord(h_obs=10.0, mu=0.05, h_oz=20.0, dh=10.0, RE=3389.5)
```

## Repository Structure

```text
code-world-formulas/
├── assets/
│   ├── demo_video.mp4                 # 54s 1080p 60fps project demo video
│   ├── demo_cover.png                 # High-resolution video cover image
│   ├── overview.png                   # Continuum-grounded distillation overview figure
│   ├── corpus_landscape.png           # Purified standalone-world corpus landscape
│   └── code_to_formula_demo.png       # Verbatim HTML loops distilled to closed-form code
├── benchmarks/                        # AST purifier, aggregators, ablations, live WebGL2/JS checks & baselines
├── data/
│   ├── master_v12_32_independent.json # Complete 32-loop pure native-FP32 results, baselines, OOD & certificates
│   ├── fp32_hardware_ceilings_32.json # Exact 32/32 single-precision hardware quantization ceiling audit
│   ├── corpus_v32_6807_summary.json   # Frozen AST v4.0 corpus census (6,807 worlds / 61.04% permissive)
│   ├── corpus_v4_0_6cohort_750_audit.json # 6-cohort N=750 zero-leakage DeLong AUC audit
│   ├── live_10_worlds_v9.json         # Hardware-timed WebGL2 GPU & JS CPU profiling across 10 live worlds
│   └── ...                            # Prior arXiv v1/v2 snapshots preserved for reproducibility
├── src/
│   ├── formulas.py                    # Float32/float64 implementations of certified closed-form surrogates
│   └── worldloop_core.py              # ALU cost model, Delta-test screen & outward-rounded interval certifier
└── tests/
    └── test_formulas.py               # Accuracy, asymptotics, OOD transfer & interval certificate tests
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
