# Discovering Efficient Formulas from Code World Models

[![arXiv](https://img.shields.io/badge/arXiv-2612.47064-b31b1b.svg)](https://arxiv.org/abs/2612.47064)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)

Official code, single-precision certified closed-form surrogates, purified corpus summaries, and 32-loop multi-physics benchmark for [**Discovering Efficient Formulas from Code World Models**](https://arxiv.org/abs/2612.47064) (Kai Ruan, Hao Sun).

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Continuum-grounded distillation overview, ozone horizon fidelity, and 19-loop Regime I cost-accuracy shift">
</p>

## Overview

Interactive 3D worlds, physical simulations, and procedural scenes are increasingly shipped as standalone HTML programs in Three.js, WebGL2, WebGPU, and JavaScript. Without precomputed lookup textures, these code world models evaluate radiative transfer, optics, aerodynamics, plasma transport, and quantum mechanics directly at runtime—falling back to iterative loops (ray marches, linear panel solves, root finders, and long trajectory integrators) that inflate arithmetic cost and introduce horizon banding, lensing distortion, and integration drift.

We present a neuro-symbolic agent (implemented with **Gemini 4 Neon** inside the **Antigravity** harness alongside **PySR** and **PSRN**) that distills compact, verified single-precision closed-form expressions directly from executable world code:

1. **AST corpus purification & prior-art screening:** **3,811** verified standalone worlds curated from **4,974** repositories (created before December 2026) via a frozen four-stage syntax-tree classifier (`97.9%` Dev / `97.4%` Holdout precision; `0.989` out-of-cohort AUC; `1,295` permissive open-source worlds; `22,516` governing physics solvers), yielding **32 completely independent physical solver loops** across **30 distinct repositories** (zero shared-loop pairs, `24/32` under explicit MIT, BSD-3-Clause, or Apache-2.0 licenses, screened against prior closed-form literature).
2. **Continuum oracle synthesis & coordinate screening:** Converged double-precision continuum solvers paired with nearest-neighbor variance analysis (the Delta test, `100%` separation across all 32 loops).
3. **Zero-oracle active committee sampling:** Disagreement-driven boundary refinement along singular manifolds.
4. **Single-precision interval certification & symbolic memory:** Outward-rounded 24-bit single-precision interval bounds (`±4 ULP`, `eps_safe = 1e-4`) guaranteeing pole-free, overflow-free `highp float` execution, plus cross-repository structural transfer (`p < 10^-10`).

Across all **32 independent solver loops**, a fixed display-fidelity threshold (`80 dB`) separates two operating regimes:
- **Regime I (19 discretization-limited loops):** **157.4×** geometric-mean ALU cut while *improving* mean single-precision continuum accuracy by **+80.5 dB** (`44.64 → 125.17 dB`, fresh-seed `124.82 dB`).
- **Regime II (13 over-iterated solvers):** **416.3×** geometric-mean ALU compression cleanly above display tolerance (`128.42 dB`, fresh-seed `128.34 dB`).
- **Overall (32 independent loops):** **233.7×** geometric-mean ALU cut (`29,650 → 127 ALU`), **126.49 dB** mean FP32 PSNR (**126.25 dB** untouched fresh-seed), **100% numerical safety**, and **100.80 dB** mean true out-of-box extrapolation across 28 kernels (vs. `39.42 dB` for high-degree Chebyshev tensors and `28.63 dB` for clamped LUTs).

## Code-to-Formula Distillation Examples

<p align="center">
  <img src="assets/code_to_formula_demo.png" width="100%" alt="Three verbatim HTML simulation loops distilled into compact closed-form surrogates and drop-in code">
</p>

## Main Benchmark Summary (32 Independent Loops, 8 Domains)

Every candidate is selected strictly on a disjoint validation split before held-out test (`FP32`) and untouched fresh-seed (`Fresh`) evaluation. `Cheb-H` and `LUT` are fitted generously inside the same base invariants $\Phi_0$.

| Group | Domain / Regime | Loop ALU | Ours ALU | ALU Cut | Loop32 (dB) | Classical (dB) | PySR+$\Phi_0$ (dB) | Cheb-H (dB) | LUT (dB) | Ours FP32 / Fresh (dB) | Safe |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Optics | Radiative Sky | 3,724 | 94 | 39.4× | 32.05 | 44.68 | 76.36 | 99.21 | 74.71 | **120.52 / 120.21** | 100% |
| Optics | Optics & Kerr | 2,232 | 96 | 23.4× | 79.86 | 50.24 | 59.73 | 60.61 | 65.14 | **124.25 / 124.00** | 100% |
| Mechanics | Waves & Ascent | 38,586 | 115 | 334.9× | 99.91 | 29.16 | 57.46 | 58.23 | 64.36 | **117.85 / 118.02** | 100% |
| Mechanics | Aero & Propulsion | 44,192 | 147 | 301.5× | 113.96 | 21.86 | 47.80 | 101.16 | 72.33 | **124.53 / 124.28** | 100% |
| Microphysics | Quantum & StatMech | 8,136 | 130 | 62.8× | 88.57 | 19.41 | 48.03 | 59.84 | 68.23 | **131.88 / 131.66** | 100% |
| Microphysics | Photonics, Ion & QED | 114,959 | 208 | 553.0× | 88.61 | 21.30 | 54.61 | 73.37 | 68.23 | **137.78 / 137.54** | 100% |
| Macrophysics | Plasma, Climate & Astro | 332,881 | 130 | 2,551× | 66.58 | 26.94 | 56.68 | 94.19 | 78.92 | **128.26 / 127.12** | 100% |
| Macrophysics | Circuits, Bio & Audio | 135,335 | 125 | 1,080× | 77.58 | 29.05 | 51.81 | 90.14 | 80.61 | **126.88 / 127.13** | 100% |
| *Regimes* | *Regime I (19)* | *20,479* | *130* | *157.4×* | *44.64* | *32.68* | *55.71* | *81.98* | *73.11* | ***125.17 / 124.82*** | *100%* |
| *Regimes* | *Regime II (13)* | *50,920* | *122* | *416.3×* | *133.88* | *26.90* | *57.81* | *76.10* | *69.31* | ***128.42 / 128.34*** | *100%* |
| **Overall** | **All 32 Loops** | **29,650** | **127** | **233.7×** | **80.89** | **30.33** | **56.56** | **79.59** | **71.57** | **126.49 / 126.25** | **100%** |

## Live Browser Verification (10 Unmodified Worlds)

Patched directly into ten unmodified standalone worlds (3 WebGL2 hardware-timed GPU worlds + 7 JavaScript CPU physics engines), all worlds execute with zero NaN, Inf, or WebGL errors:

- **WebGL2 GPU passes:** Ocean Sky (MIT) **11.7×** kernel / **5.67×** full-frame speedup (`89.0 dB` sRGB parity), Caustic Volume **3.95×** kernel / **1.75×** full (`0%` differing pixels), Sky Islands **1.24×** kernel / **1.17×** full (`88.5 dB`).
- **JavaScript CPU engines:** Ion Stopping (MIT) **38,269×** kernel / **2,366×** full, Rocket Launch **15,097×** / **10,241×**, Plasma Explorer **8,098×** / **372.2×**, Orbital Precession (MIT) **5,973×** / **50.5×**, Airfoil (MIT) **902.5×** / **109.8×**, Climate Sim **554.1×** / **252.6×**, Quantum Scattering (BSD) **266.5×** / **177.3×**.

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

# Grazing Snell quartic surrogate (87 -> 58 ALU, 124.57 dB in-box, 160.33 dB grazing OOD)
r = grazing_snell_quartic_v2(R=3.0, H=1.2, D=0.8, eta=1.333)

# Cancellation-free spherical ozone optical depth (260 -> 76 ALU, 126.85 dB; transfers to Mars & Titan)
tau_mars = ozone_shell_chord(h_obs=10.0, mu=0.05, h_oz=20.0, dh=10.0, RE=3389.5)
```

## Repository Structure

```text
code-world-formulas/
├── assets/                   # arXiv v2 overview, corpus landscape, and code-to-formula figures
├── benchmarks/               # AST purifier, 32-loop v2 aggregator, ablations, live WebGL2/JS checks & baseline suites
├── data/
│   ├── master_v2_32_independent.json  # Complete arXiv v2 32-loop results, baselines, OOD & certificates
│   ├── license_list_32.json           # 32-loop repository provenance, open-source licenses & domain boxes
│   ├── corpus_v2_3811_summary.json    # Frozen AST purification (Dev 250 / Holdout 100 / OOC 100) & 3,811-world census
│   ├── ablations_v2.json              # 32-loop Delta-test, active sampling, component removal & 12-pair memory transfer
│   └── live_10_worlds_v2.json         # Hardware-timed WebGL2 GPU & JS CPU profiling across 10 live worlds
├── src/
│   ├── formulas.py           # Float32/float64 implementations of certified closed-form surrogates
│   └── worldloop_core.py     # ALU cost model, Delta-test screen & outward-rounded single-precision interval certifier
└── tests/
    └── test_formulas.py      # Accuracy, asymptotics, OOD transfer & single-precision interval certificate tests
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
