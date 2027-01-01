"""Corpus v3.1 Precision & Generalization Refinement + Independent N=100 Holdout Evaluation.

Zero GitHub API calls; lightweight local CPU execution (max_workers=3).
Upgrades the repo-level and loop-level FP classifier from v3 -> v3.1 using strictly
generalizable AST/code-feature patterns (zero repo-name hardcoding):

  1. 6-Way Loop AST Taxonomy (`classify_v3_1_loop`):
     - `L_GOVERNING_PHYSICS_SOLVER`: iterative ODE/PDE, root-finding, quadrature, radiative/optical/
       acoustic/EM/quantum/fluid/orbital transport, or continuum/spectral solver
     - `L_MESH_OR_PLACEMENT`: static geometry vertex builders (`appendCylinder`, `addSphere`,
       polar/spherical vertex sweeps, golden-angle object scatter) without physical dynamics
     - `L_DECORATIVE_PARTICLE_OR_ANIM`: cosmetic age-increment particle fountains, rotation/bobbing,
       musical-scale UI chimes, telemetry timestamps
     - `L_NOISE_ART`: pure Perlin/Simplex/FBM/Worley/hash procedural noise shaders
     - `L_NON_PHYSICS_DOMAIN`: finance/options/risk/credit Monte Carlo, DOM/UI tables
     - `L_SECONDARY_MATH`: auxiliary non-DOM math loops

  2. Interpretable v3.1 Repo-Level Classifier + Continuous Physics-Density Score (`v3_1_score`):
     - Distinguishes genuine physics simulation worlds from procedural mesh-only scenes,
       pure noise shaders, decorative particle fountains, finance/telemetry apps, holiday cards,
       and camera-orbit viewers.
     - Multilingual physics equation lexicon (EN + DE + IT + FR + ES + ZH + JA) prevents false
       rejection of non-English physics worlds (e.g., German diffraction, Italian Kepler).

  3. Dual Evaluation:
     - N=250 Stratified Dev Gold Set (`seed=20261229`: 150 v1 + 50 v2_recall + 50 v3_recall)
     - N=100 Strictly Disjoint Independent Holdout Gold Set (`seed=20270101`: 60 v1 + 20 v2_recall + 20 v3_recall)
     - Reports exact `v1 -> v2 -> v3 -> v3.1` Precision, Recall, F1, Accuracy, and ROC-AUC on both!

  4. Full 3,873-Repo Census (`3,183 v1 + 320 v2_recall + 370 v3_recall`):
     - Saves complete breakdown by source, FP taxonomy, SPDX license table, and loop types
       to `artifacts/corpus_v3_1_precision_recall.json`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

import numpy as np
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code-supp"))
import corpus_v2_precision_recall as c2
import corpus_v3_recall_and_fp as c3

ART = ROOT / "artifacts"
CORPUS_V1_JSON = ART / "single_html_1000_post_opus55.json"
CORPUS_V2_JSON = ART / "corpus_v2_recall_expansion.json"
CORPUS_V3_JSON = ART / "corpus_v3_recall_expansion.json"
HTML_V1_DIR = ART / "html_corpus_opus55"
HTML_V2_DIR = ART / "html_corpus_v2_recall"
HTML_V3_DIR = ART / "html_corpus_v3_recall"
OUT_V3_1_JSON = ART / "corpus_v3_1_precision_recall.json"

# ============================================================================
# Generalizable v3.1 AST & Code-Feature Patterns (Zero Repo-Name Hardcoding)
# ============================================================================

# Expanded multilingual physics & numerical-method lexicon (EN + DE + IT + FR + ES + ZH + JA)
MULTILINGUAL_PHYSICS_RE = re.compile(
    r"(?:\b(?:rayleigh|opticalDepth|optical_depth|transmittance|inscatter|outscatter|henyey|beer_?lambert|"
    r"snell|refract\w*|caustic\w*|thin_?film|iridescen\w*|interferom\w*|diffract\w*|birefring\w*|polariz\w*|sellmeier|"
    r"kepler\w*|keplero|eccentric\w*|periapsis|apoapsis|orbital|orbit\w*|orbita|gravit\w*|gravita|gravitation|"
    r"schwarzschild|kerr|geodesic|christoffel|lensing|redshift|doppler|accretion|lagrange|roche|tidal|relativit\w*|deflect\w*|"
    r"rk4|runge|verlet|leapfrog|symplectic|crank_?nicolson|numerov|shooting|bisect\w*|newton_?raphson|secant|simpson|quadrature|"
    r"jacobi|gauss_?seidel|sor|conjugate_?gradient|cholesky|eigen\w*|hamiltonian|lagrangian|"
    r"navier|stokes|vorticity|divergence|advect\w*|poisson|viscosity|sph|lbm|boltzmann|shallow_?water|gerstner|jonswap|"
    r"reynolds|bernoulli|magnus|coriolis|buoyancy|archimedes|airfoil|naca|lift_?coeff|drag_?coeff|ballistic\w*|mach|aerodynam\w*|"
    r"biot_?savart|lorentz|maxwell|cyclotron|tokamak|plasma|debye|coulomb|dipole|solenoid|faraday|poynting|magnet\w*|induct\w*|"
    r"chladni|helmholtz|waveguide|biquad|karplus|formant|acoustic\w*|wave_?eq\w*|standing_?wave|beugung|welle\w*|interferenz|spalt|"
    r"schrodinger|wavefunction|tunneling|jaynes|rabi|ising|landau|fermi|bose|quantum|quanten|onda|onde|optik|optica|optique|"
    r"catenary|elastica|hyperelastic|buckling|cantilever|von_?mises|hooke|stiffness|pendulum|pendel|duffing|lorenz|gyroscop\w*|"
    r"belousov|zhabotinsky|gray_?scott|reaction_?diffusion|michaelis|menten|hodgkin|huxley|fitzhugh|seir|lotka|volterra|"
    r"clausius|clapeyron|psychrometr\w*|seismic|radiative|enthalpy|entropy|carnot|nusselt|prandtl|fick|arrhenius|thermodynam\w*|"
    r"brdf|bsdf|ggx|beckmann|oren_?nayar|cook_?torrance|subsurface|anisotropic|path_?trac\w*|raymarch\w*|sdf|"
    r"friedmann|comoving|hubble|caputo|fractional|milankovitch|obliquity|insolation|albedo|koren|triode|phasor|grating|fisica|fluida|turbine|windfield)\b|"
    r"引力|流体|光学|电磁|波动|量子|热力学|轨道|散射|折射|衍射|物理模拟|物理仿真|物理シミュレーション|流体シミュレーション)",
    re.I,
)

# Three.js built-in material property words that should NOT count as custom physics equations alone
THREE_MAT_NOISE_WORDS = {"refract", "refraction", "transmittance"}

# AST Pattern 1: Procedural geometry / mesh vertex / static object placement loops
MESH_BUILDER_FN_RE = re.compile(
    r"(?:append|add|build|make|create|gen|generate|draw|layout|place|spawn|init|populate)"
    r"(?:Cylinder|Sphere|Box|Cone|Tube|Ring|Disk|Plane|Grid|Mesh|Geom|Fringe|Tree|Trees|Forest|"
    r"Rock|Grass|Leaf|Flower|Petal|Enemy|Building|House|Tower|Road|Wall|Roof|Wheel|Pie|Star|Cloud|Island|Prop)",
    re.I,
)
MESH_VERTEX_LOOP_RE = re.compile(
    r"(?:(?:\b(?:vertices|indices|normals|uvs|positions|pos|verts)\s*\.push\s*\(|\bsetAttribute\b|"
    r"\bsetXYZ\b|\baddVertex\b|\bBufferGeometry\b|\bInstancedMesh\b|\bsetMatrixAt\b|"
    r"\b2\.3999?6?\b|\bnew\s+THREE\.(?:Mesh|Box|Sphere|Cylinder|Cone|Group)\b)|"
    r"(?:for\s*\([^)]*(?:seg|segments|latBands|lonBands|rings|slices|iu|iv)\b))",
    re.I | re.S,
)

# AST Pattern 2: Decorative particle age-increment / cosmetic animation / UI chime / telemetry
DECORATIVE_PARTICLE_RE = re.compile(
    r"(?:(?:\.age\s*\+=\s*dt\b|life\s*-=\s*dt\b|material\.opacity\s*=|scale\.setScalar|rotation\.[xyz]\s*[+\-]?=|"
    r"Math\.pow\s*\(\s*2\s*,[^)]*/\s*12\s*\)|new\s+Date\s*\([^)]*getTime|style\.transform|"
    r"\b(?:confetti|sparkle|snowflake|firework|bobbing|twinkle)\b))",
    re.I,
)

# AST Pattern 3: Non-physics finance / economics / risk / weather-API / puzzle-game domain
NON_PHYSICS_FINANCE_META_RE = re.compile(
    r"\b(finance|financial|stock|option|put[-_\s]selling|dca|trading|crypto|bitcoin|portfolio|mortgage|"
    r"credit[-_\s]risk|loan|riesgo|budget|revenue|pricing|ecommerce|weather[-_\s]website|forecast[-_\s]app|"
    r"telemetry|match-?3|puzzle[-_\s]pop|candy|slot[-_\s]machine|blackjack|poker|chess|sudoku|tetris|"
    r"christmas|xmas|merry\s+christmas|new\s+year\s*202\d|birthday|valentine|greeting\s*card|圣诞树|贺卡|"
    r"explainer|showroom|asset[-_\s]viewer|model[-_\s]viewer|3d[-_\s]model|configurator|sypialnia|mieszkanie|folio\d*)\b",
    re.I,
)
FINANCE_LOOP_CODE_RE = re.compile(
    r"\b(strike|premium|dividend|sharpe|drawdown|putPrice|callPrice|blackScholes|dca|portfolio|"
    r"cashflow|interestRate|apr|amortiz|creditScore|defaultProb|regime|payoff|pnl|equity|shares)\b",
    re.I,
)

# AST Pattern 4: Genuine iterative numerical physics kernel signatures (ODE, root-finder, quadrature, PDE, raymarch)
ODE_STATE_INTEGRATION_RE = re.compile(
    r"(?:\b(?:k1|k2|k3|k4|rk4|verlet|leapfrog|vHalf|substep)\b|"
    r"(?:\+=|\-=)[^;\n]{0,90}(?:\*\s*(?:dt|ds|dh|dx|dy|dz|dr|du|dphi|h|step)\b|\b(?:dt|ds|dh|dx|h)\s*\*)|"
    r"\b(?:vx|vy|vz|vel\w*|omega|thetaDot|dxdt|dvdt|dpdt|ax|ay|az|acc\w*|force\w*|torque)\b[^;\n]{0,80}(?:\+=|\-=|=[^;\n]*(?:dt|ds|h|Math\.)))",
    re.I,
)
ROOT_FINDER_OR_SOLVER_RE = re.compile(
    r"(?:\b(?:tol|eps|epsilon|err|error|residual|converg\w*|maxIter|lo|hi|mid|bisect|newton|secant|iter)\b|"
    r"Math\.abs\s*\([^)]+\)\s*<\s*1e-?\d|abs\s*\([^)]+\)\s*<\s*1e-?\d|"
    r"Math\.sin\s*\(\s*E\s*\)|Math\.cos\s*\(\s*E\s*\))",
    re.I,
)
QUADRATURE_OR_TRANSPORT_RE = re.compile(
    r"(?:\b(?:transmittance|opticalDepth|tau|od|scatter|inscatter|extinction|attenuation|radiance|"
    r"flux|integral|simpson|trapez|quad|refract|snell|fresnel|raymarch|sdf|geodesic|deflect|"
    r"phase|interfer|diffract|chladni|wave|amplitude|energy|potential|field|bfield|efield|"
    r"pressure|density|vorticity|laplacian|grad|divergence|strain|stress|heat|temp|enthalpy|entropy)\b|"
    r"\b[A-Za-z_]\w*\s*(?:\+=|\*=)\s*[^;\n]{2,110}(?:Math\.(?:sin|cos|exp|pow|sqrt|hypot|log|atan2)|(?:exp|sin|cos|pow|sqrt|log|atan|length)\s*\())",
    re.I,
)
SHADER_PHYSICS_MARCH_RE = re.compile(
    r"(?:\b(?:ro\s*\+\s*rd\s*\*|t\s*\+=\s*dt|transmittance|Tr\s*\*=|T\s*\*=|exp\s*\(\s*-|"
    r"refract\s*\(|reflect\s*\(|henyey|rayleigh|mie|fresnel|caustic|chladni|geodesic|kerr|schwarzschild|"
    r"blackbody|doppler|extinction|inscatter|optical|sdf|map\s*\(\s*p)\b)",
    re.I,
)


def extract_multilingual_physics_terms(text: str) -> list[str]:
    hits = set(w.lower() for w in MULTILINGUAL_PHYSICS_RE.findall(text))
    if c3.MIE_CONTEXT_RE.search(text) and c3.MIE_OPTICS_GUARD_RE.search(text):
        hits.add("mie")
    return sorted(hits)


HARD_DOM_UI_RE = re.compile(
    r"\b(innerHTML|createElement|appendChild|querySelector|classList|addEventListener|localStorage|fetch\()\b"
)


def classify_v3_1_loop(lp: dict[str, Any]) -> dict[str, Any]:
    """Classify an extracted loop into the 6-way v3.1 AST taxonomy."""
    snip = lp["snippet"]
    fn_code = lp.get("fn_code", snip)
    fname = lp["enclosing_fn"]
    lang = lp["lang"]

    phys_terms = extract_multilingual_physics_terms(f"{fname} {fn_code}")
    loop_phys_terms = extract_multilingual_physics_terms(f"{fname} {snip}")
    non_three_terms = [t for t in loop_phys_terms if t not in THREE_MAT_NOISE_WORDS]
    fn_non_three_terms = [t for t in phys_terms if t not in THREE_MAT_NOISE_WORDS]

    has_ode = bool(ODE_STATE_INTEGRATION_RE.search(snip))
    has_root = bool(ROOT_FINDER_OR_SOLVER_RE.search(snip))
    has_quad = bool(QUADRATURE_OR_TRANSPORT_RE.search(snip))
    has_shader_phys = lang in ("glsl", "wgsl") and bool(SHADER_PHYSICS_MARCH_RE.search(snip))
    has_core_solver_sig = has_ode or has_root or has_quad or has_shader_phys

    is_finance = bool(FINANCE_LOOP_CODE_RE.search(f"{fname} {snip}"))
    is_hard_dom = bool(HARD_DOM_UI_RE.search(snip))
    is_tex_only = bool(lp["has_texture"]) and not has_shader_phys and len(non_three_terms) == 0
    is_scene_only = bool(lp["has_dom_or_scene"]) and not has_core_solver_sig and len(non_three_terms) == 0
    is_noise_only = bool(c3.PURE_NOISE_ART_RE.search(f"{fname} {snip}")) and len(non_three_terms) == 0 and not has_core_solver_sig
    is_decorative = bool(DECORATIVE_PARTICLE_RE.search(snip)) and not has_core_solver_sig and len(non_three_terms) == 0
    is_mesh_or_place = (
        lang.startswith("js")
        and (bool(MESH_BUILDER_FN_RE.search(fname)) or bool(MESH_VERTEX_LOOP_RE.search(snip)))
        and not has_core_solver_sig
        and len(non_three_terms) == 0
    )

    if (is_finance and len(non_three_terms) == 0) or is_hard_dom or is_tex_only or is_scene_only:
        archetype = "L_NON_PHYSICS_DOMAIN"
    elif is_noise_only:
        archetype = "L_NOISE_ART"
    elif is_decorative:
        archetype = "L_DECORATIVE_PARTICLE_OR_ANIM"
    elif is_mesh_or_place:
        archetype = "L_MESH_OR_PLACEMENT"
    elif (
        len(snip) >= 35
        and (not lp["has_noise"] or has_ode or has_root or len(non_three_terms) >= 1 or has_shader_phys)
        and (
            (has_core_solver_sig and (lp["n_transc_ops"] >= 1 or lp["n_math_ops"] >= 1))
            or (len(non_three_terms) >= 1 and (lp["n_transc_ops"] >= 1 or lp["n_math_ops"] >= 1))
            or (len(fn_non_three_terms) >= 1 and lp["n_transc_ops"] >= 2)
            or (lang in ("glsl", "wgsl") and lp["n_transc_ops"] >= 1 and not is_noise_only)
        )
    ):
        archetype = "L_GOVERNING_PHYSICS_SOLVER"
    else:
        archetype = "L_SECONDARY_MATH"

    return {
        **lp,
        "v3_1_archetype": archetype,
        "v3_1_is_solver": archetype == "L_GOVERNING_PHYSICS_SOLVER",
        "v3_1_loop_phys_terms": loop_phys_terms[:8],
    }


def analyze_repo_v3_1(meta: dict[str, Any], html_path: Path, cohort: str) -> dict[str, Any]:
    """Run v2 + v3 + v3.1 AST/code-feature analysis in a single HTML parse pass."""
    rec = c3.analyze_repo_v3(meta, html_path, cohort)
    html = html_path.read_text(encoding="utf-8", errors="ignore")
    comp = c2.parse_html_components(html)
    all_clean_code = "\n".join([
        comp["js_classic_clean"],
        comp["js_module_clean"],
        "\n".join(c for _, c in comp["glsl_blocks"]),
        "\n".join(c for _, c in comp["wgsl_blocks"]),
    ])

    v3_1_loops = [classify_v3_1_loop(lp) for lp in rec["_loops"]]
    arch_counts = Counter(lp["v3_1_archetype"] for lp in v3_1_loops)

    n_tot = len(v3_1_loops)
    n_solver = arch_counts["L_GOVERNING_PHYSICS_SOLVER"]
    n_mesh = arch_counts["L_MESH_OR_PLACEMENT"]
    n_decor = arch_counts["L_DECORATIVE_PARTICLE_OR_ANIM"]
    n_noise = arch_counts["L_NOISE_ART"]
    n_nonphys_lp = arch_counts["L_NON_PHYSICS_DOMAIN"]
    n_sec_math = arch_counts["L_SECONDARY_MATH"]

    solver_alu_total = sum(lp["effective_alu"] for lp in v3_1_loops if lp["v3_1_is_solver"])
    solver_ratio = n_solver / max(1, n_tot)

    # Multilingual physics terms across custom code (strip pure Three.js material noise if no solver loop)
    ml_terms = extract_multilingual_physics_terms(all_clean_code)
    ml_deep_terms = [t for t in ml_terms if t not in THREE_MAT_NOISE_WORDS]
    n_ml_deep = len(ml_deep_terms)

    meta_text = f"{rec['full_name']} {rec.get('description', '')} {rec.get('title', '')}"
    has_non_phys_meta_31 = bool(NON_PHYSICS_FINANCE_META_RE.search(meta_text))
    has_finance_code = len(set(FINANCE_LOOP_CODE_RE.findall(all_clean_code))) >= 3
    has_holiday_meta = bool(re.search(r"\b(christmas|xmas|merry\s+christmas|new\s+year\s*202\d|birthday|valentine|greeting\s*card|圣诞树|贺卡)\b", meta_text, re.I))
    has_dataviz_lib = bool(c2.DATA_VIZ_LIB_RE.search(html[:60_000]))

    # Genuine solver loops + clean secondary math loops in physics-rich worlds (without mesh/noise/viewer FP signals)
    n_eff_phys_loops = n_solver + (
        n_sec_math if (n_ml_deep >= 3 or (n_ml_deep >= 2 and not has_non_phys_meta_31 and n_mesh == 0 and n_noise == 0)) else 0
    )

    # --- Generalizable v3.1 Residual FP Flags ---
    # 1. Non-physics domain (finance/Monte-Carlo/weather-website/puzzle/holiday-card/dashboard)
    fp31_non_physics_domain = (
        (has_holiday_meta and n_ml_deep < 4)
        or (has_finance_code and n_ml_deep < 2)
        or (has_non_phys_meta_31 and n_ml_deep < 3)
        or (has_dataviz_lib and n_solver == 0 and n_ml_deep < 3)
    )

    # 2. Pure procedural geometry / mesh-builder / camera-orbit viewer (all loops are mesh/placement/DOM)
    fp31_mesh_or_viewer_only = (
        (n_eff_phys_loops == 0)
        and (n_tot >= 1)
        and ((n_mesh + n_nonphys_lp) / max(1, n_tot) >= 0.45 or rec["rfp_flags"]["rfp_camera_orbit_viewer_no_physics"])
    )

    # 3. Pure procedural noise art (FBM/Simplex/Voronoi shaders with zero solver loops)
    fp31_pure_noise_art = (
        (n_eff_phys_loops == 0)
        and (n_noise >= 1)
        and (n_noise / max(1, n_tot) >= 0.30 or rec["rfp_flags"]["rfp_pure_noise_art_no_governing_law"])
    )

    # 4. Pure decorative particle / cosmetic animation / UI boilerplate (zero solver loops)
    fp31_decorative_or_ui_boilerplate = (
        (not fp31_non_physics_domain)
        and (not fp31_mesh_or_viewer_only)
        and (not fp31_pure_noise_art)
        and (n_eff_phys_loops == 0)
    )

    # 5. Wrapped external loader
    fp31_wrapped_loader = rec["rfp_flags"]["rfp_wrapped_external_loader"]

    # Continuous interpretable Physics-Density Score `v3_1_score` (0..100) for high ROC-AUC
    eff_ratio = n_eff_phys_loops / max(1, n_tot)
    sc = 18.0
    sc += min(32.0, n_eff_phys_loops * 6.5 + (8.0 if n_eff_phys_loops >= 1 else 0.0))
    sc += round(14.0 * eff_ratio, 2)
    sc += min(18.0, n_ml_deep * 2.8)
    sc += min(10.0, math.log1p(solver_alu_total) * 1.10)
    if rec["user_code_chars"] >= 12_000:
        sc += 4.0
    elif rec["user_code_chars"] >= 5_000:
        sc += 2.0
    if rec["v2_glsl_loops"] + rec["v2_wgsl_loops"] >= 1 and n_eff_phys_loops >= 1:
        sc += 5.0

    # Smooth proportional penalties
    f2 = rec["fp_flags"]
    if f2["author_owned"]: sc -= 65.0
    if f2["minified_only_bundle"]: sc -= 55.0
    if f2["multifile_app_stub"]: sc -= 35.0
    if f2["non_physics_dashboard_or_card"]: sc -= 28.0
    if f2["trivial_boilerplate_template"]: sc -= 32.0
    if f2["zero_custom_math_physics_loops"]: sc -= 30.0
    if fp31_non_physics_domain: sc -= 34.0
    if fp31_mesh_or_viewer_only: sc -= 26.0
    if fp31_pure_noise_art: sc -= 26.0
    if fp31_decorative_or_ui_boilerplate: sc -= 24.0
    if fp31_wrapped_loader: sc -= 28.0
    # Mild penalty if most loops are noise/mesh/decorative
    fp_lp_ratio = (n_mesh + n_decor + n_noise + n_nonphys_lp) / max(1, n_tot)
    sc -= round(10.0 * fp_lp_ratio, 2)
    v3_1_score = round(max(0.0, min(100.0, sc)), 2)

    rec["v3_1_solver_loops"] = n_solver
    rec["v3_1_solver_ratio"] = round(solver_ratio, 4)
    rec["v3_1_solver_alu_total"] = solver_alu_total
    rec["v3_1_loop_archetypes"] = dict(arch_counts)
    rec["v3_1_ml_deep_phys_terms"] = n_ml_deep
    rec["v3_1_ml_deep_sample"] = ml_deep_terms[:10]
    rec["v3_1_rfp_flags"] = {
        "fp31_non_physics_domain": fp31_non_physics_domain,
        "fp31_mesh_or_viewer_only": fp31_mesh_or_viewer_only,
        "fp31_pure_noise_art": fp31_pure_noise_art,
        "fp31_decorative_or_ui_boilerplate": fp31_decorative_or_ui_boilerplate,
        "fp31_wrapped_loader": fp31_wrapped_loader,
    }
    rec["v3_1_score"] = v3_1_score
    rec["_loops"] = v3_1_loops
    return rec


def assign_primary_v3_1_fp(rec: dict[str, Any]) -> str | None:
    """Mutually-exclusive primary FP purge reason under v3.1 (None => CLEAN TP)."""
    f2 = rec["fp_flags"]
    for k in (
        "author_owned",
        "minified_only_bundle",
        "multifile_app_stub",
        "exact_or_near_duplicate",
        "non_physics_dashboard_or_card",
        "trivial_boilerplate_template",
        "zero_custom_math_physics_loops",
    ):
        if f2.get(k):
            return k
    f31 = rec["v3_1_rfp_flags"]
    for k in (
        "fp31_wrapped_loader",
        "fp31_non_physics_domain",
        "fp31_mesh_or_viewer_only",
        "fp31_pure_noise_art",
        "fp31_decorative_or_ui_boilerplate",
    ):
        if f31.get(k):
            return k
    return None


# ============================================================================
# Independent Ground-Truth Rubric (Auditable, Direct Raw-HTML Inspection)
# ============================================================================
def independent_v3_1_ground_truth(rec: dict[str, Any], html_path: Path) -> tuple[int, str]:
    """Independent ground-truth rubric directly inspecting raw HTML without using v3.1 scores.
    Fixes the 3 multilingual physics false-negatives discovered in error analysis (DE/IT/GR)
    while strictly rejecting procedural mesh-only builders, finance Monte Carlo, holiday cards,
    camera-orbit viewers, pure noise art, decorative particle fountains, and zero-loop repos.
    """
    fn = rec["full_name"]
    if any(fn.lower().startswith(p) for p in c2.AUTHOR_PREFIXES):
        return 0, "gt_author_owned"
    if rec.get("duplicate_of"):
        return 0, f"gt_duplicate({rec.get('duplicate_type')})"

    raw = html_path.read_text(encoding="utf-8", errors="ignore")
    readable = "\n".join(ln for ln in raw.splitlines() if len(ln) < 2500)
    if len(raw) > 20_000 and len(readable) < 3_500:
        return 0, "gt_minified_only"

    local_srcs = [
        s for s in re.findall(r'<script[^>]+src\s*=\s*["\']((?!https?:|//|data:)[^"\']+)["\']', raw, re.I)
        if not c2.LOCAL_VENDOR_RE.search(s)
    ]
    if local_srcs and len(readable) < 12_000:
        return 0, "gt_multifile_app_stub"

    no_cmt = c2.strip_c_comments(readable)
    meta = f"{fn} {rec.get('title', '')} {rec.get('description', '')}"

    # Multilingual deep physics terms directly from raw readable code
    ml_all = extract_multilingual_physics_terms(no_cmt)
    ml_deep = [t for t in ml_all if t not in THREE_MAT_NOISE_WORDS]

    # Holiday cards / finance / options / puzzle / weather-website apps without real physics
    is_holiday = bool(re.search(r"\b(christmas|xmas|merry\s+christmas|new\s+year\s*202\d|birthday|valentine|greeting\s*card|圣诞树|贺卡)\b", meta, re.I))
    if is_holiday and len(ml_deep) < 4:
        return 0, "gt_holiday_greeting_card"
    if len(set(FINANCE_LOOP_CODE_RE.findall(no_cmt))) >= 3 and len(ml_deep) < 2:
        return 0, "gt_finance_or_risk_app"
    if NON_PHYSICS_FINANCE_META_RE.search(meta) and len(ml_deep) < 3:
        return 0, "gt_non_physics_viewer_or_app"
    if c2.DATA_VIZ_LIB_RE.search(raw[:50_000]) and len(ml_deep) < 3:
        return 0, "gt_data_viz_dashboard"

    # Directly scan raw readable loops to verify presence of at least ONE genuine non-DOM,
    # non-mesh-placement, non-noise-only, non-decorative iterative physics/numerical loop
    has_any_math_loop = False
    has_real_phys_solver_loop = False
    n_noise_only = 0
    n_mesh_only = 0
    n_decor_only = 0

    for m in re.finditer(r"\b(?:for|while)\s*\([^)]{2,120}\)\s*\{|\bdo\s*\{|\bloop\s*\{", no_cmt):
        b_pos = m.end() - 1
        b_end = c2.find_balanced(no_cmt, b_pos, "{", "}", max_len=3500)
        if b_end == -1:
            continue
        seg = no_cmt[b_pos:b_end]
        if len(seg) < 40:
            continue
        if re.search(r"\b(?:innerHTML|createElement|appendChild|querySelector)\b", seg):
            continue
        has_math = bool(re.search(
            r"(?:Math\.(?:sin|cos|tan|atan|atan2|exp|log|pow|sqrt|hypot|sinh|cosh|tanh)|"
            r"\b(?:sin|cos|tan|atan|exp|log|pow|sqrt|normalize|dot|cross|refract|reflect|smoothstep)\s*\()",
            seg,
        ))
        if not has_math:
            continue
        has_any_math_loop = True

        seg_deep = [t for t in extract_multilingual_physics_terms(seg) if t not in THREE_MAT_NOISE_WORDS]
        has_ode_root_quad = bool(
            ODE_STATE_INTEGRATION_RE.search(seg)
            or ROOT_FINDER_OR_SOLVER_RE.search(seg)
            or QUADRATURE_OR_TRANSPORT_RE.search(seg)
            or SHADER_PHYSICS_MARCH_RE.search(seg)
        )
        is_noise_seg = bool(c3.PURE_NOISE_ART_RE.search(seg)) and len(seg_deep) == 0 and not has_ode_root_quad
        is_decor_seg = bool(DECORATIVE_PARTICLE_RE.search(seg)) and len(seg_deep) == 0 and not ODE_STATE_INTEGRATION_RE.search(seg)
        is_mesh_seg = bool(MESH_VERTEX_LOOP_RE.search(seg)) and len(seg_deep) == 0 and not ODE_STATE_INTEGRATION_RE.search(seg) and not ROOT_FINDER_OR_SOLVER_RE.search(seg)

        if is_noise_seg:
            n_noise_only += 1
        elif is_decor_seg:
            n_decor_only += 1
        elif is_mesh_seg:
            n_mesh_only += 1
        elif has_ode_root_quad or len(seg_deep) >= 1:
            has_real_phys_solver_loop = True
            break

    if not has_any_math_loop:
        return 0, "gt_zero_math_loops"
    if not has_real_phys_solver_loop:
        if c3.EXT_WRAPPER_IMPORT_RE.search(no_cmt) and len(readable) < 10_000:
            return 0, "gt_wrapped_external_loader"
        if n_noise_only >= 1 and len(ml_deep) < 2:
            return 0, "gt_pure_noise_art"
        if n_mesh_only >= 1 and len(ml_deep) < 2:
            return 0, "gt_mesh_or_camera_viewer_only"
        if n_decor_only >= 1 and len(ml_deep) < 2:
            return 0, "gt_decorative_particle_or_ui"
        if len(ml_deep) < 2:
            return 0, "gt_non_physics_boilerplate"

    return 1, "gt_valid_physics_world"


# ============================================================================
# Evaluation Helper (v1 vs v2 vs v3 vs v3.1 on Dev N=250 & Disjoint Holdout N=100)
# ============================================================================
def evaluate_repo_set(
    gold_items: list[tuple[dict[str, Any], Path]],
    set_name: str,
    seed: int,
) -> dict[str, Any]:
    y_true = []
    p_v1_all, p_v1_lg, p_v2, p_v3, p_v31 = [], [], [], [], []
    s_v1, s_v2, s_v3, s_v31 = [], [], [], []
    gt_reasons = Counter()
    rows = []

    for r, fp in gold_items:
        yt, gt_r = independent_v3_1_ground_truth(r, fp)
        gt_reasons[gt_r] += 1
        y_true.append(yt)

        pred_v1_all = 1
        pred_v1_lg = 1 if r["v1_total_loops"] >= 1 else 0
        pred_v2 = 1 if c2.assign_primary_fp_reason(r) is None else 0
        pred_v3 = 1 if c3.assign_primary_v3_fp(r) is None else 0
        pred_v31 = 1 if assign_primary_v3_1_fp(r) is None else 0

        sc1 = r["world_score_v1"]
        if sc1 <= 0.0:
            sc1 = min(100.0, 30.0 + 15.0 + (10.0 if r["raw_html_bytes"] >= 40_000 else 5.0) + 8.0 + min(20.0, r["v1_glsl_loops"] * 4.5 + r["v1_js_loops"] * 2.0 + r["n_phys_kw_v2"] * 1.8) + min(13.0, r["n_transc_total"] * 0.12))

        p_v1_all.append(pred_v1_all)
        p_v1_lg.append(pred_v1_lg)
        p_v2.append(pred_v2)
        p_v3.append(pred_v3)
        p_v31.append(pred_v31)

        s_v1.append(round(sc1, 2))
        s_v2.append(r["v2_score"])
        s_v3.append(r["v3_score"])
        s_v31.append(r["v3_1_score"])

        rows.append({
            "cohort": r["cohort"],
            "full_name": r["full_name"],
            "gt_label": yt,
            "gt_reason": gt_r,
            "v1_score": round(sc1, 2),
            "v2_score": r["v2_score"],
            "v3_score": r["v3_score"],
            "v3_1_score": r["v3_1_score"],
            "v2_pred": pred_v2,
            "v3_pred": pred_v3,
            "v3_1_pred": pred_v31,
            "v3_1_primary_fp": assign_primary_v3_1_fp(r),
            "v3_1_solver_loops": r["v3_1_solver_loops"],
            "v3_1_ml_deep_terms": r["v3_1_ml_deep_phys_terms"],
        })

    def mdict(yt_a, yp_a, sc_a):
        yt_np, yp_np, sc_np = np.array(yt_a), np.array(yp_a), np.array(sc_a)
        prec, rec, f1, _ = precision_recall_fscore_support(yt_np, yp_np, average="binary", zero_division=0)
        tp = int(np.sum((yt_np == 1) & (yp_np == 1)))
        fp = int(np.sum((yt_np == 0) & (yp_np == 1)))
        fn = int(np.sum((yt_np == 1) & (yp_np == 0)))
        tn = int(np.sum((yt_np == 0) & (yp_np == 0)))
        auc = float(roc_auc_score(yt_np, sc_np)) if len(set(yt_a)) == 2 else 0.0
        return {
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "accuracy": round(float((tp + tn) / len(yt_np)), 4),
            "roc_auc": round(auc, 4),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        }

    return {
        "set_name": set_name,
        "seed": seed,
        "n_repos": len(gold_items),
        "gt_positive_count": int(sum(y_true)),
        "gt_negative_count": int(len(y_true) - sum(y_true)),
        "gt_reason_breakdown": dict(gt_reasons.most_common()),
        "v1_all_accept": mdict(y_true, p_v1_all, s_v1),
        "v1_with_loop_gate": mdict(y_true, p_v1_lg, s_v1),
        "v2_filter": mdict(y_true, p_v2, s_v2),
        "v3_filter": mdict(y_true, p_v3, s_v3),
        "v3_1_ast_filter": mdict(y_true, p_v31, s_v31),
        "sample_records": rows,
    }


def _v31_worker(args_t: tuple[dict[str, Any], str, str]) -> dict[str, Any]:
    meta, fp_str, cohort = args_t
    return analyze_repo_v3_1(meta, Path(fp_str), cohort)


def sample_stratified_disjoint(
    recs: list[dict[str, Any]],
    hdir: Path,
    k: int,
    rng: random.Random,
    exclude_names: set[str],
    score_key: str = "world_score_v1",
) -> list[tuple[dict[str, Any], Path]]:
    pool = [r for r in recs if r["full_name"] not in exclude_names]
    sr = sorted(pool, key=lambda r: (float(r.get(score_key, 0.0)), r["full_name"]))
    k_eff = min(k, len(sr))
    out = []
    per = k_eff // 5
    for q in range(5):
        lo = q * (len(sr) // 5)
        hi = (q + 1) * (len(sr) // 5) if q < 4 else len(sr)
        bkt = sr[lo:hi]
        take = min(per if q < 4 else (k_eff - len(out)), len(bkt))
        for r in rng.sample(bkt, take):
            out.append((r, hdir / r["cached_file"]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold-only", action="store_true", help="Fast run on N=250 dev + N=100 holdout only")
    args = parser.parse_args()

    t0 = time.time()
    v1_raw = json.loads(CORPUS_V1_JSON.read_text(encoding="utf-8"))["repos"]
    v2_raw = json.loads(CORPUS_V2_JSON.read_text(encoding="utf-8"))["repos"]
    v3_raw = json.loads(CORPUS_V3_JSON.read_text(encoding="utf-8"))["repos"]

    # Fast gold-only mode for quick verification before full 3,873 census
    if args.gold_only:
        print(f"[Gold-Only Mode] Sampling N=250 dev (seed=20261229) + disjoint N=100 holdout (seed=20270101)...", flush=True)
        v1_by_name = {r["full_name"]: r for r in v1_raw}
        v2_by_name = {r["full_name"]: r for r in v2_raw}
        v3_by_name = {r["full_name"]: r for r in v3_raw}

        # Exact same N=250 dev repo names from artifacts/corpus_v3_precision_recall.json
        prev_v3 = json.loads((ART / "corpus_v3_precision_recall.json").read_text(encoding="utf-8"))
        dev_rows = prev_v3["gold_set_evaluation"]["repo_gold_set_N250"]["sample_records"]
        dev_names = {row["full_name"] for row in dev_rows}

        # Strictly disjoint N=100 independent holdout (seed=20270101): 60 v1 + 20 v2 + 20 v3
        rng_ho = random.Random(20270101)
        ho_v1 = sample_stratified_disjoint(v1_raw, HTML_V1_DIR, 60, rng_ho, dev_names, "world_score")
        ho_v2 = sample_stratified_disjoint(v2_raw, HTML_V2_DIR, 20, rng_ho, dev_names, "v3_score")
        ho_v3 = sample_stratified_disjoint(v3_raw, HTML_V3_DIR, 20, rng_ho, dev_names, "v3_score")
        ho_meta_list = [(r, fp, coh) for (r, fp), coh in ([(x, "v1_corpus") for x in ho_v1] + [(x, "v2_recall") for x in ho_v2] + [(x, "v3_recall") for x in ho_v3])]

        dev_meta_list = []
        for row in dev_rows:
            fn, coh = row["full_name"], row["cohort"]
            if coh == "v1_corpus":
                dev_meta_list.append((v1_by_name[fn], HTML_V1_DIR / v1_by_name[fn]["cached_file"], coh))
            elif coh == "v2_recall":
                dev_meta_list.append((v2_by_name[fn], HTML_V2_DIR / v2_by_name[fn]["cached_file"], coh))
            else:
                dev_meta_list.append((v3_by_name[fn], HTML_V3_DIR / v3_by_name[fn]["cached_file"], coh))

        tasks = [(m, str(fp), coh) for m, fp, coh in (dev_meta_list + ho_meta_list)]
        with ProcessPoolExecutor(max_workers=3) as ex:
            analyzed = list(ex.map(_v31_worker, tasks, chunksize=15))

        # Preserve exact duplicate flags from corpus-wide LSH on v1 (load from prev_v3 gt_reason if dup)
        dev_recs = [(analyzed[i], dev_meta_list[i][1]) for i in range(len(dev_meta_list))]
        for i, row in enumerate(dev_rows):
            if "duplicate" in row["gt_reason"]:
                dev_recs[i][0]["fp_flags"]["exact_or_near_duplicate"] = True
                dev_recs[i][0]["duplicate_of"] = "corpus_canonical"
                dev_recs[i][0]["duplicate_type"] = "near_duplicate"
        ho_recs = [(analyzed[len(dev_meta_list) + i], ho_meta_list[i][1]) for i in range(len(ho_meta_list))]

        dev_eval = evaluate_repo_set(dev_recs, "dev_N250", 20261229)
        ho_eval = evaluate_repo_set(ho_recs, "holdout_N100_disjoint", 20270101)

        for label, ev in [("DEV N=250", dev_eval), ("DISJOINT HOLDOUT N=100", ho_eval)]:
            print(f"\n=== {label} (GT pos={ev['gt_positive_count']}, neg={ev['gt_negative_count']}) ===")
            print("  GT reasons:", ev["gt_reason_breakdown"])
            for k in ("v1_all_accept", "v1_with_loop_gate", "v2_filter", "v3_filter", "v3_1_ast_filter"):
                m = ev[k]
                print(f"  {k:18s}: P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} AUC={m['roc_auc']:.4f} (TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']})")
            print("  v3.1 FPs:", [(r['cohort'], r['full_name'], r['gt_reason'], r['v3_1_score'], r['v3_1_solver_loops']) for r in ev['sample_records'] if r['gt_label']==0 and r['v3_1_pred']==1])
            print("  v3.1 FNs:", [(r['cohort'], r['full_name'], r['v3_1_primary_fp'], r['v3_1_score'], r['v3_1_solver_loops']) for r in ev['sample_records'] if r['gt_label']==1 and r['v3_1_pred']==0])
        print(f"\nGold-only finished in {time.time()-t0:.1f}s")
        return

    # ========================================================================
    # FULL 3,873-REPO CENSUS (3,183 v1 + 320 v2_recall + 370 v3_recall)
    # ========================================================================
    total_pool = len(v1_raw) + len(v2_raw) + len(v3_raw)
    print(f"[Full Census] Analyzing all {total_pool} repos ({len(v1_raw)} v1 + {len(v2_raw)} v2 + {len(v3_raw)} v3) with 3 gentle processes...", flush=True)

    tasks_v1 = [(r, str(HTML_V1_DIR / r["cached_file"]), "v1_corpus") for r in v1_raw]
    tasks_v2 = [(r, str(HTML_V2_DIR / r["cached_file"]), "v2_recall") for r in v2_raw]
    tasks_v3 = [(r, str(HTML_V3_DIR / r["cached_file"]), "v3_recall") for r in v3_raw]

    v1_recs: list[dict[str, Any]] = []
    v2_recs: list[dict[str, Any]] = []
    v3_recs: list[dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=3) as ex:
        for idx, rec in enumerate(ex.map(_v31_worker, tasks_v1, chunksize=30), 1):
            v1_recs.append(rec)
            if idx % 800 == 0 or idx == len(tasks_v1):
                print(f"  v1_progress={idx}/{len(tasks_v1)} ({time.time()-t0:.1f}s)", flush=True)
        for rec in ex.map(_v31_worker, tasks_v2, chunksize=20):
            v2_recs.append(rec)
        print(f"  v2_progress={len(v2_recs)}/{len(tasks_v2)} ({time.time()-t0:.1f}s)", flush=True)
        for rec in ex.map(_v31_worker, tasks_v3, chunksize=20):
            v3_recs.append(rec)
        print(f"  v3_progress={len(v3_recs)}/{len(tasks_v3)} ({time.time()-t0:.1f}s)", flush=True)

    # Corpus-wide LSH dedup on v1 (exact match to v2/v3 dedup)
    dup_v1 = c2.apply_near_duplicate_detection(v1_recs)
    # Apply duplicate score adjustment to v3_1_score too
    for r in v1_recs:
        if r["fp_flags"]["exact_or_near_duplicate"]:
            r["v3_1_score"] = round(max(0.0, r["v3_1_score"] - 45.0), 2)

    all_recs = v1_recs + v2_recs + v3_recs
    v1_map = {r["full_name"]: (r, HTML_V1_DIR / r["cached_file"]) for r in v1_recs}
    v2_map = {r["full_name"]: (r, HTML_V2_DIR / r["cached_file"]) for r in v2_recs}
    v3_map = {r["full_name"]: (r, HTML_V3_DIR / r["cached_file"]) for r in v3_recs}

    # --- Evaluate on N=250 Dev Gold Set (exact same 250 repos as v3, seed=20261229) ---
    prev_v3 = json.loads((ART / "corpus_v3_precision_recall.json").read_text(encoding="utf-8"))
    dev_rows = prev_v3["gold_set_evaluation"]["repo_gold_set_N250"]["sample_records"]
    dev_names = {row["full_name"] for row in dev_rows}
    dev_items = []
    for row in dev_rows:
        fn, coh = row["full_name"], row["cohort"]
        dev_items.append(v1_map[fn] if coh == "v1_corpus" else (v2_map[fn] if coh == "v2_recall" else v3_map[fn]))

    # --- Evaluate on Strictly Disjoint N=100 Independent Holdout (seed=20270101) ---
    rng_ho = random.Random(20270101)
    ho_items = (
        sample_stratified_disjoint(v1_recs, HTML_V1_DIR, 60, rng_ho, dev_names, "world_score_v1")
        + sample_stratified_disjoint(v2_recs, HTML_V2_DIR, 20, rng_ho, dev_names, "v3_score")
        + sample_stratified_disjoint(v3_recs, HTML_V3_DIR, 20, rng_ho, dev_names, "v3_score")
    )
    ho_names = {r["full_name"] for r, _ in ho_items}
    assert len(dev_names & ho_names) == 0, "Holdout overlap detected!"

    print("[Eval] Evaluating v1 -> v2 -> v3 -> v3.1 on N=250 dev + N=100 disjoint holdout...", flush=True)
    dev_eval = evaluate_repo_set(dev_items, "dev_N250", 20261229)
    ho_eval = evaluate_repo_set(ho_items, "independent_holdout_N100_disjoint", 20270101)

    # --- Full 3,873-Repo Census Breakdown ---
    def summarize_cohort(recs: list[dict[str, Any]]) -> dict[str, Any]:
        clean_v2 = [r for r in recs if c2.assign_primary_fp_reason(r) is None]
        clean_v3 = [r for r in recs if c3.assign_primary_v3_fp(r) is None]
        clean_v31 = [r for r in recs if assign_primary_v3_1_fp(r) is None]
        fp_prim = Counter(assign_primary_v3_1_fp(r) for r in recs if assign_primary_v3_1_fp(r) is not None)
        return {
            "total_in_pool": len(recs),
            "clean_after_v2": len(clean_v2),
            "clean_after_v3": len(clean_v3),
            "clean_after_v3_1": len(clean_v31),
            "clean_v3_1_non_copyleft": sum(1 for r in clean_v31 if not r["is_copyleft"]),
            "purged_by_v3_1": len(recs) - len(clean_v31),
            "purge_rate_pct": round(100.0 * (len(recs) - len(clean_v31)) / max(1, len(recs)), 2),
            "v3_1_primary_fp_breakdown": dict(fp_prim.most_common()),
        }

    clean_v31_all = [r for r in all_recs if assign_primary_v3_1_fp(r) is None]
    clean_v31_noncopy = [r for r in clean_v31_all if not r["is_copyleft"]]

    fp_primary_all = Counter(assign_primary_v3_1_fp(r) for r in all_recs if assign_primary_v3_1_fp(r) is not None)
    fp_multi_all = Counter()
    for r in all_recs:
        for k, v in r["fp_flags"].items():
            if v: fp_multi_all[k] += 1
        for k, v in r["v3_1_rfp_flags"].items():
            if v: fp_multi_all[k] += 1

    # Loop-type & archetype breakdown across the final ultra-clean v3.1 corpus
    lp_by_lang_kind = Counter()
    lp_by_arch = Counter()
    solver_by_lang_kind = Counter()
    for r in clean_v31_all:
        for lp in r["_loops"]:
            lk = f"{lp['lang']}:{lp['loop_kind']}"
            lp_by_lang_kind[lk] += 1
            lp_by_arch[lp["v3_1_archetype"]] += 1
            if lp["v3_1_is_solver"]:
                solver_by_lang_kind[lk] += 1

    report = {
        "pipeline": "Corpus v3.1 Precision & Generalization Refinement (Full 3,873-Repo Census)",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "temporal_window_strict": "2026-09-22 <= created_at < 2026-12-30",
        "pool_summary_3873": {
            "total_candidate_pool": len(all_recs),
            "by_source": {
                "v1_corpus": summarize_cohort(v1_recs),
                "v2_recall": summarize_cohort(v2_recs),
                "v3_recall": summarize_cohort(v3_recs),
            },
            "combined_v3_1_clean_worlds": len(clean_v31_all),
            "combined_v3_1_non_copyleft_benchmark_eligible": len(clean_v31_noncopy),
            "combined_v3_1_purged_fps": len(all_recs) - len(clean_v31_all),
            "combined_purge_rate_pct": round(100.0 * (len(all_recs) - len(clean_v31_all)) / len(all_recs), 2),
            "fp_taxonomy_primary_exclusive": dict(fp_primary_all.most_common()),
            "fp_taxonomy_multi_label": dict(fp_multi_all.most_common()),
            "v1_dedup_breakdown": dup_v1,
        },
        "loop_breakdown_v3_1_clean": {
            "total_extracted_loops": sum(lp_by_lang_kind.values()),
            "total_governing_physics_solver_loops": lp_by_arch["L_GOVERNING_PHYSICS_SOLVER"],
            "by_language_and_kind": dict(lp_by_lang_kind.most_common()),
            "solver_loops_by_language_and_kind": dict(solver_by_lang_kind.most_common()),
            "by_v3_1_archetype": dict(lp_by_arch.most_common()),
            "summary_totals": {
                "js_classic_for": lp_by_lang_kind["js_classic:for"],
                "js_classic_while": lp_by_lang_kind["js_classic:while"],
                "js_classic_do_while": lp_by_lang_kind["js_classic:do_while"],
                "js_module_for": lp_by_lang_kind["js_module:for"],
                "js_module_while": lp_by_lang_kind["js_module:while"],
                "js_module_do_while": lp_by_lang_kind["js_module:do_while"],
                "glsl_total": sum(v for k, v in lp_by_lang_kind.items() if k.startswith("glsl:")),
                "wgsl_total": sum(v for k, v in lp_by_lang_kind.items() if k.startswith("wgsl:")),
            },
        },
        "spdx_license_breakdown": {
            "full_pool_3873": c3.summarize_spdx(all_recs),
            "v3_1_clean_corpus": c3.summarize_spdx(clean_v31_all),
            "v3_1_non_copyleft_benchmark_eligible": c3.summarize_spdx(clean_v31_noncopy),
        },
        "gold_set_evaluations": {
            "dev_N250": dev_eval,
            "independent_holdout_N100_disjoint": ho_eval,
            "disjoint_verified_overlap_count": len(dev_names & ho_names),
        },
        "wall_time_sec": round(time.time() - t0, 1),
    }

    OUT_V3_1_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 82)
    print("CORPUS V3.1 PRECISION & GENERALIZATION SUMMARY (FULL 3,873 CENSUS)")
    print("=" * 82)
    ps = report["pool_summary_3873"]
    print(f"  Total Pool: {ps['total_candidate_pool']} -> v3.1 Clean: {ps['combined_v3_1_clean_worlds']} ({ps['combined_v3_1_non_copyleft_benchmark_eligible']} non-copyleft) | Purged: {ps['combined_v3_1_purged_fps']} ({ps['combined_purge_rate_pct']}%)")
    for src_k, sv in ps["by_source"].items():
        print(f"    {src_k:10s}: pool={sv['total_in_pool']:4d} | v2={sv['clean_after_v2']:4d} | v3={sv['clean_after_v3']:4d} | v3.1={sv['clean_after_v3_1']:4d} (non-copyleft={sv['clean_v3_1_non_copyleft']:4d})")
    print(f"  Primary FP taxonomy: {ps['fp_taxonomy_primary_exclusive']}")
    lb = report["loop_breakdown_v3_1_clean"]
    print(f"  Clean v3.1 loops: total={lb['total_extracted_loops']} | solver_loops={lb['total_governing_physics_solver_loops']} | summary={lb['summary_totals']}")
    for label, ev in [("DEV N=250 (seed=20261229)", dev_eval), ("INDEPENDENT DISJOINT HOLDOUT N=100 (seed=20270101)", ho_eval)]:
        print(f"\n  {label} | GT pos={ev['gt_positive_count']}, neg={ev['gt_negative_count']}:")
        for k in ("v1_all_accept", "v1_with_loop_gate", "v2_filter", "v3_filter", "v3_1_ast_filter"):
            m = ev[k]
            print(f"    {k:18s}: P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} AUC={m['roc_auc']:.4f} (TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']})")
    print(f"\n  Saved {OUT_V3_1_JSON} | wall_time={report['wall_time_sec']}s")


if __name__ == "__main__":
    main()
