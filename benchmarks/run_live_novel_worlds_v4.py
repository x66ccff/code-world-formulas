"""
Wave-5/6 Live Real-World Drop-In Speedup & Visual Parity Suite (v4, Zero-PySR, 10 Worlds).

Upgrades v3 with Wave-5/5B/5C/5D/6A/6B certified champions AND adds 2 brand-new explicit MIT
live V8 worlds (W9: Simulaci-n-Orbital K10.2; W10: IonSil K10.5), measuring BOTH exact 2-decimal
`stub_frac_pct` AND `amdahl_implied_frac_pct`, exact `Scene dB` (Loop32 -> Ours32), 8-bit sRGB
PSNR / Gaussian SSIM visual parity, and 0 NaN / 0 Inf / 0 WebGL errors across 30 interleaved trials:

  W1:  ScottieFox/caustic-volume                    [GPU WebGL2 + V8] F2.1 Wave-1 Snell Quartic (58 ALU, 143.44 dB)
  W2:  StarKnightt/sky-islands                      [GPU WebGL2 + V8] F3.1 Spherical Ozone (76 ALU, 126.85 dB) + full sky
  W3:  VishwakVemuru/Airfoil_Bench (MIT)            [V8 + 2D Render]  UPGRADED Wave-5D K5.1 (111 ALU, 119.75 dB) + Wave-5B K5.2 (112 ALU, 107.43 dB)
  W4:  debo-flow/Schrodinger-Equation-Solver (BSD)  [V8]              K4.1 Yukawa s-wave (119 ALU, 145.73 dB) & K4.3 1D TFIM DQPT (223 ALU, 127.49 dB)
  W5:  mgobbim/Plasma-transport-Explorer-           [V8]              K6.1 + K6.2 Tokamak FOW Banana Width/Period (163+198 ALU, 120.42/114.75 dB)
  W6:  Dengeninoglu/earth-history-sim               [V8 + 2D Render]  K6.3 + K6.4 Budyko-Sellers Climate (60+60 ALU, 127.25/128.46 dB)
  W7:  neilbeckwith/rocket-launch-simulator         [V8]              UPGRADED Wave-5 K3.4 Stage-1 Gravity-Turn Ascent (211 ALU, 115.01 dB)
  W8:  JesusGalindez/threejs-ocean-simulator (MIT)  [GPU WebGL2 + V8] UPGRADED Wave-5 N22a (313 ALU, 121.92 dB) + Wave-5C N22b (312 ALU, 120.69 dB)
  W9:  hectorolivella23-cmyk/Simulaci-n-Orbital(MIT)[V8 + 2D Render]  NEW Wave-6A K10.2 Non-Newtonian Orbital Precession (104 ALU, 145.50 dB, 2,365x cut)
  W10: maxmudov19960917-blip/IonSil (MIT)           [V8 + 2D Render]  NEW Wave-6B K10.5 ZBL/Lindhard Inverse Ion Energy (114 ALU, 148.34 dB, 12,653x cut)

Outputs:
  artifacts/results_live_novel_v4.json
"""
from __future__ import annotations

import ast
import http.server
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
from numpy.polynomial.legendre import leggauss
import scipy
from scipy.ndimage import gaussian_filter
import sympy as sp

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
OUT_JSON = ART / "results_live_novel_v4.json"
N_TRIALS = 30


# ============================================================================
# Statistics, Amdahl Fraction, PSNR, Exact Wang et al. (2004) SSIM, HDR16, CIELAB
# ============================================================================
def stats_ms(samples: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(samples, dtype=np.float64)
    p25 = float(np.percentile(arr, 25))
    p50 = float(np.median(arr))
    p75 = float(np.percentile(arr, 75))
    return {
        "n_trials": int(len(arr)),
        "median_ms": round(p50, 5),
        "iqr_ms": round(p75 - p25, 5),
        "mean_ms": round(float(np.mean(arr)), 5),
        "std_ms": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 5),
        "p25_ms": round(p25, 5),
        "p75_ms": round(p75, 5),
        "min_ms": round(float(np.min(arr)), 5),
        "max_ms": round(float(np.max(arr)), 5),
    }


def speedup_summary(orig_ms: Sequence[float], ours_ms: Sequence[float]) -> Dict[str, float]:
    o = np.asarray(orig_ms, dtype=np.float64)
    c = np.asarray(ours_ms, dtype=np.float64)
    ratios = o / np.maximum(c, 1e-12)
    r25 = float(np.percentile(ratios, 25))
    r75 = float(np.percentile(ratios, 75))
    return {
        "speedup_median_x": round(float(np.median(o) / np.maximum(np.median(c), 1e-12)), 2),
        "speedup_paired_median_x": round(float(np.median(ratios)), 2),
        "speedup_paired_iqr_x": round(r75 - r25, 2),
        "speedup_mean_x": round(float(np.mean(o) / np.maximum(np.mean(c), 1e-12)), 2),
    }


def amdahl_implied_frac_pct(s_e2e: float, s_kern: float) -> float:
    """Exact Amdahl inversion: f = (1 - 1/S_e2e) / (1 - 1/S_kern) in percent (2 decimals)."""
    if s_kern is None or s_e2e is None or s_kern <= 1.0 + 1e-9 or s_e2e <= 0.0:
        return 0.0
    f = (1.0 - 1.0 / float(s_e2e)) / (1.0 - 1.0 / float(s_kern))
    return round(100.0 * f, 2)


def psnr_db(ref: np.ndarray, pred: np.ndarray, data_range: Optional[float] = None) -> float:
    r = np.asarray(ref, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    if data_range is None:
        data_range = float(np.max(r) - np.min(r))
        if data_range <= 1e-15:
            data_range = 1.0
    mse = float(np.mean((r - p) ** 2))
    if mse <= 1e-30:
        return 300.0
    return round(20.0 * math.log10(data_range / math.sqrt(mse)), 2)


def srgb8_psnr_db(srgb_ref: np.ndarray, srgb_pred: np.ndarray) -> Tuple[float, int, float]:
    u8_r = np.round(np.clip(srgb_ref, 0.0, 1.0) * 255.0).astype(np.float64)
    u8_p = np.round(np.clip(srgb_pred, 0.0, 1.0) * 255.0).astype(np.float64)
    diff = np.abs(u8_r - u8_p)
    mse = float(np.mean(diff ** 2))
    p_val = 300.0 if mse <= 1e-30 else round(20.0 * math.log10(255.0 / math.sqrt(mse)), 2)
    max_du8 = int(np.max(diff))
    pct_ge1 = round(100.0 * float(np.mean(np.max(diff, axis=-1) >= 1.0 if diff.ndim == 3 else diff >= 1.0)), 4)
    return p_val, max_du8, pct_ge1


def ssim_gaussian(img_ref: np.ndarray, img_pred: np.ndarray, data_range: float = 1.0, sigma: float = 1.5) -> float:
    """Exact Wang et al. (2004) Gaussian-windowed SSIM matching skimage defaults."""
    r = np.asarray(img_ref, dtype=np.float64)
    p = np.asarray(img_pred, dtype=np.float64)
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    def _ssim_2d(a: np.ndarray, b: np.ndarray) -> float:
        mu_a = gaussian_filter(a, sigma=sigma, truncate=3.5)
        mu_b = gaussian_filter(b, sigma=sigma, truncate=3.5)
        mu_a2 = mu_a * mu_a
        mu_b2 = mu_b * mu_b
        mu_ab = mu_a * mu_b
        sig_a2 = np.maximum(0.0, gaussian_filter(a * a, sigma=sigma, truncate=3.5) - mu_a2)
        sig_b2 = np.maximum(0.0, gaussian_filter(b * b, sigma=sigma, truncate=3.5) - mu_b2)
        sig_ab = gaussian_filter(a * b, sigma=sigma, truncate=3.5) - mu_ab
        num = (2.0 * mu_ab + C1) * (2.0 * sig_ab + C2)
        den = (mu_a2 + mu_b2 + C1) * (sig_a2 + sig_b2 + C2)
        smap = num / np.maximum(den, 1e-30)
        if smap.shape[0] > 12 and smap.shape[1] > 12:
            smap = smap[5:-5, 5:-5]
        return float(np.mean(smap))

    if r.ndim == 2:
        return round(_ssim_2d(r, p), 6)
    return round(float(np.mean([_ssim_2d(r[..., c], p[..., c]) for c in range(r.shape[-1])])), 6)


def hdr16_psnr_db(ref_hdr: np.ndarray, pred_hdr: np.ndarray) -> float:
    r = np.maximum(np.asarray(ref_hdr, dtype=np.float64), 0.0)
    p = np.maximum(np.asarray(pred_hdr, dtype=np.float64), 0.0)
    peak = max(float(np.max(r)), 1e-12)
    r16 = np.round(np.clip(r / peak, 0.0, 1.0) * 65535.0)
    p16 = np.round(np.clip(p / peak, 0.0, 1.0) * 65535.0)
    mse = float(np.mean((r16 - p16) ** 2))
    return 300.0 if mse <= 1e-30 else round(20.0 * math.log10(65535.0 / math.sqrt(mse)), 2)


def aces_tonemap_srgb(hdr: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    x = np.maximum(np.asarray(hdr, dtype=np.float64) * exposure, 0.0)
    mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    mapped = np.clip(mapped, 0.0, 1.0)
    return np.where(
        mapped <= 0.0031308,
        12.92 * mapped,
        1.055 * np.power(np.maximum(mapped, 1e-12), 1.0 / 2.4) - 0.055,
    )


def srgb_to_lab(srgb: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(srgb, dtype=np.float64), 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float64)
    xyz = np.tensordot(lin, M.T, axes=([-1], [0]))
    xyz[..., 0] /= 0.95047
    xyz[..., 2] /= 1.08883
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(xyz > eps, np.cbrt(np.maximum(xyz, 0.0)), (kappa * xyz + 16.0) / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], axis=-1)


def visual_parity_pack(
    hdr_ref: np.ndarray,
    hdr_pred: np.ndarray,
    srgb_ref: np.ndarray,
    srgb_pred: np.ndarray,
) -> Dict[str, Any]:
    srgb_p, max_du8, pct_ge1 = srgb8_psnr_db(srgb_ref, srgb_pred)
    u8_r = np.round(np.clip(srgb_ref, 0.0, 1.0) * 255.0)
    u8_p = np.round(np.clip(srgb_pred, 0.0, 1.0) * 255.0)
    ssim_val = ssim_gaussian(u8_r, u8_p, data_range=255.0)
    lab_r = srgb_to_lab(srgb_ref)
    lab_p = srgb_to_lab(srgb_pred)
    de = np.sqrt(np.sum((lab_r - lab_p) ** 2, axis=-1))
    return {
        "srgb8_psnr_db": srgb_p,
        "srgb_float_psnr_db": psnr_db(srgb_ref, srgb_pred, data_range=1.0),
        "ssim": ssim_val,
        "hdr16_psnr_db": hdr16_psnr_db(hdr_ref, hdr_pred),
        "cielab_dE_mean": round(float(np.mean(de)), 5),
        "cielab_dE_p99": round(float(np.percentile(de, 99)), 5),
        "max_abs_u8_diff": max_du8,
        "px_diff_ge1_u8_pct": pct_ge1,
    }


def viridis_colormap(val: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    t = np.clip((val - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    stops = np.array([
        [0.267, 0.005, 0.329],
        [0.283, 0.141, 0.458],
        [0.254, 0.265, 0.530],
        [0.207, 0.372, 0.553],
        [0.164, 0.471, 0.558],
        [0.128, 0.567, 0.551],
        [0.135, 0.659, 0.518],
        [0.267, 0.749, 0.441],
        [0.478, 0.821, 0.318],
        [0.741, 0.873, 0.150],
        [0.993, 0.906, 0.144],
    ], dtype=np.float64)
    idx_f = t * (len(stops) - 1)
    i0 = np.clip(np.floor(idx_f).astype(np.int32), 0, len(stops) - 2)
    f = (idx_f - i0)[..., None]
    return stops[i0] * (1.0 - f) + stops[i0 + 1] * f


# ============================================================================
# Environment Probe
# ============================================================================
def probe_environment() -> Dict[str, Any]:
    cpu_name = platform.processor()
    try:
        reg_out = subprocess.check_output(
            ["reg", "query", r"HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0", "/v", "ProcessorNameString"],
            text=True, timeout=5,
        )
        m_cpu = re.search(r"ProcessorNameString\s+REG_SZ\s+(.+)", reg_out)
        if m_cpu:
            cpu_name = m_cpu.group(1).strip()
    except Exception:
        pass
    nvidia_smi_gpu = ""
    try:
        ns = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True, timeout=10,
        )
        nvidia_smi_gpu = ns.strip().splitlines()[0].strip()
    except Exception:
        pass
    node_ver, v8_ver = "", ""
    try:
        nv = subprocess.check_output(
            ["node", "-e", "console.log(JSON.stringify({node:process.version,v8:process.versions.v8}))"],
            text=True, timeout=10,
        )
        j = json.loads(nv.strip())
        node_ver, v8_ver = j["node"], j["v8"]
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
                text=True, timeout=10,
            )
            chrome_ver = cv.strip()
        except Exception:
            pass
    return {
        "os": platform.platform(),
        "cpu_model": cpu_name,
        "logical_cores": os.cpu_count(),
        "nvidia_smi_gpu_driver": nvidia_smi_gpu,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "node_version": node_ver,
        "v8_version": v8_ver,
        "browser_executable": chrome_path,
        "browser_version": chrome_ver,
    }


# ============================================================================
# Programmatic Champion Loader & AST -> JS / GLSL / Python SSA Compiler
# ============================================================================
def load_json(rel_name: str) -> Dict[str, Any]:
    with open(ART / rel_name, "r", encoding="utf-8") as f:
        return json.load(f)


def get_kernel(d: Dict[str, Any], kid: str) -> Dict[str, Any]:
    ks = d["kernels"]
    if isinstance(ks, dict):
        return ks[kid]
    for x in ks:
        if x.get("kernel_id") == kid or x.get("id") == kid:
            return x
    raise KeyError(kid)


def expr_to_code(expr_str: str, lang: str = "js") -> str:
    """AST-based exact compiler from Python/SymPy arithmetic expression to JS or GLSL ES 3.00."""
    tree = ast.parse(expr_str, mode="eval")
    FUNCS = {"sqrt", "exp", "log", "sin", "cos", "tan", "atan", "atan2", "abs", "pow", "max", "min"}

    def emit(node: ast.AST) -> str:
        if isinstance(node, ast.Expression):
            return emit(node.body)
        if isinstance(node, ast.Constant):
            v = float(node.value)
            s = f"{v:.12g}" if lang == "js" else f"{v:.9g}"
            if "." not in s and "e" not in s and "E" not in s:
                s += ".0"
            return s
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return f"(-({emit(node.operand)}))"
            if isinstance(node.op, ast.UAdd):
                return f"(+({emit(node.operand)}))"
        if isinstance(node, ast.BinOp):
            l = emit(node.left)
            r = emit(node.right)
            if isinstance(node.op, ast.Add):
                return f"({l} + {r})"
            if isinstance(node.op, ast.Sub):
                return f"({l} - {r})"
            if isinstance(node.op, ast.Mult):
                return f"({l} * {r})"
            if isinstance(node.op, ast.Div):
                return f"({l} / {r})"
            if isinstance(node.op, ast.Pow):
                if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and 2 <= node.right.value <= 6:
                    if isinstance(node.left, ast.Name):
                        return "(" + "*".join([l] * node.right.value) + ")"
                    if node.right.value == 2:
                        return f"(({l})*({l}))"
                    if node.right.value == 3:
                        return f"(({l})*({l})*({l}))"
                return f"Math.pow({l}, {r})" if lang == "js" else f"pow({l}, {r})"
        if isinstance(node, ast.Call):
            fn = node.func.id if isinstance(node.func, ast.Name) else emit(node.func)
            args = ", ".join(emit(a) for a in node.args)
            if fn in FUNCS:
                return f"Math.{fn}({args})" if lang == "js" else f"{fn}({args})"
            return f"{fn}({args})"
        raise ValueError(f"Unsupported AST: {ast.dump(node)}")

    return emit(tree)


def sympy_cse_to_ssa(expr_str: str, var_names: Sequence[str], out_var: str = "out") -> List[Dict[str, str]]:
    ld = {v: sp.Symbol(v, real=True) for v in var_names}
    ld.update({"ln": sp.log, "Abs": sp.Abs})
    expr = sp.sympify(expr_str, locals=ld)
    repls, reduced = sp.cse(expr, symbols=sp.numbered_symbols("_t"), optimizations="basic")
    lines = [{"var": str(sym), "expr": str(sub)} for sym, sub in repls]
    lines.append({"var": out_var, "expr": str(reduced[0])})
    return lines


def parse_semicolon_ssa(compact_str: str) -> List[Dict[str, str]]:
    """Parse 'u = ...; zu = ...; eps = ...' compact SSA notation into ssa_lines."""
    out = []
    for part in compact_str.split(";"):
        p = part.strip()
        if not p:
            continue
        lhs, rhs = p.split("=", 1)
        out.append({"var": lhs.strip(), "expr": rhs.strip()})
    return out


def emit_ssa_fn(
    fn_name: str,
    args: Sequence[str],
    ssa_lines: Sequence[Dict[str, str]],
    lang: str = "js",
    preamble: str = "",
    ret_expr: Optional[str] = None,
) -> str:
    decl = "const" if lang == "js" else "float"
    sig = f"function {fn_name}({', '.join(args)})" if lang == "js" else f"float {fn_name}({', '.join('float ' + a for a in args)})"
    body = []
    if preamble:
        body.append(preamble)
    for ln in ssa_lines:
        body.append(f"  {decl} {ln['var']} = {expr_to_code(ln['expr'], lang=lang)};")
    rv = ret_expr if ret_expr is not None else ssa_lines[-1]["var"]
    body.append(f"  return {rv};")
    return sig + " {\n" + "\n".join(body) + "\n}"


def eval_expr_numpy(expr_str: str, inputs: Dict[str, np.ndarray], dtype=np.float32) -> np.ndarray:
    """Evaluate an arithmetic expression in strict native dtype (np.float32 or np.float64)."""
    env: Dict[str, Any] = {k: np.asarray(v, dtype=dtype) for k, v in inputs.items()}
    ns = {
        "sqrt": np.sqrt, "exp": np.exp, "log": np.log, "sin": np.sin, "cos": np.cos,
        "tan": np.tan, "atan": np.arctan, "abs": np.abs, "np": np, "_dt": dtype,
    }
    tree = ast.parse(expr_str, mode="eval")

    class _Cast(ast.NodeTransformer):
        def visit_Constant(self, node):
            if isinstance(node.value, (int, float)):
                return ast.Call(func=ast.Name(id="_dt", ctx=ast.Load()), args=[ast.Constant(value=float(node.value))], keywords=[])
            return node

    nt = _Cast().visit(tree)
    ast.fix_missing_locations(nt)
    code = compile(nt, "<expr>", "eval")
    return np.asarray(eval(code, {"__builtins__": {}}, {**ns, **env}), dtype=dtype)


def eval_ssa_numpy(
    ssa_lines: Sequence[Dict[str, str]],
    inputs: Dict[str, np.ndarray],
    dtype=np.float32,
) -> np.ndarray:
    env: Dict[str, Any] = {k: np.asarray(v, dtype=dtype) for k, v in inputs.items()}
    for ln in ssa_lines:
        env[ln["var"]] = eval_expr_numpy(ln["expr"], env, dtype=dtype)
    return env[ssa_lines[-1]["var"]]


def eval_n22_wave5_numpy(expr_phi: str, dy: np.ndarray, sy: np.ndarray, cth: np.ndarray, dtype=np.float32) -> np.ndarray:
    """Evaluate Wave-5 N22a / Wave-5C N22b expr_phi in exact native FP32/FP64."""
    lo_u, hi_u = math.log(0.12), math.log(1.04)
    lo_v, hi_v = math.log(0.14), math.log(1.04)
    cu0, cu1 = 0.5 * (lo_u + hi_u), 2.0 / (hi_u - lo_u)
    cv0, cv1 = 0.5 * (lo_v + hi_v), 2.0 / (hi_v - lo_v)
    dy_d, sy_d, cth_d = dy.astype(dtype), sy.astype(dtype), cth.astype(dtype)
    u = ((np.log(dy_d + dtype(0.04)) - dtype(cu0)) * dtype(cu1)).astype(dtype)
    v = ((np.log(sy_d + dtype(0.04)) - dtype(cv0)) * dtype(cv1)).astype(dtype)
    w = (cth_d / (dy_d + dtype(0.08)) * dtype(0.1)).astype(dtype)
    g = 0.76
    g2 = g * g
    pR = (dtype(3.0 / (16.0 * math.pi)) * (dtype(1.0) + cth_d * cth_d)).astype(dtype)
    dm = (dtype(1.0 + g2) - dtype(2.0 * g) * cth_d).astype(dtype)
    pM = (dtype((1.0 - g2) / (4.0 * math.pi)) / (dm * np.sqrt(dm))).astype(dtype)
    c = np.full_like(dy_d, dtype(0.1 / (4.0 * math.pi)))
    return eval_expr_numpy(expr_phi, {"u": u, "v": v, "w": w, "pR": pR, "pM": pM, "c": c}, dtype=dtype)


def load_all_champions_v4() -> Dict[str, Any]:
    w1 = load_json("neon_iter_boost_wave1.json")
    w2a = load_json("neon_novel_wave2_A.json")
    w2b = load_json("neon_novel_wave2_B.json")
    w2c = load_json("neon_novel_wave2_C.json")
    w2d = load_json("neon_novel_wave2_D.json")
    w2e = load_json("neon_novel_wave2_E_bonus.json")
    w3b = load_json("neon_novel_wave3_B.json")
    w5 = load_json("neon_boost_wave5_floor.json")
    w5b = load_json("neon_boost_wave5B_mit.json")
    w5c = load_json("neon_boost_wave5C_mit.json")
    w5d = load_json("neon_boost_wave5D_mit.json")
    w6a = load_json("neon_novel_wave6_A.json")
    w6b = load_json("neon_novel_wave6_B.json")

    return {
        "F2.1": w1["tasks"]["F2.1"]["champion"],
        # Upgraded Wave-5 K3.4 (211 ALU, 115.01 dB) + Wave-2A verbatim loop stats
        "K3.4_v4": get_kernel(w5, "K3.4"),
        "K3.4_base": get_kernel(w2a, "K3.4"),
        # Preserved W4, W5, W6
        "K4.1": get_kernel(w2b, "K4.1"),
        "K4.3": get_kernel(w2b, "K4.3"),
        "K6.1": get_kernel(w2d, "K6.1"),
        "K6.2": get_kernel(w2d, "K6.2"),
        "K6.3": get_kernel(w2d, "K6.3"),
        "K6.4": get_kernel(w2d, "K6.4"),
        # Upgraded Wave-5D K5.1 (111 ALU, 119.75 dB) + Wave-5B K5.2 (112 ALU, 107.43 dB)
        "K5.1_v4": get_kernel(w5d, "K5.1"),
        "K5.1_base": get_kernel(w2c, "K5.1"),
        "K5.2_v4": get_kernel(w5b, "K5.2"),
        "K5.2_base": get_kernel(w3b, "K5.2"),
        # Upgraded Wave-5 N22a (313 ALU, 121.92 dB) + Wave-5C N22b (312 ALU, 120.69 dB)
        "N22a_v4": get_kernel(w5, "N22a"),
        "N22a_base": get_kernel(w2e, "N22a"),
        "N22b_v4": get_kernel(w5c, "N22b"),
        "N22b_base": get_kernel(w2e, "N22b"),
        # Brand-new MIT live V8 worlds W9 (K10.2) and W10 (K10.5)
        "K10.2": get_kernel(w6a, "K10.2"),
        "K10.5": get_kernel(w6b, "K10.5"),
    }


# ============================================================================
# Tier B: Real Headless Chrome WebGL2 GPU Hardware Timestamping (30 interleaved trials)
# Worlds: W1 (Caustic F2.1), W2 (Sky Islands F3.1 + full), W8 (UPGRADED Ocean Sky N22a+N22b)
# ============================================================================
WEBGL2_HARNESS_V4 = r"""<!doctype html><html><body>
<canvas id="c" width="1280" height="720"></canvas>
<pre id="out"></pre>
<script>
const gl = document.getElementById('c').getContext('webgl2', {antialias:false, preserveDrawingBuffer:true, powerPreference:'high-performance'});
const outEl = document.getElementById('out');
if (!gl) {
  const errObj = {error: 'WebGL2 unavailable'};
  outEl.textContent = JSON.stringify(errObj);
  fetch('/done', {method: 'POST', body: JSON.stringify(errObj)});
} else {
  const dbg = gl.getExtension('WEBGL_debug_renderer_info');
  const timerExt = gl.getExtension('EXT_disjoint_timer_query_webgl2');
  const timerBits = timerExt ? gl.getQuery(timerExt.TIME_ELAPSED_EXT, timerExt.QUERY_COUNTER_BITS_EXT) : 0;
  const useHwTimer = !!(timerExt && timerBits > 0);
  const vsSrc = `#version 300 es
  in vec2 p; out vec2 vUv;
  void main(){ vUv = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }`;

  let glErrorCount = 0;
  function checkGlErr() {
    let e = gl.getError();
    while (e !== gl.NO_ERROR) { glErrorCount++; e = gl.getError(); }
  }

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
    checkGlErr();
    return pr;
  }

  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 3,-1, -1,3]), gl.STATIC_DRAW);

  const px = new Uint8Array(4 * 16);

  async function measureHwQueryMs(uT, passes, tBase) {
    const q = gl.createQuery();
    gl.getParameter(timerExt.GPU_DISJOINT_EXT);
    gl.beginQuery(timerExt.TIME_ELAPSED_EXT, q);
    for (let f = 0; f < passes; f++) {
      gl.uniform1f(uT, tBase + f * 0.003);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    gl.endQuery(timerExt.TIME_ELAPSED_EXT);
    gl.flush();
    let avail = false, turns = 0;
    while (!avail && turns < 2000) {
      await new Promise(r => setTimeout(r, 1));
      avail = gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE);
      turns++;
    }
    const disjoint = gl.getParameter(timerExt.GPU_DISJOINT_EXT);
    const ns = avail ? gl.getQueryParameter(q, gl.QUERY_RESULT) : -1;
    gl.deleteQuery(q);
    return { ok: !!(avail && !disjoint && ns > 0), ms: ns / 1e6 };
  }

  async function benchWorldInterleaved(cfg, nWarmBatches, nMeasBatches, minPasses) {
    const errStart = glErrorCount;
    const progs = {
      stub: buildProg(cfg.fs_stub),
      orig: buildProg(cfg.fs_orig),
      closed: buildProg(cfg.fs_closed),
    };
    const uTs = {}, passesMap = {}, meta = {};
    for (const role of ['stub', 'orig', 'closed']) {
      const pr = progs[role];
      const loc = gl.getAttribLocation(pr, 'p');
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
      gl.useProgram(pr);
      const uT = gl.getUniformLocation(pr, 'uT');
      uTs[role] = uT;
      let passes = Math.max(8, minPasses || 8);
      for (let b = 0; b < nWarmBatches; b++) {
        for (let f = 0; f < passes; f++) {
          gl.uniform1f(uT, (b * passes + f) * 0.005);
          gl.drawArrays(gl.TRIANGLES, 0, 3);
        }
        gl.readPixels(640, 360, 4, 4, gl.RGBA, gl.UNSIGNED_BYTE, px);
      }
      if (useHwTimer) {
        for (let cal = 0; cal < 6; cal++) {
          const probe = await measureHwQueryMs(uT, passes, 0.5);
          if (probe.ok && probe.ms >= 1.5) break;
          if (passes >= 256) break;
          passes = Math.min(256, passes * 2);
        }
      }
      passesMap[role] = passes;
      meta[role] = { batchFrameMs: [], rawQueryMs: [], disjointRetries: 0 };
    }

    for (let b = 0; b < nMeasBatches; b++) {
      const order = (b % 2 === 0) ? ['orig', 'closed', 'stub'] : ['closed', 'orig', 'stub'];
      for (const role of order) {
        const pr = progs[role], uT = uTs[role], passes = passesMap[role];
        const loc = gl.getAttribLocation(pr, 'p');
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
        gl.useProgram(pr);
        if (useHwTimer) {
          let ok = false, guard = 0;
          while (!ok && guard < 4) {
            guard++;
            const m = await measureHwQueryMs(uT, passes, 1.0 + (b * 4 + guard) * 0.05);
            if (m.ok) {
              meta[role].rawQueryMs.push(Number(m.ms.toFixed(4)));
              meta[role].batchFrameMs.push(m.ms / passes);
              ok = true;
            } else {
              meta[role].disjointRetries++;
            }
          }
        } else {
          const t0 = performance.now();
          for (let f = 0; f < passes; f++) {
            gl.uniform1f(uT, 1.0 + (b * passes + f) * 0.003);
            gl.drawArrays(gl.TRIANGLES, 0, 3);
          }
          gl.readPixels(640, 360, 4, 4, gl.RGBA, gl.UNSIGNED_BYTE, px);
          const t1 = performance.now();
          meta[role].rawQueryMs.push(Number((t1 - t0).toFixed(4)));
          meta[role].batchFrameMs.push((t1 - t0) / passes);
        }
      }
    }

    const outWorld = {};
    for (const role of ['orig', 'closed', 'stub']) {
      const pr = progs[role], uT = uTs[role];
      const loc = gl.getAttribLocation(pr, 'p');
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
      gl.useProgram(pr);
      gl.uniform1f(uT, 1.0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.readPixels(640, 360, 4, 4, gl.RGBA, gl.UNSIGNED_BYTE, px);
      let rSum = 0, gSum = 0, bSum = 0;
      for (let i = 0; i < 16; i++) { rSum += px[i*4]; gSum += px[i*4+1]; bSum += px[i*4+2]; }
      gl.deleteProgram(pr);
      checkGlErr();
      const mr = meta[role];
      outWorld[role] = {
        timing_method: useHwTimer ? 'EXT_disjoint_timer_query_webgl2 (gl.TIME_ELAPSED_EXT, 30 interleaved A/B/C)' : 'performance.now_fallback',
        passes_per_query: passesMap[role],
        n_queries: mr.batchFrameMs.length,
        total_measured_frames: mr.batchFrameMs.length * passesMap[role],
        min_raw_query_ms: mr.rawQueryMs.length ? Math.min(...mr.rawQueryMs) : 0,
        disjoint_retries: mr.disjointRetries,
        batches_ms_per_frame: mr.batchFrameMs,
        center_rgb_mean_u8: [Number((rSum/16).toFixed(2)), Number((gSum/16).toFixed(2)), Number((bSum/16).toFixed(2))]
      };
    }
    outWorld.webgl_errors = glErrorCount - errStart;
    return outWorld;
  }

  const SHADERS = __SHADERS_JSON__;
  const results = {
    webgl_version: gl.getParameter(gl.VERSION),
    unmasked_vendor: dbg ? gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR),
    unmasked_renderer: dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
    timer_query_ext: !!timerExt,
    timer_query_bits: timerBits,
    hw_timer_used: useHwTimer,
    resolution: [1280, 720],
    worlds: {}
  };

  (async function runAll() {
    try {
      for (const [key, cfg] of Object.entries(SHADERS)) {
        results.worlds[key] = await benchWorldInterleaved(cfg, 4, __N_TRIALS__, cfg.frames_per_batch || 16);
      }
      results.total_webgl_errors = glErrorCount;
    } catch (e) {
      results.error = String(e);
    }
    outEl.textContent = JSON.stringify(results);
    await fetch('/done', {method: 'POST', body: JSON.stringify(results)});
  })();
}
</script></body></html>
"""


def _n22_shared_preamble(lang: str) -> str:
    lo_u, hi_u = math.log(0.12), math.log(1.04)
    lo_v, hi_v = math.log(0.14), math.log(1.04)
    cu0, cu1 = 0.5 * (lo_u + hi_u), 2.0 / (hi_u - lo_u)
    cv0, cv1 = 0.5 * (lo_v + hi_v), 2.0 / (hi_v - lo_v)
    pr_c = 3.0 / (16.0 * math.pi)
    g = 0.76
    pm_c = (1.0 - g * g) / (4.0 * math.pi)
    c_val = 0.1 / (4.0 * math.pi)
    if lang == "glsl":
        return (
            f"  float u = (log(dy + 0.04) - ({cu0:.9g})) * {cu1:.9g};\n"
            f"  float v = (log(sy + 0.04) - ({cv0:.9g})) * {cv1:.9g};\n"
            f"  float w = cth / (dy + 0.08) * 0.1;\n"
            f"  float pR = {pr_c:.9g} * (1.0 + cth * cth);\n"
            f"  float dm = {1.0 + g*g:.9g} - {2.0*g:.9g} * cth;\n"
            f"  float pM = {pm_c:.9g} / (dm * sqrt(dm));\n"
            f"  float c = {c_val:.9g};"
        )
    return (
        f"  const u = (Math.log(dy + 0.04) - ({cu0:.12g})) * {cu1:.12g};\n"
        f"  const v = (Math.log(sy + 0.04) - ({cv0:.12g})) * {cv1:.12g};\n"
        f"  const w = cth / (dy + 0.08) * 0.1;\n"
        f"  const pR = {pr_c:.12g} * (1.0 + cth * cth);\n"
        f"  const dm = {1.0 + g*g:.12g} - {2.0*g:.12g} * cth;\n"
        f"  const pM = {pm_c:.12g} / (dm * Math.sqrt(dm));\n"
        f"  const c = {c_val:.12g};"
    )


def build_webgl2_shaders_v4(champs: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    # --- W1: ScottieFox/caustic-volume — Wave-1 F2.1 (58 ALU, 143.44 dB) ---
    w1_head = r"""#version 300 es
precision highp float;
in vec2 vUv; uniform float uT; out vec4 O;
const float ETA_W = 1.333;
const float ETA_W2_M1 = 1.333*1.333 - 1.0;
"""
    w1_body = r"""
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
  vec3 col = acc * 4.5;
  col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
  O = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0/2.2)), 1.0);
}
"""
    w1_orig = r"""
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
    w1_closed = r"""
float solveLampR(float R, float H, float D) {
  float eH = ETA_W * H;
  float invL = 1.0 / (eH + D);
  float al = D * invL;
  float om = eH * invL;
  float t = R * invL;
  float u2 = t * t * ETA_W2_M1;
  float alu2 = al * u2;
  float q0 = alu2 + 0.43;
  float s0 = om + al / (q0 * q0 + 0.61);
  float g0 = s0 * s0;
  float r2 = u2 + g0;
  float r1 = sqrt(r2);
  float r3 = r2 * r1;
  float s1 = (om * r3 + al * g0 * s0) / (r3 - alu2);
  float g1 = s1 * s1;
  float r2_2 = u2 + g1;
  float r_2 = sqrt(r2_2);
  float r3_2 = r2_2 * r_2;
  float A2 = om * r3_2 + al * g1 * s1;
  float B2 = r3_2 - alu2;
  return (R * om * B2) / A2;
}
"""
    w1_stub = r"""
float solveLampR(float R, float H, float D) {
  return (R * H) / (H + D * 0.7501875 + 1e-4);
}
"""

    # --- W2: StarKnightt/sky-islands — F3.1 Spherical Ozone (76 ALU, 126.85 dB) ---
    atmos_f31_glsl = r"""
float chapmanPos(float X, float mu) {
  float sX = sqrt(X), z = mu * sX, t = 1.0 / (z + 3.687019576445), invX = 1.0 / X;
  float H = (t * (t * (t * (t * (533.233414914 * t - 513.422613077) + 147.483055632) - 4.77441835441) + 2.42492811434))
    + invX * (z + (1.05457662206 - 2.1538549493 * t));
  float G = z + H;
  return (sX * G) / (z * G + (1.0 - mu * mu));
}
float ozoneSeg(float sD, float K, float dD2) {
  return -0.01023865075 * dD2 + (-0.003380399703 * K + 0.01014108367 * sD) * (K - 3.035971791 * sD + 24.65140488) + 3.942604788e-8;
}
float segPoly(float a, float b, float d0, float sg, float hr, float invRe2, float ReOver15) {
  float L = max(0.0, b - a);
  float Da = (d0 + a * a) * invRe2, Db = (d0 + b * b) * invRe2;
  float sD = Da + Db, K = (L * L) * invRe2, dD = Db - Da;
  float yh = ozoneSeg(sD, K, dD * dD);
  return L * sg * (yh * ReOver15 - hr);
}
float odOzoneF31(float h0, float mu, float RE) {
  float r0 = RE + h0, u0 = r0 * mu, u02 = u0 * u0, twoRe = 2.0 * RE, invRe2 = 1.0 / (RE * RE);
  float wLo = sqrt(max(0.0, u02 + (10.0 - h0) * (twoRe + 10.0 + h0)));
  float wMid = sqrt(max(0.0, u02 + (25.0 - h0) * (twoRe + 25.0 + h0)));
  float wHi = sqrt(max(0.0, u02 + (40.0 - h0) * (twoRe + 40.0 + h0)));
  float d0 = h0 * (twoRe + h0) - u02, ReOver15 = RE / 15.0;
  float odZ = segPoly(max(u0, -wHi), max(u0, -wMid), d0, -1.0, 40.0 / 15.0, invRe2, ReOver15)
            + segPoly(max(u0, -wMid), max(u0, -wLo), d0,  1.0, 10.0 / 15.0, invRe2, ReOver15)
            + segPoly(max(u0,  wLo),  max(u0,  wMid), d0,  1.0, 10.0 / 15.0, invRe2, ReOver15)
            + segPoly(max(u0,  wMid), max(u0,  wHi),  d0, -1.0, 40.0 / 15.0, invRe2, ReOver15);
  return max(0.0, odZ);
}
vec3 odClosed(float h0, float mu, float RE, float htop) {
  float odZ = odOzoneF31(h0, mu, RE);
  float r0 = RE + h0, u0 = r0 * mu, u02 = u0 * u0, twoRe = 2.0 * RE, Ra = RE + htop;
  float wA = sqrt(max(0.0, u02 + (htop - h0) * (twoRe + htop + h0)));
  float chTopR = chapmanPos(Ra / 8.0, wA / Ra);
  float absMu = abs(mu);
  float odR = exp(-h0 / 8.0) * chapmanPos(r0 / 8.0, absMu);
  float odM = exp(-h0 / 1.2) * chapmanPos(r0 / 1.2, absMu);
  if (mu < 0.0) {
    float sPerp = sqrt(max(0.0, 1.0 - mu * mu));
    float hp = max(0.0, h0 - (r0 * mu * mu) / (1.0 + sPerp));
    float rp = RE + hp;
    odR = 2.0 * exp(-hp / 8.0) * chapmanPos(rp / 8.0, 0.0) - odR;
    odM = 2.0 * exp(-hp / 1.2) * chapmanPos(rp / 1.2, 0.0) - odM;
  }
  odR = max(0.0, 8.0 * (odR - exp(-htop / 8.0) * chTopR));
  odM = max(0.0, 1.2 * odM);
  return vec3(odR, odM, odZ);
}
"""
    w2_head = r"""#version 300 es
precision highp float;
in vec2 vUv; uniform float uT; out vec4 O;
const float RE = 6360.0, RA = 6460.0, BM = 4.2e-2;
const vec3 BR = vec3(5.8e-3, 13.5e-3, 33.1e-3), BO = vec3(0.65e-3, 1.881e-3, 0.085e-3);
vec3 dn(float h) { return vec3(exp(-h/8.0), exp(-h/1.2), max(0.0, 1.0 - abs(h-25.0)/15.0)); }
float rs(vec3 o, vec3 d, float r) { float b = dot(o,d), D = b*b - dot(o,o) + r*r; return D < 0.0 ? -1.0 : -b + sqrt(D); }
"""
    w2_main = r"""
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
    w2_orig = r"""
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
    w2_closed = atmos_f31_glsl + r"""
vec3 odS(vec3 o, vec3 uS) {
  float r0 = length(o), mu = dot(o, uS) / r0;
  float b = r0 * mu, D = b*b - r0*r0 + RE*RE;
  if (b < 0.0 && D > 0.0) return vec3(1e5);
  return odClosed(max(r0 - RE, 0.0), mu, RE, 100.0);
}
"""
    w2_stub = r"""
vec3 odS(vec3 o, vec3 uS) {
  float h = max(length(o) - RE, 0.0);
  return vec3(8.0*exp(-h/8.0), 1.2*exp(-h/1.2), 10.0*max(0.0, 1.0 - abs(h-25.0)/15.0));
}
"""

    w2oz_head = r"""#version 300 es
precision highp float;
in vec2 vUv; uniform float uT; out vec4 O;
const float RE = 6360.0, RA = 6460.0;
const vec3 BO = vec3(0.65e-3, 1.881e-3, 0.085e-3);
float rs(vec3 o, vec3 d, float r) { float b = dot(o,d), D = b*b - dot(o,o) + r*r; return D < 0.0 ? -1.0 : -b + sqrt(D); }
"""
    w2oz_main = r"""
void main() {
  float elSun = 0.0436 + 0.01 * sin(uT);
  vec3 uS = vec3(cos(elSun), sin(elSun), 0.0);
  float az = vUv.x * 3.14159265, v = vUv.y * 2.0 - 1.0, y = sign(v)*v*v, c = sqrt(max(0.0, 1.0 - y*y));
  vec3 d = vec3(cos(az)*c, y, sin(az)*c), o = vec3(0.0, RE + 1.5, 0.0);
  float tm = rs(o, d, RA), b = dot(o,d), D = b*b - dot(o,o) + RE*RE;
  if (b < 0.0 && D > 0.0) tm = -b - sqrt(D);
  vec3 acc = vec3(0.0); float pt = 0.0;
  for (int i = 1; i <= 40; i++) {
    float x = float(i)/40.0, tt = tm*x*x, dt = tt - pt;
    vec3 p = o + d*(tt - dt*0.5);
    float r0 = length(p), h = max(r0 - RE, 0.0), mu = dot(p, uS) / r0;
    float odZ = odS_ozone(h, mu);
    acc += exp(-BO * odZ) * (dt * 0.025);
    pt = tt;
  }
  O = vec4(clamp(acc * 0.04, 0.0, 1.0), 1.0);
}
"""
    w2oz_orig = r"""
float odS_ozone(float h_obs, float mu) {
  float ro = RE + h_obs, ur = ro * mu, od = 0.0, a = 0.0;
  float L = -ur + sqrt(max(0.0, ur*ur - ro*ro + RA*RA));
  for (int i = 1; i <= 12; i++) {
    float frac = float(i) / 12.0, b = frac * frac * L;
    float s = 0.5 * (a + b);
    float h = sqrt(ro*ro + 2.0*ur*s + s*s) - RE;
    od += max(0.0, 1.0 - abs(h - 25.0) / 15.0) * (b - a);
    a = b;
  }
  return od;
}
"""
    w2oz_closed = atmos_f31_glsl + "\nfloat odS_ozone(float h_obs, float mu) { return odOzoneF31(h_obs, mu, RE); }\n"
    w2oz_stub = "float odS_ozone(float h_obs, float mu) { return 10.0 * max(0.0, 1.0 - abs(h_obs - 25.0) / 15.0); }\n"

    # --- W8: UPGRADED JesusGalindez/threejs-ocean-simulator-skills (MIT) ---
    # Wave-5 N22a (313 ALU, 121.92 dB) + Wave-5C N22b (312 ALU, 120.69 dB) with shared (u,v,w,pR,pM,c)!
    n22a_phi_glsl = expr_to_code(champs["N22a_v4"]["ours"]["expr_phi"], lang="glsl")
    n22b_phi_glsl = expr_to_code(champs["N22b_v4"]["ours"]["expr_phi"], lang="glsl")
    w8_shared_pre = _n22_shared_preamble("glsl")

    w8_head = r"""#version 300 es
precision highp float;
in vec2 vUv; uniform float uT; out vec4 O;
const float PI = 3.14159265359;
const float R_T = 6371.0, R_A = 6431.0;
const float BR_R = 5.802e-3, BR_B = 33.1e-3;
const float BMS = 3.996e-3, BME = 3.996e-3 / 0.9;
const float CO_R = 0.650e-3, CO_B = 0.085e-3;
const float CIELO_K = 15.0, CIELO_MS = 0.1, MIE_G = 0.76;

float hash12(vec2 p){
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
float vnoise(vec2 p){
  vec2 i = floor(p), f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash12(i), hash12(i + vec2(1.0, 0.0)), u.x),
             mix(hash12(i + vec2(0.0,1.0)), hash12(i + vec2(1.0, 1.0)), u.x), u.y);
}
const mat2 ROT = mat2(0.86, 0.50, -0.50, 0.86);
float fbm3(vec2 p){
  float v = 0.0, a = 0.5;
  v += a * vnoise(p); p = ROT * p * 2.11 + 3.1; a *= 0.5;
  v += a * vnoise(p); p = ROT * p * 2.11 + 3.1; a *= 0.5;
  v += a * vnoise(p);
  return v * 1.15;
}
"""
    w8_main = r"""
void main() {
  float az = (vUv.x - 0.5) * 2.0 * PI;
  float dy = 0.08 + 0.92 * vUv.y;
  float hlen = sqrt(max(0.0, 1.0 - dy * dy));
  vec3 dir = vec3(cos(az) * hlen, dy, sin(az) * hlen);
  float sy = 0.35 + 0.12 * sin(uT * 0.3);
  float sh = sqrt(max(0.0, 1.0 - sy * sy));
  vec3 sun = vec3(sh, sy, 0.0);
  float cth = clamp(dot(dir, sun), -0.70, 0.85);
  vec2 rb = skyRB(dy, sy, cth);
  vec3 L = vec3(rb.x, 0.55 * rb.x + 0.45 * rb.y, rb.y);
  vec3 t = L * CIELO_K + vec3(0.0, 0.0003, 0.00075);
  float sunfade = smoothstep(-0.06, 0.30, sy);
  float lum = dot(t, vec3(0.299, 0.587, 0.114));
  float lc = pow(max(lum, 1e-6), 1.0 / (1.2 + 0.3 * sunfade));
  vec3 col = t * (lc / max(lum, 1e-4));
  vec2 cp = dir.xz / (dy + 0.12) * 1.8 + vec2(uT * 0.02, 0.0);
  float cl = smoothstep(0.48, 0.82, fbm3(cp)) * smoothstep(0.08, 0.25, dy);
  col = mix(col, vec3(0.92, 0.93, 0.96) * (0.4 + 0.6 * sy), cl * 0.35);
  O = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}
"""
    w8_orig = r"""
float chapman(float X, float h, float c){
  float cc = sqrt(X + h);
  if (c >= 0.0) return cc / (cc * c + 1.0) * exp(-h);
  float x0 = sqrt(max(1.0 - c * c, 0.0)) * (X + h);
  return 2.0 * sqrt(x0) * exp(X - x0) - cc / (1.0 - cc * c) * exp(-h);
}
vec2 transSolRB(float h, float c){
  float r = R_T + h;
  float sHor = -sqrt(max(1.0 - (R_T / r) * (R_T / r), 0.0));
  float luz = smoothstep(sHor - 0.0046, sHor + 0.0046, c);
  if (luz <= 0.0) return vec2(0.0);
  float cc = max(c, sHor);
  float tR = chapman(R_T / 8.0, h / 8.0, cc) * 8.0;
  float tM = chapman(R_T / 1.2, h / 1.2, cc) * 1.2;
  float rs = R_T + 25.0;
  float mO = r < rs ? inversesqrt(max(1.0 - (r / rs) * (r / rs) * (1.0 - cc * cc), 0.0077)) : 1.0 / max(cc, 0.09);
  float colO = 15.0 * clamp((40.0 - h) / 30.0, 0.0, 1.0);
  vec2 bR = vec2(BR_R, BR_B), cO = vec2(CO_R, CO_B);
  return exp(-(bR * tR + BME * tM + cO * colO * mO)) * luz;
}
vec2 skyRB(float dy, float sy, float cth){
  float r0 = R_T + 0.01;
  float b = r0 * dy;
  float tMax = -b + sqrt(b * b - r0 * r0 + R_A * R_A);
  float pR = 3.0 / (16.0 * PI) * (1.0 + cth * cth);
  float pM = (1.0 - MIE_G * MIE_G) / (4.0 * PI * pow(max(1.0 + MIE_G * MIE_G - 2.0 * MIE_G * cth, 1e-4), 1.5));
  vec2 bR = vec2(BR_R, BR_B), cO = vec2(CO_R, CO_B);
  vec2 L = vec2(0.0), tau = vec2(0.0);
  for (int i = 0; i < 16; i++){
    float u0 = float(i) / 16.0, u1 = float(i + 1) / 16.0;
    float t = tMax * (u0 + u1) * (u0 + u1) * 0.25, dt = tMax * (u1 * u1 - u0 * u0);
    float r = sqrt(r0 * r0 + 2.0 * b * t + t * t), h = r - R_T;
    float cs = (r0 * sy + t * cth) / r;
    float dR = exp(-h / 8.0), dM = exp(-h / 1.2), dO = max(0.0, 1.0 - abs(h - 25.0) / 15.0);
    vec2 ext = bR * dR + BME * dM + cO * dO;
    tau += ext * (dt * 0.5);
    vec2 Ts = transSolRB(h, cs);
    vec2 Tms = transSolRB(h, max(cs, 0.0) + 0.2) * smoothstep(-0.15, 0.02, cs);
    vec2 sc = (bR * dR * pR + BMS * dM * pM) * Ts + (bR * dR + BMS * dM) * (0.5 * Ts + 0.5 * Tms) * (CIELO_MS / (4.0 * PI));
    L += exp(-tau) * sc * dt;
    tau += ext * (dt * 0.5);
  }
  return L;
}
"""
    w8_closed = (
        f"float skyBluePhi(float u, float v, float w, float pR, float pM, float c) {{\n  return {n22a_phi_glsl};\n}}\n"
        f"float skyRedPhi(float u, float v, float w, float pR, float pM, float c) {{\n  return {n22b_phi_glsl};\n}}\n"
        f"vec2 skyRB(float dy, float sy, float cth) {{\n{w8_shared_pre}\n"
        f"  return vec2(skyRedPhi(u, v, w, pR, pM, c), skyBluePhi(u, v, w, pR, pM, c));\n}}\n"
    )
    w8_stub = "vec2 skyRB(float dy, float sy, float cth) { return vec2(0.02 + 0.01*cth, 0.08 + 0.02*dy); }\n"

    return {
        "W1_caustic_volume": {"frames_per_batch": 8, "fs_orig": w1_head + w1_orig + w1_body, "fs_closed": w1_head + w1_closed + w1_body, "fs_stub": w1_head + w1_stub + w1_body},
        "W2_sky_islands_full": {"frames_per_batch": 12, "fs_orig": w2_head + w2_orig + w2_main, "fs_closed": w2_head + w2_closed + w2_main, "fs_stub": w2_head + w2_stub + w2_main},
        "W2_sky_islands_ozone": {"frames_per_batch": 16, "fs_orig": w2oz_head + w2oz_orig + w2oz_main, "fs_closed": w2oz_head + w2oz_closed + w2oz_main, "fs_stub": w2oz_head + w2oz_stub + w2oz_main},
        "W8_ocean_sky": {"frames_per_batch": 16, "fs_orig": w8_head + w8_orig + w8_main, "fs_closed": w8_head + w8_closed + w8_main, "fs_stub": w8_head + w8_stub + w8_main},
    }


def run_webgl2_gpu_suite(chrome_exe: Optional[str], champs: Dict[str, Any]) -> Dict[str, Any]:
    if not chrome_exe:
        return {"available": False, "reason": "No Chromium/Edge executable detected"}
    shaders = build_webgl2_shaders_v4(champs)
    html_bytes = (
        WEBGL2_HARNESS_V4
        .replace("__SHADERS_JSON__", json.dumps(shaders))
        .replace("__N_TRIALS__", str(N_TRIALS))
        .encode("utf-8")
    )
    result_box: Dict[str, Any] = {}
    done_ev = threading.Event()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(n).decode("utf-8", errors="replace")
            try:
                result_box["data"] = json.loads(body)
            except Exception as exc:
                result_box["data"] = {"error": f"JSON parse error: {exc}"}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
            done_ev.set()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    user_data_dir = tempfile.mkdtemp(prefix="webgl2_v4_")
    proc = None
    try:
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            [
                chrome_exe,
                "--headless=new",
                "--use-gl=angle",
                "--use-angle=d3d11",
                "--ignore-gpu-blocklist",
                "--disable-gpu-vsync",
                "--no-first-run",
                "--no-default-browser-check",
                f"--user-data-dir={user_data_dir}",
                f"http://127.0.0.1:{port}/",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        ok = done_ev.wait(timeout=240)
        elapsed = round(time.perf_counter() - t0, 2)
        if not ok or "data" not in result_box:
            return {"available": False, "reason": f"Timed out waiting for WebGL2 GPU suite ({elapsed}s)"}
        raw = result_box["data"]
        if raw.get("error"):
            return {"available": False, "reason": raw["error"], "raw": raw}

        worlds_out = {}
        for k, w in raw["worlds"].items():
            bo = np.asarray(w["orig"]["batches_ms_per_frame"], dtype=np.float64)
            bc = np.asarray(w["closed"]["batches_ms_per_frame"], dtype=np.float64)
            bs = np.asarray(w["stub"]["batches_ms_per_frame"], dtype=np.float64)
            st_o, st_c, st_s = stats_ms(bo), stats_ms(bc), stats_ms(bs)
            e2e_sp = speedup_summary(bo, bc)
            ko = np.maximum(bo - bs, 1e-6)
            kc = np.maximum(bc - bs, 1e-6)
            st_ko, st_kc = stats_ms(ko), stats_ms(kc)
            kern_sp = speedup_summary(ko, kc)
            stub_frac = round(100.0 * max(0.0, (st_o["median_ms"] - st_s["median_ms"]) / max(st_o["median_ms"], 1e-9)), 2)
            amdahl_frac = amdahl_implied_frac_pct(e2e_sp["speedup_median_x"], kern_sp["speedup_median_x"])
            worlds_out[k] = {
                "resolution": "1280x720",
                "timing_method": w["orig"].get("timing_method"),
                "passes_per_query": {r: w[r]["passes_per_query"] for r in ("orig", "closed", "stub")},
                "total_measured_frames": w["orig"]["total_measured_frames"],
                "webgl_errors": int(w.get("webgl_errors", 0)),
                "e2e_orig_ms": st_o["median_ms"],
                "e2e_orig_iqr_ms": st_o["iqr_ms"],
                "e2e_ours_ms": st_c["median_ms"],
                "e2e_ours_iqr_ms": st_c["iqr_ms"],
                "e2e_stub_ms": st_s["median_ms"],
                "e2e_speedup_x": e2e_sp["speedup_median_x"],
                "e2e_speedup_detail": e2e_sp,
                "stub_frac_pct": stub_frac,
                "amdahl_implied_frac_pct": amdahl_frac,
                "kernel_frac_pct": stub_frac,
                "gpu_kernel_orig_median_ms": st_ko["median_ms"],
                "gpu_kernel_orig_iqr_ms": st_ko["iqr_ms"],
                "gpu_kernel_ours_median_ms": st_kc["median_ms"],
                "gpu_kernel_ours_iqr_ms": st_kc["iqr_ms"],
                "gpu_kernel_speedup_median_x": kern_sp["speedup_median_x"],
                "estimated_orig_fps": round(1000.0 / max(st_o["median_ms"], 1e-6), 1),
                "estimated_ours_fps": round(1000.0 / max(st_c["median_ms"], 1e-6), 1),
                "center_rgb_u8_parity": {r: w[r]["center_rgb_mean_u8"] for r in ("orig", "closed", "stub")},
            }

        return {
            "available": True,
            "wall_sec": elapsed,
            "webgl_version": raw["webgl_version"],
            "unmasked_vendor": raw["unmasked_vendor"],
            "unmasked_renderer": raw["unmasked_renderer"],
            "timer_query_ext_supported": raw["timer_query_ext"],
            "timer_query_bits": raw.get("timer_query_bits", 0),
            "hw_timer_used": raw.get("hw_timer_used", False),
            "total_webgl_errors": int(raw.get("total_webgl_errors", 0)),
            "worlds": worlds_out,
        }
    finally:
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        try:
            srv.shutdown()
            srv.server_close()
        except Exception:
            pass
        shutil.rmtree(user_data_dir, ignore_errors=True)


# ============================================================================
# Tier A: Real Node.js V8 JIT 30-Trial Suite across ALL 10 Worlds (Kernel + E2E)
# ============================================================================
def build_node_v8_script_v4(champs: Dict[str, Any]) -> str:
    # Upgraded W3: Wave-5D K5.1 (111 ALU, 119.75 dB) + Wave-5B K5.2 (112 ALU, 107.43 dB)
    k51_js = emit_ssa_fn("k51_cl_ours", ["m", "p", "t", "a"], champs["K5.1_v4"]["new_champion"]["ssa_lines"], lang="js")
    k52_js = emit_ssa_fn("k52_cm_ours", ["m", "p", "t", "a"], champs["K5.2_v4"]["new_champion"]["ssa_lines"], lang="js")

    # Preserved W4, W5, W6
    k41_ssa = sympy_cse_to_ssa(champs["K4.1"]["ours"]["full_raw_expr"], ["V0", "R", "En"], out_var="delta0")
    k41_js = emit_ssa_fn("k41_yukawa_ours", ["V0", "R", "En"], k41_ssa, lang="js")

    k43_ssa = sympy_cse_to_ssa(champs["K4.3"]["ours"]["full_raw_expr"], ["t", "hi", "hf"], out_var="g_rate")
    k43_js = emit_ssa_fn("k43_dqpt_ours", ["t", "hi", "hf"], k43_ssa, lang="js")

    k61_js = emit_ssa_fn("k61_dr_ours", ["R0", "B0", "E_kev", "r0", "q", "xi0"], champs["K6.1"]["ours"]["ssa_program"], lang="js")
    k62_js = emit_ssa_fn("k62_tb_ours", ["R0", "B0", "E_kev", "r0", "q", "xi0"], champs["K6.2"]["ours"]["ssa_program"], lang="js")

    k63_js = emit_ssa_fn("k63_alb_ours", ["Tm", "L"], champs["K6.3"]["ours"]["ssa_program"], lang="js")
    k64_js = emit_ssa_fn("k64_ice_ours", ["Tm", "L"], champs["K6.4"]["ours"]["ssa_program"], lang="js")

    # Upgraded W7: Wave-5 K3.4 (211 ALU, 115.01 dB, dir_tb_52_p82 in [-1, 1] scaled _u0.._u3)
    k34_lo0, k34_hi0 = 3.10 / 2.50, 3.80 / 1.90
    k34_lo1, k34_hi1 = 1.0 / 2.50, 1.0 / 1.90
    k34_pre = (
        f"  const it = 1.0 / twr, tb = 0.01 * isp * it;\n"
        f"  const _u0 = 2.0 * (tb - {k34_lo0:.12g}) / {k34_hi0 - k34_lo0:.12g} - 1.0;\n"
        f"  const _u1 = 2.0 * (it - {k34_lo1:.12g}) / {k34_hi1 - k34_lo1:.12g} - 1.0;\n"
        f"  const _u2 = 2.0 * (aggr - 0.6) / 0.8 - 1.0;\n"
        f"  const _u3 = 2.0 * (cd - 0.15) / 0.4 - 1.0;"
    )
    k34_expr_js = expr_to_code(champs["K3.4_v4"]["ours"]["expr_phi"], lang="js")
    k34_js = f"function k34_rocket_ours(twr, isp, aggr, cd) {{\n{k34_pre}\n  return {k34_expr_js};\n}}"

    # Upgraded W8: Wave-5 N22a (313 ALU, 121.92 dB) + Wave-5C N22b (312 ALU, 120.69 dB)
    n22a_phi_js = expr_to_code(champs["N22a_v4"]["ours"]["expr_phi"], lang="js")
    n22b_phi_js = expr_to_code(champs["N22b_v4"]["ours"]["expr_phi"], lang="js")
    n22_js = (
        f"function n22_ours_sum_rb(dy, sy, cth) {{\n{_n22_shared_preamble('js')}\n"
        f"  const Lr = {n22b_phi_js};\n"
        f"  const Lb = {n22a_phi_js};\n"
        f"  return Lr + Lb;\n}}"
    )

    # New W9 (MIT): Simulaci-n-Orbital K10.2 (104 ALU, 145.50 dB)
    k102_js = emit_ssa_fn("k102_apsidal_ours", ["n", "e"], champs["K10.2"]["ours"]["ssa"], lang="js")

    # New W10 (MIT): IonSil K10.5 (114 ALU, 148.34 dB)
    k105_ssa = parse_semicolon_ssa(champs["K10.5"]["champion"]["formula_compact"])
    k105_js = emit_ssa_fn("k105_ionsil_ours", ["rho", "k"], k105_ssa, lang="js")

    generated_fns = "\n\n".join([
        k51_js, k52_js, k41_js, k43_js, k61_js, k62_js, k63_js, k64_js, k34_js, n22_js, k102_js, k105_js,
    ])

    js_body = r"""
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

function benchPaired30(warmOrig, warmOurs, runOrig, runOurs, oursRepeat, trials) {
  const wO = warmOrig();
  const wC = warmOurs();
  const tOrig = [], tOurs = [];
  let sO = 0.0, sC = 0.0;
  for (let t = 0; t < trials; t++) {
    if (t % 2 === 0) {
      let a0 = process.hrtime.bigint(); sO = runOrig(); let a1 = process.hrtime.bigint();
      let b0 = process.hrtime.bigint();
      for (let r = 0; r < oursRepeat; r++) sC = runOurs();
      let b1 = process.hrtime.bigint();
      tOrig.push(Number(a1 - a0) / 1e6);
      tOurs.push(Number(b1 - b0) / (1e6 * oursRepeat));
    } else {
      let b0 = process.hrtime.bigint();
      for (let r = 0; r < oursRepeat; r++) sC = runOurs();
      let b1 = process.hrtime.bigint();
      let a0 = process.hrtime.bigint(); sO = runOrig(); let a1 = process.hrtime.bigint();
      tOrig.push(Number(a1 - a0) / 1e6);
      tOurs.push(Number(b1 - b0) / (1e6 * oursRepeat));
    }
  }
  return {
    orig_ms: tOrig,
    ours_ms: tOurs,
    orig_checksum: Number(sO.toPrecision(10)),
    ours_checksum: Number(sC.toPrecision(10)),
    ours_repeat: oursRepeat,
    warm_ok: Number.isFinite(wO) && Number.isFinite(wC),
  };
}

function benchTriple30(warmOrig, warmOurs, warmStub, runOrig, runOurs, runStub, oursRepeat, stubRepeat, trials) {
  const wO = warmOrig(), wC = warmOurs(), wS = warmStub();
  const tOrig = [], tOurs = [], tStub = [];
  let sO = 0.0, sC = 0.0, sS = 0.0;
  for (let t = 0; t < trials; t++) {
    const order = (t % 3 === 0) ? [0, 1, 2] : ((t % 3 === 1) ? [1, 2, 0] : [2, 0, 1]);
    for (const role of order) {
      const a0 = process.hrtime.bigint();
      if (role === 0) {
        sO = runOrig();
        tOrig.push(Number(process.hrtime.bigint() - a0) / 1e6);
      } else if (role === 1) {
        for (let r = 0; r < oursRepeat; r++) sC = runOurs();
        tOurs.push(Number(process.hrtime.bigint() - a0) / (1e6 * oursRepeat));
      } else {
        for (let r = 0; r < stubRepeat; r++) sS = runStub();
        tStub.push(Number(process.hrtime.bigint() - a0) / (1e6 * stubRepeat));
      }
    }
  }
  return {
    orig_ms: tOrig,
    ours_ms: tOurs,
    stub_ms: tStub,
    orig_checksum: Number(sO.toPrecision(10)),
    ours_checksum: Number(sC.toPrecision(10)),
    ours_repeat: oursRepeat,
    stub_repeat: stubRepeat,
    warm_ok: Number.isFinite(wO) && Number.isFinite(wC) && Number.isFinite(wS),
  };
}

const TRIALS = __N_TRIALS__;

// ===================== GENERATED CERTIFIED DROP-IN FORMULAS =====================
__GENERATED_FNS__

// ===================== W1: ScottieFox/caustic-volume (F2.1 Wave-1 58-ALU) =====================
const ETA_W = 1.333, ETA_W2_M1 = ETA_W * ETA_W - 1.0;
function w1_orig(R, H, D) {
  let r = (R * H) / (H + D / 1.333 + 1e-4);
  for (let i = 0; i < 3; i++) {
    const a = Math.sqrt(r * r + H * H), dr = R - r, b = Math.sqrt(dr * dr + D * D + 1e-8);
    const f = r / a - (1.333 * dr) / b;
    const df = (H * H) / (a * a * a) + (1.333 * D * D) / (b * b * b) + 1e-5;
    r = r - f / df;
    if (r < 0.0) r = 0.0; else if (r > R) r = R;
  }
  return r;
}
function w1_ours(R, H, D) {
  const eH = ETA_W * H, invL = 1.0 / (eH + D), al = D * invL, om = eH * invL;
  const t = R * invL, u2 = t * t * ETA_W2_M1, alu2 = al * u2;
  const q0 = alu2 + 0.43;
  const s0 = om + al / (q0 * q0 + 0.61);
  const g0 = s0 * s0, r2 = u2 + g0, r1 = Math.sqrt(r2), r3 = r2 * r1;
  const s1 = (om * r3 + al * g0 * s0) / (r3 - alu2);
  const g1 = s1 * s1, r2_2 = u2 + g1, r_2 = Math.sqrt(r2_2), r3_2 = r2_2 * r_2;
  return (R * om * (r3_2 - alu2)) / (om * r3_2 + al * g1 * s1);
}

// ===================== W2: StarKnightt/sky-islands (F3.1 Ozone 76-ALU) =====================
const RE_SI = 6360.0, RA_SI = 6460.0, INV_RE2 = 1.0 / (RE_SI * RE_SI);
function ozoneSeg(sD, K, dD2) {
  return -0.01023865075 * dD2 + (-0.003380399703 * K + 0.01014108367 * sD) * (K - 3.035971791 * sD + 24.65140488) + 3.942604788e-8;
}
function w2_oz_orig(h0, mu) {
  const ro = RE_SI + h0, ur = ro * mu, q = ur * ur - ro * ro + RA_SI * RA_SI;
  const L = q > 0.0 ? (-ur + Math.sqrt(q)) : 0.0;
  let od = 0.0, a = 0.0;
  for (let i = 1; i <= 12; i++) {
    const frac = i / 12.0, b = frac * frac * L, s = 0.5 * (a + b);
    const h = Math.sqrt(ro * ro + 2.0 * ur * s + s * s) - RE_SI;
    const oz = 1.0 - Math.abs(h - 25.0) / 15.0;
    if (oz > 0.0) od += oz * (b - a);
    a = b;
  }
  return od;
}
function w2_oz_ours(h0, mu) {
  const r0 = RE_SI + h0, u0 = r0 * mu, u02 = u0 * u0, twoRe = 2.0 * RE_SI;
  const wLoArg = u02 + (10.0 - h0) * (twoRe + 10.0 + h0);
  const wMidArg = u02 + (25.0 - h0) * (twoRe + 25.0 + h0);
  const wHiArg = u02 + (40.0 - h0) * (twoRe + 40.0 + h0);
  const wLo = wLoArg > 0.0 ? Math.sqrt(wLoArg) : 0.0;
  const wMid = wMidArg > 0.0 ? Math.sqrt(wMidArg) : 0.0;
  const wHi = wHiArg > 0.0 ? Math.sqrt(wHiArg) : 0.0;
  const d0 = h0 * (twoRe + h0) - u02, ReOver15 = RE_SI / 15.0;
  let odZ = 0.0, a, b, L, Da, Db, dD;
  a = u0 > -wHi ? u0 : -wHi; b = a > -wMid ? a : -wMid; L = b - a;
  if (L > 0.0) { Da = (d0 + a*a)*INV_RE2; Db = (d0 + b*b)*INV_RE2; dD = Db - Da; odZ += -L * (ozoneSeg(Da+Db, L*L*INV_RE2, dD*dD)*ReOver15 - 40.0/15.0); }
  a = u0 > -wMid ? u0 : -wMid; b = a > -wLo ? a : -wLo; L = b - a;
  if (L > 0.0) { Da = (d0 + a*a)*INV_RE2; Db = (d0 + b*b)*INV_RE2; dD = Db - Da; odZ += L * (ozoneSeg(Da+Db, L*L*INV_RE2, dD*dD)*ReOver15 - 10.0/15.0); }
  a = u0 > wLo ? u0 : wLo; b = a > wMid ? a : wMid; L = b - a;
  if (L > 0.0) { Da = (d0 + a*a)*INV_RE2; Db = (d0 + b*b)*INV_RE2; dD = Db - Da; odZ += L * (ozoneSeg(Da+Db, L*L*INV_RE2, dD*dD)*ReOver15 - 10.0/15.0); }
  a = u0 > wMid ? u0 : wMid; b = a > wHi ? a : wHi; L = b - a;
  if (L > 0.0) { Da = (d0 + a*a)*INV_RE2; Db = (d0 + b*b)*INV_RE2; dD = Db - Da; odZ += -L * (ozoneSeg(Da+Db, L*L*INV_RE2, dD*dD)*ReOver15 - 40.0/15.0); }
  return odZ > 0.0 ? odZ : 0.0;
}

// ===================== W3: VishwakVemuru/Airfoil_Bench (MIT, 44-panel solver) =====================
function camberAt(x, m, p) {
  if (m === 0.0 || p === 0.0) return [0.0, 0.0];
  if (x < p) return [(m / (p * p)) * (2 * p * x - x * x), (2 * m / (p * p)) * (p - x)];
  const op = 1.0 - p;
  return [(m / (op * op)) * ((1 - 2 * p) + 2 * p * x - x * x), (2 * m / (op * op)) * (p - x)];
}
function dThicknessAt(x, t) {
  const xs = Math.max(x, 1e-4);
  return 5.0 * t * (0.2969 * 0.5 / Math.sqrt(xs) - 0.1260 - 0.7032 * xs + 0.8529 * xs * xs - 0.4060 * xs * xs * xs);
}
function solveAirfoilVerbatim(m, p, t, alpha, N) {
  const edges = new Float64Array(N + 1);
  for (let i = 0; i <= N; i++) edges[i] = 0.5 * (1.0 - Math.cos(Math.PI * i / N));
  const vx = new Float64Array(N), vy = new Float64Array(N);
  const cx = new Float64Array(N), cy = new Float64Array(N);
  const nx = new Float64Array(N), ny = new Float64Array(N);
  const sx = new Float64Array(N), sy = new Float64Array(N), Q = new Float64Array(N);
  for (let j = 0; j < N; j++) {
    const x1 = edges[j], x2 = edges[j + 1];
    const c1 = camberAt(x1, m, p), c2 = camberAt(x2, m, p);
    vx[j] = x1 + 0.25 * (x2 - x1); vy[j] = c1[0] + 0.25 * (c2[0] - c1[0]);
    const xcp = x1 + 0.75 * (x2 - x1);
    cx[j] = xcp; cy[j] = c1[0] + 0.75 * (c2[0] - c1[0]);
    const dcp = camberAt(xcp, m, p)[1];
    const th = Math.atan(dcp);
    nx[j] = -Math.sin(th); ny[j] = Math.cos(th);
    const xm = 0.5 * (x1 + x2);
    sx[j] = xm; sy[j] = camberAt(xm, m, p)[0];
    Q[j] = 2.0 * dThicknessAt(xm, t) * (x2 - x1);
  }
  const A = new Float64Array(N * N), RHS = new Float64Array(N);
  const inv2pi = 1.0 / (2.0 * Math.PI);
  const ux0 = Math.cos(alpha), uy0 = Math.sin(alpha);
  for (let i = 0; i < N; i++) {
    const row = i * N;
    let srcU = 0.0, srcV = 0.0;
    for (let j = 0; j < N; j++) {
      let dx = cx[i] - vx[j], dy = cy[i] - vy[j];
      let r2 = dx * dx + dy * dy; if (r2 === 0.0) r2 = 1e-9;
      A[row + j] = (-inv2pi * dy / r2) * nx[i] + (inv2pi * dx / r2) * ny[i];
      dx = cx[i] - sx[j]; dy = cy[i] - sy[j];
      r2 = dx * dx + dy * dy; if (r2 === 0.0) r2 = 1e-9;
      srcU += (Q[j] * inv2pi) * dx / r2;
      srcV += (Q[j] * inv2pi) * dy / r2;
    }
    RHS[i] = -((ux0 + srcU) * nx[i] + (uy0 + srcV) * ny[i]);
  }
  for (let k = 0; k < N; k++) {
    let piv = k, maxv = Math.abs(A[k * N + k]);
    for (let i = k + 1; i < N; i++) {
      const av = Math.abs(A[i * N + k]);
      if (av > maxv) { maxv = av; piv = i; }
    }
    if (piv !== k) {
      for (let j = k; j < N; j++) { const tmp = A[k * N + j]; A[k * N + j] = A[piv * N + j]; A[piv * N + j] = tmp; }
      const tr = RHS[k]; RHS[k] = RHS[piv]; RHS[piv] = tr;
    }
    const diag = A[k * N + k] || 1e-12;
    for (let i = k + 1; i < N; i++) {
      const f = A[i * N + k] / diag;
      const ri = i * N, rk = k * N;
      for (let j = k; j < N; j++) A[ri + j] -= f * A[rk + j];
      RHS[i] -= f * RHS[k];
    }
  }
  const G = new Float64Array(N);
  for (let i = N - 1; i >= 0; i--) {
    let s = RHS[i], ri = i * N;
    for (let j = i + 1; j < N; j++) s -= A[ri + j] * G[j];
    G[i] = s / (A[ri + i] || 1e-12);
  }
  let gSum = 0.0, cmSum = 0.0;
  for (let i = 0; i < N; i++) { gSum += G[i]; cmSum += G[i] * (0.25 - vx[i]); }
  return [-2.0 * gSum, -2.0 * cmSum];
}
function airfoilE2EWork(m, p, t, alpha, cl, cm) {
  const alphaDeg = alpha * (180.0 / Math.PI);
  const stallAngle = 10.5 + 28.0 * t - 12.0 * m;
  let cd = (0.0062 + 0.009 * t) + 0.011 * cl * cl;
  if (Math.abs(alphaDeg) > stallAngle) {
    const ex = Math.abs(alphaDeg) - stallAngle;
    cd += 0.002 * ex * ex + 0.03;
  }
  const ld = cd > 0 ? cl / cd : 0.0;
  let perim = 0.0;
  for (let k = 0; k <= 30; k++) {
    const x = 0.5 * (1.0 - Math.cos(Math.PI * k / 30.0));
    const yt = 5.0 * t * (0.2969 * Math.sqrt(x) - 0.126 * x - 0.3516 * x * x + 0.2843 * x * x * x - 0.1036 * x * x * x * x);
    perim += yt;
  }
  return cl + cm + ld * 1e-3 + perim * 1e-4;
}

// ===================== W4: debo-flow/Schrodinger-Equation-Solver (K4.1 & K4.3) =====================
function yukawaVerbatim(V0, R, E) {
  const N = 320, k = Math.sqrt(2.0 * E);
  const rMatch = Math.max(18.0 * R, 3.0 / k);
  const rEnd = rMatch + Math.max(Math.PI / (2.0 * k), 0.5 * R);
  const beta = 7.0, hs = 1.0 / N, ebM1 = Math.expm1(beta);
  const rGrid = new Float64Array(N + 1), rp = new Float64Array(N + 1), G = new Float64Array(N + 1);
  for (let i = 0; i <= N; i++) {
    const sv = i * hs;
    rGrid[i] = rEnd * (Math.expm1(beta * sv) / ebM1);
    rp[i] = rEnd * beta * (Math.exp(beta * sv) / ebM1);
  }
  for (let i = 1; i <= N; i++) {
    const rv = rGrid[i];
    const vv = -V0 * Math.exp(-rv / R) / rv;
    G[i] = rp[i] * rp[i] * (2.0 * vv - k * k) + 0.25 * beta * beta;
  }
  const am1 = -2.0 * V0, a0 = 2.0 * V0 / R - k * k, a1 = -V0 / (R * R);
  const c1 = am1 / 2.0, c2 = (am1 * c1 + a0) / 6.0, c3 = (am1 * c2 + a0 * c1 + a1) / 12.0;
  const uFrob = r => r * (1.0 + r * (c1 + r * (c2 + r * c3)));
  const w = new Float64Array(N + 1);
  w[1] = uFrob(rGrid[1]) / Math.sqrt(rp[1]);
  w[2] = uFrob(rGrid[2]) / Math.sqrt(rp[2]);
  const sc0 = Math.abs(w[1]) > 1e-30 ? Math.abs(w[1]) : 1.0;
  w[1] /= sc0; w[2] /= sc0;
  const h2_12 = (hs * hs) / 12.0;
  for (let i = 2; i < N; i++) {
    const cPrev = 1.0 - h2_12 * G[i - 1], cCurr = 2.0 + 10.0 * h2_12 * G[i], cNext = 1.0 - h2_12 * G[i + 1];
    w[i + 1] = (cCurr * w[i] - cPrev * w[i - 1]) / cNext;
    if (Math.abs(w[i + 1]) > 1e30) { for (let j = 0; j <= i + 1; j++) w[j] *= 1e-30; }
  }
  let idxM = 3, bestD = 1e30;
  for (let i = 3; i < N - 2; i++) { const d = Math.abs(rGrid[i] - rMatch); if (d < bestD) { bestD = d; idxM = i; } }
  const uM = w[idxM] * Math.sqrt(rp[idxM]);
  const uP2 = w[idxM + 2] * Math.sqrt(rp[idxM + 2]), uP1 = w[idxM + 1] * Math.sqrt(rp[idxM + 1]);
  const uM1 = w[idxM - 1] * Math.sqrt(rp[idxM - 1]), uM2 = w[idxM - 2] * Math.sqrt(rp[idxM - 2]);
  const upM = ((-uP2 + 8.0 * uP1 - 8.0 * uM1 + uM2) / (12.0 * hs)) / rp[idxM];
  const x = k * rGrid[idxM], jh = Math.sin(x), djh = Math.cos(x), nh = -Math.cos(x), dnh = Math.sin(x);
  const num = k * uM * djh - upM * jh, den = k * uM * dnh - upM * nh;
  return Math.abs(den) > 1e-30 ? Math.atan(num / den) : (num >= 0 ? 0.5 * Math.PI : -0.5 * Math.PI);
}
function dqptVerbatim(t, hi, hf) {
  const nk = 220, dk = Math.PI / nk;
  let sum = 0.0;
  for (let i = 0; i < nk; i++) {
    const k = (i + 0.5) * dk, ck = Math.cos(k), sk = Math.sin(k);
    const thI = 0.5 * Math.atan2(sk, hi - ck), thF = 0.5 * Math.atan2(sk, hf - ck);
    const sn = Math.sin(2.0 * (thF - thI));
    const epsF = 2.0 * Math.sqrt((hf - ck) * (hf - ck) + sk * sk);
    const snT = Math.sin(epsF * t);
    const g2 = Math.max(1e-15, 1.0 - sn * sn * snT * snT);
    sum += Math.log(g2);
  }
  return (-sum * dk) / (2.0 * Math.PI);
}

// ===================== W5: mgobbim/Plasma-transport-Explorer- (900-step 3D gcRK4) =====================
const E_CHG = 1.602176634e-19, MD_KG = 2.0 * 1.67262192369e-27;
function gcFieldJS(x, y, z, R0, B0, q, out) {
  let R = Math.hypot(x, y); if (R < 0.05) R = 0.05;
  const co = x / R, si = y / R, btor = B0 * R0 / R, cp = btor / (q * R0);
  const br = -cp * z, bz = cp * (R - R0);
  const Bx = br * co - btor * si, By = br * si + btor * co, Bz = bz;
  const mag = Math.sqrt(Bx * Bx + By * By + Bz * Bz);
  const im = 1.0 / mag;
  out[0] = Bx; out[1] = By; out[2] = Bz; out[3] = mag; out[4] = Bx * im; out[5] = By * im; out[6] = Bz * im;
}
const _f0 = new Float64Array(7), _f1 = new Float64Array(7), _f2 = new Float64Array(7);
const _f3 = new Float64Array(7), _f4 = new Float64Array(7), _f5 = new Float64Array(7), _f6 = new Float64Array(7);
function gcRHSJS(x, y, z, vp, R0, B0, q, mu, h, out) {
  gcFieldJS(x, y, z, R0, B0, q, _f0);
  gcFieldJS(x + h, y, z, R0, B0, q, _f1); gcFieldJS(x - h, y, z, R0, B0, q, _f2);
  gcFieldJS(x, y + h, z, R0, B0, q, _f3); gcFieldJS(x, y - h, z, R0, B0, q, _f4);
  gcFieldJS(x, y, z + h, R0, B0, q, _f5); gcFieldJS(x, y, z - h, R0, B0, q, _f6);
  const i2h = 0.5 / h;
  const gx = (_f1[3] - _f2[3]) * i2h, gy = (_f3[3] - _f4[3]) * i2h, gz = (_f5[3] - _f6[3]) * i2h;
  const cx = (_f3[6] - _f4[6]) * i2h - (_f5[5] - _f6[5]) * i2h;
  const cy = (_f5[4] - _f6[4]) * i2h - (_f1[6] - _f2[6]) * i2h;
  const cz = (_f1[5] - _f2[5]) * i2h - (_f3[4] - _f4[4]) * i2h;
  const fac = (MD_KG * vp) / E_CHG;
  const sx = _f0[0] + fac * cx, sy = _f0[1] + fac * cy, sz = _f0[2] + fac * cz;
  const iden = 1.0 / (_f0[4] * sx + _f0[5] * sy + _f0[6] * sz);
  const bcx = _f0[5] * gz - _f0[6] * gy, bcy = _f0[6] * gx - _f0[4] * gz, bcz = _f0[4] * gy - _f0[5] * gx;
  const mq = mu / E_CHG;
  out[0] = (vp * sx + mq * bcx) * iden;
  out[1] = (vp * sy + mq * bcy) * iden;
  out[2] = (vp * sz + mq * bcz) * iden;
  out[3] = -(mu / MD_KG) * (sx * gx + sy * gy + sz * gz) * iden;
}
const _k1 = new Float64Array(4), _k2 = new Float64Array(4), _k3 = new Float64Array(4), _k4 = new Float64Array(4);
function tokamakVerbatim(R0, B0, E_kev, r0, q, xi0, periodEst) {
  const v = Math.sqrt(2.0 * E_kev * 1000.0 * E_CHG / MD_KG);
  let x = R0 + r0, y = 0.0, z = 0.0, vp = v * xi0;
  gcFieldJS(x, y, z, R0, B0, q, _f0);
  const mu = 0.5 * MD_KG * v * v * (1.0 - xi0 * xi0) / _f0[3];
  const h = Math.max(2e-5, 1e-4 * R0);
  const dt = periodEst / 900.0, steps = 1125;
  let rMin = 1e30, rMax = -1e30, Tb = periodEst, foundTb = false, prevZ = 0.0;
  for (let k = 0; k <= steps; k++) {
    const R = Math.hypot(x, y), minor = Math.hypot(R - R0, z);
    if (minor < rMin) rMin = minor; if (minor > rMax) rMax = minor;
    if (k > 10 && !foundTb && vp > 0.0) {
      if (prevZ < 0.0 && z >= 0.0) { Tb = (k - 1 + (-prevZ / (z - prevZ))) * dt; foundTb = true; }
      else if (prevZ > 0.0 && z <= 0.0) { Tb = (k - 1 + (prevZ / (prevZ - z))) * dt; foundTb = true; }
    }
    prevZ = z;
    if (k < steps) {
      gcRHSJS(x, y, z, vp, R0, B0, q, mu, h, _k1);
      gcRHSJS(x + 0.5*dt*_k1[0], y + 0.5*dt*_k1[1], z + 0.5*dt*_k1[2], vp + 0.5*dt*_k1[3], R0, B0, q, mu, h, _k2);
      gcRHSJS(x + 0.5*dt*_k2[0], y + 0.5*dt*_k2[1], z + 0.5*dt*_k2[2], vp + 0.5*dt*_k2[3], R0, B0, q, mu, h, _k3);
      gcRHSJS(x + dt*_k3[0], y + dt*_k3[1], z + dt*_k3[2], vp + dt*_k3[3], R0, B0, q, mu, h, _k4);
      x += dt * (_k1[0] + 2*_k2[0] + 2*_k3[0] + _k4[0]) / 6.0;
      y += dt * (_k1[1] + 2*_k2[1] + 2*_k3[1] + _k4[1]) / 6.0;
      z += dt * (_k1[2] + 2*_k2[2] + 2*_k3[2] + _k4[2]) / 6.0;
      vp += dt * (_k1[3] + 2*_k2[3] + 2*_k3[3] + _k4[3]) / 6.0;
    }
  }
  return [rMax - rMin, Tb];
}
function tokamakE2EWork(R0, r0, dr, Tb) {
  const eps = r0 / R0, ft = Math.sqrt(2.0 * eps / (1.0 + eps));
  const Dneo = ft * dr * dr / Math.max(Tb, 1e-12);
  let projAcc = 0.0;
  for (let i = 0; i < 64; i++) {
    const th = i * (2.0 * Math.PI / 64.0), ph = i * 0.25;
    const R = R0 + (r0 + 0.5 * dr * Math.cos(th)) * Math.cos(th);
    const px = R * Math.cos(ph), py = R * Math.sin(ph), pz = r0 * Math.sin(th);
    projAcc += (-0.5 * px + 0.866 * py) + (-0.433 * px - 0.25 * py + 0.866 * pz);
  }
  return dr + Tb * 1e4 + Dneo * 1e-4 + projAcc * 1e-6;
}

// ===================== W6: Dengeninoglu/earth-history-sim (40x18 EBM) =====================
const D2R = Math.PI / 180.0;
function ebmVerbatim(Tm, L) {
  const NB = 18, Q = 340.25 * L, B = 1.8, Cc = 2.4;
  const s = new Float64Array(NB), w = new Float64Array(NB), T = new Float64Array(NB), al = new Float64Array(NB);
  let ws = 0.0;
  for (let i = 0; i < NB; i++) {
    const x = Math.sin((i + 0.5) * 5.0 * D2R);
    s[i] = 1.0 - 0.482 * (3.0 * x * x - 1.0) * 0.5;
    w[i] = Math.cos((i + 0.5) * 5.0 * D2R);
    ws += w[i]; al[i] = 0.3;
  }
  for (let i = 0; i < NB; i++) w[i] /= ws;
  for (let it = 0; it < 40; it++) {
    let Qa = 0.0;
    for (let i = 0; i < NB; i++) Qa += w[i] * Q * s[i] * (1.0 - al[i]);
    const A = Qa - B * Tm;
    for (let i = 0; i < NB; i++) {
      T[i] = (Q * s[i] * (1.0 - al[i]) - A + Cc * Tm) / (B + Cc);
      al[i] = 0.3 + 0.32 / (1.0 + Math.exp((T[i] + 10.0) / 2.5));
    }
  }
  let ice = 90.0;
  for (let i = 0; i < NB; i++) {
    if (T[i] < -10.0) {
      ice = i === 0 ? 0.0 : ((i - 0.5) * 5.0 + 5.0 * (T[i - 1] + 10.0) / (T[i - 1] - T[i]));
      break;
    }
  }
  let alb = 0.0;
  for (let i = 0; i < NB; i++) alb += w[i] * al[i];
  return [alb, ice];
}
function ebmE2EWork(Tm, L, alb, ice) {
  const S0 = 1361.0 * L, Qabs = 0.25 * S0 * (1.0 - alb);
  const Teq = Math.pow(Math.max(Qabs / 5.670374419e-8, 1.0), 0.25) - 273.15;
  const iceFrac = 1.0 - Math.sin(ice * D2R);
  return alb + ice * 1e-2 + (Tm - Teq) * 1e-4 + iceFrac * 1e-2;
}

// ===================== W7: neilbeckwith/rocket-launch-simulator (dt=0.1s RK4) =====================
const K34_MU = 3.986004418e14, K34_RE = 6371000.0, K34_G0 = 9.80665;
const K34_UPPER = 110570.0, K34_S1DRY = 24000.0, K34_S1PROP = 340000.0;
const K34_M0 = K34_UPPER + K34_S1DRY + K34_S1PROP;
const K34_AREA = Math.PI * 3.7 * 3.7 / 4.0, K34_SEAR = 0.88;
const K34_H = [0, 11000, 20000, 32000, 47000, 51000, 71000, 86000];
const K34_RHO = [1.225, 0.3639, 0.0880, 0.01322, 0.001427, 0.000861, 0.000064, 0.000006];
const K34_T = [288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65, 186.95];
const K34_SH = new Float64Array(7);
for (let i = 0; i < 7; i++) K34_SH[i] = (K34_H[i + 1] - K34_H[i]) / Math.log(K34_RHO[i] / K34_RHO[i + 1]);
function k34Deriv(t, x, y, vx, vy, pr1, twr, ispV, aggr, cd0, out) {
  const r = Math.hypot(x, y), h = Math.max(0.0, r - K34_RE);
  const ux = x / r, uy = y / r, ex = uy, ey = -ux;
  const mass = K34_UPPER + K34_S1DRY + (pr1 > 0.0 ? pr1 : 0.0);
  let idx = 0;
  for (let i = 1; i < 7; i++) if (h >= K34_H[i]) idx = i;
  const a0 = K34_H[idx], b0 = K34_H[idx + 1];
  const rho = K34_RHO[idx] * Math.exp(-(h - a0) / K34_SH[idx]);
  const Tair = h <= 86000.0 ? K34_T[idx] + (K34_T[idx + 1] - K34_T[idx]) * (h - a0) / (b0 - a0) : 186.95;
  const sound = Math.sqrt(401.87 * Tair), pr = (rho * Tair) / (1.225 * 288.15);
  const v = Math.hypot(vx, vy), mach = v / sound;
  const rise = 0.65 * Math.exp(-Math.pow((mach - 1.05) / 0.28, 2));
  const dec = mach > 1.2 ? 0.28 * (1.0 - Math.exp(-(mach - 1.2) / 1.8)) : 0.0;
  const cd = cd0 * (1.0 + rise - dec), drag = 0.5 * rho * v * v * cd * K34_AREA;
  const ir3 = 1.0 / (r * r * r);
  let ax = -K34_MU * x * ir3, ay = -K34_MU * y * ir3;
  if (v > 0.0) { ax -= (drag / mass) * (vx / v); ay -= (drag / mass) * (vy / v); }
  const vup = vx * ux + vy * uy, veast = vx * ex + vy * ey;
  const gamma = v > 1.0 ? Math.atan2(vup, veast) : 0.5 * Math.PI;
  const isp = ispV - (ispV * (1.0 - K34_SEAR)) * Math.min(1.0, Math.max(0.0, pr));
  const mdotF = (twr * K34_M0 * K34_G0 / K34_SEAR) / (ispV * K34_G0);
  let thr = Math.min(1.0, 4.5 * mass / (mdotF * isp));
  const q = 0.5 * rho * v * v;
  if (q > 25000.0) thr *= Math.min(1.0, Math.max(0.40, 25000.0 / Math.max(q, 1.0)));
  const mdot = mdotF * thr, T = mdot * isp * K34_G0;
  const kick = Math.min(1.0, Math.max(0.0, (t - 8.0) / 20.0)) * 3.1 * (0.75 + 0.25 * aggr) * D2R;
  const des = (t < 8.0 || h < 250.0) ? 0.5 * Math.PI : gamma - kick * (h < 20000.0 ? 1.0 : Math.exp(-(h - 20000.0) / 30000.0));
  const aoa = (q > 20000.0 ? 2.5 : (q > 2000.0 ? 4.0 : 10.0)) * D2R;
  let th = v < 60.0 ? des : Math.min(gamma + aoa, Math.max(gamma - aoa, des));
  if (th < -0.02) th = -0.02;
  const ct = Math.cos(th), st = Math.sin(th);
  ax += (T / mass) * (ct * ex + st * ux); ay += (T / mass) * (ct * ey + st * uy);
  const pm = (vup > 0.0 || h > 80000.0);
  out[0] = vx; out[1] = vy; out[2] = ax; out[3] = ay; out[4] = -mdot;
  out[5] = pm ? (K34_MU / (r * r)) * Math.sin(gamma) : 0.0;
  out[6] = pm ? drag / mass : 0.0;
}
const _rk1 = new Float64Array(7), _rk2 = new Float64Array(7), _rk3 = new Float64Array(7), _rk4 = new Float64Array(7);
function rocketVerbatim(twr, ispV, aggr, cd0) {
  let x = 0.0, y = K34_RE, vx = 0.0, vy = 0.0, pr1 = K34_S1PROP, t = 0.0, gL = 0.0, dL = 0.0;
  const dt = 0.1;
  for (let step = 0; step < 2500; step++) {
    if (pr1 <= 0.0) break;
    k34Deriv(t, x, y, vx, vy, pr1, twr, ispV, aggr, cd0, _rk1);
    gL += _rk1[5] * dt; dL += _rk1[6] * dt;
    k34Deriv(t, x + 0.5*dt*_rk1[0], y + 0.5*dt*_rk1[1], vx + 0.5*dt*_rk1[2], vy + 0.5*dt*_rk1[3], pr1 + 0.5*dt*_rk1[4], twr, ispV, aggr, cd0, _rk2);
    k34Deriv(t, x + 0.5*dt*_rk2[0], y + 0.5*dt*_rk2[1], vx + 0.5*dt*_rk2[2], vy + 0.5*dt*_rk2[3], pr1 + 0.5*dt*_rk2[4], twr, ispV, aggr, cd0, _rk3);
    k34Deriv(t, x + dt*_rk3[0], y + dt*_rk3[1], vx + dt*_rk3[2], vy + dt*_rk3[3], pr1 + dt*_rk3[4], twr, ispV, aggr, cd0, _rk4);
    x += (dt / 6.0) * (_rk1[0] + 2*_rk2[0] + 2*_rk3[0] + _rk4[0]);
    y += (dt / 6.0) * (_rk1[1] + 2*_rk2[1] + 2*_rk3[1] + _rk4[1]);
    vx += (dt / 6.0) * (_rk1[2] + 2*_rk2[2] + 2*_rk3[2] + _rk4[2]);
    vy += (dt / 6.0) * (_rk1[3] + 2*_rk2[3] + 2*_rk3[3] + _rk4[3]);
    pr1 = Math.max(0.0, pr1 + (dt / 6.0) * (_rk1[4] + 2*_rk2[4] + 2*_rk3[4] + _rk4[4]));
    t += dt;
  }
  return gL + dL;
}

// ===================== W8: JesusGalindez/threejs-ocean-simulator-skills (N22a+N22b) =====================
const R_T = 6371.0, R_A = 6431.0, R0_SKY = 6371.01;
const BR_R = 5.802e-3, BR_B = 33.1e-3, BMS = 3.996e-3, BME = BMS / 0.9;
const CO_R = 0.650e-3, CO_B = 0.085e-3, CIELO_MS = 0.1, MIE_G = 0.76;
function smoothstep(e0, e1, x) { const t = Math.min(1.0, Math.max(0.0, (x - e0) / (e1 - e0))); return t * t * (3.0 - 2.0 * t); }
function chapmanJS(X, h, c) {
  const cc = Math.sqrt(X + h);
  if (c >= 0.0) return (cc / (cc * c + 1.0)) * Math.exp(-h);
  const x0 = Math.sqrt(Math.max(1.0 - c * c, 0.0)) * (X + h);
  return 2.0 * Math.sqrt(x0) * Math.exp(X - x0) - (cc / (1.0 - cc * c)) * Math.exp(-h);
}
function transSolRB_JS(h, c, out) {
  const r = R_T + h, sHor = -Math.sqrt(Math.max(1.0 - (R_T / r) * (R_T / r), 0.0));
  const luz = smoothstep(sHor - 0.0046, sHor + 0.0046, c);
  if (luz <= 0.0) { out[0] = 0.0; out[1] = 0.0; return; }
  const cc = c > sHor ? c : sHor;
  const tR = chapmanJS(R_T / 8.0, h / 8.0, cc) * 8.0;
  const tM = chapmanJS(R_T / 1.2, h / 1.2, cc) * 1.2;
  const rs = R_T + 25.0;
  const mO = r < rs ? 1.0 / Math.sqrt(Math.max(1.0 - (r / rs) * (r / rs) * (1.0 - cc * cc), 0.0077)) : 1.0 / Math.max(cc, 0.09);
  const colO = 15.0 * Math.min(1.0, Math.max(0.0, (40.0 - h) / 30.0));
  out[0] = Math.exp(-(BR_R * tR + BME * tM + CO_R * colO * mO)) * luz;
  out[1] = Math.exp(-(BR_B * tR + BME * tM + CO_B * colO * mO)) * luz;
}
const _ts1 = new Float64Array(2), _ts2 = new Float64Array(2);
function n22VerbatimRB(dy, sy, cth) {
  const b = R0_SKY * dy, tMax = -b + Math.sqrt(b * b - R0_SKY * R0_SKY + R_A * R_A);
  const pR = (3.0 / (16.0 * Math.PI)) * (1.0 + cth * cth);
  const dm = Math.max(1.0 + MIE_G * MIE_G - 2.0 * MIE_G * cth, 1e-4);
  const pM = (1.0 - MIE_G * MIE_G) / (4.0 * Math.PI * dm * Math.sqrt(dm));
  const msFac = CIELO_MS / (4.0 * Math.PI);
  let Lr = 0.0, Lb = 0.0, tr = 0.0, tb = 0.0;
  for (let i = 0; i < 16; i++) {
    const u0 = i / 16.0, u1 = (i + 1) / 16.0;
    const t = tMax * (u0 + u1) * (u0 + u1) * 0.25, dt = tMax * (u1 * u1 - u0 * u0);
    const r = Math.sqrt(R0_SKY * R0_SKY + 2.0 * b * t + t * t), h = r - R_T;
    const cs = (R0_SKY * sy + t * cth) / r;
    const dR = Math.exp(-h / 8.0), dM = Math.exp(-h / 1.2), dO = Math.max(0.0, 1.0 - Math.abs(h - 25.0) / 15.0);
    const er = BR_R * dR + BME * dM + CO_R * dO, eb = BR_B * dR + BME * dM + CO_B * dO;
    tr += er * (dt * 0.5); tb += eb * (dt * 0.5);
    transSolRB_JS(h, cs, _ts1);
    const sm = smoothstep(-0.15, 0.02, cs);
    transSolRB_JS(h, (cs > 0.0 ? cs : 0.0) + 0.2, _ts2);
    const tmr = _ts2[0] * sm, tmb = _ts2[1] * sm;
    Lr += Math.exp(-tr) * ((BR_R * dR * pR + BMS * dM * pM) * _ts1[0] + (BR_R * dR + BMS * dM) * (0.5 * _ts1[0] + 0.5 * tmr) * msFac) * dt;
    Lb += Math.exp(-tb) * ((BR_B * dR * pR + BMS * dM * pM) * _ts1[1] + (BR_B * dR + BMS * dM) * (0.5 * _ts1[1] + 0.5 * tmb) * msFac) * dt;
    tr += er * (dt * 0.5); tb += eb * (dt * 0.5);
  }
  return Lr + Lb;
}

// ===================== W9: hectorolivella23-cmyk/Simulaci-n-Orbital (MIT, K10.2) =====================
function orbitalVerletVerbatim(n, e) {
  const r1 = 1.0 - e, r2 = 1.0 + e, d1 = 1.0 - n;
  let v1, v2;
  if (Math.abs(d1) < 1e-9) {
    const lr1 = Math.log(r1), lr2 = Math.log(r2);
    v1 = lr1 * (1.0 + 0.5 * d1 * lr1);
    v2 = lr2 * (1.0 + 0.5 * d1 * lr2);
  } else {
    v1 = Math.expm1(d1 * Math.log(r1)) / d1;
    v2 = Math.expm1(d1 * Math.log(r2)) / d1;
  }
  const L = Math.sqrt(2.0 * (v2 - v1) / (1.0 / (r1 * r1) - 1.0 / (r2 * r2)));
  let x = r1, y = 0.0, vx = 0.0, vy = L / r1;
  let phiAcc = 0.0, prevVr = 0.0;
  const pForce = -(n + 1.0), pDt = 1.0 - n;
  for (let step = 0; step < 20000; step++) {
    const r = Math.hypot(x, y);
    const v2s = vx * vx + vy * vy;
    const dt = 0.004 * r / Math.sqrt(v2s + Math.pow(r, pDt));
    const f0 = -Math.pow(r, pForce);
    vx += 0.5 * dt * f0 * x; vy += 0.5 * dt * f0 * y;
    const px = x, py = y;
    x += dt * vx; y += dt * vy;
    const r1s = Math.hypot(x, y);
    const f1 = -Math.pow(r1s, pForce);
    vx += 0.5 * dt * f1 * x; vy += 0.5 * dt * f1 * y;
    const dphi = Math.atan2(px * y - py * x, px * x + py * y);
    const vr = x * vx + y * vy;
    if (step > 5 && prevVr > 0.0 && vr <= 0.0) {
      phiAcc += (prevVr / (prevVr - vr)) * dphi;
      break;
    }
    phiAcc += dphi;
    prevVr = vr;
  }
  return phiAcc / Math.PI;
}
function orbitalE2EWork(n, e, thetaOverPi) {
  // Verbatim rosette-orbit 64-vertex analytical trail rendering & perihelion-shift HUD stats
  const dPhiDeg = 360.0 * (thetaOverPi - 1.0);
  const p0 = 1.0 - e * e;
  let trailAcc = 0.0;
  for (let k = 0; k < 64; k++) {
    const ang = k * (2.0 * Math.PI * thetaOverPi / 64.0);
    const rk = p0 / (1.0 + e * Math.cos(ang / Math.max(thetaOverPi, 0.2)));
    trailAcc += rk * (Math.cos(ang) + Math.sin(ang));
  }
  return thetaOverPi + dPhiDeg * 1e-4 + trailAcc * 1e-5;
}

// ===================== W10: maxmudov19960917-blip/IonSil (MIT, K10.5 energyForRp) =====================
function ionSilVerbatim(rho, k) {
  const nQuad = 600;
  const a = Math.log(1e-6);
  let lo = Math.log(1e-5), hi = Math.log(1e5);
  for (let it = 0; it < 50; it++) {
    const mid = 0.5 * (lo + hi);
    const h = (mid - a) / nQuad;
    let sum = 0.0;
    for (let j = 0; j <= nQuad; j++) {
      const E = Math.exp(a + h * j);
      const sE = Math.sqrt(E);
      const sn = E <= 30.0
        ? Math.log(1.0 + 1.1383 * E) / (2.0 * (E + 0.01321 * Math.pow(E, 0.21226) + 0.19593 * sE))
        : Math.log(E) / (2.0 * E);
      const f = E / (sn + k * sE);
      sum += (j === 0 || j === nQuad) ? 0.5 * f : f;
    }
    const R = sum * h;
    if (R < rho) lo = mid; else hi = mid;
  }
  return Math.exp(0.5 * (lo + hi));
}
function ionSilE2EWork(rho, k, eps) {
  // Verbatim IonSil keV beam-energy conversion + 64-bin Gaussian implantation depth profile
  const E_keV = eps * 11.42;
  const Rp_nm = rho * 18.5;
  const dRp_nm = Math.max(2.0, Rp_nm * (0.28 + 0.15 * k));
  const inv2s2 = 0.5 / (dRp_nm * dRp_nm);
  let profAcc = 0.0;
  for (let b = 0; b < 64; b++) {
    const z = b * (Rp_nm * 2.5 / 64.0) - Rp_nm;
    profAcc += Math.exp(-z * z * inv2s2);
  }
  return eps + E_keV * 1e-4 + profAcc * 1e-4;
}

// ===================== RUN ALL 10 WORLDS (30 TRIALS EACH) =====================
const out = {};

// W1: Caustic Volume (V8 kernel: 1,048,576 evals/trial)
{
  const rng = mulberry32(101), M = 16384, MASK = M - 1, N = 1048576;
  const R = new Float64Array(M), H = new Float64Array(M), D = new Float64Array(M);
  for (let i = 0; i < M; i++) { R[i] = 0.02 + rng() * 6.5; H[i] = 0.35 + rng() * 2.1; D[i] = 0.02 + rng() * 1.8; }
  let nanC = 0, infC = 0;
  for (let i = 0; i < M; i++) { const v = w1_ours(R[i], H[i], D[i]); if (Number.isNaN(v)) nanC++; if (!Number.isFinite(v)) infC++; }
  out.W1_caustic_volume = {
    sweep_evals: N,
    kernel: benchPaired30(
      () => { let s = 0; for (let i = 0; i < 100000; i++) { const j = i & MASK; s += w1_orig(R[j], H[j], D[j]); } return s; },
      () => { let s = 0; for (let i = 0; i < 100000; i++) { const j = i & MASK; s += w1_ours(R[j], H[j], D[j]); } return s; },
      () => { let s = 0; for (let i = 0; i < N; i++) { const j = i & MASK; s += w1_orig(R[j], H[j], D[j]); } return s; },
      () => { let s = 0; for (let i = 0; i < N; i++) { const j = i & MASK; s += w1_ours(R[j], H[j], D[j]); } return s; },
      1, TRIALS
    ),
    nan_count: nanC, inf_count: infC,
  };
}

// W2: Sky Islands Ozone (V8 kernel: 1,310,720 evals/trial)
{
  const rng = mulberry32(203), M = 16384, MASK = M - 1, N = 1310720;
  const H = new Float64Array(M), MU = new Float64Array(M);
  for (let i = 0; i < M; i++) {
    const h = 1.5 + rng() * 65.0;
    const mhz = -Math.sqrt(Math.max(0.0, 1.0 - Math.pow(RE_SI / (RE_SI + h), 2)));
    const u = rng(); H[i] = h; MU[i] = mhz + (1.0 - mhz) * u * u;
  }
  let nanC = 0, infC = 0;
  for (let i = 0; i < M; i++) { const v = w2_oz_ours(H[i], MU[i]); if (Number.isNaN(v)) nanC++; if (!Number.isFinite(v)) infC++; }
  out.W2_sky_islands = {
    sweep_evals: N,
    kernel: benchPaired30(
      () => { let s = 0; for (let i = 0; i < 60000; i++) { const j = i & MASK; s += w2_oz_orig(H[j], MU[j]); } return s; },
      () => { let s = 0; for (let i = 0; i < 60000; i++) { const j = i & MASK; s += w2_oz_ours(H[j], MU[j]); } return s; },
      () => { let s = 0; for (let i = 0; i < N; i++) { const j = i & MASK; s += w2_oz_orig(H[j], MU[j]); } return s; },
      () => { let s = 0; for (let i = 0; i < N; i++) { const j = i & MASK; s += w2_oz_ours(H[j], MU[j]); } return s; },
      1, TRIALS
    ),
    nan_count: nanC, inf_count: infC,
  };
}

// W3: Airfoil_Bench (MIT, UPGRADED Wave-5D K5.1 + Wave-5B K5.2, 200-pt polar sweep)
{
  const rng = mulberry32(301), N = 200;
  const Ms = new Float64Array(N), Ps = new Float64Array(N), Ts = new Float64Array(N), As = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    Ms[i] = rng() * 0.08; Ps[i] = 0.25 + rng() * 0.40; Ts[i] = 0.04 + rng() * 0.20; As[i] = -0.18 + rng() * 0.44;
  }
  let nanC = 0, infC = 0;
  for (let i = 0; i < N; i++) {
    const cl = k51_cl_ours(Ms[i], Ps[i], Ts[i], As[i]), cm = k52_cm_ours(Ms[i], Ps[i], Ts[i], As[i]);
    if (Number.isNaN(cl) || Number.isNaN(cm)) nanC++;
    if (!Number.isFinite(cl) || !Number.isFinite(cm)) infC++;
  }
  const runKOrig = () => { let s = 0; for (let i = 0; i < N; i++) { const r = solveAirfoilVerbatim(Ms[i], Ps[i], Ts[i], As[i], 44); s += r[0] + r[1]; } return s; };
  const runKOurs = () => { let s = 0; for (let i = 0; i < N; i++) s += k51_cl_ours(Ms[i], Ps[i], Ts[i], As[i]) + k52_cm_ours(Ms[i], Ps[i], Ts[i], As[i]); return s; };
  const runE2EOrig = () => { let s = 0; for (let i = 0; i < N; i++) { const r = solveAirfoilVerbatim(Ms[i], Ps[i], Ts[i], As[i], 44); s += airfoilE2EWork(Ms[i], Ps[i], Ts[i], As[i], r[0], r[1]); } return s; };
  const runE2EOurs = () => { let s = 0; for (let i = 0; i < N; i++) { const cl = k51_cl_ours(Ms[i], Ps[i], Ts[i], As[i]), cm = k52_cm_ours(Ms[i], Ps[i], Ts[i], As[i]); s += airfoilE2EWork(Ms[i], Ps[i], Ts[i], As[i], cl, cm); } return s; };
  const runE2EStub = () => { let s = 0; for (let i = 0; i < N; i++) s += airfoilE2EWork(Ms[i], Ps[i], Ts[i], As[i], 0.5, -0.05); return s; };
  out.W3_airfoil_bench = {
    sweep_evals: N,
    kernel: benchPaired30(runKOrig, () => { let s=0; for(let r=0;r<100;r++) s+=runKOurs(); return s; }, runKOrig, runKOurs, 200, TRIALS),
    e2e: benchTriple30(runE2EOrig, () => { let s=0; for(let r=0;r<50;r++) s+=runE2EOurs(); return s; }, () => { let s=0; for(let r=0;r<50;r++) s+=runE2EStub(); return s; }, runE2EOrig, runE2EOurs, runE2EStub, 50, 50, TRIALS),
    nan_count: nanC, inf_count: infC,
  };
}

// W4: debo-flow/Schrodinger-Equation-Solver (K4.1 Yukawa 400-pt + K4.3 DQPT 400-pt)
{
  const rng = mulberry32(401), N = 400;
  const V0 = new Float64Array(N), R = new Float64Array(N), En = new Float64Array(N);
  const T = new Float64Array(N), HI = new Float64Array(N), HF = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    V0[i] = 0.10 + rng() * 0.60; R[i] = 0.60 + rng() * 0.40; En[i] = 0.20 + rng() * 5.80;
    T[i] = 0.02 + rng() * 0.33; HI[i] = 1.50 + rng() * 1.00; HF[i] = 1.50 + rng() * 1.50;
  }
  let nanC = 0, infC = 0;
  for (let i = 0; i < N; i++) {
    const a = k41_yukawa_ours(V0[i], R[i], En[i]), b = k43_dqpt_ours(T[i], HI[i], HF[i]);
    if (Number.isNaN(a) || Number.isNaN(b)) nanC++;
    if (!Number.isFinite(a) || !Number.isFinite(b)) infC++;
  }
  const runYOrig = () => { let s = 0; for (let i = 0; i < N; i++) s += yukawaVerbatim(V0[i], R[i], En[i]); return s; };
  const runYOurs = () => { let s = 0; for (let i = 0; i < N; i++) s += k41_yukawa_ours(V0[i], R[i], En[i]); return s; };
  const runY_E2E_O = () => { let s = 0; for (let i = 0; i < N; i++) { const d0 = yukawaVerbatim(V0[i], R[i], En[i]); const sd = Math.sin(d0); const sig = (4.0 * Math.PI / (2.0 * En[i])) * sd * sd; s += d0 + sig * 1e-2 + Math.log1p(sig) * 1e-3; } return s; };
  const runY_E2E_C = () => { let s = 0; for (let i = 0; i < N; i++) { const d0 = k41_yukawa_ours(V0[i], R[i], En[i]); const sd = Math.sin(d0); const sig = (4.0 * Math.PI / (2.0 * En[i])) * sd * sd; s += d0 + sig * 1e-2 + Math.log1p(sig) * 1e-3; } return s; };
  const runY_E2E_S = () => { let s = 0; for (let i = 0; i < N; i++) { const d0 = 0.25 + 0.01 * V0[i]; const sd = Math.sin(d0); const sig = (4.0 * Math.PI / (2.0 * En[i])) * sd * sd; s += d0 + sig * 1e-2 + Math.log1p(sig) * 1e-3; } return s; };
  const runDOrig = () => { let s = 0; for (let i = 0; i < N; i++) s += dqptVerbatim(T[i], HI[i], HF[i]); return s; };
  const runDOurs = () => { let s = 0; for (let i = 0; i < N; i++) s += k43_dqpt_ours(T[i], HI[i], HF[i]); return s; };
  const runD_E2E_O = () => { let s = 0; for (let i = 0; i < N; i++) { const g = dqptVerbatim(T[i], HI[i], HF[i]); const L100 = Math.exp(-100.0 * g); s += g + L100 * 1e-2; } return s; };
  const runD_E2E_C = () => { let s = 0; for (let i = 0; i < N; i++) { const g = k43_dqpt_ours(T[i], HI[i], HF[i]); const L100 = Math.exp(-100.0 * g); s += g + L100 * 1e-2; } return s; };
  const runD_E2E_S = () => { let s = 0; for (let i = 0; i < N; i++) { const g = 0.01 * T[i]; const L100 = Math.exp(-100.0 * g); s += g + L100 * 1e-2; } return s; };
  out.W4_schrodinger_solver = {
    sweep_evals: N,
    K4_1_yukawa: {
      kernel: benchPaired30(runYOrig, () => { let s=0; for(let r=0;r<100;r++) s+=runYOurs(); return s; }, runYOrig, runYOurs, 100, TRIALS),
      e2e: benchTriple30(runY_E2E_O, () => { let s=0; for(let r=0;r<100;r++) s+=runY_E2E_C(); return s; }, () => { let s=0; for(let r=0;r<200;r++) s+=runY_E2E_S(); return s; }, runY_E2E_O, runY_E2E_C, runY_E2E_S, 100, 200, TRIALS),
    },
    K4_3_dqpt: {
      kernel: benchPaired30(runDOrig, () => { let s=0; for(let r=0;r<100;r++) s+=runDOurs(); return s; }, runDOrig, runDOurs, 100, TRIALS),
      e2e: benchTriple30(runD_E2E_O, () => { let s=0; for(let r=0;r<100;r++) s+=runD_E2E_C(); return s; }, () => { let s=0; for(let r=0;r<200;r++) s+=runD_E2E_S(); return s; }, runD_E2E_O, runD_E2E_C, runD_E2E_S, 100, 200, TRIALS),
    },
    nan_count: nanC, inf_count: infC,
  };
}

// W5: mgobbim/Plasma-transport-Explorer- (24-orbit sweep)
{
  const rng = mulberry32(501), N = 24;
  const R0 = new Float64Array(N), B0 = new Float64Array(N), Ek = new Float64Array(N);
  const r0 = new Float64Array(N), Q = new Float64Array(N), XI = new Float64Array(N), PEst = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    R0[i] = 3.0 + rng() * 5.0; B0[i] = 3.0 + rng() * 7.0;
    Ek[i] = Math.exp(Math.log(5.0) + rng() * Math.log(120.0 / 5.0));
    const eps = 0.10 + rng() * 0.20; r0[i] = eps * R0[i]; Q[i] = 1.2 + rng() * 2.3;
    const kp = 0.15 + rng() * 0.70; XI[i] = kp * Math.sqrt(2.0 * eps / (1.0 + eps));
    PEst[i] = k62_tb_ours(R0[i], B0[i], Ek[i], r0[i], Q[i], XI[i]);
  }
  let nanC = 0, infC = 0;
  for (let i = 0; i < N; i++) {
    const dr = k61_dr_ours(R0[i], B0[i], Ek[i], r0[i], Q[i], XI[i]);
    const tb = k62_tb_ours(R0[i], B0[i], Ek[i], r0[i], Q[i], XI[i]);
    if (Number.isNaN(dr) || Number.isNaN(tb)) nanC++;
    if (!Number.isFinite(dr) || !Number.isFinite(tb)) infC++;
  }
  const runKOrig = () => { let s = 0; for (let i = 0; i < N; i++) { const r = tokamakVerbatim(R0[i], B0[i], Ek[i], r0[i], Q[i], XI[i], PEst[i]); s += r[0] + r[1] * 1e4; } return s; };
  const runKOurs = () => { let s = 0; for (let i = 0; i < N; i++) s += k61_dr_ours(R0[i], B0[i], Ek[i], r0[i], Q[i], XI[i]) + k62_tb_ours(R0[i], B0[i], Ek[i], r0[i], Q[i], XI[i]) * 1e4; return s; };
  const runE2EOrig = () => { let s = 0; for (let i = 0; i < N; i++) { const r = tokamakVerbatim(R0[i], B0[i], Ek[i], r0[i], Q[i], XI[i], PEst[i]); s += tokamakE2EWork(R0[i], r0[i], r[0], r[1]); } return s; };
  const runE2EOurs = () => { let s = 0; for (let i = 0; i < N; i++) { const dr = k61_dr_ours(R0[i], B0[i], Ek[i], r0[i], Q[i], XI[i]), tb = k62_tb_ours(R0[i], B0[i], Ek[i], r0[i], Q[i], XI[i]); s += tokamakE2EWork(R0[i], r0[i], dr, tb); } return s; };
  const runE2EStub = () => { let s = 0; for (let i = 0; i < N; i++) s += tokamakE2EWork(R0[i], r0[i], 0.05, 1e-4); return s; };
  out.W5_plasma_transport = {
    sweep_evals: N,
    kernel: benchPaired30(runKOrig, () => { let s=0; for(let r=0;r<1000;r++) s+=runKOurs(); return s; }, runKOrig, runKOurs, 1000, TRIALS),
    e2e: benchTriple30(runE2EOrig, () => { let s=0; for(let r=0;r<200;r++) s+=runE2EOurs(); return s; }, () => { let s=0; for(let r=0;r<200;r++) s+=runE2EStub(); return s; }, runE2EOrig, runE2EOurs, runE2EStub, 200, 200, TRIALS),
    nan_count: nanC, inf_count: infC,
  };
}

// W6: Dengeninoglu/earth-history-sim (2,000-pt climate bifurcation sweep)
{
  const rng = mulberry32(601), N = 2000;
  const TM = new Float64Array(N), LL = new Float64Array(N);
  for (let i = 0; i < N; i++) { TM[i] = -10.0 + rng() * 22.0; LL[i] = 0.75 + rng() * 0.30; }
  let nanC = 0, infC = 0;
  for (let i = 0; i < N; i++) {
    const a = k63_alb_ours(TM[i], LL[i]), b = k64_ice_ours(TM[i], LL[i]);
    if (Number.isNaN(a) || Number.isNaN(b)) nanC++;
    if (!Number.isFinite(a) || !Number.isFinite(b)) infC++;
  }
  const runKOrig = () => { let s = 0; for (let i = 0; i < N; i++) { const r = ebmVerbatim(TM[i], LL[i]); s += r[0] + r[1] * 1e-2; } return s; };
  const runKOurs = () => { let s = 0; for (let i = 0; i < N; i++) s += k63_alb_ours(TM[i], LL[i]) + k64_ice_ours(TM[i], LL[i]) * 1e-2; return s; };
  const runE2EOrig = () => { let s = 0; for (let i = 0; i < N; i++) { const r = ebmVerbatim(TM[i], LL[i]); s += ebmE2EWork(TM[i], LL[i], r[0], r[1]); } return s; };
  const runE2EOurs = () => { let s = 0; for (let i = 0; i < N; i++) { const a = k63_alb_ours(TM[i], LL[i]), b = k64_ice_ours(TM[i], LL[i]); s += ebmE2EWork(TM[i], LL[i], a, b); } return s; };
  const runE2EStub = () => { let s = 0; for (let i = 0; i < N; i++) s += ebmE2EWork(TM[i], LL[i], 0.35, 65.0); return s; };
  out.W6_earth_history_sim = {
    sweep_evals: N,
    kernel: benchPaired30(runKOrig, () => { let s=0; for(let r=0;r<200;r++) s+=runKOurs(); return s; }, runKOrig, runKOurs, 200, TRIALS),
    e2e: benchTriple30(runE2EOrig, () => { let s=0; for(let r=0;r<50;r++) s+=runE2EOurs(); return s; }, () => { let s=0; for(let r=0;r<50;r++) s+=runE2EStub(); return s; }, runE2EOrig, runE2EOurs, runE2EStub, 50, 50, TRIALS),
    nan_count: nanC, inf_count: infC,
  };
}

// W7: neilbeckwith/rocket-launch-simulator (UPGRADED Wave-5 K3.4 211 ALU, 115.01 dB, 64-traj sweep)
{
  const rng = mulberry32(701), N = 64;
  const TWR = new Float64Array(N), ISP = new Float64Array(N), AG = new Float64Array(N), CD = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    TWR[i] = 1.90 + rng() * 0.60; ISP[i] = 310.0 + rng() * 70.0; AG[i] = 0.60 + rng() * 0.80; CD[i] = 0.15 + rng() * 0.40;
  }
  let nanC = 0, infC = 0;
  for (let i = 0; i < N; i++) { const v = k34_rocket_ours(TWR[i], ISP[i], AG[i], CD[i]); if (Number.isNaN(v)) nanC++; if (!Number.isFinite(v)) infC++; }
  const lnMR = Math.log(K34_M0 / (K34_UPPER + K34_S1DRY));
  const runKOrig = () => { let s = 0; for (let i = 0; i < N; i++) s += rocketVerbatim(TWR[i], ISP[i], AG[i], CD[i]); return s; };
  const runKOurs = () => { let s = 0; for (let i = 0; i < N; i++) s += k34_rocket_ours(TWR[i], ISP[i], AG[i], CD[i]); return s; };
  const runE2EOrig = () => {
    let bestNet = -1e9, s = 0;
    for (let i = 0; i < N; i++) {
      const dvL = rocketVerbatim(TWR[i], ISP[i], AG[i], CD[i]);
      const dvNet = K34_G0 * ISP[i] * lnMR - dvL;
      if (dvNet > bestNet) bestNet = dvNet;
      s += dvNet + Math.exp(-Math.max(0.0, 9300.0 - dvNet) / (K34_G0 * ISP[i]));
    }
    return s + bestNet * 1e-3;
  };
  const runE2EOurs = () => {
    let bestNet = -1e9, s = 0;
    for (let i = 0; i < N; i++) {
      const dvL = k34_rocket_ours(TWR[i], ISP[i], AG[i], CD[i]);
      const dvNet = K34_G0 * ISP[i] * lnMR - dvL;
      if (dvNet > bestNet) bestNet = dvNet;
      s += dvNet + Math.exp(-Math.max(0.0, 9300.0 - dvNet) / (K34_G0 * ISP[i]));
    }
    return s + bestNet * 1e-3;
  };
  const runE2EStub = () => {
    let bestNet = -1e9, s = 0;
    for (let i = 0; i < N; i++) {
      const dvNet = K34_G0 * ISP[i] * lnMR - 1350.0;
      if (dvNet > bestNet) bestNet = dvNet;
      s += dvNet + Math.exp(-Math.max(0.0, 9300.0 - dvNet) / (K34_G0 * ISP[i]));
    }
    return s + bestNet * 1e-3;
  };
  out.W7_rocket_launch = {
    sweep_evals: N,
    kernel: benchPaired30(runKOrig, () => { let s=0; for(let r=0;r<1000;r++) s+=runKOurs(); return s; }, runKOrig, runKOurs, 1000, TRIALS),
    e2e: benchTriple30(runE2EOrig, () => { let s=0; for(let r=0;r<500;r++) s+=runE2EOurs(); return s; }, () => { let s=0; for(let r=0;r<2000;r++) s+=runE2EStub(); return s; }, runE2EOrig, runE2EOurs, runE2EStub, 500, 2000, TRIALS),
    nan_count: nanC, inf_count: infC,
  };
}

// W8: JesusGalindez/threejs-ocean-simulator-skills (MIT, UPGRADED Wave-5 N22a + Wave-5C N22b, V8 65,536-texel bake)
{
  const rng = mulberry32(801), M = 8192, MASK = M - 1, N = 65536;
  const DY = new Float64Array(M), SY = new Float64Array(M), CTH = new Float64Array(M);
  for (let i = 0; i < M; i++) { DY[i] = 0.08 + rng() * 0.92; SY[i] = 0.10 + rng() * 0.90; CTH[i] = -0.70 + rng() * 1.55; }
  let nanC = 0, infC = 0;
  for (let i = 0; i < M; i++) {
    const v = n22_ours_sum_rb(DY[i], SY[i], CTH[i]);
    if (Number.isNaN(v)) nanC++;
    if (!Number.isFinite(v)) infC++;
  }
  const runKOrig = () => { let s = 0; for (let i = 0; i < N; i++) { const j = i & MASK; s += n22VerbatimRB(DY[j], SY[j], CTH[j]); } return s; };
  const runKOurs = () => { let s = 0; for (let i = 0; i < N; i++) { const j = i & MASK; s += n22_ours_sum_rb(DY[j], SY[j], CTH[j]); } return s; };
  out.W8_ocean_sky = {
    sweep_evals: N,
    kernel: benchPaired30(
      () => { let s = 0; for (let i = 0; i < 4000; i++) { const j = i & MASK; s += n22VerbatimRB(DY[j], SY[j], CTH[j]); } return s; },
      () => { let s = 0; for (let i = 0; i < 8000; i++) { const j = i & MASK; s += n22_ours_sum_rb(DY[j], SY[j], CTH[j]); } return s; },
      runKOrig, runKOurs, 2, TRIALS
    ),
    nan_count: nanC, inf_count: infC,
  };
}

// W9: hectorolivella23-cmyk/Simulaci-n-Orbital (MIT, NEW K10.2, 64-orbit rosette family sweep)
{
  const rng = mulberry32(901), N = 64;
  const NN = new Float64Array(N), EE = new Float64Array(N);
  for (let i = 0; i < N; i++) { NN[i] = 0.30 + rng() * 2.20; EE[i] = 0.02 + rng() * 0.73; }
  let nanC = 0, infC = 0;
  for (let i = 0; i < N; i++) {
    const v = k102_apsidal_ours(NN[i], EE[i]);
    if (Number.isNaN(v)) nanC++;
    if (!Number.isFinite(v)) infC++;
  }
  const runKOrig = () => { let s = 0; for (let i = 0; i < N; i++) s += orbitalVerletVerbatim(NN[i], EE[i]); return s; };
  const runKOurs = () => { let s = 0; for (let i = 0; i < N; i++) s += k102_apsidal_ours(NN[i], EE[i]); return s; };
  const runE2EOrig = () => { let s = 0; for (let i = 0; i < N; i++) s += orbitalE2EWork(NN[i], EE[i], orbitalVerletVerbatim(NN[i], EE[i])); return s; };
  const runE2EOurs = () => { let s = 0; for (let i = 0; i < N; i++) s += orbitalE2EWork(NN[i], EE[i], k102_apsidal_ours(NN[i], EE[i])); return s; };
  const runE2EStub = () => { let s = 0; for (let i = 0; i < N; i++) s += orbitalE2EWork(NN[i], EE[i], 1.0 / Math.sqrt(3.0 - NN[i])); return s; };
  out.W9_simulacion_orbital = {
    sweep_evals: N,
    kernel: benchPaired30(runKOrig, () => { let s=0; for(let r=0;r<1000;r++) s+=runKOurs(); return s; }, runKOrig, runKOurs, 2000, TRIALS),
    e2e: benchTriple30(runE2EOrig, () => { let s=0; for(let r=0;r<100;r++) s+=runE2EOurs(); return s; }, () => { let s=0; for(let r=0;r<100;r++) s+=runE2EStub(); return s; }, runE2EOrig, runE2EOurs, runE2EStub, 100, 100, TRIALS),
    nan_count: nanC, inf_count: infC,
  };
}

// W10: maxmudov19960917-blip/IonSil (MIT, NEW K10.5 energyForRp, 24-point recipe sweep)
{
  const rng = mulberry32(1001), N = 24;
  const RHO = new Float64Array(N), KK = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    RHO[i] = (i % 2 === 0) ? Math.exp(Math.log(0.2) + rng() * Math.log(200.0 / 0.2)) : (0.2 + rng() * 199.8);
    KK[i] = 0.08 + rng() * 0.32;
  }
  let nanC = 0, infC = 0;
  for (let i = 0; i < N; i++) {
    const v = k105_ionsil_ours(RHO[i], KK[i]);
    if (Number.isNaN(v)) nanC++;
    if (!Number.isFinite(v)) infC++;
  }
  const runKOrig = () => { let s = 0; for (let i = 0; i < N; i++) s += ionSilVerbatim(RHO[i], KK[i]); return s; };
  const runKOurs = () => { let s = 0; for (let i = 0; i < N; i++) s += k105_ionsil_ours(RHO[i], KK[i]); return s; };
  const runE2EOrig = () => { let s = 0; for (let i = 0; i < N; i++) s += ionSilE2EWork(RHO[i], KK[i], ionSilVerbatim(RHO[i], KK[i])); return s; };
  const runE2EOurs = () => { let s = 0; for (let i = 0; i < N; i++) s += ionSilE2EWork(RHO[i], KK[i], k105_ionsil_ours(RHO[i], KK[i])); return s; };
  const runE2EStub = () => { let s = 0; for (let i = 0; i < N; i++) { const xe = 0.5 * KK[i] * RHO[i]; s += ionSilE2EWork(RHO[i], KK[i], xe * xe); } return s; };
  out.W10_ionsil = {
    sweep_evals: N,
    kernel: benchPaired30(runKOrig, () => { let s=0; for(let r=0;r<2000;r++) s+=runKOurs(); return s; }, runKOrig, runKOurs, 5000, TRIALS),
    e2e: benchTriple30(runE2EOrig, () => { let s=0; for(let r=0;r<200;r++) s+=runE2EOurs(); return s; }, () => { let s=0; for(let r=0;r<200;r++) s+=runE2EStub(); return s; }, runE2EOrig, runE2EOurs, runE2EStub, 200, 200, TRIALS),
    nan_count: nanC, inf_count: infC,
  };
}

process.stdout.write(JSON.stringify(out));
"""
    return (
        js_body
        .replace("__N_TRIALS__", str(N_TRIALS))
        .replace("__GENERATED_FNS__", generated_fns)
    )


def run_node_v8_suite(champs: Dict[str, Any]) -> Dict[str, Any]:
    js_src = build_node_v8_script_v4(champs)
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
        tf.write(js_src)
        js_path = tf.name
    try:
        t0 = time.perf_counter()
        raw_out = subprocess.check_output(["node", js_path], text=True, timeout=360)
        elapsed = round(time.perf_counter() - t0, 2)
        raw = json.loads(raw_out)
        raw["_elapsed_sec"] = elapsed
        return raw
    finally:
        try:
            os.remove(js_path)
        except OSError:
            pass


# ============================================================================
# Visual & Continuum Parity Audit (Exact FP32 / 8-bit sRGB PSNR / Gaussian SSIM)
# ============================================================================
def _w1_exact_fp64(R, H, D):
    eta = 1.333
    lo, hi = np.zeros_like(R), R.copy()
    r = R * H / (H + D / eta + 1e-12)
    for _ in range(40):
        a = np.hypot(r, H); dr = R - r; b = np.hypot(dr, D)
        f = r / a - eta * dr / b
        lo = np.where(f < 0.0, r, lo); hi = np.where(f > 0.0, r, hi)
        df = (H * H) / (a * a * a) + eta * (D * D) / (b * b * b)
        rn = r - f / np.maximum(df, 1e-15)
        r = np.where((rn <= lo) | (rn >= hi), 0.5 * (lo + hi), rn)
    return r


def _w1_orig_fp32(R, H, D):
    R32, H32, D32 = R.astype(np.float32), H.astype(np.float32), D.astype(np.float32)
    eta = np.float32(1.333)
    r = R32 * H32 / (H32 + D32 / eta + np.float32(1e-4))
    H2, D2 = H32 * H32, D32 * D32
    for _ in range(3):
        a = np.sqrt(r * r + H2); dr = R32 - r; b = np.sqrt(dr * dr + D2 + np.float32(1e-8))
        f = r / a - eta * dr / b
        df = H2 / (a * a * a) + eta * D2 / (b * b * b) + np.float32(1e-5)
        r = np.clip(r - f / df, np.float32(0.0), R32)
    return r


def _w1_wave1_fp32(R, H, D):
    dt = np.float32
    R32, H32, D32 = R.astype(dt), H.astype(dt), D.astype(dt)
    eta = dt(1.333); m = dt(1.333 * 1.333 - 1.0)
    eH = eta * H32; invL = dt(1.0) / (eH + D32)
    al = D32 * invL; om = eH * invL; t = R32 * invL; u2 = t * t * m; alu2 = al * u2
    q0 = alu2 + dt(0.43)
    s0 = om + al / (q0 * q0 + dt(0.61))
    g0 = s0 * s0; r2 = u2 + g0; r1 = np.sqrt(r2); r3 = r2 * r1
    s1 = (om * r3 + al * g0 * s0) / (r3 - alu2)
    g1 = s1 * s1; r2_2 = u2 + g1; r_2 = np.sqrt(r2_2); r3_2 = r2_2 * r_2
    return (R32 * om * (r3_2 - alu2)) / (om * r3_2 + al * g1 * s1)


def render_w1_parity() -> Dict[str, Any]:
    W, H_px = 512, 288
    lamps_pos = np.array([[-2.35, 0.42, -1.10], [0.15, 0.65, 0.95], [2.55, 0.36, -0.75]], dtype=np.float32)
    lamps_col = np.array([[1.15, 0.88, 0.55], [0.62, 0.96, 1.15], [1.08, 0.68, 0.48]], dtype=np.float32)
    u = np.linspace(-1.0, 1.0, W, dtype=np.float32); v = np.linspace(-1.0, 1.0, H_px, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    ro = np.array([0.0, -0.35, 3.8], dtype=np.float32)
    rd_x = uu * np.float32(1.15); rd_y = vv * np.float32(0.42) - np.float32(0.24); rd_z = np.full_like(uu, -1.65)
    rd_l = np.sqrt(rd_x * rd_x + rd_y * rd_y + rd_z * rd_z)
    rd_x /= rd_l; rd_y /= rd_l; rd_z /= rd_l
    img_ex = np.zeros((H_px, W, 3), dtype=np.float64)
    img_or = np.zeros((H_px, W, 3), dtype=np.float64)
    img_cl = np.zeros((H_px, W, 3), dtype=np.float64)
    kd = np.array([0.42, 0.14, 0.09], dtype=np.float64)
    t_render = np.linspace(0.6, 5.6, 16, dtype=np.float32); dt_r = float(t_render[1] - t_render[0])

    for tv in t_render:
        px = ro[0] + rd_x * tv; py = np.minimum(ro[1] + rd_y * tv, np.float32(-0.03)); pz = ro[2] + rd_z * tv
        depth = np.maximum(-py.astype(np.float64), 0.03)
        trans_view = np.exp(-kd[None, None, :] * (depth[:, :, None] + float(tv) * 0.25))
        for li in range(3):
            lp = lamps_pos[li]
            dx, dz = px - lp[0], pz - lp[2]
            Rs = np.maximum(np.hypot(dx, dz), np.float32(1e-4))
            dir_x, dir_z = dx / Rs, dz / Rs
            Ha = np.full_like(Rs, lp[1]); Da = np.maximum(-py, np.float32(0.03))
            r_ex = _w1_exact_fp64(Rs.astype(np.float64), Ha.astype(np.float64), Da.astype(np.float64))
            r_or = _w1_orig_fp32(Rs, Ha, Da).astype(np.float64)
            r_cl = _w1_wave1_fp32(Rs, Ha, Da).astype(np.float64)
            for rv, dst in ((r_ex, img_ex), (r_or, img_or), (r_cl, img_cl)):
                ex_x = float(lp[0]) + dir_x.astype(np.float64) * rv
                ex_z = float(lp[2]) + dir_z.astype(np.float64) * rv
                wx, wy, wz = px.astype(np.float64) - ex_x, py.astype(np.float64), pz.astype(np.float64) - ex_z
                wlen = np.sqrt(wx * wx + wy * wy + wz * wz + 1e-12)
                lx, ly, lz = wx / wlen, wy / wlen, wz / wlen
                caust = 0.55 + 0.45 * (0.5 + 0.5 * np.sin(ex_x * 2.8 + np.cos(ex_z * 2.1)) * np.cos(ex_z * 3.1 - np.sin(ex_x * 1.9))) ** 2
                mu_s = rd_x.astype(np.float64) * lx + rd_y.astype(np.float64) * ly + rd_z.astype(np.float64) * lz
                phase = (1.0 - 0.62 * 0.62) / (4.0 * math.pi * np.power(1.3844 - 1.24 * mu_s, 1.5))
                att = 1.0 / (0.35 + (rv * rv + float(lp[1]) ** 2) * 0.45 + wlen * wlen * 0.35)
                dst += (caust * phase * att * dt_r)[:, :, None] * trans_view * lamps_col[li][None, None, :]

    srgb_ex = aces_tonemap_srgb(img_ex, exposure=4.5)
    srgb_or = aces_tonemap_srgb(img_or, exposure=4.5)
    srgb_cl = aces_tonemap_srgb(img_cl, exposure=4.5)
    rng = np.random.default_rng(101)
    R_s = rng.uniform(0.02, 6.5, 4096); H_s = rng.uniform(0.35, 2.45, 4096); D_s = rng.uniform(0.02, 1.82, 4096)
    y_ex = _w1_exact_fp64(R_s, H_s, D_s)
    y_or = _w1_orig_fp32(R_s, H_s, D_s).astype(np.float64)
    y_cl = _w1_wave1_fp32(R_s, H_s, D_s).astype(np.float64)
    return {
        "loop_vs_oracle_db": psnr_db(y_ex, y_or),
        "ours_vs_oracle_db": psnr_db(y_ex, y_cl),
        "visual_orig_vs_oracle": visual_parity_pack(img_ex, img_or, srgb_ex, srgb_or),
        "visual_ours_vs_oracle": visual_parity_pack(img_ex, img_cl, srgb_ex, srgb_cl),
    }


def render_w2_parity() -> Dict[str, Any]:
    sys.path.insert(0, str(ROOT / "code-supp"))
    import run_live_v2_verify as v2
    sky_ex = v2.render_w3_sky_islands(lambda h, m: v2._od3_exact_fp64(h, m, v2.RE_SI, v2.HTOP_SI), sun_el_deg=2.5)
    sky_or = v2.render_w3_sky_islands(lambda h, m: v2._od3_loop_fp32(h, m, v2.RE_SI, v2.RA_SI, 12, False), sun_el_deg=2.5)
    sky_cl = v2.render_w3_sky_islands(lambda h, m: v2._od3_closed_fp32(h, m, v2.RE_SI, v2.HTOP_SI), sun_el_deg=2.5)
    exp_s = 2.4 / max(float(np.percentile(sky_ex, 99.5)), 1e-6)
    srgb_ex = aces_tonemap_srgb(sky_ex, exposure=exp_s)
    srgb_or = aces_tonemap_srgb(sky_or, exposure=exp_s)
    srgb_cl = aces_tonemap_srgb(sky_cl, exposure=exp_s)
    rng = np.random.default_rng(203)
    h_s = rng.uniform(1.5, 65.0, 4096)
    mhz = -np.sqrt(np.maximum(0.0, 1.0 - (v2.RE_SI / (v2.RE_SI + h_s)) ** 2))
    mu_s = mhz + (1.0 - mhz) * (rng.uniform(0.0, 1.0, 4096) ** 2)
    oz_ex = v2._exact_ozone_fp64(h_s, mu_s, h_oz=25.0, dh=15.0, RE=v2.RE_SI)
    oz_or = v2._ozone_loop_fp32(h_s, mu_s, v2.RE_SI, v2.RA_SI, 12).astype(np.float64)
    oz_cl = v2._ozone_closed_F31_fp32(h_s, mu_s, v2.RE_SI).astype(np.float64)
    return {
        "loop_vs_oracle_db": psnr_db(oz_ex, oz_or),
        "ours_vs_oracle_db": psnr_db(oz_ex, oz_cl),
        "visual_orig_vs_oracle": visual_parity_pack(sky_ex, sky_or, srgb_ex, srgb_or),
        "visual_ours_vs_oracle": visual_parity_pack(sky_ex, sky_cl, srgb_ex, srgb_cl),
    }


def render_w8_parity_v4(champs: Dict[str, Any]) -> Dict[str, Any]:
    """Render 256x128 daylight hemisphere for upgraded Wave-5 N22a + Wave-5C N22b."""
    sys.path.insert(0, '.')
    import stage1_wave2_E as s1e

    W, H_px = 256, 128
    u = (np.arange(W, dtype=np.float64) + 0.5) / W
    v = (np.arange(H_px, dtype=np.float64) + 0.5) / H_px
    uu, vv = np.meshgrid(u, v)
    az = (uu - 0.5) * 2.0 * math.pi
    dy = 0.08 + 0.92 * vv
    hlen = np.sqrt(np.maximum(0.0, 1.0 - dy * dy))
    dx = np.cos(az) * hlen
    sy_val = 0.35
    sh = math.sqrt(1.0 - sy_val * sy_val)
    cth = np.clip(dx * sh + dy * sy_val, -0.70, 0.85)
    sy = np.full_like(dy, sy_val)
    X_grid = np.column_stack([dy.ravel(), sy.ravel(), cth.ravel()])

    Lb_ex, Lr_ex = s1e.eval_n22_oracle(X_grid, n_panels=8)
    Lb_or, Lr_or = s1e._n22_verbatim_batch_nb(X_grid, True)
    Lb_cl = eval_n22_wave5_numpy(champs["N22a_v4"]["ours"]["expr_phi"], X_grid[:, 0], X_grid[:, 1], X_grid[:, 2], np.float32).astype(np.float64)
    Lr_cl = eval_n22_wave5_numpy(champs["N22b_v4"]["ours"]["expr_phi"], X_grid[:, 0], X_grid[:, 1], X_grid[:, 2], np.float32).astype(np.float64)

    def _to_sky_rgb(Lr, Lb):
        Lr2, Lb2 = Lr.reshape(H_px, W), Lb.reshape(H_px, W)
        Lg2 = 0.55 * Lr2 + 0.45 * Lb2
        L = np.stack([Lr2, Lg2, Lb2], axis=-1)
        t = np.maximum(0.0, L * 15.0 + np.array([0.0, 0.0003, 0.00075])[None, None, :])
        sunfade = np.clip((sy_val + 0.06) / 0.36, 0.0, 1.0)
        sunfade = sunfade * sunfade * (3.0 - 2.0 * sunfade)
        lum = 0.299 * t[..., 0] + 0.587 * t[..., 1] + 0.114 * t[..., 2]
        lc = np.power(np.maximum(lum, 1e-6), 1.0 / (1.2 + 0.3 * sunfade))
        col = np.clip(t * (lc / np.maximum(lum, 1e-4))[..., None], 0.0, 1.0)
        srgb = np.power(col, 1.0 / 2.2)
        return L, srgb

    hdr_ex, srgb_ex = _to_sky_rgb(Lr_ex, Lb_ex)
    hdr_or, srgb_or = _to_sky_rgb(Lr_or, Lb_or)
    hdr_cl, srgb_cl = _to_sky_rgb(Lr_cl, Lb_cl)
    return {
        "N22a_blue_loop_vs_oracle_db": psnr_db(Lb_ex, Lb_or),
        "N22a_blue_ours_vs_oracle_db": psnr_db(Lb_ex, Lb_cl),
        "N22b_red_loop_vs_oracle_db": psnr_db(Lr_ex, Lr_or),
        "N22b_red_ours_vs_oracle_db": psnr_db(Lr_ex, Lr_cl),
        "visual_orig_vs_oracle": visual_parity_pack(hdr_ex, hdr_or, srgb_ex, srgb_or),
        "visual_ours_vs_oracle": visual_parity_pack(hdr_ex, hdr_cl, srgb_ex, srgb_cl),
    }


def _naca_panel_eval_np(X: np.ndarray, N: int = 44, dtype=np.float64) -> Tuple[np.ndarray, np.ndarray]:
    m_arr = X[:, 0].astype(dtype)
    p_arr = X[:, 1].astype(dtype)
    t_arr = X[:, 2].astype(dtype)
    a_arr = X[:, 3].astype(dtype)
    beta = np.linspace(dtype(0.0), dtype(math.pi), N + 1, dtype=dtype)
    edges = dtype(0.5) * (dtype(1.0) - np.cos(beta))
    x1, x2 = edges[:-1], edges[1:]
    dxp = x2 - x1
    vx = x1 + dtype(0.25) * dxp
    cx = x1 + dtype(0.75) * dxp
    xm = dtype(0.5) * (x1 + x2)

    def _camber(x_row, m_col, p_col):
        lt = x_row[None, :] < p_col[:, None]
        p2 = np.maximum(p_col[:, None] ** 2, dtype(1e-12))
        op = dtype(1.0) - p_col[:, None]
        op2 = np.maximum(op ** 2, dtype(1e-12))
        yc = np.where(lt, (m_col[:, None] / p2) * (dtype(2.0) * p_col[:, None] * x_row[None, :] - x_row[None, :] ** 2),
                      (m_col[:, None] / op2) * ((dtype(1.0) - dtype(2.0) * p_col[:, None]) + dtype(2.0) * p_col[:, None] * x_row[None, :] - x_row[None, :] ** 2))
        dyc = np.where(lt, (dtype(2.0) * m_col[:, None] / p2) * (p_col[:, None] - x_row[None, :]),
                       (dtype(2.0) * m_col[:, None] / op2) * (p_col[:, None] - x_row[None, :]))
        zero_m = (m_col[:, None] == dtype(0.0))
        return np.where(zero_m, dtype(0.0), yc), np.where(zero_m, dtype(0.0), dyc)

    y1, _ = _camber(x1, m_arr, p_arr)
    y2, _ = _camber(x2, m_arr, p_arr)
    _, dyc_cp = _camber(cx, m_arr, p_arr)
    ym, _ = _camber(xm, m_arr, p_arr)
    vy = y1 + dtype(0.25) * (y2 - y1)
    cy = y1 + dtype(0.75) * (y2 - y1)
    th = np.arctan(dyc_cp)
    nx, ny = -np.sin(th), np.cos(th)
    xs = np.maximum(xm, dtype(1e-4))
    dT_base = dtype(10.0) * (dtype(0.2969 * 0.5) / np.sqrt(xs) - dtype(0.1260) - dtype(0.7032) * xs + dtype(0.8529) * xs ** 2 - dtype(0.4060) * xs ** 3)
    Q = t_arr[:, None] * (dT_base * dxp)[None, :]
    inv2pi = dtype(1.0 / (2.0 * math.pi))

    dx_v = cx[None, :, None] - vx[None, None, :]
    dy_v = cy[:, :, None] - vy[:, None, :]
    r2_v = np.where(dx_v * dx_v + dy_v * dy_v == dtype(0.0), dtype(1e-9), dx_v * dx_v + dy_v * dy_v)
    A = (-inv2pi * dy_v / r2_v) * nx[:, :, None] + (inv2pi * dx_v / r2_v) * ny[:, :, None]

    dx_s = cx[None, :, None] - xm[None, None, :]
    dy_s = cy[:, :, None] - ym[:, None, :]
    r2_s = np.where(dx_s * dx_s + dy_s * dy_s == dtype(0.0), dtype(1e-9), dx_s * dx_s + dy_s * dy_s)
    srcU = np.sum((Q[:, None, :] * inv2pi) * dx_s / r2_s, axis=2)
    srcV = np.sum((Q[:, None, :] * inv2pi) * dy_s / r2_s, axis=2)
    RHS = -((np.cos(a_arr)[:, None] + srcU) * nx + (np.sin(a_arr)[:, None] + srcV) * ny)
    G = np.linalg.solve(A, RHS[..., None])[..., 0]
    cl = -dtype(2.0) * np.sum(G, axis=1)
    cm = -dtype(2.0) * np.sum(G * (dtype(0.25) - vx[None, :]), axis=1)
    return cl.astype(np.float64), cm.astype(np.float64)


def render_w3_airfoil_2d_parity_v4(champs: Dict[str, Any]) -> Dict[str, Any]:
    G = 32
    al = np.linspace(-0.18, 0.26, G)
    mm = np.linspace(0.0, 0.08, G)
    AA, MM = np.meshgrid(al, mm)
    X = np.column_stack([MM.ravel(), np.full(G * G, 0.40), np.full(G * G, 0.12), AA.ravel()])
    cl_ex, cm_ex = _naca_panel_eval_np(X, N=200, dtype=np.float64)
    cl_or, cm_or = _naca_panel_eval_np(X, N=44, dtype=np.float32)
    inp = {"m": X[:, 0], "p": X[:, 1], "t": X[:, 2], "a": X[:, 3]}
    cl_cl = eval_ssa_numpy(champs["K5.1_v4"]["new_champion"]["ssa_lines"], inp, np.float32).astype(np.float64)
    cm_cl = eval_ssa_numpy(champs["K5.2_v4"]["new_champion"]["ssa_lines"], inp, np.float32).astype(np.float64)
    vmin, vmax = float(np.min(cl_ex)), float(np.max(cl_ex))
    s_ex = viridis_colormap(cl_ex.reshape(G, G), vmin, vmax)
    s_or = viridis_colormap(cl_or.reshape(G, G), vmin, vmax)
    s_cl = viridis_colormap(cl_cl.reshape(G, G), vmin, vmax)
    return {
        "grid_cl_loop_vs_oracle_db": psnr_db(cl_ex, cl_or),
        "grid_cl_ours_vs_oracle_db": psnr_db(cl_ex, cl_cl),
        "grid_cm_loop_vs_oracle_db": psnr_db(cm_ex, cm_or),
        "grid_cm_ours_vs_oracle_db": psnr_db(cm_ex, cm_cl),
        "visual_orig_vs_oracle": visual_parity_pack(s_ex, s_or, s_ex, s_or),
        "visual_ours_vs_oracle": visual_parity_pack(s_ex, s_cl, s_ex, s_cl),
    }


def render_w6_climate_2d_parity(champs: Dict[str, Any]) -> Dict[str, Any]:
    sys.path.insert(0, '.')
    import stage1_datasets as s1d
    G = 64
    tm = np.linspace(-10.0, 12.0, G)
    ll = np.linspace(0.75, 1.05, G)
    TT, LL = np.meshgrid(tm, ll)
    X = np.column_stack([TT.ravel(), LL.ravel()])
    alb_ex, ice_ex = s1d.eval_ebm_oracle(X, n_gl=48)
    alb_or, ice_or = s1d.eval_ebm_verbatim(X, dtype=np.float32)
    inp = {"Tm": X[:, 0], "L": X[:, 1]}
    alb_cl = eval_ssa_numpy(champs["K6.3"]["ours"]["ssa_program"], inp, np.float32).astype(np.float64)
    ice_cl = eval_ssa_numpy(champs["K6.4"]["ours"]["ssa_program"], inp, np.float32).astype(np.float64)
    vmin, vmax = float(np.min(alb_ex)), float(np.max(alb_ex))
    s_ex = viridis_colormap(alb_ex.reshape(G, G), vmin, vmax)
    s_or = viridis_colormap(alb_or.reshape(G, G), vmin, vmax)
    s_cl = viridis_colormap(alb_cl.reshape(G, G), vmin, vmax)
    return {
        "grid_alb_loop_vs_oracle_db": psnr_db(alb_ex, alb_or),
        "grid_alb_ours_vs_oracle_db": psnr_db(alb_ex, alb_cl),
        "grid_ice_loop_vs_oracle_db": psnr_db(ice_ex, ice_or),
        "grid_ice_ours_vs_oracle_db": psnr_db(ice_ex, ice_cl),
        "visual_orig_vs_oracle": visual_parity_pack(s_ex, s_or, s_ex, s_or),
        "visual_ours_vs_oracle": visual_parity_pack(s_ex, s_cl, s_ex, s_cl),
    }


def _apsidal_oracle_np(n_arr: np.ndarray, e_arr: np.ndarray, n_gl: int = 80) -> np.ndarray:
    """Self-contained GL-80 apsidal precession continuum oracle (zero PySR import)."""
    ug, wg = leggauss(n_gl)
    psi = 0.5 * math.pi * (ug + 1.0)
    w_psi = 0.5 * math.pi * wg
    cp, sp_v = np.cos(psi)[None, :], np.sin(psi)[None, :]
    n = n_arr[:, None]; e = e_arr[:, None]
    r1 = 1.0 - e; r2 = 1.0 + e
    d1 = 1.0 - n
    near1 = np.abs(d1) < 1e-8
    lr1, lr2 = np.log(r1), np.log(r2)
    v1 = np.where(near1, lr1 * (1.0 + 0.5 * d1 * lr1 + (d1 * lr1) ** 2 / 6.0), np.expm1(d1 * lr1) / np.where(near1, 1.0, d1))
    v2 = np.where(near1, lr2 * (1.0 + 0.5 * d1 * lr2 + (d1 * lr2) ** 2 / 6.0), np.expm1(d1 * lr2) / np.where(near1, 1.0, d1))
    inv1, inv2 = 1.0 / (r1 * r1), 1.0 / (r2 * r2)
    L2 = 2.0 * (v2 - v1) / (inv1 - inv2)
    L = np.sqrt(L2)
    E = v1 + 0.5 * L2 * inv1
    r = 1.0 - e * cp
    lr = np.log(r)
    vr = np.where(near1, lr * (1.0 + 0.5 * d1 * lr + (d1 * lr) ** 2 / 6.0), np.expm1(d1 * lr) / np.where(near1, 1.0, d1))
    rad = np.maximum(2.0 * (E - vr) - L2 / (r * r), 1e-30)
    integrand = (e * sp_v * L) / (r * r * np.sqrt(rad))
    return (np.sum(integrand * w_psi[None, :], axis=1) / math.pi).astype(np.float64)


def render_w9_orbital_2d_parity(champs: Dict[str, Any]) -> Dict[str, Any]:
    """2D power-law apsidal precession phase map (n x e, 32x32 grid) visual & field parity."""
    G = 32
    nn = np.linspace(0.30, 2.50, G)
    ee = np.linspace(0.02, 0.75, G)
    NN, EE = np.meshgrid(nn, ee)
    th_ex = _apsidal_oracle_np(NN.ravel(), EE.ravel(), n_gl=80)
    th_cl = eval_ssa_numpy(champs["K10.2"]["ours"]["ssa"], {"n": NN.ravel(), "e": EE.ravel()}, np.float32).astype(np.float64)
    vmin, vmax = float(np.min(th_ex)), float(np.max(th_ex))
    s_ex = viridis_colormap(th_ex.reshape(G, G), vmin, vmax)
    s_cl = viridis_colormap(th_cl.reshape(G, G), vmin, vmax)
    return {
        "grid_ours_vs_oracle_db": psnr_db(th_ex, th_cl),
        "visual_ours_vs_oracle": visual_parity_pack(s_ex, s_cl, s_ex, s_cl),
    }


def _ionsil_oracle_np(rho_arr: np.ndarray, k_arr: np.ndarray, n_gl: int = 96) -> np.ndarray:
    """Self-contained GL-96 inverse ZBL/Lindhard beam-energy oracle (zero PySR import)."""
    ug, wg = leggauss(n_gl)
    s = 0.5 * (ug + 1.0)[None, :]
    w = (0.5 * wg)[None, :]

    def _rho_from_x(x, k):
        x1 = np.minimum(x, 1.0)
        t1 = x1[:, None] * (s ** 4)
        dt1 = 4.0 * x1[:, None] * (s ** 3)
        e1 = t1 * t1
        sn1 = np.log1p(1.1383 * e1) / (2.0 * (e1 + 0.01321 * np.power(e1, 0.21226) + 0.19593 * t1))
        rho = np.sum(w * ((2.0 * t1) / (sn1 + k[:, None] * t1)) * dt1, axis=1)
        mask = x > 1.0
        if np.any(mask):
            xm, km = x[mask], k[mask]
            lx = np.log(xm)[:, None]
            t2 = np.exp(lx * s); dt2 = lx * t2; e2 = t2 * t2
            sn2 = np.log1p(1.1383 * e2) / (2.0 * (e2 + 0.01321 * np.power(e2, 0.21226) + 0.19593 * t2))
            rho[mask] += np.sum(w * ((2.0 * t2) / (sn2 + km[:, None] * t2)) * dt2, axis=1)
        return rho

    lo = np.maximum(1e-7, 0.5 * k_arr * rho_arr)
    hi = 0.5 * k_arr * rho_arr + 6.0
    for _ in range(5):
        hi = np.where(_rho_from_x(hi, k_arr) < rho_arr, hi * 1.5, hi)
    for _ in range(54):
        mid = 0.5 * (lo + hi)
        less = _rho_from_x(mid, k_arr) < rho_arr
        lo = np.where(less, mid, lo); hi = np.where(less, hi, mid)
    x = 0.5 * (lo + hi)
    return (x * x).astype(np.float64)


def render_w10_ionsil_2d_parity(champs: Dict[str, Any]) -> Dict[str, Any]:
    """2D ion-implantation inverse energy map (rho x k, 32x32 log-spaced grid) visual & field parity."""
    G = 32
    rr = np.exp(np.linspace(math.log(0.2), math.log(200.0), G))
    kk = np.linspace(0.08, 0.40, G)
    RR, KK = np.meshgrid(rr, kk)
    e_ex = _ionsil_oracle_np(RR.ravel(), KK.ravel(), n_gl=96)
    k105_ssa = parse_semicolon_ssa(champs["K10.5"]["champion"]["formula_compact"])
    e_cl = eval_ssa_numpy(k105_ssa, {"rho": RR.ravel(), "k": KK.ravel()}, np.float32).astype(np.float64)
    # Visualize in log(1 + eps) energy scale matching IonSil log-energy recipe view
    le_ex, le_cl = np.log1p(e_ex).reshape(G, G), np.log1p(np.maximum(e_cl, 0.0)).reshape(G, G)
    vmin, vmax = float(np.min(le_ex)), float(np.max(le_ex))
    s_ex = viridis_colormap(le_ex, vmin, vmax)
    s_cl = viridis_colormap(le_cl, vmin, vmax)
    return {
        "grid_ours_vs_oracle_db": psnr_db(e_ex, e_cl),
        "visual_ours_vs_oracle": visual_parity_pack(s_ex, s_cl, s_ex, s_cl),
    }


def summarize_v8_pair(pair: Dict[str, Any]) -> Dict[str, Any]:
    st_o = stats_ms(pair["orig_ms"])
    st_c = stats_ms(pair["ours_ms"])
    sp = speedup_summary(pair["orig_ms"], pair["ours_ms"])
    chk_rel = abs(pair["orig_checksum"] - pair["ours_checksum"]) / max(abs(pair["orig_checksum"]), 1e-12)
    return {
        "orig_median_ms": st_o["median_ms"],
        "orig_iqr_ms": st_o["iqr_ms"],
        "ours_median_ms": st_c["median_ms"],
        "ours_iqr_ms": st_c["iqr_ms"],
        "speedup_median_x": sp["speedup_median_x"],
        "speedup_paired_iqr_x": sp["speedup_paired_iqr_x"],
        "orig_stats": st_o,
        "ours_stats": st_c,
        "orig_checksum": pair["orig_checksum"],
        "ours_checksum": pair["ours_checksum"],
        "checksum_rel_diff": round(chk_rel, 6),
    }


def main():
    t_all = time.perf_counter()
    print("=" * 94)
    print("WAVE-5/6 LIVE REAL-WORLD DROP-IN SPEEDUP & VISUAL PARITY SUITE (v4, 10 NOVEL WORLDS, 30 TRIALS)")
    print("=" * 94, flush=True)

    env = probe_environment()
    print(f"[ENV] Node={env['node_version']} (V8 {env['v8_version']}) | Browser={env['browser_version']} | Cores={env['logical_cores']}", flush=True)

    champs = load_all_champions_v4()
    print("[LOAD] Loaded all Wave-1/2/3/5/5B/5C/5D/6A/6B certified champions cleanly.", flush=True)

    print("\n[TIER A] Running Node.js V8 JIT 30-trial benchmark (kernel + E2E) across all 10 worlds...", flush=True)
    v8_raw = run_node_v8_suite(champs)
    print(f"[TIER A] Done in {v8_raw['_elapsed_sec']}s.", flush=True)

    print("\n[TIER B] Running Headless WebGL2 1280x720 GPU hardware timestamping (30 interleaved A/B/C trials) on W1, W2, W8...", flush=True)
    gpu_raw = run_webgl2_gpu_suite(env["browser_executable"], champs)
    if gpu_raw.get("available"):
        print(f"[TIER B] Done in {gpu_raw['wall_sec']}s | HW Timer={gpu_raw['hw_timer_used']} ({gpu_raw['timer_query_bits']}-bit) | WebGL Errors={gpu_raw['total_webgl_errors']}", flush=True)
    else:
        print(f"[TIER B] WARNING: WebGL2 unavailable: {gpu_raw.get('reason')}", flush=True)

    print("\n[PARITY] Computing exact continuum FP32 & visual sRGB8 PSNR / Wang-SSIM parity...", flush=True)
    p_w1 = render_w1_parity()
    p_w2 = render_w2_parity()
    p_w3 = render_w3_airfoil_2d_parity_v4(champs)
    p_w6 = render_w6_climate_2d_parity(champs)
    p_w8 = render_w8_parity_v4(champs)
    p_w9 = render_w9_orbital_2d_parity(champs)
    p_w10 = render_w10_ionsil_2d_parity(champs)

    gpu_w = gpu_raw.get("worlds", {}) if gpu_raw.get("available") else {}

    def _pack_cpu_world(wid, repo, lic, kernels, alu_orig, alu_ours, v8_k, v8_e2e, loop_db, ours_db, nan_c, inf_c, visual=None, note=""):
        ks = summarize_v8_pair(v8_k)
        es = summarize_v8_pair(v8_e2e)
        stub_med = stats_ms(v8_e2e["stub_ms"])["median_ms"] if "stub_ms" in v8_e2e else max(0.0, es["orig_median_ms"] - ks["orig_median_ms"])
        stub_frac = round(100.0 * max(0.0, (es["orig_median_ms"] - stub_med) / max(es["orig_median_ms"], 1e-12)), 2)
        amdahl_frac = amdahl_implied_frac_pct(es["speedup_median_x"], ks["speedup_median_x"])
        rec = {
            "world_id": wid,
            "repo": repo,
            "license": lic,
            "kernels": kernels,
            "primary_runtime": f"Node.js {env['node_version']} (V8 {env['v8_version']})",
            "alu_orig": alu_orig,
            "alu_ours": alu_ours,
            "alu_cut_x": round(alu_orig / max(alu_ours, 1), 1),
            "kernel_timing": {
                "orig_median_ms": ks["orig_median_ms"],
                "orig_iqr_ms": ks["orig_iqr_ms"],
                "ours_median_ms": ks["ours_median_ms"],
                "ours_iqr_ms": ks["ours_iqr_ms"],
                "kernel_speedup_median_x": ks["speedup_median_x"],
                "checksum_rel_diff": ks["checksum_rel_diff"],
            },
            "e2e_timing": {
                "e2e_orig_ms": es["orig_median_ms"],
                "e2e_orig_iqr_ms": es["orig_iqr_ms"],
                "e2e_ours_ms": es["ours_median_ms"],
                "e2e_ours_iqr_ms": es["ours_iqr_ms"],
                "e2e_stub_ms": stub_med,
                "e2e_speedup_x": es["speedup_median_x"],
                "stub_frac_pct": stub_frac,
                "amdahl_implied_frac_pct": amdahl_frac,
                "kernel_frac_pct": stub_frac,
            },
            "continuum_parity": {
                "loop_vs_oracle_db": loop_db,
                "ours_vs_oracle_db": ours_db,
            },
            "safety": {"nan_count": int(nan_c), "inf_count": int(inf_c), "webgl_errors": 0},
            "note": note,
        }
        if visual is not None:
            rec["visual_parity"] = visual
        return rec

    def _pack_gpu_world(wid, repo, lic, kernels, alu_orig, alu_ours, v8_entry, gpu_key, loop_db, ours_db, visual, note=""):
        ks_v8 = summarize_v8_pair(v8_entry["kernel"])
        g = gpu_w.get(gpu_key, {})
        return {
            "world_id": wid,
            "repo": repo,
            "license": lic,
            "kernels": kernels,
            "primary_runtime": f"Headless Browser {env['browser_version']} WebGL2 1280x720 + Node V8",
            "alu_orig": alu_orig,
            "alu_ours": alu_ours,
            "alu_cut_x": round(alu_orig / max(alu_ours, 1), 1),
            "kernel_timing_v8": {
                "sweep_evals": v8_entry["sweep_evals"],
                "orig_median_ms": ks_v8["orig_median_ms"],
                "orig_iqr_ms": ks_v8["orig_iqr_ms"],
                "ours_median_ms": ks_v8["ours_median_ms"],
                "ours_iqr_ms": ks_v8["ours_iqr_ms"],
                "kernel_speedup_median_x": ks_v8["speedup_median_x"],
                "checksum_rel_diff": ks_v8["checksum_rel_diff"],
            },
            "kernel_timing_gpu": {
                "orig_median_ms": g.get("gpu_kernel_orig_median_ms"),
                "orig_iqr_ms": g.get("gpu_kernel_orig_iqr_ms"),
                "ours_median_ms": g.get("gpu_kernel_ours_median_ms"),
                "ours_iqr_ms": g.get("gpu_kernel_ours_iqr_ms"),
                "kernel_speedup_median_x": g.get("gpu_kernel_speedup_median_x"),
            },
            "e2e_timing": {
                "resolution": "1280x720",
                "e2e_orig_ms": g.get("e2e_orig_ms"),
                "e2e_orig_iqr_ms": g.get("e2e_orig_iqr_ms"),
                "e2e_ours_ms": g.get("e2e_ours_ms"),
                "e2e_ours_iqr_ms": g.get("e2e_ours_iqr_ms"),
                "e2e_stub_ms": g.get("e2e_stub_ms"),
                "e2e_speedup_x": g.get("e2e_speedup_x"),
                "stub_frac_pct": g.get("stub_frac_pct"),
                "amdahl_implied_frac_pct": g.get("amdahl_implied_frac_pct"),
                "amdahl_implied_frac_v8_pct": amdahl_implied_frac_pct(g.get("e2e_speedup_x"), ks_v8["speedup_median_x"]),
                "kernel_frac_pct": g.get("stub_frac_pct"),
                "estimated_orig_fps": g.get("estimated_orig_fps"),
                "estimated_ours_fps": g.get("estimated_ours_fps"),
                "center_rgb_u8_parity": g.get("center_rgb_u8_parity"),
            },
            "continuum_parity": {
                "loop_vs_oracle_db": loop_db,
                "ours_vs_oracle_db": ours_db,
            },
            "visual_parity": visual,
            "safety": {
                "nan_count": int(v8_entry["nan_count"]),
                "inf_count": int(v8_entry["inf_count"]),
                "webgl_errors": int(g.get("webgl_errors", 0)),
            },
            "note": note,
        }

    worlds = {}
    worlds["W1_caustic_volume"] = _pack_gpu_world(
        "W1", "ScottieFox/caustic-volume", "Unknown/GitHub", ["F2.1"],
        104, 58, v8_raw["W1_caustic_volume"], "W1_caustic_volume",
        p_w1["loop_vs_oracle_db"], p_w1["ours_vs_oracle_db"],
        {"orig_vs_oracle": p_w1["visual_orig_vs_oracle"], "ours_vs_oracle": p_w1["visual_ours_vs_oracle"]},
        note="Wave-1 F2.1 (58 ALU, 143.44 dB FP32) inside 64-step x 3-lamp volumetric caustic raymarch.",
    )
    worlds["W2_sky_islands"] = _pack_gpu_world(
        "W2", "StarKnightt/sky-islands", "Unknown/GitHub", ["F3.1"],
        260, 76, v8_raw["W2_sky_islands"], "W2_sky_islands_ozone",
        p_w2["loop_vs_oracle_db"], p_w2["ours_vs_oracle_db"],
        {"orig_vs_oracle": p_w2["visual_orig_vs_oracle"], "ours_vs_oracle": p_w2["visual_ours_vs_oracle"]},
        note="F3.1 Spherical Ozone (76 ALU, 126.85 dB) in StarKnightt/sky-islands; full 3-species GPU frame also logged under e2e_full_3species_gpu.",
    )
    worlds["W2_sky_islands"]["e2e_full_3species_gpu"] = gpu_w.get("W2_sky_islands_full", {})

    k51_alu = int(champs["K5.1_v4"]["new_champion"]["alu"])
    k52_alu = int(champs["K5.2_v4"]["new_champion"]["alu"])
    worlds["W3_airfoil_bench"] = _pack_cpu_world(
        "W3", "VishwakVemuru/Airfoil_Bench", "MIT", ["K5.1", "K5.2"],
        139040, k51_alu + k52_alu, v8_raw["W3_airfoil_bench"]["kernel"], v8_raw["W3_airfoil_bench"]["e2e"],
        {"K5.1_CL": champs["K5.1_base"]["verbatim_loop"]["orig_psnr32_db"], "K5.2_CM": champs["K5.2_base"]["verbatim_loop"]["orig_psnr32_db"]},
        {"K5.1_CL": champs["K5.1_v4"]["new_champion"]["xte"]["psnr32_db"], "K5.2_CM": champs["K5.2_v4"]["new_champion"]["xte"]["psnr32_db"]},
        v8_raw["W3_airfoil_bench"]["nan_count"], v8_raw["W3_airfoil_bench"]["inf_count"],
        visual={"orig_vs_oracle": p_w3["visual_orig_vs_oracle"], "ours_vs_oracle": p_w3["visual_ours_vs_oracle"], "grid_psnr": {k: p_w3[k] for k in ("grid_cl_loop_vs_oracle_db", "grid_cl_ours_vs_oracle_db", "grid_cm_loop_vs_oracle_db", "grid_cm_ours_vs_oracle_db")}},
        note=f"UPGRADED Wave-5D K5.1 ({k51_alu} ALU, 119.75 dB) + Wave-5B K5.2 ({k52_alu} ALU, 107.43 dB) replacing 44x44 panel solver over 200-pt polar sweep + estStats/contour E2E.",
    )

    w4_k43_k = summarize_v8_pair(v8_raw["W4_schrodinger_solver"]["K4_3_dqpt"]["kernel"])
    w4_k43_e = summarize_v8_pair(v8_raw["W4_schrodinger_solver"]["K4_3_dqpt"]["e2e"])
    worlds["W4_schrodinger_solver"] = _pack_cpu_world(
        "W4", "debo-flow/Schrodinger-Equation-Solver", "BSD-3-Clause", ["K4.1", "K4.3"],
        23074, 119, v8_raw["W4_schrodinger_solver"]["K4_1_yukawa"]["kernel"], v8_raw["W4_schrodinger_solver"]["K4_1_yukawa"]["e2e"],
        {"K4.1_yukawa": champs["K4.1"]["baselines"]["verbatim_loop"]["orig_psnr32_db"], "K4.3_dqpt": champs["K4.3"]["baselines"]["verbatim_loop"]["orig_psnr32_db"]},
        {"K4.1_yukawa": champs["K4.1"]["ours"]["psnr32_db"], "K4.3_dqpt": champs["K4.3"]["ours"]["psnr32_db"]},
        v8_raw["W4_schrodinger_solver"]["nan_count"], v8_raw["W4_schrodinger_solver"]["inf_count"],
        note="400-pt interactive scattering/quench sweep. Primary metrics show K4.1 Yukawa (320-step Numerov -> 119 ALU); K4.3 1D TFIM DQPT also logged in subkernel_K4_3_dqpt.",
    )
    w4_k43_stub = stats_ms(v8_raw["W4_schrodinger_solver"]["K4_3_dqpt"]["e2e"]["stub_ms"])["median_ms"]
    w4_k43_sfrac = round(100.0 * max(0.0, (w4_k43_e["orig_median_ms"] - w4_k43_stub) / max(w4_k43_e["orig_median_ms"], 1e-12)), 2)
    worlds["W4_schrodinger_solver"]["subkernel_K4_3_dqpt"] = {
        "alu_orig": 17600, "alu_ours": 223, "alu_cut_x": round(17600 / 223, 1),
        "kernel_timing": {
            "orig_median_ms": w4_k43_k["orig_median_ms"], "orig_iqr_ms": w4_k43_k["orig_iqr_ms"],
            "ours_median_ms": w4_k43_k["ours_median_ms"], "ours_iqr_ms": w4_k43_k["ours_iqr_ms"],
            "kernel_speedup_median_x": w4_k43_k["speedup_median_x"], "checksum_rel_diff": w4_k43_k["checksum_rel_diff"],
        },
        "e2e_timing": {
            "e2e_orig_ms": w4_k43_e["orig_median_ms"], "e2e_orig_iqr_ms": w4_k43_e["orig_iqr_ms"],
            "e2e_ours_ms": w4_k43_e["ours_median_ms"], "e2e_ours_iqr_ms": w4_k43_e["ours_iqr_ms"],
            "e2e_stub_ms": w4_k43_stub,
            "e2e_speedup_x": w4_k43_e["speedup_median_x"],
            "stub_frac_pct": w4_k43_sfrac,
            "amdahl_implied_frac_pct": amdahl_implied_frac_pct(w4_k43_e["speedup_median_x"], w4_k43_k["speedup_median_x"]),
            "kernel_frac_pct": w4_k43_sfrac,
        },
    }

    worlds["W5_plasma_transport"] = _pack_cpu_world(
        "W5", "mgobbim/Plasma-transport-Explorer-", "Unknown/GitHub", ["K6.1", "K6.2"],
        1764000, 361, v8_raw["W5_plasma_transport"]["kernel"], v8_raw["W5_plasma_transport"]["e2e"],
        {"K6.1_dr": champs["K6.1"]["orig_loop"]["psnr32_db"], "K6.2_Tb": champs["K6.2"]["orig_loop"]["psnr32_db"]},
        {"K6.1_dr": champs["K6.1"]["ours"]["psnr32_db"], "K6.2_Tb": champs["K6.2"]["ours"]["psnr32_db"]},
        v8_raw["W5_plasma_transport"]["nan_count"], v8_raw["W5_plasma_transport"]["inf_count"],
        note="24-orbit interactive pitch x radius tokamak FOW transport sweep (900-step/period 3D gcRK4 -> K6.1 163 ALU + K6.2 198 ALU) + 3D torus camera projection E2E.",
    )
    worlds["W6_earth_history_sim"] = _pack_cpu_world(
        "W6", "Dengeninoglu/earth-history-sim", "Unknown/GitHub", ["K6.3", "K6.4"],
        20051, 120, v8_raw["W6_earth_history_sim"]["kernel"], v8_raw["W6_earth_history_sim"]["e2e"],
        {"K6.3_albedo": champs["K6.3"]["orig_loop"]["psnr32_db"], "K6.4_iceLat": champs["K6.4"]["orig_loop"]["psnr32_db"]},
        {"K6.3_albedo": champs["K6.3"]["ours"]["psnr32_db"], "K6.4_iceLat": champs["K6.4"]["ours"]["psnr32_db"]},
        v8_raw["W6_earth_history_sim"]["nan_count"], v8_raw["W6_earth_history_sim"]["inf_count"],
        visual={"orig_vs_oracle": p_w6["visual_orig_vs_oracle"], "ours_vs_oracle": p_w6["visual_ours_vs_oracle"], "grid_psnr": {k: p_w6[k] for k in ("grid_alb_loop_vs_oracle_db", "grid_alb_ours_vs_oracle_db", "grid_ice_loop_vs_oracle_db", "grid_ice_ours_vs_oracle_db")}},
        note="2,000-pt Budyko-Sellers climate bifurcation sweep (40x18 fixed-point EBM -> K6.3 60 ALU + K6.4 60 ALU) + planetary stateAt radiative/biome E2E.",
    )

    k34_alu = int(champs["K3.4_v4"]["ours"]["alu"])
    worlds["W7_rocket_launch"] = _pack_cpu_world(
        "W7", "neilbeckwith/rocket-launch-simulator", "Unknown/GitHub", ["K3.4"],
        611633, k34_alu, v8_raw["W7_rocket_launch"]["kernel"], v8_raw["W7_rocket_launch"]["e2e"],
        champs["K3.4_base"]["verbatim_loop"]["orig_psnr32_db"], champs["K3.4_v4"]["ours"]["psnr32_db"],
        v8_raw["W7_rocket_launch"]["nan_count"], v8_raw["W7_rocket_launch"]["inf_count"],
        note=f"UPGRADED Wave-5 K3.4 ({k34_alu} ALU, 115.01 dB FP32) replacing dt=0.1s RK4 while-loop over 64-trajectory Stage-1 launch optimizer + Tsiolkovsky E2E.",
    )

    n22a_alu = int(champs["N22a_v4"]["ours"]["alu"])
    n22b_alu = int(champs["N22b_v4"]["ours"]["alu"])
    worlds["W8_ocean_sky"] = _pack_gpu_world(
        "W8", "JesusGalindez/threejs-ocean-simulator-skills", "MIT", ["N22a", "N22b"],
        4816, n22a_alu + n22b_alu, v8_raw["W8_ocean_sky"], "W8_ocean_sky",
        {"N22a_blue": champs["N22a_base"]["orig_loop"]["psnr32_db"], "N22b_red": champs["N22b_base"]["orig_loop"]["psnr32_db"]},
        {"N22a_blue": champs["N22a_v4"]["ours"]["psnr32_db"], "N22b_red": champs["N22b_v4"]["ours"]["psnr32_db"]},
        {"orig_vs_oracle": p_w8["visual_orig_vs_oracle"], "ours_vs_oracle": p_w8["visual_ours_vs_oracle"], "hemisphere_psnr": {k: p_w8[k] for k in ("N22a_blue_loop_vs_oracle_db", "N22a_blue_ours_vs_oracle_db", "N22b_red_loop_vs_oracle_db", "N22b_red_ours_vs_oracle_db")}},
        note=f"UPGRADED Wave-5 N22a ({n22a_alu} ALU, 121.92 dB) + Wave-5C N22b ({n22b_alu} ALU, 120.69 dB) with shared (u,v,w,pR,pM,c) preamble replacing 16-step 3-species skyRadiance at 1280x720 WebGL2.",
    )

    k102_orig_alu = int(champs["K10.2"]["baselines"]["verbatim_loop"]["orig_alu"])
    k102_ours_alu = int(champs["K10.2"]["ours"]["alu"])
    worlds["W9_simulacion_orbital"] = _pack_cpu_world(
        "W9", "hectorolivella23-cmyk/Simulaci-n-Orbital", "MIT", ["K10.2"],
        k102_orig_alu, k102_ours_alu, v8_raw["W9_simulacion_orbital"]["kernel"], v8_raw["W9_simulacion_orbital"]["e2e"],
        champs["K10.2"]["baselines"]["verbatim_loop"]["orig_psnr32_db"], champs["K10.2"]["ours"]["psnr32_db"],
        v8_raw["W9_simulacion_orbital"]["nan_count"], v8_raw["W9_simulacion_orbital"]["inf_count"],
        visual={"ours_vs_oracle": p_w9["visual_ours_vs_oracle"], "grid_ours_vs_oracle_db": p_w9["grid_ours_vs_oracle_db"]},
        note=f"NEW MIT World (Wave-6A K10.2, {k102_ours_alu} ALU, 145.50 dB FP32) replacing adaptive velocity-Verlet orbital apsidal-precession loop ({k102_orig_alu:,} ALU) over 64-orbit rosette sweep + 64-vertex analytical trail E2E.",
    )

    k105_orig_alu = int(champs["K10.5"]["baselines"]["verbatim_loop"]["orig_alu"])
    k105_ours_alu = int(champs["K10.5"]["champion"]["alu"])
    worlds["W10_ionsil"] = _pack_cpu_world(
        "W10", "maxmudov19960917-blip/IonSil", "MIT", ["K10.5"],
        k105_orig_alu, k105_ours_alu, v8_raw["W10_ionsil"]["kernel"], v8_raw["W10_ionsil"]["e2e"],
        champs["K10.5"]["baselines"]["verbatim_loop"]["orig_psnr32_db"], champs["K10.5"]["champion"]["psnr32_db"],
        v8_raw["W10_ionsil"]["nan_count"], v8_raw["W10_ionsil"]["inf_count"],
        visual={"ours_vs_oracle": p_w10["visual_ours_vs_oracle"], "grid_ours_vs_oracle_db": p_w10["grid_ours_vs_oracle_db"]},
        note=f"NEW MIT World (Wave-6B K10.5, {k105_ours_alu} ALU, 148.34 dB FP32) replacing 50-bisection x 601-step ZBL/Lindhard energyForRp loop ({k105_orig_alu:,} ALU) over 24-recipe sweep + 64-bin depth-profile E2E.",
    )

    payload = {
        "suite": "Wave-5/6 Live Real-World Drop-In Speedup & Visual Parity Suite (v4, Zero-PySR, 10 Novel Worlds)",
        "n_trials_per_benchmark": N_TRIALS,
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "environment": env,
        "gpu_webgl2_summary": {
            "available": gpu_raw.get("available", False),
            "unmasked_renderer": gpu_raw.get("unmasked_renderer"),
            "hw_timer_used": gpu_raw.get("hw_timer_used"),
            "timer_query_bits": gpu_raw.get("timer_query_bits"),
            "total_webgl_errors": gpu_raw.get("total_webgl_errors", 0),
        },
        "worlds": worlds,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {OUT_JSON} (total elapsed {payload['total_wall_sec']}s)", flush=True)

    print("\n" + "=" * 138)
    print(f"{'World':<22} | {'Kernel Orig->Ours (ms)':<25} | {'KernSpd':<9} | {'E2E Orig->Ours (ms)':<23} | {'E2ESpd':<8} | {'StubF':<7} | {'AmdF':<7} | {'ChkRel':<8}")
    print("-" * 138)
    for k, w in worlds.items():
        if "kernel_timing_v8" in w:
            kt = w["kernel_timing_v8"]
            gk = w["kernel_timing_gpu"]
            et = w["e2e_timing"]
            print(f"{k:<22} | V8  {kt['orig_median_ms']:6.2f}->{kt['ours_median_ms']:6.2f} | {kt['kernel_speedup_median_x']:7.2f}x | GPU {et['e2e_orig_ms']:5.2f}->{et['e2e_ours_ms']:5.2f} | {et['e2e_speedup_x']:6.2f}x | {et['stub_frac_pct']:5.2f}% | {et['amdahl_implied_frac_pct']:5.2f}% | {kt['checksum_rel_diff']:.2e}")
            print(f"{'  (GPU iso kernel)':<22} | GPU {gk['orig_median_ms']:6.3f}->{gk['ours_median_ms']:6.3f} | {gk['kernel_speedup_median_x']:7.2f}x | FPS {et['estimated_orig_fps']:5.0f}->{et['estimated_ours_fps']:5.0f} | Err={w['safety']['webgl_errors']} | NaN={w['safety']['nan_count']}")
        else:
            kt = w["kernel_timing"]
            et = w["e2e_timing"]
            print(f"{k:<22} | V8  {kt['orig_median_ms']:6.2f}->{kt['ours_median_ms']:6.4f} | {kt['kernel_speedup_median_x']:7.1f}x | V8  {et['e2e_orig_ms']:6.2f}->{et['e2e_ours_ms']:6.4f} | {et['e2e_speedup_x']:6.1f}x | {et['stub_frac_pct']:5.2f}% | {et['amdahl_implied_frac_pct']:5.2f}% | {kt['checksum_rel_diff']:.2e}")
            if "subkernel_K4_3_dqpt" in w:
                sk = w["subkernel_K4_3_dqpt"]
                print(f"{'  (K4.3 DQPT)':<22} | V8  {sk['kernel_timing']['orig_median_ms']:6.2f}->{sk['kernel_timing']['ours_median_ms']:6.4f} | {sk['kernel_timing']['kernel_speedup_median_x']:7.1f}x | V8  {sk['e2e_timing']['e2e_orig_ms']:6.2f}->{sk['e2e_timing']['e2e_ours_ms']:6.4f} | {sk['e2e_timing']['e2e_speedup_x']:6.1f}x | {sk['e2e_timing']['stub_frac_pct']:5.2f}% | {sk['e2e_timing']['amdahl_implied_frac_pct']:5.2f}% | {sk['kernel_timing']['checksum_rel_diff']:.2e}")
    print("=" * 138, flush=True)


if __name__ == "__main__":
    main()
