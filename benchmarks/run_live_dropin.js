/**
 * Live Drop-In Verification — Real Node.js V8 JIT Benchmarks (WorldLoop-Bench-32)
 *
 * Benchmarks VERBATIM JavaScript / ported-GLSL physics loops extracted from flagship
 * post-Opus-5.5 single-HTML worlds against our autonomously discovered closed-form
 * symbolic drop-in replacements inside real Node.js V8 (process.hrtime.bigint()).
 *
 * Worlds benchmarked:
 *   1. ScottieFox/caustic-volume          :: lampDirWater (F2.1) — 512x288x64x3 = 28,311,552 evals/frame
 *   2. arsrelate/arrow-over-black-sand    :: sunT 3-ch (F3.1+F3.2 -> F3.3) — 512x256x80 = 10,485,760 evals/sky-bake
 *      + StarKnightt/sky-islands          :: odS 12-step (F3.1+F3.2) — 256x128x40 = 1,310,720 evals/sky-bake
 *   3. theanandprasad/web-blackhole       :: blackbodyRGB(T) (F4.1+F4.2) — 500,000 evals across accretion disk T(r)
 *   4. kenzohikari/3d-black-hole-simulator:: tracePhotonRayCPU deflection (F5.1) — 512x512 = 262,144 lensed rays
 *   5. axeldinh/Fluid-Simulation          :: waveK + pistonGain (F1.1+F1.4) — 2,000,000 spectral wave evals
 *   6a. yithong1216/ocean-mob-sim         :: seaWindHs 800-step JONSWAP (F6.1) — 100,000 sea-state evals
 *   6b. x66ccff/Bpex                      :: grenadeDrop2D 60Hz Euler (F7.1) — 200,000 trajectory evals
 *   Bonus:
 *   7a. arsrelate/arrow-over-black-sand   :: airGlow 3-scale volumetric beam (F6.3) — 2,000,000 evals
 *   7b. j10leblanc/EERS2Simulation        :: solveKepler(M, e) (F8.1) — 2,000,000 orbital evals
 */

'use strict';

const fs = require('fs');
const path = require('path');

const OUT_PATH = path.resolve(
  __dirname,
  '..',
  'artifacts',
  '_v8_live_dropin_raw.json'
);

// Deterministic PRNG (Mulberry32) so inputs are 100% reproducible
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

function median(arr) {
  const s = arr.slice().sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

function benchV8(name, warmupFn, runFn, nCalls, trials = 3) {
  // Warmup for V8 TurboFan JIT tier-up
  const wSink = warmupFn();
  const timesMs = [];
  let lastSink = 0.0;
  for (let t = 0; t < trials; t++) {
    const t0 = process.hrtime.bigint();
    lastSink = runFn();
    const t1 = process.hrtime.bigint();
    timesMs.push(Number(t1 - t0) / 1e6);
  }
  const med = median(timesMs);
  return {
    name,
    n_calls: nCalls,
    median_ms: Number(med.toFixed(3)),
    min_ms: Number(Math.min(...timesMs).toFixed(3)),
    max_ms: Number(Math.max(...timesMs).toFixed(3)),
    ns_per_call: Number(((med * 1e6) / nCalls).toFixed(3)),
    trials_ms: timesMs.map((v) => Number(v.toFixed(3))),
    checksum: Number(lastSink.toPrecision(10)),
    warmup_checksum: Number(wSink.toPrecision(6)),
  };
}

// ============================================================================
// WORLD 1: ScottieFox/caustic-volume :: lampDirWater (F2.1)
// Exact frame workload: 512 x 288 x 64 steps x 3 lamps = 28,311,552 evals
// ============================================================================
function lampDirWater_orig_r(R, H, D) {
  // Verbatim lines 2057-2064 of ScottieFox__caustic-volume.html (eta = 1.333)
  let r = (R * H) / (H + D / 1.333 + 1e-4);
  for (let i = 0; i < 3; i++) {
    const a = Math.sqrt(r * r + H * H);
    const dr = R - r;
    const b = Math.sqrt(dr * dr + D * D + 1e-8);
    const f = r / a - (1.333 * dr) / b;
    const df = (H * H) / (a * a * a) + (1.333 * D * D) / (b * b * b) + 1e-5;
    r = r - f / df;
    if (r < 0.0) r = 0.0;
    else if (r > R) r = R;
  }
  return r;
}

const ETA_W = 1.333;
const ETA_W2_M1 = ETA_W * ETA_W - 1.0;

function lampDirWater_closed_r(R, H, D) {
  // Discovered F2.1 Champion (results_F2.json :: 1-sqrt Track A, 43 ALU, 70.43 dB)
  const denom = ETA_W * H + D;
  const invD = 1.0 / denom;
  const al = D * invD;
  const u2 = R * R * ETA_W2_M1 * invD * invD;
  const s = u2 / (1.0 + u2);
  const P = al * (al - 0.4870106) * 4.9251738 * (s - 0.19809926) + 0.55104655;
  const Q = 1.0 / (1.0 + u2 * P);
  const sG = 1.0 - al + al * Q;
  return R - (R * al) / Math.sqrt(u2 + sG * sG);
}

function benchWorld1() {
  const N_BUF = 16384;
  const MASK = N_BUF - 1;
  const rng = mulberry32(101);
  const arrR = new Float64Array(N_BUF);
  const arrH = new Float64Array(N_BUF);
  const arrD = new Float64Array(N_BUF);
  for (let i = 0; i < N_BUF; i++) {
    arrR[i] = 0.02 + rng() * 6.5;
    arrH[i] = 0.35 + rng() * 2.1;
    arrD[i] = 0.02 + rng() * 1.8;
  }
  const N_FRAME = 512 * 288 * 64 * 3; // 28,311,552
  const orig = benchV8(
    'world1_lampDirWater_orig_3step',
    () => {
      let s = 0;
      for (let i = 0; i < 200000; i++) {
        const j = i & MASK;
        s += lampDirWater_orig_r(arrR[j], arrH[j], arrD[j]);
      }
      return s;
    },
    () => {
      let s = 0;
      for (let i = 0; i < N_FRAME; i++) {
        const j = i & MASK;
        s += lampDirWater_orig_r(arrR[j], arrH[j], arrD[j]);
      }
      return s;
    },
    N_FRAME,
    3
  );
  const closed = benchV8(
    'world1_lampDirWater_closed_1sqrt',
    () => {
      let s = 0;
      for (let i = 0; i < 200000; i++) {
        const j = i & MASK;
        s += lampDirWater_closed_r(arrR[j], arrH[j], arrD[j]);
      }
      return s;
    },
    () => {
      let s = 0;
      for (let i = 0; i < N_FRAME; i++) {
        const j = i & MASK;
        s += lampDirWater_closed_r(arrR[j], arrH[j], arrD[j]);
      }
      return s;
    },
    N_FRAME,
    3
  );
  return {
    world: 'ScottieFox/caustic-volume :: lampDirWater',
    task_id: 'F2.1',
    workload_desc: '512x288 screen x 64 volumetric steps x 3 lamps = 28,311,552 evals/frame',
    n_evals: N_FRAME,
    orig,
    closed,
    v8_speedup_x: Number((orig.median_ms / closed.median_ms).toFixed(2)),
  };
}

// ============================================================================
// WORLD 2: arsrelate/arrow-over-black-sand :: sunT (14-step) & StarKnightt/sky-islands :: odS (12-step)
// Exact sky bake workload: 512 x 256 x (40 * 2) = 10,485,760 evals/rebake
// ============================================================================
const RE_ARS = 6360.0;
const RA_ARS = 6420.0;
const HTOP_ARS = 60.0;
const INV_RE2_ARS = 1.0 / (RE_ARS * RE_ARS);
const BR0 = 5.802e-3, BR1 = 13.558e-3, BR2 = 33.1e-3;
const BM_EFF = 3.996e-3 * 1.11;
const BO0 = 0.650e-3, BO1 = 1.881e-3, BO2 = 0.085e-3;
const EXP_TOA_R = Math.exp(-HTOP_ARS / 8.0);
const X_TOA_R = RA_ARS / 8.0;
const SQRT_X_TOA_R = Math.sqrt(X_TOA_R);
const INV_X_TOA_R = 1.0 / X_TOA_R;

function sunT_orig_14step_sum(h0, mu) {
  // Verbatim arsrelate/arrow-over-black-sand sunT (lines 4742-4743)
  const r0 = RE_ARS + h0;
  const bdot = r0 * mu;
  const q = bdot * bdot - r0 * r0 + RA_ARS * RA_ARS;
  const L = q < 0.0 ? 0.0 : -bdot + Math.sqrt(q);
  let odR = 0.0, odM = 0.0, odZ = 0.0;
  let a = 0.0;
  for (let i = 1; i <= 14; i++) {
    const frac = i / 14.0;
    const b = frac * frac * L;
    const smid = 0.5 * (a + b);
    let h = Math.sqrt(r0 * r0 + 2.0 * bdot * smid + smid * smid) - RE_ARS;
    if (h < -0.5) h = -0.5;
    const ds = b - a;
    odR += Math.exp(-h / 8.0) * ds;
    odM += Math.exp(-h / 1.2) * ds;
    const oz = 1.0 - Math.abs(h - 25.0) / 15.0;
    if (oz > 0.0) odZ += oz * ds;
    a = b;
  }
  const tR = Math.exp(-(BR0 * odR + BM_EFF * odM + BO0 * odZ));
  const tG = Math.exp(-(BR1 * odR + BM_EFF * odM + BO1 * odZ));
  const tB = Math.exp(-(BR2 * odR + BM_EFF * odM + BO2 * odZ));
  return tR + tG + tB;
}

function odS_orig_12step_sum(h0, mu) {
  // Verbatim StarKnightt/sky-islands odS (lines 108-109, scaled to km)
  const RA_SI = 6460.0;
  const r0 = RE_ARS + h0;
  const bdot = r0 * mu;
  const q = bdot * bdot - r0 * r0 + RA_SI * RA_SI;
  const L = q < 0.0 ? 0.0 : -bdot + Math.sqrt(q);
  let odR = 0.0, odM = 0.0, odZ = 0.0;
  let pt = 0.0;
  for (let i = 1; i <= 12; i++) {
    const x = i / 12.0;
    const tt = L * x * x;
    const dt = tt - pt;
    const smid = tt - 0.5 * dt;
    const h = Math.sqrt(r0 * r0 + 2.0 * bdot * smid + smid * smid) - RE_ARS;
    odR += Math.exp(-h / 8.0) * dt;
    odM += Math.exp(-h / 1.2) * dt;
    const oz = 1.0 - Math.abs(h - 25.0) / 15.0;
    if (oz > 0.0) odZ += oz * dt;
    pt = tt;
  }
  return odR + odM + odZ;
}

// Discovered F3.2 Chapman Champion: Ch(X, mu) = sqrt(X) / (z + R(z, invX))
function chapmanPos_F32(X, mu) {
  const sX = Math.sqrt(X);
  const z = mu * sX;
  const invX = 1.0 / X;
  const sInvX = 1.0 / sX;
  const R =
    -invX * (sInvX * (7.116776575 - 8.986947141 * z) + z) -
    0.02929748408 +
    1.244470688 / (z + 2.217960394 * Math.sqrt(1.0 / (z + 2.172158207)));
  return sX / (z + R);
}

// Discovered F3.1 Ozone segment evaluator (0 logs, 3 sqrts total)
function ozoneSeg_F31(sD, K, dD2) {
  return (
    -0.01023865075 * dD2 +
    (-0.003380399703 * K + 0.01014108367 * sD) * (K - 3.035971791 * sD + 24.65140488) +
    3.942604788e-8
  );
}

function sunT_closed_3ch_sum(h0, mu) {
  // Composed F3.1 + F3.2 -> F3.3 (0 loop steps!)
  const r0 = RE_ARS + h0;
  const u0 = r0 * mu;
  const u02 = u0 * u0;
  const twoRe = 2.0 * RE_ARS;

  // 1) Cancellation-free ozone 3-sqrt chord integral (F3.1)
  const wLoArg = u02 + (10.0 - h0) * (twoRe + 10.0 + h0);
  const wMidArg = u02 + (25.0 - h0) * (twoRe + 25.0 + h0);
  const wHiArg = u02 + (40.0 - h0) * (twoRe + 40.0 + h0);
  const wLo = wLoArg > 0.0 ? Math.sqrt(wLoArg) : 0.0;
  const wMid = wMidArg > 0.0 ? Math.sqrt(wMidArg) : 0.0;
  const wHi = wHiArg > 0.0 ? Math.sqrt(wHiArg) : 0.0;
  const d0 = h0 * (twoRe + h0) - u02;
  const ReOverDh = RE_ARS / 15.0;

  let odZ = 0.0;
  // 4 segments (unrolled, branchless-friendly, zero loops)
  let a, b, L, Da, Db, sD, K, dD;
  // seg 1: [-wHi, -wMid], sgn = -1, href = 40
  a = u0 > -wHi ? u0 : -wHi;
  b = a > -wMid ? a : -wMid;
  L = b - a;
  if (L > 0.0) {
    Da = (d0 + a * a) * INV_RE2_ARS;
    Db = (d0 + b * b) * INV_RE2_ARS;
    dD = Db - Da;
    odZ += -L * (ozoneSeg_F31(Da + Db, L * L * INV_RE2_ARS, dD * dD) * ReOverDh - 40.0 / 15.0);
  }
  // seg 2: [-wMid, -wLo], sgn = +1, href = 10
  a = u0 > -wMid ? u0 : -wMid;
  b = a > -wLo ? a : -wLo;
  L = b - a;
  if (L > 0.0) {
    Da = (d0 + a * a) * INV_RE2_ARS;
    Db = (d0 + b * b) * INV_RE2_ARS;
    dD = Db - Da;
    odZ += L * (ozoneSeg_F31(Da + Db, L * L * INV_RE2_ARS, dD * dD) * ReOverDh - 10.0 / 15.0);
  }
  // seg 3: [wLo, wMid], sgn = +1, href = 10
  a = u0 > wLo ? u0 : wLo;
  b = a > wMid ? a : wMid;
  L = b - a;
  if (L > 0.0) {
    Da = (d0 + a * a) * INV_RE2_ARS;
    Db = (d0 + b * b) * INV_RE2_ARS;
    dD = Db - Da;
    odZ += L * (ozoneSeg_F31(Da + Db, L * L * INV_RE2_ARS, dD * dD) * ReOverDh - 10.0 / 15.0);
  }
  // seg 4: [wMid, wHi], sgn = -1, href = 40
  a = u0 > wMid ? u0 : wMid;
  b = a > wHi ? a : wHi;
  L = b - a;
  if (L > 0.0) {
    Da = (d0 + a * a) * INV_RE2_ARS;
    Db = (d0 + b * b) * INV_RE2_ARS;
    dD = Db - Da;
    odZ += -L * (ozoneSeg_F31(Da + Db, L * L * INV_RE2_ARS, dD * dD) * ReOverDh - 40.0 / 15.0);
  }
  if (odZ < 0.0) odZ = 0.0;

  // 2) Rayleigh & Mie Chapman optical depths (F3.2) with finite TOA at 60 km
  const absMu = mu < 0.0 ? -mu : mu;
  const wAArg = u02 + (HTOP_ARS - h0) * (twoRe + HTOP_ARS + h0);
  const muTop = (wAArg > 0.0 ? Math.sqrt(wAArg) : 0.0) / RA_ARS;
  const zTop = muTop * SQRT_X_TOA_R;
  const chTopR =
    SQRT_X_TOA_R /
    (zTop +
      (-INV_X_TOA_R * ((1.0 / SQRT_X_TOA_R) * (7.116776575 - 8.986947141 * zTop) + zTop) -
        0.02929748408 +
        1.244470688 / (zTop + 2.217960394 * Math.sqrt(1.0 / (zTop + 2.172158207)))));

  let odR = Math.exp(-h0 / 8.0) * chapmanPos_F32(r0 / 8.0, absMu);
  let odM = Math.exp(-h0 / 1.2) * chapmanPos_F32(r0 / 1.2, absMu);
  if (mu < 0.0) {
    const sPerp = Math.sqrt(Math.max(0.0, 1.0 - mu * mu));
    let hp = h0 - (r0 * mu * mu) / (1.0 + sPerp);
    if (hp < 0.0) hp = 0.0;
    const rp = RE_ARS + hp;
    odR = 2.0 * Math.exp(-hp / 8.0) * chapmanPos_F32(rp / 8.0, 0.0) - odR;
    odM = 2.0 * Math.exp(-hp / 1.2) * chapmanPos_F32(rp / 1.2, 0.0) - odM;
  }
  odR = 8.0 * (odR - EXP_TOA_R * chTopR);
  odM = 1.2 * odM;
  if (odR < 0.0) odR = 0.0;
  if (odM < 0.0) odM = 0.0;

  const tR = Math.exp(-(BR0 * odR + BM_EFF * odM + BO0 * odZ));
  const tG = Math.exp(-(BR1 * odR + BM_EFF * odM + BO1 * odZ));
  const tB = Math.exp(-(BR2 * odR + BM_EFF * odM + BO2 * odZ));
  return tR + tG + tB;
}

function odS_closed_3ch_sum(h0, mu) {
  // Same F3.1 + F3.2 returning (odR + odM + odZ) for sky-islands comparison
  const r0 = RE_ARS + h0;
  const u0 = r0 * mu;
  const u02 = u0 * u0;
  const twoRe = 2.0 * RE_ARS;
  const wLoArg = u02 + (10.0 - h0) * (twoRe + 10.0 + h0);
  const wMidArg = u02 + (25.0 - h0) * (twoRe + 25.0 + h0);
  const wHiArg = u02 + (40.0 - h0) * (twoRe + 40.0 + h0);
  const wLo = wLoArg > 0.0 ? Math.sqrt(wLoArg) : 0.0;
  const wMid = wMidArg > 0.0 ? Math.sqrt(wMidArg) : 0.0;
  const wHi = wHiArg > 0.0 ? Math.sqrt(wHiArg) : 0.0;
  const d0 = h0 * (twoRe + h0) - u02;
  const ReOverDh = RE_ARS / 15.0;
  let odZ = 0.0;
  let a, b, L, Da, Db, dD;
  a = u0 > -wHi ? u0 : -wHi; b = a > -wMid ? a : -wMid; L = b - a;
  if (L > 0.0) { Da = (d0 + a * a) * INV_RE2_ARS; Db = (d0 + b * b) * INV_RE2_ARS; dD = Db - Da; odZ += -L * (ozoneSeg_F31(Da + Db, L * L * INV_RE2_ARS, dD * dD) * ReOverDh - 40.0 / 15.0); }
  a = u0 > -wMid ? u0 : -wMid; b = a > -wLo ? a : -wLo; L = b - a;
  if (L > 0.0) { Da = (d0 + a * a) * INV_RE2_ARS; Db = (d0 + b * b) * INV_RE2_ARS; dD = Db - Da; odZ += L * (ozoneSeg_F31(Da + Db, L * L * INV_RE2_ARS, dD * dD) * ReOverDh - 10.0 / 15.0); }
  a = u0 > wLo ? u0 : wLo; b = a > wMid ? a : wMid; L = b - a;
  if (L > 0.0) { Da = (d0 + a * a) * INV_RE2_ARS; Db = (d0 + b * b) * INV_RE2_ARS; dD = Db - Da; odZ += L * (ozoneSeg_F31(Da + Db, L * L * INV_RE2_ARS, dD * dD) * ReOverDh - 10.0 / 15.0); }
  a = u0 > wMid ? u0 : wMid; b = a > wHi ? a : wHi; L = b - a;
  if (L > 0.0) { Da = (d0 + a * a) * INV_RE2_ARS; Db = (d0 + b * b) * INV_RE2_ARS; dD = Db - Da; odZ += -L * (ozoneSeg_F31(Da + Db, L * L * INV_RE2_ARS, dD * dD) * ReOverDh - 40.0 / 15.0); }
  if (odZ < 0.0) odZ = 0.0;
  const absMu = mu < 0.0 ? -mu : mu;
  let odR = Math.exp(-h0 / 8.0) * chapmanPos_F32(r0 / 8.0, absMu);
  let odM = Math.exp(-h0 / 1.2) * chapmanPos_F32(r0 / 1.2, absMu);
  if (mu < 0.0) {
    const sPerp = Math.sqrt(Math.max(0.0, 1.0 - mu * mu));
    let hp = h0 - (r0 * mu * mu) / (1.0 + sPerp);
    if (hp < 0.0) hp = 0.0;
    const rp = RE_ARS + hp;
    odR = 2.0 * Math.exp(-hp / 8.0) * chapmanPos_F32(rp / 8.0, 0.0) - odR;
    odM = 2.0 * Math.exp(-hp / 1.2) * chapmanPos_F32(rp / 1.2, 0.0) - odM;
  }
  return 8.0 * odR + 1.2 * odM + odZ;
}

function benchWorld2() {
  const N_BUF = 16384;
  const MASK = N_BUF - 1;
  const rng = mulberry32(202);
  const arrH = new Float64Array(N_BUF);
  const arrMu = new Float64Array(N_BUF);
  for (let i = 0; i < N_BUF; i++) {
    const h = rng() * 48.0;
    const r0 = RE_ARS + h;
    const mhz = -Math.sqrt(Math.max(0.0, 1.0 - (RE_ARS * RE_ARS) / (r0 * r0)));
    const u = rng();
    arrH[i] = h;
    arrMu[i] = mhz + (1.0 - mhz) * u * u;
  }
  const N_ARS = 512 * 256 * 80; // 10,485,760 sunT calls per sky rebake
  const origArs = benchV8(
    'world2_arsrelate_sunT_orig_14step',
    () => {
      let s = 0;
      for (let i = 0; i < 100000; i++) { const j = i & MASK; s += sunT_orig_14step_sum(arrH[j], arrMu[j]); }
      return s;
    },
    () => {
      let s = 0;
      for (let i = 0; i < N_ARS; i++) { const j = i & MASK; s += sunT_orig_14step_sum(arrH[j], arrMu[j]); }
      return s;
    },
    N_ARS,
    3
  );
  const closedArs = benchV8(
    'world2_arsrelate_sunT_closed_0loop',
    () => {
      let s = 0;
      for (let i = 0; i < 100000; i++) { const j = i & MASK; s += sunT_closed_3ch_sum(arrH[j], arrMu[j]); }
      return s;
    },
    () => {
      let s = 0;
      for (let i = 0; i < N_ARS; i++) { const j = i & MASK; s += sunT_closed_3ch_sum(arrH[j], arrMu[j]); }
      return s;
    },
    N_ARS,
    3
  );

  const N_SI = 256 * 128 * 40; // 1,310,720 odS calls per sky-islands bake
  const origSI = benchV8(
    'world2_skyislands_odS_orig_12step',
    () => {
      let s = 0;
      for (let i = 0; i < 50000; i++) { const j = i & MASK; s += odS_orig_12step_sum(arrH[j], arrMu[j]); }
      return s;
    },
    () => {
      let s = 0;
      for (let i = 0; i < N_SI; i++) { const j = i & MASK; s += odS_orig_12step_sum(arrH[j], arrMu[j]); }
      return s;
    },
    N_SI,
    3
  );
  const closedSI = benchV8(
    'world2_skyislands_odS_closed_0loop',
    () => {
      let s = 0;
      for (let i = 0; i < 50000; i++) { const j = i & MASK; s += odS_closed_3ch_sum(arrH[j], arrMu[j]); }
      return s;
    },
    () => {
      let s = 0;
      for (let i = 0; i < N_SI; i++) { const j = i & MASK; s += odS_closed_3ch_sum(arrH[j], arrMu[j]); }
      return s;
    },
    N_SI,
    3
  );

  return {
    world: 'arsrelate/arrow-over-black-sand :: sunT & StarKnightt/sky-islands :: odS',
    task_id: 'F3.1+F3.2->F3.3',
    workload_desc: '512x256 sky bake x 80 sunT calls/px = 10,485,760 evals/rebake',
    n_evals: N_ARS,
    orig: origArs,
    closed: closedArs,
    v8_speedup_x: Number((origArs.median_ms / closedArs.median_ms).toFixed(2)),
    sky_islands_12step: {
      n_evals: N_SI,
      orig: origSI,
      closed: closedSI,
      v8_speedup_x: Number((origSI.median_ms / closedSI.median_ms).toFixed(2)),
    },
  };
}

// ============================================================================
// WORLD 3: theanandprasad/web-blackhole :: blackbodyRGB(T) (F4.1 + F4.2)
// Verbatim JS lines 419-440, 500,000 evals across T(r) in [1200, 38000] K
// ============================================================================
const lobe = (l, mu, s1, s2) => {
  const t = (l - mu) / (l < mu ? s1 : s2);
  return Math.exp(-0.5 * t * t);
};
function cie1931(l) {
  return [
    1.056 * lobe(l, 599.8, 37.9, 31.0) +
      0.362 * lobe(l, 442.0, 16.0, 26.7) -
      0.065 * lobe(l, 501.1, 20.4, 26.2),
    0.821 * lobe(l, 568.8, 46.9, 40.5) + 0.286 * lobe(l, 530.9, 16.3, 31.1),
    1.217 * lobe(l, 437.0, 11.8, 36.0) + 0.681 * lobe(l, 459.0, 26.0, 13.8),
  ];
}
function blackbodyRGB_verbatim(T) {
  const c2 = 1.4387769e7;
  let X = 0, Y = 0, Z = 0;
  for (let l = 380; l <= 780; l += 2) {
    const B = 1 / (Math.pow(l / 1000, 5) * (Math.exp(c2 / (l * T)) - 1));
    const [xb, yb, zb] = cie1931(l);
    X += B * xb;
    Y += B * yb;
    Z += B * zb;
  }
  return [
    3.2406 * X - 1.5372 * Y - 0.4986 * Z,
    -0.9689 * X + 1.8758 * Y + 0.0415 * Z,
    0.0557 * X - 0.2040 * Y + 1.0570 * Z,
    Y,
  ];
}

// Precomputed CIE tables (conservative world-code baseline, 4824 ALU)
const BB_N = 201;
const BB_L = new Float64Array(BB_N);
const BB_INV_L5 = new Float64Array(BB_N);
const BB_XB = new Float64Array(BB_N);
const BB_YB = new Float64Array(BB_N);
const BB_ZB = new Float64Array(BB_N);
for (let i = 0; i < BB_N; i++) {
  const l = 380 + 2 * i;
  BB_L[i] = l;
  BB_INV_L5[i] = 1.0 / Math.pow(l / 1000.0, 5);
  const c = cie1931(l);
  BB_XB[i] = c[0];
  BB_YB[i] = c[1];
  BB_ZB[i] = c[2];
}
function blackbodyRGB_precomp_sum(T) {
  const c2OverT = 1.4387769e7 / T;
  let X = 0, Y = 0, Z = 0;
  for (let i = 0; i < BB_N; i++) {
    const B = BB_INV_L5[i] / (Math.exp(c2OverT / BB_L[i]) - 1.0);
    X += B * BB_XB[i];
    Y += B * BB_YB[i];
    Z += B * BB_ZB[i];
  }
  const r = 3.2406 * X - 1.5372 * Y - 0.4986 * Z;
  const g = -0.9689 * X + 1.8758 * Y + 0.0415 * Z;
  const b = 0.0557 * X - 0.2040 * Y + 1.0570 * Z;
  return r + g + b + Y;
}

const Y_REF_6500 = blackbodyRGB_verbatim(6500.0)[3];

function blackbodyRGB_closed_sum(T) {
  // Discovered F4.1 (chromaticity x, y) + F4.2 (photopic luminance Y/Y6500)
  const u = 10000.0 / T;
  const x = 0.7141117 - 9.0553336 / (u * (u + 0.6760174) + 19.1987306);
  const y = u * (u * u * (0.0001216 * u - 0.0017465) + 0.0678867) + 0.2248103;
  const logY =
    u * (0.0110711 * u - 2.5713928) +
    3.7547342 +
    0.2931958 / (u + 0.0281621 * Math.exp(u));
  const Y = Y_REF_6500 * Math.exp(logY);
  const Y_over_y = Y / y;
  const X = x * Y_over_y;
  const Z = (1.0 - x - y) * Y_over_y;
  const r = 3.2406 * X - 1.5372 * Y - 0.4986 * Z;
  const g = -0.9689 * X + 1.8758 * Y + 0.0415 * Z;
  const b = 0.0557 * X - 0.2040 * Y + 1.0570 * Z;
  return r + g + b + Y;
}

function blackbodyXY_closed_sum(T) {
  // Pure F4.1 chromaticity -> peak-normalized Rec.709 RGB (0 exp, 0 pow!)
  const u = 10000.0 / T;
  const x = 0.7141117 - 9.0553336 / (u * (u + 0.6760174) + 19.1987306);
  const y = u * (u * u * (0.0001216 * u - 0.0017465) + 0.0678867) + 0.2248103;
  const z = 1.0 - x - y;
  let r = 3.2406 * x - 1.5372 * y - 0.4986 * z;
  let g = -0.9689 * x + 1.8758 * y + 0.0415 * z;
  let b = 0.0557 * x - 0.2040 * y + 1.0570 * z;
  if (r < 0.0) r = 0.0;
  if (g < 0.0) g = 0.0;
  if (b < 0.0) b = 0.0;
  const mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
  return (r + g + b) / (mx + 1e-12);
}

function benchWorld3() {
  const N_EVAL = 500000;
  const N_BUF = 16384;
  const MASK = N_BUF - 1;
  const rng = mulberry32(303);
  const arrT = new Float64Array(N_BUF);
  const logMin = Math.log(1200.0);
  const logMax = Math.log(38000.0);
  for (let i = 0; i < N_BUF; i++) {
    arrT[i] = Math.exp(logMin + rng() * (logMax - logMin));
  }
  // Exact verbatim blackbodyRGB(T) from HTML (201 steps with inline cie1931)
  // Run 50,000 calls and scale? No, let's run 500,000 directly for precomp & closed,
  // and check 500,000 for verbatim too! Wait: 500k * 201 * 7 exp = ~700M exp -> ~4-6s. Let's run 50,000 for verbatim?
  // NO! The prompt explicitly says: "warmup + 500,000 evaluations across accretion-disk temperature profile T(r) in [1200, 38000] K"!
  // Let's run the FULL 500,000 evaluations for verbatim (3 trials, or 2 trials if >3s — let's measure 3 trials!).
  const origVerbatim = benchV8(
    'world3_blackbodyRGB_orig_verbatim_inlineCIE',
    () => {
      let s = 0;
      for (let i = 0; i < 2000; i++) {
        const res = blackbodyRGB_verbatim(arrT[i & MASK]);
        s += res[0] + res[1] + res[2] + res[3];
      }
      return s;
    },
    () => {
      let s = 0;
      for (let i = 0; i < N_EVAL; i++) {
        const res = blackbodyRGB_verbatim(arrT[i & MASK]);
        s += res[0] + res[1] + res[2] + res[3];
      }
      return s;
    },
    N_EVAL,
    3
  );
  const origPrecomp = benchV8(
    'world3_blackbodyRGB_orig_precompCIE_201step',
    () => {
      let s = 0;
      for (let i = 0; i < 5000; i++) s += blackbodyRGB_precomp_sum(arrT[i & MASK]);
      return s;
    },
    () => {
      let s = 0;
      for (let i = 0; i < N_EVAL; i++) s += blackbodyRGB_precomp_sum(arrT[i & MASK]);
      return s;
    },
    N_EVAL,
    3
  );
  const closedFull = benchV8(
    'world3_blackbodyRGB_closed_xyY',
    () => {
      let s = 0;
      for (let i = 0; i < 20000; i++) s += blackbodyRGB_closed_sum(arrT[i & MASK]);
      return s;
    },
    () => {
      let s = 0;
      for (let i = 0; i < N_EVAL; i++) s += blackbodyRGB_closed_sum(arrT[i & MASK]);
      return s;
    },
    N_EVAL,
    5
  );
  const closedXY = benchV8(
    'world3_blackbodyRGB_closed_xy_0exp',
    () => {
      let s = 0;
      for (let i = 0; i < 20000; i++) s += blackbodyXY_closed_sum(arrT[i & MASK]);
      return s;
    },
    () => {
      let s = 0;
      for (let i = 0; i < N_EVAL; i++) s += blackbodyXY_closed_sum(arrT[i & MASK]);
      return s;
    },
    N_EVAL,
    5
  );
  return {
    world: 'theanandprasad/web-blackhole :: blackbodyRGB(T)',
    task_id: 'F4.1+F4.2',
    workload_desc: '500,000 evaluations across accretion-disk T(r) in [1200, 38000] K',
    n_evals: N_EVAL,
    orig: origVerbatim,
    orig_precomp_cie: origPrecomp,
    closed: closedFull,
    closed_chromaticity_only: closedXY,
    v8_speedup_vs_verbatim_x: Number((origVerbatim.median_ms / closedFull.median_ms).toFixed(2)),
    v8_speedup_vs_precomp_x: Number((origPrecomp.median_ms / closedFull.median_ms).toFixed(2)),
    v8_speedup_xy_vs_verbatim_x: Number((origVerbatim.median_ms / closedXY.median_ms).toFixed(2)),
  };
}

// ============================================================================
// WORLD 4: kenzohikari/3d-black-hole-simulator :: tracePhotonRayCPU deflection (F5.1)
// Exact 512 x 512 = 262,144 lensed starfield rays
// ============================================================================
const BETA_C = 2.598076211353316;
const INV_BETA_C = 1.0 / BETA_C;

function tracePhotonDeflect_verlet160(b) {
  // Verbatim port of kenzohikari/3d-black-hole-simulator :: tracePhotonRayCPU (Schwarzschild rs=1, 160 steps)
  let px = 48.0, pz = b;
  let vx = -1.0, vz = 0.0;
  const L2 = b * b;
  let phiAcc = 0.0;
  const rEsc = 52.0;
  for (let step = 0; step < 160; step++) {
    const r = Math.hypot(px, pz);
    if (r <= 1.01) break;
    if (r > rEsc && px * vx + pz * vz > 0.0) break;

    const spMag = Math.hypot(vx, vz);
    let dsNear = 0.14 * Math.max(0.15, r - 0.75);
    if (dsNear < 0.03) dsNear = 0.03;
    else if (dsNear > 0.40) dsNear = 0.40;
    let dsFar = 0.24 * r;
    if (dsFar < 0.25) dsFar = 0.25;
    else if (dsFar > 1.85) dsFar = 1.85;
    let tSm = (r - 3.0) * 0.25;
    if (tSm < 0.0) tSm = 0.0;
    else if (tSm > 1.0) tSm = 1.0;
    const sm = tSm * tSm * (3.0 - 2.0 * tSm);
    const ds = dsNear + (dsFar - dsNear) * sm;
    const dl = ds / (spMag > 1.0 ? spMag : 1.0);

    const r2 = r * r;
    const r5 = Math.max(1e-6, r2 * r2 * r);
    const k = (-1.5 * L2) / r5;
    const ax = k * px, az = k * pz;

    const mvx = vx + 0.5 * ax * dl;
    const mvz = vz + 0.5 * az * dl;
    px += mvx * dl;
    pz += mvz * dl;

    const rn = Math.hypot(px, pz);
    const rn2 = rn * rn;
    const rn5 = Math.max(1e-6, rn2 * rn2 * rn);
    const kn = (-1.5 * L2) / rn5;
    const nvx = vx + 0.5 * (ax + kn * px) * dl;
    const nvz = vz + 0.5 * (az + kn * pz) * dl;

    const cross = vx * nvz - vz * nvx;
    const dot = vx * nvx + vz * nvz;
    phiAcc += Math.atan2(cross, dot);
    vx = nvx;
    vz = nvz;
  }
  return phiAcc;
}

function tracePhotonDeflect_closed_F51(b) {
  // Discovered F5.1 Champion (results_F5.json :: 22 ALU, 84.80 dB)
  const d = b * INV_BETA_C - 1.0;
  return 0.99543312 * Math.log(1.000594 + 0.07932392 / (d + 0.29829562) + 0.68820421 / d);
}

function benchWorld4() {
  // 512 x 512 lensed starfield impact parameters b(x, y)
  const W = 512, H = 512;
  const N_RAYS = W * H; // 262,144
  const arrB = new Float64Array(N_RAYS);
  let validCount = 0;
  for (let y = 0; y < H; y++) {
    const ny = ((y + 0.5) / H) * 2.0 - 1.0;
    for (let x = 0; x < W; x++) {
      const nx = ((x + 0.5) / W) * 2.0 - 1.0;
      const b = Math.hypot(nx, ny) * 22.0;
      if (b > 2.605) {
        arrB[validCount++] = b;
      }
    }
  }
  const orig = benchV8(
    'world4_geodesic_orig_verlet160',
    () => {
      let s = 0;
      for (let i = 0; i < 4000; i++) s += tracePhotonDeflect_verlet160(arrB[i]);
      return s;
    },
    () => {
      let s = 0;
      for (let i = 0; i < validCount; i++) s += tracePhotonDeflect_verlet160(arrB[i]);
      return s;
    },
    validCount,
    3
  );
  const closed = benchV8(
    'world4_geodesic_closed_F51',
    () => {
      let s = 0;
      for (let i = 0; i < 10000; i++) s += tracePhotonDeflect_closed_F51(arrB[i]);
      return s;
    },
    () => {
      let s = 0;
      for (let i = 0; i < validCount; i++) s += tracePhotonDeflect_closed_F51(arrB[i]);
      return s;
    },
    validCount,
    5
  );
  return {
    world: 'kenzohikari/3d-black-hole-simulator :: tracePhotonRayCPU deflection',
    task_id: 'F5.1',
    workload_desc: `512x512 lensed starfield pass (${validCount} uncaptured rays outside b_c)`,
    n_evals: validCount,
    total_pixels: N_RAYS,
    orig,
    closed,
    v8_speedup_x: Number((orig.median_ms / closed.median_ms).toFixed(2)),
  };
}

// ============================================================================
// WORLD 5: axeldinh/Fluid-Simulation :: waveK + pistonGain (F1.1 + F1.4)
// Exact 2,000,000 spectral wave evaluations
// ============================================================================
function waveK_orig_40step(w, g, h) {
  // Verbatim lines 1520-1524 of axeldinh__Fluid-Simulation.html
  let k = Math.max((w * w) / g, w / Math.sqrt(g * h));
  for (let i = 0; i < 40; i++) {
    const t = Math.tanh(k * h);
    const f = g * k * t - w * w;
    const df = g * t + g * k * h * (1 - t * t);
    k -= f / df;
  }
  return k;
}
function pistonGain_orig(k, h) {
  const q = 2.0 * k * h;
  // Safe overflow guard for very large q while faithful to Math.cosh/Math.sinh in domain
  if (q > 40.0) return 2.0;
  return (2.0 * (Math.cosh(q) - 1.0)) / (Math.sinh(q) + q);
}

function waveK_closed_F11(w, g, h) {
  // Discovered F1.1 Champion (results_F1.json :: 32 ALU, 0 transcendentals, 78.22 dB)
  const x = (w * w * h) / g;
  const s = Math.sqrt(x);
  const x2 = x * x;
  const t1 = -s - x * (s + 0.07753391) - 1.7774181;
  return (x + s * (3.187601 / (s * s * x2 * x2 + t1 * t1))) / h;
}

function pistonGain_closed_F14(w, g, h) {
  // Discovered F1.4 Champion (results_F1.json :: 23 ALU, 0 transcendentals, 63.96 dB)
  const x = (w * w * h) / g;
  const s = Math.sqrt(x);
  const a = 0.19997315 * x * x + 0.71259351;
  const b = s + a * a;
  return 2.0 - (-0.00117887 + 4.54910656 / (b * b + 2.02405813));
}

function waveK_and_piston_closed(w, g, h) {
  // Shared x, s between waveK and pistonGain!
  const x = (w * w * h) / g;
  const s = Math.sqrt(x);
  const x2 = x * x;
  const t1 = -s - x * (s + 0.07753391) - 1.7774181;
  const k = (x + s * (3.187601 / (s * s * x2 * x2 + t1 * t1))) / h;
  const a = 0.19997315 * x2 + 0.71259351;
  const b = s + a * a;
  const gain = 2.0 - (-0.00117887 + 4.54910656 / (b * b + 2.02405813));
  return k + gain;
}

function benchWorld5() {
  const N_EVAL = 2000000;
  const N_BUF = 16384;
  const MASK = N_BUF - 1;
  const rng = mulberry32(505);
  const arrW = new Float64Array(N_BUF);
  const arrH = new Float64Array(N_BUF);
  for (let i = 0; i < N_BUF; i++) {
    arrW[i] = Math.exp(Math.log(0.4) + rng() * (Math.log(8.0) - Math.log(0.4)));
    arrH[i] = Math.exp(Math.log(0.1) + rng() * (Math.log(20.0) - Math.log(0.1)));
  }
  const G = 9.81;

  const origWaveK = benchV8(
    'world5_waveK_orig_40step',
    () => {
      let s = 0;
      for (let i = 0; i < 20000; i++) s += waveK_orig_40step(arrW[i & MASK], G, arrH[i & MASK]);
      return s;
    },
    () => {
      let s = 0;
      for (let i = 0; i < N_EVAL; i++) s += waveK_orig_40step(arrW[i & MASK], G, arrH[i & MASK]);
      return s;
    },
    N_EVAL,
    3
  );
  const closedWaveK = benchV8(
    'world5_waveK_closed_F11',
    () => {
      let s = 0;
      for (let i = 0; i < 50000; i++) s += waveK_closed_F11(arrW[i & MASK], G, arrH[i & MASK]);
      return s;
    },
    () => {
      let s = 0;
      for (let i = 0; i < N_EVAL; i++) s += waveK_closed_F11(arrW[i & MASK], G, arrH[i & MASK]);
      return s;
    },
    N_EVAL,
    5
  );

  const origBoth = benchV8(
    'world5_waveK_pistonGain_orig_40step',
    () => {
      let s = 0;
      for (let i = 0; i < 20000; i++) {
        const j = i & MASK;
        const k = waveK_orig_40step(arrW[j], G, arrH[j]);
        s += k + pistonGain_orig(k, arrH[j]);
      }
      return s;
    },
    () => {
      let s = 0;
      for (let i = 0; i < N_EVAL; i++) {
        const j = i & MASK;
        const k = waveK_orig_40step(arrW[j], G, arrH[j]);
        s += k + pistonGain_orig(k, arrH[j]);
      }
      return s;
    },
    N_EVAL,
    3
  );
  const closedBoth = benchV8(
    'world5_waveK_pistonGain_closed_F11_F14',
    () => {
      let s = 0;
      for (let i = 0; i < 50000; i++) s += waveK_and_piston_closed(arrW[i & MASK], G, arrH[i & MASK]);
      return s;
    },
    () => {
      let s = 0;
      for (let i = 0; i < N_EVAL; i++) s += waveK_and_piston_closed(arrW[i & MASK], G, arrH[i & MASK]);
      return s;
    },
    N_EVAL,
    5
  );

  return {
    world: 'axeldinh/Fluid-Simulation :: waveK + pistonGain',
    task_id: 'F1.1+F1.4',
    workload_desc: '2,000,000 spectral wave evaluations',
    n_evals: N_EVAL,
    waveK_only: {
      orig: origWaveK,
      closed: closedWaveK,
      v8_speedup_x: Number((origWaveK.median_ms / closedWaveK.median_ms).toFixed(2)),
    },
    orig: origBoth,
    closed: closedBoth,
    v8_speedup_x: Number((origBoth.median_ms / closedBoth.median_ms).toFixed(2)),
  };
}

// ============================================================================
// WORLD 6a: yithong1216/ocean-mob-sim :: seaWindHs (800-step JONSWAP, F6.1)
// ============================================================================
const G_OCEAN = 9.81;
function jonswapCPU(w, wp, alpha, gamma) {
  const sigma = w <= wp ? 0.07 : 0.09;
  const d = (w - wp) / (sigma * wp);
  const q = wp / w;
  return ((alpha * G_OCEAN * G_OCEAN) / (w * w * w * w * w)) * Math.exp(-1.25 * q * q * q * q) * Math.pow(gamma, Math.exp(-0.5 * d * d));
}
function seaWindHs_orig_800step(U, Fkm, gamma) {
  // Verbatim lines 1459-1462 of yithong1216__ocean-mob-sim.html
  const F = Fkm * 1000.0;
  const alpha = 0.076 * Math.pow((U * U) / (F * G_OCEAN), 0.22);
  const wp = 22.0 * Math.pow((G_OCEAN * G_OCEAN) / (U * F), 1.0 / 3.0);
  let m0 = 0.0;
  for (let i = 1; i <= 800; i++) m0 += jonswapCPU(i * 0.01, wp, alpha, gamma) * 0.01;
  return 4.0 * Math.sqrt(m0);
}
function seaWindHs_closed_F61(U, Fkm, gamma) {
  // Discovered F6.1 Champion (results_F6.json :: Agent+PSE, 47 ALU, 138.36 dB)
  const z = gamma - 1.0;
  const anchor = 0.017317951 * Math.pow(U, 133.0 / 150.0) * Math.pow(Fkm, 167.0 / 300.0);
  const g = (-0.21998949 * Math.sqrt(z + 0.83076668)) / (Math.sqrt(z + 0.59185846) + 1.65935927) + 0.21797654;
  return anchor * (1.0 + z * g);
}

function benchWorld6a() {
  const N_EVAL = 100000;
  const N_BUF = 4096;
  const MASK = N_BUF - 1;
  const rng = mulberry32(601);
  const arrU = new Float64Array(N_BUF);
  const arrF = new Float64Array(N_BUF);
  const arrG = new Float64Array(N_BUF);
  for (let i = 0; i < N_BUF; i++) {
    arrU[i] = 2.0 + rng() * 28.0;
    arrF[i] = 5.0 + rng() * 495.0;
    arrG[i] = 1.0 + rng() * 6.0;
  }
  const orig = benchV8(
    'world6a_seaWindHs_orig_800step',
    () => {
      let s = 0;
      for (let i = 0; i < 500; i++) s += seaWindHs_orig_800step(arrU[i & MASK], arrF[i & MASK], arrG[i & MASK]);
      return s;
    },
    () => {
      let s = 0;
      for (let i = 0; i < N_EVAL; i++) s += seaWindHs_orig_800step(arrU[i & MASK], arrF[i & MASK], arrG[i & MASK]);
      return s;
    },
    N_EVAL,
    3
  );
  const closed = benchV8(
    'world6a_seaWindHs_closed_F61',
    () => {
      let s = 0;
      for (let i = 0; i < 10000; i++) s += seaWindHs_closed_F61(arrU[i & MASK], arrF[i & MASK], arrG[i & MASK]);
      return s;
    },
    () => {
      let s = 0;
      for (let i = 0; i < N_EVAL; i++) s += seaWindHs_closed_F61(arrU[i & MASK], arrF[i & MASK], arrG[i & MASK]);
      return s;
    },
    N_EVAL,
    5
  );
  return {
    world: 'yithong1216/ocean-mob-sim :: seaWindHs',
    task_id: 'F6.1',
    workload_desc: '100,000 JONSWAP significant wave height evaluations (800-step loop vs closed-form)',
    n_evals: N_EVAL,
    orig,
    closed,
    v8_speedup_x: Number((orig.median_ms / closed.median_ms).toFixed(2)),
  };
}

// ============================================================================
// WORLD 6b: x66ccff/Bpex :: grenadeDrop2D (60Hz Euler ballistic rollout, F7.1)
// ============================================================================
function grenadeDrop2D_orig_euler60(v0, theta, X, kappa) {
  const dt = 1.0 / 60.0;
  let x = 0.0, y = 0.0;
  let vx = v0 * Math.cos(theta), vy = v0 * Math.sin(theta);
  for (let st = 0; st < 10000; st++) {
    const px = x, py = y;
    const spd = Math.hypot(vx, vy);
    vx += -kappa * spd * vx * dt;
    vy += (-9.81 - kappa * spd * vy) * dt;
    x += vx * dt;
    y += vy * dt;
    if (x >= X) {
      const alpha = (X - px) / Math.max(x - px, 1e-12);
      y = py + alpha * (y - py);
      break;
    }
  }
  return X * Math.tan(theta) - y;
}

function grenadeDrop2D_closed_F71(v0, theta, X, kappa) {
  // Discovered F7.1 Champion (results_F7.json :: 52 ALU, 69.02 dB vs DOP853)
  const c = Math.cos(theta);
  const s0 = 1.0 / c;
  const tau = Math.tan(theta);
  const xi = kappa * X;
  const v0c = v0 * c;
  const gam = (9.81 * X) / (v0c * v0c);
  const dyVac = 0.5 * gam * X;
  const f =
    -0.0584562 * gam +
    0.1045525 * s0 * xi * (-1.0663579 * gam * tau + s0) +
    0.7029204 * s0 -
    0.0711893 * tau;
  return dyVac * Math.exp(xi * f);
}

function benchWorld6b() {
  const N_EVAL = 200000;
  const N_BUF = 4096;
  const MASK = N_BUF - 1;
  const rng = mulberry32(701);
  const arrV0 = new Float64Array(N_BUF);
  const arrTh = new Float64Array(N_BUF);
  const arrX = new Float64Array(N_BUF);
  const arrK = new Float64Array(N_BUF);
  // Sample physical Bpex ballistic arcs (~40-150 Euler steps, mean ~75 steps, xi in [0.05, 1.5])
  for (let i = 0; i < N_BUF; i++) {
    const v0 = 20.0 + rng() * 90.0;
    const th = -0.25 + rng() * 1.0;
    const kap = Math.exp(Math.log(0.002) + rng() * (Math.log(0.03) - Math.log(0.002)));
    // Approx reachable range under drag
    const xVac = (v0 * v0 * Math.cos(th) * Math.cos(th)) / 9.81;
    const xHi = Math.min(0.6 * xVac, 1.4 / kap);
    const X = Math.max(5.0, (0.2 + 0.75 * rng()) * xHi);
    arrV0[i] = v0;
    arrTh[i] = th;
    arrX[i] = X;
    arrK[i] = kap;
  }
  const orig = benchV8(
    'world6b_grenadeDrop2D_orig_euler60',
    () => {
      let s = 0;
      for (let i = 0; i < 4000; i++) {
        const j = i & MASK;
        s += grenadeDrop2D_orig_euler60(arrV0[j], arrTh[j], arrX[j], arrK[j]);
      }
      return s;
    },
    () => {
      let s = 0;
      for (let i = 0; i < N_EVAL; i++) {
        const j = i & MASK;
        s += grenadeDrop2D_orig_euler60(arrV0[j], arrTh[j], arrX[j], arrK[j]);
      }
      return s;
    },
    N_EVAL,
    3
  );
  const closed = benchV8(
    'world6b_grenadeDrop2D_closed_F71',
    () => {
      let s = 0;
      for (let i = 0; i < 20000; i++) {
        const j = i & MASK;
        s += grenadeDrop2D_closed_F71(arrV0[j], arrTh[j], arrX[j], arrK[j]);
      }
      return s;
    },
    () => {
      let s = 0;
      for (let i = 0; i < N_EVAL; i++) {
        const j = i & MASK;
        s += grenadeDrop2D_closed_F71(arrV0[j], arrTh[j], arrX[j], arrK[j]);
      }
      return s;
    },
    N_EVAL,
    5
  );
  return {
    world: 'x66ccff/Bpex :: grenadeDrop2D',
    task_id: 'F7.1',
    workload_desc: '200,000 ballistic drop rollouts (60Hz Euler loop vs 52-ALU closed-form)',
    n_evals: N_EVAL,
    orig,
    closed,
    v8_speedup_x: Number((orig.median_ms / closed.median_ms).toFixed(2)),
  };
}

// ============================================================================
// EXTRA KERNELS: F8.1 (solveKepler) & F6.3 (airGlow 0-atan)
// ============================================================================
function solveKepler_orig(M, e) {
  let E = M + e * Math.sin(M);
  for (let i = 0; i < 40; i++) {
    const dE = (E - e * Math.sin(E) - M) / (1.0 - e * Math.cos(E));
    E -= dE;
    if (Math.abs(dE) < 1e-12) break;
  }
  return E;
}
function solveKepler_closed_F81(M, e) {
  // Discovered F8.1 Champion (results_F8.json :: 36 ALU, 65.54 dB, 0 nested trigs)
  const a = 1.0 - e * Math.cos(M);
  const p = e * Math.sin(M);
  const t1 = 0.00264661 - 0.99399735 * a;
  const t2 = p + 0.11357456;
  return M + p / Math.sqrt(t1 * t1 + 0.69957591 * t2 * t2 - 0.0103148);
}

function airGlow_orig_atan(dp, b, dist) {
  // Verbatim 3-scale analytical atan kernel from arsrelate/arrow-over-black-sand
  const r0 = 0.25, r1 = 1.1, r2 = 4.2;
  const w0 = 0.55, w1 = 0.30, w2 = 0.15;
  const h0 = Math.sqrt(dp * dp + r0 * r0);
  const h1 = Math.sqrt(dp * dp + r1 * r1);
  const h2 = Math.sqrt(dp * dp + r2 * r2);
  return (
    (w0 * (Math.atan((dist - b) / h0) + Math.atan(b / h0))) / h0 +
    (w1 * (Math.atan((dist - b) / h1) + Math.atan(b / h1))) / h1 +
    (w2 * (Math.atan((dist - b) / h2) + Math.atan(b / h2))) / h2
  );
}
function aSR_F63(x) {
  const z = x < 0.0 ? -x : x;
  return x * (-0.00015688 + 1.58377172 / (z + 0.74352932 + 0.80213246 / (z * z + z + 0.96985669)));
}
function airGlow_closed_F63(dp, b, dist) {
  // Discovered F6.3 Champion (results_F6.json :: 0 atan calls!)
  const r0 = 0.25, r1 = 1.1, r2 = 4.2;
  const w0 = 0.55, w1 = 0.30, w2 = 0.15;
  const h0 = Math.sqrt(dp * dp + r0 * r0);
  const h1 = Math.sqrt(dp * dp + r1 * r1);
  const h2 = Math.sqrt(dp * dp + r2 * r2);
  return (
    (w0 * (aSR_F63((dist - b) / h0) + aSR_F63(b / h0))) / h0 +
    (w1 * (aSR_F63((dist - b) / h1) + aSR_F63(b / h1))) / h1 +
    (w2 * (aSR_F63((dist - b) / h2) + aSR_F63(b / h2))) / h2
  );
}

function benchExtras() {
  const N_BUF = 16384;
  const MASK = N_BUF - 1;
  const rng = mulberry32(801);
  const arrM = new Float64Array(N_BUF);
  const arrE = new Float64Array(N_BUF);
  const arrDp = new Float64Array(N_BUF);
  const arrB = new Float64Array(N_BUF);
  const arrDist = new Float64Array(N_BUF);
  for (let i = 0; i < N_BUF; i++) {
    arrM[i] = rng() * Math.PI;
    arrE[i] = rng() * 0.92;
    arrDp[i] = 0.05 + rng() * 5.0;
    arrDist[i] = 2.0 + rng() * 40.0;
    arrB[i] = (rng() * 1.4 - 0.2) * arrDist[i];
  }
  const N_K = 2000000;
  const kOrig = benchV8(
    'extra_kepler_orig_newton40cap',
    () => { let s = 0; for (let i = 0; i < 20000; i++) s += solveKepler_orig(arrM[i & MASK], arrE[i & MASK]); return s; },
    () => { let s = 0; for (let i = 0; i < N_K; i++) s += solveKepler_orig(arrM[i & MASK], arrE[i & MASK]); return s; },
    N_K,
    3
  );
  const kClosed = benchV8(
    'extra_kepler_closed_F81',
    () => { let s = 0; for (let i = 0; i < 50000; i++) s += solveKepler_closed_F81(arrM[i & MASK], arrE[i & MASK]); return s; },
    () => { let s = 0; for (let i = 0; i < N_K; i++) s += solveKepler_closed_F81(arrM[i & MASK], arrE[i & MASK]); return s; },
    N_K,
    5
  );
  const gOrig = benchV8(
    'extra_airGlow_orig_6atan',
    () => { let s = 0; for (let i = 0; i < 20000; i++) { const j = i & MASK; s += airGlow_orig_atan(arrDp[j], arrB[j], arrDist[j]); } return s; },
    () => { let s = 0; for (let i = 0; i < N_K; i++) { const j = i & MASK; s += airGlow_orig_atan(arrDp[j], arrB[j], arrDist[j]); } return s; },
    N_K,
    3
  );
  const gClosed = benchV8(
    'extra_airGlow_closed_0atan_F63',
    () => { let s = 0; for (let i = 0; i < 50000; i++) { const j = i & MASK; s += airGlow_closed_F63(arrDp[j], arrB[j], arrDist[j]); } return s; },
    () => { let s = 0; for (let i = 0; i < N_K; i++) { const j = i & MASK; s += airGlow_closed_F63(arrDp[j], arrB[j], arrDist[j]); } return s; },
    N_K,
    5
  );
  return {
    F8_1_kepler: {
      world: 'j10leblanc/EERS2Simulation :: solveKepler',
      task_id: 'F8.1',
      n_evals: N_K,
      orig: kOrig,
      closed: kClosed,
      v8_speedup_x: Number((kOrig.median_ms / kClosed.median_ms).toFixed(2)),
    },
    F6_3_airGlow: {
      world: 'arsrelate/arrow-over-black-sand :: airGlow',
      task_id: 'F6.3',
      n_evals: N_K,
      orig: gOrig,
      closed: gClosed,
      v8_speedup_x: Number((gOrig.median_ms / gClosed.median_ms).toFixed(2)),
    },
  };
}

function main() {
  console.log(`=== Live Drop-In Real Node.js V8 JIT Benchmarks (Node ${process.version}, V8 ${process.versions.v8}) ===`);
  const tStart = process.hrtime.bigint();

  const w1 = benchWorld1();
  console.log(`[W1] ${w1.world}: orig=${w1.orig.median_ms} ms | closed=${w1.closed.median_ms} ms | speedup=${w1.v8_speedup_x}x (${w1.n_evals} evals)`);

  const w2 = benchWorld2();
  console.log(`[W2] ${w2.world}: orig=${w2.orig.median_ms} ms | closed=${w2.closed.median_ms} ms | speedup=${w2.v8_speedup_x}x (${w2.n_evals} evals)`);
  console.log(`     sky-islands 12-step: orig=${w2.sky_islands_12step.orig.median_ms} ms | closed=${w2.sky_islands_12step.closed.median_ms} ms | speedup=${w2.sky_islands_12step.v8_speedup_x}x`);

  const w3 = benchWorld3();
  console.log(`[W3] ${w3.world}: orig_verbatim=${w3.orig.median_ms} ms | orig_precomp=${w3.orig_precomp_cie.median_ms} ms | closed=${w3.closed.median_ms} ms | speedup=${w3.v8_speedup_vs_verbatim_x}x (vs precomp: ${w3.v8_speedup_vs_precomp_x}x)`);

  const w4 = benchWorld4();
  console.log(`[W4] ${w4.world}: orig=${w4.orig.median_ms} ms | closed=${w4.closed.median_ms} ms | speedup=${w4.v8_speedup_x}x (${w4.n_evals} rays)`);

  const w5 = benchWorld5();
  console.log(`[W5] ${w5.world}: orig=${w5.orig.median_ms} ms | closed=${w5.closed.median_ms} ms | speedup=${w5.v8_speedup_x}x (waveK only: ${w5.waveK_only.v8_speedup_x}x)`);

  const w6a = benchWorld6a();
  console.log(`[W6a] ${w6a.world}: orig=${w6a.orig.median_ms} ms | closed=${w6a.closed.median_ms} ms | speedup=${w6a.v8_speedup_x}x (${w6a.n_evals} evals)`);

  const w6b = benchWorld6b();
  console.log(`[W6b] ${w6b.world}: orig=${w6b.orig.median_ms} ms | closed=${w6b.closed.median_ms} ms | speedup=${w6b.v8_speedup_x}x (${w6b.n_evals} evals)`);

  const extras = benchExtras();
  console.log(`[Ex1] ${extras.F8_1_kepler.world}: orig=${extras.F8_1_kepler.orig.median_ms} ms | closed=${extras.F8_1_kepler.closed.median_ms} ms | speedup=${extras.F8_1_kepler.v8_speedup_x}x`);
  console.log(`[Ex2] ${extras.F6_3_airGlow.world}: orig=${extras.F6_3_airGlow.orig.median_ms} ms | closed=${extras.F6_3_airGlow.closed.median_ms} ms | speedup=${extras.F6_3_airGlow.v8_speedup_x}x`);

  const totalSec = Number(process.hrtime.bigint() - tStart) / 1e9;
  const payload = {
    runtime: {
      node_version: process.version,
      v8_version: process.versions.v8,
      platform: process.platform,
      arch: process.arch,
      elapsed_sec: Number(totalSec.toFixed(2)),
    },
    world1_caustic_volume: w1,
    world2_sky_atmosphere: w2,
    world3_web_blackhole: w3,
    world4_3d_black_hole_sim: w4,
    world5_fluid_simulation: w5,
    world6a_ocean_mob_sim: w6a,
    world6b_bpex_ballistics: w6b,
    extras,
  };
  fs.writeFileSync(OUT_PATH, JSON.stringify(payload, null, 2), 'utf-8');
  console.log(`Saved V8 raw benchmark results -> ${OUT_PATH} (${totalSec.toFixed(2)}s)`);
}

main();
