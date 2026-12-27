"""Experimental Phase 3 JPEG Research:
1. Blind Optimized-DHT Reachability Benchmark with Strict Boundary-Minima Rejection & Multi-Model Margin.
2. C++-Accelerated Guided Canonical DHT Search (edit-distance identifiability & scaling).
3. Matched-Cohort Bitstream Identifiability: Baseline Standard vs Baseline Optimized DHT
   vs Progressive Ah=0 Spectral vs Progressive Ah=1->0 Final Refinement vs Random Noise.

Strictly experimental (isolated in experimental/phase3/); never alters production engine.
"""
import io
import math
import random
import re
import time
import zlib
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from jpeg_profiles import profile as load_jpeg_profile
from jpeg_recovery import Reader, header as std_header, width_guess, width_guess_idct_edges
from jpeg_progressive import _build_lookup, parse_surviving_scans
from experimental.jpeg_phase2 import (
    _canonical_bits_from_lengths,
    _kraft_sum,
    joint_geometry_quant_inference,
)
from experimental.phase3.exact_eoi_dp import ExactEOI, longest_path


# =============================================================================
# 1. STRICT HYPOTHESIS GATE: BOUNDARY-MINIMA REJECTION & MULTI-MODEL MARGIN
# =============================================================================

def evaluate_dht_hypothesis_strict(suffix_unstuffed, eoi_engine, prof, allow_zero_pad=False):
    """Evaluate a single candidate DHT profile on an unstuffed JPEG suffix using C++ ExactEOI.

    Applies strict anti-false-positive gates (Phase 3 Rec #1):
    - Suffix coverage >= 50% of intact suffix bits
    - Rejects boundary minima: w <= lo + 1, w >= hi - 1, alpha_est <= 0.06, alpha_est >= 3.9
    - Requires independent corroboration from DC (`width_guess`) OR IDCT-edge (`width_guess_idct_edges`)
      matching `joint_geometry_quant_inference` (exact or 2x harmonic).
    Returns rich hypothesis dict with `accepted` bool and rejection `reason`.
    """
    E = len(suffix_unstuffed) * 8
    layout = (0,) if prof.components == 1 else (0,) * (prof.sx * prof.sy) + (1, 2)
    prep = eoi_engine.prepare(suffix_unstuffed, prof.tables, prof.comp_tables)
    length, nxt = eoi_engine.solve(prep, prof.comp_tables, layout, allow_zero_pad=allow_zero_pad)
    starts, end_bit = longest_path(length, nxt)
    n_mcus = len(starts)
    if n_mcus < 24:
        return dict(accepted=False, reason='short_chain', n_mcus=n_mcus, cov=0.0, w=None, ratio=1.0)
    cov = (end_bit - starts[0]) / max(float(E), 1.0)
    if cov < 0.50:
        return dict(accepted=False, reason='low_coverage', n_mcus=n_mcus, cov=round(cov, 4), w=None, ratio=1.0)

    r = Reader(suffix_unstuffed, prof.tables, prof.comp_tables)
    res_tail = r.tail(starts[0], layout, min_mcus=20, allow_zero_pad=allow_zero_pad)
    if res_tail is None:
        return dict(accepted=False, reason='tail_decode_fail', n_mcus=n_mcus, cov=round(cov, 4), w=None, ratio=1.0)
    dc, _, _ = res_tail
    blks = r.decode_blocks(starts[0], layout, max_mcus=len(dc))
    if blks is None or len(blks) != len(dc):
        return dict(accepted=False, reason='block_decode_fail', n_mcus=n_mcus, cov=round(cov, 4), w=None, ratio=1.0)

    lo_w = 8 if len(dc) < 500 else 12
    hi_w = min(1024, int(len(dc) / 2.2))

    wg_dc = width_guess(dc, prof.sy, prof.sx, components=prof.components)
    wg_idct = width_guess_idct_edges(blks, prof.sy, prof.sx, components=prof.components)
    wg_joint = joint_geometry_quant_inference(blks, prof.sy, prof.sx, components=prof.components, max_w=1024)

    # Collect corroborated width candidates while STRICTLY rejecting boundary minima!
    valid_ests = []
    if wg_dc is not None:
        w0, rat0 = wg_dc[0], wg_dc[1]
        if w0 > lo_w + 1 and w0 < hi_w - 1:
            valid_ests.append(('dc', w0, rat0, None))
    if wg_idct is not None:
        w1, rat1 = wg_idct[0], wg_idct[1]
        if w1 > lo_w + 1 and w1 < hi_w - 1:
            valid_ests.append(('idct', w1, rat1, None))
    if wg_joint is not None:
        wj, ratj, aj = wg_joint['w'], wg_joint['ratio'], wg_joint['alpha_est']
        # Boundary-minima rejection on BOTH width and alpha!
        if wj > lo_w + 1 and wj < hi_w - 1 and 0.06 < aj < 3.9:
            valid_ests.append(('joint', wj, ratj, aj))

    if not valid_ests:
        return dict(accepted=False, reason='boundary_or_no_geometry', n_mcus=n_mcus, cov=round(cov, 4), w=None, ratio=1.0)

    # Require corroboration: either >=2 estimators agree on w (within +/-1), OR a single
    # DC/IDCT estimator has a very strong dip (<0.55) away from boundaries.
    non_joint = [e for e in valid_ests if e[0] in ('dc', 'idct')]
    if not non_joint:
        return dict(accepted=False, reason='uncorroborated_joint_only', n_mcus=n_mcus, cov=round(cov, 4), w=None, ratio=1.0)

    best_e = min(non_joint, key=lambda e: e[2])
    w_best, rat_best = best_e[1], best_e[2]
    corroborated = any(
        (e[0] != best_e[0]) and (abs(e[1] - w_best) <= 1 or abs(e[1] / max(w_best, 1) - 2.0) < 0.03)
        for e in valid_ests
    )
    if not corroborated and rat_best > 0.55:
        return dict(
            accepted=False,
            reason='uncorroborated_weak_geometry',
            n_mcus=n_mcus,
            cov=round(cov, 4),
            w=w_best,
            ratio=round(rat_best, 4),
        )
    return dict(
        accepted=True,
        reason='ok',
        n_mcus=n_mcus,
        cov=round(cov, 4),
        w=w_best,
        ratio=round(rat_best, 4),
        corroborated=corroborated,
        estimators=[(e[0], e[1], round(e[2], 3)) for e in valid_ests],
    )


def select_best_model_with_margin(hypotheses, min_cov_margin=0.15, min_ratio_margin=0.08):
    """Apply minimum-margin gate across mutually incompatible candidate DHT models.

    Prevents accepting a hypothesis when two incompatible models achieve similar scores.
    Each item in `hypotheses` is (model_id, hyp_dict).
    """
    accepted = [(mid, h) for mid, h in hypotheses if h.get('accepted')]
    if not accepted:
        return None, 'no_accepted_model'
    # Rank by (high coverage, low geometry ratio)
    accepted.sort(key=lambda x: (-x[1]['cov'], x[1]['ratio']))
    best_id, best_h = accepted[0]
    if len(accepted) == 1:
        return (best_id, best_h), 'unique_accepted'
    sec_id, sec_h = accepted[1]
    # Incompatible if different inferred width (>1 MCU apart) or different DHT model
    if abs((best_h['w'] or 0) - (sec_h['w'] or 0)) <= 1 and best_h['cov'] >= 0.95 and sec_h['cov'] >= 0.95:
        return (best_id, best_h), 'consistent_top_models'
    cov_gap = best_h['cov'] - sec_h['cov']
    rat_gap = sec_h['ratio'] - best_h['ratio']
    if cov_gap < min_cov_margin and rat_gap < min_ratio_margin:
        return None, f'ambiguous_margin(cov_gap={cov_gap:.3f},rat_gap={rat_gap:.3f})'
    return (best_id, best_h), 'clear_margin'


# =============================================================================
# 2. C++-ACCELERATED GUIDED CANONICAL DHT SEARCH (EDIT-DISTANCE BENCHMARK)
# =============================================================================

def parse_jpeg_dht_lengths(raw_jpeg):
    """Extract canonical {sym: length} maps for every DHT table ID (0, 1, 16, 17) in a JPEG."""
    out = {}
    i = 2
    n = len(raw_jpeg)
    while i < n - 4:
        if raw_jpeg[i] != 0xFF:
            i += 1
            continue
        while i < n and raw_jpeg[i] == 0xFF:
            i += 1
        if i >= n:
            break
        mk = raw_jpeg[i]
        i += 1
        if mk in (0xD8, 0xD9) or (0xD0 <= mk <= 0xD7):
            continue
        ln = int.from_bytes(raw_jpeg[i:i + 2], 'big')
        if mk == 0xC4:
            part = raw_jpeg[i + 2:i + ln]
            j = 0
            while j + 17 <= len(part):
                tid = part[j]
                bits = part[j + 1:j + 17]
                j += 17
                tot = sum(bits)
                vals = part[j:j + tot]
                j += tot
                lmap = {}
                idx = 0
                for L, cnt in enumerate(bits, 1):
                    for _ in range(cnt):
                        lmap[vals[idx]] = L
                        idx += 1
                out[tid] = lmap
        i += ln
        if mk == 0xDA:
            break
    return out


def cpp_guided_dht_search(suffix_unstuffed, eoi_engine, init_lmaps, target_tid=16,
                          layout=(0, 0, 0, 0, 1, 2), comp_tables=((0, 16), (1, 17), (1, 17)),
                          budget=400, seed=7):
    """C++-accelerated Tabu/Simulated-Annealing canonical DHT search using ExactEOI coverage.

    Evaluates ~250-500 DHTs/sec via ExactEOI C++ kernel on a 25-40 KB suffix, testing the
    exact edit-distance radius within which canonical Huffman search can bridge a missing DHT.
    """
    rng = random.Random(seed)
    E = len(suffix_unstuffed) * 8
    base_tables = {}
    for tid, lmap in init_lmaps.items():
        b, v = _canonical_bits_from_lengths(lmap)
        base_tables[tid] = _build_lookup(b, v)

    cur_lmap = dict(init_lmaps[target_tid])
    active = sorted(cur_lmap.keys())
    hot_syms = [s for s in active if cur_lmap[s] <= 9]
    if len(hot_syms) < 4:
        hot_syms = active

    def eval_lmap(lmap):
        b, v = _canonical_bits_from_lengths(lmap)
        if _kraft_sum(b) > 65536:
            return -1.0, 0, 0.0
        lk = _build_lookup(b, v)
        if lk is None:
            return -1.0, 0, 0.0
        tbls = dict(base_tables)
        tbls[target_tid] = lk
        prep = eoi_engine.prepare(suffix_unstuffed, tbls, comp_tables)
        length, nxt = eoi_engine.solve(prep, comp_tables, layout, allow_zero_pad=False)
        starts, end_b = longest_path(length, nxt)
        n_m = len(starts)
        cov = (end_b - starts[0]) / max(float(E), 1.0) if n_m > 0 else 0.0
        return cov + 1e-4 * n_m, n_m, cov

    cur_sc, cur_m, cur_cov = eval_lmap(cur_lmap)
    best_sc, best_m, best_cov, best_lmap = cur_sc, cur_m, cur_cov, dict(cur_lmap)
    init_cov = cur_cov

    for step in range(budget):
        if best_cov >= 0.985:
            break
        temp = max(0.005, 0.08 * (1.0 - step / float(budget)))
        cand = dict(cur_lmap)
        a, b = rng.sample(hot_syms, 2)
        if rng.random() < 0.70:
            cand[a], cand[b] = cand[b], cand[a]
        else:
            if cand[a] > 2 and cand[b] < 15:
                cand[a] -= 1
                cand[b] += 1
        sc, nm, cov = eval_lmap(cand)
        if sc >= 0 and (sc > cur_sc or rng.random() < math.exp((sc - cur_sc) / temp)):
            cur_lmap, cur_sc, cur_m, cur_cov = cand, sc, nm, cov
            if sc > best_sc:
                best_sc, best_m, best_cov, best_lmap = sc, nm, cov, dict(cand)

    return dict(
        init_cov=round(init_cov, 4),
        best_cov=round(best_cov, 4),
        best_mcus=best_m,
        steps_used=step + 1 if budget > 0 else 0,
        recovered=(best_cov >= 0.985),
    )


# =============================================================================
# 3. MATCHED-COHORT IDENTIFIABILITY: BASELINE CUSTOM DHT vs PROGRESSIVE REFINEMENT
# =============================================================================

FEATURE_NAMES = (
    'ff00_per_kb',
    'markers_per_kb',
    'bit1_mean',
    'bit_trans_rate',
    'p_run1_ge4',
    'p_run1_ge6',
    'p_run1_ge8',
    'p_run1_ge10',
    'p_run0_ge4',
    'p_run0_ge6',
    'p_run0_ge8',
    'log_run1_run0_ge6',
    'bit_ac_lag1',
    'bit_ac_lag2',
    'bit_ac_lag4',
    'byte_00_rate',
    'byte_entropy',
    'local_bit1_std_1kb',
    'zlib_ratio',
)


def extract_phase3_bitstream_features(raw_scan_stuffed):
    """Extract 19 physically grounded bitstream features targeting symbol/table-class identifiability.

    Specifically captures:
    - Byte-stuffing & unstuffed-marker physics (`ff00_per_kb`, `markers_per_kb`).
    - Canonical Huffman 1-bit prefix asymmetry (`log_run1_run0_ge6`, `p_run1_ge6..10`)
      vs symmetric i.i.d. 1-bit refinement/sign flags in progressive Ah=1->0 scans.
    - Bit-level Markov autocorrelation at lags 1, 2, 4 (multi-bit VLI vs 1-bit refinement).
    - Local 1 KB window stationarity (`local_bit1_std_1kb`) and zero-byte rate.
    - Unstuffed compressibility (`zlib_ratio`).
    """
    kb = max(len(raw_scan_stuffed) / 1024.0, 1e-6)
    ff00_kb = raw_scan_stuffed.count(b'\xff\x00') / kb
    n_markers = len(re.findall(rb'\xff(?!\x00)', raw_scan_stuffed))
    markers_kb = n_markers / kb
    unstuffed = raw_scan_stuffed.replace(b'\xff\x00', b'\xff')
    if len(unstuffed) > 65536:
        unstuffed = unstuffed[-65536:]
    u8 = np.frombuffer(unstuffed, dtype=np.uint8)
    bits = np.unpackbits(u8)
    nb = max(len(bits), 1)
    b_mean = float(bits.mean())
    b_trans = float(np.mean(bits[1:] != bits[:-1])) if nb > 1 else 0.5

    padded = np.empty(nb + 2, dtype=np.uint8)
    padded[0] = 2
    padded[1:-1] = bits
    padded[-1] = 2
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    run_lens = edges[1:] - edges[:-1]
    run_vals = bits[edges[:-1]]
    r1 = run_lens[run_vals == 1]
    r0 = run_lens[run_vals == 0]
    n_runs = max(len(run_lens), 1)

    p1_4 = float(np.sum(r1 >= 4)) / n_runs
    p1_6 = float(np.sum(r1 >= 6)) / n_runs
    p1_8 = float(np.sum(r1 >= 8)) / n_runs
    p1_10 = float(np.sum(r1 >= 10)) / n_runs
    p0_4 = float(np.sum(r0 >= 4)) / n_runs
    p0_6 = float(np.sum(r0 >= 6)) / n_runs
    p0_8 = float(np.sum(r0 >= 8)) / n_runs
    log_asym6 = math.log((p1_6 + 1e-5) / (p0_6 + 1e-5))

    bf = bits.astype(np.float32) - b_mean
    var_b = float(np.mean(bf * bf)) + 1e-9
    ac1 = float(np.mean(bf[1:] * bf[:-1])) / var_b
    ac2 = float(np.mean(bf[2:] * bf[:-2])) / var_b
    ac4 = float(np.mean(bf[4:] * bf[:-4])) / var_b

    hist = np.bincount(u8, minlength=256).astype(np.float64) / max(len(u8), 1)
    b00 = float(hist[0])
    h_byte = -float(np.sum(hist[hist > 0] * np.log2(hist[hist > 0])))

    n_win = len(u8) // 1024
    if n_win >= 4:
        w_bits = bits[:n_win * 8192].reshape(n_win, 8192).mean(axis=1)
        loc_std = float(np.std(w_bits))
    else:
        loc_std = 0.0

    z_ratio = len(zlib.compress(unstuffed[:16384], 6)) / max(float(min(len(unstuffed), 16384)), 1.0)
    return np.array([
        ff00_kb, markers_kb, b_mean, b_trans,
        p1_4, p1_6, p1_8, p1_10,
        p0_4, p0_6, p0_8, log_asym6,
        ac1, ac2, ac4,
        b00, h_byte, loc_std, z_ratio,
    ], dtype=np.float64)


def _generate_diverse_scene(w, h, seed):
    """Generate diverse synthetic scenes (natural smooth, high-texture foliage, UI/text, mixed)."""
    rng = np.random.default_rng(seed)
    kind = seed % 4
    y, x = np.mgrid[:h, :w]
    if kind == 0:
        # Smooth natural lighting + soft bokeh blobs
        arr = np.stack([
            115 + 75 * np.sin(x / 180.0 + seed) + 35 * np.cos(y / 140.0),
            125 + 65 * np.cos((x + y) / 210.0 + seed * 0.5),
            135 + 60 * np.sin((x - 1.3 * y) / 190.0),
        ], axis=2)
        arr = np.clip(arr + rng.normal(0, 6, arr.shape), 0, 255).astype(np.uint8)
        im = Image.fromarray(arr).filter(ImageFilter.GaussianBlur(1.5))
        return np.asarray(im)
    if kind == 1:
        # High-texture photographic scene (foliage/fabric-like)
        arr = np.stack([
            120 + 60 * np.sin(x / 17.0) * np.cos(y / 23.0) + 40 * np.sin((x + y) / 61.0),
            130 + 55 * np.cos(x / 19.0 - y / 13.0) + 35 * np.cos(x / 47.0),
            105 + 50 * np.sin(x / 29.0 + y / 17.0),
        ], axis=2)
        arr = np.clip(arr + rng.normal(0, 24, arr.shape), 0, 255).astype(np.uint8)
        return arr
    if kind == 2:
        # UI / document / high-contrast mixed scene
        arr = np.full((h, w, 3), 242, dtype=np.uint8)
        im = Image.fromarray(arr)
        dr = ImageDraw.Draw(im)
        for k in range(36):
            x0 = int(rng.integers(0, max(w - 160, 1)))
            y0 = int(rng.integers(0, max(h - 120, 1)))
            col = tuple(int(c) for c in rng.integers(20, 235, 3))
            dr.rectangle([x0, y0, x0 + int(rng.integers(40, 180)), y0 + int(rng.integers(20, 110))], fill=col, outline=(25, 25, 25), width=2)
        return np.asarray(im)
    # Mixed photo + sharp edges
    arr = np.stack([
        125 + 70 * np.sin(x / 47.0 + seed) * np.cos(y / 59.0),
        120 + 65 * np.cos(x / 67.0 - y / 53.0),
        130 + 60 * np.sin(x / 41.0 + y / 79.0),
    ], axis=2)
    arr = np.clip(arr + rng.normal(0, 14, arr.shape), 0, 255).astype(np.uint8)
    im = Image.fromarray(arr)
    dr = ImageDraw.Draw(im)
    for k in range(12):
        cx = int((k * 131 + seed * 17) % max(w - 100, 1))
        cy = int((k * 89 + seed * 23) % max(h - 100, 1))
        dr.ellipse([cx, cy, cx + 110, cy + 90], fill=(230, 210, 180), outline=(30, 40, 140), width=3)
    return np.asarray(im)


def run_matched_cohort_identifiability(n_images=16, qualities=(72, 82, 90), tail_bytes=32768):
    """Evaluate leave-one-image-group-out identifiability across 5 matched JPEG suffix classes.

    Every image is encoded at matched qualities into:
      0: BASELINE_STD      (SOF0, Annex K)
      1: BASELINE_OPT      (SOF0, optimize=True custom DHT)
      2: PROG_AH0_SPECTRAL (SOF2, final Ah=0 AC spectral scan tail, zero 0xFFDA)
      3: PROG_AH1_REFINE   (SOF2, final Ah=1->0 refinement scan tail, zero 0xFFDA)
      4: RANDOM_NOISE      (uniform random bytes)
    Returns exact CV confusion matrix, binary BASELINE_OPT vs PROG_AH1_REFINE ROC-AUC & accuracy,
    and per-feature Fisher Discriminant Ratios (FDR).
    """
    classes = ('BASELINE_STD', 'BASELINE_OPT', 'PROG_AH0_SPECTRAL', 'PROG_AH1_REFINE', 'RANDOM_NOISE')
    X_list, y_list, grp_list = [], [], []
    rng_noise = np.random.default_rng(1337)

    for img_id in range(n_images):
        arr = _generate_diverse_scene(1600, 1200, seed=1000 + img_id)
        im = Image.fromarray(arr)
        for q in qualities:
            # 0: BASELINE_STD
            b0 = io.BytesIO()
            im.save(b0, 'JPEG', quality=q, subsampling=2, optimize=False)
            r0 = b0.getvalue()
            s0 = r0.index(b'\xff\xda')
            sc0 = r0[s0 + 2 + int.from_bytes(r0[s0 + 2:s0 + 4], 'big'):-2]
            if len(sc0) >= 8192:
                X_list.append(extract_phase3_bitstream_features(sc0[-tail_bytes:]))
                y_list.append(0)
                grp_list.append(img_id)

            # 1: BASELINE_OPT
            b1 = io.BytesIO()
            im.save(b1, 'JPEG', quality=q, subsampling=2, optimize=True)
            r1 = b1.getvalue()
            s1 = r1.index(b'\xff\xda')
            sc1 = r1[s1 + 2 + int.from_bytes(r1[s1 + 2:s1 + 4], 'big'):-2]
            if len(sc1) >= 8192:
                X_list.append(extract_phase3_bitstream_features(sc1[-tail_bytes:]))
                y_list.append(1)
                grp_list.append(img_id)

            # 2 & 3: Progressive scans from the SAME image & quality (optimize=True, matching real encoders!)
            bp = io.BytesIO()
            im.save(bp, 'JPEG', quality=q, subsampling=2, progressive=True, optimize=True)
            scans = parse_surviving_scans(bp.getvalue())
            ah0_scans = [s for s in scans if len(s['comps']) == 1 and s['ah'] == 0 and s['ss'] >= 1 and len(s['scan_bytes']) >= 8192]
            ah1_scans = [s for s in scans if len(s['comps']) == 1 and s['ah'] > 0 and s['al'] == 0 and len(s['scan_bytes']) >= 8192]
            if ah0_scans:
                X_list.append(extract_phase3_bitstream_features(ah0_scans[-1]['scan_bytes'][-tail_bytes:]))
                y_list.append(2)
                grp_list.append(img_id)
            if ah1_scans:
                X_list.append(extract_phase3_bitstream_features(ah1_scans[-1]['scan_bytes'][-tail_bytes:]))
                y_list.append(3)
                grp_list.append(img_id)

            # 4: RANDOM_NOISE
            rnd = rng_noise.integers(0, 256, tail_bytes, dtype=np.uint8).tobytes()
            X_list.append(extract_phase3_bitstream_features(rnd))
            y_list.append(4)
            grp_list.append(img_id)

    X = np.asarray(X_list, dtype=np.float64)
    y = np.asarray(y_list, dtype=np.int32)
    grp = np.asarray(grp_list, dtype=np.int32)

    # Leave-one-image-group-out CV using pure-NumPy regularized Linear Discriminant Analysis (LDA)
    n_cls = len(classes)
    conf = np.zeros((n_cls, n_cls), dtype=np.int32)
    # Also track binary BASELINE_OPT (1) vs PROG_AH1_REFINE (3) held-out log-odds scores for exact ROC-AUC
    bin_scores, bin_labels = [], []

    for held in range(n_images):
        tr = (grp != held)
        te = (grp == held)
        X_tr, y_tr = X[tr], y[tr]
        X_te, y_te = X[te], y[te]
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0) + 1e-8
        Z_tr = (X_tr - mu) / sd
        Z_te = (X_te - mu) / sd

        # Pooled regularized covariance for multi-class LDA
        means = np.zeros((n_cls, X.shape[1]), dtype=np.float64)
        cov = np.zeros((X.shape[1], X.shape[1]), dtype=np.float64)
        for c in range(n_cls):
            Zc = Z_tr[y_tr == c]
            means[c] = Zc.mean(axis=0)
            diff = Zc - means[c]
            cov += diff.T @ diff
        cov = cov / max(len(Z_tr) - n_cls, 1) + 0.15 * np.eye(X.shape[1])
        inv_cov = np.linalg.inv(cov)

        # Predict held-out samples
        scores = np.zeros((len(Z_te), n_cls), dtype=np.float64)
        for c in range(n_cls):
            w_c = inv_cov @ means[c]
            b_c = -0.5 * float(means[c] @ w_c)
            scores[:, c] = Z_te @ w_c + b_c
        preds = np.argmax(scores, axis=1)
        for yt, yp in zip(y_te, preds):
            conf[yt, yp] += 1

        # Binary Fisher LDA strictly between BASELINE_OPT (1) and PROG_AH1_REFINE (3)
        m_tr = (y_tr == 1) | (y_tr == 3)
        m_te = (y_te == 1) | (y_te == 3)
        if np.any(m_te):
            Z1 = Z_tr[y_tr == 1]
            Z3 = Z_tr[y_tr == 3]
            m1, m3 = Z1.mean(axis=0), Z3.mean(axis=0)
            Sw = (np.cov(Z1.T) + np.cov(Z3.T)) * 0.5 + 0.15 * np.eye(X.shape[1])
            w_bin = np.linalg.solve(Sw, m3 - m1)
            mid_b = 0.5 * float((m1 + m3) @ w_bin)
            for sc_v, yt in zip(Z_te[m_te] @ w_bin - mid_b, y_te[m_te]):
                bin_scores.append(float(sc_v))
                bin_labels.append(1 if yt == 3 else 0)

    # Exact ROC-AUC for BASELINE_OPT vs PROG_AH1_REFINE
    bs = np.asarray(bin_scores)
    bl = np.asarray(bin_labels)
    pos_s = bs[bl == 1]
    neg_s = bs[bl == 0]
    auc = float(np.mean(pos_s[:, None] > neg_s[None, :]) + 0.5 * np.mean(pos_s[:, None] == neg_s[None, :]))
    bin_acc = float(np.mean((bs > 0) == (bl == 1)))

    # Per-feature Fisher Discriminant Ratio (FDR) strictly between BASELINE_OPT (1) vs PROG_AH1_REFINE (3)
    X1, X3 = X[y == 1], X[y == 3]
    fdr = {}
    for fi, fname in enumerate(FEATURE_NAMES):
        m1, m3 = float(X1[:, fi].mean()), float(X3[:, fi].mean())
        v1, v3 = float(X1[:, fi].var()), float(X3[:, fi].var())
        fdr[fname] = dict(
            fdr=round(((m3 - m1) ** 2) / (v1 + v3 + 1e-12), 3),
            opt_mean=round(m1, 4),
            ref_mean=round(m3, 4),
        )
    top_fdr = sorted(fdr.items(), key=lambda kv: kv[1]['fdr'], reverse=True)

    return dict(
        classes=classes,
        n_samples=int(len(y)),
        confusion_matrix=conf.tolist(),
        overall_acc=round(float(np.trace(conf)) / max(int(conf.sum()), 1), 4),
        opt_vs_refine_binary_acc=round(bin_acc, 4),
        opt_vs_refine_roc_auc=round(auc, 4),
        top_discriminative_features=top_fdr[:8],
        model=dict(
            mu=X.mean(axis=0),
            sd=X.std(axis=0) + 1e-8,
            X=X,
            y=y,
        ),
    )


def fit_and_predict_suffix_class(raw_scan_stuffed_list, n_train_images=12):
    """Fit the 5-class regularized LDA on matched synthetic cohorts and score unseen JPEG suffixes.

    Returns diagnostic class probabilities (NOT conclusive proof of headers) and key physical
    discriminators (`bit_ac_lag2`, `bit1_mean`, `byte_00_rate`, `p_run0_ge4`, `ff00_per_kb`, `markers_per_kb`).
    """
    res = run_matched_cohort_identifiability(n_images=n_train_images, qualities=(72, 82, 90), tail_bytes=32768)
    classes = res['classes']
    X_tr = res['model']['X']
    y_tr = res['model']['y']
    mu = res['model']['mu']
    sd = res['model']['sd']
    Z_tr = (X_tr - mu) / sd
    n_cls = len(classes)
    means = np.zeros((n_cls, X_tr.shape[1]), dtype=np.float64)
    cov = np.zeros((X_tr.shape[1], X_tr.shape[1]), dtype=np.float64)
    for c in range(n_cls):
        Zc = Z_tr[y_tr == c]
        means[c] = Zc.mean(axis=0)
        diff = Zc - means[c]
        cov += diff.T @ diff
    cov = cov / max(len(Z_tr) - n_cls, 1) + 0.15 * np.eye(X_tr.shape[1])
    inv_cov = np.linalg.inv(cov)

    preds = []
    for raw_scan in raw_scan_stuffed_list:
        fv = extract_phase3_bitstream_features(raw_scan)
        z = (fv - mu) / sd
        logits = np.array([
            float(z @ (inv_cov @ means[c]) - 0.5 * (means[c] @ (inv_cov @ means[c])))
            for c in range(n_cls)
        ])
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        best_i = int(np.argmax(probs))
        fmap = {FEATURE_NAMES[i]: round(float(fv[i]), 4) for i in range(len(FEATURE_NAMES))}
        preds.append(dict(
            predicted_class=classes[best_i],
            probabilities={classes[c]: round(float(probs[c]), 4) for c in range(n_cls)},
            key_observables={
                k: fmap[k] for k in ('ff00_per_kb', 'markers_per_kb', 'bit1_mean', 'bit_ac_lag2', 'byte_00_rate', 'p_run0_ge4', 'p_run1_ge4')
            },
        ))
    return preds, dict(
        cv_overall_acc=res['overall_acc'],
        cv_opt_vs_refine_auc=res['opt_vs_refine_roc_auc'],
        cv_opt_vs_refine_acc=res['opt_vs_refine_binary_acc'],
    )
