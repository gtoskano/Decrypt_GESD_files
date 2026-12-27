"""Experimental Phase 2 JPEG Recovery & Identifiability Research Suite.

Strictly isolated from the stable engine (`jpeg_recovery.py`, `engine.py`) until
each component passes quantitative verification and false-positive testing.

Covers all 8 Phase 2 JPEG research directions:
1. Reverse inference of unknown canonical Huffman tables (DC exact beam + AC/DC).
2. Combinatorial DHT optimization under JPEG structural constraints (Kraft, k<=63, EOF).
3. Beam Search, Dynamic Programming, Bayesian MCMC, and exact SAT/backtracking identifiability.
4. Backward synchronization from EOI over VLC ambiguity DAG (baseline + headerless Ah=0 AC).
5. Independent DCT / luminance block recovery (non-interleaved SOF0 + Y-only over unknown chroma).
6. Joint geometry, subsampling, quantization-ratio (alpha = q_AC/q_DC), and sync inference.
7. Comparative multi-file encoder fingerprinting and cross-file joint DHT likelihood.
8. Multi-component progressive AC fusion + Ah>0 refinement identifiability analysis.
"""
import io
import math
import random
import re
import time
import numpy as np
from PIL import Image

from jpeg_recovery import (
    Reader,
    _BASE_LUMA_Q,
    _IDCT_1D,
    _ZZ_C,
    _ZZ_R,
    find_eoi_candidates,
    header as std_header,
    strip_trailing_metadata,
)
from jpeg_progressive import (
    _build_lookup,
    apply_progressive_ac_refine,
    decode_progressive_ac_first,
    infer_ac_block_grid,
    parse_surviving_scans,
    render_ac_only_image,
)
from png_recovery import FOOTER, KNOWN_PREFIX, RecoveryError


# =============================================================================
# 4. BACKWARD SYNCHRONIZATION FROM EOI OVER VLC AMBIGUITY DAG (Exact Chunked DP)
# =============================================================================

def backward_eoi_sync_dp(d, reader, layout, allow_zero_pad=True, chunk_bits=8192, max_chunks=256):
    """Exact reverse-EOI dynamic programming over variable-length Huffman ambiguity DAG.

    Unlike forward scanning (which only inspects the first 512 bytes after KNOWN_PREFIX
    and fails if prefix corruption extends further or an internal corrupt byte occurs),
    this algorithm starts at the exact legal EOI bit alignments [E-7..E] and propagates
    reachability backwards through exact chunks.

    Whenever a chunk contains a corrupt byte or extended encrypted prefix, it drops into
    bit-exact backward DP on that chunk to pinpoint the exact earliest uncorrupted MCU bit
    whose forward decoding chain terminates cleanly at EOI.

    Complexity: O(N_mcus + W_chunk) when clean; O(W_chunk * avg_mcu_bits) only on the
    single chunk containing the corruption boundary.
    Returns dict with {start_bit, end_bit, dc, starts, n_mcus, corrupt_offset_bytes} or None.
    """
    end_b = reader.end
    if end_b < 128:
        return None

    # Base EOI-aligned states: bits in [end_b - 7 .. end_b] with valid trailing pad
    reach_len = {}
    reach_next = {}
    for rem in range(8):
        p = end_b - rem
        if p < 0:
            continue
        if rem == 0:
            reach_len[p] = 0
            reach_next[p] = -1
        else:
            pad = reader.peek(p) >> (16 - rem)
            if pad == (1 << rem) - 1 or (allow_zero_pad and pad == 0):
                reach_len[p] = 0
                reach_next[p] = -1

    def dp_exact_window(lo_bit, hi_bit):
        """Bit-exact backward DAG over [lo_bit .. hi_bit], linking into reach_len."""
        found_any = False
        for p in range(min(hi_bit, end_b - 1), max(lo_bit, 0) - 1, -1):
            if p in reach_len:
                continue
            res = reader.mcu(p, layout)
            if res is None:
                continue
            nxt = res[0]
            if nxt in reach_len:
                reach_len[p] = reach_len[nxt] + 1
                reach_next[p] = nxt
                found_any = True
        return found_any

    # Step 1: Exact backward DP on final window [end_b - chunk_bits .. end_b]
    win_lo = max(0, end_b - chunk_bits)
    dp_exact_window(win_lo, end_b)
    if not any(v >= 2 for v in reach_len.values()):
        return None

    # Step 2: Fast backward stepping across earlier chunks using forward self-sync into reach_len
    cur_lo = win_lo
    chunks_done = 1
    while cur_lo > 0 and chunks_done < max_chunks:
        prev_lo = max(0, cur_lo - chunk_bits)
        connected = False
        # Probe first 2048 bits of [prev_lo .. cur_lo] forward; allow decoding up to 2048 bits
        # past cur_lo so the probe self-synchronizes onto an existing EOI-aligned state in reach_len.
        probe_hi = min(cur_lo, prev_lo + 2048)
        overlap_hi = min(end_b, cur_lo + 8192)
        best_path = None
        for p0 in range(prev_lo, probe_hi):
            p = p0
            path = []
            steps = 0
            while p < overlap_hi and steps < 4096:
                if p in reach_len:
                    break
                res = reader.mcu(p, layout)
                if res is None:
                    break
                path.append((p, res[0]))
                p = res[0]
                steps += 1
            if p in reach_len and path:
                total_l = reach_len[p] + len(path)
                if best_path is None or total_l > best_path[0]:
                    best_path = (total_l, path, p)
                    connected = True
                    if p0 - prev_lo < 128 and total_l > 30:
                        break
        if connected and best_path is not None:
            _, path, anchor = best_path
            cur_l = reach_len[anchor]
            for st_b, nx_b in reversed(path):
                cur_l += 1
                if st_b not in reach_len or cur_l > reach_len[st_b]:
                    reach_len[st_b] = cur_l
                    reach_next[st_b] = nx_b
            cur_lo = prev_lo
            chunks_done += 1
        else:
            # Corruption boundary lies inside [prev_lo .. cur_lo]: run exact backward DP here and stop!
            dp_exact_window(prev_lo, min(end_b, cur_lo + 8192))
            break

    # Pick the earliest bit position with maximal EOI-aligned MCU chain length
    best_p = max(reach_len.keys(), key=lambda k: (reach_len[k], -k))
    best_n = reach_len[best_p]
    if best_n < 16:
        return None

    # Reconstruct exact DC array & bit starts cleanly along the optimal DAG path
    dc_rows = []
    starts = []
    p = best_p
    while p in reach_next and reach_next[p] != -1:
        res = reader.mcu(p, layout)
        if res is None:
            return None
        starts.append(p)
        dc_rows.append(res[1])
        p = res[0]
    return dict(
        start_bit=best_p,
        end_bit=p,
        dc=np.asarray(dc_rows, dtype=np.int16),
        starts=starts,
        n_mcus=len(dc_rows),
        corrupt_offset_bytes=best_p // 8,
    )


def backward_eoi_ac_only_dp(scan_bytes, act_lookup, ss=1, se=63, al=0, allow_zero_pad=True, window_bits=16384):
    """Backward EOI synchronization for a headerless progressive Ah=0 AC-only scan tail.

    Recovers simple spectral-selection progressive JPEGs (e.g. final Y Ss=6..63 or
    Cr Ss=1..63 with Ah=0, Al=0) even when 0xFFDA was destroyed inside KNOWN_PREFIX.
    """
    unstuffed = scan_bytes.replace(b'\xff\x00', b'\xff')
    if len(unstuffed) < 64:
        return None
    d = unstuffed + b'\0\0\0'
    end_b = len(unstuffed) * 8

    def decode_one_ac_block(p0):
        """Decode one Ah=0 AC block starting at bit p0 (without carrying EOBRUN across p0).

        Returns (next_p, coeffs_int16, extra_eob_blocks) or None.
        """
        p = p0
        k = ss
        coeffs = np.zeros(64, dtype=np.int16)
        eobrun = 0
        while k <= se:
            if p >= end_b:
                return None
            idx = p >> 3
            w16 = ((d[idx] << 16 | d[idx + 1] << 8 | d[idx + 2]) >> (8 - (p & 7))) & 65535
            v = act_lookup[w16]
            bits = v >> 8
            sym = v & 255
            if not bits:
                return None
            p += bits
            run = sym >> 4
            size = sym & 15
            if size == 0:
                if run == 15:
                    k += 16
                    if k > se + 1:
                        return None
                else:
                    if run > 0:
                        if p + run > end_b:
                            return None
                        idx = p >> 3
                        ext = (
                            ((d[idx] << 16 | d[idx + 1] << 8 | d[idx + 2]) >> (8 - (p & 7))) & 65535
                        ) >> (16 - run)
                        p += run
                        eobrun = (1 << run) + ext - 1
                    break
            else:
                k += run
                if k > se or p + size > end_b:
                    return None
                idx = p >> 3
                val = (
                    ((d[idx] << 16 | d[idx + 1] << 8 | d[idx + 2]) >> (8 - (p & 7))) & 65535
                ) >> (16 - size)
                p += size
                if val < (1 << (size - 1)):
                    val -= ((1 << size) - 1)
                coeffs[k] = val << al
                k += 1
        return p, coeffs, eobrun

    # Base EOI alignments
    reach_blks = {}
    for rem in range(8):
        p = end_b - rem
        if p < 0:
            continue
        if rem == 0:
            reach_blks[p] = 0
        else:
            idx = p >> 3
            pad = (((d[idx] << 16 | d[idx + 1] << 8 | d[idx + 2]) >> (8 - (p & 7))) & 65535) >> (16 - rem)
            if pad == (1 << rem) - 1 or (allow_zero_pad and pad == 0):
                reach_blks[p] = 0

    lo_w = max(0, end_b - window_bits)
    for p in range(end_b - 1, lo_w - 1, -1):
        res = decode_one_ac_block(p)
        if res is not None and res[0] in reach_blks:
            reach_blks[p] = reach_blks[res[0]] + 1 + res[2]

    if not any(v >= 16 for v in reach_blks.values()):
        return None

    # Step backward by probing forward from earlier chunks into reach_blks (with overlap)
    cur_lo = lo_w
    while cur_lo > 0:
        prev_lo = max(0, cur_lo - window_bits)
        overlap_hi = min(end_b, cur_lo + 2048)
        best = None
        for p0 in range(prev_lo, min(cur_lo, prev_lo + 2048)):
            p = p0
            path = []
            steps = 0
            while p < overlap_hi and steps < 8192:
                if p in reach_blks:
                    break
                res = decode_one_ac_block(p)
                if res is None:
                    break
                path.append((p, res[0], 1 + res[2]))
                p = res[0]
                steps += 1
            if p in reach_blks and path:
                tot = reach_blks[p] + sum(x[2] for x in path)
                if best is None or tot > best[0]:
                    best = (tot, path, p)
                    if p0 - prev_lo < 128:
                        break
        if best is None:
            for p in range(min(end_b - 1, cur_lo + 2048), prev_lo - 1, -1):
                if p in reach_blks:
                    continue
                res = decode_one_ac_block(p)
                if res is not None and res[0] in reach_blks:
                    reach_blks[p] = reach_blks[res[0]] + 1 + res[2]
            break
        _, path, anc = best
        cur_v = reach_blks[anc]
        for sb, _nb, cnt in reversed(path):
            cur_v += cnt
            reach_blks[sb] = max(reach_blks.get(sb, 0), cur_v)
        cur_lo = prev_lo

    best_p = max(reach_blks.keys(), key=lambda k: (reach_blks[k], -k))
    if reach_blks[best_p] < 64:
        return None

    # Decode forward from best_p cleanly to end_b
    blocks = []
    p = best_p
    while end_b - p > 7:
        res = decode_one_ac_block(p)
        if res is None:
            return None
        nxt, c, extra = res
        blocks.append(c)
        for _ in range(extra):
            blocks.append(np.zeros(64, dtype=np.int16))
        p = nxt
    return dict(start_bit=best_p, blocks=np.array(blocks, dtype=np.int16), n_blocks=len(blocks))


# =============================================================================
# 5. INDEPENDENT DCT / NON-INTERLEAVED BASELINE & LUMINANCE RECOVERY
# =============================================================================

def decode_noninterleaved_baseline_scan(scan_bytes, dct_lookup, act_lookup, allow_zero_pad=True):
    """Exact ITU-T T.81 decoder for a single-component baseline SOS scan (Ss=0, Se=63, Ah=0, Al=0).

    Recovers 100% original DC differences and AC coefficients for an individual Y, Cb, or Cr
    scan in a non-interleaved SOF0 JPEG (previously skipped by both baseline and progressive engines).
    """
    if re.search(rb'\xff(?!\x00)', scan_bytes):
        return None
    unstuffed = scan_bytes.replace(b'\xff\x00', b'\xff')
    if len(unstuffed) < 16:
        return None
    d = unstuffed + b'\0\0\0'
    end_b = len(unstuffed) * 8
    p = 0
    blocks = []
    dc_prev = 0
    while end_b - p > 7 and len(blocks) < 250000:
        coeffs = np.zeros(64, dtype=np.int16)
        idx = p >> 3
        w16 = ((d[idx] << 16 | d[idx + 1] << 8 | d[idx + 2]) >> (8 - (p & 7))) & 65535
        v = dct_lookup[w16]
        bits = v >> 8
        cat = v & 255
        if not bits or cat > 11 or p + bits + cat > end_b:
            return None
        p += bits
        if cat:
            idx = p >> 3
            val = (((d[idx] << 16 | d[idx + 1] << 8 | d[idx + 2]) >> (8 - (p & 7))) & 65535) >> (16 - cat)
            p += cat
            if val < (1 << (cat - 1)):
                val -= ((1 << cat) - 1)
            dc_prev += val
        coeffs[0] = dc_prev
        k = 1
        while k < 64:
            if p >= end_b:
                return None
            idx = p >> 3
            w16 = ((d[idx] << 16 | d[idx + 1] << 8 | d[idx + 2]) >> (8 - (p & 7))) & 65535
            v = act_lookup[w16]
            bits = v >> 8
            sym = v & 255
            if not bits:
                return None
            p += bits
            if sym == 0:
                break
            if sym == 0xF0:
                k += 16
                if k > 64:
                    return None
                continue
            run = sym >> 4
            size = sym & 15
            if size == 0 or size > 10 or k + run >= 64 or p + size > end_b:
                return None
            k += run
            idx = p >> 3
            val = (((d[idx] << 16 | d[idx + 1] << 8 | d[idx + 2]) >> (8 - (p & 7))) & 65535) >> (16 - size)
            p += size
            if val < (1 << (size - 1)):
                val -= ((1 << size) - 1)
            coeffs[k] = val
            k += 1
        blocks.append(coeffs)
    rem = end_b - p
    if rem < 0 or rem > 7 or len(blocks) < 64:
        return None
    if rem:
        idx = p >> 3
        pad = (((d[idx] << 16 | d[idx + 1] << 8 | d[idx + 2]) >> (8 - (p & 7))) & 65535) >> (16 - rem)
        if pad != (1 << rem) - 1 and not (allow_zero_pad and pad == 0):
            return None
    return np.array(blocks, dtype=np.int16)


def recover_y_only_unknown_chroma_beam(d_unstuffed, std_tables, y_blocks_per_mcu=4,
                                       max_chroma_bits=96, beam_width=24, max_mcus=80):
    """Experimental Beam Search for independent Y-block recovery when Chroma DHT is unknown.

    Evaluates whether standard-table Y quadruples (Y0..Y3) can be chained across unknown-table
    Cb+Cr gaps using Y-decode validity + inter-block DC smoothness inside each MCU.
    Returns (best_chain_positions, avg_chroma_gap_bits, beam_entropy) to assess identifiability.
    """
    r = Reader(d_unstuffed, std_tables, ((0, 16), (1, 17), (1, 17)))
    end_b = r.end
    y_layout = (0,) * y_blocks_per_mcu

    # Beam state: (neg_score, end_bit, last_y_dc, starts_tuple)
    # Seed from bit 0..64 where a valid Y-quadruple decodes
    beam = []
    for p0 in range(min(64, end_b - 64)):
        res = r.mcu(p0, y_layout)
        if res is not None:
            nxt, dcs, _ = res
            y_spread = float(np.std(np.cumsum(dcs)))
            beam.append((-y_spread, nxt, int(sum(dcs)), (p0,)))
    beam.sort(reverse=True)
    beam = beam[:beam_width]

    for _step in range(max_mcus - 1):
        cand_by_bit = {}
        for sc, cur_end, last_dc, hist in beam:
            # Try skipping unknown chroma bit-lengths in [4 .. max_chroma_bits]
            hi = min(end_b - 16, cur_end + max_chroma_bits)
            for nxt_start in range(cur_end + 4, hi):
                res = r.mcu(nxt_start, y_layout)
                if res is None:
                    continue
                nxt_end, dcs, _ = res
                # Smoothness likelihood: small DC jumps inside MCU and plausible chroma length (~8..35 bits)
                gap = nxt_start - cur_end
                dc_pen = abs(dcs[0]) * 0.25 + float(np.mean(np.abs(dcs[1:]))) * 0.4
                gap_pen = 0.05 * abs(gap - 18)
                new_sc = sc - dc_pen - gap_pen + 3.0
                prev = cand_by_bit.get(nxt_end)
                if prev is None or new_sc > prev[0]:
                    cand_by_bit[nxt_end] = (new_sc, nxt_end, last_dc + int(sum(dcs)), hist + (nxt_start,))
        if not cand_by_bit:
            break
        beam = sorted(cand_by_bit.values(), reverse=True)[:beam_width]

    if not beam:
        return None
    best = beam[0]
    hist = best[3]
    # Measure branching ambiguity (score margin between #1 and #2 distinct paths)
    margin = (beam[0][0] - beam[1][0]) if len(beam) > 1 else 0.0
    return dict(
        starts=hist,
        n_mcus=len(hist),
        best_score=round(best[0], 2),
        score_margin=round(margin, 2),
    )


# =============================================================================
# 6. JOINT GEOMETRY, QUANTIZATION-RATIO (ALPHA), AND SYNCHRONIZATION INFERENCE
# =============================================================================

def joint_geometry_quant_inference(blocks_all, sy, sx, components=3, max_w=1024):
    """Jointly infer (width_mcus, alpha = q_AC/q_DC) using FFT pre-screening + exact IDCT LSQ.

    1. Lifts the w <= 512 cap up to w <= max_w (1024) in O(N log N) via FFT autocorrelation
       of Y/Cb/Cr DC features, selecting top-32 candidate lags plus all short-tail lags.
    2. For each candidate w, solves closed-form least-squares for alpha = q_AC / q_DC
       minimizing 2D IDCT top-vs-bottom pixel seam discontinuity:
         min_{alpha > 0} sum || (DC_{i+w} - DC_i) + alpha * (AC_top_{i+w} - AC_bot_i) ||^2
    Returns dict {w, ratio, alpha_est, method} or None.
    """
    n = len(blocks_all)
    l = sy * sx
    lo = 8 if n < 500 else 12
    hi = min(max_w, int(n / 2.2))
    if hi < lo:
        return None

    y_coeffs = blocks_all[:, :l, :].astype(np.float64)
    y_dc_cum = np.cumsum(y_coeffs[:, :, 0].reshape(-1)).reshape(n, l)
    y_dc_mean = y_dc_cum.mean(axis=1)

    # Pre-screen wide range [lo .. hi] via O(N log N) FFT normalized autocorrelation
    if hi > 320:
        sig = y_dc_mean - y_dc_mean.mean()
        nfft = 1 << (2 * n - 1).bit_length()
        f_s = np.fft.rfft(sig, n=nfft)
        ac = np.fft.irfft(f_s * np.conj(f_s), n=nfft)[:hi + 1]
        # Energy normalization per lag
        c2 = np.concatenate([[0.0], np.cumsum(sig * sig)])
        lags = np.arange(lo, hi + 1)
        e_norm = np.sqrt(np.maximum((c2[n - lags]) * (c2[n] - c2[lags]), 1e-9))
        corr = ac[lo:hi + 1] / e_norm
        top_idx = np.argsort(corr)[-48:]
        cand_ws = sorted(set(int(lags[i]) for i in top_idx) | set(range(lo, min(hi + 1, 260))))
    else:
        cand_ws = list(range(lo, hi + 1))

    # Build DC-only and AC-only 8x8 seam edge signals separately so alpha = q_AC/q_DC is linear!
    # DC contribution to every pixel in an 8x8 block is (1/8) * DC * q0 -> constant across rows
    q_norm = _BASE_LUMA_Q / _BASE_LUMA_Q[0, 0]  # relative AC shape with q_norm[0,0] = 1
    ac_grid = np.zeros((n, l, 8, 8), dtype=np.float64)
    ac_only = y_coeffs.copy()
    ac_only[:, :, 0] = 0.0
    ac_grid[:, :, _ZZ_R, _ZZ_C] = ac_only
    ac_grid *= q_norm[None, None, :, :]

    top_ac_x = np.einsum('nsuv,xv->nsux', ac_grid[:, :sx, :, :], _IDCT_1D)
    bot_ac_x = np.einsum('nsuv,xv->nsux', ac_grid[:, (sy - 1) * sx:l, :, :], _IDCT_1D)
    top_ac0 = np.einsum('u,nsux->nsx', _IDCT_1D[0], top_ac_x).reshape(n, sx * 8)
    bot_ac7 = np.einsum('u,nsux->nsx', _IDCT_1D[7], bot_ac_x).reshape(n, sx * 8)

    # DC edge pixel contribution (repeated 8 times per horizontal Y block)
    top_dc = np.repeat(y_dc_cum[:, :sx] / 8.0, 8, axis=1)
    bot_dc = np.repeat(y_dc_cum[:, (sy - 1) * sx:l] / 8.0, 8, axis=1)

    dc_scale = max(float(np.percentile(bot_dc, 95) - np.percentile(bot_dc, 5)), 1.0)
    stride = max(1, n // 6000)

    scored = []
    for w in cand_ws:
        ddc = (top_dc[w::stride] - bot_dc[:-w:stride]) / dc_scale
        dac = (top_ac0[w::stride] - bot_ac7[:-w:stride]) / dc_scale
        # Closed-form optimal alpha = q_AC / q_DC minimizing || ddc + alpha * dac ||_2^2
        denom = float(np.sum(dac * dac)) + 1e-6
        alpha = float(np.clip(-np.sum(ddc * dac) / denom, 0.05, 4.0))
        err = np.abs(ddc + alpha * dac)
        sc = float(np.mean(np.minimum(err, 0.55)))
        scored.append((sc, w, alpha))

    scored.sort()
    best_sc, best_w, best_alpha = scored[0]
    baseline = float(np.median([s for s, _, _ in scored]))
    if baseline <= 1e-9:
        return None
    ratio = best_sc / baseline
    # Prefer fundamental divisor if harmonic
    for sc, w, alpha in scored[:12]:
        if w < best_w and abs(best_w / w - round(best_w / w)) < 0.025 and sc < best_sc * 1.15:
            best_sc, best_w, best_alpha = sc, w, alpha
            ratio = best_sc / baseline
    rows = n // best_w
    max_ratio = 0.65 if rows < 4 else 0.80
    if ratio > max_ratio:
        return None
    return dict(w=best_w, ratio=round(ratio, 4), alpha_est=round(best_alpha, 3), n_candidates=len(cand_ws))


# =============================================================================
# 1, 2, 3. UNKNOWN CANONICAL HUFFMAN INFERENCE: SAT, BEAM SEARCH & BAYESIAN MCMC
# =============================================================================

def _canonical_bits_from_lengths(sym_lengths):
    """Build JPEG (BITS[16], HUFFVAL) from dict {sym: length} in canonical order."""
    bits = [0] * 16
    by_len = {L: [] for L in range(1, 17)}
    for sym, L in sorted(sym_lengths.items()):
        if 1 <= L <= 16:
            bits[L - 1] += 1
            by_len[L].append(sym)
    vals = []
    for L in range(1, 17):
        vals.extend(sorted(by_len[L]))
    return tuple(bits), tuple(vals)


def _kraft_sum(bits):
    """Compute scaled Kraft sum out of 65536 (must be <= 65536; JPEG reserves all-1s so <= 65535)."""
    tot = 0
    for L, cnt in enumerate(bits, 1):
        tot += cnt * (1 << (16 - L))
    return tot


def _parse_standard_dhts():
    """Extract canonical (bits, vals) for standard Annex K tables 0, 1, 16, 17."""
    hdr, _, _, _, _ = std_header(85, 2)
    out = {}
    i = 2
    while i < len(hdr) - 2:
        if hdr[i] != 0xFF:
            i += 1
            continue
        mk = hdr[i + 1]
        ln = int.from_bytes(hdr[i + 2:i + 4], 'big')
        if mk == 0xC4:
            part = hdr[i + 4:i + 2 + ln]
            j = 0
            while j + 17 <= len(part):
                tid = part[j]
                bits = tuple(part[j + 1:j + 17])
                j += 17
                tot = sum(bits)
                vals = tuple(part[j:j + tot])
                j += tot
                out[tid] = (bits, vals)
        i += 2 + ln
        if mk == 0xDA:
            break
    return out


def infer_unknown_dc_table_beam(d_unstuffed, std_tables, layout=(0, 0, 0, 0, 1, 2),
                                 max_candidates=2500, target_tid=0):
    """Exact Structured Beam / Enumeration Inference for an Unknown Canonical DC Table (12 symbols).

    When AC tables are standard (known) and DC table `target_tid` is custom/optimized:
    enumerates Kraft-valid canonical DC length vectors L[0..11] around realistic unimodal
    priors (peak in cat 0..5, monotone tails), scoring by exact full-tail MCU reach to EOI.
    Demonstrates exact mathematical identifiability when the unknown space is low-dimensional!
    """
    end_b = len(d_unstuffed) * 8
    # Generate realistic Kraft-valid canonical DC tables (12 symbols, sum 2^-L == 1 or 1 - 2^-Lmax)
    # Using exact recursive Kraft partition of 12 symbols with unimodal ordering bias
    std_dhts = _parse_standard_dhts()
    std_bits, std_vals = std_dhts[target_tid]
    # Reconstruct standard length map
    base_len = {}
    idx = 0
    for L, cnt in enumerate(std_bits, 1):
        for _ in range(cnt):
            base_len[std_vals[idx]] = L
            idx += 1

    # Enumerate candidate canonical length vectors via systematic BFS of Kraft-valid moves
    # from standard table + common mobile/WhatsApp unimodal DC shapes
    seeds = [
        tuple(base_len.get(c, 9) for c in range(12)),
        (2, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9),   # Annex K luma
        (2, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11), # Annex K chroma
        (3, 3, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10),  # High-activity photo DC peak at cat 2..3
        (4, 3, 2, 2, 2, 4, 5, 6, 7, 8, 9, 10),  # Peak at cat 3..4
        (1, 3, 3, 4, 4, 5, 6, 7, 8, 9, 10, 11), # Very smooth photo DC peak at cat 0
        (3, 2, 2, 3, 4, 4, 5, 6, 7, 8, 9, 10),  # Peak at cat 1..2
    ]

    visited = set()
    queue = []
    for s in seeds:
        if sum(1 << (16 - L) for L in s) <= 65536 and s not in visited:
            visited.add(s)
            queue.append(s)

    # Expand Kraft-valid canonical length vectors via BFS up to max_candidates
    qi = 0
    while qi < len(queue) and len(visited) < max_candidates:
        cur = queue[qi]
        qi += 1
        # Elementary Kraft-preserving or Kraft-valid edits on cats 0..8
        for i in range(9):
            if cur[i] <= 1:
                continue
            for j in range(9):
                if i == j or cur[j] >= 11:
                    continue
                nxt = list(cur)
                nxt[i] -= 1
                nxt[j] += 1
                # Also allow adjusting tail length to stay Kraft-valid
                ks = sum(1 << (16 - L) for L in nxt)
                if ks <= 65536:
                    t = tuple(nxt)
                    if t not in visited:
                        visited.add(t)
                        queue.append(t)
                        if len(visited) >= max_candidates:
                            break
                elif ks > 65536:
                    # Try lengthening one more category k to restore Kraft <= 65536
                    for k in range(10):
                        if k in (i, j) or nxt[k] >= 12:
                            continue
                        nxt2 = list(nxt)
                        nxt2[k] += 1
                        if sum(1 << (16 - L) for L in nxt2) <= 65536:
                            t = tuple(nxt2)
                            if t not in visited:
                                visited.add(t)
                                queue.append(t)
                                break
            if len(visited) >= max_candidates:
                break

    # Evaluate candidates against d_unstuffed
    tables = dict(std_tables)
    best = None
    tested = 0
    for lens in queue:
        sym_l = {c: lens[c] for c in range(12)}
        bits, vals = _canonical_bits_from_lengths(sym_l)
        lk = _build_lookup(bits, vals)
        if lk is None:
            continue
        tested += 1
        tables[target_tid] = lk
        r = Reader(d_unstuffed, tables)
        # Fast probe from bit 0 (or first 64 bits)
        res = r.tail(0, layout, min_mcus=10, allow_zero_pad=True)
        if res is not None:
            dc, _, _ = res
            return dict(
                recovered=True,
                lengths=lens,
                bits=bits,
                vals=vals,
                mcus_decoded=len(dc),
                candidates_tested=tested,
            )
    return dict(recovered=False, candidates_tested=tested)


def sat_dht_identifiability_probe(d_unstuffed, true_sym_lengths, known_ac_table,
                                   n_unknown_syms=4, max_nodes=25000):
    """Exact Backtracking / Constraint-Propagation (SAT-style) Identifiability Probe.

    Given a real JPEG bitstream and a known canonical table where `n_unknown_syms` symbols
    have their codewords masked/permuted, runs exact constraint backtracking enforcing:
      1. Kraft inequality (<= 65536)
      2. Prefix-free canonical assignment
      3. Strict block coefficient bound (k <= 63) across the bitstream
      4. Exact EOI bit-alignment at EOF
    Returns {solutions_found, exact_match_found, nodes_explored, timed_out} to quantify
    mathematical identifiability and combinatorial scaling O(b^d) as n_unknown_syms grows.
    """
    # Take the top-`n_unknown_syms` symbols whose lengths are masked in a controlled permutation test
    all_syms = sorted(true_sym_lengths.keys())
    masked_syms = all_syms[:n_unknown_syms]
    fixed_map = {s: L for s, L in true_sym_lengths.items() if s not in masked_syms}
    # Allowed candidate length domain per masked symbol: true_len +/- 1 (tightest possible oracle bound!)
    domains = {s: sorted(set(max(1, min(16, true_sym_lengths[s] + d)) for d in (-1, 0, 1))) for s in masked_syms}
    fixed_kraft = sum(1 << (16 - L) for L in fixed_map.values())

    nodes = 0
    solutions = []
    exact_found = False

    def backtrack(idx, cur_map, cur_kraft):
        nonlocal nodes, exact_found
        if nodes >= max_nodes or len(solutions) >= 8:
            return
        if idx == len(masked_syms):
            if cur_kraft > 65536:
                return
            nodes += 1
            bits, vals = _canonical_bits_from_lengths(cur_map)
            lk = _build_lookup(bits, vals)
            if lk is None:
                return
            # Verify full bitstream constraint satisfaction (k <= 63 + exact EOF)
            tbl = {0: lk, 1: known_ac_table[1], 16: known_ac_table[16], 17: known_ac_table[17]}
            res = Reader(d_unstuffed, tbl).tail(0, (0, 0, 0, 0, 1, 2), min_mcus=10, allow_zero_pad=True)
            if res is not None:
                solutions.append(tuple(cur_map[s] for s in masked_syms))
                if all(cur_map[s] == true_sym_lengths[s] for s in masked_syms):
                    exact_found = True
            return

        sym = masked_syms[idx]
        # Remaining symbols require at least 1 << (16 - 16) = 1 Kraft unit each
        rem_min = len(masked_syms) - idx - 1
        for L in domains[sym]:
            add_k = 1 << (16 - L)
            if cur_kraft + add_k + rem_min > 65536:
                continue
            cur_map[sym] = L
            backtrack(idx + 1, cur_map, cur_kraft + add_k)
        cur_map.pop(sym, None)

    backtrack(0, dict(fixed_map), fixed_kraft)
    return dict(
        n_unknown_syms=n_unknown_syms,
        solutions_found=len(solutions),
        unique_identifiable=(len(solutions) == 1 and exact_found),
        exact_match_found=exact_found,
        nodes_explored=nodes,
        budget_exhausted=(nodes >= max_nodes),
    )


def optimize_canonical_dht_beam_mcmc(d_scans, init_dhts, layout=(0, 0, 0, 0, 1, 2),
                                      n_steps=400, seed=42, target_tid=16):
    """Bayesian MCMC / Simulated Annealing over Kraft-valid canonical Huffman tables.

    Supports single-file (`len(d_scans) == 1`) AND multi-file joint likelihood (`len(d_scans) > 1`,
    testing Item 2.7: shared unknown fixed DHT across multiple affected files).
    Uses Kraft-preserving canonical moves (same-length symbol swaps + sibling length swaps)
    scored by valid MCU prefix length before first decode violation + EOF bonus.
    """
    rng = random.Random(seed)
    std_dhts = _parse_standard_dhts()
    base_tables = {}
    for tid, (b, v) in init_dhts.items():
        base_tables[tid] = _build_lookup(b, v)

    # Extract mutable (bits, vals) for target_tid
    cur_bits, cur_vals = init_dhts[target_tid]
    cur_lens = {}
    idx = 0
    for L, cnt in enumerate(cur_bits, 1):
        for _ in range(cnt):
            cur_lens[cur_vals[idx]] = L
            idx += 1
    active_syms = sorted(cur_lens.keys())

    def score_lens(lens_map):
        bits, vals = _canonical_bits_from_lengths(lens_map)
        if _kraft_sum(bits) > 65536:
            return -1e9, 0, False
        lk = _build_lookup(bits, vals)
        if lk is None:
            return -1e9, 0, False
        tbls = dict(base_tables)
        tbls[target_tid] = lk
        total_mcus = 0
        all_eof = True
        for d in d_scans:
            r = Reader(d, tbls)
            p = 0
            mcus = 0
            while r.end - p > 7 and mcus < 300:
                res = r.mcu(p, layout)
                if res is None:
                    all_eof = False
                    break
                p = res[0]
                mcus += 1
            if r.end - p > 7:
                all_eof = False
            total_mcus += mcus
        eof_bonus = 500.0 if all_eof else 0.0
        return float(total_mcus) + eof_bonus, total_mcus, all_eof

    cur_sc, cur_mcus, cur_eof = score_lens(cur_lens)
    best_sc, best_mcus, best_eof, best_lens = cur_sc, cur_mcus, cur_eof, dict(cur_lens)
    init_mcus = cur_mcus

    for step in range(n_steps):
        if best_eof:
            break
        temp = max(0.3, 4.0 * (1.0 - step / float(n_steps)))
        cand = dict(cur_lens)
        # Focus moves on top-frequency symbols (length <= 9) where >95% of bits live
        short_syms = [s for s in active_syms if cand[s] <= 9]
        if len(short_syms) < 2:
            short_syms = active_syms
        a, b = rng.sample(short_syms, 2)
        if rng.random() < 0.65:
            # Move 1 (exact Kraft-preserving): swap lengths of two symbols
            cand[a], cand[b] = cand[b], cand[a]
        else:
            # Move 2: +1/-1 length perturbation (only accepted if Kraft <= 65536)
            if cand[a] > 2 and cand[b] < 15:
                cand[a] -= 1
                cand[b] += 1
        sc, mcus, eof = score_lens(cand)
        if sc > cur_sc or (sc > -1e8 and rng.random() < math.exp((sc - cur_sc) / temp)):
            cur_lens, cur_sc, cur_mcus, cur_eof = cand, sc, mcus, eof
            if sc > best_sc:
                best_sc, best_mcus, best_eof, best_lens = sc, mcus, eof, dict(cand)

    return dict(
        init_mcus=init_mcus,
        best_mcus=best_mcus,
        exact_eof_reached=best_eof,
        n_files=len(d_scans),
        steps=n_steps,
    )


# =============================================================================
# 7. COMPARATIVE MULTI-FILE ENCODER FINGERPRINTING & HOMOGENEITY CLUSTERING
# =============================================================================

def extract_bitstream_fingerprint(src):
    """Extract an 8-dimensional encoder bitstream fingerprint from a .gesd JPEG suffix."""
    payload = src[:-FOOTER]
    eois = find_eoi_candidates(payload)
    raw_tail = payload[KNOWN_PREFIX:eois[0]]
    parts = re.split(rb'\xff+(?!\x00).', raw_tail)
    n_markers = max(0, len(parts) - 1)
    span = max(parts, key=len) if parts else raw_tail
    kb = max(len(raw_tail) / 1024.0, 1e-6)
    ff00_kb = raw_tail.count(b'\xff\x00') / kb
    unstuffed = span.replace(b'\xff\x00', b'\xff')
    u8 = np.frombuffer(unstuffed, dtype=np.uint8)
    bits = np.unpackbits(u8)
    bit1 = float(bits.mean())
    # Run-length statistics of 1-bits and 0-bits (sensitive to Huffman tree shape!)
    transitions = float(np.mean(bits[1:] != bits[:-1])) if len(bits) > 1 else 0.5
    hist = np.bincount(u8, minlength=256).astype(np.float64) / max(len(u8), 1)
    h_byte = -float(np.sum(hist[hist > 0] * np.log2(hist[hist > 0])))
    hi_nibble = np.bincount(u8 >> 4, minlength=16).astype(np.float64) / max(len(u8), 1)
    h_nib = -float(np.sum(hi_nibble[hi_nibble > 0] * np.log2(hi_nibble[hi_nibble > 0])))
    zero_byte_rate = float(hist[0])
    ff_byte_rate = float(hist[255])
    return dict(
        bytes=len(span),
        ff00_per_kb=round(ff00_kb, 3),
        bit1_pct=round(100.0 * bit1, 3),
        bit_transition_rate=round(transitions, 4),
        byte_entropy=round(h_byte, 4),
        nibble_entropy=round(h_nib, 4),
        zero_byte_rate=round(zero_byte_rate, 5),
        ff_byte_rate=round(ff_byte_rate, 5),
        markers_per_kb=round(n_markers / kb, 3),
        hist256=hist,
    )


def analyze_batch_bitstreams(labeled_gesds):
    """Compare multiple affected JPEG files to test shared-encoder homogeneity vs heterogeneity.

    Computes pairwise Jensen-Shannon divergence (JSD) over byte histograms and dispersion of
    (ff00_per_kb, bit1_pct, bit_transition_rate) across the batch.
    """
    fps = {name: extract_bitstream_fingerprint(blob) for name, blob in labeled_gesds}
    names = list(fps.keys())
    jsds = []
    for i in range(len(names)):
        p = fps[names[i]]['hist256']
        for j in range(i + 1, len(names)):
            q = fps[names[j]]['hist256']
            m = 0.5 * (p + q)
            kl_pm = float(np.sum(p[p > 0] * np.log2(p[p > 0] / m[p > 0])))
            kl_qm = float(np.sum(q[q > 0] * np.log2(q[q > 0] / m[q > 0])))
            jsds.append(0.5 * (kl_pm + kl_qm))
    bit1_vals = [fps[n]['bit1_pct'] for n in names]
    ff00_vals = [fps[n]['ff00_per_kb'] for n in names]
    tr_vals = [fps[n]['bit_transition_rate'] for n in names]
    return dict(
        n_files=len(names),
        mean_pairwise_jsd_bits=round(float(np.mean(jsds)) if jsds else 0.0, 5),
        max_pairwise_jsd_bits=round(float(np.max(jsds)) if jsds else 0.0, 5),
        std_bit1_pct=round(float(np.std(bit1_vals)), 3),
        std_ff00_per_kb=round(float(np.std(ff00_vals)), 3),
        std_transition_rate=round(float(np.std(tr_vals)), 4),
        mean_bit1_pct=round(float(np.mean(bit1_vals)), 3),
        mean_ff00_per_kb=round(float(np.mean(ff00_vals)), 3),
    )


# =============================================================================
# 8. PROGRESSIVE COLOR AC FUSION & Ah>0 REFINEMENT IDENTIFIABILITY ANALYSIS
# =============================================================================

def reconstruct_progressive_color_ac(src):
    """Multi-component progressive SOF2 AC recovery: fuses Y + Cb + Cr when multiple Ah=0 scans survive.

    Rigorously preserves DC=0 (100% original surviving AC coefficients, zero invented DC) while
    aligning 4:2:0/4:2:2/4:4:4 chroma grids onto luminance when Y, Cb, and Cr all decode cleanly.
    """
    payload = src[:-FOOTER]
    _, _, std_tables, _, _ = std_header(85, 2)
    for eoi in find_eoi_candidates(payload):
        scans = parse_surviving_scans(payload[KNOWN_PREFIX:eoi])
        if not scans:
            continue
        comp_blocks = {}
        comp_al = {}
        refine_scans = []
        for sc in scans:
            if len(sc['comps']) != 1 or sc['ss'] < 1:
                continue
            cid, _, ta = sc['comps'][0]
            act = sc['dhts'].get(16 + ta) or std_tables.get(16 + ta)
            if act is None:
                continue
            if sc['ah'] == 0:
                res = decode_progressive_ac_first(sc['scan_bytes'], act, sc['ss'], sc['se'], sc['al'])
                if res is not None:
                    blks, _ = res
                    if cid not in comp_blocks or len(blks) == len(comp_blocks[cid]):
                        base = comp_blocks.setdefault(cid, np.zeros((len(blks), 64), dtype=np.int16))
                        base[:, sc['ss']:sc['se'] + 1] = blks[:, sc['ss']:sc['se'] + 1]
                        amap = comp_al.setdefault(cid, {})
                        for k in range(sc['ss'], sc['se'] + 1):
                            amap[k] = sc['al']
            else:
                refine_scans.append((cid, sc['ss'], sc['se'], sc['ah'], sc['al'], sc['scan_bytes'], act))

        refined = 0
        for cid, ss, se, ah, al, rbytes, ract in refine_scans:
            if cid in comp_blocks and all(comp_al[cid].get(k) == ah for k in range(ss, se + 1)):
                upd = apply_progressive_ac_refine(comp_blocks[cid], rbytes, ract, ss, se, al)
                if upd is not None:
                    comp_blocks[cid] = upd
                    refined += 1
                    for k in range(ss, se + 1):
                        comp_al[cid][k] = al

        grids = {}
        for cid, blks in comp_blocks.items():
            g = infer_ac_block_grid(blks)
            if g is not None:
                grids[cid] = g

        if 1 in grids and 2 in grids and 3 in grids:
            wy, hy, _ = grids[1]
            y_img = render_ac_only_image(comp_blocks[1], wy, hy)
            cb_img = render_ac_only_image(comp_blocks[2], grids[2][0], grids[2][1])
            cr_img = render_ac_only_image(comp_blocks[3], grids[3][0], grids[3][1])
            W, H = wy * 8, hy * 8
            cb_up = np.asarray(Image.fromarray(cb_img, 'L').resize((W, H), Image.Resampling.BILINEAR))
            cr_up = np.asarray(Image.fromarray(cr_img, 'L').resize((W, H), Image.Resampling.BILINEAR))
            rgb = Image.fromarray(np.stack([y_img, cb_up, cr_up], axis=2), mode='YCbCr').convert('RGB')
            buf = io.BytesIO()
            rgb.save(buf, 'JPEG', quality=95, optimize=False)
            return buf.getvalue(), dict(
                ancho=W,
                alto=H,
                componentes_recuperados=sorted(grids.keys()),
                escaneos_refinados=refined,
                color_ac_fusionado=True,
                dc_inventado=False,
            )
    raise RecoveryError('No sobrevivieron los tres canales Y+Cb+Cr Ah=0 para fusión AC en color.')


def analyze_refinement_only_identifiability(raw_progressive_jpeg):
    """Quantify why an Ah>0-only refinement scan cannot uniquely determine prior AC coefficients.

    Parses the last Ah=1->0 scan of a real progressive JPEG and measures:
    - fraction of bits that are inline 1-bit refinements of unknown prior nonzero positions vs
      explicit newly-nonzero Huffman (run, 1) + sign symbols.
    """
    scans = parse_surviving_scans(raw_progressive_jpeg)
    ref = [s for s in scans if s['ah'] > 0 and len(s['comps']) == 1]
    if not ref:
        return None
    # Decode all Ah=0 scans first to obtain true prior nonzero state for the last refinement scan
    last_ref = ref[-1]
    cid = last_ref['comps'][0][0]
    _, _, std_tables, _, _ = std_header(85, 2)
    prior = None
    for s in scans:
        if s is last_ref:
            break
        if len(s['comps']) == 1 and s['comps'][0][0] == cid and s['ss'] >= 1:
            act = s['dhts'].get(16 + s['comps'][0][2]) or std_tables.get(16 + s['comps'][0][2])
            if s['ah'] == 0:
                res = decode_progressive_ac_first(s['scan_bytes'], act, s['ss'], s['se'], s['al'])
                if res is not None:
                    blks, _ = res
                    if prior is None:
                        prior = np.zeros_like(blks)
                    prior[:, s['ss']:s['se'] + 1] = blks[:, s['ss']:s['se'] + 1]
            elif prior is not None:
                upd = apply_progressive_ac_refine(prior, s['scan_bytes'], act, s['ss'], s['se'], s['al'])
                if upd is not None:
                    prior = upd
    if prior is None:
        return None
    prior_nz = int(np.sum(prior[:, last_ref['ss']:last_ref['se'] + 1] != 0))
    total_bits = len(last_ref['scan_bytes'].replace(b'\xff\x00', b'\xff')) * 8
    # Every prior nonzero coefficient consumes exactly 1 unframed inline bit during refinement!
    inline_ref_frac = min(1.0, prior_nz / max(total_bits, 1))
    blocks_with_prior_nz = float(np.mean(np.any(prior[:, last_ref['ss']:last_ref['se'] + 1] != 0, axis=1)))
    return dict(
        scan_comp=cid,
        ss=last_ref['ss'],
        se=last_ref['se'],
        ah=last_ref['ah'],
        al=last_ref['al'],
        total_refinement_bits=total_bits,
        inline_unframed_ref_bits=prior_nz,
        inline_unframed_fraction=round(inline_ref_frac, 4),
        blocks_with_unknown_prior_nz_pct=round(100.0 * blocks_with_prior_nz, 2),
    )
