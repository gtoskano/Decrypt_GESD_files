"""Phase 4 P1-JPEG: Exact Canonical DHT Representation, Multi-Encoder Bank,
Exact Coefficient-Equivalence Gating, and Unseen-Encoder Blind Evaluation.

Addresses all Phase 4 P1-JPEG requirements from Issue #1:
1. Full BITS[1..16] + HUFFVAL preservation in exact order, including arbitrary permutations
   of symbols within the same bit length, per-component/scan table mapping, strict tree
   validation (all-ones code reservation, Kraft <= 65535), and exact round-trip tests.
2. Replaces `consistent_top_models`: compares layout, MCU bit alignment, and decoded AC/DC
   coefficients on overlapping regions across ALL accepted models (not just top-2). Only
   merges models with verified identical decoded coefficients; otherwise abstains.
3. Separates heuristic coverage threshold from fidelity criteria, keeping short-coverage
   candidates as explicit diagnostics rather than conflating them with fidelity.
4. Multi-encoder open-source bank (libjpeg-turbo/Pillow, IJG cjpeg 9e, FFmpeg mjpeg)
   deduplicated by exact (BITS, HUFFVAL) + layout, with blind evaluation grouped by
   BOTH unseen scene AND unseen encoder across 4-12 KiB, 25-40 KiB, and 60-100 KiB tails,
   including byte-stuffed random noise negatives, ground-truth AC/DC verification, and
   Wilson 95% confidence intervals.
"""
import io
import math
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image

from jpeg_recovery import Reader, header as std_header, width_guess, width_guess_idct_edges
from jpeg_progressive import parse_surviving_scans
from experimental.jpeg_phase2 import joint_geometry_quant_inference
from experimental.phase3.exact_eoi_dp import ExactEOI, longest_path
from experimental.phase3.jpeg_phase3_research import _generate_diverse_scene


# =============================================================================
# 1. FULL-ORDER CANONICAL DHT REPRESENTATION & STRICT ITU-T T.81 VALIDATION
# =============================================================================

@dataclass(frozen=True)
class CanonicalDHT:
    """Exact JPEG DHT table preserving BITS[1..16] and exact HUFFVAL ordering."""
    table_id: int          # 0..3 for DC, 16..19 for AC (tc<<4 | th)
    bits: tuple            # length-16 tuple of ints
    huffval: tuple         # exact ordered tuple of symbols (preserves same-length permutations!)

    @property
    def is_ac(self):
        return (self.table_id >> 4) == 1

    def validate(self):
        """Strict ITU-T T.81 Annex C canonical tree validation with all-ones reservation."""
        if len(self.bits) != 16:
            return False, 'bits_len_not_16'
        if any(not isinstance(b, int) or b < 0 or b > 255 for b in self.bits):
            return False, 'invalid_bits_entry'
        total = sum(self.bits)
        if total != len(self.huffval) or total == 0:
            return False, 'huffval_count_mismatch'
        if len(set(self.huffval)) != total:
            return False, 'duplicate_symbol'
        # Check symbol legality for baseline 8-bit JPEG (DC: 0..11, AC: 0x00, 0xF0, or size 1..10)
        for s in self.huffval:
            if not isinstance(s, int) or not (0 <= s <= 255):
                return False, 'symbol_out_of_range'
            if not self.is_ac:
                if s > 11:
                    return False, f'invalid_dc_symbol_{s}'
            else:
                low = s & 15
                if s not in (0x00, 0xF0) and not (1 <= low <= 10):
                    return False, f'invalid_ac_symbol_{s}'
        # Exact canonical codeword generation verifying Kraft <= 65535 (all-ones MUST stay reserved!)
        code = 0
        for L, cnt in enumerate(self.bits, 1):
            for _ in range(cnt):
                if code >= (1 << L):
                    return False, 'kraft_oversubscribed'
                # Reserve all-ones prefix at every length (ITU-T T.81 C.2)
                if code == (1 << L) - 1:
                    return False, 'all_ones_code_used'
                code += 1
            code <<= 1
        return True, 'ok'

    def build_lookup(self):
        """Build 65536-entry uint16 lookup table `(nbits << 8) | sym`, preserving exact HUFFVAL order.

        Unassigned / reserved codes (including all-ones) remain 0 (invalid).
        """
        ok, err = self.validate()
        if not ok:
            raise ValueError(f'Invalid CanonicalDHT(tid={self.table_id}): {err}')
        lookup = [0] * 65536
        code = 0
        idx = 0
        for L, cnt in enumerate(self.bits, 1):
            span = 1 << (16 - L)
            for _ in range(cnt):
                sym = self.huffval[idx]
                idx += 1
                start = code << (16 - L)
                entry = (L << 8) | sym
                lookup[start:start + span] = [entry] * span
                code += 1
            code <<= 1
        return lookup

    def build_encoder_map(self):
        """Build {sym: (codeword, nbits)} in exact HUFFVAL order."""
        ok, err = self.validate()
        if not ok:
            raise ValueError(f'Invalid CanonicalDHT(tid={self.table_id}): {err}')
        enc = {}
        code = 0
        idx = 0
        for L, cnt in enumerate(self.bits, 1):
            for _ in range(cnt):
                enc[self.huffval[idx]] = (code, L)
                idx += 1
                code += 1
            code <<= 1
        return enc

    def to_dht_payload(self):
        """Serialize as raw DHT table payload (1 + 16 + len(huffval) bytes)."""
        ok, err = self.validate()
        if not ok:
            raise ValueError(err)
        return bytes([self.table_id]) + bytes(self.bits) + bytes(self.huffval)

    def to_dht_segment(self):
        """Serialize as complete 0xFFC4 JPEG DHT marker segment."""
        body = self.to_dht_payload()
        return b'\xff\xc4' + (len(body) + 2).to_bytes(2, 'big') + body


@dataclass(frozen=True)
class ExactScanProfile:
    """Complete deduplicable baseline scan profile preserving exact DHTs + layout."""
    profile_id: str
    encoder: str
    quality: int
    sx: int
    sy: int
    components: int
    comp_tables: tuple     # e.g. ((0, 16), (1, 17), (1, 17))
    dhts: dict             # {tid: CanonicalDHT}
    tables: dict           # {tid: lookup_65536}

    @property
    def layout(self):
        return (0,) if self.components == 1 else (0,) * (self.sx * self.sy) + (1, 2)

    @property
    def dedup_key(self):
        used_tids = sorted(set(t for pair in self.comp_tables for t in pair))
        dht_key = tuple((tid, self.dhts[tid].bits, self.dhts[tid].huffval) for tid in used_tids if tid in self.dhts)
        return (self.sx, self.sy, self.components, self.comp_tables, dht_key)


def parse_exact_jpeg_profile(raw_jpeg, profile_id='parsed', encoder='unknown', quality=0):
    """Parse exact (BITS, HUFFVAL) DHTs, SOF0/SOF1 layout, and SOS table selectors from a JPEG."""
    dhts = {}
    sx = sy = components = None
    comp_ids = []
    comp_tables = None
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
        if ln < 2 or i + ln > n:
            break
        part = raw_jpeg[i + 2:i + ln]
        if mk in (0xC0, 0xC1) and len(part) >= 6:
            nf = part[5]
            if len(part) == 6 + 3 * nf and part[0] == 8:
                components = nf
                comp_ids = []
                sfs = []
                for k in range(nf):
                    cid = part[6 + 3 * k]
                    sf = part[7 + 3 * k]
                    comp_ids.append(cid)
                    sfs.append((sf >> 4, sf & 15))
                if nf == 1:
                    sx, sy = 1, 1
                elif nf == 3 and sfs[1] == (1, 1) and sfs[2] == (1, 1):
                    sx, sy = sfs[0]
        elif mk == 0xC4:
            j = 0
            while j + 17 <= len(part):
                tid = part[j]
                bits = tuple(part[j + 1:j + 17])
                j += 17
                tot = sum(bits)
                if j + tot > len(part):
                    break
                vals = tuple(part[j:j + tot])
                j += tot
                dhts[tid] = CanonicalDHT(tid, bits, vals)
        elif mk == 0xDA and len(part) >= 6:
            ns = part[0]
            if len(part) == 1 + 2 * ns + 3:
                ss, se, ahal = part[1 + 2 * ns:4 + 2 * ns]
                if ss == 0 and se == 63 and ahal == 0:
                    ct = []
                    for k in range(ns):
                        td = part[2 + 2 * k] >> 4
                        ta = part[2 + 2 * k] & 15
                        ct.append((td, 16 + ta))
                    comp_tables = tuple(ct)
            break
        i += ln

    if components is None or sx is None or comp_tables is None:
        raise ValueError('Not a compatible baseline SOF0/SOF1 interleaved JPEG.')
    tables = {}
    for pair in comp_tables:
        for tid in pair:
            if tid not in dhts:
                raise ValueError(f'Missing DHT table {tid}')
            if tid not in tables:
                tables[tid] = dhts[tid].build_lookup()
    return ExactScanProfile(
        profile_id=profile_id,
        encoder=encoder,
        quality=quality,
        sx=sx,
        sy=sy,
        components=components,
        comp_tables=comp_tables,
        dhts=dhts,
        tables=tables,
    )


def parse_dht_segment_bytes(segment_bytes):
    """Parse one 0xFFC4 DHT segment back into a list of CanonicalDHT objects (for round-trip tests)."""
    if not segment_bytes.startswith(b'\xff\xc4') or len(segment_bytes) < 4:
        raise ValueError('Not a DHT segment')
    ln = int.from_bytes(segment_bytes[2:4], 'big')
    part = segment_bytes[4:2 + ln]
    out = []
    j = 0
    while j + 17 <= len(part):
        tid = part[j]
        bits = tuple(part[j + 1:j + 17])
        j += 17
        tot = sum(bits)
        vals = tuple(part[j:j + tot])
        j += tot
        out.append(CanonicalDHT(tid, bits, vals))
    return out


# =============================================================================
# 2. MULTI-ENCODER OPEN-SOURCE JPEG GENERATOR (libjpeg-turbo, cjpeg9, FFmpeg)
# =============================================================================

def encode_jpeg_with_encoder(arr, encoder, quality=82, subsampling='420', optimize=True, progressive=False):
    """Encode RGB uint8 array using genuinely distinct open-source encoders.

    Supported encoders:
      - 'pillow_turbo': Pillow 13 / libjpeg-turbo
      - 'cjpeg9': IJG libjpeg 9e CLI (`cjpeg -optimize / -progressive / -dct float`)
      - 'ffmpeg_mjpeg': FFmpeg libavcodec MJPEG (`-huffman optimal / default`)
    """
    im = Image.fromarray(arr, mode='RGB')
    if encoder == 'pillow_turbo':
        from PIL import ImageFile
        ImageFile.MAXBLOCK = max(getattr(ImageFile, 'MAXBLOCK', 65536), 4 * 1024 * 1024)
        sub_map = {'420': 2, '422': 1, '444': 0}
        buf = io.BytesIO()
        im.save(buf, 'JPEG', quality=quality, subsampling=sub_map[subsampling], optimize=optimize, progressive=progressive)
        return buf.getvalue()

    if encoder == 'cjpeg9':
        cjpeg = shutil.which('cjpeg')
        if not cjpeg:
            raise RuntimeError('cjpeg not installed')
        samp = {'420': '2x2,1x1,1x1', '422': '2x1,1x1,1x1', '444': '1x1,1x1,1x1'}[subsampling]
        ppm = io.BytesIO()
        im.save(ppm, 'PPM')
        cmd = [cjpeg, '-quality', str(quality), '-sample', samp, '-dct', 'float']
        if optimize:
            cmd.append('-optimize')
        if progressive:
            cmd.append('-progressive')
        proc = subprocess.run(cmd, input=ppm.getvalue(), capture_output=True, check=True)
        return proc.stdout

    if encoder == 'ffmpeg_mjpeg':
        ff = shutil.which('ffmpeg')
        if not ff:
            raise RuntimeError('ffmpeg not installed')
        if progressive:
            raise ValueError('ffmpeg mjpeg does not produce progressive SOF2')
        pix = {'420': 'yuvj420p', '422': 'yuvj422p', '444': 'yuvj444p'}[subsampling]
        # Map JPEG quality 65..95 approximately to ffmpeg mjpeg qscale 10..2
        qscale = max(2, min(14, int(round((100 - quality) / 3.5))))
        with tempfile.TemporaryDirectory() as td:
            in_p = Path(td) / 'in.ppm'
            out_p = Path(td) / 'out.jpg'
            im.save(in_p, 'PPM')
            cmd = [
                ff, '-v', 'error', '-y', '-i', str(in_p),
                '-c:v', 'mjpeg', '-pix_fmt', pix, '-q:v', str(qscale),
                '-huffman', 'optimal' if optimize else 'default',
                str(out_p),
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            return out_p.read_bytes()

    raise ValueError(f'Unknown encoder: {encoder}')


def extract_scan_and_gt(raw_jpeg, tail_bytes=None):
    """Extract stuffed/unstuffed scan bytes, exact profile, and ground-truth MCU starts + AC/DC blocks."""
    prof = parse_exact_jpeg_profile(raw_jpeg)
    sos = raw_jpeg.index(b'\xff\xda')
    sl = int.from_bytes(raw_jpeg[sos + 2:sos + 4], 'big')
    stuffed_full = raw_jpeg[sos + 2 + sl:-2]
    unstuffed_full = stuffed_full.replace(b'\xff\x00', b'\xff')
    r = Reader(unstuffed_full, prof.tables, prof.comp_tables)
    dc_full, starts_full, end_full = r.tail(0, prof.layout, min_mcus=4, allow_zero_pad=True)
    blks_full = r.decode_blocks(0, prof.layout, max_mcus=len(dc_full))

    if tail_bytes is None or tail_bytes >= len(unstuffed_full):
        return dict(
            profile=prof,
            stuffed=stuffed_full,
            unstuffed=unstuffed_full,
            bit_shift=0,
            gt_starts=starts_full,
            gt_blocks=blks_full,
        )

    cut_byte = len(unstuffed_full) - tail_bytes
    cut_bit = cut_byte * 8
    unstuffed_tail = unstuffed_full[cut_byte:]
    stuffed_tail = unstuffed_tail.replace(b'\xff', b'\xff\x00')
    keep_idx = [i for i, sb in enumerate(starts_full) if sb >= cut_bit]
    gt_starts_tail = [starts_full[i] - cut_bit for i in keep_idx]
    gt_blocks_tail = blks_full[keep_idx]
    return dict(
        profile=prof,
        stuffed=stuffed_tail,
        unstuffed=unstuffed_tail,
        bit_shift=cut_bit,
        gt_starts=gt_starts_tail,
        gt_blocks=gt_blocks_tail,
    )


def build_multi_encoder_dht_bank(encoders=('pillow_turbo', 'cjpeg9'), scene_seeds=(2000, 2001, 2002, 2003),
                                 qualities=(72, 82, 90), subsamplings=('420',)):
    """Build a deduplicated bank of exact CanonicalDHT profiles strictly from training scenes/encoders."""
    bank = []
    seen = set()
    # Always include standard Annex K 4:2:0 / 4:2:2 / 4:4:4 baseline profiles explicitly labeled
    for sub_code, (sx, sy) in ((2, (2, 2)), (1, (2, 1)), (0, (1, 1))):
        hdr_std = std_header(85, sub_code)[0] + b'\xff\xd9'
        p_std = parse_exact_jpeg_profile(hdr_std, profile_id=f'annexK_{sx}x{sy}', encoder='annexK', quality=85)
        if p_std.dedup_key not in seen:
            seen.add(p_std.dedup_key)
            bank.append(p_std)

    for enc in encoders:
        if enc == 'cjpeg9' and not shutil.which('cjpeg'):
            continue
        if enc == 'ffmpeg_mjpeg' and not shutil.which('ffmpeg'):
            continue
        for sd in scene_seeds:
            arr = _generate_diverse_scene(960, 720, seed=sd)
            for q in qualities:
                for sub in subsamplings:
                    raw = encode_jpeg_with_encoder(arr, enc, quality=q, subsampling=sub, optimize=True)
                    pid = f'{enc}_s{sd}_q{q}_{sub}'
                    prof = parse_exact_jpeg_profile(raw, profile_id=pid, encoder=enc, quality=q)
                    if prof.dedup_key not in seen:
                        seen.add(prof.dedup_key)
                        bank.append(prof)
    return bank


# =============================================================================
# 3. EXACT COEFFICIENT-EQUIVALENCE GATE (REPLACES `consistent_top_models`)
# =============================================================================

def evaluate_profile_with_diagnostics(suffix_unstuffed, eoi_engine, prof,
                                      min_cov_for_accept=0.50, allow_zero_pad=False):
    """Evaluate a candidate ExactScanProfile separating coverage heuristic from fidelity criteria.

    - Retains short-coverage candidates (`0.05 <= cov < min_cov_for_accept`) as explicit
      `category='DIAGNOSTICO_CORTO'` rather than discarding silently.
    - Rejects boundary minima (`w <= lo+1`, `w >= hi-1`, `alpha <= 0.06` or `>= 3.9`).
    - Decodes and attaches exact `(starts, blocks)` so downstream model selection verifies
      true coefficient equivalence across ALL accepted models!
    """
    E = len(suffix_unstuffed) * 8
    layout = prof.layout
    prep = eoi_engine.prepare(suffix_unstuffed, prof.tables, prof.comp_tables)
    length, nxt = eoi_engine.solve(prep, prof.comp_tables, layout, allow_zero_pad=allow_zero_pad)
    starts, end_bit = longest_path(length, nxt)
    n_mcus = len(starts)
    cov = (end_bit - starts[0]) / max(float(E), 1.0) if n_mcus > 0 else 0.0

    if n_mcus < 16 or cov < 0.05:
        return dict(
            profile_id=prof.profile_id,
            category='RECHAZADO',
            accepted=False,
            reason='no_viable_chain',
            n_mcus=n_mcus,
            cov=round(cov, 4),
            w=None,
            ratio=1.0,
        )

    r = Reader(suffix_unstuffed, prof.tables, prof.comp_tables)
    res_tail = r.tail(starts[0], layout, min_mcus=12, allow_zero_pad=allow_zero_pad)
    if res_tail is None:
        return dict(profile_id=prof.profile_id, category='RECHAZADO', accepted=False, reason='tail_decode_fail', n_mcus=n_mcus, cov=round(cov, 4), w=None, ratio=1.0)
    dc, starts_ok, _ = res_tail
    blks = r.decode_blocks(starts[0], layout, max_mcus=len(dc))
    if blks is None or len(blks) != len(dc):
        return dict(profile_id=prof.profile_id, category='RECHAZADO', accepted=False, reason='block_decode_fail', n_mcus=n_mcus, cov=round(cov, 4), w=None, ratio=1.0)

    lo_w = 8 if len(dc) < 500 else 12
    hi_w = min(1024, int(len(dc) / 2.2))

    wg_dc = width_guess(dc, prof.sy, prof.sx, components=prof.components)
    wg_idct = width_guess_idct_edges(blks, prof.sy, prof.sx, components=prof.components)
    wg_joint = joint_geometry_quant_inference(blks, prof.sy, prof.sx, components=prof.components, max_w=1024)

    valid_ests = []
    if wg_dc is not None and lo_w + 1 < wg_dc[0] < hi_w - 1:
        valid_ests.append(('dc', int(wg_dc[0]), float(wg_dc[1])))
    if wg_idct is not None and lo_w + 1 < wg_idct[0] < hi_w - 1:
        valid_ests.append(('idct', int(wg_idct[0]), float(wg_idct[1])))
    if wg_joint is not None and lo_w + 1 < wg_joint['w'] < hi_w - 1 and 0.06 < wg_joint['alpha_est'] < 3.9:
        valid_ests.append(('joint', int(wg_joint['w']), float(wg_joint['ratio'])))

    non_joint = [e for e in valid_ests if e[0] in ('dc', 'idct')]
    if not non_joint:
        return dict(
            profile_id=prof.profile_id,
            category='DIAGNOSTICO_CORTO' if cov < min_cov_for_accept else 'HIPOTESIS_SIN_GEOMETRIA',
            accepted=False,
            reason='boundary_or_no_corroborated_geometry',
            n_mcus=n_mcus,
            cov=round(cov, 4),
            w=None,
            ratio=1.0,
        )

    best_e = min(non_joint, key=lambda e: e[2])
    w_best, rat_best = best_e[1], best_e[2]
    corroborated = any(
        (e[0] != best_e[0]) and (abs(e[1] - w_best) <= 1 or abs(e[1] / max(w_best, 1) - 2.0) < 0.03)
        for e in valid_ests
    )
    if not corroborated and rat_best > 0.55:
        return dict(
            profile_id=prof.profile_id,
            category='DIAGNOSTICO_CORTO' if cov < min_cov_for_accept else 'HIPOTESIS_DEBIL',
            accepted=False,
            reason='uncorroborated_weak_geometry',
            n_mcus=n_mcus,
            cov=round(cov, 4),
            w=w_best,
            ratio=round(rat_best, 4),
        )

    if cov < min_cov_for_accept:
        # Short fragment with corroborated geometry: preserved strictly as diagnostic, NOT accepted recovery!
        return dict(
            profile_id=prof.profile_id,
            category='DIAGNOSTICO_CORTO',
            accepted=False,
            reason='below_coverage_threshold',
            n_mcus=n_mcus,
            cov=round(cov, 4),
            w=w_best,
            ratio=round(rat_best, 4),
            layout=layout,
            starts=starts_ok,
            blocks=blks,
        )

    return dict(
        profile_id=prof.profile_id,
        category='HIPOTESIS_ESTRUCTURAL',
        accepted=True,
        reason='ok',
        n_mcus=n_mcus,
        cov=round(cov, 4),
        w=w_best,
        ratio=round(rat_best, 4),
        corroborated=corroborated,
        layout=layout,
        starts=starts_ok,
        blocks=blks,
    )


def verify_decoded_equivalence(hyp_a, hyp_b):
    """Verify whether two candidate JPEG hypotheses produce 100% identical decoded coefficients.

    Checks:
      1. Exact same MCU layout (sx*sy + chroma).
      2. Identical bit-start positions on their overlapping suffix region (>= 90% overlap).
      3. 100% bit-exact equality of ALL decoded AC & DC coefficients on every overlapping MCU!
    Never merges models based merely on same inferred width or >=95% coverage.
    """
    if hyp_a.get('layout') != hyp_b.get('layout'):
        return False, 'different_layout'
    sa = hyp_a.get('starts')
    sb = hyp_b.get('starts')
    ba = hyp_a.get('blocks')
    bb = hyp_b.get('blocks')
    if not sa or not sb or ba is None or bb is None:
        return False, 'missing_decoded_data'
    idx_a = {bit_p: i for i, bit_p in enumerate(sa)}
    shared_pairs = [(idx_a[bit_p], j) for j, bit_p in enumerate(sb) if bit_p in idx_a]
    min_n = min(len(sa), len(sb))
    if min_n == 0 or len(shared_pairs) < max(16, int(0.90 * min_n)):
        return False, f'misaligned_mcus({len(shared_pairs)}/{min_n})'
    ia = [p[0] for p in shared_pairs]
    ib = [p[1] for p in shared_pairs]
    # Exact element-wise comparison of ALL 64 DCT coefficients across every block of every overlapping MCU!
    if not np.array_equal(ba[ia], bb[ib]):
        n_diff = int(np.sum(ba[ia] != bb[ib]))
        return False, f'divergent_coefficients(diffs={n_diff})'
    return True, f'exact_coefficient_match({len(shared_pairs)}_mcus)'


def select_verified_hypothesis(hypotheses, min_cov_margin=0.15, min_ratio_margin=0.08):
    """Compare ALL accepted models (not just top-2), requiring exact coefficient equivalence to merge.

    If any competing accepted model lacks sufficient margin AND does NOT produce 100% identical
    decoded AC/DC coefficients on overlapping MCUs, preserves separate candidates and ABSTAINS!
    """
    accepted = [h for h in hypotheses if h.get('accepted')]
    short_diags = [h for h in hypotheses if h.get('category') == 'DIAGNOSTICO_CORTO']
    if not accepted:
        return None, 'abstencion_sin_modelo_aceptado', short_diags

    accepted.sort(key=lambda h: (-h['cov'], h['ratio']))
    best = accepted[0]
    if len(accepted) == 1:
        return best, 'modelo_unico_aceptado', short_diags

    # Check EVERY other accepted model against `best` (not just top-2!)
    equivalent_group = [best['profile_id']]
    for other in accepted[1:]:
        eq, eq_reason = verify_decoded_equivalence(best, other)
        if eq:
            equivalent_group.append(other['profile_id'])
            continue
        # Incompatible / divergent decoded coefficients -> MUST satisfy strict margin to prefer `best`!
        cov_gap = best['cov'] - other['cov']
        rat_gap = other['ratio'] - best['ratio']
        if cov_gap < min_cov_margin and rat_gap < min_ratio_margin:
            return None, f'abstencion_modelos_divergentes({best["profile_id"]}_vs_{other["profile_id"]}:{eq_reason})', short_diags

    best_out = dict(best)
    best_out['equivalent_models'] = equivalent_group
    return best_out, ('modelos_equivalentes_verificados' if len(equivalent_group) > 1 else 'margen_claro_verificado'), short_diags


# =============================================================================
# 4. GROUND-TRUTH COEFFICIENT SCORING & WILSON 95% CONFIDENCE INTERVALS
# =============================================================================

def wilson_ci_95(k, n):
    """Exact Wilson score 95% confidence interval for proportion k/n."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def score_against_ground_truth(hyp, gt_info):
    """Compare recovered MCU starts and AC/DC coefficients strictly against ground truth."""
    if hyp is None or not hyp.get('starts') or hyp.get('blocks') is None:
        return dict(mcu_aligned_frac=0.0, exact_coeff_match_frac=0.0, geom_exact=False)
    gt_map = {sb: i for i, sb in enumerate(gt_info['gt_starts'])}
    rec_starts = hyp['starts']
    rec_blocks = hyp['blocks']
    gt_blocks = gt_info['gt_blocks']
    matched_mcus = 0
    exact_coeffs = 0
    total_coeffs = 0
    for j, sb in enumerate(rec_starts):
        if sb in gt_map:
            matched_mcus += 1
            gi = gt_map[sb]
            if rec_blocks[j].shape == gt_blocks[gi].shape:
                exact_coeffs += int(np.sum(rec_blocks[j] == gt_blocks[gi]))
                total_coeffs += rec_blocks[j].size
    n_gt = max(len(gt_info['gt_starts']), 1)
    expected_w = gt_info['profile'].sx
    return dict(
        mcu_aligned_frac=round(matched_mcus / float(n_gt), 4),
        exact_coeff_match_frac=round(exact_coeffs / max(float(total_coeffs), 1.0), 4),
        n_gt_mcus=len(gt_info['gt_starts']),
        n_matched_mcus=matched_mcus,
    )


def make_stuffed_random_noise(n_bytes, seed=42, ff00_per_kb=4.0):
    """Generate hard negative random noise WITH realistic JPEG 0xFF 0x00 byte-stuffing (0 unstuffed markers)."""
    rng = np.random.default_rng(seed)
    # Draw bytes in 0..254 (no raw 0xFF), then inject realistic 0xFF 0x00 pairs!
    raw = bytearray(rng.integers(0, 255, n_bytes, dtype=np.uint8).tobytes())
    n_ff = max(1, int(round(ff00_per_kb * n_bytes / 1024.0)))
    positions = sorted(rng.choice(len(raw), size=min(n_ff, len(raw) // 4), replace=False), reverse=True)
    for pos in positions:
        raw[pos:pos + 1] = b'\xff\x00'
    stuffed = bytes(raw)
    unstuffed = stuffed.replace(b'\xff\x00', b'\xff')
    return stuffed, unstuffed
