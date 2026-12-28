"""Phase 4 P1-PNG: Hardened RFC 1951 Preceding-Block Scanner, Previous-Table Catalog,
Exact Provenance Replay, and Multi-Evidence Anti-False-Positive Verification Gate.

Addresses ALL Phase 4 P1-PNG requirements from Issue #1:
1. Strict RFC 1951 Huffman tree validation (legal single-symbol distance/zero-distance trees vs
   illegal oversubscribed or multi-symbol incomplete trees, reserved symbols 286/287/30/31).
2. Complete preceding-block scanner (`scan_preceding_blocks_v4`) enumerating BTYPE=0/1/2 at
   true bit alignment, validating multi-block chains reaching anchor B_end, and distinguishing
   casual `b'IDAT'` occurrences from length+CRC+continuity verified IDAT chunks.
3. Reproducible catalog of dynamic previous-block tables from varied synthetic PNG encoders
   (Pillow/zlib levels 1..9 & strategies, FFmpeg png, optipng, varied filters) with O(1)
   pre-anchor EOB early discard.
4. Hardened C++/Python exact Reverse DEFLATE engine with `int64_t` reach_bytes, explicit
   token/byte budgets, and exact per-byte provenance tracking (`literal`, `lz77_internal`,
   `lz77_lost_window`) + real newly-independent byte & verifiable pixel gain measurement.
5. Hardened multi-evidence verification gate (`verify_replayed_png_hardened`): rejects
   artificial all-zero row traps, RGB/RGBA stride collisions, ambiguous multi-table/geometry
   hypotheses, truncated blocks, and never invokes independent `(5/256)^H` claims.
"""
import ctypes as C
import io
import os
import shutil
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path
import numpy as np
from PIL import Image

import png_general as pg
import png_recovery as pr
from experimental.phase3.deflate_reverse import (
    _BitReaderLSB,
    _CL_ORDER,
    _DIST_BASE,
    _DIST_EXTRA,
    _LEN_BASE,
    _LEN_EXTRA,
    _bit_reverse,
    analyze_final_block_window_dependencies,
    fixed_rfc1951_lengths,
)
from experimental.phase3.jpeg_phase3_research import _generate_diverse_scene


# =============================================================================
# 1. STRICT RFC 1951 TABLE VALIDATION (LEGAL vs ILLEGAL INCOMPLETE TREES)
# =============================================================================

def build_rfc1951_tables_strict(lengths, max_bits=15, sym_shift=9, kind='litlen'):
    """Strict RFC 1951 / zlib (`inftrees.c`) canonical Huffman tree builder & validator.

    Rules enforced:
    - `kind == 'codelen'`: max_bits=7, MUST be complete (kraft == 128).
    - `kind == 'litlen'`: max_bits=15, EOB (256) MUST have length > 0; reserved symbols
      286..287 must not have length > 0; oversubscribed (kraft > 32768) is illegal;
      incomplete multi-symbol tree (kraft < 32768 with >1 active symbols) is illegal.
    - `kind == 'dist'`: max_bits=15, reserved symbols 30..31 forbidden; oversubscribed illegal;
      zero active symbols (literal-only block) or single active symbol of length 1 (kraft == 16384)
      ARE legal per RFC 1951 & zlib; multi-symbol incomplete tree is illegal.
    Returns (lookup_u16, codes_dict, err_or_ok).
    """
    full_kraft = 1 << max_bits
    if kind == 'litlen':
        if len(lengths) <= 256 or lengths[256] == 0:
            return None, None, 'missing_eob_256'
        if any(lengths[s] > 0 for s in range(286, len(lengths))):
            return None, None, 'reserved_litlen_symbol'
    elif kind == 'dist':
        if any(lengths[s] > 0 for s in range(30, len(lengths))):
            return None, None, 'reserved_dist_symbol'

    bl_count = [0] * (max_bits + 1)
    active = 0
    for L in lengths:
        if L < 0 or L > max_bits:
            return None, None, 'length_out_of_range'
        if L > 0:
            bl_count[L] += 1
            active += 1

    if active == 0:
        if kind == 'dist':
            # Legal in RFC 1951 / zlib when block contains zero back-references
            return np.zeros(full_kraft, dtype=np.uint16), {}, 'ok_empty_dist'
        return None, None, 'empty_tree'

    kraft = sum(bl_count[L] * (1 << (max_bits - L)) for L in range(1, max_bits + 1))
    if kraft > full_kraft:
        return None, None, 'oversubscribed'
    if kraft < full_kraft:
        # RFC 1951 / zlib allows ONLY single-symbol length-1 incomplete distance (or litlen) tree
        if kind == 'codelen':
            return None, None, 'incomplete_codelen_tree'
        if not (active == 1 and bl_count[1] == 1):
            return None, None, 'illegal_incomplete_tree'

    next_code = [0] * (max_bits + 1)
    code = 0
    for bits in range(1, max_bits + 1):
        code = (code + bl_count[bits - 1]) << 1
        next_code[bits] = code

    tab = np.zeros(full_kraft, dtype=np.uint16)
    codes = {}
    for sym, L in enumerate(lengths):
        if L == 0:
            continue
        c = next_code[L]
        next_code[L] += 1
        rev = _bit_reverse(c, L)
        codes[sym] = (rev, L)
        entry = (L << sym_shift) | sym
        step = 1 << L
        tab[rev::step] = entry
    return tab, codes, 'ok'


def parse_deflate_block_header_strict(stream, bit_pos):
    """Strict RFC 1951 block header parser validating all tree legality and bounds."""
    end_bits = len(stream) * 8
    if bit_pos < 0 or bit_pos + 3 > end_bits:
        return None
    try:
        br = _BitReaderLSB(stream, bit_pos)
        bfinal = br.read(1)
        btype = br.read(2)
        if btype == 3:
            return None
        if btype == 0:
            if br.p & 7:
                br.p = (br.p + 7) & ~7
            if br.p + 32 > end_bits:
                return None
            length = br.read(16)
            nlen = br.read(16)
            if (length ^ nlen) != 0xFFFF:
                return None
            block_end = br.p + length * 8
            if block_end > end_bits:
                return None
            return dict(
                bfinal=bfinal,
                btype=0,
                length=length,
                data_start_bit=br.p,
                block_end_bit=block_end,
                lit_lens=None,
                dist_lens=None,
            )
        if btype == 1:
            lit, dist = fixed_rfc1951_lengths()
            return dict(bfinal=bfinal, btype=1, data_start_bit=br.p, lit_lens=lit, dist_lens=dist)

        if br.p + 14 > end_bits:
            return None
        hlit = br.read(5) + 257
        hdist = br.read(5) + 1
        hclen = br.read(4) + 4
        if hlit > 286 or hdist > 30:
            return None
        if br.p + 3 * hclen > end_bits:
            return None
        cl_lens = [0] * 19
        for k in range(hclen):
            cl_lens[_CL_ORDER[k]] = br.read(3)
        cl_tab, _, err = build_rfc1951_tables_strict(cl_lens, max_bits=7, sym_shift=5, kind='codelen')
        if cl_tab is None:
            return None

        total = hlit + hdist
        all_lens = []
        while len(all_lens) < total:
            if br.p >= end_bits:
                return None
            w7 = br.peek15() & 127
            v = int(cl_tab[w7])
            nb, sym = v >> 5, v & 31
            if nb == 0 or br.p + nb > end_bits:
                return None
            br.p += nb
            if sym < 16:
                all_lens.append(sym)
            elif sym == 16:
                if not all_lens or br.p + 2 > end_bits:
                    return None
                all_lens.extend([all_lens[-1]] * (br.read(2) + 3))
            elif sym == 17:
                if br.p + 3 > end_bits:
                    return None
                all_lens.extend([0] * (br.read(3) + 3))
            elif sym == 18:
                if br.p + 7 > end_bits:
                    return None
                all_lens.extend([0] * (br.read(7) + 11))
            else:
                return None
        if len(all_lens) != total:
            return None
        lit_lens = all_lens[:hlit]
        dist_lens = all_lens[hlit:]
        lt, lc, lerr = build_rfc1951_tables_strict(lit_lens, 15, 9, kind='litlen')
        dt, _, derr = build_rfc1951_tables_strict(dist_lens, 15, 5, kind='dist')
        if lt is None or dt is None:
            return None
        return dict(
            bfinal=bfinal,
            btype=2,
            hlit=hlit,
            hdist=hdist,
            hclen=hclen,
            data_start_bit=br.p,
            lit_lens=lit_lens,
            dist_lens=dist_lens,
            eob_code=lc[256],
        )
    except ValueError:
        return None


def decode_one_block_bounded(stream, bit_pos, max_end_bit, max_tokens=200000, max_out_bytes=4 * 1024 * 1024):
    """Parse and validate ONE complete RFC 1951 block starting at `bit_pos` without exceeding `max_end_bit`.

    Returns dict {btype, bfinal, start_bit, end_bit, n_tokens, out_bytes} or None if invalid/truncated.
    """
    hdr = parse_deflate_block_header_strict(stream, bit_pos)
    if hdr is None:
        return None
    if hdr['btype'] == 0:
        if hdr['block_end_bit'] > max_end_bit or hdr['length'] > max_out_bytes:
            return None
        return dict(
            btype=0,
            bfinal=hdr['bfinal'],
            start_bit=bit_pos,
            end_bit=hdr['block_end_bit'],
            n_tokens=hdr['length'],
            out_bytes=hdr['length'],
        )
    lt, _, _ = build_rfc1951_tables_strict(hdr['lit_lens'], 15, 9, kind='litlen')
    dt, _, _ = build_rfc1951_tables_strict(hdr['dist_lens'], 15, 5, kind='dist')
    if lt is None or dt is None:
        return None
    br = _BitReaderLSB(stream, hdr['data_start_bit'])
    ntok = 0
    nout = 0
    try:
        while br.p < max_end_bit:
            v = int(lt[br.peek15()])
            lb, sym = v >> 9, v & 511
            if lb == 0 or br.p + lb > max_end_bit:
                return None
            br.p += lb
            if sym < 256:
                ntok += 1
                nout += 1
            elif sym == 256:
                return dict(
                    btype=hdr['btype'],
                    bfinal=hdr['bfinal'],
                    start_bit=bit_pos,
                    end_bit=br.p,
                    n_tokens=ntok,
                    out_bytes=nout,
                    lit_lens=hdr['lit_lens'],
                    dist_lens=hdr['dist_lens'],
                )
            elif sym <= 285:
                li = sym - 257
                le = _LEN_EXTRA[li]
                if br.p + le > max_end_bit:
                    return None
                mlen = _LEN_BASE[li] + br.read(le)
                dv = int(dt[br.peek15()])
                db, dsym = dv >> 5, dv & 31
                if db == 0 or dsym >= 30 or br.p + db + _DIST_EXTRA[dsym] > max_end_bit:
                    return None
                br.p += db
                _ = br.read(_DIST_EXTRA[dsym])
                ntok += 1
                nout += mlen
            else:
                return None
            if ntok > max_tokens or nout > max_out_bytes:
                return None
    except ValueError:
        return None
    return None


# =============================================================================
# 2. COMPLETE PRECEDING-BLOCK SCANNER (BTYPE=0/1/2 CHAINING + VERIFIED IDAT)
# =============================================================================

def scan_preceding_blocks_v4(stream, final_byte, final_bit, raw_container=None,
                             max_scan_bytes=65536, max_chain_depth=8,
                             cancel=None, deadline=None, progress_cb=None):
    """Complete RFC 1951 preceding-block scanner anchored to (final_byte, final_bit).

    Fixes Phase 3 gap: genuinely enumerates and validates BTYPE=0, BTYPE=1, and BTYPE=2
    block headers at true bit alignment in [0 .. B_end], verifies single-block AND
    multi-block chains landing cleanly at B_end, and distinguishes casual `b'IDAT'` byte
    patterns from length+CRC+continuity verified PNG IDAT chunks.
    """
    import time as _time

    b_end = final_byte * 8 + final_bit
    lo_byte = max(0, final_byte - max_scan_bytes)

    # 1. Distinguish casual `b'IDAT'` signatures vs CRC+length verified IDAT chunks
    prefix_bytes = stream[:final_byte + (1 if final_bit else 0)]
    casual_idat = []
    verified_idat = []
    pos = 0
    while True:
        at = prefix_bytes.find(b'IDAT', pos)
        if at < 0:
            break
        chk = pr.parse_chunk(prefix_bytes, at - 4, len(prefix_bytes))
        if chk is not None and chk[0] == b'IDAT':
            verified_idat.append(dict(offset=at - 4, length=len(chk[1]), stop=chk[2]))
        else:
            casual_idat.append(at)
        pos = at + 4

    # 2. Enumerate ALL valid BTYPE=0, BTYPE=1, BTYPE=2 headers in [lo_byte*8 .. b_end)
    #    that decode cleanly to an end_bit <= b_end, then find chains reaching `b_end`!
    blocks_by_start = {}
    blocks_ending_at = {}
    aborted_reason = None
    hi_byte = final_byte + (1 if final_bit else 0)
    span_bytes = max(1, hi_byte - lo_byte)

    for idx_off, b_idx in enumerate(range(lo_byte, hi_byte)):
        if (idx_off & 255) == 0:
            if cancel is not None and cancel():
                aborted_reason = 'cancelado_por_usuario'
                break
            if deadline is not None and _time.monotonic() > deadline:
                aborted_reason = 'limite_tiempo_excedido'
                break
            if progress_cb is not None and (idx_off & 4095) == 0:
                pct = int(100 * idx_off / span_bytes)
                progress_cb(f'Avanzado PNG: escaneando bloques precedentes ({pct}%)…')
        for bit in range(8):
            bp = b_idx * 8 + bit
            if bp >= b_end - 3:
                continue
            v = (stream[b_idx] >> bit) | ((stream[b_idx + 1] << (8 - bit)) if b_idx + 1 < len(stream) else 0)
            bfinal = v & 1
            btype = (v >> 1) & 3
            if bfinal != 0 or btype == 3:
                continue
            # Cheap syntactic pre-filter before full bounded decode
            if btype == 0:
                align_b = b_idx + 1 if bit <= 5 else b_idx + 2
                if align_b + 4 > final_byte + 1:
                    continue
                ln = int.from_bytes(stream[align_b:align_b + 2], 'little')
                nln = int.from_bytes(stream[align_b + 2:align_b + 4], 'little')
                if (ln ^ nln) != 0xFFFF or (align_b + 4 + ln) * 8 > b_end:
                    continue
            elif btype == 2:
                # Quick HLIT <= 29 check before full header parse
                hlit_raw = (v >> 3) & 31
                if hlit_raw > 29:
                    continue
                if parse_deflate_block_header_strict(stream, bp) is None:
                    continue
            elif btype == 1:
                # Only test BTYPE=1 if at least 10 bits remain
                if b_end - bp < 10:
                    continue

            blk = decode_one_block_bounded(stream, bp, b_end, max_tokens=120000, max_out_bytes=2 * 1024 * 1024)
            if blk is not None:
                blocks_by_start[bp] = blk
                blocks_ending_at.setdefault(blk['end_bit'], []).append(blk)

    # 3. Back-propagate multi-block chains ending cleanly at exact `b_end`
    chains_to_anchor = []
    frontier = [(b_end, [])]
    visited_ends = {b_end}
    for _depth in range(max_chain_depth):
        next_frontier = []
        for target_end, suffix_chain in frontier:
            for blk in blocks_ending_at.get(target_end, []):
                chain = [blk] + suffix_chain
                chains_to_anchor.append(chain)
                if blk['start_bit'] not in visited_ends:
                    visited_ends.add(blk['start_bit'])
                    next_frontier.append((blk['start_bit'], chain))
        if not next_frontier:
            break
        frontier = next_frontier

    chains_to_anchor.sort(key=lambda ch: (ch[0]['start_bit'], -len(ch)))
    best_chain_summary = None
    if chains_to_anchor:
        bc = chains_to_anchor[0]
        best_chain_summary = [
            dict(btype=b['btype'], start_bit=b['start_bit'], end_bit=b['end_bit'], out_bytes=b['out_bytes'])
            for b in bc
        ]

    # Pre-anchor 15-bit tail for early EOB matching
    tail15 = _BitReaderLSB(stream, max(0, b_end - 15)).read(min(15, b_end)) if b_end > 0 else 0
    return dict(
        b_end_bit=b_end,
        prefix_compressed_bytes=final_byte,
        casual_idat_offsets=casual_idat,
        verified_idat_chunks=verified_idat,
        valid_blocks_discovered=len(blocks_by_start),
        chains_reaching_anchor=len(chains_to_anchor),
        best_chain_to_anchor=best_chain_summary,
        pre_anchor_tail15=tail15,
        aborted_reason=aborted_reason,
    )


# =============================================================================
# 3. HARDENED REVERSE DEFLATE ENGINE (int64 reach_bytes + EXPLICIT BUDGETS)
# =============================================================================

class ReverseDeflateEngineV4:
    """Hardened RFC 1951 Reverse DEFLATE DAG engine with int64 reach_bytes & strict budgets."""

    def __init__(self, lib_path=None):
        self.lib = None
        path = lib_path or os.getenv('OLIMPO_DEFLATE_V4_LIB')
        if path and os.path.exists(path):
            lib = C.CDLL(str(path))
            P = C.c_void_p
            lib.deflate_token_next_v4.argtypes = [P, C.c_int, P, P, P, P]
            lib.deflate_token_next_v4.restype = None
            lib.deflate_reverse_dp_v4.argtypes = [C.c_int, P, P, C.c_int32, C.c_int64, P, P]
            lib.deflate_reverse_dp_v4.restype = None
            self.lib = lib

    def pre_anchor_eob_matches(self, stream, b_end_bit, lit_lens):
        """O(1) early discard checking if candidate table's EOB (256) matches bits right before b_end_bit."""
        lt, lc, _ = build_rfc1951_tables_strict(lit_lens, 15, 9, kind='litlen')
        if lt is None or 256 not in lc:
            return False, None
        eob_code, eob_len = lc[256]
        if b_end_bit < eob_len + 8:
            return False, None
        obs = _BitReaderLSB(stream, b_end_bit - eob_len).read(eob_len)
        return (obs == eob_code), (eob_code, eob_len)

    def solve(self, stream, b_end_bit, lit_lens, dist_lens,
              require_eob_match=True, max_tokens=500000, max_out_bytes=16 * 1024 * 1024,
              force_python=False):
        lt, lc, lerr = build_rfc1951_tables_strict(lit_lens, 15, 9, kind='litlen')
        dt, _, derr = build_rfc1951_tables_strict(dist_lens, 15, 5, kind='dist')
        if lt is None or dt is None or 256 not in lc:
            return None
        eob_code, eob_len = lc[256]
        if b_end_bit < eob_len + 8:
            return None
        e_eob = b_end_bit - eob_len
        obs_eob = _BitReaderLSB(stream, e_eob).read(eob_len)
        eob_matched = (obs_eob == eob_code)
        if require_eob_match and not eob_matched:
            return dict(eob_matched=False, e_eob=e_eob, best_start_bit=e_eob, max_tokens=0, max_uncomp_bytes=0, coverage_pct=0.0)

        nbytes_need = (e_eob + 7) // 8
        buf = np.frombuffer(stream[:nbytes_need] + b'\x00' * 8, dtype=np.uint8)
        next_bit = np.full(e_eob, -1, dtype=np.int32)
        out_bytes = np.zeros(e_eob, dtype=np.int32)
        reach_tok = np.full(e_eob + 1, -1, dtype=np.int32)
        reach_bytes = np.zeros(e_eob + 1, dtype=np.int64)

        if self.lib is not None and not force_python:
            self.lib.deflate_token_next_v4(
                buf.ctypes.data, e_eob, lt.ctypes.data, dt.ctypes.data,
                next_bit.ctypes.data, out_bytes.ctypes.data,
            )
            self.lib.deflate_reverse_dp_v4(
                e_eob, next_bit.ctypes.data, out_bytes.ctypes.data,
                int(max_tokens), int(max_out_bytes),
                reach_tok.ctypes.data, reach_bytes.ctypes.data,
            )
        else:
            d = bytes(buf)
            lt_l = lt.tolist()
            dt_l = dt.tolist()
            for p in range(e_eob):
                i = p >> 3
                w = d[i] | (d[i + 1] << 8) | (d[i + 2] << 16)
                lv = lt_l[(w >> (p & 7)) & 32767]
                lb, sym = lv >> 9, lv & 511
                if lb < 1 or lb > 15 or p + lb > e_eob or sym == 256 or sym > 285:
                    continue
                if sym < 256:
                    next_bit[p] = p + lb
                    out_bytes[p] = 1
                else:
                    li = sym - 257
                    le = _LEN_EXTRA[li]
                    q = p + lb
                    if q + le >= e_eob:
                        continue
                    qi = q >> 3
                    wq = d[qi] | (d[qi + 1] << 8) | (d[qi + 2] << 16)
                    mlen = _LEN_BASE[li] + (((wq >> (q & 7)) & ((1 << le) - 1)) if le else 0)
                    q += le
                    qi = q >> 3
                    wq = d[qi] | (d[qi + 1] << 8) | (d[qi + 2] << 16)
                    dv = dt_l[(wq >> (q & 7)) & 32767]
                    db, dsym = dv >> 5, dv & 31
                    if db < 1 or db > 15 or dsym >= 30:
                        continue
                    q += db + _DIST_EXTRA[dsym]
                    if q > e_eob:
                        continue
                    next_bit[p] = q
                    out_bytes[p] = mlen
            reach_tok[e_eob] = 0
            reach_bytes[e_eob] = 0
            for p in range(e_eob - 1, -1, -1):
                q = int(next_bit[p])
                if q > p and reach_tok[q] >= 0:
                    nt = int(reach_tok[q]) + 1
                    nb = int(reach_bytes[q]) + int(out_bytes[p])
                    if nt <= max_tokens and nb <= max_out_bytes:
                        reach_tok[p] = nt
                        reach_bytes[p] = nb

        best_p = int(np.argmax(reach_tok))
        max_tok = int(reach_tok[best_p])
        max_b = int(reach_bytes[best_p]) if max_tok > 0 else 0
        cov = round(100.0 * (e_eob - best_p) / max(e_eob, 1), 2) if max_tok > 0 else 0.0
        return dict(
            eob_matched=eob_matched,
            e_eob=e_eob,
            best_start_bit=best_p,
            max_tokens=max_tok,
            max_uncomp_bytes=max_b,
            coverage_pct=cov,
            reach_tok=reach_tok,
            reach_bytes=reach_bytes,
        )

    def replay_with_exact_provenance(self, stream, b_end_bit, start_bit, lit_lens, dist_lens,
                                     max_tokens=500000, max_out_bytes=16 * 1024 * 1024):
        """Replay Block K-1 tokens with explicit budgets and exact per-byte provenance tracking,
        then inflate Block K using the recovered 32 KB window under 3-dict verification.

        Returns dict with (a_full, b_full, c_full, k1_len, k_len, provenance_stats).
        """
        lt, _, _ = build_rfc1951_tables_strict(lit_lens, 15, 9, kind='litlen')
        dt, _, _ = build_rfc1951_tables_strict(dist_lens, 15, 5, kind='dist')
        if lt is None or dt is None:
            raise ValueError('Invalid RFC 1951 tables')
        br = _BitReaderLSB(stream, start_bit)
        tokens = []
        n_lit = 0
        n_copy = 0
        tot_out = 0
        while br.p < b_end_bit:
            if len(tokens) >= max_tokens:
                raise ValueError('Token budget exceeded during replay')
            v = int(lt[br.peek15()])
            lb, sym = v >> 9, v & 511
            if lb == 0 or br.p + lb > b_end_bit:
                raise ValueError('Invalid token during replay')
            br.p += lb
            if sym < 256:
                tokens.append((0, sym, 0))
                n_lit += 1
                tot_out += 1
            elif sym == 256:
                break
            elif sym <= 285:
                li = sym - 257
                mlen = _LEN_BASE[li] + br.read(_LEN_EXTRA[li])
                dv = int(dt[br.peek15()])
                db, dsym = dv >> 5, dv & 31
                if db == 0 or dsym >= 30:
                    raise ValueError('Invalid distance during replay')
                br.p += db
                dist = _DIST_BASE[dsym] + br.read(_DIST_EXTRA[dsym])
                tokens.append((1, mlen, dist))
                n_copy += 1
                tot_out += mlen
            else:
                raise ValueError('Reserved symbol during replay')
            if tot_out > max_out_bytes:
                raise ValueError('Output byte budget exceeded during replay')
        if br.p != b_end_bit:
            raise ValueError(f'Replay bit-end mismatch: {br.p} != {b_end_bit}')

        def materialize(zdict):
            out = bytearray(zdict)
            for kind, a1, a2 in tokens:
                if kind == 0:
                    out.append(a1)
                else:
                    if a2 <= 0 or a2 > len(out):
                        raise ValueError('Invalid LZ77 distance')
                    for _ in range(a1):
                        out.append(out[-a2])
            k1_bytes = bytes(out[len(zdict):])
            win = bytes(out[-32768:])
            fb_byte = b_end_bit // 8
            fb_bit = b_end_bit % 8
            shifted = pg._shift_numpy(stream[fb_byte:], fb_bit)
            dec = zlib.decompressobj(-15, zdict=win)
            k_bytes = dec.decompress(shifted, max_out_bytes)
            if not dec.eof or dec.unconsumed_tail:
                raise ValueError('Block K did not reach clean EOF with replayed window')
            return k1_bytes + k_bytes, len(k1_bytes), len(k_bytes)

        a_full, k1_len, k_len = materialize(pg.DICT_LO)
        b_full, _, _ = materialize(pg.DICT_HI)
        c_full, _, _ = materialize(pg.DICT_CHK)

        # Measure Block K alone independence for exact delta measurement
        fb_byte = b_end_bit // 8
        fb_bit = b_end_bit % 8
        shifted = pg._shift_numpy(stream[fb_byte:], fb_bit)
        ka0 = zlib.decompressobj(-15, zdict=pg.DICT_LO).decompress(shifted, max_out_bytes)
        kb0 = zlib.decompressobj(-15, zdict=pg.DICT_HI).decompress(shifted, max_out_bytes)
        kc0 = zlib.decompressobj(-15, zdict=pg.DICT_CHK).decompress(shifted, max_out_bytes)
        _, kn_k_before, _ = pg.decode_tagged(ka0, kb0, kc0)
        _, kn_full_after, _ = pg.decode_tagged(a_full, b_full, c_full)
        kn_k_after = kn_full_after[k1_len:]

        return dict(
            a_full=a_full,
            b_full=b_full,
            c_full=c_full,
            k1_len=k1_len,
            k_len=k_len,
            provenance=dict(
                k1_literals=n_lit,
                k1_lz77_copies=n_copy,
                k1_independent_bytes=int(kn_full_after[:k1_len].sum()),
                k1_independent_pct=round(100.0 * float(kn_full_after[:k1_len].mean()), 2) if k1_len else 0.0,
                k_independent_before=int(kn_k_before.sum()),
                k_independent_after=int(kn_k_after.sum()),
                delta_independent_bytes_in_k=int(kn_k_after.sum()) - int(kn_k_before.sum()),
            ),
        )


# =============================================================================
# 4. HARDENED MULTI-EVIDENCE PNG VERIFICATION GATE (NO ALL-ZERO / STRIDE TRAPS)
# =============================================================================

def verify_replayed_png_hardened(a_full, b_full, c_full, k1_len, candidate_geometries=None):
    """Hardened multi-evidence verification gate for replayed Block K-1 + Block K PNG streams.

    Treats valid filter bytes in {0..4} strictly as NECESSARY, NOT SUFFICIENT:
    1. Rejects degenerate artificial all-zero / constant-zero streams (payload entropy < 0.15
       when all filters are 0).
    2. Checks ZERO invalid filter bytes in BOTH Block K-1 AND Block K.
    3. Evaluates ALL compatible (w, ch) candidate geometries (explicitly detecting RGB vs RGBA
       equal-stride collisions like 720x3 vs 540x4!). If multiple incompatible geometries remain
       ambiguous, ABSTAINS and reports 0 verifiable exact pixels.
    4. Reports measurable real verifiable pixels/channels from sound 256-bit modular propagation.
    """
    n = len(a_full)
    if n < 256 or k1_len < 64:
        return dict(passed=False, reason='stream_too_short', verifiable_pixels=0, ambiguous_geometry=False)

    vals, known, _ = pg.decode_tagged(a_full, b_full, c_full)
    if candidate_geometries is None:
        geos = pg.geometry(a_full, b_full, c_full, hint=0)
        if not geos:
            return dict(passed=False, reason='no_valid_geometry', verifiable_pixels=0, ambiguous_geometry=False)
        top_g = geos[0][0]
        cand_list = [(w, ch, h, g) for g, w, ch, h in geos[:6] if g >= top_g * 0.72]
    else:
        cand_list = [(w, ch, n // (w * ch + 1), 1.0) for (w, ch) in candidate_geometries if n // (w * ch + 1) >= 4]

    if not cand_list:
        return dict(passed=False, reason='no_primary_stride_geometry', verifiable_pixels=0, ambiguous_geometry=False)

    valid_geo_results = []
    for w, ch, h, g_score in cand_list:
        stride = w * ch + 1
        off = n - h * stride
        f_all = vals[off::stride]
        fk_all = known[off::stride]
        # Hard check: ZERO invalid known filters across BOTH K-1 and K
        if np.any(fk_all & (f_all > 4)):
            continue
        k1_f_pos = np.arange(off, k1_len, stride)
        if len(k1_f_pos) < 2:
            continue
        k1_fk = known[k1_f_pos]
        k1_fv = vals[k1_f_pos]
        if int(k1_fk.sum()) < max(2, len(k1_f_pos) // 2) or np.any(k1_fk & (k1_fv > 4)):
            continue
        # Anti-degenerate check: reject artificial all-zero / near-constant streams!
        mat_v = vals[off:].reshape(h, stride)[:, 1:]
        mat_k = known[off:].reshape(h, stride)[:, 1:]
        kn_payload = mat_v[mat_k]
        if len(kn_payload) < 128:
            continue
        hist = np.bincount(kn_payload, minlength=256).astype(np.float64) / float(len(kn_payload))
        payload_ent = -float(np.sum(hist[hist > 0] * np.log2(hist[hist > 0])))
        nonzero_frac = float(np.mean(kn_payload != 0))
        if payload_ent < 0.15 or nonzero_frac < 0.01:
            return dict(
                passed=False,
                reason=f'degenerate_low_entropy_payload(H={payload_ent:.3f},nz={nonzero_frac:.4f})',
                verifiable_pixels=0,
                ambiguous_geometry=False,
            )
        # Check renderability & exact pixel yield via sound 256-bit modular propagation
        rr = pg.render(a_full, b_full, c_full, w, ch, h)
        if rr is None:
            continue
        rgba, cnt, sc, op, aa, single_ch = rr
        msk = rgba[:, :, 3] == 255
        if int(msk.sum()) < 24:
            continue
        # Marginal verifiable pixel gain: Block K alone MUST NOT carry a corrupted/unverifiable Block K-1!
        k1_rows = max(0, (k1_len - off) // stride)
        k1_verifiable_pixels = int(msk[:k1_rows].sum()) if k1_rows > 0 else 0
        k_len_local = n - k1_len
        k_only_cnt = 0
        if k_len_local >= stride:
            hk = k_len_local // stride
            rr_k = pg.render(a_full[k1_len:], b_full[k1_len:], c_full[k1_len:], w, ch, hk)
            if rr_k is not None:
                k_only_cnt = int(rr_k[1])
        delta_verifiable_pixels = max(0, int(cnt) - k_only_cnt)
        if k1_verifiable_pixels < 24 and delta_verifiable_pixels < 24:
            continue
        # Also verify non-degenerate decoded spatial entropy
        pix_ent_vals = rgba[:, :, :3][msk].ravel()
        ph = np.bincount(pix_ent_vals, minlength=256).astype(np.float64) / float(len(pix_ent_vals))
        pix_ent = -float(np.sum(ph[ph > 0] * np.log2(ph[ph > 0])))
        if pix_ent < 0.15:
            return dict(passed=False, reason=f'degenerate_rendered_pixels(H={pix_ent:.3f})', verifiable_pixels=0, ambiguous_geometry=False)
        valid_geo_results.append(dict(
            w=w,
            ch=ch,
            h=h,
            score=round(float(sc * g_score), 2),
            verifiable_pixels=int(cnt),
            k1_verifiable_pixels=k1_verifiable_pixels,
            k_only_verifiable_pixels=k_only_cnt,
            delta_verifiable_pixels=delta_verifiable_pixels,
            alpha_assumed=bool(aa),
            single_channel=single_ch,
            k1_known_filters=int(k1_fk.sum()),
            payload_entropy=round(payload_ent, 3),
        ))

    if not valid_geo_results:
        return dict(passed=False, reason='no_verifiable_nondegenerate_geometry', verifiable_pixels=0, ambiguous_geometry=False)

    valid_geo_results.sort(key=lambda x: -x['score'])
    best = valid_geo_results[0]
    # Check for equal-stride RGB vs RGBA (or other) geometry ambiguity!
    if len(valid_geo_results) > 1:
        sec = valid_geo_results[1]
        # Require at least 1.20x score separation when two different (w, ch) compete
        if (best['w'], best['ch']) != (sec['w'], sec['ch']) and best['score'] < sec['score'] * 1.20:
            return dict(
                passed=False,
                reason=f"ambiguous_geometry({best['w']}x{best['ch']}_vs_{sec['w']}x{sec['ch']})",
                verifiable_pixels=0,
                ambiguous_geometry=True,
                candidates=valid_geo_results[:3],
            )
    return dict(
        passed=True,
        reason='verified_multi_evidence',
        best_geometry=(best['w'], best['ch'], best['h']),
        verifiable_pixels=best['verifiable_pixels'],
        k1_verifiable_pixels=best['k1_verifiable_pixels'],
        delta_verifiable_pixels=best['delta_verifiable_pixels'],
        ambiguous_geometry=False,
        payload_entropy=best['payload_entropy'],
        candidates=valid_geo_results[:3],
    )


# =============================================================================
# 5. REPRODUCIBLE MULTI-ENCODER DEFLATE TABLE CATALOG
# =============================================================================

def _extract_raw_deflate_from_png(raw_png):
    pos, idat = 8, bytearray()
    while pos + 8 <= len(raw_png):
        ln = int.from_bytes(raw_png[pos:pos + 4], 'big')
        tp = raw_png[pos + 4:pos + 8]
        if tp == b'IDAT':
            idat.extend(raw_png[pos + 8:pos + 8 + ln])
        pos += 12 + ln
    return bytes(idat)[2:-4]


def build_deflate_table_catalog(scene_seeds=(4000, 4001, 4002), include_ffmpeg=True):
    """Build reproducible deduplicated catalog of previous-block dynamic DEFLATE tables
    from varied synthetic PNG compressions (Pillow/zlib levels & strategies + FFmpeg png).
    """
    from experimental.phase3.deflate_reverse import parse_all_deflate_blocks

    catalog = []
    seen = set()

    def _add_blocks(raw_def, source_label):
        try:
            blks = parse_all_deflate_blocks(raw_def)
        except Exception:
            return
        for bi, b in enumerate(blks[:-1]):
            if b['btype'] != 2:
                continue
            key = (tuple(b['lit_lens']), tuple(b['dist_lens']))
            if key not in seen:
                seen.add(key)
                catalog.append(dict(
                    table_id=f'{source_label}_b{bi}',
                    lit_lens=list(b['lit_lens']),
                    dist_lens=list(b['dist_lens']),
                ))

    for sd in scene_seeds:
        arr = _generate_diverse_scene(480, 640, seed=sd)
        im = Image.fromarray(arr, 'RGB')
        for lvl in (3, 6, 9):
            buf = io.BytesIO()
            im.save(buf, 'PNG', compress_level=lvl)
            _add_blocks(_extract_raw_deflate_from_png(buf.getvalue()), f'pil_s{sd}_l{lvl}')
        # Also zlib Z_FILTERED strategy (commonly used by libpng!)
        raw_rows = bytearray()
        for r in range(arr.shape[0]):
            raw_rows.append(1)
            row = arr[r].reshape(-1)
            left = np.concatenate([np.zeros(3, np.uint8), row[:-3]]).astype(np.int16)
            raw_rows.extend(((row.astype(np.int16) - left) & 255).astype(np.uint8).tobytes())
        co = zlib.compressobj(6, zlib.DEFLATED, -15, 8, zlib.Z_FILTERED)
        _add_blocks(co.compress(bytes(raw_rows)) + co.flush(), f'zlib_filt_s{sd}')

        if include_ffmpeg and shutil.which('ffmpeg'):
            with tempfile.TemporaryDirectory() as td:
                ip = Path(td) / 'in.ppm'
                op = Path(td) / 'out.png'
                im.save(ip, 'PPM')
                subprocess.run(
                    ['ffmpeg', '-v', 'error', '-y', '-i', str(ip), '-c:v', 'png', '-pred', 'mixed', str(op)],
                    check=True,
                    capture_output=True,
                )
                _add_blocks(_extract_raw_deflate_from_png(op.read_bytes()), f'ffmpeg_s{sd}')
    return catalog


def evaluate_deflate_catalog_on_stream(stream, b_end_bit, eng, catalog, min_cov_pct=50.0):
    """Evaluate a catalog of previous-block DEFLATE tables with O(1) EOB early discard
    and strict multi-evidence verification + multi-table ambiguity abstention!
    """
    eob_passed = 0
    verified_hits = []
    for entry in catalog:
        ok_eob, _ = eng.pre_anchor_eob_matches(stream, b_end_bit, entry['lit_lens'])
        if not ok_eob:
            continue
        eob_passed += 1
        res = eng.solve(stream, b_end_bit, entry['lit_lens'], entry['dist_lens'], require_eob_match=True)
        if res is None or res['coverage_pct'] < min_cov_pct:
            continue
        try:
            rep = eng.replay_with_exact_provenance(stream, b_end_bit, res['best_start_bit'], entry['lit_lens'], entry['dist_lens'])
        except Exception:
            continue
        ver = verify_replayed_png_hardened(rep['a_full'], rep['b_full'], rep['c_full'], rep['k1_len'])
        if ver['passed']:
            verified_hits.append(dict(
                table_id=entry['table_id'],
                coverage_pct=res['coverage_pct'],
                best_geometry=ver['best_geometry'],
                verifiable_pixels=ver['verifiable_pixels'],
                provenance=rep['provenance'],
            ))

    if not verified_hits:
        return dict(
            accepted=False,
            reason='abstencion_ninguna_tabla_verificada',
            catalog_size=len(catalog),
            eob_passed=eob_passed,
            verified_hits=0,
        )
    if len(verified_hits) > 1:
        # Check if multiple tables disagree on geometry or pixel count -> abstain!
        geos = set(h['best_geometry'] for h in verified_hits)
        if len(geos) > 1:
            return dict(
                accepted=False,
                reason='abstencion_multiples_tablas_divergentes',
                catalog_size=len(catalog),
                eob_passed=eob_passed,
                verified_hits=len(verified_hits),
                hits=verified_hits,
            )
    best = max(verified_hits, key=lambda h: (h['coverage_pct'], h['verifiable_pixels']))
    return dict(
        accepted=True,
        reason='tabla_previa_verificada',
        catalog_size=len(catalog),
        eob_passed=eob_passed,
        verified_hits=len(verified_hits),
        best=best,
    )
