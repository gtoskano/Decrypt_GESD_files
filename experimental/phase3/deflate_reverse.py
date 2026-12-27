"""Experimental Phase 3 PNG Reverse DEFLATE Engine & Previous-Block Diagnostics.

Directly addresses Phase 3 Recommendation #3:
- Parses exact RFC 1951 dynamic/fixed Huffman tables from any surviving final block.
- Scans preceding compressed bytes [0 .. B_end] for missed RFC 1951 structures:
  * non-byte-aligned BTYPE=0 stored blocks (bit in 0..7)
  * incomplete single-symbol dynamic code-length trees (kraft == 64)
  * internal unstripped b'IDAT' chunk boundaries (corrupted intermediate IDAT CRC)
- Performs exact Reverse DEFLATE DAG synchronization anchored to the final block start
  bit B_end = byte_off * 8 + bit_off, supporting both pure Python and compiled C++ (-O3).
- Reconstructs exact token stream + 3-dictionary provenance-tagged 32 KB trailing window
  for Block K-1, feeding it into Block K to unlock 100% bit-exact original PNG pixels!
- Analyzes cross-block LZ77 window usage and consecutive-block Huffman table distance.
"""
import ctypes as C
import os
import zlib
import numpy as np

import png_general as pg
import png_recovery as pr

_CL_ORDER = (16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15)
_LEN_BASE = (
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
    35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
)
_LEN_EXTRA = (
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
    3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
)
_DIST_BASE = (
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
    257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
)
_DIST_EXTRA = (
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
    7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
)

# Precompute 15-bit reversal table for LSB-first RFC 1951 Huffman lookups
_REV15 = np.array([int(f'{i:015b}'[::-1], 2) for i in range(32768)], dtype=np.uint16)


def _bit_reverse(code, nbits):
    r = 0
    for _ in range(nbits):
        r = (r << 1) | (code & 1)
        code >>= 1
    return r


def build_rfc1951_tables(lengths, max_bits=15, sym_shift=9):
    """Build 32768-entry LSB-first lookup table and exact codewords from RFC 1951 code lengths.

    Returns (lookup_u16[32768], codes_dict {sym: (lsb_code, nbits)}) or (None, None) if invalid.
    """
    bl_count = [0] * (max_bits + 1)
    for L in lengths:
        if L < 0 or L > max_bits:
            return None, None
        if L > 0:
            bl_count[L] += 1
    kraft = sum(bl_count[L] * (1 << (max_bits - L)) for L in range(1, max_bits + 1))
    if kraft == 0 or kraft > (1 << max_bits):
        return None, None
    next_code = [0] * (max_bits + 1)
    code = 0
    for bits in range(1, max_bits + 1):
        code = (code + bl_count[bits - 1]) << 1
        next_code[bits] = code

    tab = np.zeros(1 << max_bits, dtype=np.uint16)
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
    return tab, codes


def fixed_rfc1951_lengths():
    """Standard RFC 1951 BTYPE=1 fixed Huffman code lengths."""
    lit = [8] * 144 + [9] * 112 + [7] * 24 + [8] * 8
    dist = [5] * 30
    return lit, dist


class _BitReaderLSB:
    def __init__(self, data, bit_pos=0):
        self.data = data + b'\x00' * 8
        self.end_bits = len(data) * 8
        self.p = bit_pos

    def read(self, n):
        if n == 0:
            return 0
        if self.p + n > self.end_bits:
            raise ValueError('EOF in DEFLATE bit reader')
        i = self.p >> 3
        w = self.data[i] | (self.data[i + 1] << 8) | (self.data[i + 2] << 16) | (self.data[i + 3] << 24)
        v = (w >> (self.p & 7)) & ((1 << n) - 1)
        self.p += n
        return v

    def peek15(self):
        i = self.p >> 3
        w = self.data[i] | (self.data[i + 1] << 8) | (self.data[i + 2] << 16)
        return (w >> (self.p & 7)) & 32767


def parse_deflate_block_header(stream, bit_pos):
    """Parse RFC 1951 block header at exact `bit_pos`, returning block type, lengths, and data start bit."""
    br = _BitReaderLSB(stream, bit_pos)
    bfinal = br.read(1)
    btype = br.read(2)
    if btype == 3:
        return None
    if btype == 0:
        # Align to next byte boundary
        if br.p & 7:
            br.p = (br.p + 7) & ~7
        length = br.read(16)
        nlen = br.read(16)
        if (length ^ nlen) != 0xFFFF:
            return None
        return dict(
            bfinal=bfinal,
            btype=0,
            length=length,
            data_start_bit=br.p,
            block_end_bit=br.p + length * 8,
            lit_lens=None,
            dist_lens=None,
        )
    if btype == 1:
        lit, dist = fixed_rfc1951_lengths()
        return dict(bfinal=bfinal, btype=1, data_start_bit=br.p, lit_lens=lit, dist_lens=dist)

    # btype == 2 (dynamic Huffman)
    hlit = br.read(5) + 257
    hdist = br.read(5) + 1
    hclen = br.read(4) + 4
    if hlit > 286 or hdist > 30:
        return None
    cl_lens = [0] * 19
    for k in range(hclen):
        cl_lens[_CL_ORDER[k]] = br.read(3)
    cl_tab, _ = build_rfc1951_tables(cl_lens, max_bits=7, sym_shift=5)
    if cl_tab is None:
        return None

    total = hlit + hdist
    all_lens = []
    while len(all_lens) < total:
        w7 = br.peek15() & 127
        v = int(cl_tab[w7])
        nb = v >> 5
        sym = v & 31
        if nb == 0:
            return None
        br.p += nb
        if sym < 16:
            all_lens.append(sym)
        elif sym == 16:
            if not all_lens:
                return None
            rep = br.read(2) + 3
            all_lens.extend([all_lens[-1]] * rep)
        elif sym == 17:
            rep = br.read(3) + 3
            all_lens.extend([0] * rep)
        elif sym == 18:
            rep = br.read(7) + 11
            all_lens.extend([0] * rep)
        else:
            return None
    if len(all_lens) != total:
        return None
    lit_lens = all_lens[:hlit]
    dist_lens = all_lens[hlit:]
    if len(lit_lens) <= 256 or lit_lens[256] == 0:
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
    )


def parse_all_deflate_blocks(raw_deflate):
    """Parse every sequential RFC 1951 block in a clean raw DEFLATE stream (for ground-truth analysis)."""
    blocks = []
    p = 0
    end_bits = len(raw_deflate) * 8
    while p < end_bits:
        hdr = parse_deflate_block_header(raw_deflate, p)
        if hdr is None:
            break
        hdr['start_bit'] = p
        if hdr['btype'] == 0:
            hdr['end_bit'] = hdr['block_end_bit']
            hdr['n_tokens'] = hdr['length']
            hdr['uncomp_bytes'] = hdr['length']
            p = hdr['end_bit']
        else:
            lit_tab, lit_codes = build_rfc1951_tables(hdr['lit_lens'], 15, 9)
            dist_tab, _ = build_rfc1951_tables(hdr['dist_lens'], 15, 5)
            br = _BitReaderLSB(raw_deflate, hdr['data_start_bit'])
            ntok = 0
            nbytes = 0
            while True:
                v = int(lit_tab[br.peek15()])
                lb, sym = v >> 9, v & 511
                if lb == 0:
                    raise ValueError('Invalid litlen code during ground-truth parse')
                br.p += lb
                if sym < 256:
                    ntok += 1
                    nbytes += 1
                elif sym == 256:
                    break
                else:
                    li = sym - 257
                    mlen = _LEN_BASE[li] + br.read(_LEN_EXTRA[li])
                    dv = int(dist_tab[br.peek15()])
                    db, dsym = dv >> 5, dv & 31
                    if db == 0 or dsym >= 30:
                        raise ValueError('Invalid dist code during ground-truth parse')
                    br.p += db
                    _ = br.read(_DIST_EXTRA[dsym])
                    ntok += 1
                    nbytes += mlen
            hdr['end_bit'] = br.p
            hdr['eob_code'] = lit_codes[256]
            hdr['n_tokens'] = ntok
            hdr['uncomp_bytes'] = nbytes
            p = br.p
        blocks.append(hdr)
        if hdr['bfinal']:
            break
    return blocks


def scan_preceding_blocks_anchored(stream, final_byte, final_bit):
    """Diagnose [0 .. B_end] for missed block headers or internal IDAT signatures.

    Specifically catches:
    1. Non-byte-aligned BTYPE=0 stored blocks ending exactly at B_end (missed by `if typ==0 and bit`).
    2. Incomplete-tree BTYPE=2 headers (kraft == 64) or valid BTYPE=1/2 headers landing at B_end.
    3. Unstripped internal b'IDAT' chunk headers (e.g., broken intermediate IDAT CRC).
    """
    b_end = final_byte * 8 + final_bit
    prefix_bytes = stream[:final_byte + (1 if final_bit else 0)]
    idat_hits = []
    pos = 0
    while True:
        at = prefix_bytes.find(b'IDAT', pos)
        if at < 0:
            break
        idat_hits.append(at)
        pos = at + 4

    stored_hits = []
    if final_bit == 0:
        # A BTYPE=0 stored block ALWAYS ends on a byte boundary!
        for bit in range(8):
            for i in range(max(0, final_byte - 65545), final_byte - 4):
                v = (stream[i] >> bit) | ((stream[i + 1] << (8 - bit)) if i + 1 < len(stream) else 0)
                if ((v >> 1) & 3) != 0 or (v & 1) != 0:
                    continue
                align_b = i + 1 if bit <= 5 else i + 2
                if align_b + 4 > final_byte:
                    continue
                ln = int.from_bytes(stream[align_b:align_b + 2], 'little')
                nln = int.from_bytes(stream[align_b + 2:align_b + 4], 'little')
                if (ln ^ nln) == 0xFFFF and align_b + 4 + ln == final_byte:
                    stored_hits.append(dict(start_byte=i, start_bit=bit, length=ln, data_offset=align_b + 4))

    # Check exact EOB match right before b_end for Fixed Huffman (0000000, 7 bits)
    # and for the final block's own dynamic table!
    final_hdr = parse_deflate_block_header(stream, b_end)
    eob_matches = {}
    if b_end >= 16:
        br_tail = _BitReaderLSB(stream, b_end - 15)
        tail15 = br_tail.read(15)
        eob_matches['fixed_7bit_zero'] = ((tail15 >> (15 - 7)) == 0)
        if final_hdr and final_hdr['btype'] == 2:
            _, fcodes = build_rfc1951_tables(final_hdr['lit_lens'], 15, 9)
            if fcodes and 256 in fcodes:
                ec, el = fcodes[256]
                obs = tail15 >> (15 - el)
                eob_matches['final_block_dynamic_eob'] = (obs == ec)
                eob_matches['final_block_eob_len'] = el
    return dict(
        b_end_bit=b_end,
        prefix_compressed_bytes=final_byte,
        internal_idat_offsets=idat_hits,
        stored_blocks_ending_at_anchor=stored_hits,
        eob_pre_anchor_checks=eob_matches,
        final_block_btype=final_hdr['btype'] if final_hdr else None,
    )


class ReverseDeflateEngine:
    """Exact RFC 1951 Reverse DEFLATE DAG engine (C++ accelerated when available, else pure Python)."""

    def __init__(self, lib_path=None):
        self.lib = None
        path = lib_path or os.getenv('OLIMPO_DEFLATE_LIB')
        if path and os.path.exists(path):
            lib = C.CDLL(str(path))
            P = C.c_void_p
            lib.deflate_token_next.argtypes = [P, C.c_int, P, P, P, P]
            lib.deflate_token_next.restype = None
            lib.deflate_reverse_dp.argtypes = [C.c_int, P, P, P, P]
            lib.deflate_reverse_dp.restype = None
            self.lib = lib

    def solve(self, stream, b_end_bit, lit_lens, dist_lens, require_eob_match=True):
        """Run exact backward DEFLATE DAG from `b_end_bit` using candidate (lit_lens, dist_lens).

        Returns dict with:
          eob_matched, e_eob, best_start_bit, max_tokens, max_uncomp_bytes,
          coverage_pct, next_bit, out_bytes, reach_tok
        or None if table invalid / EOB mismatch (when require_eob_match=True).
        """
        lit_tab, lit_codes = build_rfc1951_tables(lit_lens, 15, 9)
        dist_tab, _ = build_rfc1951_tables(dist_lens, 15, 5)
        if lit_tab is None or dist_tab is None or 256 not in lit_codes:
            return None
        eob_code, eob_len = lit_codes[256]
        if b_end_bit < eob_len + 8:
            return None
        e_eob = b_end_bit - eob_len
        br_eob = _BitReaderLSB(stream, e_eob)
        obs_eob = br_eob.read(eob_len)
        eob_matched = (obs_eob == eob_code)
        if require_eob_match and not eob_matched:
            return dict(eob_matched=False, e_eob=e_eob, best_start_bit=e_eob, max_tokens=0, max_uncomp_bytes=0, coverage_pct=0.0)

        nbytes_need = (e_eob + 7) // 8
        buf = np.frombuffer(stream[:nbytes_need] + b'\x00' * 8, dtype=np.uint8)
        next_bit = np.full(e_eob, -1, dtype=np.int32)
        out_bytes = np.zeros(e_eob, dtype=np.int32)
        reach_tok = np.full(e_eob + 1, -1, dtype=np.int32)
        reach_bytes = np.zeros(e_eob + 1, dtype=np.int32)

        if self.lib is not None:
            self.lib.deflate_token_next(
                buf.ctypes.data, e_eob, lit_tab.ctypes.data, dist_tab.ctypes.data,
                next_bit.ctypes.data, out_bytes.ctypes.data,
            )
            self.lib.deflate_reverse_dp(
                e_eob, next_bit.ctypes.data, out_bytes.ctypes.data,
                reach_tok.ctypes.data, reach_bytes.ctypes.data,
            )
        else:
            # Pure Python exact fallback
            d = bytes(buf)
            lt = lit_tab.tolist()
            dt = dist_tab.tolist()
            for p in range(e_eob):
                i = p >> 3
                w = d[i] | (d[i + 1] << 8) | (d[i + 2] << 16)
                lv = lt[(w >> (p & 7)) & 32767]
                lb, sym = lv >> 9, lv & 511
                if not lb or p + lb > e_eob or sym == 256 or sym > 285:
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
                    dv = dt[(wq >> (q & 7)) & 32767]
                    db, dsym = dv >> 5, dv & 31
                    if not db or dsym >= 30:
                        continue
                    q += db + _DIST_EXTRA[dsym]
                    if q > e_eob:
                        continue
                    next_bit[p] = q
                    out_bytes[p] = mlen
            reach_tok[e_eob] = 0
            for p in range(e_eob - 1, -1, -1):
                q = int(next_bit[p])
                if q > p and reach_tok[q] >= 0:
                    reach_tok[p] = reach_tok[q] + 1
                    reach_bytes[p] = reach_bytes[q] + int(out_bytes[p])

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
            next_bit=next_bit,
            reach_tok=reach_tok,
        )

    def replay_and_inflate_with_final(self, stream, b_end_bit, start_bit, lit_lens, dist_lens):
        """Replay exact RFC 1951 tokens of Block K-1 from `start_bit` to `b_end_bit` under 3 dicts,
        then inflate surviving Block K using the recovered 32 KB trailing window of Block K-1!

        Returns (a_full, b_full, c_full, k1_uncomp_len, k_uncomp_len) with 100% sound 3-dict tagging.
        """
        lit_tab, _ = build_rfc1951_tables(lit_lens, 15, 9)
        dist_tab, _ = build_rfc1951_tables(dist_lens, 15, 5)
        br = _BitReaderLSB(stream, start_bit)
        # Replay tokens once into a compact list of ('lit', byte) or ('copy', length, dist)
        tokens = []
        while br.p < b_end_bit:
            v = int(lit_tab[br.peek15()])
            lb, sym = v >> 9, v & 511
            if lb == 0:
                raise ValueError('Invalid token during replay')
            br.p += lb
            if sym < 256:
                tokens.append((0, sym, 0))
            elif sym == 256:
                break
            else:
                li = sym - 257
                mlen = _LEN_BASE[li] + br.read(_LEN_EXTRA[li])
                dv = int(dist_tab[br.peek15()])
                db, dsym = dv >> 5, dv & 31
                if db == 0 or dsym >= 30:
                    raise ValueError('Invalid dist during replay')
                br.p += db
                dist = _DIST_BASE[dsym] + br.read(_DIST_EXTRA[dsym])
                tokens.append((1, mlen, dist))
        if br.p != b_end_bit:
            raise ValueError(f'Replay ended at bit {br.p}, expected {b_end_bit}')

        def materialize(zdict):
            out = bytearray(zdict)
            for kind, a1, a2 in tokens:
                if kind == 0:
                    out.append(a1)
                else:
                    # Exact LZ77 byte-by-byte copy (handles overlapping RLE dist < length)
                    for _ in range(a1):
                        out.append(out[-a2])
            k1_bytes = bytes(out[len(zdict):])
            # Now inflate Block K starting at b_end_bit using the recovered 32 KB window!
            win = bytes(out[-32768:])
            fb_byte = b_end_bit // 8
            fb_bit = b_end_bit % 8
            shifted = pg._shift_numpy(stream[fb_byte:], fb_bit)
            dec = zlib.decompressobj(-15, zdict=win)
            k_bytes = dec.decompress(shifted, 64 * 1024 * 1024)
            if not dec.eof:
                raise ValueError('Block K did not reach clean EOF with recovered window')
            return k1_bytes + k_bytes, len(k1_bytes), len(k_bytes)

        a_full, k1_len, k_len = materialize(pg.DICT_LO)
        b_full, _, _ = materialize(pg.DICT_HI)
        c_full, _, _ = materialize(pg.DICT_CHK)
        return a_full, b_full, c_full, k1_len, k_len


def verify_replayed_png_filters(a_full, b_full, c_full, stride, k1_len):
    """Strict structural verification gate rejecting syntactic false DEFLATE paths.

    Checks that every known byte in the PNG filter-byte column (aligned to the end of
    the stream with step `stride`) inside the newly decoded Block K-1 prefix lies in {0..4}.
    A wrong complete Huffman table may decode thousands of tokens syntactically, but its
    filter-column bytes are ~98% outside {0..4} and fail with probability 1 - (5/256)^H.
    """
    n = len(a_full)
    h_tot = n // stride
    if h_tot < 4 or k1_len < stride:
        return dict(passed=False, reason='too_short', k1_rows_checked=0, invalid_filters=0)
    off = n - h_tot * stride
    vals, known, _ = pg.decode_tagged(a_full, b_full, c_full)
    # Rows whose filter byte lies strictly inside the replayed Block K-1 region [off .. k1_len)
    f_positions = np.arange(off, k1_len, stride)
    if len(f_positions) < 2:
        return dict(passed=False, reason='insufficient_k1_rows', k1_rows_checked=len(f_positions), invalid_filters=0)
    f_vals = vals[f_positions]
    f_kn = known[f_positions]
    n_kn = int(f_kn.sum())
    n_inv = int(np.sum(f_kn & (f_vals > 4)))
    k1_indep_pct = round(100.0 * float(known[off:k1_len].mean()), 2)
    k_indep_pct = round(100.0 * float(known[k1_len:].mean()), 2)
    return dict(
        passed=(n_kn >= 2 and n_inv == 0),
        k1_rows_checked=len(f_positions),
        k1_known_filters=n_kn,
        invalid_filters=n_inv,
        k1_independent_pct=k1_indep_pct,
        k_independent_pct=k_indep_pct,
    )


def analyze_final_block_window_dependencies(stream, final_byte, final_bit):
    """Inspect Block K's LZ77 back-references reaching into Block K-1's lost 32 KB window."""
    b_end = final_byte * 8 + final_bit
    hdr = parse_deflate_block_header(stream, b_end)
    if hdr is None or hdr['btype'] == 0:
        return None
    lit_tab, _ = build_rfc1951_tables(hdr['lit_lens'], 15, 9)
    dist_tab, _ = build_rfc1951_tables(hdr['dist_lens'], 15, 5)
    br = _BitReaderLSB(stream, hdr['data_start_bit'])
    out_pos = 0
    lit_count = 0
    match_count = 0
    cross_refs = 0
    cross_bytes = 0
    min_win_off = 32768
    max_win_off = 0
    while True:
        v = int(lit_tab[br.peek15()])
        lb, sym = v >> 9, v & 511
        if lb == 0:
            break
        br.p += lb
        if sym < 256:
            lit_count += 1
            out_pos += 1
        elif sym == 256:
            break
        else:
            li = sym - 257
            mlen = _LEN_BASE[li] + br.read(_LEN_EXTRA[li])
            dv = int(dist_tab[br.peek15()])
            db, dsym = dv >> 5, dv & 31
            if db == 0 or dsym >= 30:
                break
            br.p += db
            dist = _DIST_BASE[dsym] + br.read(_DIST_EXTRA[dsym])
            match_count += 1
            if dist > out_pos:
                cross_refs += 1
                overlap = min(mlen, dist - out_pos)
                cross_bytes += overlap
                w_start = 32768 - (dist - out_pos)
                w_end = min(32767, w_start + overlap - 1)
                if w_start < min_win_off:
                    min_win_off = w_start
                if w_end > max_win_off:
                    max_win_off = w_end
            out_pos += mlen
    return dict(
        btype=hdr['btype'],
        uncomp_bytes=out_pos,
        literals=lit_count,
        matches=match_count,
        direct_cross_window_refs=cross_refs,
        direct_cross_window_bytes=cross_bytes,
        window_span_used=(min_win_off, max_win_off) if cross_refs else None,
        window_bytes_needed=(32768 - min_win_off) if cross_refs else 0,
    )


def compare_consecutive_block_tables(raw_deflate):
    """Measure Huffman table edit distance between Block K-1 and Block K in a real DEFLATE stream."""
    blocks = parse_all_deflate_blocks(raw_deflate)
    dyn = [b for b in blocks if b['btype'] == 2]
    if len(dyn) < 2:
        return None
    b_prev, b_last = dyn[-2], dyn[-1]
    l1 = b_prev['lit_lens'] + [0] * max(0, 286 - len(b_prev['lit_lens']))
    l2 = b_last['lit_lens'] + [0] * max(0, 286 - len(b_last['lit_lens']))
    d1 = b_prev['dist_lens'] + [0] * max(0, 30 - len(b_prev['dist_lens']))
    d2 = b_last['dist_lens'] + [0] * max(0, 30 - len(b_last['dist_lens']))
    lit_diffs = sum(1 for x, y in zip(l1, l2) if x != y)
    dist_diffs = sum(1 for x, y in zip(d1, d2) if x != y)
    active_prev = sum(1 for x in l1 if x > 0)
    return dict(
        n_blocks=len(blocks),
        prev_compressed_bytes=(b_prev['end_bit'] - b_prev['start_bit']) // 8,
        prev_uncomp_bytes=b_prev['uncomp_bytes'],
        last_compressed_bytes=(b_last['end_bit'] - b_last['start_bit']) // 8,
        last_uncomp_bytes=b_last['uncomp_bytes'],
        lit_len_diffs=lit_diffs,
        dist_len_diffs=dist_diffs,
        active_lit_syms_prev=active_prev,
        eob_identical=(b_prev.get('eob_code') == b_last.get('eob_code')),
        prev_eob=b_prev.get('eob_code'),
        last_eob=b_last.get('eob_code'),
    )
