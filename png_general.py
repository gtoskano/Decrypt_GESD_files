"""General 8-bit PNG suffix recovery (Grayscale, Gray+Alpha, RGB, RGBA).

Rigorous provenance guarantee (Tier 1 — Exact Original Pixels Only):
- Uses a 0-collision 3-dictionary DEFLATE probe (DICT_LO, DICT_HI, DICT_CHK) that
  both proves exact LZ77-independent bytes and tags every lost-window byte with its
  exact origin offset k in {0..32767} (enabling equivalence-class geometry inference
  even when uniform screenshot margins LZ77-chain the filter column).
- Uses mathematically sound Interval Arithmetic ([lo, hi] <= [0, 255]) over all five
  PNG filters. By induction, lo <= true_pixel <= hi holds everywhere with zero false
  positives. Any pixel with lo == hi is 100% proven original data — including pixels
  recovered via Filter 3 (Average) contractive interval halving even without any
  preceding None/Sub anchor row.
- No pixels are invented: any pixel with lo < hi remains transparent.
"""
import io
import struct
import zlib
import numpy as np
from PIL import Image
import png_recovery as p

COMMON = (
    320, 360, 480, 540, 600, 640, 720, 768, 800, 828, 900, 960, 1080, 1125,
    1170, 1200, 1242, 1280, 1440, 1536, 1600, 1920, 2048, 2160, 2560, 2880,
    3024, 3840, 4000, 4032, 4096, 4128,
)
_COLOR_TYPES = {1: 0, 2: 4, 3: 2, 4: 6}
_FILTER_NAMES = ('None', 'Sub', 'Up', 'Average', 'Paeth')

# Zero-collision 3-dictionary origin-offset tagging (verified 0 collisions in 0..32767):
# - Literal/internal bytes satisfy a == b == c.
# - Lost-window bytes at offset k satisfy a == k&255, b == (k>>8)&127, c == DICT_CHK[k].
DICT_LO = bytes(i & 255 for i in range(32768))
DICT_HI = bytes((i >> 8) & 255 for i in range(32768))
DICT_CHK = bytes((((i * 131 + 73) ^ (i >> 7) ^ 0xA5) & 255) for i in range(32768))


def _shift_numpy(payload, bit):
    """Fast, low-RAM little-endian bit shift using NumPy (single copy in memory)."""
    if bit == 0:
        return payload
    arr = np.frombuffer(payload, dtype=np.uint8)
    out = np.empty_like(arr)
    out[:-1] = (arr[:-1] >> bit) | (arr[1:] << (8 - bit))
    out[-1] = arr[-1] >> bit
    return out.tobytes()


def _probe_fixed(view, i, bit):
    """Cheap syntax filter before full inflate of BTYPE=1 (fixed Huffman) candidates."""
    try:
        dec = zlib.decompressobj(-15, zdict=DICT_LO)
        dec.decompress(view[i:i + 512], 4096)
        return True
    except zlib.error:
        return False


def candidates(payload, scan_bytes=512 * 1024):
    """Yield verified (a, b, c) decompressed streams using DICT_LO, DICT_HI, and DICT_CHK.

    Pass 1 searches stored (BTYPE=0) and dynamic Huffman (BTYPE=2) blocks.
    Pass 2 searches fixed Huffman (BTYPE=1) blocks only if needed.
    """
    n = len(payload)
    limit = min(n - 1, scan_bytes)
    for allow_fixed in (False, True):
        for bit in range(8):
            s = _shift_numpy(payload, bit)
            view = memoryview(s)
            for i in range(limit):
                typ = (s[i] >> 1) & 3
                if allow_fixed:
                    if typ != 1:
                        continue
                    if not _probe_fixed(view, i, bit):
                        continue
                else:
                    if not p.header_candidate(s, i, allow_fixed=False):
                        continue
                    if typ == 0 and bit:
                        continue
                a = p.inflate_candidate(view, i, bit, DICT_LO, 64 * 1024 * 1024)
                if a is None:
                    continue
                b = p.inflate_candidate(view, i, bit, DICT_HI, 64 * 1024 * 1024)
                if b is None or len(a) != len(b):
                    continue
                c = p.inflate_candidate(view, i, bit, DICT_CHK, 64 * 1024 * 1024)
                if c is None or len(a) != len(c):
                    continue
                yield a, b, c


def decode_tagged(a, b, c):
    """Return (vals, known, eq_id) arrays from a verified (DICT_LO, DICT_HI, DICT_CHK) triple."""
    aa = np.frombuffer(a, dtype=np.uint8)
    bb = np.frombuffer(b, dtype=np.uint8)
    cc = np.frombuffer(c, dtype=np.uint8)
    known = (aa == bb) & (aa == cc)
    eq_id = np.full(len(aa), -1, dtype=np.int32)
    unk = ~known
    if np.any(unk):
        eq_id[unk] = ((bb[unk].astype(np.int32) & 127) << 8) | aa[unk].astype(np.int32)
    return aa, known, eq_id


def geometry(a, b, c, hint):
    """Equivalence-class-aware PNG scanline geometry inference.

    Detects true (w, ch, h) from exact filter bytes in {0..4} AND from LZ77-chained
    filter columns (where consecutive rows share the same lost-window origin class k),
    re-ranking top candidates by 2D vertical residual consistency.
    """
    vals, known, eq_id = decode_tagged(a, b, c)
    n = len(vals)
    eligible = []
    for ch, ch_weight in ((3, 1.05), (4, 1.05), (1, 0.92), (2, 0.92)):
        for w in range(64, 4501):
            step = w * ch + 1
            h = n // step
            if h < 8 or h > 10000:
                continue
            off = n - h * step
            f_val = vals[off::step]
            f_kn = known[off::step]
            f_eq = eq_id[off::step]
            # Hard reject if any proven filter byte is outside {0..4}.
            if np.any(f_kn & (f_val > 4)):
                continue
            kn_good = int(f_kn.sum())
            same_eq_chain = int(np.sum((f_eq[1:] >= 0) & (f_eq[1:] == f_eq[:-1])))
            n_unk = h - kn_good
            if kn_good + same_eq_chain < max(8, int(0.30 * h)):
                continue
            eq_bonus = 0.0
            if n_unk > 0 and same_eq_chain > 0:
                unk_eqs = f_eq[~f_kn]
                if kn_good < 8 and len(np.unique(unk_eqs)) > max(5, h // 20):
                    continue
                eq_bonus = same_eq_chain * (same_eq_chain / max(n_unk, 1)) * 0.80
            eff = kn_good + eq_bonus
            if eff < 8 or eff / h < 0.30:
                continue
            score = (
                eff
                * np.sqrt(min(1.0, eff / h))
                * ch_weight
                * (1.06 if w in COMMON else 1.0)
                * (1.04 if w == hint else 1.0)
            )
            eligible.append((score, w, ch, h))

    # Re-rank top candidates by 2D vertical residual/equivalence alignment to break off-by-1 ties.
    top = sorted(eligible, reverse=True)[:24]
    reranked = []
    for base_sc, w, ch, h in top:
        step = w * ch + 1
        off = n - h * step
        rs = max(1, h // 64)
        mv = vals[off:].reshape(h, step)[::rs, 1:].astype(np.int16)
        mk = known[off:].reshape(h, step)[::rs, 1:]
        both_k = mk[1:] & mk[:-1]
        if int(both_k.sum()) > 128:
            vd = np.abs(mv[1:] - mv[:-1])[both_k]
            vd_mod = np.minimum(vd, 256 - vd)
            me = eq_id[off:].reshape(h, step)[::rs, 1:]
            eq_align = float(np.mean((me[1:] >= 0) & (me[1:] == me[:-1])))
            v_sim = 1.0 / (1.0 + float(vd_mod.mean()) / 24.0) + 0.45 * eq_align
        else:
            v_sim = 0.5
        reranked.append((base_sc * v_sim, w, ch, h))
    return sorted(reranked, reverse=True)[:12]


def build_filtered(raw, w, h, ch):
    return (
        p.PNG
        + p.chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, _COLOR_TYPES[ch], 0, 0, 0))
        + p.chunk(b'IDAT', zlib.compress(raw.tobytes(), 3))
        + p.chunk(b'IEND', b'')
    )


def summarize_filters(a, b, c, w, ch, h):
    """Return exact filter histogram and DEFLATE certainty ratio for honest diagnostics."""
    step = w * ch + 1
    off = len(a) - h * step
    aa = np.frombuffer(a[off:], dtype=np.uint8).reshape(h, step)
    bb = np.frombuffer(b[off:], dtype=np.uint8).reshape(h, step)
    cc = np.frombuffer(c[off:], dtype=np.uint8).reshape(h, step)
    same = (aa == bb) & (aa == cc)
    filt_known = same[:, 0]
    counts = {name: 0 for name in _FILTER_NAMES}
    for idx, name in enumerate(_FILTER_NAMES):
        counts[name] = int(np.sum(filt_known & (aa[:, 0] == idx)))
    unknown_rows = int(np.sum(~filt_known))
    deflate_pct = round(100.0 * float(same[:, 1:].mean()), 1)
    return counts, unknown_rows, deflate_pct


def interval_unfilter_sound(res, filt, f_known, valid_mask):
    """Mathematically sound Interval-Arithmetic PNG unfiltering.

    Maintains tight sound bounds [lo, hi] subset [0, 255] for every (r, x, c).
    Guarantees by induction: lo[r, x, c] <= true_pixel[r, x, c] <= hi[r, x, c].
    Any byte with lo == hi is 100% mathematically proven bit-exact original data,
    including pixels contracted through Filter 3 (Average) without any None/Sub row.
    """
    H, W, C = res.shape
    lo_out = np.zeros((H, W, C), dtype=np.uint8)
    hi_out = np.full((H, W, C), 255, dtype=np.uint8)
    prev_lo = np.zeros((W, C), dtype=np.int16)
    prev_hi = np.full((W, C), 255, dtype=np.int16)
    res_l = res.tolist()
    vm_l = valid_mask.tolist()

    for r in range(H):
        if not f_known[r] or filt[r] > 4:
            prev_lo[:] = 0
            prev_hi[:] = 255
            continue
        f = int(filt[r])
        if f == 0:  # None
            er = res[r].astype(np.int16)
            vm = valid_mask[r]
            cur_lo = np.where(vm, er, 0)
            cur_hi = np.where(vm, er, 255)
        elif f == 2:  # Up
            er = res[r].astype(np.int16)
            vm = valid_mask[r]
            s_lo = prev_lo + er
            s_hi = prev_hi + er
            nw = vm & ((s_lo >> 8) == (s_hi >> 8))
            cur_lo = np.where(nw, s_lo & 255, 0)
            cur_hi = np.where(nw, s_hi & 255, 255)
        else:
            pl = prev_lo.tolist()
            ph = prev_hi.tolist()
            er_r = res_l[r]
            vm_r = vm_l[r]
            cl = [[0] * C for _ in range(W)]
            ch_a = [[255] * C for _ in range(W)]
            if f == 1:  # Sub
                for c in range(C):
                    al = ah = 0
                    for x in range(W):
                        if vm_r[x][c]:
                            e = er_r[x][c]
                            sl = al + e
                            sh = ah + e
                            if (sl >> 8) == (sh >> 8):
                                al = sl & 255
                                ah = sh & 255
                            else:
                                al = 0
                                ah = 255
                        else:
                            al = 0
                            ah = 255
                        cl[x][c] = al
                        ch_a[x][c] = ah
            elif f == 3:  # Average (contractive interval halving!)
                for c in range(C):
                    al = ah = 0
                    for x in range(W):
                        if vm_r[x][c]:
                            e = er_r[x][c]
                            sl = ((al + pl[x][c]) >> 1) + e
                            sh = ((ah + ph[x][c]) >> 1) + e
                            if (sl >> 8) == (sh >> 8):
                                al = sl & 255
                                ah = sh & 255
                            else:
                                al = 0
                                ah = 255
                        else:
                            al = 0
                            ah = 255
                        cl[x][c] = al
                        ch_a[x][c] = ah
            elif f == 4:  # Paeth (exact when a,b,c tight or x==0; sound min/max hull otherwise)
                for c in range(C):
                    al = ah = cl0 = ch0 = 0
                    for x in range(W):
                        bl = pl[x][c]
                        bh = ph[x][c]
                        if vm_r[x][c]:
                            if x == 0:
                                p_lo = bl
                                p_hi = bh
                            elif al == ah and bl == bh and cl0 == ch0:
                                p_val = al + bl - cl0
                                pa = abs(p_val - al)
                                pb = abs(p_val - bl)
                                pc = abs(p_val - cl0)
                                pe = al if (pa <= pb and pa <= pc) else (bl if pb <= pc else cl0)
                                p_lo = p_hi = pe
                            else:
                                p_lo = al if al < bl else bl
                                if cl0 < p_lo:
                                    p_lo = cl0
                                p_hi = ah if ah > bh else bh
                                if ch0 > p_hi:
                                    p_hi = ch0
                            e = er_r[x][c]
                            sl = p_lo + e
                            sh = p_hi + e
                            if (sl >> 8) == (sh >> 8):
                                al = sl & 255
                                ah = sh & 255
                            else:
                                al = 0
                                ah = 255
                        else:
                            al = 0
                            ah = 255
                        cl[x][c] = al
                        ch_a[x][c] = ah
                        cl0 = bl
                        ch0 = bh
            cur_lo = np.array(cl, dtype=np.int16)
            cur_hi = np.array(ch_a, dtype=np.int16)

        lo_out[r] = cur_lo
        hi_out[r] = cur_hi
        prev_lo = cur_lo
        prev_hi = cur_hi
    return lo_out, hi_out


_MASK256 = (1 << 256) - 1
_BIT256 = tuple(1 << i for i in range(256))


def _rotl256(mask, shift):
    s = shift & 255
    if s == 0 or mask == _MASK256:
        return mask
    return ((mask << s) | (mask >> (256 - s))) & _MASK256


def _mask_runs(mask):
    if mask == _MASK256:
        return ((0, 255),)
    if (mask & (mask - 1)) == 0:
        v = mask.bit_length() - 1
        return ((v, v),)
    runs = []
    m = mask
    while m:
        lsb = m & -m
        lo = lsb.bit_length() - 1
        shifted = m + lsb
        diff = shifted & ~m
        if diff == 0:
            runs.append((lo, 255))
            break
        hi = (diff & -diff).bit_length() - 2
        runs.append((lo, hi))
        m &= ~(((1 << (hi - lo + 1)) - 1) << lo)
    return tuple(runs)


def _avg_dom256(ma, mb):
    if ma == _MASK256 and mb == _MASK256:
        return _MASK256
    if ma == _MASK256 and (mb & (mb - 1)) == 0:
        return ((1 << 128) - 1) << ((mb.bit_length() - 1) >> 1)
    if mb == _MASK256 and (ma & (ma - 1)) == 0:
        return ((1 << 128) - 1) << ((ma.bit_length() - 1) >> 1)
    out = 0
    for a0, a1 in _mask_runs(ma):
        for b0, b1 in _mask_runs(mb):
            lo = (a0 + b0) >> 1
            hi = (a1 + b1) >> 1
            out |= ((1 << (hi - lo + 1)) - 1) << lo
            if out == _MASK256:
                return _MASK256
    return out


def _paeth_dom256(ma, mb, mc):
    if ma == mb == mc and (ma & (ma - 1)) == 0:
        return ma
    if ma.bit_count() * mb.bit_count() * mc.bit_count() <= 64:
        out = 0
        va = [i for i in range(256) if (ma >> i) & 1]
        vb = [i for i in range(256) if (mb >> i) & 1]
        vc = [i for i in range(256) if (mc >> i) & 1]
        for a in va:
            for b in vb:
                ab = a + b
                for c in vc:
                    pv = ab - c
                    pa = abs(pv - a)
                    pb = abs(pv - b)
                    pc = abs(pv - c)
                    pe = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                    out |= _BIT256[pe]
        return out
    return ma | mb | mc


def bitset256_unfilter_sound(res, filt, f_known, valid_mask, eq_grid=None, f_eq=None):
    """Mathematically sound 256-bit modular domain propagation + symbolic LZ77/Paeth cancellation.

    Strictly dominates convex interval arithmetic [lo, hi] because modular wraparound
    (255 -> 0) is an exact circular rotation with zero information loss, Paeth obeys
    Paeth(a, b, c) in {a, b, c} (<= A | B | C), and symbolic horizontal/vertical equality
    cancels unknown vertical dependencies (Paeth(a, u, u) == a, Paeth(u, b, u) == b).
    Guarantees: bit(M[r, x, c], true_pixel[r, x, c]) == 1 everywhere (0 false positives).
    """
    H, W, C = res.shape
    exact_val = np.zeros((H, W, C), dtype=np.uint8)
    exact_mask = np.zeros((H, W, C), dtype=bool)
    var_dom = {}
    if f_eq is not None:
        for r in range(H):
            if not f_known[r] and f_eq[r] >= 0:
                var_dom[int(f_eq[r])] = 0b11111

    prev_m = [[_MASK256] * C for _ in range(W)]
    prev_sl = [[False] * C for _ in range(W)]
    res_l = res.tolist()
    vm_l = valid_mask.tolist()
    eq_l = eq_grid.tolist() if eq_grid is not None else None

    for r in range(H):
        cur_m = [[_MASK256] * C for _ in range(W)]
        cur_sl = [[False] * C for _ in range(W)]
        if not f_known[r] or filt[r] > 4:
            prev_m, prev_sl = cur_m, cur_sl
            continue
        f = int(filt[r])
        er_r = res_l[r]
        vm_r = vm_l[r]
        eq_r = eq_l[r] if eq_l is not None else None

        if f == 0:
            for x in range(W):
                for c in range(C):
                    if vm_r[x][c]:
                        cur_m[x][c] = _BIT256[er_r[x][c]]
                    elif eq_r is not None and eq_r[x][c] in var_dom:
                        cur_m[x][c] = var_dom[eq_r[x][c]]
                    if x > 0:
                        if vm_r[x][c] and vm_r[x - 1][c] and er_r[x][c] == er_r[x - 1][c]:
                            cur_sl[x][c] = True
                        elif eq_r is not None and (not vm_r[x][c]) and (not vm_r[x - 1][c]) and eq_r[x][c] >= 0 and eq_r[x][c] == eq_r[x - 1][c]:
                            cur_sl[x][c] = True
        elif f == 1:
            for c in range(C):
                am = _BIT256[0]
                for x in range(W):
                    if vm_r[x][c]:
                        e = er_r[x][c]
                        am = _rotl256(am, e)
                        if x > 0 and e == 0:
                            cur_sl[x][c] = True
                    elif eq_r is not None and eq_r[x][c] in var_dom and am != _MASK256:
                        dm = 0
                        vd = var_dom[eq_r[x][c]]
                        for dv in range(5):
                            if (vd >> dv) & 1:
                                dm |= _rotl256(am, dv)
                        am = dm
                    else:
                        am = _MASK256
                    cur_m[x][c] = am
        elif f == 2:
            for x in range(W):
                for c in range(C):
                    if vm_r[x][c]:
                        e = er_r[x][c]
                        cur_m[x][c] = _rotl256(prev_m[x][c], e)
                        if x > 0 and prev_sl[x][c] and vm_r[x - 1][c] and er_r[x - 1][c] == e:
                            cur_sl[x][c] = True
                    elif eq_r is not None and eq_r[x][c] in var_dom and prev_m[x][c] != _MASK256:
                        dm = 0
                        vd = var_dom[eq_r[x][c]]
                        for dv in range(5):
                            if (vd >> dv) & 1:
                                dm |= _rotl256(prev_m[x][c], dv)
                        cur_m[x][c] = dm
        elif f == 3:
            for c in range(C):
                am = _BIT256[0]
                for x in range(W):
                    if vm_r[x][c]:
                        am = _rotl256(_avg_dom256(am, prev_m[x][c]), er_r[x][c])
                    else:
                        am = _MASK256
                    cur_m[x][c] = am
                    if x > 0 and am != _MASK256 and cur_m[x - 1][c] == am and (am & (am - 1)) == 0:
                        cur_sl[x][c] = True
        elif f == 4:
            for c in range(C):
                am = _BIT256[0]
                cm = _BIT256[0]
                prev_su = False
                for x in range(W):
                    bm = prev_m[x][c]
                    cur_su = False
                    if vm_r[x][c]:
                        e = er_r[x][c]
                        if x == 0:
                            pm = bm
                            cur_su = (e == 0)
                        elif prev_sl[x][c]:
                            pm = am
                            if e == 0:
                                cur_sl[x][c] = True
                        elif prev_su:
                            pm = bm
                            if e == 0:
                                cur_su = True
                        else:
                            pm = _paeth_dom256(am, bm, cm)
                        am = _rotl256(pm, e)
                    else:
                        am = _MASK256
                    cur_m[x][c] = am
                    if x > 0 and not cur_sl[x][c] and (am & (am - 1)) == 0 and am == cur_m[x - 1][c]:
                        cur_sl[x][c] = True
                    if not cur_su and (am & (am - 1)) == 0 and am == bm:
                        cur_su = True
                    cm = bm
                    prev_su = cur_su

        for x in range(W):
            for c in range(C):
                m = cur_m[x][c]
                if m and (m & (m - 1)) == 0:
                    exact_val[r, x, c] = m.bit_length() - 1
                    exact_mask[r, x, c] = True
        prev_m, prev_sl = cur_m, cur_sl
    return exact_val, exact_mask


def render(a, b, c, w, ch, h):
    step = w * ch + 1
    off = len(a) - h * step
    vals, known, eq_id = decode_tagged(a, b, c)
    mv = vals[off:].reshape(h, step)
    mk = known[off:].reshape(h, step)
    me = eq_id[off:].reshape(h, step)

    res = mv[:, 1:].reshape(h, w, ch)
    filt = mv[:, 0]
    f_known = mk[:, 0]
    f_eq = me[:, 0]
    valid_mask = mk[:, 1:].reshape(h, w, ch)
    eq_grid = me[:, 1:].reshape(h, w, ch)

    exact_val, exact_ch = bitset256_unfilter_sound(res, filt, f_known, valid_mask, eq_grid=eq_grid, f_eq=f_eq)
    pixel_known = exact_ch.all(axis=2)
    alpha_assumed = False
    single_channel = None
    count = int(pixel_known.sum())

    # RGBA exact-RGB rescue: if all 3 RGB channels are 100% mathematically proven bit-exact
    # on far more pixels than 4-channel proof (because constant Alpha=255 residuals were
    # LZ77-chained to the lost window), preserve exact RGB while flagging alpha explicitly.
    if ch == 4:
        rgb_exact = exact_ch[:, :, :3].all(axis=2)
        rgb_count = int(rgb_exact.sum())
        if rgb_count >= max(24, count * 3):
            pixel_known = rgb_exact
            count = rgb_count
            alpha_assumed = True

    # Independent per-channel exact rescue: if fewer than 24 full-RGB pixels were proven exact,
    # check whether an individual R, G, or B channel has >= 150 proven exact bytes; output ONLY
    # that single channel in grayscale without ever fabricating missing channels.
    if count < 24 and ch in (3, 4):
        ch_counts = [int(exact_ch[:, :, ci].sum()) for ci in range(3)]
        best_ci = int(np.argmax(ch_counts))
        if ch_counts[best_ci] >= 150:
            pixel_known = exact_ch[:, :, best_ci]
            count = ch_counts[best_ci]
            single_channel = ('R', 'G', 'B')[best_ci]

    if count < 24:
        return None

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    if single_channel is not None:
        ci = ('R', 'G', 'B').index(single_channel)
        pix = exact_val[:, :, ci]
        rgba[:, :, 0] = pix
        rgba[:, :, 1] = pix
        rgba[:, :, 2] = pix
        rgba[:, :, 3] = 255
        opaque = 0.75  # tie-break strictly below full-RGB multi-channel proof
    elif ch == 1:
        pix = exact_val[:, :, 0]
        rgba[:, :, 0] = pix
        rgba[:, :, 1] = pix
        rgba[:, :, 2] = pix
        rgba[:, :, 3] = 255
        opaque = 1.0
    elif ch == 2:
        rgba[:, :, 0] = exact_val[:, :, 0]
        rgba[:, :, 1] = exact_val[:, :, 0]
        rgba[:, :, 2] = exact_val[:, :, 0]
        rgba[:, :, 3] = exact_val[:, :, 1]
        opaque = float((exact_val[:, :, 1][pixel_known] == 255).mean())
    elif ch == 3:
        rgba[:, :, :3] = exact_val[:, :, :3]
        rgba[:, :, 3] = 255
        opaque = 1.0
    else:
        rgba[:, :, :3] = exact_val[:, :, :3]
        if alpha_assumed:
            rgba[:, :, 3] = 255
            # Verify physical Alpha-channel residual concentration (constant alpha -> near-100% zero
            # or LZ77-chained residuals exclusively in channel 3, vs uniform across RGB in true ch=3).
            vm_a = valid_mask[:, 1:, 3]
            vm_rgb = valid_mask[:, 1:, :3]
            a_zero = float(np.mean(res[:, 1:, 3][vm_a] == 0)) if np.any(vm_a) else 0.0
            rgb_zero = float(np.mean(res[:, 1:, :3][vm_rgb] == 0)) if np.any(vm_rgb) else 0.0
            a_taint = 1.0 - float(vm_a.mean())
            rgb_taint = 1.0 - float(vm_rgb.mean())
            has_alpha_sig = (a_zero > 0.70 and a_zero > rgb_zero + 0.35) or (a_taint > 0.70 and a_taint > rgb_taint + 0.35)
            opaque = 1.25 if has_alpha_sig else 0.75
        else:
            rgba[:, :, 3] = exact_val[:, :, 3]
            opaque = float((exact_val[:, :, 3][pixel_known] == 255).mean())
    rgba[~pixel_known] = 0

    valid_bytes = count * (1 if single_channel is not None else (3 if alpha_assumed else ch))
    pair_mask = pixel_known[:, 1:] & pixel_known[:, :-1]
    if np.any(pair_mask):
        if single_channel is not None:
            ci = ('R', 'G', 'B').index(single_channel)
            dx = np.abs(exact_val[:, 1:, ci].astype(np.int16) - exact_val[:, :-1, ci].astype(np.int16))[pair_mask]
        elif ch in (1, 2):
            dx = np.abs(exact_val[:, 1:, 0].astype(np.int16) - exact_val[:, :-1, 0].astype(np.int16))[pair_mask]
        else:
            dx = np.abs(exact_val[:, 1:, :3].astype(np.int16) - exact_val[:, :-1, :3].astype(np.int16))[pair_mask]
        smooth = 1.0 / (1.0 + float(dx.mean()) / 32.0)
    else:
        smooth = 0.5
    score = valid_bytes * (0.3 + 0.7 * opaque) * smooth
    return rgba, count, score, opaque, alpha_assumed, single_channel


def _good_filter0_rows(a, b, c, stride):
    """Exact filter-0 check compatible with arbitrary 3-dictionary probes."""
    h = len(a) // stride
    if h < 20 or len(a) != len(b) or len(a) != len(c):
        return False
    off = len(a) - h * stride
    fa = np.frombuffer(a[off::stride], dtype=np.uint8)
    fb = np.frombuffer(b[off::stride], dtype=np.uint8)
    fc = np.frombuffer(c[off::stride], dtype=np.uint8)
    known = (fa == fb) & (fa == fc)
    if np.any(known & (fa != 0)):
        return False
    return int(np.sum(known & (fa == 0))) >= h * 0.85


def reconstruct(d, hint=1242, channels=3):
    s, idat_count, prefix, first = p.extract(d)
    best_diag = None
    tried_deflate = 0
    for a, b, c in candidates(s):
        tried_deflate += 1
        if channels in (3, 4) and _good_filter0_rows(a, b, c, hint * channels + 1):
            out, h, valid, unknown = p.render(a, b, hint, channels, c=c)
            return out, dict(
                ancho=hint,
                filas=h,
                idat_validos=idat_count,
                pixeles_validos=valid,
                pixeles_desconocidos=unknown,
                nota='Ancho supuesto, faltan filas iniciales; transparencia indica incertidumbre (verificación triple diccionario).',
            )
        ranked = []
        geos = geometry(a, b, c, hint)[:6]
        top_g = geos[0][0] if geos else 0.0
        for g, w, ch, h in geos:
            if g < top_g * 0.72:
                continue
            if best_diag is None:
                fcounts, unk_rows, d_pct = summarize_filters(a, b, c, w, ch, h)
                best_diag = (w, ch, h, fcounts, unk_rows, d_pct)
            try:
                r = render(a, b, c, w, ch, h)
            except Exception:
                continue
            if r is not None:
                img, count, score, opaque, alpha_assumed, single_ch = r
                ranked.append((score * g * (1.04 if w in COMMON else 1.0), w, ch, h, img, count, g, opaque, alpha_assumed, single_ch))
        if not ranked:
            if best_diag is not None and tried_deflate >= 3:
                break
            continue
        _, w, ch, h, img, count, g, opaque, alpha_assumed, single_ch = max(ranked, key=lambda x: x[0])
        out = io.BytesIO()
        Image.fromarray(img, 'RGBA').save(out, 'PNG')
        if single_ch is not None:
            note = (
                f'Ancho/canales inferidos; solo el canal {single_ch} se demostró bit-a-bit exacto '
                f'mediante propagación modular 256-bit (exportado en escala de grises sin inventar otros canales).'
            )
            px_class = f'CANAL_UNICO_{single_ch}_BIT_A_BIT_EXACTO_SIN_INVENTAR_OTROS_CANALES'
        elif alpha_assumed:
            note = (
                'Ancho/canales inferidos; canales RGB validados bit-a-bit mediante propagación modular 256-bit '
                '(canal alfa dependiente de LZ77 marcado opaco solo en píxeles RGB exactos).'
            )
            px_class = 'RGB_BIT_A_BIT_EXACTO_DEMOSTRADO_MOD256'
        else:
            note = (
                'Ancho/canales inferidos; píxeles reconstruidos bit-a-bit mediante propagación modular 256-bit '
                'y cancelación simbólica (incluye contracción exacta Average); zonas inciertas son transparentes.'
            )
            px_class = 'PIXELES_OPACOS_BIT_A_BIT_EXACTOS_DEMOSTRADOS_MOD256'
        return out.getvalue(), dict(
            ancho=w,
            filas=h,
            canales_estimados=ch,
            idat_validos=idat_count,
            pixeles_validos=count,
            pixeles_desconocidos=w * h - count,
            alfa_asumido_opaco=alpha_assumed,
            canal_unico_exacto=single_ch,
            coeficientes_originales='RESIDUALES_DEFLATE_EXACTOS_VERIFICADOS_3_DICCIONARIOS',
            parametros_estimados=(
                ['ancho', 'canales', 'alfa_opaco_en_rgb_exacto'] if alpha_assumed else ['ancho', 'canales']
            ),
            pixeles_reconstruidos=px_class,
            nota=note,
        )
    if best_diag is not None:
        w, ch, h, fcounts, unk_rows, d_pct = best_diag
        fdesc = ', '.join(f'{k}={v}' for k, v in fcounts.items())
        raise p.RecoveryError(
            f'{"PNG_DEPENDENCIA_LZ77" if d_pct < 25 else "PNG_DEPENDENCIA_VERTICAL"}: geometría candidata {w}x{h} ({ch} ch), '
            f'{d_pct}% bytes DEFLATE exactos, filtros [{fdesc}, desc={unk_rows}]; '
            f'no se validaron suficientes píxeles independientes del prefijo perdido con esta geometría.'
        )
    raise p.RecoveryError('No se pudo inferir geometría y filtros del PNG preservado.')
