"""Experimental Phase 2 PNG Recovery: Exact 256-Bit Modular Domain Propagation,
Symbolic LZ77 Equality & Paeth Cancellation, Per-Channel Exactness, and Adler-32 Analysis.

PROVENANCE GUARANTEE (100% Sound — Zero False Positives):
- Every byte (r, x, c) carries an exact sound bitmask M[r, x, c] in [1, 2^256 - 1]
  such that bit v of M is 1 whenever v == true_pixel[r, x, c] is mathematically possible.
- Unlike convex interval arithmetic [lo, hi], circular shift rotl256(M, e) suffers ZERO
  information loss across mod-256 wraparound (255 -> 0), and Paeth(a, b, c) uses the exact
  set-inclusion theorem Paeth(a, b, c) in {a, b, c} (M_pred <= A | B | C), exact
  enumeration for small domains, plus exact symbolic cancellation theorems:
    1) b == c (same_left[r-1, x, c])  =>  Paeth(a, u, u) == a  for ALL u in Z_256
    2) a == c (same_up[r, x-1, c])    =>  Paeth(u, b, u) == b  for ALL u in Z_256
- Every byte with M.bit_count() == 1 is 100% mathematically proven bit-exact original data.
- Supports independent per-channel exact recovery (R, G, B separately) and isolated/small
  discontinuous exact regions without inventing any missing channel.
"""
import io
import struct
import zlib
import numpy as np
from PIL import Image

import png_recovery as pr
import png_general as pg

MASK256 = (1 << 256) - 1
_BIT1 = tuple(1 << i for i in range(256))
_FILTER_MASK = 0b11111  # {0, 1, 2, 3, 4}


def rotl256(mask, shift):
    """Exact modular addition (M + shift) mod 256 on a 256-bit domain mask."""
    s = shift & 255
    if s == 0 or mask == MASK256:
        return mask
    return ((mask << s) | (mask >> (256 - s))) & MASK256


def mask_to_runs(mask):
    """Decompose a 256-bit integer mask into maximal contiguous [lo, hi] runs."""
    if mask == MASK256:
        return ((0, 255),)
    if mask == 0:
        return ()
    if (mask & (mask - 1)) == 0:
        v = mask.bit_length() - 1
        return ((v, v),)
    runs = []
    m = mask
    while m:
        lsb = m & -m
        lo = lsb.bit_length() - 1
        # Clear contiguous 1s starting at lo by adding lsb
        shifted = m + lsb
        # First 0-bit above lo is where shifted has a 1 not in m
        diff = shifted & ~m
        if diff == 0:
            hi = 255
            m = 0
        else:
            hi = (diff & -diff).bit_length() - 2
            m &= ~(((1 << (hi - lo + 1)) - 1) << lo)
        runs.append((lo, hi))
    return tuple(runs)


def avg_domain(mask_a, mask_b):
    """Exact sound image of floor((a + b) / 2) for a in mask_a, b in mask_b.

    Uses run-decomposition: the image of two contiguous runs [a0, a1] and [b0, b1]
    under floor((a + b) / 2) is the EXACT contiguous run [(a0 + b0) >> 1, (a1 + b1) >> 1].
    """
    if mask_a == MASK256 and mask_b == MASK256:
        return MASK256
    if mask_a == MASK256:
        if (mask_b & (mask_b - 1)) == 0:
            b = mask_b.bit_length() - 1
            return ((1 << 128) - 1) << (b >> 1)
    if mask_b == MASK256:
        if (mask_a & (mask_a - 1)) == 0:
            a = mask_a.bit_length() - 1
            return ((1 << 128) - 1) << (a >> 1)
    ra = mask_to_runs(mask_a)
    rb = mask_to_runs(mask_b)
    out = 0
    for a0, a1 in ra:
        for b0, b1 in rb:
            lo = (a0 + b0) >> 1
            hi = (a1 + b1) >> 1
            out |= ((1 << (hi - lo + 1)) - 1) << lo
            if out == MASK256:
                return MASK256
    return out


def _mask_values(mask):
    vals = []
    m = mask
    while m:
        lsb = m & -m
        vals.append(lsb.bit_length() - 1)
        m ^= lsb
    return vals


def paeth_domain(mask_a, mask_b, mask_c, exact_limit=64):
    """Sound domain of Paeth(a, b, c) for a in mask_a, b in mask_b, c in mask_c.

    Always satisfies Paeth(a, b, c) in {a, b, c} -> result <= mask_a | mask_b | mask_c.
    When |A|*|B|*|C| <= exact_limit, computes the exact image set by enumeration.
    """
    if mask_a == mask_b == mask_c and (mask_a & (mask_a - 1)) == 0:
        return mask_a
    ca = mask_a.bit_count()
    cb = mask_b.bit_count()
    cc = mask_c.bit_count()
    if ca * cb * cc <= exact_limit:
        out = 0
        va = _mask_values(mask_a)
        vb = _mask_values(mask_b)
        vc = _mask_values(mask_c)
        for a in va:
            for b in vb:
                ab = a + b
                for c in vc:
                    p = ab - c
                    pa = abs(p - a)
                    pb = abs(p - b)
                    pc = abs(p - c)
                    pe = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                    out |= _BIT1[pe]
        return out
    # Exact mathematical set inclusion: Paeth(a, b, c) ALWAYS returns one of {a, b, c}!
    return mask_a | mask_b | mask_c


def symbolic_bitset256_unfilter(res, filt, f_known, valid_mask, eq_id_grid, f_eq=None):
    """Sound 256-bit modular domain propagation + symbolic LZ77 & Paeth cancellation.

    Inputs:
      res: uint8[H, W, C] decoded residuals (valid where valid_mask is True)
      filt: uint8[H] filter bytes (valid where f_known is True)
      f_known: bool[H]
      valid_mask: bool[H, W, C]
      eq_id_grid: int32[H, W, C] (-1 if known literal, else 0..32767 lost-window var ID)
      f_eq: optional int32[H] lost-window var ID for filter column

    Returns dict with:
      exact_val: uint8[H, W, C] (exact pixel value where exact_mask is True)
      exact_mask: bool[H, W, C] (100% mathematically proven bit-exact per channel!)
      domain_sizes: uint16[H, W, C] (number of remaining possible values in 1..256)
      stats: dict (counts of symbolic Paeth cancellations, filter var reductions, etc.)
    """
    H, W, C = res.shape
    exact_val = np.zeros((H, W, C), dtype=np.uint8)
    exact_mask = np.zeros((H, W, C), dtype=bool)
    domain_sizes = np.full((H, W, C), 256, dtype=np.uint16)

    # Shared lost-window variable domain constraints:
    # Any var k appearing in the PNG filter column MUST lie in {0, 1, 2, 3, 4}!
    var_dom = {}
    if f_eq is not None:
        for r in range(H):
            if not f_known[r] and f_eq[r] >= 0:
                var_dom[int(f_eq[r])] = _FILTER_MASK

    prev_m = [[MASK256] * C for _ in range(W)]
    prev_same_left = [[False] * C for _ in range(W)]
    res_l = res.tolist()
    vm_l = valid_mask.tolist()
    eq_l = eq_id_grid.tolist()

    paeth_cancel_left = 0
    paeth_cancel_up = 0
    filter_var_hits = 0

    for r in range(H):
        cur_m = [[MASK256] * C for _ in range(W)]
        cur_same_left = [[False] * C for _ in range(W)]
        if not f_known[r] or filt[r] > 4:
            prev_m = cur_m
            prev_same_left = cur_same_left
            continue

        f = int(filt[r])
        er_r = res_l[r]
        vm_r = vm_l[r]
        eq_r = eq_l[r]

        if f == 0:  # None
            for x in range(W):
                for c in range(C):
                    if vm_r[x][c]:
                        cur_m[x][c] = _BIT1[er_r[x][c]]
                    else:
                        vk = eq_r[x][c]
                        if vk in var_dom:
                            cur_m[x][c] = var_dom[vk]
                            filter_var_hits += 1
                    if x > 0:
                        if vm_r[x][c] and vm_r[x - 1][c] and er_r[x][c] == er_r[x - 1][c]:
                            cur_same_left[x][c] = True
                        elif (not vm_r[x][c]) and (not vm_r[x - 1][c]) and eq_r[x][c] >= 0 and eq_r[x][c] == eq_r[x - 1][c]:
                            cur_same_left[x][c] = True

        elif f == 1:  # Sub
            for c in range(C):
                am = _BIT1[0]
                for x in range(W):
                    if vm_r[x][c]:
                        e = er_r[x][c]
                        am = rotl256(am, e)
                        if x > 0 and e == 0:
                            cur_same_left[x][c] = True
                    else:
                        vk = eq_r[x][c]
                        if vk in var_dom and am != MASK256:
                            # Union over small variable domain (e.g., {0..4})
                            dm = 0
                            for dv in _mask_values(var_dom[vk]):
                                dm |= rotl256(am, dv)
                            am = dm
                            filter_var_hits += 1
                        else:
                            am = MASK256
                    cur_m[x][c] = am

        elif f == 2:  # Up
            for x in range(W):
                for c in range(C):
                    if vm_r[x][c]:
                        e = er_r[x][c]
                        cur_m[x][c] = rotl256(prev_m[x][c], e)
                        if x > 0 and prev_same_left[x][c] and vm_r[x - 1][c] and er_r[x - 1][c] == e:
                            cur_same_left[x][c] = True
                    else:
                        vk = eq_r[x][c]
                        if vk in var_dom and prev_m[x][c] != MASK256:
                            dm = 0
                            for dv in _mask_values(var_dom[vk]):
                                dm |= rotl256(prev_m[x][c], dv)
                            cur_m[x][c] = dm
                            filter_var_hits += 1
                        if x > 0 and prev_same_left[x][c] and (not vm_r[x - 1][c]) and vk >= 0 and eq_r[x - 1][c] == vk:
                            cur_same_left[x][c] = True

        elif f == 3:  # Average (exact modular bitset contraction — zero wraparound blowup!)
            for c in range(C):
                am = _BIT1[0]
                for x in range(W):
                    if vm_r[x][c]:
                        e = er_r[x][c]
                        pm = avg_domain(am, prev_m[x][c])
                        am = rotl256(pm, e)
                    else:
                        am = MASK256
                    cur_m[x][c] = am
                    if x > 0 and am != MASK256 and cur_m[x - 1][c] == am and (am & (am - 1)) == 0:
                        cur_same_left[x][c] = True

        elif f == 4:  # Paeth (exact symbolic cancellation + exact set inclusion A|B|C)
            for c in range(C):
                am = _BIT1[0]
                cm = _BIT1[0]
                prev_same_up = False
                for x in range(W):
                    bm = prev_m[x][c]
                    cur_same_up = False
                    if vm_r[x][c]:
                        e = er_r[x][c]
                        if x == 0:
                            pm = bm
                            cur_same_up = (e == 0)
                        elif prev_same_left[x][c]:
                            # Exact theorem: b == c => Paeth(a, u, u) == a for ALL u in Z_256!
                            pm = am
                            paeth_cancel_left += 1
                            if e == 0:
                                cur_same_left[x][c] = True
                        elif prev_same_up:
                            # Exact theorem: a == c => Paeth(u, b, u) == b for ALL u in Z_256!
                            pm = bm
                            paeth_cancel_up += 1
                            if e == 0:
                                cur_same_up = True
                        else:
                            pm = paeth_domain(am, bm, cm)
                        am = rotl256(pm, e)
                    else:
                        am = MASK256
                    cur_m[x][c] = am
                    if x > 0 and not cur_same_left[x][c] and (am & (am - 1)) == 0 and am == cur_m[x - 1][c]:
                        cur_same_left[x][c] = True
                    if not cur_same_up and (am & (am - 1)) == 0 and am == bm:
                        cur_same_up = True
                    cm = bm
                    prev_same_up = cur_same_up

        # Record exact proven bytes & domain sizes for row r
        for x in range(W):
            for c in range(C):
                m = cur_m[x][c]
                if (m & (m - 1)) == 0 and m != 0:
                    exact_val[r, x, c] = m.bit_length() - 1
                    exact_mask[r, x, c] = True
                    domain_sizes[r, x, c] = 1
                else:
                    domain_sizes[r, x, c] = m.bit_count()

        prev_m = cur_m
        prev_same_left = cur_same_left

    per_ch_exact = [int(exact_mask[:, :, c].sum()) for c in range(C)]
    full_px_exact = int(exact_mask.all(axis=2).sum())
    any_ch_exact = int(exact_mask.any(axis=2).sum())
    return dict(
        exact_val=exact_val,
        exact_mask=exact_mask,
        domain_sizes=domain_sizes,
        stats=dict(
            full_pixels_exact=full_px_exact,
            any_channel_pixels_exact=any_ch_exact,
            per_channel_exact_bytes=per_ch_exact,
            total_exact_bytes=int(sum(per_ch_exact)),
            paeth_cancel_left=paeth_cancel_left,
            paeth_cancel_up=paeth_cancel_up,
            filter_var_domain_hits=filter_var_hits,
            tight_non_exact_bytes=int(np.sum((domain_sizes > 1) & (domain_sizes <= 8))),
        ),
    )


def analyze_adler32_constraint(raw_png_or_gesd, prefix_bytes_known=False):
    """Extract surviving zlib Adler-32 checksum and evaluate algebraic identifiability.

    Adler-32 provides two linear congruences modulo M = 65521 over uncompressed stream u[0..N-1]:
        s1 = (1 + sum_i u_i) mod 65521
        s2 = (N + sum_i (N - i) * u_i) mod 65521
    Returns exact algebraic identifiability diagnostics and solves 1- or 2-unknown systems
    when the prefix sum is known.
    """
    if raw_png_or_gesd.startswith(pr.PNG):
        # Extract raw IDAT concatenation from plain PNG
        pos = 8
        idat = bytearray()
        while pos + 8 <= len(raw_png_or_gesd):
            ln = int.from_bytes(raw_png_or_gesd[pos:pos + 4], 'big')
            tp = raw_png_or_gesd[pos + 4:pos + 8]
            if tp == b'IDAT':
                idat.extend(raw_png_or_gesd[pos + 8:pos + 8 + ln])
            pos += 12 + ln
        zbytes = bytes(idat)
    else:
        zbytes, _, _, _ = pr.extract(raw_png_or_gesd)
    if len(zbytes) < 6:
        return dict(adler32_found=False)
    adler = int.from_bytes(zbytes[-4:], 'big')
    s1 = adler & 0xFFFF
    s2 = (adler >> 16) & 0xFFFF
    return dict(
        adler32_found=True,
        adler32_hex=f'0x{adler:08x}',
        s1=s1,
        s2=s2,
        equations_mod_65521=2,
        prefix_known=prefix_bytes_known,
        identifiable_unknowns_max=(2 if prefix_bytes_known else 0),
        mathematical_note=(
            'Con prefijo descomprimido perdido desconocido, (S1_pre, S2_pre) aporta 2 incógnitas '
            'mod 65521 que absorben exactamente las 2 ecuaciones de Adler-32 (rango útil = 0 sobre '
            'variables del sufijo). Solo restringe 1-2 variables simbólicas cuando el prefijo previo es conocido.'
        ),
    )


def solve_adler32_two_unknowns(stream_known, eq_ids, target_adler32):
    """Exact algebraic solver over Z_65521 when <= 2 distinct unknown variables remain
    and the full stream length N is known (demonstrates exact rank boundary of Adler-32).
    """
    M = 65521
    N = len(stream_known)
    t_s1 = target_adler32 & 0xFFFF
    t_s2 = (target_adler32 >> 16) & 0xFFFF
    unk_vars = sorted(set(int(k) for k in eq_ids if k >= 0))
    if not unk_vars or len(unk_vars) > 2:
        return None
    # Compute known contribution and linear coefficients c1[v], c2[v] mod 65521
    k_s1 = 1
    k_s2 = N % M
    c1 = {v: 0 for v in unk_vars}
    c2 = {v: 0 for v in unk_vars}
    for i in range(N):
        w = (N - i) % M
        vid = int(eq_ids[i])
        if vid < 0:
            val = int(stream_known[i])
            k_s1 = (k_s1 + val) % M
            k_s2 = (k_s2 + w * val) % M
        else:
            c1[vid] = (c1[vid] + 1) % M
            c2[vid] = (c2[vid] + w) % M
    r1 = (t_s1 - k_s1) % M
    r2 = (t_s2 - k_s2) % M
    if len(unk_vars) == 1:
        v0 = unk_vars[0]
        if c1[v0] == 0:
            return None
        sol0 = (r1 * pow(c1[v0], -1, M)) % M
        if 0 <= sol0 <= 255 and (c2[v0] * sol0) % M == r2:
            return {v0: sol0}
        return None
    v0, v1 = unk_vars
    a, b = c1[v0], c1[v1]
    c, d = c2[v0], c2[v1]
    det = (a * d - b * c) % M
    if det == 0:
        return None
    inv_det = pow(det, -1, M)
    x0 = ((d * r1 - b * r2) * inv_det) % M
    x1 = ((-c * r1 + a * r2) * inv_det) % M
    if 0 <= x0 <= 255 and 0 <= x1 <= 255:
        return {v0: x0, v1: x1}
    return None
