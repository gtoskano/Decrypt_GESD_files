"""Independent baseline-JPEG suffix reconstruction (standard Huffman tables).

The encrypted prefix is never decoded. Geometry and DC offsets are inferred
from surviving differential coefficients. This is not exact decryption.
"""
import io
import math
import re
from functools import lru_cache
import numpy as np
from PIL import Image
from png_recovery import RecoveryError, KNOWN_PREFIX, FOOTER

_NON_STUFFED_MARKER = re.compile(rb'\xff+(?!\x00)')

_ZIGZAG_RC = (
    (0,0),(0,1),(1,0),(2,0),(1,1),(0,2),(0,3),(1,2),
    (2,1),(3,0),(4,0),(3,1),(2,2),(1,3),(0,4),(0,5),
    (1,4),(2,3),(3,2),(4,1),(5,0),(6,0),(5,1),(4,2),
    (3,3),(2,4),(1,5),(0,6),(0,7),(1,6),(2,5),(3,4),
    (4,3),(5,2),(6,1),(7,0),(7,1),(6,2),(5,3),(4,4),
    (3,5),(2,6),(1,7),(2,7),(3,6),(4,5),(5,4),(6,3),
    (7,2),(7,3),(6,4),(5,5),(4,6),(3,7),(4,7),(5,6),
    (6,5),(7,4),(7,5),(6,6),(5,7),(6,7),(7,6),(7,7),
)
_ZZ_R = np.array([r for r, _ in _ZIGZAG_RC], dtype=np.int32)
_ZZ_C = np.array([c for _, c in _ZIGZAG_RC], dtype=np.int32)
_BASE_LUMA_Q = np.array([
    [16,11,10,16,24,40,51,61],
    [12,12,14,19,26,58,60,55],
    [14,13,16,24,40,57,69,56],
    [14,17,22,29,51,87,80,62],
    [18,22,37,56,68,109,103,77],
    [24,35,55,64,81,104,113,92],
    [49,64,78,87,103,121,120,101],
    [72,92,95,98,112,100,103,99],
], dtype=np.float64)


def _make_idct_1d():
    u = np.arange(8, dtype=np.float64)
    y = np.arange(8, dtype=np.float64)[:, None]
    alpha = np.full(8, math.sqrt(2.0 / 8.0))
    alpha[0] = math.sqrt(1.0 / 8.0)
    return alpha[None, :] * np.cos((2.0 * y + 1.0) * u[None, :] * math.pi / 16.0)


_IDCT_1D = _make_idct_1d()


# Standard baseline Huffman tables are obtained from Pillow's non-optimized
# encoder, rather than copying a third-party recovery implementation.
# subsampling: 2 -> 4:2:0 (2x2), 1 -> 4:2:2 (2x1), 0 -> 4:4:4 (1x1),
# 3 -> 4:4:0 (1x2), 4 -> 4:1:1 (4x1), 5 -> 1x4, -1 -> 1-channel grayscale (1x1).
@lru_cache(maxsize=64)
def header(quality, subsampling):
    b = io.BytesIO()
    if subsampling == -1:
        Image.new('L', (16, 16)).save(b, 'JPEG', quality=quality, optimize=False)
    else:
        pil_sub = 1 if subsampling in (3, 4, 5) else subsampling
        Image.new('RGB', (16, 16)).save(b, 'JPEG', quality=quality, subsampling=pil_sub, optimize=False)
    d = bytearray(b.getvalue())
    i = 2
    tables = {}
    codebook = {}
    quant = {}
    sof = None
    while i < len(d):
        k = d[i + 1]
        n = int.from_bytes(d[i + 2:i + 4], 'big')
        part = d[i + 4:i + 2 + n]
        if k == 0xc0:
            sof = i + 4
            if subsampling == 3:
                # 4:4:0 (sx=1, sy=2): modify Y sampling factor byte from 0x21 to 0x12.
                d[sof + 7] = 0x12
            elif subsampling == 4:
                # 4:1:1 (sx=4, sy=1)
                d[sof + 7] = 0x41
            elif subsampling == 5:
                # 1x4 (sx=1, sy=4)
                d[sof + 7] = 0x14
        if k == 0xdb:
            j = 0
            while j < len(part):
                t = part[j]
                quant[t] = part[j + 1]
                j += 65
        if k == 0xc4:
            j = 0
            while j < len(part):
                t = part[j]
                counts = part[j + 1:j + 17]
                j += 17
                lookup = [0] * 65536
                enc = {}
                c = 0
                for bits, count in enumerate(counts, 1):
                    for _ in range(count):
                        v = part[j]
                        j += 1
                        enc[v] = (c, bits)
                        start = c << (16 - bits)
                        stop = start + (1 << (16 - bits))
                        lookup[start:stop] = [(bits << 8) | v] * (stop - start)
                        c += 1
                    c <<= 1
                tables[t] = lookup
                codebook[t] = enc
        i += 2 + n
        if k == 0xda:
            return bytes(d[:i]), sof, tables, codebook, quant
    raise RecoveryError('No se pudo generar cabecera JPEG estándar.')


def find_eoi_candidates(payload):
    """Locate plausible JPEG EOI offsets after KNOWN_PREFIX.

    Handles standard trailing EOI, Samsung SEFT trailers, zero padding, and
    appended Motion Photo / XMP / secondary payloads after the main image EOI.
    """
    n = len(payload)
    hits = []
    pos = n
    while len(hits) < 12:
        eoi = payload.rfind(b'\xff\xd9', KNOWN_PREFIX, pos)
        if eoi <= KNOWN_PREFIX:
            break
        hits.append(eoi)
        pos = eoi
    if not hits:
        raise RecoveryError('No se encontró EOI JPEG conservado.')

    def _trailing_ok(eoi):
        tail = payload[eoi + 2:]
        if not tail:
            return True
        if len(tail) <= 4096 and (tail.endswith(b'SEFT') or not tail.strip(b'\x00\xff')):
            return True
        # Motion Photo / appended MP4 / XMP / Samsung SEFT / embedded secondary JPEG.
        if (
            b'ftyp' in tail[:64]
            or tail.startswith((b'\xff\xd8', b'<?xpacket', b'<x:xmpmeta', b'Exif'))
            or tail.endswith(b'SEFT')
        ):
            return True
        return False

    ordered = [e for e in hits if _trailing_ok(e)]
    if not ordered:
        raise RecoveryError('No se encontró EOI JPEG conservado.')
    # Prefer the earliest EOI immediately preceding an appended container if the
    # last EOI is too close to the end of a Motion Photo MP4 or secondary image,
    # while still trying the final EOI first for standard files.
    return ordered


def strip_trailing_metadata(d):
    """Strip legal trailing COM/APPn metadata and 0xFF fill bytes before EOI.

    Returns (scan_bytes, extra_markers) where scan_bytes has trailing COM/APPn
    removed and trailing legal 0xFF fill bytes trimmed. If internal markers
    remain inside scan_bytes, returns them for explicit diagnosis.
    """
    # Trim legal 0xFF fill bytes right before EOI (ITU-T T.81 B.1.1.2).
    end = len(d)
    while end > 0 and d[end - 1] == 0xff:
        # Preserve stuffed 0xFF 0x00 if preceding byte is not 0xFF, only trim trailing 0xFFs.
        end -= 1
    d = d[:end]

    # Find the earliest marker position whose suffix to len(d) is a valid chain
    # of COM (0xFE) / APP0..APP15 (0xE0..0xEF) segments. Scanning candidate
    # start positions allows preceding RST markers to coexist with trailing COM/APPn.
    all_hits = [m.start() for m in _NON_STUFFED_MARKER.finditer(d)]
    for start in all_hits:
        cur = start
        valid_chain = True
        while cur < len(d):
            if d[cur] != 0xff:
                valid_chain = False
                break
            while cur < len(d) and d[cur] == 0xff:
                cur += 1
            if cur >= len(d):
                break
            mk = d[cur]
            if not (mk == 0xfe or 0xe0 <= mk <= 0xef):
                valid_chain = False
                break
            if cur + 3 > len(d):
                valid_chain = False
                break
            seg_len = int.from_bytes(d[cur + 1:cur + 3], 'big')
            if seg_len < 2 or cur + 1 + seg_len > len(d):
                valid_chain = False
                break
            cur += 1 + seg_len
        if valid_chain and cur == len(d):
            d = d[:start]
            while d.endswith(b'\xff'):
                d = d[:-1]
            break

    markers = []
    for mm in _NON_STUFFED_MARKER.finditer(d):
        idx = mm.end()
        if idx < len(d):
            markers.append((mm.start(), d[idx]))
    return d, markers


def diagnose_internal_markers(d, markers):
    """Distinguish restart markers, progressive SOF2 scans, and unknown markers."""
    codes = [mk for _, mk in markers]
    if all(0xd0 <= mk <= 0xd7 for mk in codes):
        return 'JPEG contiene marcadores de reinicio (RST).'
    # Check for structurally valid SOS (0xDA) or DHT (0xC4) segments typical of progressive JPEG.
    valid_sos = 0
    valid_dht = 0
    for pos, mk in markers:
        # Advance past consecutive 0xFF fill bytes to marker byte.
        k = pos
        while k < len(d) and d[k] == 0xff:
            k += 1
        if k + 3 > len(d):
            continue
        seg_len = int.from_bytes(d[k + 1:k + 3], 'big')
        if seg_len < 2 or k + 1 + seg_len > len(d):
            continue
        if mk == 0xda and seg_len >= 8:
            ns = d[k + 3]
            if 1 <= ns <= 4 and seg_len == 6 + 2 * ns:
                ss, se, ah_al = d[k + 4 + 2 * ns:k + 7 + 2 * ns]
                if ss <= se <= 63 and (ss > 0 or se < 63 or ah_al != 0):
                    valid_sos += 1
        elif mk == 0xc4 and seg_len >= 19:
            tc_th = d[k + 3]
            if (tc_th >> 4) in (0, 1) and (tc_th & 15) <= 3:
                valid_dht += 1
    if valid_sos > 0 or valid_dht > 0:
        return (
            f'JPEG_PROGRESIVO_SOF2: se detectaron marcadores internos de escaneo '
            f'progresivo ({valid_sos} SOS espectrales/aprox., {valid_dht} DHT) en el sufijo; '
            f'la reconstrucción fiel sin DC/cabecera SOF2 no es viable sin inventar contenido.'
        )
    return 'JPEG contiene marcadores internos o perfil no admitido.'


def entropy(payload):
    last_err = None
    for eoi in find_eoi_candidates(payload):
        d = payload[KNOWN_PREFIX:eoi]
        # The encrypted boundary may bisect a stuffed pair. Skip only the invalid
        # leading marker, never silently concatenate across a restart marker.
        if d and d[0] == 0xff and len(d) > 1 and d[1] != 0:
            d = d[1:]
        d, markers = strip_trailing_metadata(d)
        if markers:
            last_err = RecoveryError(diagnose_internal_markers(d, markers))
            continue
        return d.replace(b'\xff\x00', b'\xff')
    if last_err is not None:
        raise last_err
    raise RecoveryError('No se encontró EOI JPEG conservado.')


class Reader:
    def __init__(self, d, tables, comp_tables=None):
        self.d = d + b'\0\0\0'
        self.end = len(d) * 8
        self.t = tables
        self.ct = comp_tables or ((0, 16), (1, 17), (1, 17))

    def peek(self, p):
        i = p >> 3
        return ((self.d[i] << 16 | self.d[i + 1] << 8 | self.d[i + 2]) >> (8 - (p & 7))) & 65535

    def block(self, p, comp):
        dc_id, ac_id = self.ct[comp]
        dct = self.t[dc_id]
        act = self.t[ac_id]
        if p >= self.end:
            return None
        val = dct[self.peek(p)]
        bits = val >> 8
        n = val & 255
        if not bits or n > 11 or p + bits + n > self.end:
            return None
        p += bits
        dc = 0
        if n:
            dc = self.peek(p) >> (16 - n)
            p += n
            if dc < 1 << (n - 1):
                dc -= ((1 << n) - 1)
        ac_start = p
        k = 1
        while k < 64:
            if p >= self.end:
                return None
            v = act[self.peek(p)]
            bits = v >> 8
            x = v & 255
            if not bits:
                return None
            p += bits
            if x == 0:
                break
            if x == 240:
                k += 16
            else:
                run = x >> 4
                n = x & 15
                if not n or n > 10:
                    return None
                k += run
                if k >= 64:
                    return None
                p += n
                k += 1
            if k > 64 or p > self.end:
                return None
        return p, dc, ac_start

    def mcu(self, p, layout):
        dd = []
        info = []
        for c in layout:
            a = self.block(p, c)
            if a is None:
                return None
            q, dc, ac = a
            dd.append(dc)
            info.append((p, ac, q, c))
            p = q
        return p, dd, info

    def tail(self, p, layout, min_mcus=40, allow_zero_pad=False):
        vals = []
        starts = []
        while self.end - p > 7:
            a = self.mcu(p, layout)
            if a is None:
                return None
            starts.append(p)
            p, dc, _ = a
            vals.append(dc)
        rem = self.end - p
        if p > self.end:
            return None
        if rem:
            pad = self.peek(p) >> (16 - rem)
            valid_pads = (0, (1 << rem) - 1) if allow_zero_pad else ((1 << rem) - 1,)
            if pad not in valid_pads:
                return None
        if len(vals) < min_mcus:
            return None
        return np.array(vals, dtype=np.int32), starts, p

    def decode_blocks(self, p, layout, max_mcus=None):
        """Decode full 64-coefficient (DC diff + AC) blocks for IDCT edge width inference."""
        blocks_all = []
        while self.end - p > 7:
            if max_mcus is not None and len(blocks_all) >= max_mcus:
                break
            mcu_b = []
            for comp in layout:
                dc_id, ac_id = self.ct[comp]
                dct = self.t[dc_id]
                act = self.t[ac_id]
                if p >= self.end:
                    return None
                val = dct[self.peek(p)]
                bits = val >> 8
                n = val & 255
                if not bits or n > 11 or p + bits + n > self.end:
                    return None
                p += bits
                dc = 0
                if n:
                    dc = self.peek(p) >> (16 - n)
                    p += n
                    if dc < 1 << (n - 1):
                        dc -= ((1 << n) - 1)
                coeffs = np.zeros(64, dtype=np.int16)
                coeffs[0] = dc
                k = 1
                while k < 64:
                    if p >= self.end:
                        return None
                    v = act[self.peek(p)]
                    bits = v >> 8
                    x = v & 255
                    if not bits:
                        return None
                    p += bits
                    if x == 0:
                        break
                    if x == 240:
                        k += 16
                    else:
                        run = x >> 4
                        n = x & 15
                        if not n or n > 10:
                            return None
                        k += run
                        if k >= 64 or p + n > self.end:
                            return None
                        ac_val = self.peek(p) >> (16 - n)
                        p += n
                        if ac_val < 1 << (n - 1):
                            ac_val -= ((1 << n) - 1)
                        coeffs[k] = ac_val
                        k += 1
                    if k > 64 or p > self.end:
                        return None
                mcu_b.append(coeffs)
            blocks_all.append(mcu_b)
        return np.array(blocks_all, dtype=np.int16)


def width_guess_idct_edges(blocks_all, sy, sx, components=3):
    """Infer MCU row width via 2D IDCT top/bottom 8x8 pixel seam continuity.

    Uses both cumulative DC and exact AC coefficients to compare the bottom pixel
    seam of MCU i (with linear gradient extrapolation 1.5*r7 - 0.5*r6) against the
    top pixel seam of MCU i + w (1.5*r0 - 0.5*r1). Achieves high SNR even on short
    surviving tails (2.2 - 5 rows) and smooth/low-contrast images.
    """
    n = len(blocks_all)
    l = sy * sx
    lo = 8 if n < 500 else 12
    hi = min(512, int(n / 2.2))
    if hi < lo:
        return None
    y_coeffs = blocks_all[:, :l, :].astype(np.float64)
    y_coeffs[:, :, 0] = np.cumsum(y_coeffs[:, :, 0].reshape(-1)).reshape(n, l)
    grid = np.zeros((n, l, 8, 8), dtype=np.float64)
    grid[:, :, _ZZ_R, _ZZ_C] = y_coeffs
    grid *= (_BASE_LUMA_Q * 0.4)[None, None, :, :]

    top_g = grid[:, :sx, :, :]
    bot_g = grid[:, (sy - 1) * sx:l, :, :]
    top_x = np.einsum('nsuv,xv->nsux', top_g, _IDCT_1D)
    bot_x = np.einsum('nsuv,xv->nsux', bot_g, _IDCT_1D)

    top_r0 = np.einsum('u,nsux->nsx', _IDCT_1D[0], top_x).reshape(n, sx * 8)
    top_r1 = np.einsum('u,nsux->nsx', _IDCT_1D[1], top_x).reshape(n, sx * 8)
    bot_r7 = np.einsum('u,nsux->nsx', _IDCT_1D[7], bot_x).reshape(n, sx * 8)
    bot_r6 = np.einsum('u,nsux->nsx', _IDCT_1D[6], bot_x).reshape(n, sx * 8)

    scale = max(float(np.percentile(bot_r7, 95) - np.percentile(bot_r7, 5)), 10.0)
    b7_n = bot_r7 / scale
    t0_n = top_r0 / scale
    bot_e = (1.5 * bot_r7 - 0.5 * bot_r6) / scale
    top_e = (1.5 * top_r0 - 0.5 * top_r1) / scale

    if components == 3:
        cb = np.cumsum(blocks_all[:, l, 0].astype(np.float64))
        cr = np.cumsum(blocks_all[:, l + 1, 0].astype(np.float64))
        cb /= max(float(np.percentile(cb, 95) - np.percentile(cb, 5)), 1.0)
        cr /= max(float(np.percentile(cr, 95) - np.percentile(cr, 5)), 1.0)

    stride = max(1, n // 8000)
    scores = []
    for w in range(lo, hi + 1):
        d0 = np.abs(b7_n[:-w:stride] - t0_n[w::stride])
        de = np.abs(bot_e[:-w:stride] - top_e[w::stride])
        s_y = 0.55 * float(np.mean(np.minimum(d0, 0.5))) + 0.45 * float(np.mean(np.minimum(de, 0.6)))
        if components == 3:
            s_c = 0.5 * (
                float(np.mean(np.minimum(np.abs(cb[:-w:stride] - cb[w::stride]), 0.5)))
                + float(np.mean(np.minimum(np.abs(cr[:-w:stride] - cr[w::stride]), 0.5)))
            )
            sc = 0.78 * s_y + 0.22 * s_c
        else:
            sc = s_y
        scores.append((sc, w))
    scores.sort()
    loc = {w: s for s, w in scores}
    candidates = [(s, w) for s, w in scores if all(s <= loc.get(w + k, 999) for k in (-2, -1, 1, 2))]
    if not candidates:
        return None
    best = candidates[0]
    for s, k in candidates[:12]:
        if k < best[1] and abs(best[1] / k - round(best[1] / k)) < 0.025 and s < best[0] * 1.15:
            best = (s, k)
    score, w = best
    baseline = float(np.median([x[0] for x in scores]))
    if not baseline:
        return None
    ratio = score / baseline
    rows = n // w
    # Short tails (2..3 rows) require a sharper seam-continuity dip to prevent false positives.
    max_ratio = 0.62 if rows < 4 else (0.72 if n < 500 else 0.80)
    if ratio > max_ratio or (n < 500 and w == lo):
        return None
    # Same-axis 2x1 vs 1x2 disambiguation using decoded Y DC blocks.
    if l == 2 and n > w + 2:
        y_blocks = y_coeffs[:, :, 0]
        y_scale = max(float(np.percentile(y_blocks, 90) - np.percentile(y_blocks, 10)), 1.0)
        yb = y_blocks / y_scale
        h_same = 0.5 * (
            float(np.mean(np.minimum(np.abs(yb[:-1, 0] - yb[1:, 0]), 0.5)))
            + float(np.mean(np.minimum(np.abs(yb[:-1, 1] - yb[1:, 1]), 0.5)))
        )
        h_cross = float(np.mean(np.minimum(np.abs(yb[:-1, 1] - yb[1:, 0]), 0.5)))
        v_same = 0.5 * (
            float(np.mean(np.minimum(np.abs(yb[:-w, 0] - yb[w:, 0]), 0.5)))
            + float(np.mean(np.minimum(np.abs(yb[:-w, 1] - yb[w:, 1]), 0.5)))
        )
        v_cross = float(np.mean(np.minimum(np.abs(yb[:-w, 1] - yb[w:, 0]), 0.5)))
        ev_12 = (h_cross - h_same) + (v_same - v_cross)
        if (sx, sy) == (2, 1) and ev_12 > 0:
            ratio += min(0.12, ev_12)
        elif (sx, sy) == (1, 2) and ev_12 < 0:
            ratio += min(0.12, -ev_12)
    return w, ratio


def width_guess(dc, sy, sx, absolute=False, components=3):
    # Relative DC values for a continuous scan, absolute values when reset
    # intervals were recovered. Estimate vertical periodicity without filename.
    n = len(dc)
    l = sy * sx
    y_blocks = dc[:, :l] if absolute else np.cumsum(dc[:, :l].reshape(-1), dtype=np.int64).reshape(n, l)
    y = y_blocks.mean(axis=1)
    if components == 1:
        scale = max(float(np.percentile(y, 90) - np.percentile(y, 10)), 1.0)
        f = (y / scale)[:, None]
        weights = np.array([1.0])
        cb = cr = None
    else:
        cb = dc[:, l] if absolute else np.cumsum(dc[:, l], dtype=np.int64)
        cr = dc[:, l + 1] if absolute else np.cumsum(dc[:, l + 1], dtype=np.int64)
        feats = []
        for a in (y, cb, cr):
            scale = max(float(np.percentile(a, 90) - np.percentile(a, 10)), 1.0)
            feats.append(a / scale)
        f = np.stack(feats, axis=-1)
        weights = np.array([0.6, 0.2, 0.2])
    # Short tails need fewer rows, but require a stronger periodicity signal.
    hi = min(1000 if absolute else 512, n // (4 if n < 500 else 5))
    lo = 4 if n < 500 else 12
    if hi < lo:
        return None
    stride = max(1, n // 16000)
    scores = []
    for w in range(lo, hi + 1):
        diff = np.abs(f[w::stride] - f[:-w:stride])
        score = float(np.mean(np.minimum(diff, 0.5) * weights))
        scores.append((score, w))
    scores.sort()
    loc = {w: s for s, w in scores}
    # Do not extrapolate geometry when all offsets look alike.
    candidates = [(s, w) for s, w in scores if all(s <= loc.get(w + k, 999) for k in (-2, -1, 1, 2))]
    if not candidates:
        return None
    best = candidates[0]
    for s, k in candidates[:12]:
        if k < best[1] and abs(best[1] / k - round(best[1] / k)) < 0.025 and s < best[0] * 1.18:
            best = (s, k)
    score, w = best
    baseline = float(np.median([x[0] for x in scores]))
    if not baseline or score / baseline > (0.64 if n < 500 else 0.82):
        return None
    if n < 500 and w == lo:
        return None
    ratio = score / baseline
    # Disambiguate 2x1 (horizontal pair [Y0, Y1]) vs 1x2 (vertical pair [Y0 / Y1])
    # using directionally unbiased same-axis comparisons (invariant to H/V contrast bias):
    # - Horizontally: in 2x1 Y1[k] touches Y0[k+1] (h_cross < h_same); in 1x2 h_same < h_cross.
    # - Vertically:   in 1x2 Y1[k] touches Y0[k+w] (v_cross < v_same); in 2x1 v_same < v_cross.
    if l == 2 and n > w + 2:
        y_scale = max(float(np.percentile(y_blocks, 90) - np.percentile(y_blocks, 10)), 1.0)
        yb = y_blocks / y_scale
        h_same = 0.5 * (
            float(np.mean(np.minimum(np.abs(yb[:-1, 0] - yb[1:, 0]), 0.5)))
            + float(np.mean(np.minimum(np.abs(yb[:-1, 1] - yb[1:, 1]), 0.5)))
        )
        h_cross = float(np.mean(np.minimum(np.abs(yb[:-1, 1] - yb[1:, 0]), 0.5)))
        v_same = 0.5 * (
            float(np.mean(np.minimum(np.abs(yb[:-w, 0] - yb[w:, 0]), 0.5)))
            + float(np.mean(np.minimum(np.abs(yb[:-w, 1] - yb[w:, 1]), 0.5)))
        )
        v_cross = float(np.mean(np.minimum(np.abs(yb[:-w, 1] - yb[w:, 0]), 0.5)))
        ev_12 = (h_cross - h_same) + (v_same - v_cross)
        if (sx, sy) == (2, 1) and ev_12 > 0:
            ratio += min(0.12, ev_12)
        elif (sx, sy) == (1, 2) and ev_12 < 0:
            ratio += min(0.12, -ev_12)
    return w, ratio, y, cb, cr


def write_bits(d, start, stop, replacements):
    # The exact entropy bits are copied except the first DC of each component.
    # Process large segments with integer shifts, not a bit-by-bit Python loop.
    acc = 0
    bits = 0

    def push(value, n):
        nonlocal acc, bits
        if n <= 0:
            return
        acc = (acc << n) | value
        bits += n

    def copy(a, b):
        if b <= a:
            return
        begin = a // 8
        end = (b + 7) // 8
        v = int.from_bytes(d[begin:end], 'big')
        excess = end * 8 - b
        push((v >> excess) & ((1 << (b - a)) - 1), b - a)

    cursor = start
    for a, b, val, k in replacements:
        copy(cursor, a)
        push(val, k)
        cursor = b
    copy(cursor, stop)
    fill = (-bits) % 8
    push((1 << fill) - 1, fill)
    return acc.to_bytes(bits // 8, 'big').replace(b'\xff', b'\xff\0')


def _try_layouts(d, reader, layouts, profile, allow_zero_pad=False, max_scan_bits=4096, use_idct_fallback=True):
    choices = []
    # Adaptive probe lengths prevent high-bitrate short tails (<112 MCUs) from failing prematurely.
    step1 = 6 if len(d) < 16000 else (8 if len(d) < 48000 else 16)
    step2 = 6 if len(d) < 16000 else (16 if len(d) < 48000 else 64)
    min_mcus = 18 if len(d) < 32000 else 24
    scan_limit = min(max_scan_bits, max(0, reader.end - 32))

    for sx, sy, sub, comps in layouts:
        layout = (0,) if comps == 1 else (0,) * (sx * sy) + (1, 2)
        states = {}
        for p0 in range(scan_limit):
            p = p0
            for _ in range(step1):
                a = reader.mcu(p, layout)
                if a is None:
                    break
                p = a[0]
            else:
                # Keep the LATEST start bit reaching a converged state p as well as the first
                # (avoids a false early self-sync p0=0 shadowing the true MCU boundary).
                if p not in states:
                    states[p] = [p0]
                elif len(states[p]) == 1:
                    states[p].append(p0)
                else:
                    states[p][1] = p0
        viable = {}
        for p, p0_list in states.items():
            q = p
            ok = True
            for _ in range(step2):
                if reader.end - q <= 7:
                    # Reached clean end early on a short high-bitrate tail: still viable!
                    break
                a = reader.mcu(q, layout)
                if a is None:
                    ok = False
                    break
                q = a[0]
            if ok:
                # Prefer the later start bit (less chance of leading garbage before self-sync)
                viable.setdefault(q, p0_list[-1])
        for p0 in list(viable.values())[:24]:
            result = reader.tail(p0, layout, min_mcus=min_mcus, allow_zero_pad=allow_zero_pad)
            if result is None:
                continue
            dc, starts, end = result
            guess = width_guess(dc, sy, sx, components=comps)
            method = 'dc'
            if not guess and use_idct_fallback and len(dc) >= 20:
                blks = reader.decode_blocks(p0, layout, max_mcus=len(dc))
                if blks is not None and len(blks) == len(dc):
                    ig = width_guess_idct_edges(blks, sy, sx, components=comps)
                    if ig is not None:
                        guess = ig
                        method = 'idct_edge'
            if profile and not guess:
                w = (profile.width + sx * 8 - 1) // (sx * 8)
                if 2 * w <= len(dc) <= w * ((profile.height + sy * 8 - 1) // (sy * 8)):
                    guess = (w, 0.84)
                    method = 'profile'
            if guess:
                w, conf, *_ = guess
                choices.append((conf, -len(dc), sx, sy, sub, comps, layout, dc, starts, end, w, method))
    return choices


def _patch_sos_tables(hdr_ba, comp_tables):
    """Rewrite SOS table selector bytes in a generated standard header to match comp_tables."""
    sos = hdr_ba.rfind(b'\xff\xda')
    if sos < 2:
        return
    ns = hdr_ba[sos + 4]
    for k in range(min(ns, len(comp_tables))):
        dc_id, ac_id = comp_tables[k]
        hdr_ba[sos + 6 + 2 * k] = ((dc_id & 15) << 4) | ((ac_id - 16) & 15)


def reconstruct(src, quality=0, profile=None):
    payload = src[:-FOOTER]
    eois = find_eoi_candidates(payload)
    last_err = None
    for eoi in eois:
        raw_scan = payload[KNOWN_PREFIX:eoi]
        if raw_scan and raw_scan[0] == 0xff and len(raw_scan) > 1 and raw_scan[1] != 0:
            raw_scan = raw_scan[1:]
        raw_scan, markers = strip_trailing_metadata(raw_scan)
        if markers:
            last_err = RecoveryError(diagnose_internal_markers(raw_scan, markers))
            continue
        d_base = raw_scan.replace(b'\xff\x00', b'\xff')
        if len(d_base) < 32:
            last_err = RecoveryError('Sufijo JPEG demasiado pequeño.')
            continue
        _, _, std_tables, _, _ = header(97, 2)
        d = d_base
        tables = profile.tables if profile else std_tables
        comp_tables = profile.comp_tables if profile else ((0, 16), (1, 17), (1, 17))
        reader = Reader(d, tables, comp_tables)
        extra_note = ''

        if profile:
            layouts = [(profile.sx, profile.sy, -1 if profile.components == 1 else 0, profile.components)]
            choices = _try_layouts(d, reader, layouts, profile, allow_zero_pad=False)
            if not choices:
                # Try encoder zero-bit padding / single trailing 0x00 pad byte on reference profile.
                for d_cand in (d_base, d_base[:-1] if d_base.endswith(b'\x00') else None):
                    if d_cand is None or len(d_cand) < 32:
                        continue
                    r_cand = Reader(d_cand, tables, comp_tables)
                    choices = _try_layouts(d_cand, r_cand, layouts, profile, allow_zero_pad=True)
                    if choices:
                        d, reader = d_cand, r_cand
                        break
        else:
            # Pass 1: Standard 3-component layouts (4:2:0, 4:2:2, 4:4:0, 4:4:4), strict 1-bit pad.
            choices = _try_layouts(d, reader, [(2, 2, 2, 3), (2, 1, 1, 3), (1, 2, 3, 3), (1, 1, 0, 3)], None)
            if not choices:
                # Pass 2: Standard 1-component grayscale baseline, strict 1-bit pad.
                _, _, gray_tables, _, _ = header(97, -1)
                gray_reader = Reader(d, gray_tables, ((0, 16),))
                choices = _try_layouts(d, gray_reader, [(1, 1, -1, 1)], None)
                if choices:
                    reader = gray_reader
                    comp_tables = ((0, 16),)
            if not choices:
                # Pass 3: Device-independent encoder quirks & extended standard configurations:
                # Try common layouts with 0-bit padding and optional trailing 0x00 byte first (fast),
                # then extended layouts (4:1:1, 1x4), shared Huffman tables, and 1-comp chroma.
                d_variants = [d_base]
                if d_base.endswith(b'\x00') and len(d_base) > 33:
                    d_variants.append(d_base[:-1])
                fallback_configs = [
                    (std_tables, ((0, 16), (1, 17), (1, 17)), [(2, 2, 2, 3), (2, 1, 1, 3), (1, 2, 3, 3), (1, 1, 0, 3)], 'relleno flexible'),
                    (std_tables, ((0, 16), (1, 17), (1, 17)), [(4, 1, 4, 3), (1, 4, 5, 3)], 'submuestreo 4:1:1/1x4'),
                    (std_tables, ((0, 16), (0, 16), (0, 16)), [(2, 2, 2, 3), (2, 1, 1, 3), (1, 1, 0, 3)], 'tablas Huffman compartidas'),
                    (std_tables, ((0, 16), (0, 17), (0, 17)), [(2, 2, 2, 3), (2, 1, 1, 3), (1, 1, 0, 3)], 'tabla DC compartida'),
                    (std_tables, ((0, 16), (1, 16), (1, 16)), [(2, 2, 2, 3), (2, 1, 1, 3), (1, 1, 0, 3)], 'tabla AC compartida'),
                    (std_tables, ((1, 17),), [(1, 1, -1, 1)], 'canal croma único'),
                ]
                for fb_tables, fb_ct, fb_layouts, fb_label in fallback_configs:
                    for d_cand in d_variants:
                        r_cand = Reader(d_cand, fb_tables, fb_ct)
                        choices = _try_layouts(
                            d_cand, r_cand, fb_layouts, None,
                            allow_zero_pad=True, max_scan_bits=2048,
                        )
                        if choices:
                            d, reader, comp_tables = d_cand, r_cand, fb_ct
                            extra_note = f' ({fb_label})'
                            break
                    if choices:
                        break

        if not choices:
            last_err = RecoveryError('No se pudo sincronizar JPEG estándar o deducir ancho con confianza.')
            continue
        conf, _, sx, sy, sub, comps, layout, dc, starts, end, w, width_method = min(choices, key=lambda x: (x[0], x[1]))
        skip = len(dc) % w
        rows = len(dc) // w
        min_rows = 2 if width_method == 'idct_edge' else 4
        if rows < min_rows or rows * sy * 8 > 10000 or w * sx * 8 > 10000:
            last_err = RecoveryError('Geometría JPEG deducida fuera de rango.')
            continue
        start = starts[skip]
        dc = dc[skip:]
        # Estimate contrast from relative luma DC range; keep manual override.
        if profile:
            est_quality = None
        elif quality == 0:
            y = np.cumsum(dc[:, :sx * sy].reshape(-1), dtype=np.int64)
            delta = float(np.percentile(y, 99) - np.percentile(y, 1)) / 8.0
            if 10.0 <= delta < 180.0:
                target = max(1, min(16, round(205.0 / delta)))
                est_quality = min(range(60, 99), key=lambda q: (abs(header(q, sub)[4][0] - target), abs(q - 95)))
            else:
                est_quality = 95
        else:
            est_quality = quality
        if profile:
            hdr, sof, enc, _q = profile.header, profile.sof, profile.codes, profile.quant
        else:
            if comps == 1 and comp_tables == ((1, 17),):
                # Build a valid 1-component header that carries chroma DHT (table 1 / 17).
                hdr_c, _, _, enc, _ = header(est_quality, 2)
                # Extract DHT segment from 3-comp header and inject into 1-comp header
                hdr_g, sof, _, _, _ = header(est_quality, -1)
                sos_g = hdr_g.rfind(b'\xff\xda')
                # Grab all DHT segments from hdr_c
                dht_segs = bytearray()
                ii = 2
                while ii < len(hdr_c) - 2:
                    mk = hdr_c[ii + 1]
                    ln = int.from_bytes(hdr_c[ii + 2:ii + 4], 'big')
                    if mk == 0xc4:
                        dht_segs.extend(hdr_c[ii:ii + 2 + ln])
                    ii += 2 + ln
                    if mk == 0xda:
                        break
                hdr = hdr_g[:sos_g] + bytes(dht_segs) + hdr_g[sos_g:]
            else:
                hdr, sof, _, enc, _q = header(est_quality, sub)
        # Centre DC image distribution conservatively because the lost initial
        # absolute predictors are unknowable. Preserve all AC coefficients.
        l = sx * sy
        comp_arrays = [(0, dc[:, :l].reshape(-1))]
        if comps == 3:
            comp_arrays.extend([(1, dc[:, l]), (2, dc[:, l + 1])])
        fix = {}
        for c, ar in comp_arrays:
            cumulative = np.cumsum(ar, dtype=np.int64)
            median = float(np.median(cumulative))
            lower = float(np.percentile(cumulative, 1))
            upper = float(np.percentile(cumulative, 99))
            mid = (lower + upper) / 2.0
            shift = int(round(-mid if c == 0 else -median))
            fix[c] = max(-2047, min(2047, int(ar[0]) + shift))
        first = reader.mcu(start, layout)
        replacements = []
        seen = set()
        for a, b, _e, c in first[2]:
            if c in seen:
                continue
            seen.add(c)
            v = fix[c]
            n = abs(v).bit_length()
            dc_id = comp_tables[c][0]
            book = enc[dc_id]
            if n not in book:
                allowed = [k for k in book if k <= 11]
                if not allowed:
                    raise RecoveryError('Referencia sin códigos DC válidos.')
                n = min(allowed, key=lambda k: abs(k - n))
                mag = 0 if n == 0 else min((1 << n) - 1, max(1 << (n - 1), abs(v)))
                v = mag if v >= 0 else -mag
            code, k = book[n]
            val = v if v >= 0 else v + (1 << n) - 1
            replacements.append((a, b, (code << n) | val, k + n))
        hdr_ba = bytearray(hdr)
        height = rows * sy * 8
        width = w * sx * 8
        hdr_ba[sof + 1:sof + 3] = height.to_bytes(2, 'big')
        hdr_ba[sof + 3:sof + 5] = width.to_bytes(2, 'big')
        if not profile:
            _patch_sos_tables(hdr_ba, comp_tables)
        out = bytes(hdr_ba) + write_bits(d, start, end, replacements) + b'\xff\xd9'
        with Image.open(io.BytesIO(out), formats=["JPEG"]) as im:
            im.load()
            if im.size != (width, height):
                raise RecoveryError('JPEG de salida no valida.')
        sub_label = '1x1 (grises)' if comps == 1 else f'{sx}x{sy}'
        return out, dict(
            ancho=width,
            alto=height,
            confianza_geometria=round(1 - conf, 3),
            metodo_geometria='bordes_IDCT' if width_method == 'idct_edge' else width_method,
            calidad_estimada=est_quality,
            submuestreo=sub_label,
            coeficientes_originales='AC_Y_DIFERENCIAS_DC_POSTERIORES_AL_PRIMER_MCU',
            parametros_estimados=(
                ['ancho', 'alto', 'dc_inicial', 'tablas_referencia']
                if profile
                else ['ancho', 'alto', 'submuestreo', 'cuantizacion', 'dc_inicial']
            ),
            pixeles_reconstruidos='DERIVADOS_DE_COEFICIENTES_ORIGINALES_Y_PARAMETROS_ESTIMADOS',
            perfil=('JPEG con referencia' if profile else ('JPEG escala de grises' if comps == 1 else 'JPEG estándar')) + extra_note,
            nota=(
                'Tablas de referencia, geometría y DC estimados; coeficientes AC y diferencias DC posteriores originales.'
                if profile
                else 'Geometría, cuantización y DC inicial estimados; coeficientes AC y diferencias DC posteriores originales.'
            ),
        )
    if last_err is not None:
        raise last_err
    raise RecoveryError('No se pudo sincronizar JPEG estándar o deducir ancho con confianza.')

