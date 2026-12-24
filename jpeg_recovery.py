"""Independent baseline-JPEG suffix reconstruction (standard Huffman tables).

The encrypted prefix is never decoded. Geometry and DC offsets are inferred
from surviving differential coefficients. This is not exact decryption.
"""
import io
import re
from functools import lru_cache
import numpy as np
from PIL import Image
from png_recovery import RecoveryError, KNOWN_PREFIX, FOOTER

_NON_STUFFED_MARKER = re.compile(rb'\xff+(?!\x00)')


# Standard baseline Huffman tables are obtained from Pillow's non-optimized
# encoder, rather than copying a third-party recovery implementation.
# subsampling: 2 -> 4:2:0 (2x2), 1 -> 4:2:2 (2x1), 0 -> 4:4:4 (1x1),
# 3 -> 4:4:0 (1x2), -1 -> 1-channel grayscale (1x1).
@lru_cache(maxsize=64)
def header(quality, subsampling):
    b = io.BytesIO()
    if subsampling == -1:
        Image.new('L', (16, 16)).save(b, 'JPEG', quality=quality, optimize=False)
    else:
        pil_sub = 1 if subsampling == 3 else subsampling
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

    def tail(self, p, layout, min_mcus=40):
        vals = []
        starts = []
        while self.end - p > 7:
            a = self.mcu(p, layout)
            if a is None:
                return None
            starts.append(p)
            p, dc, _ = a
            vals.append(dc)
        if p > self.end or (self.end - p and self.peek(p) >> (16 - (self.end - p)) != (1 << (self.end - p)) - 1):
            return None
        if len(vals) < min_mcus:
            return None
        return np.array(vals, dtype=np.int32), starts, p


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


def _try_layouts(d, reader, layouts, profile):
    choices = []
    for sx, sy, sub, comps in layouts:
        layout = (0,) if comps == 1 else (0,) * (sx * sy) + (1, 2)
        states = {}
        for p0 in range(min(4096, reader.end - 32)):
            p = p0
            for _ in range(8 if len(d) < 32000 else 16):
                a = reader.mcu(p, layout)
                if a is None:
                    break
                p = a[0]
            else:
                if p not in states:
                    states[p] = p0
        viable = {}
        for p, p0 in states.items():
            for _ in range(8 if len(d) < 32000 else 96):
                a = reader.mcu(p, layout)
                if a is None:
                    break
                p = a[0]
            else:
                viable.setdefault(p, p0)
        for p0 in list(viable.values())[:20]:
            result = reader.tail(p0, layout, min_mcus=20 if len(d) < 32000 else 40)
            if result is None:
                continue
            dc, starts, end = result
            guess = width_guess(dc, sy, sx, components=comps)
            if profile and not guess:
                w = (profile.width + sx * 8 - 1) // (sx * 8)
                if 4 * w <= len(dc) <= w * ((profile.height + sy * 8 - 1) // (sy * 8)):
                    guess = (w, 0.84)
            if guess:
                w, conf, *_ = guess
                choices.append((conf, -len(dc), sx, sy, sub, comps, layout, dc, starts, end, w))
    return choices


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
        d = raw_scan.replace(b'\xff\x00', b'\xff')
        if len(d) < 32:
            last_err = RecoveryError('Sufijo JPEG demasiado pequeño.')
            continue
        _, _, std_tables, _, _ = header(97, 2)
        tables = profile.tables if profile else std_tables
        comp_tables = profile.comp_tables if profile else ((0, 16), (1, 17), (1, 17))
        reader = Reader(d, tables, comp_tables)
        if profile:
            layouts = [(profile.sx, profile.sy, -1 if profile.components == 1 else 0, profile.components)]
            choices = _try_layouts(d, reader, layouts, profile)
        else:
            # Try standard 3-component layouts first (4:2:0, 4:2:2, 4:4:0, 4:4:4).
            choices = _try_layouts(d, reader, [(2, 2, 2, 3), (2, 1, 1, 3), (1, 2, 3, 3), (1, 1, 0, 3)], None)
            if not choices:
                # Fallback to 1-component grayscale baseline only when 3-component fails.
                _, _, gray_tables, _, _ = header(97, -1)
                gray_reader = Reader(d, gray_tables, ((0, 16),))
                choices = _try_layouts(d, gray_reader, [(1, 1, -1, 1)], None)
                if choices:
                    reader = gray_reader
                    comp_tables = ((0, 16),)
        if not choices:
            last_err = RecoveryError('No se pudo sincronizar JPEG estándar o deducir ancho con confianza.')
            continue
        conf, _, sx, sy, sub, comps, layout, dc, starts, end, w = min(choices, key=lambda x: (x[0], x[1]))
        skip = len(dc) % w
        rows = len(dc) // w
        if rows < 4 or rows * sy * 8 > 10000 or w * sx * 8 > 10000:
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
            calidad_estimada=est_quality,
            submuestreo=sub_label,
            perfil='JPEG con referencia' if profile else ('JPEG escala de grises' if comps == 1 else 'JPEG estándar'),
            nota=(
                'Tablas de referencia, geometría y DC estimados; no se recuperan datos cifrados originales.'
                if profile
                else 'Geometría, cuantización y DC estimados; no se recuperan datos cifrados originales.'
            ),
        )
    if last_err is not None:
        raise last_err
    raise RecoveryError('No se pudo sincronizar JPEG estándar o deducir ancho con confianza.')

