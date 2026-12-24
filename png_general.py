"""General 8-bit PNG suffix recovery (Grayscale, Gray+Alpha, RGB, RGBA).

No pixels are synthesized: a conservative triple-dictionary dependency mask
marks any pixel whose reconstruction relies on a missing LZ77 dictionary byte
or prior scanline as transparent.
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
        dec = zlib.decompressobj(-15, zdict=p.DICT0)
        dec.decompress(view[i:i + 512], 4096)
        return True
    except zlib.error:
        return False


def candidates(payload, scan_bytes=512 * 1024):
    """Yield verified (a, b, c) decompressed streams using DICT0, DICT255, and DICT_PRNG.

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
                a = p.inflate_candidate(view, i, bit, p.DICT0, 64 * 1024 * 1024)
                if a is None:
                    continue
                b = p.inflate_candidate(view, i, bit, p.DICT255, 64 * 1024 * 1024)
                if b is None or len(a) != len(b):
                    continue
                c = p.inflate_candidate(view, i, bit, p.DICT_PRNG, 64 * 1024 * 1024)
                if c is None or len(a) != len(c):
                    continue
                yield a, b, c


def geometry(a, b, c, hint):
    a = np.frombuffer(a, dtype=np.uint8)
    b = np.frombuffer(b, dtype=np.uint8)
    c = np.frombuffer(c, dtype=np.uint8)
    n = len(a)
    eligible = []
    # Prefer RGB/RGBA (3, 4) slightly over Gray/Gray+Alpha (1, 2) on ties to
    # prevent color images from being mis-scored as wide grayscale strips.
    for ch, ch_weight in ((3, 1.05), (4, 1.05), (1, 0.92), (2, 0.92)):
        for w in range(64, 4501):
            step = w * ch + 1
            h = n // step
            if h < 8 or h > 10000:
                continue
            off = n - h * step
            x = a[off::step]
            y = b[off::step]
            z = c[off::step]
            known = (x == y) & (x == z)
            goods = known & (x <= 4)
            count = int(goods.sum())
            if count < 8 or count / h < 0.30 or np.any(known & ~goods):
                continue
            # A real stride usually has a large number of proven valid filter bytes.
            # Use common widths only as a tiebreaker and do not infer by filename.
            score = (
                count
                * np.sqrt(count / h)
                * ch_weight
                * (1.06 if w in COMMON else 1.0)
                * (1.04 if w == hint else 1.0)
            )
            eligible.append((score, w, ch, h))
    return sorted(eligible, reverse=True)[:12]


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


def render(a, b, c, w, ch, h):
    step = w * ch + 1
    off = len(a) - h * step
    aa = np.frombuffer(a[off:], dtype=np.uint8).reshape(h, step).copy()
    bb = np.frombuffer(b[off:], dtype=np.uint8).reshape(h, step)
    cc = np.frombuffer(c[off:], dtype=np.uint8).reshape(h, step)
    masks = (aa == bb) & (aa == cc)
    known = np.zeros((h, w * ch), dtype=bool)
    last = np.zeros(w * ch, dtype=bool)
    for j in range(h):
        f = int(aa[j, 0])
        v = masks[j, 1:].copy()
        if not masks[j, 0] or f > 4:
            aa[j, 0] = 0
            last = np.zeros(w * ch, dtype=bool)
            continue
        if f in (2, 3, 4):
            v &= last
        if f == 4:
            v[ch:] &= last[:-ch]
        if f in (1, 3, 4):
            v = np.logical_and.accumulate(v.reshape(w, ch), axis=0).reshape(-1)
        known[j] = v
        last = v
    with Image.open(io.BytesIO(build_filtered(aa, w, h, ch)), formats=["PNG"]) as im:
        im.load()
        pix = np.asarray(im).copy()
    pixel_known = known.reshape(h, w, ch).all(axis=2)
    count = int(pixel_known.sum())
    if count < 100:
        return None
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    if ch == 1:
        rgba[:, :, 0] = pix
        rgba[:, :, 1] = pix
        rgba[:, :, 2] = pix
        rgba[:, :, 3] = 255
        opaque = 1.0
    elif ch == 2:
        rgba[:, :, 0] = pix[:, :, 0]
        rgba[:, :, 1] = pix[:, :, 0]
        rgba[:, :, 2] = pix[:, :, 0]
        rgba[:, :, 3] = pix[:, :, 1]
        opaque = float((pix[:, :, 1][pixel_known] == 255).mean())
    elif ch == 3:
        rgba[:, :, :3] = pix[:, :, :3]
        rgba[:, :, 3] = 255
        opaque = 1.0
    else:
        rgba[:, :, :3] = pix[:, :, :3]
        rgba[:, :, 3] = pix[:, :, 3]
        opaque = float((pix[:, :, 3][pixel_known] == 255).mean())
    rgba[~pixel_known] = 0
    # Score by valid BYTES (count * ch), which is invariant across channel counts
    # sharing the same byte stride (e.g. w=320,ch=3 vs w=960,ch=1), weighted by
    # horizontal pixel smoothness (wrong channel alignment creates periodic RGB jumps).
    valid_bytes = count * ch
    pair_mask = pixel_known[:, 1:] & pixel_known[:, :-1]
    if np.any(pair_mask):
        if ch == 1:
            dx = np.abs(pix[:, 1:].astype(np.int16) - pix[:, :-1].astype(np.int16))[pair_mask]
        elif ch == 2:
            dx = np.abs(pix[:, 1:, 0].astype(np.int16) - pix[:, :-1, 0].astype(np.int16))[pair_mask]
        else:
            dx = np.abs(pix[:, 1:, :3].astype(np.int16) - pix[:, :-1, :3].astype(np.int16))[pair_mask]
        smooth = 1.0 / (1.0 + float(dx.mean()) / 32.0)
    else:
        smooth = 0.5
    score = valid_bytes * (0.3 + 0.7 * opaque) * smooth
    return rgba, count, score, opaque


def reconstruct(d, hint=1242, channels=3):
    s, idat_count, prefix, first = p.extract(d)
    best_diag = None
    for a, b, c in candidates(s):
        # Retain the verified filter-0 implementation as primary for width hint.
        if channels in (3, 4) and p.good_rows(a, b, hint * channels + 1, c=c):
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
        for g, w, ch, h in geometry(a, b, c, hint):
            if best_diag is None:
                fcounts, unk_rows, d_pct = summarize_filters(a, b, c, w, ch, h)
                best_diag = (w, ch, h, fcounts, unk_rows, d_pct)
            try:
                r = render(a, b, c, w, ch, h)
            except Exception:
                continue
            if r is not None:
                img, count, score, opaque = r
                ranked.append((score * g * (1.04 if w in COMMON else 1.0), w, ch, h, img, count, g, opaque))
        if not ranked:
            continue
        _, w, ch, h, img, count, g, opaque = max(ranked, key=lambda x: x[0])
        out = io.BytesIO()
        Image.fromarray(img, 'RGBA').save(out, 'PNG')
        return out.getvalue(), dict(
            ancho=w,
            filas=h,
            canales_estimados=ch,
            idat_validos=idat_count,
            pixeles_validos=count,
            pixeles_desconocidos=w * h - count,
            nota='Ancho/canales inferidos, filtros PNG reconstruidos sin inventar píxeles; zonas dependientes de datos perdidos son transparentes.',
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

