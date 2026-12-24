"""JPEG baseline reconstruction from validated, surviving restart intervals.

Restart markers reset the DC predictors: unlike an arbitrary entropy suffix, a
complete interval has known predictors at its first MCU. No image data from
the encrypted prefix are used. The width and quantization tables are estimates.
"""
import io
import re
import numpy as np
from PIL import Image
from png_recovery import RecoveryError, KNOWN_PREFIX, FOOTER
from jpeg_recovery import (
    Reader,
    find_eoi_candidates,
    header,
    strip_trailing_metadata,
    width_guess,
)

LAYOUTS = ((2, 2, 2, 3), (2, 1, 1, 3), (1, 2, 3, 3), (1, 1, 0, 3))
_RST_RE = re.compile(rb'\xff+([\xd0-\xd7])')


def _insert_dri(hdr, interval):
    """Insert a DRI marker segment immediately before the SOS marker (0xFFDA)."""
    sos = hdr.rfind(b'\xff\xda')
    if sos < 2:
        raise RecoveryError('Cabecera JPEG sin SOS para insertar DRI.')
    dri = b'\xff\xdd\x00\x04' + interval.to_bytes(2, 'big')
    return hdr[:sos] + dri + hdr[sos:]


def segments(payload):
    last_err = None
    for eoi in find_eoi_candidates(payload):
        d = payload[KNOWN_PREFIX:eoi]
        d, _ = strip_trailing_metadata(d)
        markers = list(_RST_RE.finditer(d))
        if not markers:
            last_err = RecoveryError('No hay intervalos JPEG de reinicio completos suficientes.')
            continue
        # Reject mixed progressive or broken restart sequences rather than silently joining.
        bad_seq = False
        for a, b in zip(markers, markers[1:]):
            if ((a.group(1)[0] - 0xd0 + 1) % 8) != b.group(1)[0] - 0xd0:
                bad_seq = True
                break
        if bad_seq:
            last_err = RecoveryError('Secuencia de reinicios JPEG inconsistente.')
            continue
        raw = [d[a.end():b.start()] for a, b in zip(markers, markers[1:])] + [d[markers[-1].end():]]
        cleaned = []
        bad_part = False
        for z in raw:
            # Trim legal 0xFF fill bytes immediately preceding the next RST/EOI.
            while z.endswith(b'\xff') and not z.endswith(b'\xff\x00'):
                z = z[:-1]
            if not z or re.search(rb'\xff(?!\x00)', z):
                bad_part = True
                break
            cleaned.append(z.replace(b'\xff\x00', b'\xff'))
        if bad_part:
            last_err = RecoveryError('Intervalos JPEG contienen marcadores no admitidos.')
            continue
        return cleaned
    if last_err is not None:
        raise last_err
    raise RecoveryError('No se encontró EOI JPEG conservado.')


def decode(parts, layout, tables, comp_tables=None):
    decoded = []
    interval = None
    min_mcus = 20 if len(parts) == 1 else 1
    for i, d in enumerate(parts):
        r = Reader(d, tables, comp_tables)
        a = r.tail(0, layout, min_mcus=min_mcus)
        if a is None:
            return None
        dc, starts, end = a
        if i < len(parts) - 1:
            if interval is None:
                interval = len(dc)
            if len(dc) != interval:
                return None
        elif interval is not None and len(dc) > interval:
            return None
        decoded.append((r, dc, starts, end))
    return decoded, interval


def _encode_stream(decoded, absolute, layout, enc, comp_tables, skip, reset_every=0):
    """Re-encode DC coefficients while copying surviving AC bits verbatim.

    When reset_every > 0, emits RST0..RST7 markers every `reset_every` MCUs so
    DC predictors reset to zero and can never exceed baseline +/-2047 range.
    """
    prev = [0, 0, 0]
    obuf = bytearray()
    acc = 0
    nb = 0
    mcu_written = 0
    rst_idx = 0

    def push(value, n):
        nonlocal acc, nb
        if not n:
            return
        acc = (acc << n) | value
        nb += n
        while nb >= 8:
            nb -= 8
            b = (acc >> nb) & 255
            obuf.append(b)
            if b == 255:
                obuf.append(0)
            acc &= (1 << nb) - 1

    def flush_byte():
        nonlocal acc, nb
        if nb:
            push((1 << (8 - nb)) - 1, 8 - nb)

    total_to_write = sum(len(a) for a in absolute) - skip
    for (r, _delta, starts, _end), a in zip(decoded, absolute):
        for j, p in enumerate(starts):
            if skip:
                skip -= 1
                continue
            q = r.mcu(p, layout)
            if q is None:
                raise RecoveryError('MCU JPEG no válido.')
            for k, (_bit, ac, stop, c) in enumerate(q[2]):
                val = int(a[j, k]) - prev[c]
                prev[c] = int(a[j, k])
                n = abs(val).bit_length()
                dc_id = comp_tables[c][0]
                if n > 11 or n not in enc[dc_id]:
                    return None
                code, sz = enc[dc_id][n]
                push(code, sz)
                push(val if val >= 0 else val + (1 << n) - 1, n)
                while ac < stop:
                    sz = min(16, stop - ac)
                    push(r.peek(ac) >> (16 - sz), sz)
                    ac += sz
            mcu_written += 1
            if reset_every and mcu_written % reset_every == 0 and mcu_written < total_to_write:
                flush_byte()
                obuf.append(0xff)
                obuf.append(0xd0 + (rst_idx & 7))
                rst_idx += 1
                prev = [0, 0, 0]
    flush_byte()
    return bytes(obuf)


def reconstruct(src, quality=0, profile=None):
    parts = segments(src[:-FOOTER])
    _, _, std_tables, _, _ = header(97, 2)
    tables = profile.tables if profile else std_tables
    comp_tables = profile.comp_tables if profile else ((0, 16), (1, 17), (1, 17))
    if profile:
        layouts = [(profile.sx, profile.sy, -1 if profile.components == 1 else 0, profile.components)]
    else:
        layouts = list(LAYOUTS)

    def _search(cand_layouts, tbl, ctbl):
        found = []
        for sx, sy, sub, comps in cand_layouts:
            l = sx * sy
            layout = (0,) if comps == 1 else (0,) * l + (1, 2)
            dec_res = decode(parts, layout, tbl, ctbl)
            if not dec_res:
                continue
            decoded, interval = dec_res
            absolute = []
            for _r, dc, _starts, _end in decoded:
                a = dc.copy().astype(np.int64)
                a[:, :l] = np.cumsum(a[:, :l].reshape(-1)).reshape(len(a), l)
                if comps == 3:
                    a[:, l:] = np.cumsum(a[:, l:], axis=0)
                # Baseline DC coefficients cannot be arbitrarily large.
                if np.any(np.abs(a) > 2047):
                    break
                absolute.append(a)
            else:
                dc_all = np.concatenate(absolute)
                guess = width_guess(dc_all, sy, sx, absolute=True, components=comps)
                if profile and not guess:
                    w = (profile.width + sx * 8 - 1) // (sx * 8)
                    if 4 * w <= len(dc_all) <= w * ((profile.height + sy * 8 - 1) // (sy * 8)):
                        guess = (w, 0.84)
                if guess:
                    w, conf, *_ = guess
                    rows = len(dc_all) // w
                    if rows >= 4 and rows * sy * 8 <= 10000 and w * sx * 8 <= 10000:
                        found.append((conf, sx, sy, sub, comps, layout, decoded, absolute, interval, w, rows, ctbl))
        return found

    choices = _search(layouts, tables, comp_tables)
    if not choices and not profile:
        _, _, gray_tables, _, _ = header(97, -1)
        choices = _search([(1, 1, -1, 1)], gray_tables, ((0, 16),))
    if not choices:
        raise RecoveryError('No se pudo validar geometría de los intervalos JPEG.')
    conf, sx, sy, sub, comps, layout, decoded, absolute, interval, w, rows, comp_tables = min(
        choices, key=lambda a: a[0]
    )
    l = sx * sy
    skip = sum(len(x) for x in absolute) % w
    if profile:
        est_quality = None
    elif not quality:
        y = np.concatenate([a[:, :l].ravel() for a in absolute])
        delta = float(np.percentile(y, 99) - np.percentile(y, 1)) / 8.0
        target = max(1, min(16, round(205.0 / max(delta, 1.0))))
        est_quality = min(range(60, 99), key=lambda q: (abs(header(q, sub)[4][0] - target), abs(q - 95)))
    else:
        est_quality = quality
    if profile:
        hdr, sof, enc = profile.header, profile.sof, profile.codes
    else:
        hdr, sof, _, enc, _ = header(est_quality, sub)

    hdr_ba = bytearray(hdr)
    h = rows * sy * 8
    width = w * sx * 8
    hdr_ba[sof + 1:sof + 3] = h.to_bytes(2, 'big')
    hdr_ba[sof + 3:sof + 5] = width.to_bytes(2, 'big')
    base_hdr = bytes(hdr_ba)

    # Fast lossless path: when skip == 0 and we have a known restart interval,
    # emit DRI + original stuffed intervals separated by native RST0..RST7.
    if skip == 0 and interval and 1 <= interval <= 65535 and len(parts) >= 2:
        dri_hdr = _insert_dri(base_hdr, interval)
        chunks = []
        for idx, part in enumerate(parts):
            chunks.append(part.replace(b'\xff', b'\xff\x00'))
            if idx < len(parts) - 1:
                chunks.append(bytes([0xff, 0xd0 + (idx & 7)]))
        out = dri_hdr + b''.join(chunks) + b'\xff\xd9'
    else:
        stream = _encode_stream(decoded, absolute, layout, enc, comp_tables, skip, reset_every=0)
        if stream is not None:
            out = base_hdr + stream + b'\xff\xd9'
        else:
            # Fallback: emit DRI=1 so every MCU encodes its exact absolute DC
            # (guaranteed within [-2047, 2047]), eliminating inter-interval DC overflow.
            stream = _encode_stream(decoded, absolute, layout, enc, comp_tables, skip, reset_every=1)
            if stream is None:
                raise RecoveryError('Diferencia DC excede perfil baseline.')
            out = _insert_dri(base_hdr, 1) + stream + b'\xff\xd9'

    with Image.open(io.BytesIO(out), formats=["JPEG"]) as im:
        im.load()
        if im.size != (width, h):
            raise RecoveryError('JPEG con reinicios de salida no valida.')
    sub_label = '1x1 (grises)' if comps == 1 else f'{sx}x{sy}'
    return out, dict(
        ancho=width,
        alto=h,
        calidad_estimada=est_quality,
        confianza_geometria=round(1 - conf, 3),
        submuestreo=sub_label,
        intervalos_reinicio=len(parts),
        perfil='Reinicios JPEG con referencia' if profile else 'Reinicios JPEG estándar',
        nota='Intervalos JPEG con reinicio recuperados; DC absoluto preservado, geometría y cuantización estimadas.',
    )

