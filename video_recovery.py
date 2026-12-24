"""Experimental recovery for H.264/AAC MP4 and M4A GESD files."""
import ctypes as C
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
from png_recovery import RecoveryError, MARKER, FOOTER, KNOWN_PREFIX

AAC_RATES = (96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350)
_TRAILING_BOXES = {b'free', b'skip', b'meta', b'udta', b'wide', b'uuid'}


class Bits:
    def __init__(self):
        self.b = ''

    def n(self, v, n):
        self.b += format(v, f'0{n}b')

    def ue(self, v):
        t = bin(v + 1)[2:]
        self.b += '0' * (len(t) - 1) + t

    def se(self, v):
        self.ue(2 * v - 1 if v > 0 else -2 * v)

    def end(self):
        self.b += '1'
        self.b += '0' * (-len(self.b) % 8)
        out = bytes(int(self.b[i:i + 8], 2) for i in range(0, len(self.b), 8))
        result = bytearray()
        for x in out:
            if len(result) >= 2 and result[-2:] == b'\0\0' and x <= 3:
                result.append(3)
            result.append(x)
        return bytes(result)


def sps(w=848, h=480, refs=4, fn=5, poc=6):
    b = Bits()
    b.n(66, 8); b.n(0xc0, 8); b.n(31, 8); b.ue(0); b.ue(fn - 4); b.ue(0); b.ue(poc - 4); b.ue(refs); b.n(0, 1)
    mw = (w + 15) // 16; mh = (h + 15) // 16; b.ue(mw - 1); b.ue(mh - 1); b.n(1, 1); b.n(1, 1)
    crop = (mw * 16 - w) // 2, (mh * 16 - h) // 2; b.n(bool(sum(crop)), 1)
    if sum(crop):
        b.ue(0); b.ue(crop[0]); b.ue(0); b.ue(crop[1])
    b.n(0, 1)
    return b'\x00\x00\x00\x01\x67' + b.end()


def pps():
    b = Bits()
    b.ue(0); b.ue(0); b.n(0, 1); b.n(0, 1); b.ue(0); b.ue(0); b.ue(0); b.n(0, 1); b.n(0, 2)
    b.se(0); b.se(0); b.se(0); b.n(1, 1); b.n(0, 1); b.n(0, 1)
    return b'\x00\x00\x00\x01\x68' + b.end()


def readnal(d, i):
    if i + 8 > len(d) or d[i] != 0:
        return None
    n = int.from_bytes(d[i:i + 4], 'big')
    if n < 3 or n > 200000 or i + 4 + n > len(d):
        return None
    a = d[i + 4:i + 8]
    if a[0] == 0x21 and a[1] >> 5 == 7 and (a[2] >> 2) == 2 * (a[1] & 31) % 64:
        return i + 4 + n, 'p', a[1] & 31
    if a[0] == 0x25 and a[1] == 0xb8 and a[2] in (0x10, 0x20):
        return i + 4 + n, 'i', 0
    if a == b'\x06\x05\x19\x47' and n == 33:
        return i + 4 + n, 's', 0
    return None


def scan(d):
    i = KNOWN_PREFIX
    last = None
    res = []
    while i < len(d) - 8:
        r = readnal(d, i)
        if r:
            e, t, f = r
            follow = readnal(d, e)
            valid = t == 'i' or t == 'p' and last is not None and f == (last + 1) % 32 or t == 's' and last is not None
            if valid and (last is not None or follow and follow[1] == 'p' and follow[2] == 1):
                if t in 'pi':
                    last = f
                res.append((i, e, t, f))
                i = e
                continue
        j = i + 1
        while j < len(d) - 8:
            rr = readnal(d, j)
            if rr:
                e, t, f = rr
                fr = readnal(d, e)
                if fr and (
                    t == 's' and last is not None and fr[1] == 'i'
                    or t == 'i' and fr[1] == 'p' and fr[2] == 1
                    or t == 'p' and last is not None and f == (last + 1) % 32 and (fr[1] in 'is' or fr[1] == 'p' and fr[2] == (f + 1) % 32)
                ):
                    break
            j += 1
        i = j
    return res


def make_asc(freq_idx, channels, obj_type=2):
    b0 = ((obj_type & 31) << 3) | ((freq_idx >> 1) & 7)
    b1 = ((freq_idx & 1) << 7) | ((channels & 15) << 3)
    return bytes([b0, b1])


def parse_asc(asc):
    if len(asc) < 2:
        return None
    obj_type = (asc[0] >> 3) & 31
    freq_idx = ((asc[0] & 7) << 1) | ((asc[1] >> 7) & 1)
    channels = (asc[1] >> 3) & 15
    if obj_type != 2 or not 0 <= freq_idx < len(AAC_RATES) or not 1 <= channels <= 6:
        return None
    return obj_type, freq_idx, channels, AAC_RATES[freq_idx]


def adts(frame, idx=4, ch=2):
    n = len(frame) + 7
    if not 7 < n < 8192 or not 0 <= idx <= 12 or not 1 <= ch <= 6:
        raise RecoveryError('ADTS fuera del perfil.')
    return bytes([
        255,
        241,
        64 | (idx << 2) | (ch >> 2),
        ((ch & 3) << 6) | (n >> 11),
        (n >> 3) & 255,
        ((n & 7) << 5) | 31,
        252,
    ]) + frame


class Info(C.Structure):
    _fields_ = [
        ('consumed', C.c_ulong),
        ('samples', C.c_ulong),
        ('channels', C.c_ubyte),
        ('error', C.c_ubyte),
        ('samplerate', C.c_ulong),
        ('rest', C.c_ubyte * 256),
    ]


def decode_aac_buffer_faad(buf_bytes, library, freq_idx=4, channels=2):
    """Split a contiguous buffer of raw AAC-LC frames using an optional FAAD2 library."""
    lib = C.CDLL(str(library))
    lib.NeAACDecOpen.restype = C.c_void_p
    lib.NeAACDecInit2.argtypes = [C.c_void_p, C.c_void_p, C.c_ulong, C.POINTER(C.c_ulong), C.POINTER(C.c_ubyte)]
    lib.NeAACDecInit2.restype = C.c_byte
    lib.NeAACDecDecode.argtypes = [C.c_void_p, C.POINTER(Info), C.c_void_p, C.c_ulong]
    lib.NeAACDecDecode.restype = C.c_void_p
    lib.NeAACDecClose.argtypes = [C.c_void_p]
    h = lib.NeAACDecOpen()
    if not h:
        raise RecoveryError('FAAD2 no se pudo inicializar.')
    asc = make_asc(freq_idx, channels)
    frames = []
    pos = 0
    try:
        sr = C.c_ulong()
        cc = C.c_ubyte()
        if lib.NeAACDecInit2(h, asc, len(asc), C.byref(sr), C.byref(cc)) != 0:
            raise RecoveryError('Configuración AAC no admitida.')
        n = len(buf_bytes)
        while pos < n:
            inf = Info()
            chunk = buf_bytes[pos:] + bytes(1024)
            lib.NeAACDecDecode(h, C.byref(inf), chunk, len(chunk))
            if inf.error or not 0 < inf.consumed <= n - pos or inf.channels != channels or inf.samples == 0:
                break
            frames.append(adts(buf_bytes[pos:pos + inf.consumed], freq_idx, channels))
            pos += inf.consumed
        return frames, pos == n
    finally:
        lib.NeAACDecClose(h)


def recover_aac_gaps(data, r, library, freq_idx=4, channels=2):
    lib = C.CDLL(str(library))
    lib.NeAACDecOpen.restype = C.c_void_p
    lib.NeAACDecInit2.argtypes = [C.c_void_p, C.c_void_p, C.c_ulong, C.POINTER(C.c_ulong), C.POINTER(C.c_ubyte)]
    lib.NeAACDecInit2.restype = C.c_byte
    lib.NeAACDecDecode.argtypes = [C.c_void_p, C.POINTER(Info), C.c_void_p, C.c_ulong]
    lib.NeAACDecDecode.restype = C.c_void_p
    lib.NeAACDecClose.argtypes = [C.c_void_p]
    h = lib.NeAACDecOpen()
    if not h:
        raise RecoveryError('FAAD2 no se pudo inicializar.')
    asc = make_asc(freq_idx, channels)
    result = []
    bad = 0
    try:
        sr = C.c_ulong()
        cc = C.c_ubyte()
        if lib.NeAACDecInit2(h, asc, len(asc), C.byref(sr), C.byref(cc)) != 0:
            raise RecoveryError('Configuración AAC no admitida.')
        for (_, e, _, _), (ii, _, _, _) in zip(r, r[1:]):
            if ii - e <= 16:
                continue
            g = data[e:ii]
            pos = 0
            while pos < len(g):
                inf = Info()
                buf = g[pos:] + bytes(1024)
                lib.NeAACDecDecode(h, C.byref(inf), buf, len(buf))
                if inf.error or not 0 < inf.consumed <= len(g) - pos or inf.channels != channels or inf.samples == 0:
                    break
                result.append(adts(g[pos:pos + inf.consumed], freq_idx, channels))
                pos += inf.consumed
            if pos != len(g):
                bad += 1
        return b''.join(result), len(result), bad
    finally:
        lib.NeAACDecClose(h)


def ffmpeg_run(exe, args):
    kw = {'creationflags': getattr(subprocess, 'CREATE_NO_WINDOW', 0)} if os.name == 'nt' else {}
    r = subprocess.run(
        [str(exe), '-nostdin', '-hide_banner', '-v', 'error', *map(str, args)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=600,
        **kw,
    )
    if r.returncode:
        raise RecoveryError('FFmpeg: ' + r.stderr.decode(errors='replace')[-500:])
    return r.stdout


def verify(exe, p):
    ffmpeg_run(exe, ['-xerror', '-err_detect', 'explode', '-i', p, '-map', '0:v?', '-map', '0:a?', '-f', 'null', '-'])


def recover_mp4(data, out, ffmpeg, faad=None):
    d = data[:-FOOTER]
    r = scan(d)
    n = sum(t in 'pi' for _, _, t, _ in r)
    if n < 30 or not r or r[0][2] != 'i':
        raise RecoveryError('No se encontró secuencia H.264 del perfil comprobado.')
    with TemporaryDirectory(prefix='olimpo_') as td:
        td = Path(td)
        v = td / 'video.h264'
        a = td / 'audio.aac'
        tmp = td / 'rec.mp4'
        v.write_bytes(sps() + pps() + b''.join(b'\0\0\0\1' + d[i + 4:e] for i, e, t, f in r))
        af = 0
        bad = 0
        note = 'FAAD2 no configurado; salida sin sonido.'
        if faad:
            try:
                audio, af, bad = recover_aac_gaps(d, r, faad)
                if af:
                    a.write_bytes(audio)
                    note = 'Sincronización aproximada; verificar manualmente.'
                else:
                    note = 'Sin bloques AAC reconocidos; salida sin sonido.'
            except (OSError, AttributeError, RecoveryError) as e:
                note = 'No se recuperó el audio: ' + str(e)
                af = 0
        args = ['-f', 'h264', '-i', v]
        if af:
            args += ['-f', 'aac', '-i', a]
        args += ['-map', '0:v']
        if af:
            args += ['-map', '1:a']
        args += ['-c', 'copy', '-bsf:v', 'setts=pts=N*40000:dts=N*40000:duration=40000', '-movflags', '+faststart', tmp]
        ffmpeg_run(ffmpeg, args)
        verify(ffmpeg, tmp)
        with out.open('xb') as f:
            f.write(tmp.read_bytes())
    return {
        'fotogramas': n,
        'duracion_video_s': round(n / 30, 3),
        'duracion_audio_s': round(af * 1024 / 44100, 3),
        'bloques_audio_incompletos': bad,
        'perfil': 'H.264 848×480, 30 fps; AAC-LC 44,1 kHz estéreo (inferidos)',
        'nota': note,
    }


def boxes(d, start, end):
    """Strict 32-bit/64-bit bounded MP4 boxes; unsupported layouts fail closed."""
    pos = start
    while pos + 8 <= end:
        n = int.from_bytes(d[pos:pos + 4], 'big')
        hdr = 8
        if n == 1:
            if pos + 16 > end:
                raise RecoveryError('Caja MP4 64-bit truncada.')
            n = int.from_bytes(d[pos + 8:pos + 16], 'big')
            hdr = 16
        if n < hdr or pos + n > end:
            raise RecoveryError('Tabla MP4 inválida.')
        yield d[pos + 4:pos + 8], pos + hdr, pos + n
        pos += n
    if pos != end:
        raise RecoveryError('Tabla MP4 truncada.')


def one_box(d, start, end, name):
    found = [(a, b) for k, a, b in boxes(d, start, end) if k == name]
    if len(found) != 1:
        raise RecoveryError('Caja MP4 no única: ' + str(name))
    return found[0]


def uint(d, i):
    return int.from_bytes(d[i:i + 4], 'big')


def find_intact_moov(d):
    """Locate an intact trailing MOOV box, tolerating legal trailing boxes (free/skip/meta/udta)."""
    pos = len(d)
    while pos > KNOWN_PREFIX + 8:
        idx = d.rfind(b'moov', KNOWN_PREFIX, pos)
        if idx < KNOWN_PREFIX + 4:
            break
        start = idx - 4
        size = uint(d, start)
        end = start + size
        if size >= 8 and end <= len(d):
            if end == len(d):
                return start, end
            try:
                trailing = list(boxes(d, end, len(d)))
                if trailing and all(k in _TRAILING_BOXES for k, _, _ in trailing):
                    return start, end
            except RecoveryError:
                pass
        pos = idx
    raise RecoveryError('MOOV final intacto no encontrado.')


def extract_aac_asc_from_mp4a(d, ma, me):
    """Parse 2-byte AAC-LC AudioSpecificConfig from an mp4a sample entry's esds box."""
    # mp4a body has 28 bytes of AudioSampleEntry fields before child boxes (esds, etc.).
    if me - ma < 36:
        return None
    for k, ea, ee in boxes(d, ma + 28, me):
        if k != b'esds' or ee - ea < 10:
            continue
        # FullBox (4 bytes version/flags) followed by ISO 14496-1 descriptors.
        buf = d[ea + 4:ee]
        # Walk descriptors searching for DecoderSpecificInfo tag (0x05).
        j = 0
        while j + 2 < len(buf):
            tag = buf[j]
            j += 1
            # ISO 14496-1 expandable size encoding (1..4 bytes).
            size = 0
            for _ in range(4):
                if j >= len(buf):
                    break
                b = buf[j]
                j += 1
                size = (size << 7) | (b & 0x7f)
                if not (b & 0x80):
                    break
            if tag == 0x03:  # ES_DescrTag: skip ES_ID (2) + flags (1) + optional fields.
                if j + 3 > len(buf):
                    break
                flags = buf[j + 2]
                j += 3
                if flags & 0x80:
                    j += 2
                if flags & 0x40 and j < len(buf):
                    j += 1 + buf[j]
                if flags & 0x20:
                    j += 2
                continue
            if tag == 0x04:  # DecoderConfigDescrTag: skip 13 fixed bytes.
                j += 13
                continue
            if tag == 0x05 and size >= 2 and j + size <= len(buf):
                parsed = parse_asc(buf[j:j + size])
                if parsed is not None:
                    return parsed
                break
            j += size
    return None


def extract_audio_config_from_moov(d):
    """Extract AAC-LC (freq_idx, channels, rate) from any MP4/M4A file's intact MOOV box."""
    # Works for both faststart (MOOV at beginning) and trailing MOOV.
    moov_span = None
    try:
        for k, a, b in boxes(d, 0, len(d)):
            if k == b'moov':
                moov_span = (a, b)
                break
    except RecoveryError:
        moov_span = None
    if moov_span is None:
        return None
    ma_start, ma_end = moov_span
    for k, a, b in boxes(d, ma_start, ma_end):
        if k != b'trak':
            continue
        try:
            md, mde = one_box(d, a, b, b'mdia')
            hd, _ = one_box(d, md, mde, b'hdlr')
            if d[hd + 8:hd + 12] != b'soun':
                continue
            mi, mie = one_box(d, md, mde, b'minf')
            sb, sbe = one_box(d, mi, mie, b'stbl')
            sd, sde = one_box(d, sb, sbe, b'stsd')
            mp4a, mp4ae = one_box(d, sd + 8, sde, b'mp4a')
            parsed = extract_aac_asc_from_mp4a(d, mp4a, mp4ae)
            if parsed is not None:
                _, freq_idx, channels, rate = parsed
                return freq_idx, channels, rate
        except RecoveryError:
            continue
    return None


def recover_m4a(data, out, ffmpeg):
    """Recover AAC-LC M4A using preserved MOOV tables (supports multi-chunk, stco/co64, mono/stereo, all AAC rates)."""
    d = data[:-FOOTER]
    moov_start, moov_end = find_intact_moov(d)
    a, b = moov_start + 8, moov_end
    audio_trak = None
    for k, ta, tb in boxes(d, a, b):
        if k != b'trak':
            continue
        try:
            md, mde = one_box(d, ta, tb, b'mdia')
            hd, _ = one_box(d, md, mde, b'hdlr')
            if d[hd + 8:hd + 12] == b'soun':
                audio_trak = (md, mde)
                break
        except RecoveryError:
            continue
    if audio_trak is None:
        raise RecoveryError('Pista de audio no encontrada en MOOV.')
    md, mde = audio_trak
    mi, mie = one_box(d, md, mde, b'minf')
    sb, sbe = one_box(d, mi, mie, b'stbl')
    sz, sze = one_box(d, sb, sbe, b'stsz')
    sc, sce = one_box(d, sb, sbe, b'stsc')
    sd, sde = one_box(d, sb, sbe, b'stsd')

    fixed = uint(d, sz + 4)
    num = uint(d, sz + 8)
    if not 0 < num <= 2000000 or (not fixed and sze - sz != 12 + 4 * num):
        raise RecoveryError('Tabla de muestras M4A inválida.')

    cos = [(k, ca, cb) for k, ca, cb in boxes(d, sb, sbe) if k in (b'stco', b'co64')]
    if len(cos) != 1:
        raise RecoveryError('Tabla de offsets M4A inválida.')
    ck, co, ce = cos[0]
    nco = uint(d, co + 4)
    step = 4 if ck == b'stco' else 8
    if not 0 < nco <= num or ce - co != 8 + nco * step:
        raise RecoveryError('Offsets de chunks M4A inválidos.')

    nsc = uint(d, sc + 4)
    if not 0 < nsc <= nco or sce - sc != 8 + 12 * nsc:
        raise RecoveryError('Tabla STSC M4A inválida.')
    sts = [(uint(d, sc + 8 + i * 12), uint(d, sc + 12 + i * 12)) for i in range(nsc)]
    if sts[0][0] != 1 or any(s <= 0 for _, s in sts) or any(x[0] >= y[0] for x, y in zip(sts, sts[1:])):
        raise RecoveryError('Tabla STSC M4A incompatible.')

    if uint(d, sd + 4) < 1:
        raise RecoveryError('Sin descripción de audio en STSD.')
    ma, me = one_box(d, sd + 8, sde, b'mp4a')
    parsed = extract_aac_asc_from_mp4a(d, ma, me)
    if parsed is not None:
        _, freq_idx, channels, rate = parsed
    else:
        # Fallback to mp4a header fields if esds was minimal.
        channels = int.from_bytes(d[ma + 16:ma + 18], 'big')
        rate = uint(d, ma + 24) >> 16
        if rate not in AAC_RATES or not 1 <= channels <= 6:
            raise RecoveryError('Perfil AAC M4A no admitido.')
        freq_idx = AAC_RATES.index(rate)

    frames = []
    discard = 0
    i = 0
    scidx = 0
    for j in range(nco):
        while scidx + 1 < nsc and j + 1 >= sts[scidx + 1][0]:
            scidx += 1
        pos = int.from_bytes(d[co + 8 + j * step:co + 8 + (j + 1) * step], 'big')
        for _ in range(sts[scidx][1]):
            if i >= num:
                raise RecoveryError('Tabla STSC M4A excede número de muestras.')
            n = fixed or uint(d, sz + 12 + 4 * i)
            if not 0 < n < 8185 or pos + n > moov_start:
                raise RecoveryError('Tamaño/offset de muestra M4A inválido.')
            if pos >= KNOWN_PREFIX:
                frames.append(adts(d[pos:pos + n], freq_idx, channels))
            else:
                discard += 1
            pos += n
            i += 1
    if i != num or not frames:
        raise RecoveryError('Índice de audio no coincide con la carga preservada.')
    with TemporaryDirectory(prefix='olimpo_') as td:
        aa = Path(td) / 'audio.aac'
        tmp = Path(td) / 'rec.m4a'
        aa.write_bytes(b''.join(frames))
        ffmpeg_run(ffmpeg, ['-f', 'aac', '-i', aa, '-c:a', 'copy', '-movflags', '+faststart', tmp])
        verify(ffmpeg, tmp)
        with out.open('xb') as f:
            f.write(tmp.read_bytes())
    return {
        'muestras_aac': len(frames),
        'muestras_omitidas': discard,
        'frecuencia_hz': rate,
        'canales': channels,
        'duracion_s': round(len(frames) * 1024 / rate, 3),
        'perfil': f'M4A con MOOV preservado ({rate} Hz, {channels} ch)',
    }


def indexed_mp4(data, out, ffmpeg):
    """For MP4 with intact final movie index: seek past encrypted samples.

    Restore container structure with original offsets, but never expose the
    zeroed/encrypted prefix as media. FFmpeg validates all output streams.
    """
    d = data[:-FOOTER]
    start, moov_end = find_intact_moov(d)
    video = None
    for k, a, b in boxes(d, start + 8, moov_end):
        if k != b'trak':
            continue
        ma, me = one_box(d, a, b, b'mdia')
        ha, _ = one_box(d, ma, me, b'hdlr')
        if d[ha + 8:ha + 12] != b'vide':
            continue
        mh, _ = one_box(d, ma, me, b'mdhd')
        scale = uint(d, mh + (20 if d[mh] == 1 else 12))
        if not scale:
            raise RecoveryError('Escala de tiempo omitida.')
        mi, mie = one_box(d, ma, me, b'minf')
        sa, se = one_box(d, mi, mie, b'stbl')
        sz, sze = one_box(d, sa, se, b'stsz')
        sc, sce = one_box(d, sa, se, b'stsc')
        tt, tte = one_box(d, sa, se, b'stts')
        num = uint(d, sz + 8)
        fixed = uint(d, sz + 4)
        if not 0 < num <= 2000000 or (not fixed and sze - sz != 12 + num * 4):
            raise RecoveryError('Tabla de muestras no válida.')
        cos = [(k, a, b) for k, a, b in boxes(d, sa, se) if k in (b'stco', b'co64')]
        if len(cos) != 1:
            raise RecoveryError('Tabla de offsets no válida.')
        k, co, ce = cos[0]
        nco = uint(d, co + 4)
        step = 4 if k == b'stco' else 8
        if not 0 < nco <= num or ce - co != 8 + nco * step:
            raise RecoveryError('Offsets de chunks inválidos.')
        nsc = uint(d, sc + 4)
        nt = uint(d, tt + 4)
        if not 0 < nsc <= nco or sce - sc != 8 + 12 * nsc or not 0 < nt <= num or tte - tt != 8 + 8 * nt:
            raise RecoveryError('Índice de muestras no válido.')
        sts = [(uint(d, sc + 8 + i * 12), uint(d, sc + 12 + i * 12)) for i in range(nsc)]
        if sts[0][0] != 1 or any(s <= 0 for _, s in sts) or any(x[0] >= y[0] for x, y in zip(sts, sts[1:])):
            raise RecoveryError('Tabla STSC incompatible.')
        ss = [(a, b) for k, a, b in boxes(d, sa, se) if k == b'stss']
        sync = None
        if ss:
            x, y = ss[0]
            n = uint(d, x + 4)
            if not 0 < n <= num or y - x != 8 + n * 4:
                raise RecoveryError('Tabla de keyframes inválida.')
            sync = {uint(d, x + 8 + 4 * i) for i in range(n)}
        i = 0
        scidx = 0
        first = None
        for j in range(nco):
            while scidx + 1 < nsc and j + 1 >= sts[scidx + 1][0]:
                scidx += 1
            pos = int.from_bytes(d[co + 8 + j * step:co + 8 + (j + 1) * step], 'big')
            for _ in range(sts[scidx][1]):
                if i >= num:
                    raise RecoveryError('Tabla STSC excede muestras.')
                size = fixed or uint(d, sz + 12 + 4 * i)
                if pos >= KNOWN_PREFIX and pos + size <= start and (sync is None or i + 1 in sync):
                    first = i
                    break
                pos += size
                i += 1
            if first is not None:
                break
        if first is None:
            raise RecoveryError('No se encontró fotograma clave intacto en el índice.')
        remain = first
        ticks = 0
        for j in range(nt):
            c = uint(d, tt + 8 + j * 8)
            delta = uint(d, tt + 12 + j * 8)
            take = min(remain, c)
            ticks += take * delta
            remain -= take
            if remain == 0:
                break
        if remain:
            raise RecoveryError('Tabla de tiempos truncada.')
        video = (ticks / scale, first)
        break
    if video is None:
        raise RecoveryError('Pista de video no encontrada.')
    ftyp = b'\0\0\0\x18ftypisom\0\0\x02\0isomiso2'
    if start <= len(ftyp) + 8 or start >= 2**32:
        raise RecoveryError('MDAT fuera de rango.')
    # Create an offset-preserving container. Original encrypted bytes are not used.
    with TemporaryDirectory(prefix='olimpo_index_') as td:
        src = Path(td) / 'indexed.mp4'
        tmp = Path(td) / 'rec.mp4'
        with src.open('wb') as f:
            f.write(ftyp)
            f.write((start - len(ftyp)).to_bytes(4, 'big') + b'mdat')
            f.write(bytes(KNOWN_PREFIX - f.tell()))
            f.write(d[KNOWN_PREFIX:moov_end])
        ts, first = video
        # First try preserving both video and audio; if audio preroll fails, fallback to video-only.
        for maps, audio_note in (
            (['-map', '0:v:0', '-map', '0:a?'], 'Índice y codecs originales preservados; se descarta el prefijo cifrado.'),
            (['-map', '0:v:0', '-an'], 'Índice de video preservado sin audio (paquetes de audio dañados descartados).'),
        ):
            for extra in (0.0, 0.001, 0.1, 1.0, 2.0):
                try:
                    ffmpeg_run(
                        ffmpeg,
                        ['-y', '-ss', f'{ts + extra:.6f}', '-i', src, *maps, '-c', 'copy', '-avoid_negative_ts', 'make_zero', '-movflags', '+faststart', tmp],
                    )
                    verify(ffmpeg, tmp)
                    if tmp.stat().st_size < 1024:
                        continue
                    frame_md5 = ffmpeg_run(ffmpeg, ['-xerror', '-i', tmp, '-map', '0:v:0', '-frames:v', '1', '-f', 'framemd5', '-'])
                    if not any(line and not line.startswith(b'#') for line in frame_md5.splitlines()):
                        continue
                    with out.open('xb') as f:
                        f.write(tmp.read_bytes())
                    return dict(
                        perfil='MP4 con índice MOOV preservado',
                        tiempo_inicial_estimado_s=round(ts + extra, 3),
                        muestras_video_omitidas=first,
                        nota=audio_note,
                    )
                except RecoveryError:
                    continue
        raise RecoveryError('MP4 indexado: no se pudo validar remultiplexación posterior al prefijo.')
