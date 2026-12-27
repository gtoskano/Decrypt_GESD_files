"""Load baseline JPEG coding parameters from an optional healthy reference.

APP and COM metadata are never copied. Only codec parameters are retained, and
the recovered entropy must parse completely before a candidate is returned.
"""
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
from png_recovery import RecoveryError


@dataclass
class Profile:
    header: bytes
    sof: int
    tables: dict
    codes: dict
    quant: dict
    sx: int
    sy: int
    width: int
    height: int
    components: int = 3
    comp_tables: tuple = ((0, 16), (1, 17), (1, 17))


def profile(data):
    if not data.startswith(b'\xff\xd8'):
        raise RecoveryError('Referencia no es JPEG.')
    i = 2
    hdr = bytearray(b'\xff\xd8')
    sof_pos = None
    tables = {}
    codes = {}
    quant = {}
    frame = None
    n_data = len(data)
    while i + 2 <= n_data:
        if data[i] != 255:
            break
        # Skip legal 0xFF fill bytes before marker (ITU-T T.81 B.1.1.2).
        while i < n_data and data[i] == 255:
            i += 1
        if i >= n_data:
            break
        marker = data[i]
        i += 1
        # Standalone markers without length field.
        if marker in (0x01, 0xd8, 0xd9) or 0xd0 <= marker <= 0xd7:
            if marker == 0xd9:
                break
            continue
        if i + 2 > n_data:
            break
        length = int.from_bytes(data[i:i + 2], 'big')
        if length < 2 or i + length > n_data:
            break
        seg = b'\xff' + bytes([marker]) + data[i:i + length]
        part = data[i + 2:i + length]
        if marker in (0xc0, 0xc1):
            if len(part) < 6 or part[0] != 8:
                break
            nf = part[5]
            if nf not in (1, 3) or len(part) != 6 + 3 * nf:
                break
            h = int.from_bytes(part[1:3], 'big')
            w = int.from_bytes(part[3:5], 'big')
            comp = [tuple(part[6 + 3 * k:9 + 3 * k]) for k in range(nf)]
            sx = comp[0][1] >> 4
            sy = comp[0][1] & 15
            if nf == 1:
                if (sx, sy) != (1, 1):
                    break
            else:
                if (sx, sy) not in ((1, 1), (2, 1), (1, 2), (2, 2), (4, 1), (1, 4)) or any(z[1] != 0x11 for z in comp[1:]):
                    break
            frame = (w, h, comp, sx, sy, nf)
            sof_pos = len(hdr) + 4
        elif marker == 0xc4:
            j = 0
            while j < len(part):
                if j + 17 > len(part):
                    raise RecoveryError('DHT truncada.')
                t = part[j]
                cnt = part[j + 1:j + 17]
                j += 17
                c = 0
                lookup = [0] * 65536
                enc = {}
                if j + sum(cnt) > len(part):
                    raise RecoveryError('DHT truncada.')
                for n, count in enumerate(cnt, 1):
                    for _ in range(count):
                        v = part[j]
                        j += 1
                        if c >= 1 << n or v in enc:
                            raise RecoveryError('DHT no válida.')
                        enc[v] = (c, n)
                        a = c << (16 - n)
                        b = a + (1 << (16 - n))
                        lookup[a:b] = [(n << 8) | v] * (b - a)
                        c += 1
                    c <<= 1
                tables[t] = lookup
                codes[t] = enc
        elif marker == 0xdb:
            j = 0
            while j < len(part):
                if part[j] >> 4 or j + 65 > len(part):
                    raise RecoveryError('DQT fuera del perfil.')
                quant[part[j]] = part[j + 1]
                j += 65
        elif marker == 0xda:
            if not frame:
                break
            w, h, comp, sx, sy, nf = frame
            if len(part) != 1 + 2 * nf + 3 or part[0] != nf or part[-3:] != b'\x00\x3f\x00':
                break
            scan_ids = [part[1 + 2 * k] for k in range(nf)]
            if scan_ids != [z[0] for z in comp]:
                break
            comp_tables = []
            needed = set()
            for k in range(nf):
                sel = part[2 + 2 * k]
                dc_id = sel >> 4
                ac_id = 16 + (sel & 15)
                comp_tables.append((dc_id, ac_id))
                needed.add(dc_id)
                needed.add(ac_id)
            if any(t not in tables for t in needed) or any(z[2] not in quant for z in comp):
                break
            hdr.extend(seg)
            # Keep standard key aliases (0, 16, 1, 17) when present, plus all needed IDs.
            out_tables = {t: tables[t] for t in needed}
            out_codes = {t: codes[t] for t in needed}
            return Profile(
                bytes(hdr),
                sof_pos,
                out_tables,
                out_codes,
                quant,
                sx,
                sy,
                w,
                h,
                components=nf,
                comp_tables=tuple(comp_tables),
            )
        elif marker in (0xc2, 0xc3, 0xc5, 0xc6, 0xc7, 0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf):
            break
        if marker in (0xc0, 0xc1, 0xc4, 0xdb):
            hdr.extend(seg)
        i += length
    raise RecoveryError('Referencia JPEG no es baseline intercalada compatible.')


@lru_cache(maxsize=4)
def load_profiles(folder):
    if not folder:
        return ()
    base = Path(folder)
    if not base.is_dir():
        return ()
    found = []
    keys = set()
    scanned = 0
    for root, dirs, files in os.walk(base, followlinks=False):
        dirs[:] = sorted(
            d for d in dirs
            if not d.startswith('Olimpo_Recovery_') and not (Path(root) / d).is_symlink()
        )
        for name in sorted(files):
            if scanned >= 500 or len(found) >= 64:
                return tuple(found)
            p = Path(root) / name
            if p.is_symlink() or p.suffix.lower() not in ('.jpeg', '.jpg') or not p.is_file():
                continue
            scanned += 1
            try:
                with p.open('rb') as f:
                    pr = profile(f.read(1024 * 1024))
                if pr.header not in keys:
                    keys.add(pr.header)
                    found.append(pr)
            except (OSError, RecoveryError, ValueError):
                continue
    return tuple(found)
