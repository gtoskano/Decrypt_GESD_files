"""Forensic inspection of STOP/Djvu GESD containers without decrypting or modifying inputs.

Extracts only structural, non-destructive metadata from the surviving 5-byte
plaintext header and the 334-byte STOP/Djvu trailer:
- Real container/image signature from bytes 0..4 (preserved in post-Aug 2019 variants).
- Presence of the GESD marker and detection of anomalous/double footers.
- Offline ('t1') vs online Personal ID classification (without exposing the full ID).
- Exact surviving suffix byte count beyond the 153,605-byte encrypted boundary.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

from png_recovery import FOOTER, KNOWN_PREFIX, MARKER

_PID_RE = re.compile(rb'^[A-Za-z0-9]{40}$')


@dataclass(frozen=True)
class GesdInfo:
    size: int
    has_marker: bool
    double_footer: bool
    real_format: str
    header_detail: str
    key_type: str  # 'offline_t1', 'online', 'indeterminado'
    surviving_bytes: int
    fully_encrypted: bool


def sha256_file(path, chunk_size=1024 * 1024):
    """Stream SHA-256 hash without loading the entire file into memory."""
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def identify_header5(head):
    """Identify the original format from the 5 surviving clear leading bytes."""
    if len(head) < 5:
        return 'desconocido', 'cabecera < 5 bytes'
    if head[:3] == b'\xff\xd8\xff':
        tag = head[3]
        kind = {
            0xe0: 'JPEG/JFIF',
            0xe1: 'JPEG/EXIF',
            0xe2: 'JPEG/ICC',
            0xdb: 'JPEG/DQT',
            0xfe: 'JPEG/COM',
            0xed: 'JPEG/Photoshop',
        }.get(tag, f'JPEG (0xFF{tag:02X})')
        return 'jpeg', kind
    if head == b'\x89PNG\r':
        return 'png', 'PNG'
    if head[:4] == b'RIFF':
        return 'riff', 'RIFF (posible WebP/AVI/WAV)'
    if head[:4] == b'GIF8':
        return 'gif', 'GIF'
    if head[:2] == b'BM':
        return 'bmp', 'BMP'
    if head[:4] in (b'II*\x00', b'MM\x00*'):
        return 'tiff', 'TIFF'
    if head[:4] == b'%PDF':
        return 'pdf', 'PDF'
    if head[:4] == b'PK\x03\x04':
        return 'zip', 'ZIP/OOXML'
    if head[4] == ord('f'):
        box_size = int.from_bytes(head[:4], 'big')
        if 12 <= box_size <= 256:
            return 'isobmff', f'ISO BMFF (ftyp={box_size}B; MP4/M4A/MOV/HEIC)'
    return 'desconocido', f'desconocido ({head.hex()})'


def classify_footer_key(footer):
    """Classify offline ('t1') vs online Personal ID inside the 334-byte trailer.

    Post-Aug 2019 STOP/Djvu trailers consist of:
    - 256-byte RSA-2048 encrypted key block
    - 40-byte ASCII alphanumeric Personal ID (ends with 't1' for offline keys)
    - 38-byte GUID marker ({36A698B9-...})
    Only the classification is returned; the Personal ID itself is never leaked.
    """
    if len(footer) != FOOTER or not footer.endswith(MARKER):
        return 'indeterminado'
    body = footer[:-len(MARKER)]  # 296 bytes = 256 RSA + 40 Personal ID
    for candidate in (body[-40:], body[:40]):
        if _PID_RE.fullmatch(candidate):
            return 'offline_t1' if candidate.endswith(b't1') else 'online'
    return 'indeterminado'


def inspect_file(path):
    """Inspect a GESD file reading only its first 5 bytes and trailing 668 bytes."""
    p = Path(path)
    size = p.stat().st_size
    with p.open('rb') as f:
        head = f.read(5)
        tail_len = min(size, FOOTER * 2)
        f.seek(size - tail_len)
        tail = f.read(tail_len)
    return inspect_parts(head, tail, size)


def inspect_parts(head, tail, size):
    has_marker = tail.endswith(MARKER)
    double_footer = (
        has_marker
        and len(tail) >= FOOTER * 2
        and tail[:-FOOTER].endswith(MARKER)
    )
    real_fmt, detail = identify_header5(head)
    footer = tail[-FOOTER:] if has_marker and len(tail) >= FOOTER else b''
    key_type = classify_footer_key(footer)
    effective_footer = FOOTER * 2 if double_footer else FOOTER
    surviving = max(0, size - KNOWN_PREFIX - effective_footer) if has_marker else 0
    fully_encrypted = has_marker and size <= KNOWN_PREFIX + effective_footer
    return GesdInfo(
        size=size,
        has_marker=has_marker,
        double_footer=double_footer,
        real_format=real_fmt,
        header_detail=detail,
        key_type=key_type,
        surviving_bytes=surviving,
        fully_encrypted=fully_encrypted,
    )


def format_matches_extension(real_format, ext):
    """Check whether the detected 5-byte signature is compatible with the extension."""
    if real_format == 'desconocido':
        return True  # Do not reject synthetic/unusual prefixes; let codec engine verify.
    if ext in ('jpg', 'jpeg'):
        return real_format == 'jpeg'
    if ext == 'png':
        return real_format == 'png'
    if ext in ('mp4', 'm4a'):
        return real_format == 'isobmff'
    return True
