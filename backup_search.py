"""Optional local backup discovery; never writes into or extracts an archive.

A matching length, intact 5-byte prefix and *entire* surviving suffix (>=4 KiB,
nontrivial byte diversity) identify a strong backup candidate. The missing
encrypted region is not authenticated. Short files only produce review hints.
"""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import hashlib, os, stat, zipfile
from PIL import Image
from io import BytesIO
from png_recovery import KNOWN_PREFIX, FOOTER
from video_recovery import verify
from tempfile import TemporaryDirectory

MEDIA = {'.jpg','.jpeg','.png','.mp4','.m4a'}
MAX_ENTRIES = 150_000
MAX_ARCHIVES = 1000
MAX_CANDIDATES = 120

def _link(p):
    try:
        return p.is_symlink() or bool(getattr(p.lstat(), 'st_file_attributes', 0) & 0x400)
    except OSError:
        return True

@dataclass(frozen=True)
class Entry:
    path: Path
    size: int
    member: str = ''
    ordinal: int = -1

    @property
    def name(self):
        return PurePosixPath(self.member).name if self.member else self.path.name

    @property
    def label(self):
        return str(self.path) + ('::'+self.member if self.member else '')

    def read(self, max_size):
        if self.size > max_size or _link(self.path):
            raise ValueError('Respaldo fuera de límites.')
        if self.member:
            with zipfile.ZipFile(self.path) as z:
                info=z.infolist()[self.ordinal]
                if info.filename!=self.member or info.file_size!=self.size or info.flag_bits&1:
                    raise ValueError('Entrada ZIP cambió.')
                with z.open(info) as f:
                    return f.read(max_size+1)
        with self.path.open('rb') as f:
            return f.read(max_size+1)

class BackupIndex:
    def __init__(self, folder):
        self.sizes=defaultdict(list)
        self.truncated=False
        if not folder:
            return
        scanned=archives=0
        for root,dirs,files in os.walk(folder,followlinks=False):
            dirs[:]=[d for d in sorted(dirs) if not d.startswith('Olimpo_Recovery_') and not _link(Path(root)/d)]
            for name in sorted(files):
                p=Path(root)/name
                scanned+=1
                if scanned>MAX_ENTRIES:
                    self.truncated=True;return
                try:
                    if _link(p) or not p.is_file():
                        continue
                    if p.suffix.lower() in MEDIA:
                        self.sizes[p.stat().st_size].append(Entry(p,p.stat().st_size))
                    elif p.suffix.lower()=='.zip':
                        archives+=1
                        if archives>MAX_ARCHIVES:
                            self.truncated=True;continue
                        with zipfile.ZipFile(p) as z:
                            for i,info in enumerate(z.infolist()):
                                scanned+=1
                                if scanned>MAX_ENTRIES:
                                    self.truncated=True;return
                                member=PurePosixPath(info.filename)
                                # Even though no archive path is extracted, exclude unusual/link entries.
                                if info.is_dir() or info.flag_bits&1 or member.is_absolute() or '..' in member.parts or stat.S_ISLNK(info.external_attr>>16):
                                    continue
                                if member.suffix.lower() in MEDIA:
                                    self.sizes[info.file_size].append(Entry(p,info.file_size,info.filename,i))
                except (OSError,zipfile.BadZipFile,ValueError):
                    continue

    def match(self, encrypted, original_name, max_size, ffmpeg=None):
        original_size=len(encrypted)-FOOTER
        prefix=encrypted[:5]
        suffix=encrypted[KNOWN_PREFIX:-FOOTER] if len(encrypted)>KNOWN_PREFIX+FOOTER else b''
        strong=len(suffix)>=4096 and len(set(suffix))>=32
        entries=self.sizes.get(original_size, [])
        # If only header survives, do not offer a best guess as a recovered file.
        name=Path(original_name).name.casefold()
        entries=sorted(entries,key=lambda x:x.name.casefold()!=name)
        matches={};review=[]
        for entry in entries[:MAX_CANDIDATES]:
            if not strong and entry.name.casefold()!=name:
                continue
            try:
                b=entry.read(max_size)
                if len(b)!=original_size or b[:5]!=prefix:
                    continue
                if suffix and b[KNOWN_PREFIX:]!=suffix:
                    continue
                if not strong:
                    review.append(entry.label);continue
                ext=PurePosixPath(entry.name).suffix.lower()
                if ext in ('.jpg','.jpeg','.png'):
                    with Image.open(BytesIO(b), formats=["JPEG", "PNG"]) as im:
                        if im.format not in ('JPEG','PNG'):
                            continue
                        im.verify()
                    with Image.open(BytesIO(b), formats=["JPEG", "PNG"]) as im:im.load()
                elif not ffmpeg:
                    review.append(entry.label);continue
                else:
                    with TemporaryDirectory(prefix='olimpo_backup_verify_') as td:
                        test=Path(td)/('candidate'+ext);test.write_bytes(b);verify(ffmpeg,test)
                sha=hashlib.sha256(b).hexdigest()
                # Never select if two distinct originals share the same preserved suffix.
                if sha not in matches:
                    matches[sha]=(entry,b)
                if len(matches)>1:
                    review.extend(x[0].label for x in matches.values());break
            except Exception:
                continue
        if len(matches)==1 and len(entries)<=MAX_CANDIDATES and not self.truncated:
            e,b=next(iter(matches.values()))
            return (e,b),review
        review.extend(e.label for e,_ in matches.values())
        return None,list(dict.fromkeys(review))[:MAX_CANDIDATES]
