"""Test-candidate gate: verify the vulnerable Pillow extension is absent.
This is not a general malware scanner or a substitute for a patched release.
"""
from pathlib import Path
from sys import argv
from PyInstaller.archive.readers import CArchiveReader

p = Path(argv[1])
archive = CArchiveReader(str(p))
names = set(archive.toc)
embedded = [name for name in archive.toc if name.lower().endswith(".pyz")]
if len(embedded) != 1:
    raise SystemExit(f"Expected exactly one PYZ; found {embedded!r}")
names.update(archive.open_embedded_archive(embedded[0]).toc)
normalized = {name.replace("\\", "/").casefold() for name in names}
unexpected = sorted(name for name in normalized if "imagemath" in name or "_imagingmath" in name)
if unexpected:
    raise SystemExit(f"ImageMath code present in candidate: {unexpected!r}")
required = {"app", "engine", "jpeg_recovery", "png_general", "pil.jpegimageplugin", "pil.pngimageplugin"}
if not required <= normalized:
    raise SystemExit(f"Expected app/codec modules absent: {sorted(required - normalized)}")
print(f"Archive audit: {len(names)} entries inspected; no ImageMath or _imagingmath; app/JPEG/PNG modules present.")
print("No claim of general malware absence.")
