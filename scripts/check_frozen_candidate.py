"""Test/beta-candidate gate: verify the vulnerable Pillow ImageMath extension is absent
and expected app, Phase 3/4, and native C++ modules are present.
This is not a general malware scanner or a substitute for a patched release.
"""
from pathlib import Path
from sys import argv
from PyInstaller.archive.readers import CArchiveReader

p = Path(argv[1]).resolve()
archive = CArchiveReader(str(p))
names = set(archive.toc)
embedded = [name for name in archive.toc if name.lower().endswith(".pyz")]
if len(embedded) != 1:
    raise SystemExit(f"Expected exactly one PYZ; found {embedded!r}")
names.update(archive.open_embedded_archive(embedded[0]).toc)

# In --onedir builds, also inspect all files inside the sibling _internal/ folder.
disk_files = set()
internal_dir = p.parent / "_internal"
if internal_dir.is_dir():
    for fp in internal_dir.rglob("*"):
        if fp.is_file():
            disk_files.add(fp.relative_to(p.parent).as_posix().casefold())

normalized = {name.replace("\\", "/").casefold() for name in names} | disk_files
unexpected = sorted(name for name in normalized if "imagemath" in name or "_imagingmath" in name)
if unexpected:
    raise SystemExit(f"ImageMath code present in candidate: {unexpected!r}")

required = {
    "app",
    "engine",
    "advanced_recovery",
    "jpeg_recovery",
    "png_general",
    "pil.jpegimageplugin",
    "pil.pngimageplugin",
    "experimental.phase4.jpeg_dht_exact",
    "experimental.phase4.deflate_phase4",
}
if not required <= normalized:
    raise SystemExit(f"Expected app/codec/phase4 modules absent: {sorted(required - normalized)}")

has_eoi_dll = any(n.endswith("exact_eoi_dp.dll") for n in normalized)
has_def_dll = any(n.endswith("deflate_reverse_v4.dll") for n in normalized)
if not (has_eoi_dll and has_def_dll):
    raise SystemExit(f"Missing bundled native C++ DLLs: exact_eoi_dp={has_eoi_dll}, deflate_reverse_v4={has_def_dll}")

print(
    f"Archive & bundle audit: {len(names)} archive entries + {len(disk_files)} disk files inspected; "
    f"no ImageMath or _imagingmath; app/JPEG/PNG/Phase4 modules and native C++ DLLs present."
)
print("No claim of general malware absence.")
