# Decrypt_GESD_files — Olimpo Recovery

**Experimental local recovery of surviving media from STOP/Djvu GESD files. Not a cryptographic decryptor.** The original encrypted bytes are not modified, and files that cannot be reconstructed are honestly reported.

## Security hold / Pausa de distribución

The 0.5.1-dev Windows artifact was blocked by Chrome Safe Browsing. Its SHA-256 and embedded application bytecode matched the recorded build and public source, but that does not prove safety. A dependency audit found known vulnerabilities in Pillow 11.3.0. **Do not override warnings, disable protection or use the blocked executable.** This branch is a source-only security candidate, not a new release; see [SECURITY.md](SECURITY.md).

## Windows / Uso en Windows

1. For maintainers: review the source and security findings first. No Windows binary is recommended from this branch until the security gate is resolved. The following describes the intended application workflow.
2. Select files or a folder, select a separate destination, and click **INICIAR RECUPERACIÓN**. Results and JSON/CSV reports are in a new directory. Original inputs are never overwritten.
3. PNG and JPEG are now integrated. For M4A/MP4, select a trusted FFmpeg executable or place it on PATH or next to Olimpo_Recovery.exe (also supported in a `bin` subdirectory). For some unindexed MP4 audio profiles FAAD2 may help, but grouped AAC can now be decoded by FFmpeg alone to FLAC when video fails. Compatible local DLLs named `libfaad-2.dll`, `libfaad.dll` or `faad.dll` beside the EXE or in its `bin` directory are detected. They are not bundled.
4. Optional: choose a folder containing healthy JPEG and/or H.264 MP4/MOV reference media in Options. Prefer files from the same encoder/device and settings as the damaged originals. Only codec configuration is reused, never reference image pixels, video frames or personal metadata. The program tries normal reconstruction first, then compatible references.
5. The JPEG quality setting defaults to automatic. The PNG width/channels setting is a hint, followed by inference. The maximum input file size defaults to 256 MiB and is adjustable to 1,024 MiB; large files require sufficient RAM.

## What can be recovered?

The engine reconstructs the surviving suffix beyond the observed 153,605-byte encrypted prefix and 334-byte footer for these GESD samples.

| Format | Strategy | Limitations |
|---|---|---|
| JPG/JPEG | Independent baseline JPEG entropy scan with standard Huffman tables, MCU synchronization, spatial correlation for inferred width and DC/quantization estimation | Supports standard Huffman and valid restart intervals; optional healthy baseline reference can supply nonstandard DHT/DQT. Short tails, progressive JPEG, unknown custom tables or unreliable geometry may still fail. Color, orientation, geometry and initial rows may differ |
| PNG | Verified CRC IDAT chain and DEFLATE restart search; infer RGB/RGBA 8-bit scanline geometry and apply all five PNG filters with conservative transparency mask | Only confidently inferred profiles; missing dictionary/previous-line dependencies remain transparent; some screenshots are not recoverable |
| MP4 | If final MOOV index remains intact, preserve original sample offsets/codecs and seek to a surviving indexed keyframe. Otherwise, use the tested H.264 848x480 WhatsApp scan profile, or locate AVC runs and validate complete GOPs using surviving or reference SPS/PPS | FFmpeg required; audio in fallback profile requires FAAD2. The reference/embedded-profile method tries remuxing validated GOPs and optional audio; timing is estimated. Missing profile data, unsupported layouts or damaged GOPs can still fail |
| M4A | Recover AAC frames using preserved MOOV tables (tested mono, 44.1 kHz, single chunk profile) | FFmpeg required; other layouts may fail |
| Fully encrypted or short input | Report **CLAVE_REQUERIDA** if the entire original file fits in the observed encrypted prefix | No surviving payload to reconstruct by this method; requires legitimate decryption or backup |

Files renamed with a duplicate suffix (e.g. photo.jpg(1).gesd) are recognized. The app only claims partial recovery when it writes and validates an output. The geometry, compression tables, colors, and times in reconstructed media are estimates, not proof of byte-perfect restoration. Some reconstructed images may be rotated or have a cropped top. A successfully parsed file may still have visual defects.

For files that need an actual key, the [Emsisoft STOP/Djvu decryptor](https://www.emsisoft.com/en/ransomware-decryption/stop-djvu/) may help only if a supported key exists. Use a copy. Olimpo does not collect or submit files or keys.

## Dependencies and source edition

Python 3.12 with Tkinter, Pillow and NumPy. Source edition: candidate runtime dependencies are pinned in `requirements-runtime.txt`; build dependencies are in `requirements-build-windows.txt`. The security candidate is for isolated testing only. Do not distribute a binary until the security findings are resolved. The Windows EXE includes Python/Pillow/NumPy; no separate JPEG recovery module is needed. It does not redistribute FFmpeg or FAAD2.
- FFmpeg: obtain a trusted local distribution via [FFmpeg downloads](https://ffmpeg.org/download.html).
- FAAD2: [upstream project](https://github.com/knik0/faad2), optional for recovering raw AAC packets in indexless video. No binary is redistributed because it has separate license obligations. Windows ABI still requires validation.
- Pillow and NumPy retain their licenses. The original Olimpo code remains MIT-licensed.

## Validation / Validación

See [VALIDATION.md](VALIDATION.md) for exact test scope, limitations and outstanding tests. Run synthetic/unit tests with `python -m unittest discover -s tests -v`. Public releases use Windows GitHub Actions build and GUI smoke tests. Private samples and hashes are not published.

## Security

Process copies of files on a patched, clean system. Do not run executables from an infected drive. The program is offline, does not contact a ransomware server, does not guess keys, and never deletes originals. Output validation is not a guarantee that all data are authentic or complete. External decoders must come from trusted sources. Keep untouched originals even when partial reconstruction succeeds.




## 0.5.1-dev — integrative experimental branch

Based on the independent 0.5.0-dev improvements. Not merged into main.

- New **FFmpeg-only AAC grouped-block recovery**: when video cannot be
  recovered, compatible contiguous AAC blocks can be decoded to FLAC
  (no DLL, no fabricated missing samples). The original compressed AAC
  packet index is not reconstructed by this path. Rate is estimated from
  a reference or packet/video cadence, with uncertainty reported.
- Optional **backup folder / ZIP search** under Options. The index tries
  intact prefix, original length and the entire surviving suffix (at
  least 4 KiB with nontrivial diversity). A uniquely matching, decodable
  copy is marked `RESPALDO_COINCIDENTE`, not decrypted. No archive is
  extracted. For short files without sufficient clear bytes, matching
  names/sizes/header only produce review suggestions. Multiple distinct
  matches are never automatically selected. Search is bounded.
- Validated output staging and no overwrite; destination outside a
  folder explicitly imported as a batch. Resume rechecks successful
  output hashes and retries unresolved entries. A newly chosen reference
  or backup may turn a previous failure into a new result.
- `PNG_DEPENDENCIA_LZ77` separates low surviving-byte independence from
  other filter/geometry issues. Three dictionary probes are conservative
  indicators, not a proof of unique original pixels.
- Some JPEG fragments remain undecodable when their original Huffman
  tables, progressive scans or geometry are missing. Opening a guessed
  JPEG is not proof of a valid reconstruction. No synthetic visual
  content is used to fill missing image regions.

No private input media, paths, personal hashes, or reports are distributed.
