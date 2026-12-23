# Decrypt_GESD_files — Olimpo Recovery

**Experimental local partial recovery for STOP/Djvu (.GESD) affected media.**  
**Recuperación parcial local de archivos multimedia afectados por STOP/Djvu (.GESD).**

> Not a decryptor, antivirus or universal repair utility. It reconstructs surviving unencrypted bytes; missing encrypted content cannot be restored by this method. Always keep the original files. / No es un descifrador ni antivirus: reconstruye datos sobrevivientes sin cifrar. No elimina ni modifica los originales.

## Windows

1. Download and extract the source package into an ordinary folder. Use copies of the encrypted files, isolated from the infected system. Never execute programs from an affected USB.
2. Install Python 3.10+ with Tcl/Tk (Python 3.12 recommended) from [python.org](https://www.python.org/downloads/). Double-click `Iniciar_Olimpo.cmd` to start the source edition. Alternatively, run `python app.py`.
3. Select files (multiple selection is supported) or a directory. Select a separate output directory. Configure necessary dependencies under **Opciones y dependencias**.
4. Click **INICIAR RECUPERACIÓN**, displayed above the scrollable file list. A unique subdirectory contains new files marked `_RECUPERACION_PARCIAL`, plus CSV/JSON reports. A failed/unsupported file is reported, not presented as recovered. Do not delete your encrypted copies, even if an output opens.

## Supported profiles / Perfiles admitidos

| Extension | Scope and limitations | Dependencies |
|---|---|---|
| PNG.GESD | Apple-like PNG with surviving CRC-verified IDATs, unfiltered 8-bit RGB, assumed width 1242 (configurable); crop missing rows, mark ambiguous pixels transparent | Python stdlib |
| JPG/JPEG.GESD | Baseline entropy-stream reconstruction without reference; inferred quantization tables, DC/color adjustment, dimensions and orientation may be wrong; JPEG/SEFT tail profiles | Optional external JPEG_Recovery module + Pillow |
| M4A.GESD | Intact trailing MOOV, one audio chunk, AAC-LC mono 44.1 kHz, sample offsets and sizes retained; omit affected AAC packets | FFmpeg |
| MP4.GESD | Specific older WhatsApp H.264 CAVLC 848×480, 30 fps assumed, recovered IDRs/P frames; optional AAC-LC 44.1 kHz stereo from interleaved payloads; audio sync and image appearance require visual checking | FFmpeg; optional FAAD2 for audio |

Other formats and variations are **unsupported**. The program only accepts the observed 334-byte STOP/Djvu footer marker and starts recovery after the observed 153605-byte damaged region; these numbers are profile assumptions, not a universal ransomware specification. Do not interpret a technically decodable output as proof of exact recovery. Original metadata, initial frames, timestamps, colors and orientation may be missing.

## Componentes externos / Dependencies

The GUI does **not** download, install or update dependencies. Select executables or modules from trusted sources. Do not obtain arbitrary DLLs from third-party download sites.

- **FFmpeg**: obtain a trusted Windows build via [ffmpeg.org/download.html](https://ffmpeg.org/download.html), then choose the local `ffmpeg.exe` from Options (or put it on PATH). The app remuxes and validates saved audio/video streams with FFmpeg. Without it, M4A/MP4 are reported as not recovered.
- **FAAD2**: optional for MP4 audio. A trusted compatible native DLL exporting NeAACDecOpen, NeAACDecInit2, NeAACDecDecode, NeAACDecClose is required ([upstream](https://github.com/knik0/faad2)). Match the CPU architecture of Python; select the DLL explicitly. Without it, MP4 recovery is video-only. The binding was exercised against Linux libfaad.so.2; Windows DLL ABI must still be verified.
- **JPEG_Recovery**: optional adapter to the compatible `jpegmedic.core.sampleless`, `jpegmedic.core.jpeg` and `jpegmedic.core.colorfix` interfaces from [DRCRecoveryData/JPEG_Recovery](https://github.com/DRCRecoveryData/JPEG_Recovery). This repository does not contain that code. No explicit redistribution license was verified; obtain permission or use only under applicable upstream terms. To enable the adapter, select the local trusted source directory containing `jpegmedic/core/sampleless.py`. The source edition also requires `python -m pip install Pillow`. Do not select a directory with unknown Python code. Quality 97 is an approximation; try other values (92 was preferable for three test images). JPEG recovery is experimental, not universal.

No private media, source sample, hash of a private sample, or external binary is included. The application processes data on the local computer; no network calls or cloud AI are used.

## Create a Windows EXE

The source edition works with Python already installed. For a Python-independent Windows executable:

```powershell
.\build_windows.ps1
```

Run that command from a trusted Windows development environment with Python 3.12. It installs build dependencies, runs synthetic tests, and builds `dist\Olimpo_Recovery.exe` (one-file GUI) plus prints SHA-256. FFmpeg, optional FAAD2 and the optional JPEG module remain separate, so the EXE itself does not distribute those dependencies.

Alternatively, in your GitHub repository go to **Actions → Windows build → Run workflow** (or push to main). The workflow produces the executable and checksum in its downloadable artifact. The [first Windows build](https://github.com/gtoskano/Decrypt_GESD_files/actions/runs/51441968223) completed successfully, including a GUI startup smoke test. The initial public pre-release is experimental and unsigned; the app’s recovery functionality with external components still requires Windows acceptance testing. The release workflow publishes the initial alpha only after a successful build, without replacing an existing release.

## Validation / Validación

Run synthetic tests:

```shell
python -m unittest discover -s tests -v
```

The implementation was tested locally with real previously affected media. Those private media samples are not shipped. See VALIDATION.md for test counts and explicit gaps. Public testing should use generated non-private media and simulated damaged headers, without actual malware.

## Security and privacy

- Treat infected media as untrusted. Scan/isolate it on a patched system; native media parsers can have vulnerabilities.
- Operate on copies, select an independent output folder, and keep originals. Inputs are opened read-only and checked with SHA-256 before recording success.
- No overwrite of prior output is intended; each run has its own directory and each recovered media file is opened exclusively.
- Reports contain filenames and hashes; share reports only after removing private information.
- Do not submit confidential samples or ransomware executables to GitHub issues. Report a profile, anonymized error, and optionally a synthetic fixture.
- No keys are derived, no ransom is paid, and no malware is executed.

## License

The proposed license of the original Olimpo Recovery code is MIT (see LICENSE). Maintainer approval is required before a public release. The third-party projects above retain their own terms. No externally authored JPEG recovery code, FAAD2 or FFmpeg binary is redistributed here.
