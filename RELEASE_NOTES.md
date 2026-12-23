# Olimpo Recovery 0.2.1-alpha

**UI hotfix:** The start button now sits above the scrollable file table, so smaller Windows screens cannot hide it beneath the list. Added geometry checks to Windows smoke tests.

Experimental Windows x64 GUI for **partial recovery, not decryption**, of media affected by the STOP/Djvu GESD profile.

- Select multiple files or a folder, choose output destination, and recover to a new run directory.
- No network calls, no modification of input files, no ransom payment.
- PNG reconstruction works without external dependencies in the Windows EXE.
- M4A and MP4 require local FFmpeg. MP4 audio additionally requires compatible FAAD2. JPEG uses the optional external JPEG_Recovery adapter; it is not bundled.
- The tested profiles produced partial outputs on 24 private samples in Linux. The Windows EXE is built and GUI-smoke-tested in GitHub Actions. Real Windows recovery with external components remains to be tested.
- No private samples or unlicensed third-party recovery code are bundled.
- Keep original files, use copies in an isolated, patched environment, and verify output manually. Colors, geometry, timing, metadata and encrypted portions may be missing or inaccurate.

`SHA256SUMS.txt` contains the executable checksum. The binary is unsigned. Do not bypass security warnings; if in doubt, inspect and build the open source code yourself.

**Spanish:** Esta versión preliminar reconstruye datos multimedia que sobrevivieron al cifrado. No promete descifrar archivos GESD ni recuperar el 100 % de los datos. Consulta el README antes de usarla.
