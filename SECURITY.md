# Security status / Estado de seguridad

**Distribution hold — 0.5.1-dev Windows artifact.** Do not override a security warning. This branch is a test-only candidate; no new executable is distributed.

## Evidence

- Original source commit: `471076958a4d7bdc7cd53ce6f671a2a960c4b98e`
- Original [build](https://github.com/gtoskano/Decrypt_GESD_files/actions/runs/51484990813), artifact 17727321127, 40 Windows unit tests passed. The original build had no antivirus gate.
- SHA-256 of the downloaded ZIP: `12b31fdee33c349b86c56f273a5314e305dd3b085ff65241905d720d5d12a924`; SHA-256 of executable: `0dae3941223054db8de2054c867fdfc4a19d1ddd02be40466928895c2e842119`. Both matched GitHub's recorded values.
- Static PE inspection: unsigned Windows x64 application, PyInstaller archive and expected Python/Tk/Pillow/NumPy contents; no execution performed during inspection. The 12 project modules' compiled Python code objects matched compilation of the corresponding verified public source files (Python 3.12, excluding source filename metadata). This is not an independent verification of every bundled native dependency or of the bootloader.
- A source review examined imports and file/process access. Project code reads selected media/backups, creates outputs, and invokes configured media tools; it does not implement ransomware encryption, startup persistence or network uploads. This is a scoped review, not a guarantee of the behavior of dependencies or external tools. Automatic discovery of FFmpeg/FAAD2/untrunc is a remaining trust boundary: obtain binaries independently from trusted sources.
- [Independent scanner and dependency audit workflow](https://github.com/gtoskano/Decrypt_GESD_files/actions/runs/51486980878) targets only the exact existing archive; does not execute or republish it. Defender signature refresh failed with an RPC error; therefore no Defender verdict from that run. The first ClamAV attempt failed to parse its configuration; the [corrected run](https://github.com/gtoskano/Decrypt_GESD_files/actions/runs/51487977817) updated signatures and verified both hashes, then reported **2 scanned files, 0 infected files** (ClamAV 1.5.5, daily database 28220). A [second Defender attempt](https://github.com/gtoskano/Decrypt_GESD_files/actions/runs/51487815238) again failed before scanning (RPC/provider load failure). One clean engine is not a Safe Browsing clearance or proof of safety.
- The dependency audit identified 77 vulnerability records in Pillow 11.3.0. These records do not establish malware or explain the Chrome verdict. Pillow 13.0.0 includes important upstream security fixes; the [ImageMath advisory](https://github.com/python-pillow/Pillow/security/advisories/GHSA-rr9w-vmjp-9cg9) (CVE-2026-137940) remains in the candidate dependency audit; the vendor lists 13.1.0 as patched, not yet shipped as a stable release on PyPI as of 2026-12-23. The project does not use ImageMath or TIFF recovery. The candidate restricts all image decode calls to JPEG/PNG, and its build script fails closed if the dependency audit cannot run or returns findings.

## Candidate validation (source only)

- [Windows source validation](https://github.com/gtoskano/Decrypt_GESD_files/actions/runs/51487651525): installed Pillow 13.0.0 and NumPy 2.2.6, **41 tests passed and GUI self-test succeeded**. The independent dependency audit in the same workflow reported one remaining advisory (down from 77 records). The overall security workflow is intentionally red because the audit is a release gate.
- Local Linux validation: 41 tests passed with Python 3.12.16, Pillow 13.0.0 and NumPy 2.3.5.
- No new executable was compiled or published. No private samples were added to GitHub. The prior original artifact is retained as evidence only. The main branch was not changed.

## Distribution policy

1. Never use a renamed or rewrapped binary to circumvent security systems.
2. Use an isolated, patched test machine with working malware protection and only synthetic samples.
3. Require clean dependency audit or a documented, independently reviewed mitigation and a patched dependency. Test all formats again after a dependency upgrade.
4. For future release, pin and verify dependencies, attest exact executable provenance (GitHub Artifact Attestations), obtain publisher Authenticode signing, scan exact final signed artifact and submit suspected false-positive reports to the relevant vendors. Signing/attestation verifies origin, not absence of malware.
5. Keep the release manual, with explicit review. Do not auto-promote this branch or replace the blocked artifact.
6. Report concerns through GitHub privately if they contain sensitive information. Never upload users' private GESD files, recovered content or personal IDs to antivirus services.

Sources: [Chrome download warnings](https://support.google.com/chrome/answer/6261569), [PyInstaller false-positive guidance](https://github.com/pyinstaller/pyinstaller/blob/develop/.github/ISSUE_TEMPLATE/antivirus.md), [Pillow 13.0.0 security release notes](https://pillow.readthedocs.io/en/stable/releasenotes/13.0.0.html), [GitHub build provenance guidance](https://docs.github.com/en/code-security/tutorials/implement-supply-chain-best-practices/securing-builds).

## Isolated mitigated test executable — 0.5.2-test-mitigated

**Test only; the public distribution hold remains.** The stable Pillow 13.1.0 release was not yet available at build time. The upstream advisory GHSA-rr9w-vmjp-9cg9 concerns the unused ImageMath module. Rather than build a development Pillow wheel, this separate branch preserves the official stable Pillow 13.0.0 wheel and excludes both `PIL.ImageMath` and `PIL._imagingmath` from the frozen archive. Its isolated test gate permits only the documented ImageMath finding from the pinned dependency audit; the regular release gate on the security-candidate branch remains strict. There is no change to the recovery algorithm from 0.5.2-security-dev.

- [Build/test/scan workflow](https://github.com/gtoskano/Decrypt_GESD_files/actions/runs/51489202655), source commit `c583a45ef95bce325c838a4c99ca2cb5c4f2ceeb`, completed successfully. 41 unit tests passed, source GUI and frozen GUI/JPEG/PNG self-tests passed. The frozen runtime could not resolve either forbidden module. Archive inventory checks confirmed both modules absent; a second independent static check verified all 12 application bytecode modules against source.
- [GitHub build provenance attestation](https://github.com/gtoskano/Decrypt_GESD_files/attestations/86146971) verified before scanning. Authenticode signature status remains NotSigned; no claim that Chrome will accept it.
- ClamAV 1.5.5 with daily signatures 28220 scanned the exact EXE and reported 0 infected files. This is a single engine result, not proof of safety. Defender did not successfully run in the earlier hosted Windows environment.
- EXE SHA-256: `aba1f677a034456cf5334812a7d19ab126b249136ab849b19bf39a284ff76cff`.
- Final test ZIP SHA-256: `c468eb3032fc7f5f0adf4532c80423a4fc6f61df1a6fd56e84619d1d1105530d`. [Test artifact 17729260938](https://github.com/gtoskano/Decrypt_GESD_files/actions/runs/51489202655/artifacts/17729260938), 30-day retention, not a public release. Do not use the intermediate artifact.
- Test only using copies, in a patched protected Windows environment. If Chrome or any antivirus blocks the artifact, stop rather than override. The vendor advisories and publisher signing remain part of the release policy. `main` was not changed.
