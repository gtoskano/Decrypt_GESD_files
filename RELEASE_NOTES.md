# 0.5.1-dev — experimental integration (not a production release)

Build based on the independent recovery-improvements branch. Adds
FFmpeg-only grouped AAC rescue to FLAC; optional safe local/ZIP backup
matching; destination and resume protections. Images with unknown
optimized Huffman or missing progressive scans may remain unrecovered.
Do not delete encrypted originals. Verify each partial output visually;
a matching backup is not a cryptographic decryption.

# Olimpo Recovery 0.4.0-alpha — expanded codec recovery

- Reconstruct JPEG restart intervals, preserving their absolute DC predictors and surviving AC information; tolerate valid trailing COM/APP JPEG metadata.
- Improve synchronization of short JPEG suffixes, with conservative geometry confidence.
- Optional healthy JPEG or MP4/MOV reference directory: reuse codec tables and parameters only, never reference media or private metadata.
- New AVC GOP carving, strict frame validation and recovery when SPS/PPS survive or a compatible reference is provided. Reference-based recovery recodes video without audio; time is estimated.
- Recognize duplicate-name suffixes, improve diagnostics for unresolved JPEG/PNG/MP4 and keep all encrypted originals.
- One representative real JPEG that previously failed now produced a validated partial recovery; other sampled failures remain unresolved without compatible codec information. See VALIDATION.md for real and synthetic results. The entire 233-file batch has not yet been retested.

**Experimental Windows x64 build.** Not a cryptographic decryptor. Verify the SHA-256 checksum; use a clean, patched computer and trusted optional FFmpeg/FAAD2 dependencies. Retain untouched copies of encrypted originals.

