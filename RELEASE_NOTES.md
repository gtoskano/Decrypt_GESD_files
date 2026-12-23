# Olimpo Recovery 0.3.0-alpha — general recovery

- Built-in independent JPEG reconstruction (no external JPEG module), auto quality estimation and geometry inference.
- PNG: automatic scanline geometry detection, all five PNG filters with transparent uncertain pixels.
- MP4: intact MOOV index recovery for other resolutions/codecs, plus existing indexless profile.
- 256 MiB default input limit, adjustable to 1 GiB; classify fully encrypted/short inputs separately.
- Local regression: 29 partial reconstructions of 31 real test inputs, including all 24 previous samples and five new samples. Two sources did not provide data that could be safely reconstructed. Synthetic indexed MP4 and JPEG positive tests.
- No decryption keys are generated or guessed. Retain originals. FFmpeg and optional FAAD2 are still separate trusted dependencies for multimedia. See README and VALIDATION for limits; the full 198-file batch is not yet retested.

**Windows x64 experimental build.** The executable is unsigned; verify the included SHA-256 checksum and build from source if in doubt.
