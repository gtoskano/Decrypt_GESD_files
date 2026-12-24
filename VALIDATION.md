# Validation — 0.4.0-alpha

## New batch report (0.3.0-alpha)

233 selected/processed files: 92 partial outputs, 113 short inputs classified as requiring a key or another copy, 28 reconstruction failures. The failure categories were 19 JPEG marker/profile exceptions, seven JPEG synchronization/geometry failures, one PNG and one indexless AVC MP4. Three partial MP4 outputs had no sound because FAAD2 was not configured. Reports are not source media; they cannot establish whether all files in a category can be reconstructed.

## New local real-media tests

Four representative failed inputs were supplied. The JPEG with restart markers produced a validated partial output: 111 complete intervals and inferred width 2576 pixels. Two JPEGs (one with a legal trailing COM marker) still do not synchronize with standard entropy tables; a compatible healthy reference may help, but no matching reference has been supplied. The indexless AVC video contains plausible H.264 slice runs, but no verified SPS/PPS configuration was recovered. It remains unvalidated, not counted as recovered. The previously supplied PNG was revisited: it exposes candidate scanline geometry but no reliably reconstructible whole pixels through the current conservative filter mask. No new claim of recovery is made for it.

Previously successful representative samples (two JPEGs including a duplicate-suffix filename, one PNG and one MP4) still produced validated partial outputs; a previously short JPEG remained correctly classified as requiring a key. All source files remain untouched.

## New synthetic coverage

- Standard JPEG with restart intervals aligned to rows and not aligned to rows.
- Baseline JPEG with a valid trailing COM segment.
- Nonstandard Huffman tables loaded from a compatible reference, with metadata excluded.
- Duplicate filename suffix parsing.
- Indexless synthetic 640×360 H.264 video with B frames, using codec configuration from a healthy reference. Five complete GOPs (125 frames, 25 fps reference) were reconstructed and strictly decoded. This is not proof of recovery of the user's failed clip.
- Existing safety and format tests are retained.

## Pending

Re-run all 233 files with v0.4.0-alpha. The new restart support is expected to help similar images, but results must be tested file by file. For fully encrypted media Emsisoft's decryptor may help only when a compatible legitimate key exists. Audio for indexless AVC using a reference is not yet supported; the earlier profile still requires a separate trusted FAAD2 DLL for audio.

No private media, original names, user reports or hashes are included in the repository. All new tests use synthetic data.

---

## Historical validation (0.3.0-alpha)


## Private-media regression (local Linux, samples not distributed)

The integrated native JPEG engine and expanded PNG/MP4 support were tested on 31 unique real input samples:

| Format | Test inputs | Partial recovery | Not recovered |
|---|---:|---:|---:|
| JPEG | 13 | 12 | 1 — fully encrypted/short profile |
| PNG | 14 | 13 | 1 — no confidently reconstructible pixels from preserved suffix |
| M4A | 1 | 1 | 0 |
| MP4 | 3 | 3 | 0 |
| Total | 31 | 29 | 2 |

All 24 original samples still produced partial outputs; five newly supplied files also produced partial outputs (four PNGs, one MP4). JPEG widths/heights matched the previously reconstructed reference results for all 12 large JPEGs; visual comparison showed recognizable recovered content. No filename-specific profiles or external JPEG recovery engine are used. Quality was estimated automatically on the 12 JPEGs. PNG screenshot reconstruction also validated visual layout on two new 720-pixel-wide samples. The third new screenshot did not provide enough reliable filter/predictor data to produce pixels; it was not counted as recovered. The short JPEG sample had the GESD marker but no surviving JPEG EOI after the observed prefix; it was not counted as recovered.

The independent test of indexed MP4 used a synthetic 640×360, 25 fps video with an AAC soundtrack, 9 seconds in total, a simulated damaged header/prefix and an intact trailing MOOV. Output preserved 8 seconds of video/audio and passed FFmpeg decoding checks. This is not a test of the two other unindexed videos reported as failed.

## Batch report supplied by user (previous version)

198 files: 3 partial outputs; 75 JPEG dependency errors; 113 short inputs (all under 153,939 bytes); 4 PNG profile failures; 2 unindexed MP4 profile failures; 1 file exceeding old 64 MiB limit. These report entries are not source media, so the revised recovery cannot be verified against all 198 files until a new batch is run.

## Pending

- Re-run all 198 files with the revised Windows build; different content profiles may still fail.
- Validate Windows FAAD2 DLL ABI and MP4 audio timing on user's machine.
- Obtain remaining failing PNG/MP4 source samples, if available.
- Actual decryption of fully encrypted files requires a legitimate decryption key or another copy.

Synthetic tests cover invalid input safety, separate output directories, ADTS size, invalid H.264 length, fully encrypted classification, independent JPEG recovery and (when FFmpeg is available) indexed MP4. Real media samples are never published.




## 0.5.1-dev validation (experimental integration)

- Prior 0.5.0-dev independent branch: Windows CI passed 33 tests; no merge.
- One real indexless AVC/AAC input: 384 grouped blocks decoded by FFmpeg
  without FAAD2, 7,685 AAC-LC frames, candidate cadence 44.1 kHz / 25 fps,
  approximately 178.45 seconds of stereo audio. Eight candidate blocks
  not validated; possible discontinuities. FLAC verified with strict
  FFmpeg decoding; video remains unrecovered. Rate is inferred.
- Twelve remaining WhatsApp JPEG suffixes: bounded exploratory reverse
  MCU synchronization with combinations of standard Huffman tables did
  not yield a trustworthy new reconstruction. A rare short-tail
  syntactic match was rejected rather than declared a photo recovery.
- Synthetic fixtures cover grouped AAC without FAAD2, backup exact suffix
  matching including ZIP, ambiguous and incorrect candidates, short input
  review only, output preservation and nested destination rejection.
- Full 233-file regression remains pending because the complete set of
  encrypted originals is not available to this test environment.
- Integration test run on Linux: 40/40 pass, including all 33 inherited
  tests and the seven new tests. A small real-sample regression retained
  four previously partial image/video recoveries; not a complete corpus
  regression. Windows build must complete independently.
