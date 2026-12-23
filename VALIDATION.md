# Validation — 0.3.0-alpha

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
