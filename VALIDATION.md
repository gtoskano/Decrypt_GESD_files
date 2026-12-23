# Validation — 0.2.0-alpha

## Regression (Linux, private media, not distributed)

The integrated engine produced decodable partial output for 24 of 24 private test inputs. Source SHA-256 was checked before accepting each result. These results describe the tested profiles only, not general success rates.

| Format | Inputs | Partial outputs | Verification |
|---|---:|---:|---|
| PNG | 9 | 9 | CRC-checked surviving chunks, PNG decode/row length |
| JPEG | 12 | 12 | External JPEG_Recovery adapter and Pillow full load; quality 92 or 97 chosen per source; not exact color or geometry |
| M4A | 1 | 1 | 2325 intact AAC samples; 414 skipped; FFmpeg decode |
| MP4 | 2 | 2 | H.264 + AAC decode via FFmpeg; 1249 and 2727 frames, assumed 30 fps; audio length approximately 39.59 and 88.96 s; visual sync not independently confirmed |
| **Total** | **24** | **24** | **Partial reconstruction, not decryption** |

The original JPEG test used externally obtained code; the project distributes only an optional adapter. The Linux MP4 audio profile used libfaad.so.2. No private files, personal media, filenames or hashes are included here.

## Synthetic automated tests

Four standard-library tests passed on Linux: invalid input preserved, unique run directory, ADTS header length, invalid H.264 length rejected. Python modules compile. These tests do not establish broad media support.

## Pending

- Windows EXE compilation and GUI startup smoke test passed in [workflow run 1](https://github.com/gtoskano/Decrypt_GESD_files/actions/runs/51441968223). Full recovery acceptance test on a real Windows desktop is pending.
- Windows FAAD2 DLL interface and external JPEG plugin packaging/permission.
- Synthetic end-to-end positive test fixtures for each media profile and fuzzing untrusted input.
- Larger, diverse files, other STOP/Djvu variants, arbitrary geometry and codec profiles.
- Confirm original time base, color, orientation, audio sync and any missing portions against known-good references.

Do not publish a production-ready claim based on these tests.
