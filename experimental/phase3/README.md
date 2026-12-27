# Phase 3: exact EOI reachability and remaining identifiability limits (2026-12-27)

Base: Gemini research commit `5a2b970748e98416973b480233b0144bc326ead2`.
The production recovery engine is **unchanged**. Results are not cryptographic
decryption. Only the known intact suffix of each sample was interpreted. This
branch contains no private images, source filenames, content hashes, personal
IDs, or reference material.

## Independent validation

- Full supplied suite: **60/60 passed** on Linux with Python 3.12, Pillow 13.0.0,
  NumPy 2.3.5 and FFmpeg available.
- Previous unresolved real cohort: 12 JPEG + 1 PNG. Native recovery: **0/13**.
  Original SHA-256 matched before and after for all 13 (not published).
- New exact EOI DAG: evaluate each bit position under an explicit table model,
  reuse per-block transitions across MCU layouts, back-propagate from legal
  EOI padding. This removes the earlier chunk-search heuristic, but does
  not prove the supplied table model or image geometry.
- Standard and shared-table layouts: 3/3 generated 1280px controls showed
  correct 80-MCU width (4:2:0), 0/3 random-noise controls yielded a geometry
  hypothesis. No substantial chain (>=50% of suffix) in 12/12 real JPEGs.
- Optional exploratory bank: 210 optimized baseline profiles generated from
  15 locally authorized healthy references and 6 synthetic scenes, five
  quality settings (65,75,82,90,95), two subsamplings (4:4:4 and 4:2:0).
  2,520 profile/file combinations in one pass. None reached 50% of an
  intact suffix with corroborating geometry. A second pass lowered
  the threshold to 5%: 4 weak hypotheses in 3 files, all with inferred width
  at the lower search bound (8 MCUs) and neither the DC nor IDCT-edge
  estimator corroborating it. Best chain: 216 MCUs, 29.98% of suffix,
  alpha at lower bound 0.05. **Do not export these as recovered photographs.**
  The bank is not a representative search of all possible DHTs.

## PNG finding

The current parser identified 26,587 bytes of surviving compressed
DEFLATE stream, but its only accepted block begins at byte 21,410, bit 6.
That means approximately 80.5% of the surviving compressed stream has not
been structurally decoded. The final dynamic block inflated to 87,989 bytes.
Five candidate geometries were examined by the symbolic solver. Zero
exact pixel channels were proven; 720x40 RGB is just one candidate
(540x40 RGBA has the same stride). 5.2% independent residual bytes
and 1,469 independent residual bytes in known Sub rows do not imply
exact absolute image pixels.

The accepted block has BFINAL=1. Under the hypothesis that its boundary
is genuine and immediately follows a compressed block, the preceding
bits are inconsistent with both the standard fixed-Huffman EOB code and
the final block's dynamic EOB code. This does **not** rule out a stored
block or a different dynamic table. The next target is a robust,
conditional earlier-block reconstruction, not speculation about the
encrypted prefix.

## Build and run the diagnostic tests

From the repository root on Linux:

```sh
c++ -O3 -shared -fPIC experimental/phase3/exact_eoi_dp.cpp -o /tmp/exact_eoi_dp.so
OLIMPO_EOI_LIB=/tmp/exact_eoi_dp.so python -m unittest experimental.phase3.test_exact_eoi_dp -v
```

Three native diagnostic tests passed: exact exhaustive small-suffix
comparison against the existing Python Reader, three known-width controls,
three negative noise controls. Not a Windows-tested or release-ready binary.
The scan input is unstuffed entropy data, with a 1 MiB size cap.

## Recommended next experiments for Gemini/Antigravity

1. Benchmark exact suffix reachability against real *synthetic* optimized
   JPEG tables, not only Annex K. Include blind evaluation, real DHT
   ground truth, noisy and progressive negatives, and a minimum margin
   between mutually incompatible models. Detect boundary minima and
   reject them without independent geometry evidence.
2. Distinguish baseline custom DHT from progressive final refinement using
   matched synthetic cohorts. The current statistics and failed models
   cannot uniquely determine which type the real files use. Focus on
   identifiability of symbols/table classes, not maximizing path length.
3. PNG: develop and test reverse DEFLATE token/previous-block diagnosis
   anchored to the surviving final block, with known previous-table
   positive controls and independent synthetic unknown-table negatives.
   Verify exact residual and pixel ground truth before any production change.
4. Run a paired baseline/candidate benchmark on identical synthetic and
   authorized real inputs. Count only new validated salvage, not the
   number of valid output containers or hypotheses. Keep all media
   private; report aggregate results. No production release until
   real gains are independently validated and regressions checked.
