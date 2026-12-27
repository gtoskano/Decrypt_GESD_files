"""Reproducible Phase 3 research runner covering Chatty's Recommendations #1, #2, and #3.

Run from repository root (auto-compiles optional C++ kernels into /tmp if c++ is available):
    python3 scripts/run_phase3_research.py
"""
import io
import os
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))

import png_general as pg
from jpeg_profiles import profile as load_jpeg_profile
from jpeg_progressive import parse_surviving_scans
from test_improvements import synthetic_photo
from test_research_improvements import rich_scene

from experimental.phase3.deflate_reverse import (
    ReverseDeflateEngine,
    analyze_final_block_window_dependencies,
    compare_consecutive_block_tables,
    fixed_rfc1951_lengths,
    parse_all_deflate_blocks,
    verify_replayed_png_filters,
)
from experimental.phase3.jpeg_phase3_research import (
    _generate_diverse_scene,
    cpp_guided_dht_search,
    evaluate_dht_hypothesis_strict,
    parse_jpeg_dht_lengths,
    run_matched_cohort_identifiability,
    select_best_model_with_margin,
)


def _maybe_compile(cpp_rel, out_so):
    if os.path.exists(out_so):
        return out_so
    cxx = shutil.which('c++') or shutil.which('g++')
    if not cxx:
        return None
    subprocess.run([cxx, '-O3', '-shared', '-fPIC', str(ROOT / cpp_rel), '-o', out_so], check=True)
    return out_so


def _extract_raw_deflate(raw_png):
    pos, idat = 8, bytearray()
    while pos + 8 <= len(raw_png):
        ln = int.from_bytes(raw_png[pos:pos + 4], 'big')
        tp = raw_png[pos + 4:pos + 8]
        if tp == b'IDAT':
            idat.extend(raw_png[pos + 8:pos + 8 + ln])
        pos += 12 + ln
    return bytes(idat)[2:-4]


def main():
    eoi_so = os.getenv('OLIMPO_EOI_LIB') or _maybe_compile('experimental/phase3/exact_eoi_dp.cpp', '/tmp/exact_eoi_dp.so')
    def_so = os.getenv('OLIMPO_DEFLATE_LIB') or _maybe_compile('experimental/phase3/deflate_reverse_dp.cpp', '/tmp/deflate_reverse_dp.so')

    print('=' * 96)
    print('REC #3 (PNG): Reverse DEFLATE Anchored to Surviving Final Block (Positive & Negative Controls)')
    print('=' * 96)
    eng = ReverseDeflateEngine(def_so)
    arr_u = rich_scene(720, 960, seed=801)
    bu = io.BytesIO()
    Image.fromarray(arr_u).save(bu, 'PNG', compress_level=6)
    rd_u = _extract_raw_deflate(bu.getvalue())
    blks_u = parse_all_deflate_blocks(rd_u)
    b_prev, b_last = blks_u[-2], blks_u[-1]
    cut = (b_prev['start_bit'] // 8) + 2000
    surv = rd_u[cut:]
    b_end = b_last['start_bit'] - cut * 8
    print('Consecutive-block table distance (ui_720x960_lvl6):', compare_consecutive_block_tables(rd_u))
    print('Final-block cross-window deps:', analyze_final_block_window_dependencies(surv, b_end // 8, b_end % 8))

    t0 = time.perf_counter()
    pos_r = eng.solve(surv, b_end, b_prev['lit_lens'], b_prev['dist_lens'], require_eob_match=True)
    af, bf, cf, k1l, _ = eng.replay_and_inflate_with_final(surv, b_end, pos_r['best_start_bit'], b_prev['lit_lens'], b_prev['dist_lens'])
    gp = verify_replayed_png_filters(af, bf, cf, 720 * 3 + 1, k1l)
    r_px = pg.render(af, bf, cf, 720, 3, len(af) // (720 * 3 + 1))
    vm = r_px[0][:, :, 3] == 255
    exact_ok = bool(np.array_equal(r_px[0][:, :, :3][vm], arr_u[-r_px[0].shape[0]:][vm]))
    print(f"[POSITIVE true K-1] cov={pos_r['coverage_pct']}%, filter_gate={gp['passed']} (inv={gp['invalid_filters']}), exact_px={int(vm.sum())}, bit_exact={exact_ok}, dt={time.perf_counter()-t0:.3f}s")

    bp = io.BytesIO()
    Image.fromarray(synthetic_photo(720, 960, seed=802)).save(bp, 'PNG', compress_level=6)
    neg_blk = parse_all_deflate_blocks(_extract_raw_deflate(bp.getvalue()))[-2]
    nr = eng.solve(surv, b_end, neg_blk['lit_lens'], neg_blk['dist_lens'], require_eob_match=False)
    an, bn, cn, k1n, _ = eng.replay_and_inflate_with_final(surv, b_end, nr['best_start_bit'], neg_blk['lit_lens'], neg_blk['dist_lens'])
    gn = verify_replayed_png_filters(an, bn, cn, 720 * 3 + 1, k1n)
    print(f"[NEGATIVE other PNG table] syntax_cov={nr['coverage_pct']}%, filter_gate={gn['passed']} (inv={gn['invalid_filters']}/{gn['k1_known_filters']})")

    if eoi_so:
        from experimental.phase3.exact_eoi_dp import ExactEOI

        eoi = ExactEOI(eoi_so)
        print('\n' + '=' * 96)
        print('REC #1 (JPEG): Blind Optimized-DHT Reachability + Boundary-Minima & Margin Gate')
        print('=' * 96)
        bank, positives = [], []
        for sid in range(4):
            arr = _generate_diverse_scene(1280, 960, seed=1100 + sid)
            for q in (72, 82, 90):
                b = io.BytesIO()
                Image.fromarray(arr).save(b, 'JPEG', quality=q, subsampling=2, optimize=True)
                raw = b.getvalue()
                bank.append((f'bank_s{sid}_q{q}', load_jpeg_profile(raw)))
                if q == 82:
                    sos = raw.index(b'\xff\xda')
                    sl = int.from_bytes(raw[sos + 2:sos + 4], 'big')
                    positives.append((f'POS_s{sid}', raw[sos + 2 + sl:-2].replace(b'\xff\x00', b'\xff')[-35000:]))
        rng = np.random.default_rng(2026)
        heldout, prog_n, rnd_n = [], [], []
        for sid in range(4):
            arr = _generate_diverse_scene(1280, 960, seed=1200 + sid)
            b = io.BytesIO()
            Image.fromarray(arr).save(b, 'JPEG', quality=82, subsampling=2, optimize=True)
            raw = b.getvalue()
            sos = raw.index(b'\xff\xda')
            sl = int.from_bytes(raw[sos + 2:sos + 4], 'big')
            heldout.append((f'NEG_OPT_{sid}', raw[sos + 2 + sl:-2].replace(b'\xff\x00', b'\xff')[-35000:]))
            bp2 = io.BytesIO()
            Image.fromarray(arr).save(bp2, 'JPEG', quality=82, subsampling=2, progressive=True, optimize=True)
            refs = [s for s in parse_surviving_scans(bp2.getvalue()) if len(s['comps']) == 1 and s['ah'] > 0 and s['al'] == 0]
            prog_n.append((f'NEG_PROG_{sid}', refs[-1]['scan_bytes'].replace(b'\xff\x00', b'\xff')[-35000:]))
            rnd_n.append((f'NEG_RND_{sid}', rng.integers(0, 256, 35000, dtype=np.uint8).tobytes()))
        for grp, items in [('POSITIVE_MATCHED_OPT', positives), ('NEG_HELDOUT_OPT', heldout), ('NEG_PROG_REFINE', prog_n), ('NEG_RANDOM_NOISE', rnd_n)]:
            acc = sum(1 for _, sc in items if select_best_model_with_margin([(m, evaluate_dht_hypothesis_strict(sc, eoi, p)) for m, p in bank])[0] is not None)
            print(f'  {grp:<22}: accepted={acc}/{len(items)}')

    print('\n' + '=' * 96)
    print('REC #2 (JPEG): Matched-Cohort 5-Class Bitstream Identifiability (16 images x 3 qualities, LOGO-CV)')
    print('=' * 96)
    rid = run_matched_cohort_identifiability(n_images=16, qualities=(72, 82, 90), tail_bytes=32768)
    print(f"  n_samples={rid['n_samples']}, 5-class overall_acc={rid['overall_acc']}")
    print(f"  BINARY BASELINE_OPT vs PROG_AH1_REFINE: acc={rid['opt_vs_refine_binary_acc']}, ROC-AUC={rid['opt_vs_refine_roc_auc']}")
    for cname, row in zip(rid['classes'], rid['confusion_matrix']):
        print(f'    {cname:<18}: {row}')


if __name__ == '__main__':
    main()
