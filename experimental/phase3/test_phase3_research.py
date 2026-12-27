"""Phase 3 experimental unit tests covering PNG Reverse DEFLATE and JPEG DHT/Identifiability.

Run pure-Python or with compiled C++ libraries:
    c++ -O3 -shared -fPIC experimental/phase3/exact_eoi_dp.cpp -o /tmp/exact_eoi_dp.so
    c++ -O3 -shared -fPIC experimental/phase3/deflate_reverse_dp.cpp -o /tmp/deflate_reverse_dp.so
    OLIMPO_EOI_LIB=/tmp/exact_eoi_dp.so OLIMPO_DEFLATE_LIB=/tmp/deflate_reverse_dp.so \
        python3 -m unittest experimental.phase3.test_phase3_research -v
"""
import io
import os
import unittest
import zlib
import numpy as np
from PIL import Image

import png_general as pg
from jpeg_profiles import profile as load_jpeg_profile
from jpeg_progressive import parse_surviving_scans

from experimental.phase3.deflate_reverse import (
    ReverseDeflateEngine,
    analyze_final_block_window_dependencies,
    compare_consecutive_block_tables,
    fixed_rfc1951_lengths,
    parse_all_deflate_blocks,
    scan_preceding_blocks_anchored,
    verify_replayed_png_filters,
)
from experimental.phase3.jpeg_phase3_research import (
    _generate_diverse_scene,
    evaluate_dht_hypothesis_strict,
    run_matched_cohort_identifiability,
    select_best_model_with_margin,
)


def _extract_raw_deflate(raw_png):
    pos, idat = 8, bytearray()
    while pos + 8 <= len(raw_png):
        ln = int.from_bytes(raw_png[pos:pos + 4], 'big')
        tp = raw_png[pos + 4:pos + 8]
        if tp == b'IDAT':
            idat.extend(raw_png[pos + 8:pos + 8 + ln])
        pos += 12 + ln
    return bytes(idat)[2:-4]


class ReverseDeflatePhase3Tests(unittest.TestCase):
    def setUp(self):
        self.eng = ReverseDeflateEngine(os.getenv('OLIMPO_DEFLATE_LIB'))

    def test_positive_control_and_negative_filter_gate_rejection(self):
        arr = _generate_diverse_scene(720, 960, seed=803)
        b = io.BytesIO()
        Image.fromarray(arr).save(b, 'PNG', compress_level=6)
        raw_def = _extract_raw_deflate(b.getvalue())
        blks = parse_all_deflate_blocks(raw_def)
        b_prev, b_last = blks[-2], blks[-1]
        cut = (b_prev['start_bit'] // 8) + 2000
        surv = raw_def[cut:]
        b_end = b_last['start_bit'] - cut * 8

        # Positive control: true Block K-1 table reaches ~100% coverage & 100% bit-exact pixels
        pos = self.eng.solve(surv, b_end, b_prev['lit_lens'], b_prev['dist_lens'], require_eob_match=True)
        self.assertTrue(pos['eob_matched'])
        self.assertGreater(pos['coverage_pct'], 98.0)
        af, bf, cf, k1l, _ = self.eng.replay_and_inflate_with_final(
            surv, b_end, pos['best_start_bit'], b_prev['lit_lens'], b_prev['dist_lens']
        )
        gate_pos = verify_replayed_png_filters(af, bf, cf, 720 * 3 + 1, k1l)
        self.assertTrue(gate_pos['passed'])
        self.assertEqual(gate_pos['invalid_filters'], 0)
        r_img = pg.render(af, bf, cf, 720, 3, len(af) // (720 * 3 + 1))
        self.assertIsNotNone(r_img)
        gt = arr[-r_img[0].shape[0]:]
        vm = r_img[0][:, :, 3] == 255
        self.assertTrue(np.array_equal(r_img[0][:, :, :3][vm], gt[vm]))

        # Negative control 1: Fixed Huffman must be rejected
        neg_fix = self.eng.solve(surv, b_end, *fixed_rfc1951_lengths(), require_eob_match=True)
        self.assertEqual(neg_fix['max_tokens'], 0)

        # Negative control 2a: Independent photo dynamic table must not pass (either 0 tokens or fails gate)
        bp = io.BytesIO()
        Image.fromarray(_generate_diverse_scene(720, 960, seed=801)).save(bp, 'PNG', compress_level=6)
        neg_blk = parse_all_deflate_blocks(_extract_raw_deflate(bp.getvalue()))[-2]
        neg_r = self.eng.solve(surv, b_end, neg_blk['lit_lens'], neg_blk['dist_lens'], require_eob_match=False)
        if neg_r['max_tokens'] > 0:
            an, bn, cn, k1n, _ = self.eng.replay_and_inflate_with_final(
                surv, b_end, neg_r['best_start_bit'], neg_blk['lit_lens'], neg_blk['dist_lens']
            )
            self.assertFalse(verify_replayed_png_filters(an, bn, cn, 720 * 3 + 1, k1n)['passed'])

        # Negative control 2b (guaranteed non-vacuous!): rotate literal bit-lengths 0..255 by 128
        # so the Kraft sum and EOB code stay 100% valid (max_tokens > 100 guaranteed!), while
        # short codes shift to 105..152 so filter bytes decode >4 and PNG filter gate MUST reject!
        bad_lit = list(b_prev['lit_lens'][128:256]) + list(b_prev['lit_lens'][:128]) + list(b_prev['lit_lens'][256:])
        neg_nv = self.eng.solve(surv, b_end, bad_lit, b_prev['dist_lens'], require_eob_match=True)
        self.assertGreater(neg_nv['max_tokens'], 100)
        an, bn, cn, k1n, _ = self.eng.replay_and_inflate_with_final(
            surv, b_end, neg_nv['best_start_bit'], bad_lit, b_prev['dist_lens']
        )
        gate_neg = verify_replayed_png_filters(an, bn, cn, 720 * 3 + 1, k1n)
        self.assertFalse(gate_neg['passed'])
        self.assertGreater(gate_neg['invalid_filters'], 0)

    def test_non_byte_aligned_stored_block_detection_and_window_deps(self):
        # Craft a valid stream containing a BTYPE=0 stored block starting at bit=3 (non-byte-aligned!)
        # followed by a BFINAL=1 compressed block from a single compressor instance.
        payload_lit = b'ABCDEFGHIJKLMNOP' * 10
        ln = len(payload_lit)
        # Byte 0: low 3 bits = garbage from prior block (0b101), bits 3..5 = BFINAL=0,BTYPE=00 (0b000), bits 6..7 = 0
        stored = bytes([0b00000101]) + ln.to_bytes(2, 'little') + (ln ^ 0xFFFF).to_bytes(2, 'little') + payload_lit
        comp = zlib.compressobj(6, zlib.DEFLATED, -15)
        final_blk = comp.compress(b'Z' * 128) + comp.flush()
        stream = stored + final_blk
        diag = scan_preceding_blocks_anchored(stream, len(stored), 0)
        self.assertTrue(any(h['start_bit'] == 3 and h['length'] == ln for h in diag['stored_blocks_ending_at_anchor']))

        arr = _generate_diverse_scene(480, 520, seed=811)
        b = io.BytesIO()
        Image.fromarray(arr).save(b, 'PNG', compress_level=6)
        rd = _extract_raw_deflate(b.getvalue())
        blks = parse_all_deflate_blocks(rd)
        wdep = analyze_final_block_window_dependencies(rd, blks[-1]['start_bit'] // 8, blks[-1]['start_bit'] % 8)
        self.assertIsNotNone(wdep)
        self.assertGreater(wdep['uncomp_bytes'], 1000)
        cmp_t = compare_consecutive_block_tables(rd)
        self.assertIsNotNone(cmp_t)


class JpegPhase3Tests(unittest.TestCase):
    def test_matched_cohort_identifiability_opt_vs_refine(self):
        res = run_matched_cohort_identifiability(n_images=8, qualities=(75, 85), tail_bytes=24576)
        # Baseline optimize=True vs Progressive Ah=1->0 refinement must be cleanly separable!
        self.assertGreaterEqual(res['opt_vs_refine_roc_auc'], 0.95)
        self.assertGreaterEqual(res['opt_vs_refine_binary_acc'], 0.85)
        # Random noise must have 100% recall (last row of confusion matrix)
        rnd_row = res['confusion_matrix'][-1]
        self.assertEqual(rnd_row[-1], sum(rnd_row))

    @unittest.skipUnless(os.getenv('OLIMPO_EOI_LIB'), 'Optional C++ exact_eoi_dp library not built')
    def test_blind_optimized_dht_reachability_zero_false_positives(self):
        from experimental.phase3.exact_eoi_dp import ExactEOI

        eoi = ExactEOI(os.environ['OLIMPO_EOI_LIB'])
        bank = []
        pos_sc = None
        for sid in range(3):
            arr = _generate_diverse_scene(1280, 960, seed=1400 + sid)
            b = io.BytesIO()
            Image.fromarray(arr).save(b, 'JPEG', quality=82, subsampling=2, optimize=True)
            raw = b.getvalue()
            bank.append((f'opt_{sid}', load_jpeg_profile(raw)))
            if sid == 0:
                sos = raw.index(b'\xff\xda')
                sl = int.from_bytes(raw[sos + 2:sos + 4], 'big')
                pos_sc = raw[sos + 2 + sl:-2].replace(b'\xff\x00', b'\xff')[-35000:]

        # Positive matched optimized DHT -> accepted with exact width 80
        win, status = select_best_model_with_margin([(mid, evaluate_dht_hypothesis_strict(pos_sc, eoi, prf)) for mid, prf in bank])
        self.assertIsNotNone(win, status)
        self.assertEqual(win[0], 'opt_0')
        self.assertEqual(win[1]['w'], 80)

        # Held-out optimize=True negative -> 0 false positives
        arr_h = _generate_diverse_scene(1280, 960, seed=1499)
        bh = io.BytesIO()
        Image.fromarray(arr_h).save(bh, 'JPEG', quality=82, subsampling=2, optimize=True)
        rh = bh.getvalue()
        sosh = rh.index(b'\xff\xda')
        slh = int.from_bytes(rh[sosh + 2:sosh + 4], 'big')
        neg_opt = rh[sosh + 2 + slh:-2].replace(b'\xff\x00', b'\xff')[-35000:]
        win_n, _ = select_best_model_with_margin([(mid, evaluate_dht_hypothesis_strict(neg_opt, eoi, prf)) for mid, prf in bank])
        self.assertIsNone(win_n)

        # Progressive refinement negative -> 0 false positives
        bp = io.BytesIO()
        Image.fromarray(arr_h).save(bp, 'JPEG', quality=82, subsampling=2, progressive=True, optimize=True)
        refs = [s for s in parse_surviving_scans(bp.getvalue()) if len(s['comps']) == 1 and s['ah'] > 0 and s['al'] == 0]
        neg_prog = refs[-1]['scan_bytes'].replace(b'\xff\x00', b'\xff')[-35000:]
        win_p, _ = select_best_model_with_margin([(mid, evaluate_dht_hypothesis_strict(neg_prog, eoi, prf)) for mid, prf in bank])
        self.assertIsNone(win_p)

        # Random noise negative -> 0 false positives
        rnd = np.random.default_rng(1488).integers(0, 256, 35000, dtype=np.uint8).tobytes()
        win_r, _ = select_best_model_with_margin([(mid, evaluate_dht_hypothesis_strict(rnd, eoi, prf)) for mid, prf in bank])
        self.assertIsNone(win_r)


if __name__ == '__main__':
    unittest.main()
