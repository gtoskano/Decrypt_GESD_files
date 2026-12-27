"""Phase 4 Comprehensive Boundary, Regression, and Negative Test Suite (Synthetic Only).

Validates every critical bugfix and boundary requirement from GitHub Issue #1:
- CanonicalDHT exact BITS+HUFFVAL round-trip with arbitrary same-length symbol permutations,
  all-ones code reservation, duplicate/invalid symbol rejection, and Kraft validation.
- Exact coefficient-equivalence gating replacing `consistent_top_models`: reproduces two
  divergent models with identical width and >=95% coverage and verifies strict ABSTENTION.
- Separation of short-coverage diagnostics (`DIAGNOSTICO_CORTO`) from accepted fidelity.
- Calibrated OOD classifier: Temperature Scaling calibration, byte-stuffed noise class,
  UNKNOWN_OOD abstention, empty/short (<512 B) and structured multi-marker guards.
- RFC 1951 strict tree validation: legal empty/single-symbol distance trees vs illegal
  multi-symbol incomplete trees, oversubscribed trees, and reserved symbols 286/287/30/31.
- Preceding-block scanner (`scan_preceding_blocks_v4`): BTYPE=0 (fixed single-compressor
  stored fixture!), BTYPE=1, BTYPE=2 multi-block chaining to anchor, and casual vs
  CRC-verified IDAT chunk distinction.
- C++ vs Pure-Python Reverse DEFLATE exact parity + `int64_t` reach_bytes + explicit budgets.
- Hardened PNG verification gate: rejects artificial all-zero rows trap, non-vacuously
  exercises wrong-table replay & rejects it, rejects truncated/lost-dictionary/ambiguous cases.
"""
import io
import os
import struct
import unittest
import zlib
import numpy as np
from PIL import Image

import png_recovery as pr
from jpeg_recovery import header as std_header
from experimental.phase3.jpeg_phase3_research import _generate_diverse_scene
from experimental.phase3.deflate_reverse import parse_all_deflate_blocks
from experimental.phase4.jpeg_dht_exact import (
    CanonicalDHT,
    encode_jpeg_with_encoder,
    extract_scan_and_gt,
    make_stuffed_random_noise,
    parse_dht_segment_bytes,
    parse_exact_jpeg_profile,
    select_verified_hypothesis,
    verify_decoded_equivalence,
)
from experimental.phase4.jpeg_classifier_calibrated import (
    CalibratedSuffixClassifier,
    evaluate_calibrated_classifier_unseen_encoder,
)
from experimental.phase4.deflate_phase4 import (
    ReverseDeflateEngineV4,
    _extract_raw_deflate_from_png,
    build_rfc1951_tables_strict,
    parse_deflate_block_header_strict,
    scan_preceding_blocks_v4,
    verify_replayed_png_hardened,
)


class JpegPhase4Tests(unittest.TestCase):
    def test_canonical_dht_roundtrip_same_length_permutations_and_validation(self):
        # Arbitrary legal canonical DC table with PERMUTED symbols inside length=3 (e.g. [5, 2, 4, 1, 3])
        bits = (0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0)
        huffval = (0, 5, 2, 4, 1, 3, 6, 7, 8, 9, 10, 11)
        dht = CanonicalDHT(table_id=0, bits=bits, huffval=huffval)
        ok, msg = dht.validate()
        self.assertTrue(ok, msg)

        # Round-trip through 0xFFC4 DHT segment MUST preserve exact non-sorted HUFFVAL order!
        seg = dht.to_dht_segment()
        parsed = parse_dht_segment_bytes(seg)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].bits, bits)
        self.assertEqual(parsed[0].huffval, huffval)

        # Lookup and encoder map must match exact permuted assignments and keep all-ones reserved (0)
        lk = dht.build_lookup()
        enc = dht.build_encoder_map()
        self.assertEqual(enc[5][1], 3)
        self.assertEqual(enc[2][1], 3)
        self.assertLess(enc[5][0], enc[2][0])  # 5 precedes 2 in HUFFVAL despite 5 > 2!
        self.assertEqual(lk[0xFFFF], 0)  # All-ones code MUST remain reserved / invalid!

        # Illegal trees MUST be rejected:
        # 1) All-ones code used (2 symbols of length 1 -> codes 0 and 1!)
        bad_all1 = CanonicalDHT(0, (2,) + (0,) * 15, (0, 1))
        self.assertFalse(bad_all1.validate()[0])
        # 2) Oversubscribed Kraft tree
        bad_kraft = CanonicalDHT(0, (3,) + (0,) * 15, (0, 1, 2))
        self.assertFalse(bad_kraft.validate()[0])
        # 3) Duplicate symbol
        bad_dup = CanonicalDHT(0, (0, 2) + (0,) * 14, (0, 0))
        self.assertFalse(bad_dup.validate()[0])
        # 4) Invalid DC symbol > 11
        bad_sym = CanonicalDHT(0, (0, 2) + (0,) * 14, (0, 12))
        self.assertFalse(bad_sym.validate()[0])
        # 5) Invalid AC symbol (low nibble 12)
        bad_ac = CanonicalDHT(16, (0, 2) + (0,) * 14, (0x00, 0x1C))
        self.assertFalse(bad_ac.validate()[0])

    def test_divergent_models_same_width_high_coverage_must_abstain(self):
        # Directly reproduces Chatty's Issue #1 bug: two distinct models with IDENTICAL width=80
        # and BOTH cov >= 0.99, but divergent decoded coefficients -> MUST ABSTAIN (never merge)!
        starts = [i * 120 for i in range(100)]
        blks_a = np.zeros((100, 6, 64), dtype=np.int16)
        blks_b = blks_a.copy()
        blks_b[10, 0, 1] = 7  # single coefficient divergence!
        hyp_a = dict(profile_id='model_A', accepted=True, category='HIPOTESIS_ESTRUCTURAL', cov=0.995, w=80, ratio=0.22, layout=(0, 0, 0, 0, 1, 2), starts=starts, blocks=blks_a)
        hyp_b = dict(profile_id='model_B', accepted=True, category='HIPOTESIS_ESTRUCTURAL', cov=0.992, w=80, ratio=0.23, layout=(0, 0, 0, 0, 1, 2), starts=starts, blocks=blks_b)

        eq, reason = verify_decoded_equivalence(hyp_a, hyp_b)
        self.assertFalse(eq)
        self.assertIn('divergent_coefficients', reason)
        win, status, _ = select_verified_hypothesis([hyp_a, hyp_b])
        self.assertIsNone(win)
        self.assertIn('abstencion_modelos_divergentes', status)

        # Conversely, when coefficients ARE 100% identical, verified equivalence merge succeeds!
        hyp_c = dict(hyp_b, profile_id='model_C', blocks=blks_a.copy())
        win_ok, status_ok, _ = select_verified_hypothesis([hyp_a, hyp_c])
        self.assertIsNotNone(win_ok)
        self.assertEqual(status_ok, 'modelos_equivalentes_verificados')

        # Also verify ALL models (including #3!) are checked, not just top-2:
        hyp_div3 = dict(hyp_b, profile_id='model_D_third', cov=0.991, ratio=0.24)
        win_3, status_3, _ = select_verified_hypothesis([hyp_a, hyp_c, hyp_div3])
        self.assertIsNone(win_3)
        self.assertIn('model_D_third', status_3)

    def test_calibrated_classifier_ood_and_edge_guards(self):
        res = evaluate_calibrated_classifier_unseen_encoder(seed=404)
        self.assertTrue(res['ood_edge_guards_all_abstained'], res['ood_edge_details'])
        self.assertGreater(res['temperature'], 0.0)
        self.assertLessEqual(res['cal_ece_after'], res['cal_ece_before'] + 0.05)
        # Byte-stuffed random noise must NOT be confused with BASELINE_OPT (row 4, col 1 == 0)
        cm = res['confusion_matrix']
        self.assertEqual(cm[4][1], 0)
        # Raw random noise must have 0 confusion with JPEG classes
        self.assertEqual(sum(cm[5][:4]), 0)


class PngPhase4Tests(unittest.TestCase):
    def setUp(self):
        self.eng = ReverseDeflateEngineV4(os.getenv('OLIMPO_DEFLATE_V4_LIB'))

    def test_rfc1951_strict_tree_validation_legal_and_illegal_cases(self):
        # 1. Legal empty distance tree (literal-only block)
        dt, _, err = build_rfc1951_tables_strict([0] * 30, 15, 5, kind='dist')
        self.assertIsNotNone(dt)
        self.assertEqual(err, 'ok_empty_dist')
        # 2. Legal single-symbol length-1 distance tree
        dt1, _, err1 = build_rfc1951_tables_strict([1] + [0] * 29, 15, 5, kind='dist')
        self.assertIsNotNone(dt1)
        self.assertEqual(err1, 'ok')
        # 3. Illegal multi-symbol incomplete distance tree (two length-2 symbols -> kraft = 0.5)
        dt_bad, _, err_bad = build_rfc1951_tables_strict([2, 2] + [0] * 28, 15, 5, kind='dist')
        self.assertIsNone(dt_bad)
        self.assertEqual(err_bad, 'illegal_incomplete_tree')
        # 4. Illegal oversubscribed litlen tree
        ll_over = [0] * 286
        ll_over[0] = ll_over[1] = ll_over[256] = 1
        lt_o, _, err_o = build_rfc1951_tables_strict(ll_over, 15, 9, kind='litlen')
        self.assertIsNone(lt_o)
        self.assertEqual(err_o, 'oversubscribed')
        # 5. Illegal reserved symbol 286 in litlen & 30 in dist
        ll_res = [0] * 288
        ll_res[256] = 1
        ll_res[286] = 1
        self.assertIsNone(build_rfc1951_tables_strict(ll_res, 15, 9, kind='litlen')[0])
        dd_res = [0] * 32
        dd_res[30] = 1
        self.assertIsNone(build_rfc1951_tables_strict(dd_res, 15, 5, kind='dist')[0])
        # 6. Truncated header cleanly returns None
        self.assertIsNone(parse_deflate_block_header_strict(b'\x04', 0))

    def test_preceding_block_scanner_btype0_single_compressor_btype1_btype2_and_idat(self):
        # Fixed single-compressor BTYPE=0 stored block at non-byte-aligned bit=3 + BFINAL=1 compressed block
        payload_lit = b'OLIMPO_STORED_BLOCK_TEST_' * 6
        ln = len(payload_lit)
        stored = bytes([0b00000101]) + ln.to_bytes(2, 'little') + (ln ^ 0xFFFF).to_bytes(2, 'little') + payload_lit
        comp = zlib.compressobj(6, zlib.DEFLATED, -15)
        final_blk = comp.compress(b'FINAL_BLOCK_DATA_' * 20) + comp.flush()
        stream = stored + final_blk
        sc = scan_preceding_blocks_v4(stream, len(stored), 0)
        self.assertGreaterEqual(sc['chains_reaching_anchor'], 1)
        self.assertEqual(sc['best_chain_to_anchor'][0]['btype'], 0)
        self.assertEqual(sc['best_chain_to_anchor'][0]['start_bit'], 3)

        # Multi-block BTYPE=2 chain reaching anchor on a real PNG
        arr = _generate_diverse_scene(480, 640, seed=4201)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'PNG', compress_level=6)
        rd = _extract_raw_deflate_from_png(buf.getvalue())
        blks = parse_all_deflate_blocks(rd)
        self.assertGreaterEqual(len(blks), 3)
        cut = blks[-3]['start_bit'] // 8
        sc2 = scan_preceding_blocks_v4(rd[cut:], (blks[-1]['start_bit'] - cut * 8) // 8, (blks[-1]['start_bit'] - cut * 8) % 8)
        self.assertGreaterEqual(sc2['chains_reaching_anchor'], 1)

        # Casual b'IDAT' vs CRC-verified IDAT chunk distinction
        valid_chunk = pr.chunk(b'IDAT', b'12345678')
        fake_prefix = b'\x00\x00\x00\x08IDATcorrupt!XXXX' + valid_chunk + b'\x00' * 16
        sc_id = scan_preceding_blocks_v4(fake_prefix + final_blk, len(fake_prefix), 0)
        self.assertEqual(len(sc_id['casual_idat_offsets']), 1)
        self.assertEqual(len(sc_id['verified_idat_chunks']), 1)

    def test_reverse_deflate_cpp_python_parity_and_budgets(self):
        arr = _generate_diverse_scene(480, 640, seed=4201)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'PNG', compress_level=6)
        rd = _extract_raw_deflate_from_png(buf.getvalue())
        blks = parse_all_deflate_blocks(rd)
        self.assertGreaterEqual(len(blks), 3)
        b_prev, b_last = blks[-2], blks[-1]
        # Small 600-byte slice for fast exact C++ vs Python parity check
        cut = max(b_prev['start_bit'] // 8, (b_last['start_bit'] // 8) - 600)
        surv = rd[cut:]
        b_end = b_last['start_bit'] - cut * 8

        r_py = self.eng.solve(surv, b_end, b_prev['lit_lens'], b_prev['dist_lens'], force_python=True)
        self.assertTrue(r_py['eob_matched'])
        self.assertGreater(r_py['max_tokens'], 50)
        if self.eng.lib is not None:
            r_cpp = self.eng.solve(surv, b_end, b_prev['lit_lens'], b_prev['dist_lens'], force_python=False)
            self.assertEqual(r_cpp['max_tokens'], r_py['max_tokens'])
            self.assertEqual(r_cpp['max_uncomp_bytes'], r_py['max_uncomp_bytes'])
            self.assertEqual(r_cpp['best_start_bit'], r_py['best_start_bit'])

        # Explicit token budget must cleanly cap reach_tok and reject over-budget replay!
        r_cap = self.eng.solve(surv, b_end, b_prev['lit_lens'], b_prev['dist_lens'], max_tokens=20)
        self.assertLessEqual(r_cap['max_tokens'], 20)
        with self.assertRaises(ValueError):
            self.eng.replay_with_exact_provenance(surv, b_end, r_py['best_start_bit'], b_prev['lit_lens'], b_prev['dist_lens'], max_tokens=10)

        # Cross-window LZ77 provenance unlock: craft a multi-block PNG whose final block directly
        # references rows from Block K-1, and confirm replay unlocks >0 independent bytes in Block K!
        rng_cw = np.random.default_rng(4242)
        arr_cw = rng_cw.integers(0, 256, (800, 640, 3), dtype=np.uint8)
        arr_cw[580:690] = (np.linspace(20, 230, 110)[:, None, None] + rng_cw.integers(-6, 7, (110, 640, 3))).clip(0, 255).astype(np.uint8)
        arr_cw[690:800] = arr_cw[580:690]
        bcw = io.BytesIO()
        Image.fromarray(arr_cw).save(bcw, 'PNG', compress_level=6)
        rd_cw = _extract_raw_deflate_from_png(bcw.getvalue())
        blks_cw = parse_all_deflate_blocks(rd_cw)
        cut_cw = (blks_cw[-2]['start_bit'] // 8) + 1000
        surv_cw = rd_cw[cut_cw:]
        b_end_cw = blks_cw[-1]['start_bit'] - cut_cw * 8
        r_cw = self.eng.solve(surv_cw, b_end_cw, blks_cw[-2]['lit_lens'], blks_cw[-2]['dist_lens'])
        rep_cw = self.eng.replay_with_exact_provenance(surv_cw, b_end_cw, r_cw['best_start_bit'], blks_cw[-2]['lit_lens'], blks_cw[-2]['dist_lens'])
        self.assertGreater(rep_cw['provenance']['delta_independent_bytes_in_k'], 0)
        ver_cw = verify_replayed_png_hardened(rep_cw['a_full'], rep_cw['b_full'], rep_cw['c_full'], rep_cw['k1_len'], candidate_geometries=[(640, 3)])
        self.assertTrue(ver_cw['passed'])
        self.assertGreater(ver_cw['delta_verifiable_pixels'], ver_cw['k1_verifiable_pixels'])

    def test_hardened_png_gate_traps_non_vacuous(self):
        # Trap 1: Artificial all-zero rows (Chatty's reproduced bypass!) MUST be rejected!
        zero_stream = bytes(720 * 3 + 1) * 20
        v_zero = verify_replayed_png_hardened(zero_stream, zero_stream, zero_stream, k1_len=(720 * 3 + 1) * 10, candidate_geometries=[(720, 3)])
        self.assertFalse(v_zero['passed'])
        self.assertIn('degenerate', v_zero['reason'])

        # Trap 2: Non-vacuous wrong-table replay test (GUARANTEES replay executes & is rejected!)
        arr_a = _generate_diverse_scene(720, 960, seed=803)
        ba = io.BytesIO()
        Image.fromarray(arr_a).save(ba, 'PNG', compress_level=6)
        rda = _extract_raw_deflate_from_png(ba.getvalue())
        ba_blks = parse_all_deflate_blocks(rda)
        cut = (ba_blks[-2]['start_bit'] // 8) + 2000
        surv = rda[cut:]
        b_end = ba_blks[-1]['start_bit'] - cut * 8
        # Build a guaranteed complete wrong table by swapping the two SHORTEST (most frequent!)
        # literal symbols of different lengths so Block K-1 is genuinely corrupted while staying complete!
        wrong_lit = list(ba_blks[-2]['lit_lens'])
        active_lits = sorted([(wrong_lit[i], i) for i in range(256) if wrong_lit[i] > 0])
        l1, s1 = active_lits[0]
        l2, s2 = next((L, s) for L, s in active_lits if L > l1)
        wrong_lit[s1], wrong_lit[s2] = l2, l1
        nr = self.eng.solve(surv, b_end, wrong_lit, ba_blks[-2]['dist_lens'], require_eob_match=True)
        # Non-vacuous assertion: wrong complete table MUST produce >100 tokens so replay IS genuinely exercised!
        self.assertGreater(nr['max_tokens'], 100)
        rep_bad = self.eng.replay_with_exact_provenance(surv, b_end, nr['best_start_bit'], wrong_lit, ba_blks[-2]['dist_lens'])
        ver_bad = verify_replayed_png_hardened(rep_bad['a_full'], rep_bad['b_full'], rep_bad['c_full'], rep_bad['k1_len'], candidate_geometries=[(720, 3)])
        self.assertFalse(ver_bad['passed'])

        # Trap 3: Truncated block / lost dictionary cleanly rejected
        v_short = verify_replayed_png_hardened(b'\x00' * 100, b'\x00' * 100, b'\x00' * 100, k1_len=50)
        self.assertFalse(v_short['passed'])
        # Lost dictionary (a != b everywhere -> 0 known bytes -> rejected)
        v_lost = verify_replayed_png_hardened(bytes(range(256)) * 20, bytes((i + 1) & 255 for i in range(256)) * 20, bytes((i + 2) & 255 for i in range(256)) * 20, k1_len=2000, candidate_geometries=[(100, 3)])
        self.assertFalse(v_lost['passed'])

    def test_short_coverage_diagnostic_and_rgb_rgba_stride_collision_abstention(self):
        # 1) Short-coverage JPEG candidate (<95% cov) MUST NOT be promoted to accepted recovery,
        #    and MUST be preserved explicitly as DIAGNOSTICO_CORTO!
        hyp_short = dict(profile_id='short_cand', accepted=False, category='DIAGNOSTICO_CORTO', cov=0.62, w=80, ratio=0.25, layout=(0, 0, 0, 0, 1, 2))
        win, status, short_d = select_verified_hypothesis([hyp_short])
        self.assertIsNone(win)
        self.assertEqual(status, 'abstencion_sin_modelo_aceptado')
        self.assertEqual(len(short_d), 1)
        self.assertEqual(short_d[0]['profile_id'], 'short_cand')

        # 2) RGB vs RGBA equal-stride collision (stride = 720*3 + 1 == 540*4 + 1 == 2161):
        #    Craft an unfiltered (filter=0) bright opaque stream where every 4th byte is 255
        #    (opaque alpha=255 for 540x4) and RGB values smoothly vary in [236..255], so BOTH
        #    720x3 and 540x4 achieve opaque=1.0 and nearly identical smoothness -> MUST ABSTAIN!
        stride = 720 * 3 + 1  # == 540 * 4 + 1 == 2161
        rows = []
        for r in range(16):
            row_payload = bytes(
                (255 if (c % 4 == 3) else 236 + ((r * 3 + (c // 12)) % 20))
                for c in range(stride - 1)
            )
            rows.append(b'\x00' + row_payload)
        raw_eq = b''.join(rows)
        v_amb = verify_replayed_png_hardened(raw_eq, raw_eq, raw_eq, k1_len=stride * 10, candidate_geometries=[(720, 3), (540, 4)])
        self.assertFalse(v_amb['passed'])
        self.assertTrue(v_amb['ambiguous_geometry'])
        self.assertEqual(v_amb['verifiable_pixels'], 0)
        self.assertIn('ambiguous_geometry', v_amb['reason'])


if __name__ == '__main__':
    unittest.main()
