"""Unit and negative-validation tests for Phase 2 JPEG & PNG research algorithms.

Validates:
1. Experimental JPEG Phase 2 algorithms (isolated in `experimental/jpeg_phase2.py`):
   - Backward EOI-DP synchronization over mid-suffix corruption (>512 B past KNOWN_PREFIX)
   - Headerless progressive Ah=0 AC-only Backward EOI-DP (zero 0xFFDA headers)
   - Non-interleaved single-component baseline scan (Ss=0, Se=63)
   - Joint (w, alpha = q_AC/q_DC) FFT+IDCT-LSQ lifting width cap above w=512 (4800px 4:4:4)
   - SAT exact constraint-propagation identifiability (unique exact table for small k_unk)
   - Comparative multi-file bitstream cohort fingerprinting
   - Ah>0 refinement-only inline unframed bit fraction analysis
   - Zero false positives on random noise traps
2. Stable & Experimental PNG Phase 2 algorithms (`png_general.py` + `experimental/png_phase2.py`):
   - 256-bit modular domain propagation: strictly >= interval arithmetic, 0 mismatches
   - Small exact region recovery (>= 24 exact pixels) & independent single-channel exact rescue
   - Exact 2-variable Adler-32 algebraic solver (known prefix) & unknown-prefix rank=0 proof
"""
import io
import unittest
import zlib
import numpy as np
from PIL import Image

import png_general as pg
import png_recovery as pr
from jpeg_recovery import Reader, header as std_header
from jpeg_progressive import parse_surviving_scans
from test_improvements import realistic_gesd, synthetic_photo
from test_research_improvements import encode_png_custom_filters, rich_scene

from experimental.jpeg_phase2 import (
    _parse_standard_dhts,
    analyze_batch_bitstreams,
    analyze_refinement_only_identifiability,
    backward_eoi_ac_only_dp,
    backward_eoi_sync_dp,
    decode_noninterleaved_baseline_scan,
    joint_geometry_quant_inference,
    sat_dht_identifiability_probe,
)
from experimental.png_phase2 import (
    analyze_adler32_constraint,
    solve_adler32_two_unknowns,
    symbolic_bitset256_unfilter,
)


class JpegPhase2Tests(unittest.TestCase):
    def test_backward_eoi_dp_recovers_after_8kb_prefix_corruption(self):
        _, _, std_tables, _, _ = std_header(85, 2)
        arr = rich_scene(1280, 960, seed=601)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'JPEG', quality=85, subsampling=2, optimize=False)
        raw = buf.getvalue()
        sos = raw.index(b'\xff\xda')
        sl = int.from_bytes(raw[sos + 2:sos + 4], 'big')
        scan = raw[sos + 2 + sl:-2].replace(b'\xff\x00', b'\xff')
        corrupted = bytearray(scan[-48000:])
        corrupted[:8192] = np.random.default_rng(602).integers(0, 256, 8192, dtype=np.uint8).tobytes()
        dp = backward_eoi_sync_dp(bytes(corrupted), Reader(bytes(corrupted), std_tables), (0, 0, 0, 0, 1, 2))
        self.assertIsNotNone(dp)
        self.assertGreater(dp['n_mcus'], 300)
        # Must reject random noise cleanly (0 false positives)
        rnd = np.random.default_rng(603).integers(0, 256, 20000, dtype=np.uint8).tobytes()
        self.assertIsNone(backward_eoi_sync_dp(rnd, Reader(rnd, std_tables), (0, 0, 0, 0, 1, 2)))

    def test_headerless_progressive_ah0_ac_only_backward_dp(self):
        _, _, std_tables, _, _ = std_header(85, 2)
        arr = rich_scene(1600, 1200, seed=604)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'JPEG', quality=85, subsampling=2, progressive=True, optimize=False)
        scans = parse_surviving_scans(buf.getvalue())
        ac0 = [s for s in scans if len(s['comps']) == 1 and s['comps'][0][0] == 1 and s['ah'] == 0 and s['ss'] >= 1][-1]
        act = ac0['dhts'].get(16 + ac0['comps'][0][2]) or std_tables[16]
        trunc = ac0['scan_bytes'][len(ac0['scan_bytes']) // 3:]
        res = backward_eoi_ac_only_dp(trunc, act, ss=ac0['ss'], se=ac0['se'], al=ac0['al'])
        self.assertIsNotNone(res)
        self.assertGreater(res['n_blocks'], 1000)

    def test_noninterleaved_single_component_baseline_scan(self):
        _, _, std_tables, _, _ = std_header(85, 2)
        arr = rich_scene(640, 480, seed=605)[:, :, 0]
        buf = io.BytesIO()
        Image.fromarray(arr, 'L').save(buf, 'JPEG', quality=85, optimize=False)
        raw = buf.getvalue()
        sos = raw.index(b'\xff\xda')
        sl = int.from_bytes(raw[sos + 2:sos + 4], 'big')
        blks = decode_noninterleaved_baseline_scan(raw[sos + 2 + sl:-2], std_tables[0], std_tables[16])
        self.assertIsNotNone(blks)
        self.assertEqual(len(blks), (640 // 8) * (480 // 8))

    def test_joint_geometry_quant_inference_above_512_mcus(self):
        _, _, std_tables, _, _ = std_header(85, 2)
        arr = rich_scene(4800, 160, seed=606)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'JPEG', quality=80, subsampling=0, optimize=False)
        raw = buf.getvalue()
        sos = raw.index(b'\xff\xda')
        sl = int.from_bytes(raw[sos + 2:sos + 4], 'big')
        scan = raw[sos + 2 + sl:-2].replace(b'\xff\x00', b'\xff')
        blks = Reader(scan, std_tables).decode_blocks(0, (0, 1, 2), max_mcus=12000)
        jg = joint_geometry_quant_inference(blks, 1, 1, components=3, max_w=1024)
        self.assertIsNotNone(jg)
        self.assertEqual(jg['w'], 600)
        self.assertLess(jg['ratio'], 0.35)
        self.assertGreater(jg['alpha_est'], 0.1)

    def test_sat_identifiability_unique_exact_for_small_k(self):
        _, _, std_tables, _, _ = std_header(85, 2)
        std_dhts = _parse_standard_dhts()
        dc_bits, dc_vals = std_dhts[0]
        true_lens = {}
        idx = 0
        for L, cnt in enumerate(dc_bits, 1):
            for _ in range(cnt):
                true_lens[dc_vals[idx]] = L
                idx += 1
        arr = rich_scene(640, 480, seed=607)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'JPEG', quality=80, subsampling=2, optimize=False)
        raw = buf.getvalue()
        sos = raw.index(b'\xff\xda')
        sl = int.from_bytes(raw[sos + 2:sos + 4], 'big')
        scan = raw[sos + 2 + sl:-2].replace(b'\xff\x00', b'\xff')
        sr = sat_dht_identifiability_probe(scan, true_lens, std_tables, n_unknown_syms=4, max_nodes=2000)
        self.assertTrue(sr['unique_identifiable'])
        self.assertTrue(sr['exact_match_found'])

    def test_multifile_batch_fingerprinting_and_refinement_analysis(self):
        items = []
        for k in range(3):
            buf = io.BytesIO()
            Image.fromarray(rich_scene(1600, 1200, seed=610 + k)).save(buf, 'JPEG', quality=82, subsampling=2, optimize=False)
            items.append((f'std_{k}', realistic_gesd(buf.getvalue())))
        summary = analyze_batch_bitstreams(items)
        self.assertEqual(summary['n_files'], 3)
        self.assertGreater(summary['mean_ff00_per_kb'], 2.0)

        bp = io.BytesIO()
        Image.fromarray(rich_scene(1280, 960, seed=620)).save(bp, 'JPEG', quality=88, subsampling=2, progressive=True, optimize=False)
        ref = analyze_refinement_only_identifiability(bp.getvalue())
        self.assertIsNotNone(ref)
        self.assertGreater(ref['blocks_with_unknown_prior_nz_pct'], 50.0)


class PngPhase2Tests(unittest.TestCase):
    def test_bitset256_dominates_interval_arithmetic_with_zero_mismatches(self):
        arr = synthetic_photo(480, 520, seed=701)
        raw = encode_png_custom_filters(arr, 'avg')
        gesd = realistic_gesd(raw)
        s, _, _, _ = pr.extract(gesd)
        a, b, c = next(pg.candidates(s))
        w, ch = 480, 3
        step = w * ch + 1
        h = len(a) // step
        off = len(a) - h * step
        vals, known, eq_id = pg.decode_tagged(a, b, c)
        res = vals[off:].reshape(h, step)[:, 1:].reshape(h, w, ch)
        filt = vals[off:].reshape(h, step)[:, 0]
        f_kn = known[off:].reshape(h, step)[:, 0]
        f_eq = eq_id[off:].reshape(h, step)[:, 0]
        vm = known[off:].reshape(h, step)[:, 1:].reshape(h, w, ch)
        eq_g = eq_id[off:].reshape(h, step)[:, 1:].reshape(h, w, ch)
        gt = arr[-h:]

        lo, hi = pg.interval_unfilter_sound(res, filt, f_kn, vm)
        ex_i = (lo == hi)
        r2 = symbolic_bitset256_unfilter(res, filt, f_kn, vm, eq_g, f_eq=f_eq)
        ex_2 = r2['exact_mask']
        self.assertGreaterEqual(int(ex_2.sum()), int(ex_i.sum()))
        self.assertGreaterEqual(int(ex_2.all(axis=2).sum()), int(ex_i.all(axis=2).sum()))
        self.assertTrue(np.array_equal(r2['exact_val'][ex_2], gt[ex_2]))

    def test_png_small_exact_region_and_single_channel_exact_rescue(self):
        # UI scene with adaptive vertical filters yields ~26 exact full pixels (previously rejected <100)
        arr = rich_scene(480, 520, seed=302)
        raw = encode_png_custom_filters(arr, 'adaptive_vert')
        out, meta = pg.reconstruct(realistic_gesd(raw), hint=1242, channels=3)
        self.assertEqual(meta['ancho'], 480)
        self.assertGreaterEqual(meta['pixeles_validos'], 24)
        with Image.open(io.BytesIO(out), formats=['PNG']) as im:
            rec = np.asarray(im.convert('RGBA'))
        gt = arr[-rec.shape[0]:]
        vm = rec[:, :, 3] == 255
        self.assertTrue(np.array_equal(rec[:, :, :3][vm], gt[vm]))

        # Single-channel exact rescue: force R exact via Average while G & B are LZ77-tainted
        H, W = 60, 120
        img = synthetic_photo(W, H, seed=705)
        raw_bytes = bytearray()
        prev = np.zeros((W, 3), dtype=np.int16)
        for r in range(H):
            row = img[r].astype(np.int16)
            left = np.vstack([np.zeros((1, 3), np.int16), row[:-1]])
            res_r = ((row - ((left + prev) >> 1)) & 255).astype(np.uint8)
            raw_bytes.append(3)
            raw_bytes.extend(res_r.tobytes())
            prev = row
        # Simulate 3-dict output where G and B are unknown (tainted) everywhere, only R is known
        a_arr = np.frombuffer(bytes(raw_bytes), dtype=np.uint8).copy()
        b_arr = a_arr.copy()
        c_arr = a_arr.copy()
        m_a = a_arr.reshape(H, W * 3 + 1)
        m_b = b_arr.reshape(H, W * 3 + 1)
        m_c = c_arr.reshape(H, W * 3 + 1)
        # Taint G (col 1+3x+1) and B (col 1+3x+2) everywhere so full-RGB exact count == 0!
        m_b[:, 2::3] ^= 0x55
        m_b[:, 3::3] ^= 0xAA
        m_c[:, 2::3] ^= 0x33
        m_c[:, 3::3] ^= 0x77
        res_r = pg.render(a_arr.tobytes(), b_arr.tobytes(), c_arr.tobytes(), W, 3, H)
        self.assertIsNotNone(res_r)
        rgba, cnt, _sc, _op, _aa, single_ch = res_r
        self.assertEqual(single_ch, 'R')
        self.assertGreater(cnt, 150)
        vm_r = rgba[:, :, 3] == 255
        self.assertTrue(np.array_equal(rgba[:, :, 0][vm_r], img[:, :, 0][vm_r]))

    def test_adler32_algebraic_solver_and_unknown_prefix_rank(self):
        arr = rich_scene(480, 520, seed=710)
        raw = encode_png_custom_filters(arr, 'avg')
        info = analyze_adler32_constraint(realistic_gesd(raw), prefix_bytes_known=False)
        self.assertTrue(info['adler32_found'])
        self.assertEqual(info['identifiable_unknowns_max'], 0)

        # Known-prefix exact 2-unknown solve over Z_65521
        buf = bytearray(np.random.default_rng(711).integers(0, 256, 1500, dtype=np.uint8).tobytes())
        buf[500] = buf[100]
        buf[1200] = buf[800]
        target = zlib.adler32(bytes(buf)) & 0xFFFFFFFF
        eq = np.full(len(buf), -1, dtype=np.int32)
        eq[100] = eq[500] = 11
        eq[800] = eq[1200] = 22
        expected = {11: buf[100], 22: buf[800]}
        masked = bytearray(buf)
        masked[100] = masked[500] = masked[800] = masked[1200] = 0
        self.assertEqual(solve_adler32_two_unknowns(masked, eq, target), expected)


if __name__ == '__main__':
    unittest.main()
