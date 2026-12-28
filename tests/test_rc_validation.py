"""Release Candidate 0.6.1 validation tests: reference-free independent scenes,
default advanced mode, live per-file progress, mid-search cancellation, time limits,
specific failure reasons, and honest fidelity disclaimers.
"""
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

import engine
import png_recovery as pr
from advanced_recovery import (
    native_capabilities,
    reconstruct_jpeg_advanced,
    reconstruct_png_advanced,
)
from experimental.phase3.deflate_reverse import parse_all_deflate_blocks
from experimental.phase3.jpeg_phase3_research import _generate_diverse_scene
from experimental.phase4.deflate_phase4 import _extract_raw_deflate_from_png
from experimental.phase4.jpeg_dht_exact import encode_jpeg_with_encoder


def _wrap_gesd(raw_bytes):
    assert len(raw_bytes) > pr.KNOWN_PREFIX + 128
    return (
        raw_bytes[:5]
        + bytes(pr.KNOWN_PREFIX - 5)
        + raw_bytes[pr.KNOWN_PREFIX:]
        + bytes(pr.FOOTER - len(pr.MARKER))
        + pr.MARKER
    )


def _independent_textured_scene(seed):
    rng = np.random.default_rng(seed)
    base = _generate_diverse_scene(1280, 960, seed=seed).astype(np.int16)
    return np.clip(base + rng.integers(-24, 25, base.shape), 0, 255).astype(np.uint8)


class ReleaseCandidate061Tests(unittest.TestCase):
    def test_default_settings_enable_advanced_mode_and_valid_time_budget(self):
        s = engine.Settings()
        self.assertTrue(s.advanced_mode)
        self.assertTrue(s.save_experimental_candidates)
        self.assertGreaterEqual(s.max_advanced_seconds, 1.0)
        self.assertLessEqual(s.max_advanced_seconds, 600.0)
        self.assertEqual(engine.VERSION, '0.6.1-rc1')

    def test_reference_free_jpeg_independent_scenes_recovery_progress_and_abstention(self):
        if not native_capabilities()['exact_eoi_native']:
            self.skipTest('Native exact_eoi_dp library not present in environment')

        # Strictly independent scenes (seeds 7701 & 7702 never used in built-in bank seeds 2000/2001)
        # and strictly NO healthy reference photos (reference_dir='').
        arr_std = _independent_textured_scene(seed=7701)
        raw_std = encode_jpeg_with_encoder(arr_std, 'pillow_turbo', quality=95, subsampling='420', optimize=False)
        gesd_std = _wrap_gesd(raw_std)

        arr_opt = _independent_textured_scene(seed=7702)
        raw_opt = encode_jpeg_with_encoder(arr_opt, 'pillow_turbo', quality=95, subsampling='420', optimize=True)
        gesd_opt = _wrap_gesd(raw_opt)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src = tdp / 'src'
            dst = tdp / 'dst'
            src.mkdir()
            dst.mkdir()
            f_std = src / 'indep_std.jpg.gesd'
            f_opt = src / 'indep_opt.jpg.gesd'
            f_std.write_bytes(gesd_std)
            f_opt.write_bytes(gesd_opt)
            sha_std = engine.sha256_file(f_std)
            sha_opt = engine.sha256_file(f_opt)

            # Default Settings() has advanced_mode=True and reference_dir=''!
            s = engine.Settings()
            self.assertEqual(s.reference_dir, '')
            self.assertTrue(s.advanced_mode)
            detail_events = []

            with mock.patch.object(engine, 'recover_jpeg', side_effect=pr.RecoveryError('conv_mock_fail')):
                run_dir, rows = engine.run(
                    [f_std, f_opt],
                    dst,
                    s,
                    detail_cb=lambda idx, tot, nm, msg: detail_events.append((idx, nm, msg)),
                )

            self.assertEqual(engine.sha256_file(f_std), sha_std)
            self.assertEqual(engine.sha256_file(f_opt), sha_opt)
            self.assertTrue(any('Avanzado JPEG:' in m for _, _, m in detail_events), detail_events)

            r_std, r_opt = rows[0], rows[1]
            self.assertEqual(r_std['estado'], 'RECUPERACION_PARCIAL', r_std)
            self.assertIn('advertencia_fidelidad', r_std)
            self.assertIn('no constituye', r_std['advertencia_fidelidad'].lower())
            self.assertTrue((run_dir / r_std['salida']).is_file())

            # Unseen optimize=True scene without reference MUST abstain honestly with specific reason!
            self.assertNotEqual(r_opt['estado'], 'RECUPERACION_PARCIAL', r_opt)
            self.assertTrue(r_opt.get('motivo_especifico'), r_opt)

    def test_reference_free_png_independent_scene_and_truncated_abstention(self):
        # Strictly independent scene (seed 7703, never used in built-in catalog seed 4000)
        # and strictly NO healthy reference photos (reference_dir='').
        # Height 970 ensures the final DEFLATE block carries ~25 KiB uncompressed bytes.
        arr = _generate_diverse_scene(720, 970, seed=7703)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'PNG', compress_level=6)
        raw_png = buf.getvalue()
        gesd_chain = _wrap_gesd(raw_png)

        # Also craft a truncated-Block-K-1 PNG where KNOWN_PREFIX cuts right into the middle
        # of Block K-1 (2000 bytes after Block K-1 start) using a realistic leading tEXt chunk
        # so the authentic IDAT chunk + final DEFLATE anchor + Adler-32 remain intact!
        rd = _extract_raw_deflate_from_png(raw_png)
        blks = parse_all_deflate_blocks(rd)
        self.assertGreaterEqual(len(blks), 2)
        b_prev = blks[-2]
        cut_in_k1 = (b_prev['start_bit'] // 8) + 2000
        # Build single-IDAT PNG with leading tEXt padding so KNOWN_PREFIX lands right at cut_in_k1
        idat_payload = b'\x78\x9c' + rd + b'\x00\x00\x00\x00'
        idat_chunk = pr.chunk(b'IDAT', idat_payload)
        iend_chunk = pr.chunk(b'IEND', b'')
        # Position of `cut_in_k1` inside `idat_chunk` is 8 (len+type) + 2 (zlib hdr) + cut_in_k1
        target_offset = 10 + cut_in_k1
        if target_offset < pr.KNOWN_PREFIX:
            pad_total = pr.KNOWN_PREFIX - len(pr.PNG) - target_offset
            # tEXt chunk overhead is 12 bytes
            pad_chunk = pr.chunk(b'tEXt', b'P' * max(0, pad_total - 12))
            full_png_aligned = pr.PNG + pad_chunk + idat_chunk + iend_chunk
        else:
            # Drop earlier bytes before target_offset - (KNOWN_PREFIX - 8)
            trim = target_offset - (pr.KNOWN_PREFIX - len(pr.PNG))
            full_png_aligned = pr.PNG + (idat_chunk + iend_chunk)[trim:]
        gesd_trunc = _wrap_gesd(full_png_aligned)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src = tdp / 'src'
            dst = tdp / 'dst'
            src.mkdir()
            dst.mkdir()
            f_chain = src / 'indep_chain.png.gesd'
            f_trunc = src / 'indep_trunc.png.gesd'
            f_chain.write_bytes(gesd_chain)
            f_trunc.write_bytes(gesd_trunc)

            s = engine.Settings()  # advanced_mode=True, reference_dir=''
            detail_events = []
            with mock.patch.object(engine, 'native_png', side_effect=pr.RecoveryError('PNG_DEPENDENCIA_LZ77: mock')):
                run_dir, rows = engine.run(
                    [f_chain, f_trunc],
                    dst,
                    s,
                    detail_cb=lambda idx, tot, nm, msg: detail_events.append((idx, nm, msg)),
                )

            self.assertTrue(any('Avanzado PNG:' in m for _, _, m in detail_events), detail_events)
            r_chain, r_trunc = rows[0], rows[1]
            self.assertEqual(r_chain['estado'], 'RECUPERACION_PARCIAL', r_chain)
            self.assertIn('advertencia_fidelidad', r_chain)
            out_png = run_dir / r_chain['salida']
            self.assertTrue(out_png.is_file())
            with Image.open(out_png, formats=['PNG']) as im:
                im.load()
                rgba = np.array(im.convert('RGBA'))
                vm = rgba[:, :, 3] == 255
                gt = arr[-rgba.shape[0]:]
                self.assertTrue(np.array_equal(rgba[:, :, :3][vm], gt[vm]))

            # Truncated unseen Block K-1 without reference MUST abstain honestly with specific reason!
            self.assertEqual(r_trunc['estado'], 'NO_RECUPERADO', r_trunc)
            self.assertEqual(r_trunc.get('motivo_especifico'), 'bloque_k1_truncado_tabla_desconocida')

            rep = json.loads((run_dir / 'resultados.json').read_text(encoding='utf-8'))
            self.assertEqual(rep['version'], '0.6.1-rc1')
            self.assertEqual(rep['resumen']['parciales_validadas'], 1)
            self.assertEqual(rep['resumen']['no_recuperados'], 1)

    def test_mid_search_cancellation_and_time_limit_enforcement(self):
        arr = _independent_textured_scene(seed=7705)
        raw_jpg = encode_jpeg_with_encoder(arr, 'pillow_turbo', quality=95, subsampling='420', optimize=True)
        gesd_jpg = _wrap_gesd(raw_jpg)

        arr_p = _independent_textured_scene(seed=7706)
        buf = io.BytesIO()
        Image.fromarray(arr_p).save(buf, 'PNG', compress_level=6)
        gesd_png = _wrap_gesd(buf.getvalue())

        # 1. Immediate cancellation mid-search on JPEG and PNG
        ev = threading.Event()
        ev.set()
        s = engine.Settings(max_advanced_seconds=30.0)
        st_j, img_j, meta_j = reconstruct_jpeg_advanced(gesd_jpg, s, cancel=ev.is_set)
        self.assertEqual(st_j, 'NO_RECUPERADO')
        self.assertIsNone(img_j)
        self.assertEqual(meta_j['motivo_especifico'], 'cancelado_por_usuario')

        st_p, img_p, meta_p = reconstruct_png_advanced(gesd_png, s, cancel=ev.is_set)
        self.assertEqual(st_p, 'NO_RECUPERADO')
        self.assertIsNone(img_p)
        self.assertEqual(meta_p['motivo_especifico'], 'cancelado_por_usuario')

        # 2. Time-limit enforcement cleanly aborts and records `limite_tiempo_excedido`
        ticks = iter([100.0, 200.0, 200.0, 200.0])
        with mock.patch('advanced_recovery.time.monotonic', side_effect=lambda: next(ticks, 200.0)):
            st_t, img_t, meta_t = reconstruct_jpeg_advanced(gesd_jpg, engine.Settings(max_advanced_seconds=1.0))
        self.assertEqual(st_t, 'NO_RECUPERADO')
        self.assertIsNone(img_t)
        self.assertEqual(meta_t['motivo_especifico'], 'limite_tiempo_excedido')


if __name__ == '__main__':
    unittest.main()
