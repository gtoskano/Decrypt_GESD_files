"""Beta integration tests: advanced Phase 3/4 JPEG & PNG engine + GUI invocation."""
import csv
import io
import json
import os
import tempfile
import time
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
    verify_png_hypotheses_equivalence,
)
from experimental.phase3.jpeg_phase3_research import _generate_diverse_scene
from experimental.phase4.jpeg_dht_exact import encode_jpeg_with_encoder


def _wrap_gesd(raw_bytes):
    assert len(raw_bytes) > pr.KNOWN_PREFIX + 128
    # Simulate STOP/Djvu .gesd: first 5 bytes intact, bytes 5..KNOWN_PREFIX encrypted (zeroed/masked),
    # surviving intact suffix from KNOWN_PREFIX onward + 334-byte GESD footer ending in MARKER.
    return (
        raw_bytes[:5]
        + bytes(pr.KNOWN_PREFIX - 5)
        + raw_bytes[pr.KNOWN_PREFIX:]
        + bytes(pr.FOOTER - len(pr.MARKER))
        + pr.MARKER
    )


def _make_large_textured_scene(seed=77):
    rng = np.random.default_rng(seed)
    base = _generate_diverse_scene(1280, 960, seed=seed).astype(np.int16)
    return np.clip(base + rng.integers(-22, 23, base.shape), 0, 255).astype(np.uint8)


class BetaIntegrationTests(unittest.TestCase):
    def test_png_competing_hypotheses_compare_pixels_and_masks_not_just_dimensions(self):
        # Two reconstructions with IDENTICAL (16, 32) dimensions must NOT be treated as equivalent
        # if either their validity masks OR any verified pixel value differ!
        base = np.zeros((16, 32, 4), dtype=np.uint8)
        base[:, :, :3] = 120
        base[:, :, 3] = 255

        # 1. Exact pixel + mask match -> equivalent!
        ok_eq, reason_eq, det_eq = verify_png_hypotheses_equivalence([
            dict(label='hyp_A', rgba=base.copy()),
            dict(label='hyp_B', rgba=base.copy()),
        ])
        self.assertTrue(ok_eq, reason_eq)
        self.assertEqual(det_eq['mascaras_diferentes_px'], 0)
        self.assertEqual(det_eq['pixeles_divergentes'], 0)

        # 2. Identical dimensions, 1-pixel mask difference -> MUST ABSTAIN!
        diff_mask = base.copy()
        diff_mask[3, 5, 3] = 0
        ok_m, reason_m, det_m = verify_png_hypotheses_equivalence([
            dict(label='hyp_A', rgba=base),
            dict(label='hyp_M', rgba=diff_mask),
        ])
        self.assertFalse(ok_m)
        self.assertIn('mascaras_pixeles_divergentes', reason_m)
        self.assertEqual(det_m['mascaras_diferentes_px'], 1)

        # 3. Identical dimensions AND identical masks, 1-pixel RGB value difference -> MUST ABSTAIN!
        diff_rgb = base.copy()
        diff_rgb[4, 7, 1] = 121
        ok_p, reason_p, det_p = verify_png_hypotheses_equivalence([
            dict(label='hyp_A', rgba=base),
            dict(label='hyp_P', rgba=diff_rgb),
        ])
        self.assertFalse(ok_p)
        self.assertIn('valores_pixeles_divergentes', reason_p)
        self.assertEqual(det_p['pixeles_divergentes'], 1)

    def test_advanced_jpeg_generates_image_separating_preserved_coeffs_and_estimated_params(self):
        caps = native_capabilities()
        if not caps['exact_eoi_native']:
            self.skipTest('Native exact_eoi_dp library not present in environment')

        # Build an optimize=True JPEG exceeding KNOWN_PREFIX + 32 KiB
        arr = _make_large_textured_scene(seed=2000)
        raw_jpg = encode_jpeg_with_encoder(arr, 'pillow_turbo', quality=95, subsampling='420', optimize=True)
        self.assertGreater(len(raw_jpg), pr.KNOWN_PREFIX + 24576)
        gesd = _wrap_gesd(raw_jpg)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src = tdp / 'src'
            ref = tdp / 'ref'
            dst = tdp / 'dst'
            src.mkdir()
            ref.mkdir()
            dst.mkdir()
            in_file = src / 'foto_opt.jpg.gesd'
            in_file.write_bytes(gesd)
            orig_sha = engine.sha256_file(in_file)
            # Supply matching healthy reference so exact CanonicalDHT matches in advanced mode
            (ref / 'ref_opt.jpg').write_bytes(raw_jpg)

            # Force conventional recover_jpeg to fail so advanced_mode fallback is genuinely exercised!
            s = engine.Settings(reference_dir=str(ref), advanced_mode=True)
            with mock.patch.object(engine, 'recover_jpeg', side_effect=pr.RecoveryError('Convencional omitido para prueba avanzada')):
                run_dir, rows = engine.run([in_file], dst, s)

            self.assertEqual(engine.sha256_file(in_file), orig_sha, 'Original GESD must never be modified')
            self.assertEqual(len(rows), 1)
            r = rows[0]
            self.assertEqual(r['estado'], 'RECUPERACION_PARCIAL', r)
            self.assertEqual(r['categoria_resultado'], 'recuperacion_parcial_validada')
            self.assertEqual(r['motor_avanzado'], 'ExactEOI_C++_CanonicalDHT')
            self.assertIn('coeficientes_preservados', r)
            self.assertIn('parametros_estimados', r)
            self.assertEqual(r['coeficientes_preservados']['tipo'], 'AC_Y_DIFERENCIAS_DC_ORIGINALES_VERBATIM')
            self.assertIn('tabla_cuantizacion', r['parametros_estimados'])
            self.assertIn('dc_inicial', r['parametros_estimados'])
            self.assertIn('geometria_px', r['parametros_estimados'])

            # Recovered image must exist and decode cleanly as JPEG
            out_img = run_dir / r['salida']
            self.assertTrue(out_img.is_file())
            with Image.open(out_img, formats=['JPEG']) as im:
                im.load()
                self.assertEqual(im.size, (r['ancho'], r['alto']))

            # Both JSON and CSV reports must exist and separate validated vs experimental counts
            rep_json = json.loads((run_dir / 'resultados.json').read_text(encoding='utf-8'))
            self.assertEqual(rep_json['resumen']['parciales_validadas'], 1)
            self.assertEqual(rep_json['resumen']['candidatos_experimentales_no_validados'], 0)
            with (run_dir / 'resultados.csv').open('r', encoding='utf-8-sig', newline='') as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(len(csv_rows), 1)
            self.assertEqual(csv_rows[0]['estado'], 'RECUPERACION_PARCIAL')

    def test_advanced_png_reverse_deflate_generates_exact_image_when_native_fails(self):
        # Craft a multi-block PNG > KNOWN_PREFIX where reference supplies Block K-1 dynamic table
        arr = _generate_diverse_scene(720, 960, seed=4101)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'PNG', compress_level=6)
        raw_png = buf.getvalue()
        self.assertGreater(len(raw_png), pr.KNOWN_PREFIX + 8192)
        gesd = _wrap_gesd(raw_png)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src = tdp / 'src'
            ref = tdp / 'ref'
            dst = tdp / 'dst'
            src.mkdir()
            ref.mkdir()
            dst.mkdir()
            in_file = src / 'captura_adv.png.gesd'
            in_file.write_bytes(gesd)
            orig_sha = engine.sha256_file(in_file)
            (ref / 'ref_same_pipeline.png').write_bytes(raw_png)

            s = engine.Settings(reference_dir=str(ref), advanced_mode=True)
            # Force conventional native_png to fail so Phase 4 ReverseDeflateV4 path is genuinely exercised!
            with mock.patch.object(engine, 'native_png', side_effect=pr.RecoveryError('PNG_DEPENDENCIA_LZ77: prueba avanzada')):
                run_dir, rows = engine.run([in_file], dst, s)

            self.assertEqual(engine.sha256_file(in_file), orig_sha)
            self.assertEqual(len(rows), 1)
            r = rows[0]
            self.assertEqual(r['estado'], 'RECUPERACION_PARCIAL', r)
            self.assertEqual(r['categoria_resultado'], 'recuperacion_parcial_validada')
            self.assertGreater(r['pixeles_verificables'], 100)
            self.assertIn('equivalencia_pixeles', r)
            out_img = run_dir / r['salida']
            self.assertTrue(out_img.is_file())
            with Image.open(out_img, formats=['PNG']) as im:
                im.load()
                rgba = np.array(im.convert('RGBA'))
                vm = rgba[:, :, 3] == 255
                gt = arr[-rgba.shape[0]:]
                self.assertTrue(np.array_equal(rgba[:, :, :3][vm], gt[vm]), 'Recovered pixels must be 100% bit-exact')

    def test_experimental_candidate_strictly_separated_from_validated_recovery(self):
        # Verify CANDIDATO_EXPERIMENTAL is saved ONLY inside candidatos_experimentales/ and NEVER
        # counted under parciales_validadas in resultados.json!
        arr = _make_large_textured_scene(seed=77)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'JPEG', quality=95, subsampling=2, optimize=False)
        raw_jpg = buf.getvalue()
        gesd = _wrap_gesd(raw_jpg)

        fake_cand_buf = io.BytesIO()
        Image.new('RGB', (64, 64), (100, 120, 140)).save(fake_cand_buf, 'JPEG')
        fake_cand_bytes = fake_cand_buf.getvalue()

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src = tdp / 'src'
            dst = tdp / 'dst'
            src.mkdir()
            dst.mkdir()
            in_file = src / 'ambiguo.jpg.gesd'
            in_file.write_bytes(gesd)

            s = engine.Settings(advanced_mode=True, save_experimental_candidates=True)
            with (
                mock.patch.object(engine, 'recover_jpeg', side_effect=pr.RecoveryError('conv_fail')),
                mock.patch.object(
                    engine,
                    'reconstruct_jpeg_advanced',
                    return_value=(
                        'CANDIDATO_EXPERIMENTAL',
                        fake_cand_bytes,
                        dict(
                            ancho=64,
                            alto=64,
                            categoria_resultado='candidato_experimental_no_validado',
                            nota='Candidato experimental corto NO validado.',
                        ),
                    ),
                ),
            ):
                run_dir, rows = engine.run([in_file], dst, s)

            self.assertEqual(len(rows), 1)
            r = rows[0]
            self.assertEqual(r['estado'], 'CANDIDATO_EXPERIMENTAL')
            self.assertTrue(r['salida'].startswith('candidatos_experimentales/'))
            self.assertTrue((run_dir / r['salida']).is_file())
            rep = json.loads((run_dir / 'resultados.json').read_text(encoding='utf-8'))
            self.assertEqual(rep['resumen']['parciales_validadas'], 0)
            self.assertEqual(rep['resumen']['candidatos_experimentales_no_validados'], 1)

    def test_gui_invokes_advanced_engine_generates_reports_and_loads_preview(self):
        # Verify the actual Tkinter GUI (App) passes advanced_mode=True, executes recovery via
        # begin()/poll(), generates CSV/JSON reports, and renders the recovered image preview!
        if os.name != 'nt' and not os.getenv('DISPLAY'):
            self.skipTest('No X11 DISPLAY available for headless Tkinter GUI test')

        import app as app_mod

        arr = _make_large_textured_scene(seed=77)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'JPEG', quality=95, subsampling=2, optimize=False)
        raw_jpg = buf.getvalue()
        gesd = _wrap_gesd(raw_jpg)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src = tdp / 'src'
            dst = tdp / 'dst'
            src.mkdir()
            dst.mkdir()
            in_file = src / 'gui_e2e.jpg.gesd'
            in_file.write_bytes(gesd)

            root = app_mod.App()
            try:
                root.append([in_file])
                root.dest.set(str(dst))
                root.advanced_mode.set(True)
                self.assertIn('RECUPERAR ARCHIVOS', str(root.start.cget('text')))
                self.assertTrue(root.build_settings().advanced_mode)

                called_adv = []
                orig_run = app_mod.run

                def spy_run(files, dest, settings, *args, **kwargs):
                    called_adv.append(settings.advanced_mode)
                    return orig_run(files, dest, settings, *args, **kwargs)

                with mock.patch.object(app_mod, 'run', side_effect=spy_run):
                    root.begin()
                    deadline = time.monotonic() + 30.0
                    while root.busy and time.monotonic() < deadline:
                        root.update()
                        time.sleep(0.05)
                    root.update()

                self.assertFalse(root.busy, 'GUI worker did not finish in time')
                self.assertEqual(called_adv, [True], 'GUI did not pass advanced_mode=True to engine.run')
                self.assertIsNotNone(root.last)
                self.assertTrue((Path(root.last) / 'resultados.csv').is_file())
                self.assertTrue((Path(root.last) / 'resultados.json').is_file())
                self.assertIsNotNone(root._preview_photo, 'GUI did not load thumbnail preview of recovered image')
            finally:
                root.destroy()


if __name__ == '__main__':
    unittest.main()
