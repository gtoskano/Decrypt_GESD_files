"""Synthetic verification tests for forensic JPEG & PNG research improvements.

Strictly validates:
1. Every newly recovered baseline JPEG, progressive AC scan, and interval-contracted PNG.
2. Zero mismatches (100% bit-exactness) on all Tier-1 PNG exact pixels.
3. Strict fail-closed rejection of unknown optimize=True DHT and random encrypted suffixes.
4. Rigorous separation between Tier-1 exact original data and Tier-2 boundary estimation.
"""
import io
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from engine import Settings, recover_file
from jpeg_progressive import classify_jpeg_suffix, reconstruct_progressive_ac
from jpeg_recovery import Reader, header as jpeg_header, reconstruct as baseline_jpeg
from png_general import decode_tagged, geometry as png_geometry, interval_unfilter_sound, reconstruct as native_png
from png_recovery import FOOTER, KNOWN_PREFIX, MARKER, PNG, chunk
from png_vertical_solver import reconstruct_estimated_up_boundary
from test_improvements import realistic_gesd, synthetic_photo


def rich_scene(w, h, seed=101):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:h, :w]
    arr = np.stack([
        125 + 75 * np.sin(x / 47.0 + seed) * np.cos(y / 59.0) + 25 * np.sin((x + 2 * y) / 37.0),
        120 + 70 * np.cos(x / 67.0 - y / 53.0) + 20 * np.cos(x / 23.0),
        130 + 65 * np.sin(x / 41.0 + y / 79.0) + 15 * np.sin(y / 29.0),
    ], axis=2)
    arr = np.clip(arr + rng.normal(0, 14, arr.shape), 0, 255).astype(np.uint8)
    im = Image.fromarray(arr)
    dr = ImageDraw.Draw(im)
    for k in range(10):
        cx = int((k * 131 + seed * 17) % max(w - 100, 1))
        cy = int((k * 89 + seed * 23) % max(h - 100, 1))
        dr.rectangle([cx, cy, cx + 90, cy + 120], fill=(240, 240, 240), outline=(20, 40, 190), width=2)
        dr.line([cx, 0, min(w - 1, cx + 110), h - 1], fill=(20, 210, 190), width=3)
    return np.asarray(im)


def encode_png_custom_filters(arr, mode):
    h, w = arr.shape[:2]
    ch = arr.shape[2]
    raw = bytearray()
    prev = np.zeros(w * ch, dtype=np.uint8)
    for y in range(h):
        row = arr[y].reshape(-1)
        left = np.concatenate([np.zeros(ch, dtype=np.uint8), row[:-ch]]).astype(np.int16)
        up = prev.astype(np.int16)
        ul = np.concatenate([np.zeros(ch, dtype=np.uint8), prev[:-ch]]).astype(np.int16)
        r16 = row.astype(np.int16)
        if mode == 'avg':
            f = 3
            res = ((r16 - ((left + up) >> 1)) & 255).astype(np.uint8)
        elif mode == 'up':
            f = 2
            res = ((r16 - up) & 255).astype(np.uint8)
        elif mode == 'adaptive_vert':
            cands = {
                2: ((r16 - up) & 255).astype(np.uint8),
                3: ((r16 - ((left + up) >> 1)) & 255).astype(np.uint8),
            }
            p_val = left + up - ul
            pa, pb, pc = np.abs(p_val - left), np.abs(p_val - up), np.abs(p_val - ul)
            pred = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, up, ul))
            cands[4] = ((r16 - pred) & 255).astype(np.uint8)
            f = min(cands, key=lambda k: int(np.abs(cands[k].view(np.int8)).sum()))
            res = cands[f]
        else:
            raise ValueError(mode)
        raw.append(f)
        raw.extend(res.tobytes())
        prev = row
    color_type = {1: 0, 2: 4, 3: 2, 4: 6}[ch]
    zdata = zlib.compress(bytes(raw), 6)
    out = bytearray(PNG)
    out.extend(chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, color_type, 0, 0, 0)))
    for i in range(0, len(zdata), 16384):
        out.extend(chunk(b'IDAT', zdata[i:i + 16384]))
    out.extend(chunk(b'IEND', b''))
    return bytes(out)


class JpegResearchTests(unittest.TestCase):
    def test_jpeg_short_tail_idct_edge_width(self):
        # Craft a realistic 1600px wide WhatsApp-style JPEG whose surviving suffix after
        # KNOWN_PREFIX contains ONLY ~3.2 MCU rows (previously failed DC-only width_guess).
        arr = rich_scene(1600, 1200, seed=11)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'JPEG', quality=80, subsampling=2, optimize=False)
        raw = buf.getvalue()
        sos = raw.index(b'\xff\xda')
        sos_len = int.from_bytes(raw[sos + 2:sos + 4], 'big')
        scan = raw[sos + 2 + sos_len:-2].replace(b'\xff\x00', b'\xff')
        _, _, tables, _, _ = jpeg_header(80, 2)
        r = Reader(scan, tables)
        dc_full, starts, _ = r.tail(0, (0, 0, 0, 0, 1, 2), min_mcus=10)
        # Keep only the final 325 MCUs (3.25 rows of width 100 MCUs = 1600 px)
        cut_byte = starts[len(dc_full) - 325] // 8
        stuffed_tail = scan[cut_byte:].replace(b'\xff', b'\xff\x00')
        # Construct realistic GESD with KNOWN_PREFIX encrypted bytes + short surviving tail + EOI
        fake_raw = b'\xff\xd8\xff\xe0\x00' + b'\xaa' * (KNOWN_PREFIX - 5) + stuffed_tail + b'\xff\xd9'
        out, meta = baseline_jpeg(realistic_gesd(fake_raw), 0)
        self.assertEqual(meta['ancho'], 1600)
        self.assertEqual(meta['metodo_geometria'], 'bordes_IDCT')
        with Image.open(io.BytesIO(out), formats=['JPEG']) as im:
            im.load()
            self.assertEqual(im.width, 1600)

    def test_jpeg_zero_bit_padding_and_trailing_zero_byte(self):
        arr = rich_scene(1280, 960, seed=21)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'JPEG', quality=92, subsampling=2, optimize=False)
        raw = bytearray(buf.getvalue())
        self.assertGreater(len(raw), KNOWN_PREFIX + 12000)

        # Case 1: Extra trailing 0x00 pad byte before EOI
        raw_extra0 = bytes(raw[:-2]) + b'\x00' + b'\xff\xd9'
        out1, meta1 = baseline_jpeg(realistic_gesd(raw_extra0), 0)
        self.assertEqual(meta1['ancho'], 1280)
        with Image.open(io.BytesIO(out1), formats=['JPEG']) as im:
            im.load()
            self.assertEqual(im.width, 1280)

        # Case 2: Flip trailing 1-pad bits of last entropy byte to 0-bits
        sos = raw.index(b'\xff\xda')
        sos_len = int.from_bytes(raw[sos + 2:sos + 4], 'big')
        scan = bytes(raw[sos + 2 + sos_len:-2]).replace(b'\xff\x00', b'\xff')
        _, _, tables, _, _ = jpeg_header(92, 2)
        r = Reader(scan, tables)
        _, _, end_bit = r.tail(0, (0, 0, 0, 0, 1, 2))
        rem = r.end - end_bit
        if rem > 0:
            last_b = raw[-3] & (~((1 << rem) - 1) & 0xff)
            raw_zpad = bytes(raw[:-3]) + bytes([last_b]) + b'\xff\xd9'
            out2, meta2 = baseline_jpeg(realistic_gesd(raw_zpad), 0)
            self.assertEqual(meta2['ancho'], 1280)

    def test_jpeg_progressive_surviving_ah0_ac_scan_and_refinement(self):
        # 2400x1800 Q=88 progressive JPEG: surviving suffix contains intact Ah=0 AC scans
        # (Cr Ss=1..63 Al=1, Cb Ss=1..63 Al=1, Y Ss=6..63 Al=2) + exact Ah=1->0 refinements!
        arr = rich_scene(2400, 1800, seed=31)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'JPEG', quality=88, subsampling=2, progressive=True, optimize=False)
        raw = buf.getvalue()
        self.assertGreater(len(raw), KNOWN_PREFIX + 50000)

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            p = td / 'prog_large.jpg.gesd'
            o = td / 'out.jpg'
            p.write_bytes(realistic_gesd(raw))
            res = recover_file(p, o, Settings())
            self.assertEqual(res['estado'], 'RECUPERACION_PARCIAL', res)
            self.assertEqual(res['capa_original'], 'AC_DCT_EXACTO_SIN_DC')
            self.assertFalse(res['dc_inventado'])
            self.assertIn((res['ancho'], res['alto']), ((2400, 1800), (1200, 904)))
            self.assertGreaterEqual(res['escaneos_refinados'], 1)
            with Image.open(o, formats=['JPEG']) as im:
                im.load()
                self.assertEqual(im.size, (res['ancho'], res['alto']))

    def test_jpeg_optimized_dht_forensic_diagnosis_never_hallucinates(self):
        arr = rich_scene(1600, 1200, seed=41)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'JPEG', quality=82, subsampling=2, optimize=True)
        raw = buf.getvalue()
        self.assertGreater(len(raw), KNOWN_PREFIX + 12000)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            p = td / 'opt_wa.jpg.gesd'
            o = td / 'out.jpg'
            p.write_bytes(realistic_gesd(raw))
            res = recover_file(p, o, Settings())
            self.assertEqual(res['estado'], 'NO_RECUPERADO')
            # Must NEVER emit conclusive DHT attribution from byte statistics alone.
            self.assertEqual(res['diagnostico'], 'JPEG_ENTROPIA_NO_SINCRONIZADA')
            self.assertNotIn('JPEG_DHT_OPTIMIZADA_DESCONOCIDA', str(res))
            self.assertFalse(o.exists())

    def test_standard_jpeg_negative_classifier_never_claims_custom_dht(self):
        # Negative validation across diverse standard-DHT JPEGs (different qualities,
        # dimensions, subsamplings, and entropy levels: smooth gradient, rich scene, high noise).
        rng = np.random.default_rng(515)
        y, x = np.mgrid[:960, :1280]
        smooth = np.stack([
            np.clip(80 + 120 * x / 1280.0, 0, 255),
            np.clip(100 + 80 * y / 960.0, 0, 255),
            np.clip(140 - 60 * x / 1280.0, 0, 255),
        ], axis=2).astype(np.uint8)
        noisy = rng.integers(0, 256, (1024, 1280, 3), dtype=np.uint8)
        cases = [
            (rich_scene(1600, 1200, seed=51), 50, 2, 'RGB'),
            (rich_scene(1280, 960, seed=52), 85, 1, 'RGB'),
            (rich_scene(1024, 768, seed=53), 95, 0, 'RGB'),
            (rich_scene(1280, 960, seed=54)[:, :, 0], 80, 0, 'L'),
            (smooth, 95, 0, 'RGB'),
            (noisy, 75, 2, 'RGB'),
        ]
        for arr, q, sub, mode in cases:
            buf = io.BytesIO()
            im = Image.fromarray(arr, mode=mode)
            save_kw = dict(quality=q, optimize=False)
            if mode == 'RGB':
                save_kw['subsampling'] = sub
            im.save(buf, 'JPEG', **save_kw)
            raw = buf.getvalue()
            if len(raw) <= KNOWN_PREFIX + 2048:
                # Pad prefix synthetically so suffix retains genuine standard JPEG tail
                sos = raw.index(b'\xff\xda')
                sl = int.from_bytes(raw[sos + 2:sos + 4], 'big')
                raw = b'\xff\xd8\xff\xe0\x00' + b'\xaa' * (KNOWN_PREFIX - 5) + raw[sos + 2 + sl:]
            diag, stats = classify_jpeg_suffix(realistic_gesd(raw))
            self.assertNotEqual(diag, 'JPEG_DHT_OPTIMIZADA_DESCONOCIDA')
            self.assertIn(diag, ('JPEG_ENTROPIA_NO_SINCRONIZADA', 'JPEG_SIN_SINCRONIZACION', 'JPEG_SUFIJO_CORTO'))
            if stats:
                self.assertTrue(stats.get('causa_no_concluyente', True))

    def test_jpeg_random_noise_suffix_rejected(self):
        rng = np.random.default_rng(999)
        fake = b'\xff\xd8\xff\xe0\x00' + rng.integers(0, 256, size=KNOWN_PREFIX + 40000, dtype=np.uint8).tobytes() + b'\xff\xd9'
        gesd = realistic_gesd(fake)
        diag, stats = classify_jpeg_suffix(gesd)
        self.assertEqual(diag, 'JPEG_SIN_ENTROPIA_VALIDA')
        self.assertLess(stats['ff00_por_kb'], 0.25)


class PngResearchTests(unittest.TestCase):
    def test_png_pure_average_filter_sound_interval_exact_pixels(self):
        # Pure Filter 3 (Average) on EVERY row (ZERO None/Sub anchor rows!)
        arr = rich_scene(480, 520, seed=61)
        raw = encode_png_custom_filters(arr, 'avg')
        self.assertGreater(len(raw), KNOWN_PREFIX + 16000)
        out, meta = native_png(realistic_gesd(raw), hint=1242, channels=3)
        self.assertEqual(meta['ancho'], 480)
        self.assertGreater(meta['pixeles_validos'], 5000)
        with Image.open(io.BytesIO(out), formats=['PNG']) as im:
            rec = np.asarray(im.convert('RGBA'))
        h = rec.shape[0]
        gt = arr[-h:]
        valid_mask = rec[:, :, 3] == 255
        self.assertGreater(int(valid_mask.sum()), 5000)
        # EVERY pixel marked opaque MUST match ground truth 100% bit-for-bit!
        self.assertTrue(np.array_equal(rec[:, :, :3][valid_mask], gt[valid_mask]))

    def test_png_adaptive_vertical_filters_only_sound_interval_exact(self):
        # Adaptive selection strictly among {Up=2, Average=3, Paeth=4} on a continuous-tone photo (ZERO None/Sub rows!)
        arr = synthetic_photo(480, 520, seed=63)
        raw = encode_png_custom_filters(arr, 'adaptive_vert')
        self.assertGreater(len(raw), KNOWN_PREFIX + 16000)
        out, meta = native_png(realistic_gesd(raw), hint=1242, channels=3)
        self.assertEqual(meta['ancho'], 480)
        self.assertGreater(meta['pixeles_validos'], 1000)
        with Image.open(io.BytesIO(out), formats=['PNG']) as im:
            rec = np.asarray(im.convert('RGBA'))
        h = rec.shape[0]
        gt = arr[-h:]
        valid_mask = rec[:, :, 3] == 255
        self.assertGreater(int(valid_mask.sum()), 1000)
        self.assertTrue(np.array_equal(rec[:, :, :3][valid_mask], gt[valid_mask]))

    def test_png_tier2_up_angular_sync_estimated_boundary(self):
        arr = synthetic_photo(480, 520, seed=71)
        raw = encode_png_custom_filters(arr, 'up')
        self.assertGreater(len(raw), KNOWN_PREFIX + 16000)
        gesd = realistic_gesd(raw)
        # Tier-1 MUST still fail closed (never silently invent boundary!)
        with self.assertRaises(Exception):
            native_png(gesd, hint=1242, channels=3)
        # Explicit Tier-2 solver reconstructs from 100% exact Up residuals + Angular Sync boundary
        out, meta = reconstruct_estimated_up_boundary(gesd, hint=1242)
        self.assertEqual(meta['ancho'], 480)
        self.assertTrue(meta['frontera_superior_estimada'])
        self.assertEqual(meta['capa_original'], 'RESIDUALES_UP_EXACTOS_100PCT')
        with Image.open(io.BytesIO(out), formats=['PNG']) as im:
            rec = np.asarray(im.convert('RGBA'))
        gt = arr[-rec.shape[0]:]
        mask = rec[:, :, 3] == 255
        self.assertGreater(int(mask.sum()), 10000)
        corr = float(np.corrcoef(rec[:, :, :3][mask].ravel(), gt[mask].ravel())[0, 1])
        dy_rec = np.diff(rec[:, :, :3].astype(np.float64), axis=0)[:, mask[0], :]
        dy_gt = np.diff(gt.astype(np.float64), axis=0)[:, mask[0], :]
        corr_dy = float(np.corrcoef(dy_rec.ravel(), dy_gt.ravel())[0, 1])
        self.assertGreater(corr, 0.72)
        self.assertGreater(corr_dy, 0.85)

    def test_png_rgba_exact_rgb_rescue_with_alpha_chained(self):
        # Construct an RGBA image with Filter 3 (Average) on all rows and constant alpha=255.
        # Because alpha=255 is constant across rows, LZ77 chains alpha residuals across the
        # lost prefix boundary; Tier-1 sound interval arithmetic must still recover exact RGB
        # pixels (100% bit-exact) without inventing RGB values.
        rgb = synthetic_photo(420, 480, seed=83)
        rgba = np.concatenate([rgb, np.full((480, 420, 1), 255, dtype=np.uint8)], axis=2)
        raw = encode_png_custom_filters(rgba, 'avg')
        self.assertGreater(len(raw), KNOWN_PREFIX + 16000)
        out, meta = native_png(realistic_gesd(raw), hint=1242, channels=4)
        self.assertEqual(meta['ancho'], 420)
        self.assertEqual(meta['canales_estimados'], 4)
        self.assertGreater(meta['pixeles_validos'], 2000)
        with Image.open(io.BytesIO(out), formats=['PNG']) as im:
            rec = np.asarray(im.convert('RGBA'))
        gt = rgb[-rec.shape[0]:]
        valid = rec[:, :, 3] == 255
        self.assertGreater(int(valid.sum()), 2000)
        self.assertTrue(np.array_equal(rec[:, :, :3][valid], gt[valid]))


if __name__ == '__main__':
    unittest.main()
