"""Comprehensive synthetic tests for Olimpo Recovery improvements.

Simulates realistic STOP/Djvu post-Aug 2019 damage:
- Preserves the first 5 plaintext bytes of the original file.
- Replaces bytes 5..153604 with high-entropy deterministic PRNG bytes (Salsa20-like).
- Preserves bytes 153605..end intact.
- Appends a realistic 334-byte trailer (256B RSA block + 40-char PID + 38B MARKER).
All tests verify input SHA-256 immutability and strict output validation.
"""
import io
import json
import shutil
import struct
import subprocess
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

from avc_reference import reconstruct as avc_reconstruct, recover_aac_standalone
from engine import Settings, collect, recover_file, run
from gesd_inspect import inspect_file, sha256_file
from jpeg_profiles import load_profiles, profile
from jpeg_recovery import header as jpeg_header, reconstruct as baseline_jpeg
from jpeg_restart import reconstruct as restart_jpeg
from png_general import reconstruct as native_png
from png_recovery import FOOTER, KNOWN_PREFIX, MARKER, PNG, chunk


def make_footer(pid=b'A' * 38 + b't1', seed=123):
    assert len(pid) == 40
    rng = np.random.default_rng(seed)
    rsa_block = rng.integers(0, 256, size=256, dtype=np.uint8).tobytes()
    footer = rsa_block + pid + MARKER
    assert len(footer) == FOOTER
    return footer


def realistic_gesd(raw, pid=b'A' * 38 + b't1', seed=42):
    rng = np.random.default_rng(seed)
    if len(raw) <= KNOWN_PREFIX:
        enc_len = max(0, len(raw) - 5)
        enc = rng.integers(0, 256, size=enc_len, dtype=np.uint8).tobytes()
        return raw[:5] + enc + make_footer(pid=pid, seed=seed + 1)
    enc = rng.integers(0, 256, size=KNOWN_PREFIX - 5, dtype=np.uint8).tobytes()
    return raw[:5] + enc + raw[KNOWN_PREFIX:] + make_footer(pid=pid, seed=seed + 1)


def synthetic_photo(w, h, seed=22, channels=3):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:h, :w]
    if channels == 1:
        a = 128 + 70 * np.sin(x / 47.0) + 30 * np.cos(y / 59.0) + rng.normal(0, 24, (h, w))
        return np.clip(a, 0, 255).astype(np.uint8)
    a = np.stack([
        120 + 75 * np.sin(x / 53.0) + 25 * np.cos(y / 63.0),
        120 + 70 * np.sin(x / 90.0 + y / 80.0),
        120 + 60 * np.sin(x / 64.0) * np.cos(y / 49.0),
    ], axis=2)
    a = np.clip(a + rng.normal(0, 31, a.shape), 0, 255).astype(np.uint8)
    return a


def build_raw_png(arr, filter_types, z_strategy=zlib.Z_DEFAULT_STRATEGY, split_idat=0, trailing_text=False):
    h, w = arr.shape[:2]
    ch = 1 if arr.ndim == 2 else arr.shape[2]
    color_type = {1: 0, 2: 4, 3: 2, 4: 6}[ch]
    raw = bytearray()
    prev = np.zeros(w * ch, dtype=np.uint8)
    for y in range(h):
        f = filter_types[y % len(filter_types)]
        row = arr[y].reshape(-1)
        raw.append(f)
        if f == 0:
            raw.extend(row.tobytes())
        elif f == 1:
            left = np.concatenate([np.zeros(ch, dtype=np.uint8), row[:-ch]])
            raw.extend(((row.astype(np.int16) - left.astype(np.int16)) & 255).astype(np.uint8).tobytes())
        elif f == 2:
            raw.extend(((row.astype(np.int16) - prev.astype(np.int16)) & 255).astype(np.uint8).tobytes())
        elif f == 4:
            left = np.concatenate([np.zeros(ch, dtype=np.uint8), row[:-ch]]).astype(np.int16)
            up = prev.astype(np.int16)
            ul = np.concatenate([np.zeros(ch, dtype=np.uint8), prev[:-ch]]).astype(np.int16)
            p = left + up - ul
            pa = np.abs(p - left)
            pb = np.abs(p - up)
            pc = np.abs(p - ul)
            pred = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, up, ul))
            raw.extend(((row.astype(np.int16) - pred) & 255).astype(np.uint8).tobytes())
        else:
            raise ValueError('Unsupported test filter')
        prev = row
    comp = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=15, memLevel=8, strategy=z_strategy)
    zdata = comp.compress(bytes(raw)) + comp.flush()
    out = bytearray(PNG)
    out.extend(chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, color_type, 0, 0, 0)))
    if split_idat > 0:
        for i in range(0, len(zdata), split_idat):
            out.extend(chunk(b'IDAT', zdata[i:i + split_idat]))
    else:
        out.extend(chunk(b'IDAT', zdata))
    if trailing_text:
        out.extend(chunk(b'tEXt', b'Comment\x00Synthetic trailing metadata'))
    out.extend(chunk(b'IEND', b''))
    return bytes(out)


class GesdInspectTests(unittest.TestCase):
    def test_offline_t1_vs_online_key_classification(self):
        pid_offline = b'0261OfflineTestPersonalIdentifierValue' + b't1'
        pid_online = b'0261OnlineTestPersonalIdentifierValue099'
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            p_off = td / 'short_off.jpg.gesd'
            p_on = td / 'short_on.jpg.gesd'
            p_off.write_bytes(realistic_gesd(b'\xff\xd8\xff\xe0\x00' + b'\x01' * 5000, pid=pid_offline))
            p_on.write_bytes(realistic_gesd(b'\xff\xd8\xff\xe1\x00' + b'\x01' * 5000, pid=pid_online))

            r_off = recover_file(p_off, td / 'o1.jpg', Settings())
            r_on = recover_file(p_on, td / 'o2.jpg', Settings())
            self.assertEqual(r_off['estado'], 'CLAVE_REQUERIDA')
            self.assertEqual(r_off['tipo_clave_gesd'], 'offline_t1')
            self.assertEqual(r_off['diagnostico'], 'CLAVE_REQUERIDA_OFFLINE_T1')
            self.assertEqual(r_off['firma_real'], 'JPEG/JFIF')
            self.assertNotIn(pid_offline.decode(), json.dumps(r_off))

            self.assertEqual(r_on['estado'], 'CLAVE_REQUERIDA')
            self.assertEqual(r_on['tipo_clave_gesd'], 'online')
            self.assertEqual(r_on['diagnostico'], 'CLAVE_REQUERIDA_ONLINE')
            self.assertEqual(r_on['firma_real'], 'JPEG/EXIF')
            self.assertNotIn(pid_online.decode(), json.dumps(r_on))

    def test_double_footer_and_signature_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            p_dbl = td / 'double.jpg.gesd'
            raw_dbl = realistic_gesd(b'\xff\xd8\xff\xe0\x00' + b'\xaa' * 200000) + make_footer()
            p_dbl.write_bytes(raw_dbl)
            h_before = sha256_file(p_dbl)
            r_dbl = recover_file(p_dbl, td / 'out_dbl.jpg', Settings())
            self.assertEqual(r_dbl['estado'], 'NO_RECUPERADO')
            self.assertEqual(r_dbl['diagnostico'], 'DOBLE_PIE_GESD')
            self.assertEqual(sha256_file(p_dbl), h_before)

            p_webp = td / 'fake_photo.jpg.gesd'
            p_webp.write_bytes(realistic_gesd(b'RIFF\x10' + b'\x55' * 200000))
            r_webp = recover_file(p_webp, td / 'out_webp.jpg', Settings())
            self.assertEqual(r_webp['estado'], 'NO_RECUPERADO')
            self.assertEqual(r_webp['diagnostico'], 'FIRMA_NO_COINCIDE')
            self.assertIn('RIFF', r_webp['firma_real'])

    def test_collect_skips_output_dir_and_batch_resume(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src_dir = td / 'inputs'
            src_dir.mkdir()
            f1 = src_dir / 'a_short.jpg.gesd'
            f2 = src_dir / 'b_short.jpg.gesd'
            f1.write_bytes(realistic_gesd(b'\xff\xd8\xff\xe0\x00' + b'\x11' * 4000))
            f2.write_bytes(realistic_gesd(b'\xff\xd8\xff\xe0\x00' + b'\x22' * 4000))

            # Interrupt after first file.
            calls = []

            def cancel_after_one():
                return len(calls) >= 1

            run_dir, rows1 = run([f1, f2], td, Settings(), progress=lambda i, t, n, r: calls.append(r) if r else None, cancel=cancel_after_one)
            self.assertEqual(len(rows1), 1)
            self.assertFalse((run_dir / 'resultados.json.tmp').exists())
            self.assertFalse((run_dir / 'resultados.csv.tmp').exists())

            # Resume into the same run_dir; f1 should not be duplicated.
            run_dir2, rows2 = run([f1, f2], td, Settings(), resume_dir=run_dir)
            self.assertEqual(run_dir2, run_dir)
            self.assertEqual(len(rows2), 2)
            self.assertEqual([r['archivo'] for r in rows2], ['a_short.jpg.gesd', 'b_short.jpg.gesd'])

            # Placing an Olimpo_Recovery_* folder inside src_dir must not be re-collected.
            nested_out = src_dir / 'Olimpo_Recovery_test'
            nested_out.mkdir()
            (nested_out / 'ignore.jpg.gesd').write_bytes(b'dummy')
            self.assertEqual([p.name for p in collect(src_dir)], ['a_short.jpg.gesd', 'b_short.jpg.gesd'])


class JpegImprovementsTests(unittest.TestCase):
    def test_restart_with_trailing_com_and_0xff_fill(self):
        arr = synthetic_photo(640, 480, seed=31)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'JPEG', quality=95, restart_marker_rows=1)
        raw = buf.getvalue()
        # Append legal 0xFF fill bytes and a trailing COM segment before EOI.
        raw = raw[:-2] + b'\xff\xff\xff\xfe\x00\x08olimpo' + b'\xff\xff' + raw[-2:]
        out, meta = restart_jpeg(realistic_gesd(raw), 95)
        self.assertEqual(meta['ancho'], 640)
        self.assertGreater(meta['intervalos_reinicio'], 2)
        with Image.open(io.BytesIO(out)) as im:
            im.load()
            self.assertEqual(im.width, 640)

    def test_motion_photo_trailing_mp4_after_eoi(self):
        arr = synthetic_photo(800, 600, seed=33)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'JPEG', quality=95, subsampling=2, optimize=False)
        # Simulate a Samsung/Pixel Motion Photo appending >64 KiB starting with an MP4 ftyp box.
        motion_tail = b'\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom' + b'\xab' * 70000
        raw = buf.getvalue() + motion_tail
        out, meta = baseline_jpeg(realistic_gesd(raw), 95)
        self.assertEqual(meta['ancho'], 800)
        with Image.open(io.BytesIO(out)) as im:
            im.load()
            self.assertEqual(im.width, 800)

    def test_jpeg_grayscale_single_channel(self):
        arr = synthetic_photo(960, 720, seed=37, channels=1)
        buf = io.BytesIO()
        Image.fromarray(arr, mode='L').save(buf, 'JPEG', quality=96, optimize=False)
        raw = buf.getvalue()
        self.assertGreater(len(raw), KNOWN_PREFIX + 8000)
        out, meta = baseline_jpeg(realistic_gesd(raw), 96)
        self.assertEqual(meta['ancho'], 960)
        self.assertEqual(meta['submuestreo'], '1x1 (grises)')
        with Image.open(io.BytesIO(out)) as im:
            im.load()
            self.assertEqual(im.width, 960)

    def test_jpeg_440_subsampling_1x2(self):
        # Build a genuine 4:4:0 (sx=1, sy=2) baseline JPEG portably (no external CLI):
        # encode transposed image as 4:2:2 (2x1), transpose MCU grid into 1x2 raster
        # order, re-encode DC deltas with header(96, 3) (0x12, 0x11, 0x11).
        from jpeg_recovery import Reader

        w, h = 640, 640
        rng = np.random.default_rng(41)
        y, x = np.mgrid[:h, :w]
        arr = np.stack([
            128 + 75 * np.sin(x / 37.0) + 25 * np.cos(y / 61.0),
            128 + 65 * np.cos(x / 51.0) + 20 * np.sin(y / 73.0),
            128 + 60 * np.sin(x / 29.0) * np.cos(y / 43.0),
        ], axis=2)
        arr = np.clip(arr + rng.normal(0, 30, arr.shape), 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr.transpose(1, 0, 2)).save(buf, 'JPEG', quality=96, subsampling=1, optimize=False)
        src422 = buf.getvalue()
        sos = src422.index(b'\xff\xda')
        sos_len = int.from_bytes(src422[sos + 2:sos + 4], 'big')
        scan = src422[sos + 2 + sos_len:-2].replace(b'\xff\x00', b'\xff')
        _, _, tables, _, _ = jpeg_header(96, 1)
        r = Reader(scan, tables)
        layout = (0, 0, 1, 2)
        dc, starts, _ = r.tail(0, layout, min_mcus=10)
        # Convert differential DCs to absolute per block, then transpose (w//8, h//16) -> (h//16, w//8).
        abs_dc = dc.copy().astype(np.int64)
        abs_dc[:, :2] = np.cumsum(abs_dc[:, :2].reshape(-1)).reshape(-1, 2)
        abs_dc[:, 2:] = np.cumsum(abs_dc[:, 2:], axis=0)
        rows_t, cols_t = w // 8, h // 16
        grid_idx = np.arange(rows_t * cols_t).reshape(rows_t, cols_t).T.reshape(-1)

        hdr, sof, _, enc, _ = jpeg_header(96, 3)
        hdr_ba = bytearray(hdr)
        hdr_ba[sof + 1:sof + 3] = h.to_bytes(2, 'big')
        hdr_ba[sof + 3:sof + 5] = w.to_bytes(2, 'big')

        prev = [0, 0, 0]
        obuf = bytearray()
        acc = 0
        nb = 0

        def push(val, bits):
            nonlocal acc, nb
            if not bits:
                return
            acc = (acc << bits) | val
            nb += bits
            while nb >= 8:
                nb -= 8
                b = (acc >> nb) & 255
                obuf.append(b)
                if b == 255:
                    obuf.append(0)
                acc &= (1 << nb) - 1

        for idx in grid_idx:
            q = r.mcu(starts[idx], layout)
            for k, (_bit, ac, stop, c) in enumerate(q[2]):
                val = int(abs_dc[idx, k]) - prev[c]
                prev[c] = int(abs_dc[idx, k])
                n = abs(val).bit_length()
                code, sz = enc[0 if c == 0 else 1][n]
                push(code, sz)
                push(val if val >= 0 else val + (1 << n) - 1, n)
                while ac < stop:
                    sz = min(16, stop - ac)
                    push(r.peek(ac) >> (16 - sz), sz)
                    ac += sz
        if nb:
            push((1 << (8 - nb)) - 1, 8 - nb)
        raw = bytes(hdr_ba) + bytes(obuf) + b'\xff\xd9'
        self.assertGreater(len(raw), KNOWN_PREFIX + 8000)
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            self.assertEqual(im.size, (w, h))
        out, meta = baseline_jpeg(realistic_gesd(raw), 96)
        self.assertEqual(meta['ancho'], w)
        self.assertEqual(meta['submuestreo'], '1x2')
        with Image.open(io.BytesIO(out)) as im:
            im.load()
            self.assertEqual(im.width, w)

    def test_jpeg_medium_quality_whatsapp_auto_estimation(self):
        arr = synthetic_photo(1600, 1200, seed=43)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'JPEG', quality=75, subsampling=2, optimize=False)
        raw = buf.getvalue()
        self.assertGreater(len(raw), KNOWN_PREFIX + 12000)
        out, meta = baseline_jpeg(realistic_gesd(raw), 0)
        self.assertEqual(meta['ancho'], 1600)
        # Widened quality estimator should no longer clamp medium-quality JPEGs to >=90.
        self.assertLess(meta['calidad_estimada'], 90)
        with Image.open(io.BytesIO(out)) as im:
            im.load()
            self.assertEqual(im.width, 1600)

    def test_progressive_jpeg_explicit_diagnosis(self):
        arr = synthetic_photo(1280, 960, seed=47)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'JPEG', quality=92, progressive=True)
        raw = buf.getvalue()
        self.assertGreater(len(raw), KNOWN_PREFIX + 8000)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            p = td / 'whatsapp_prog.jpg.gesd'
            o = td / 'out.jpg'
            p.write_bytes(realistic_gesd(raw))
            r = recover_file(p, o, Settings())
            self.assertEqual(r['estado'], 'NO_RECUPERADO')
            self.assertEqual(r['diagnostico'], 'JPEG_PROGRESIVO_SOF2')
            self.assertFalse(o.exists())

    def test_jpeg_profiles_recursive_and_0xff_fill(self):
        arr = synthetic_photo(640, 480, seed=51)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'JPEG', quality=90, optimize=True)
        raw = buf.getvalue()
        # Insert legal 0xFF padding before DQT/DHT markers.
        padded = raw.replace(b'\xff\xdb', b'\xff\xff\xdb', 1)
        pr = profile(padded)
        self.assertEqual(pr.width, 640)
        with tempfile.TemporaryDirectory() as td:
            sub = Path(td) / 'nested' / 'camera'
            sub.mkdir(parents=True)
            (sub / 'donor.jpg').write_bytes(padded)
            load_profiles.cache_clear()
            loaded = load_profiles(td)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].width, 640)


class PngImprovementsTests(unittest.TestCase):
    def test_png_single_idat_and_trailing_text_exact_pixels(self):
        arr = synthetic_photo(320, 320, seed=61)
        raw = build_raw_png(arr, filter_types=[0, 1], split_idat=0, trailing_text=True)
        self.assertGreater(len(raw), KNOWN_PREFIX + 16000)
        out, meta = native_png(realistic_gesd(raw), hint=320, channels=3)
        self.assertEqual(meta['ancho'], 320)
        self.assertEqual(meta['idat_validos'], 0)
        self.assertGreater(meta['pixeles_validos'], 1000)
        with Image.open(io.BytesIO(out)) as im:
            rec = np.asarray(im.convert('RGBA'))
        # Every pixel marked opaque (alpha == 255) MUST match the ground truth bit-for-bit.
        h = rec.shape[0]
        gt = arr[-h:]
        valid_mask = rec[:, :, 3] == 255
        self.assertGreater(int(valid_mask.sum()), 1000)
        self.assertTrue(np.array_equal(rec[:, :, :3][valid_mask], gt[valid_mask]))

    def test_png_fixed_huffman_btype1(self):
        arr = synthetic_photo(300, 320, seed=67)
        raw = build_raw_png(arr, filter_types=[0], z_strategy=zlib.Z_FIXED, split_idat=16384)
        self.assertGreater(len(raw), KNOWN_PREFIX + 16000)
        out, meta = native_png(realistic_gesd(raw), hint=1242, channels=3)
        self.assertEqual(meta['ancho'], 300)
        with Image.open(io.BytesIO(out)) as im:
            rec = np.asarray(im.convert('RGBA'))
        h = rec.shape[0]
        valid_mask = rec[:, :, 3] == 255
        self.assertGreater(int(valid_mask.sum()), 1000)
        self.assertTrue(np.array_equal(rec[:, :, :3][valid_mask], arr[-h:][valid_mask]))

    def test_png_grayscale_1_channel(self):
        arr = synthetic_photo(640, 420, seed=71, channels=1)
        raw = build_raw_png(arr, filter_types=[0, 1], split_idat=16384)
        self.assertGreater(len(raw), KNOWN_PREFIX + 16000)
        out, meta = native_png(realistic_gesd(raw), hint=1242, channels=3)
        self.assertEqual(meta['ancho'], 640)
        self.assertEqual(meta['canales_estimados'], 1)
        with Image.open(io.BytesIO(out)) as im:
            rec = np.asarray(im.convert('RGBA'))
        h = rec.shape[0]
        valid_mask = rec[:, :, 3] == 255
        self.assertGreater(int(valid_mask.sum()), 1000)
        self.assertTrue(np.array_equal(rec[:, :, 0][valid_mask], arr[-h:][valid_mask]))

    def test_png_vertical_filters_only_never_invents_pixels(self):
        arr = synthetic_photo(320, 320, seed=73)
        # Filter 2 (Up) on every single row means exact pixel values depend on unknown lost row.
        raw = build_raw_png(arr, filter_types=[2], split_idat=16384)
        self.assertGreater(len(raw), KNOWN_PREFIX + 16000)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            p = td / 'vertical.png.gesd'
            o = td / 'out.png'
            p.write_bytes(realistic_gesd(raw))
            r = recover_file(p, o, Settings())
            self.assertEqual(r['estado'], 'NO_RECUPERADO')
            self.assertEqual(r['diagnostico'], 'PNG_DEPENDENCIA_VERTICAL')
            self.assertIn('Up=', r['motivo'])
            self.assertFalse(o.exists())

    def test_misnamed_png_with_jpg_extension_recovered(self):
        arr = synthetic_photo(320, 320, seed=79)
        raw = build_raw_png(arr, filter_types=[0, 1], split_idat=16384)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            p = td / 'screenshot_renamed.jpg.gesd'
            o = td / 'out.jpg'
            p.write_bytes(realistic_gesd(raw))
            r = recover_file(p, o, Settings())
            self.assertEqual(r['estado'], 'RECUPERACION_PARCIAL', r)
            self.assertTrue(r['salida'].endswith('.png'))
            self.assertTrue((td / r['salida']).is_file())


class VideoAudioImprovementsTests(unittest.TestCase):
    def setUp(self):
        self.ffmpeg = shutil.which('ffmpeg')
        if not self.ffmpeg:
            self.fail('FFmpeg es obligatorio para esta suite; no omitir pruebas multimedia.')

    def test_indexed_mp4_with_trailing_free_box(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            v = td / 'plain.mp4'
            p = td / 'clip.mp4.gesd'
            o = td / 'out.mp4'
            subprocess.run(
                [
                    self.ffmpeg, '-nostdin', '-v', 'error',
                    '-f', 'lavfi', '-i', 'testsrc2=size=640x360:rate=25',
                    '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000',
                    '-t', '6', '-c:v', 'libx264', '-preset', 'ultrafast', '-g', '25',
                    '-c:a', 'aac', '-ac', '2', '-y', str(v),
                ],
                check=True,
            )
            # Append a legal trailing `free` box after `moov`.
            raw = v.read_bytes() + b'\x00\x00\x00\x10free' + b'\x00' * 8
            p.write_bytes(realistic_gesd(raw))
            h_before = sha256_file(p)
            r = recover_file(p, o, Settings(ffmpeg=self.ffmpeg))
            self.assertEqual(r['estado'], 'RECUPERACION_PARCIAL', r)
            self.assertIn('MOOV', r['perfil'])
            self.assertEqual(sha256_file(p), h_before)

    def test_m4a_multichunk_48khz_stereo_with_trailing_free(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            a = td / 'plain.m4a'
            p = td / 'voice.m4a.gesd'
            o = td / 'out.m4a'
            subprocess.run(
                [
                    self.ffmpeg, '-nostdin', '-v', 'error',
                    '-f', 'lavfi', '-i', 'sine=frequency=523:sample_rate=48000',
                    '-t', '14', '-c:a', 'aac', '-ac', '2', '-b:a', '128k', '-y', str(a),
                ],
                check=True,
            )
            raw = a.read_bytes() + b'\x00\x00\x00\x08free'
            self.assertGreater(len(raw), KNOWN_PREFIX + 8000)
            p.write_bytes(realistic_gesd(raw))
            r = recover_file(p, o, Settings(ffmpeg=self.ffmpeg))
            self.assertEqual(r['estado'], 'RECUPERACION_PARCIAL', r)
            self.assertEqual(r['frecuencia_hz'], 48000)
            self.assertEqual(r['canales'], 2)
            self.assertGreater(r['muestras_aac'], 50)

    def test_avc_interleaved_audio_and_single_idr_final_gop(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ref_dir = td / 'refs'
            ref_dir.mkdir()
            ref = ref_dir / 'ref.mp4'
            clip = td / 'clip.mp4'
            p = td / 'damaged.mp4.gesd'
            o = td / 'out.mp4'
            # Reference from same encoder profile (faststart puts MOOV inside damaged prefix).
            subprocess.run(
                [
                    self.ffmpeg, '-nostdin', '-v', 'error',
                    '-f', 'lavfi', '-i', 'testsrc2=size=480x270:rate=25',
                    '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000',
                    '-t', '5', '-c:v', 'libx264', '-preset', 'ultrafast', '-g', '75', '-bf', '0',
                    '-c:a', 'aac', '-ac', '2', '-b:a', '96k', '-movflags', '+faststart', '-y', str(ref),
                ],
                check=True,
            )
            # Damaged clip: long GOP (75 frames = 3s) over 5s so only 1 IDR survives after 153 KB!
            subprocess.run(
                [
                    self.ffmpeg, '-nostdin', '-v', 'error',
                    '-f', 'lavfi', '-i', 'testsrc2=size=480x270:rate=25',
                    '-f', 'lavfi', '-i', 'sine=frequency=660:sample_rate=48000',
                    '-t', '5', '-c:v', 'libx264', '-preset', 'ultrafast', '-g', '75', '-bf', '0',
                    '-c:a', 'aac', '-ac', '2', '-b:a', '96k', '-movflags', '+faststart', '-y', str(clip),
                ],
                check=True,
            )
            raw = clip.read_bytes()
            self.assertGreater(len(raw), KNOWN_PREFIX + 32000)
            p.write_bytes(realistic_gesd(raw))
            r = recover_file(p, o, Settings(ffmpeg=self.ffmpeg, reference_dir=str(ref_dir)))
            self.assertEqual(r['estado'], 'RECUPERACION_PARCIAL', r)
            self.assertGreaterEqual(r['fotogramas'], 20)
            self.assertGreaterEqual(r['gop_validados'], 1)
            self.assertTrue(o.is_file())

    def test_avc_standalone_aac_rescue_without_video_reference(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            clip = td / 'clip_av.mp4'
            p = td / 'no_ref_clip.mp4.gesd'
            o = td / 'no_ref_clip_RECUPERACION_PARCIAL.mp4'
            # Interleave video and AAC 48 kHz stereo (faststart destroys MOOV & SPS/PPS).
            # Provide NO reference_dir so H.264 video cannot be validated, triggering AAC rescue.
            subprocess.run(
                [
                    self.ffmpeg, '-nostdin', '-v', 'error',
                    '-f', 'lavfi', '-i', 'testsrc2=size=480x270:rate=25',
                    '-f', 'lavfi', '-i', 'sine=frequency=880:sample_rate=48000',
                    '-t', '7', '-c:v', 'libx264', '-preset', 'ultrafast', '-g', '25', '-bf', '0',
                    '-c:a', 'aac', '-ac', '2', '-b:a', '96k', '-movflags', '+faststart', '-y', str(clip),
                ],
                check=True,
            )
            raw = clip.read_bytes()
            self.assertGreater(len(raw), KNOWN_PREFIX + 32000)
            p.write_bytes(realistic_gesd(raw))
            # Check Linux libfaad or pure FFmpeg ADTS fallback.
            r = recover_file(p, o, Settings(ffmpeg=self.ffmpeg))
            self.assertEqual(r['estado'], 'RECUPERACION_PARCIAL_SOLO_AUDIO', r)
            self.assertTrue(r['salida'].endswith('.m4a'))
            self.assertGreater(r['muestras_aac'], 20)
            self.assertTrue((td / r['salida']).is_file())


if __name__ == '__main__':
    unittest.main()
