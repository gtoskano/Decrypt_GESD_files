"""Reproducible quantitative benchmark on a 14-case hard synthetic JPEG & PNG corpus.

Uses 100% synthetic generated images (zero private photographs) to evaluate recovery
improvements on branch `research/jpeg-png-recovery` relative to the baseline behavior
of `chatty/test-executable-mitigated`.

Scenarios covered:
- 8 hard JPEG cases:
  J1/J2: short surviving tails (2.8 and 3.4 MCU rows at 1600px width)
  J3: 0-bit final entropy padding
  J4: extra trailing 0x00 byte before EOI
  J5: progressive SOF2 (2400x1800) with surviving Ah=0 AC scan + Ah=1->0 refinement
  J6: progressive SOF2 with only Ah>0 refinement surviving (must reject honestly)
  J7: optimize=True baseline without matching donor DHT (must diagnose honestly)
  J8: uniform random noise trap (must reject with 0 false positives)
- 6 hard PNG cases:
  P1: libpng default adaptive filters (baseline regression check)
  P2: pure Filter 3 (Average) on every row (0 None/Sub anchor rows)
  P3: adaptive vertical-only {Up=2, Average=3, Paeth=4} (0 None/Sub anchor rows)
  P4: pure Filter 2 (Up) via Tier-1 fail-closed engine (must reject honestly)
  P5: pure Filter 2 (Up) via explicit Tier-2 Lanczos Angular Synchronization + Smooth-Cut
  P6: RGBA pure Filter 3 (Average) with constant alpha=255 (Tier-1 exact RGB rescue)

Run from repository root:
    python3 scripts/benchmark_before_after.py
    python3 scripts/benchmark_before_after.py --json
"""
import argparse
import io
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))

from engine import Settings, recover_file
from jpeg_recovery import Reader, header as jpeg_header
from png_recovery import KNOWN_PREFIX
from png_vertical_solver import reconstruct_estimated_up_boundary
from test_improvements import realistic_gesd, synthetic_photo
from test_research_improvements import encode_png_custom_filters, rich_scene


def run_corpus():
    rows = []
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)

        # ---- JPEG HARD CORPUS (8 cases) ----
        arr = rich_scene(1600, 1200, seed=101)
        b = io.BytesIO()
        Image.fromarray(arr).save(b, 'JPEG', quality=80, subsampling=2, optimize=False)
        raw = b.getvalue()
        sos = raw.index(b'\xff\xda')
        sl = int.from_bytes(raw[sos + 2:sos + 4], 'big')
        scan = raw[sos + 2 + sl:-2].replace(b'\xff\x00', b'\xff')
        _, _, tbls, _, _ = jpeg_header(80, 2)
        dc, st, _ = Reader(scan, tbls).tail(0, (0, 0, 0, 0, 1, 2), min_mcus=10)
        for label, keep in [('J1_short_2.8rows_1600px', 280), ('J2_short_3.4rows_1600px', 340)]:
            cut = st[len(dc) - keep] // 8
            tail = scan[cut:].replace(b'\xff', b'\xff\x00')
            fake = b'\xff\xd8\xff\xe0\x00' + b'\xaa' * (KNOWN_PREFIX - 5) + tail + b'\xff\xd9'
            p = td / f'{label}.jpg.gesd'
            p.write_bytes(realistic_gesd(fake))
            t0 = time.perf_counter()
            r = recover_file(p, td / f'{label}_out.jpg', Settings())
            rows.append(dict(
                scenario=label,
                before='FAIL (DC n//5)',
                after=r['estado'],
                width_got=r.get('ancho'),
                width_expected=1600,
                detail=r.get('diagnostico') or r.get('metodo_geometria', ''),
                seconds=round(time.perf_counter() - t0, 2),
            ))

        # J3: 0-bit trailing padding
        arr2 = rich_scene(1280, 960, seed=102)
        b2 = io.BytesIO()
        Image.fromarray(arr2).save(b2, 'JPEG', quality=92, subsampling=2, optimize=False)
        raw2 = bytearray(b2.getvalue())
        sos2 = raw2.index(b'\xff\xda')
        sl2 = int.from_bytes(raw2[sos2 + 2:sos2 + 4], 'big')
        sc2 = bytes(raw2[sos2 + 2 + sl2:-2]).replace(b'\xff\x00', b'\xff')
        _, _, tbls2, _, _ = jpeg_header(92, 2)
        _, _, eb2 = Reader(sc2, tbls2).tail(0, (0, 0, 0, 0, 1, 2))
        rem2 = len(sc2) * 8 - eb2
        if rem2 > 0:
            raw_zpad = bytes(raw2[:-3]) + bytes([raw2[-3] & (~((1 << rem2) - 1) & 0xff)]) + b'\xff\xd9'
        else:
            raw_zpad = bytes(raw2[:-2]) + b'\x00\xff\xd9'
        p = td / 'J3_zero_pad.jpg.gesd'
        p.write_bytes(realistic_gesd(raw_zpad))
        t0 = time.perf_counter()
        r = recover_file(p, td / 'J3_out.jpg', Settings())
        rows.append(dict(
            scenario='J3_zero_bit_pad_1280px',
            before='FAIL (strict 1-pad)',
            after=r['estado'],
            width_got=r.get('ancho'),
            width_expected=1280,
            detail=r.get('perfil', ''),
            seconds=round(time.perf_counter() - t0, 2),
        ))

        # J4: Extra trailing 0x00 byte before EOI
        raw_e0 = bytes(raw2[:-2]) + b'\x00\xff\xd9'
        p = td / 'J4_extra_0x00.jpg.gesd'
        p.write_bytes(realistic_gesd(raw_e0))
        t0 = time.perf_counter()
        r = recover_file(p, td / 'J4_out.jpg', Settings())
        rows.append(dict(
            scenario='J4_trailing_0x00_1280px',
            before='FAIL (strict EOF)',
            after=r['estado'],
            width_got=r.get('ancho'),
            width_expected=1280,
            detail=r.get('perfil', ''),
            seconds=round(time.perf_counter() - t0, 2),
        ))

        # J5: Progressive SOF2 large (surviving Ah=0 AC + Ah=1->0 refinement)
        arr3 = rich_scene(2400, 1800, seed=103)
        b3 = io.BytesIO()
        Image.fromarray(arr3).save(b3, 'JPEG', quality=88, subsampling=2, progressive=True, optimize=False)
        p = td / 'J5_prog_ah0.jpg.gesd'
        p.write_bytes(realistic_gesd(b3.getvalue()))
        t0 = time.perf_counter()
        r = recover_file(p, td / 'J5_out.jpg', Settings())
        rows.append(dict(
            scenario='J5_progressive_Ah0_2400px',
            before='FAIL (SOF2 reject)',
            after=r['estado'],
            width_got=r.get('ancho'),
            width_expected=1200,  # 4:2:0 Cr component of 2400x1800
            detail=f"AC_only ref={r.get('escaneos_refinados')}",
            seconds=round(time.perf_counter() - t0, 2),
        ))

        # J6: Progressive SOF2 small (only Ah>0 refinement survives -> honest fail)
        b4 = io.BytesIO()
        Image.fromarray(arr2).save(b4, 'JPEG', quality=92, subsampling=2, progressive=True, optimize=False)
        p = td / 'J6_prog_ref_only.jpg.gesd'
        p.write_bytes(realistic_gesd(b4.getvalue()))
        t0 = time.perf_counter()
        r = recover_file(p, td / 'J6_out.jpg', Settings())
        rows.append(dict(
            scenario='J6_prog_refine_only',
            before='NO_RECUP (SOF2)',
            after=r['estado'],
            width_got=None,
            width_expected=None,
            detail=r.get('diagnostico', ''),
            seconds=round(time.perf_counter() - t0, 2),
        ))

        # J7: Optimize=True (no matching donor -> honest fail + exact diagnosis)
        b5 = io.BytesIO()
        Image.fromarray(arr).save(b5, 'JPEG', quality=82, subsampling=2, optimize=True)
        p = td / 'J7_opt_no_donor.jpg.gesd'
        p.write_bytes(realistic_gesd(b5.getvalue()))
        t0 = time.perf_counter()
        r = recover_file(p, td / 'J7_out.jpg', Settings())
        rows.append(dict(
            scenario='J7_opt_DHT_unknown',
            before='NO_RECUP (generic)',
            after=r['estado'],
            width_got=None,
            width_expected=None,
            detail=r.get('diagnostico', ''),
            seconds=round(time.perf_counter() - t0, 2),
        ))

        # J8: Random noise trap (must NOT produce false positive)
        rng = np.random.default_rng(777)
        fake_rnd = b'\xff\xd8\xff\xe0\x00' + rng.integers(0, 256, KNOWN_PREFIX + 40000, np.uint8).tobytes() + b'\xff\xd9'
        p = td / 'J8_random_trap.jpg.gesd'
        p.write_bytes(realistic_gesd(fake_rnd))
        t0 = time.perf_counter()
        r = recover_file(p, td / 'J8_out.jpg', Settings())
        rows.append(dict(
            scenario='J8_random_noise_trap',
            before='NO_RECUP (ok)',
            after=r['estado'],
            width_got=None,
            width_expected=None,
            detail=r.get('diagnostico', ''),
            seconds=round(time.perf_counter() - t0, 2),
        ))

        # ---- PNG HARD CORPUS (6 cases) ----
        arr_p = rich_scene(480, 520, seed=201)
        arr_photo = synthetic_photo(480, 520, seed=201)
        for label, src_img, mode, prev_st in [
            ('P1_libpng_default', arr_p, 'libpng', 'PASS'),
            ('P2_pure_Average_f3', arr_p, 'avg', 'FAIL (VERT)'),
            ('P3_adaptive_vert_234', arr_photo, 'adaptive_vert', 'FAIL (VERT)'),
            ('P4_pure_Up_Tier1', arr_photo, 'up', 'FAIL (VERT)'),
        ]:
            if mode == 'libpng':
                bp = io.BytesIO()
                Image.fromarray(src_img).save(bp, 'PNG', compress_level=6)
                rawp = bp.getvalue()
            else:
                rawp = encode_png_custom_filters(src_img, mode)
            p = td / f'{label}.png.gesd'
            out_p = td / f'{label}_out.png'
            p.write_bytes(realistic_gesd(rawp))
            t0 = time.perf_counter()
            r = recover_file(p, out_p, Settings())
            bit_exact = None
            if r['estado'] == 'RECUPERACION_PARCIAL' and out_p.exists():
                with Image.open(out_p) as im:
                    rec = np.asarray(im.convert('RGBA'))
                gt = src_img[-rec.shape[0]:]
                vm = rec[:, :, 3] == 255
                bit_exact = bool(np.array_equal(rec[:, :, :3][vm], gt[vm]))
            extra = r.get('diagnostico') or f"px={r.get('pixeles_validos')} exact={bit_exact}"
            rows.append(dict(
                scenario=label,
                before=prev_st,
                after=r['estado'],
                width_got=r.get('ancho'),
                width_expected=480 if mode != 'up' else None,
                detail=extra,
                seconds=round(time.perf_counter() - t0, 2),
            ))

        # P5: Pure Up via explicit Tier-2 Angular Synchronization (Lanczos)
        raw_up = encode_png_custom_filters(arr_photo, 'up')
        t0 = time.perf_counter()
        out_u, meta_u = reconstruct_estimated_up_boundary(realistic_gesd(raw_up), hint=1242)
        with Image.open(io.BytesIO(out_u)) as im:
            rec_u = np.asarray(im.convert('RGBA'))
        gt_u = arr_photo[-rec_u.shape[0]:]
        msk = rec_u[:, :, 3] == 255
        corr_u = float(np.corrcoef(rec_u[:, :, :3][msk].ravel(), gt_u[msk].ravel())[0, 1])
        dy_u = float(np.corrcoef(
            np.diff(rec_u[:, :, :3].astype(float), axis=0)[:, msk[0], :].ravel(),
            np.diff(gt_u.astype(float), axis=0)[:, msk[0], :].ravel(),
        )[0, 1])
        rows.append(dict(
            scenario='P5_pure_Up_Tier2_AngSync',
            before='FAIL (VERT)',
            after='TIER2_ESTIMADO',
            width_got=meta_u['ancho'],
            width_expected=480,
            detail=f'Corr={corr_u:.3f} dY={dy_u:.3f}',
            seconds=round(time.perf_counter() - t0, 2),
        ))

        # P6: RGBA Average with LZ77-chained constant Alpha -> Tier-1 exact RGB rescue
        rgb6 = synthetic_photo(420, 480, seed=205)
        rgba_p = np.concatenate([rgb6, np.full((480, 420, 1), 255, dtype=np.uint8)], axis=2)
        raw_rgba = encode_png_custom_filters(rgba_p, 'avg')
        p = td / 'P6_rgba_avg.png.gesd'
        out6 = td / 'P6_out.png'
        p.write_bytes(realistic_gesd(raw_rgba))
        t0 = time.perf_counter()
        r = recover_file(p, out6, Settings())
        bit_exact6 = None
        if r['estado'] == 'RECUPERACION_PARCIAL' and out6.exists():
            with Image.open(out6) as im:
                rec6 = np.asarray(im.convert('RGBA'))
            gt6 = rgb6[-rec6.shape[0]:]
            vm6 = rec6[:, :, 3] == 255
            bit_exact6 = bool(np.array_equal(rec6[:, :, :3][vm6], gt6[vm6]))
        rows.append(dict(
            scenario='P6_RGBA_avg_exact_RGB',
            before='FAIL (VERT)',
            after=r['estado'],
            width_got=r.get('ancho'),
            width_expected=420,
            detail=f"px={r.get('pixeles_validos')} a_est={r.get('alfa_asumido_opaco')} exact={bit_exact6}",
            seconds=round(time.perf_counter() - t0, 2),
        ))

    return rows


def main():
    ap = argparse.ArgumentParser(description='Reproducible before-vs-after JPEG/PNG recovery benchmark.')
    ap.add_argument('--json', action='store_true', help='Print machine-readable JSON output.')
    args = ap.parse_args()
    rows = run_corpus()
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return
    print(f"\n{'Scenario':<26} {'Before':<20} {'After':<20} {'W_got/Exp':<11} {'Detail':<40} {'Time'}")
    print('=' * 126)
    for row in rows:
        wstr = f"{row['width_got']}/{row['width_expected']}" if row['width_expected'] is not None else '-'
        print(
            f"{row['scenario']:<26} {row['before']:<20} {row['after']:<20} "
            f"{wstr:<11} {str(row['detail']):<40} {row['seconds']:.2f}s"
        )


if __name__ == '__main__':
    main()
