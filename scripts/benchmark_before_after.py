"""Real dual-version comparative benchmark on a reproducible synthetic JPEG & PNG corpus.

Eliminates hardcoded historical baselines: exports the reference baseline commit
(default: `origin/chatty/test-executable-mitigated`) into an isolated temporary
directory via `git archive`, generates a 100% synthetic `.gesd` corpus (zero private
photographs), and executes BOTH the baseline engine and the current working-tree
engine in separate Python subprocesses on the exact same input files.

Run from repository root:
    python3 scripts/benchmark_before_after.py
    python3 scripts/benchmark_before_after.py --baseline-ref origin/chatty/test-executable-mitigated --json
"""
import argparse
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))

from jpeg_recovery import Reader, header as jpeg_header
from png_recovery import KNOWN_PREFIX
from png_vertical_solver import reconstruct_estimated_up_boundary
from test_improvements import realistic_gesd, synthetic_photo
from test_research_improvements import encode_png_custom_filters, rich_scene

_SUBPROC_RUNNER = r"""
import json, sys, time
from pathlib import Path
repo_dir, files_json, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(repo_dir))
from engine import Settings, recover_file

cases = json.loads(files_json.read_text(encoding='utf-8'))
out = {}
for c in cases:
    inp = Path(c['path'])
    dst = out_dir / (c['scenario'] + c['out_ext'])
    t0 = time.perf_counter()
    try:
        res = recover_file(inp, dst, Settings())
    except Exception as exc:
        res = {'estado': 'ERROR', 'diagnostico': type(exc).__name__, 'error': str(exc)}
    dt = round(time.perf_counter() - t0, 2)
    out[c['scenario']] = {
        'estado': res.get('estado', 'ERROR'),
        'ancho': res.get('ancho'),
        'alto': res.get('alto', res.get('filas')),
        'diagnostico': res.get('diagnostico', ''),
        'perfil': res.get('perfil', ''),
        'metodo_geometria': res.get('metodo_geometria', ''),
        'pixeles_validos': res.get('pixeles_validos'),
        'alfa_asumido_opaco': res.get('alfa_asumido_opaco'),
        'escaneos_refinados': res.get('escaneos_refinados'),
        'out_path': str(dst) if dst.exists() else None,
        'seconds': dt,
    }
print(json.dumps(out))
"""


def export_git_ref(ref, dest_dir):
    proc = subprocess.run(
        ['git', 'archive', '--format=tar', ref],
        cwd=str(ROOT),
        check=True,
        capture_output=True,
    )
    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode='r:') as tf:
        tf.extractall(dest_dir, filter='data')


def run_engine_subprocess(repo_dir, cases, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / '_cases.json'
    manifest.write_text(
        json.dumps([{'scenario': c['scenario'], 'path': str(c['path']), 'out_ext': c['out_ext']} for c in cases]),
        encoding='utf-8',
    )
    proc = subprocess.run(
        [sys.executable, '-c', _SUBPROC_RUNNER, str(repo_dir), str(manifest), str(out_dir)],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)


def build_synthetic_corpus(td):
    """Build 100% synthetic reproducible corpus covering JPEG and PNG recovery regimes."""
    cases = []
    gt_pngs = {}

    # ---- JPEG CORPUS ----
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
        cases.append(dict(scenario=label, path=p, out_ext='.jpg', width_expected=1600, kind='jpeg_rec'))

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
    cases.append(dict(scenario='J3_zero_bit_pad_1280px', path=p, out_ext='.jpg', width_expected=1280, kind='jpeg_rec'))

    raw_e0 = bytes(raw2[:-2]) + b'\x00\xff\xd9'
    p = td / 'J4_extra_0x00.jpg.gesd'
    p.write_bytes(realistic_gesd(raw_e0))
    cases.append(dict(scenario='J4_trailing_0x00_1280px', path=p, out_ext='.jpg', width_expected=1280, kind='jpeg_rec'))

    arr3 = rich_scene(2400, 1800, seed=103)
    b3 = io.BytesIO()
    Image.fromarray(arr3).save(b3, 'JPEG', quality=88, subsampling=2, progressive=True, optimize=False)
    p = td / 'J5_prog_ah0.jpg.gesd'
    p.write_bytes(realistic_gesd(b3.getvalue()))
    cases.append(dict(scenario='J5_progressive_Ah0_2400px', path=p, out_ext='.jpg', width_expected=1200, kind='jpeg_rec'))

    b4 = io.BytesIO()
    Image.fromarray(arr2).save(b4, 'JPEG', quality=92, subsampling=2, progressive=True, optimize=False)
    p = td / 'J6_prog_ref_only.jpg.gesd'
    p.write_bytes(realistic_gesd(b4.getvalue()))
    cases.append(dict(scenario='J6_prog_refine_only', path=p, out_ext='.jpg', width_expected=None, kind='trap'))

    b5 = io.BytesIO()
    Image.fromarray(arr).save(b5, 'JPEG', quality=82, subsampling=2, optimize=True)
    p = td / 'J7_opt_no_donor.jpg.gesd'
    p.write_bytes(realistic_gesd(b5.getvalue()))
    cases.append(dict(scenario='J7_opt_DHT_unknown', path=p, out_ext='.jpg', width_expected=None, kind='trap'))

    rng = np.random.default_rng(777)
    fake_rnd = b'\xff\xd8\xff\xe0\x00' + rng.integers(0, 256, KNOWN_PREFIX + 40000, np.uint8).tobytes() + b'\xff\xd9'
    p = td / 'J8_random_trap.jpg.gesd'
    p.write_bytes(realistic_gesd(fake_rnd))
    cases.append(dict(scenario='J8_random_noise_trap', path=p, out_ext='.jpg', width_expected=None, kind='trap'))

    # Standard healthy JPEG regression control (baseline must also pass)
    p = td / 'J0_std_control_1280px.jpg.gesd'
    p.write_bytes(realistic_gesd(bytes(raw2)))
    cases.append(dict(scenario='J0_std_control_1280px', path=p, out_ext='.jpg', width_expected=1280, kind='jpeg_rec'))

    # ---- PNG CORPUS ----
    arr_p = rich_scene(480, 520, seed=201)
    arr_photo = synthetic_photo(480, 520, seed=201)
    for label, src_img, mode, kind in [
        ('P1_libpng_default', arr_p, 'libpng', 'png_rec'),
        ('P2_pure_Average_f3', arr_p, 'avg', 'png_rec'),
        ('P3_adaptive_vert_234', arr_photo, 'adaptive_vert', 'png_rec'),
        ('P4_pure_Up_Tier1', arr_photo, 'up', 'trap'),
    ]:
        if mode == 'libpng':
            bp = io.BytesIO()
            Image.fromarray(src_img).save(bp, 'PNG', compress_level=6)
            rawp = bp.getvalue()
        else:
            rawp = encode_png_custom_filters(src_img, mode)
        p = td / f'{label}.png.gesd'
        p.write_bytes(realistic_gesd(rawp))
        cases.append(dict(scenario=label, path=p, out_ext='.png', width_expected=480 if mode != 'up' else None, kind=kind))
        gt_pngs[label] = src_img

    rgb6 = synthetic_photo(420, 480, seed=205)
    rgba_p = np.concatenate([rgb6, np.full((480, 420, 1), 255, dtype=np.uint8)], axis=2)
    raw_rgba = encode_png_custom_filters(rgba_p, 'avg')
    p = td / 'P6_rgba_avg.png.gesd'
    p.write_bytes(realistic_gesd(raw_rgba))
    cases.append(dict(scenario='P6_RGBA_avg_exact_RGB', path=p, out_ext='.png', width_expected=420, kind='png_rec'))
    gt_pngs['P6_RGBA_avg_exact_RGB'] = rgb6

    arr_ui_small = rich_scene(480, 520, seed=302)
    raw_ui_small = encode_png_custom_filters(arr_ui_small, 'adaptive_vert')
    p = td / 'P7_ui_small_exact.png.gesd'
    p.write_bytes(realistic_gesd(raw_ui_small))
    cases.append(dict(scenario='P7_ui_vert_small_exact', path=p, out_ext='.png', width_expected=480, kind='png_rec'))
    gt_pngs['P7_ui_vert_small_exact'] = arr_ui_small

    return cases, gt_pngs, arr_photo


def verify_png_exact(out_path, gt_rgb):
    if not out_path or not Path(out_path).exists():
        return None
    with Image.open(out_path) as im:
        rec = np.asarray(im.convert('RGBA'))
    if rec.shape[1] != gt_rgb.shape[1] or rec.shape[0] > gt_rgb.shape[0]:
        return False
    gt = gt_rgb[-rec.shape[0]:]
    vm = rec[:, :, 3] == 255
    if not np.any(vm):
        return False
    return bool(np.array_equal(rec[:, :, :3][vm], gt[vm]))


def run_comparison(baseline_ref):
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        base_dir = td / 'baseline_repo'
        base_dir.mkdir()
        export_git_ref(baseline_ref, base_dir)

        corpus_dir = td / 'corpus'
        corpus_dir.mkdir()
        cases, gt_pngs, arr_photo = build_synthetic_corpus(corpus_dir)

        base_res = run_engine_subprocess(base_dir, cases, td / 'out_base')
        curr_res = run_engine_subprocess(ROOT, cases, td / 'out_curr')

        rows = []
        for c in cases:
            sc = c['scenario']
            b = base_res[sc]
            n = curr_res[sc]
            b_exact = verify_png_exact(b['out_path'], gt_pngs[sc]) if sc in gt_pngs else None
            n_exact = verify_png_exact(n['out_path'], gt_pngs[sc]) if sc in gt_pngs else None
            rows.append(dict(
                scenario=sc,
                kind=c['kind'],
                width_expected=c['width_expected'],
                baseline=dict(
                    estado=b['estado'],
                    ancho=b['ancho'],
                    diagnostico=b['diagnostico'],
                    pixeles_validos=b['pixeles_validos'],
                    bit_exact=b_exact,
                    seconds=b['seconds'],
                ),
                current=dict(
                    estado=n['estado'],
                    ancho=n['ancho'],
                    diagnostico=n['diagnostico'],
                    metodo_geometria=n['metodo_geometria'],
                    pixeles_validos=n['pixeles_validos'],
                    alfa_asumido_opaco=n['alfa_asumido_opaco'],
                    escaneos_refinados=n['escaneos_refinados'],
                    bit_exact=n_exact,
                    seconds=n['seconds'],
                ),
            ))

        # Explicit Tier-2 PNG Up evaluation (never part of baseline or Tier-1)
        raw_up = encode_png_custom_filters(arr_photo, 'up')
        t0 = time.perf_counter()
        out_u, meta_u = reconstruct_estimated_up_boundary(realistic_gesd(raw_up), hint=1242)
        dt_u = round(time.perf_counter() - t0, 2)
        with Image.open(io.BytesIO(out_u)) as im:
            rec_u = np.asarray(im.convert('RGBA'))
        gt_u = arr_photo[-rec_u.shape[0]:]
        msk = rec_u[:, :, 3] == 255
        corr_u = round(float(np.corrcoef(rec_u[:, :, :3][msk].ravel(), gt_u[msk].ravel())[0, 1]), 3)
        dy_u = round(float(np.corrcoef(
            np.diff(rec_u[:, :, :3].astype(float), axis=0)[:, msk[0], :].ravel(),
            np.diff(gt_u.astype(float), axis=0)[:, msk[0], :].ravel(),
        )[0, 1]), 3)
        rows.append(dict(
            scenario='P5_pure_Up_Tier2_AngSync',
            kind='png_tier2',
            width_expected=480,
            baseline=dict(estado=base_res['P4_pure_Up_Tier1']['estado'], ancho=None, diagnostico=base_res['P4_pure_Up_Tier1']['diagnostico'], pixeles_validos=None, bit_exact=None, seconds=base_res['P4_pure_Up_Tier1']['seconds']),
            current=dict(estado='TIER2_ESTIMADO', ancho=meta_u['ancho'], diagnostico=f'Corr={corr_u} dY={dy_u}', metodo_geometria='lanczos_angular_sync', pixeles_validos=None, alfa_asumido_opaco=None, escaneos_refinados=None, bit_exact=False, seconds=dt_u),
        ))
        return rows


def main():
    ap = argparse.ArgumentParser(description='Real dual-version comparative benchmark (baseline commit vs current HEAD).')
    ap.add_argument('--baseline-ref', default='origin/chatty/test-executable-mitigated', help='Git ref to benchmark as baseline.')
    ap.add_argument('--json', action='store_true', help='Print machine-readable JSON output.')
    args = ap.parse_args()
    rows = run_comparison(args.baseline_ref)
    if args.json:
        print(json.dumps({'baseline_ref': args.baseline_ref, 'rows': rows}, indent=2, ensure_ascii=False))
        return
    print(f"\nReal Dual-Version Benchmark: baseline={args.baseline_ref} vs current=WORKTREE")
    print(f"{'Scenario':<26} {'Baseline (real)':<26} {'Current (real)':<26} {'W_base/curr/exp':<16} {'Exact(B/C)':<11} {'Time(B/C)'}")
    print('=' * 124)
    for r in rows:
        b, n = r['baseline'], r['current']
        b_lbl = b['estado'] if b['estado'] == 'RECUPERACION_PARCIAL' else f"{b['estado'][:6]}:{b['diagnostico'][:17]}"
        n_lbl = n['estado'] if n['estado'] in ('RECUPERACION_PARCIAL', 'TIER2_ESTIMADO') else f"{n['estado'][:6]}:{n['diagnostico'][:17]}"
        w_str = f"{b['ancho'] or '-'}/{n['ancho'] or '-'}/{r['width_expected'] or '-'}"
        ex_str = f"{b['bit_exact'] if b['bit_exact'] is not None else '-'}/{n['bit_exact'] if n['bit_exact'] is not None else '-'}"
        t_str = f"{b['seconds']:.2f}s/{n['seconds']:.2f}s"
        print(f"{r['scenario']:<26} {b_lbl:<26} {n_lbl:<26} {w_str:<16} {ex_str:<11} {t_str}")


if __name__ == '__main__':
    main()
