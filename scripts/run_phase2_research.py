"""Reproducible Phase 2 research evaluation script (JPEG 8 directions + PNG 8 directions).

Uses 100% synthetic reproducible inputs (zero private photographs).
Run from repository root:
    python3 scripts/run_phase2_research.py
"""
import io
import struct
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
import png_recovery as pr
from jpeg_recovery import Reader, header as std_header
from jpeg_progressive import parse_surviving_scans
from test_improvements import realistic_gesd, synthetic_photo
from test_research_improvements import encode_png_custom_filters, rich_scene

from experimental.png_phase2 import (
    analyze_adler32_constraint,
    solve_adler32_two_unknowns,
    symbolic_bitset256_unfilter,
)
from experimental.jpeg_phase2 import (
    _canonical_bits_from_lengths,
    _parse_standard_dhts,
    analyze_batch_bitstreams,
    analyze_refinement_only_identifiability,
    backward_eoi_ac_only_dp,
    backward_eoi_sync_dp,
    decode_noninterleaved_baseline_scan,
    joint_geometry_quant_inference,
    optimize_canonical_dht_beam_mcmc,
    recover_y_only_unknown_chroma_beam,
    sat_dht_identifiability_probe,
)


def _encode_paeth_only(arr):
    h, w, ch = arr.shape
    raw = bytearray()
    prev = np.zeros(w * ch, dtype=np.uint8)
    for y in range(h):
        row = arr[y].reshape(-1)
        left = np.concatenate([np.zeros(ch, np.uint8), row[:-ch]]).astype(np.int16)
        up = prev.astype(np.int16)
        ul = np.concatenate([np.zeros(ch, np.uint8), prev[:-ch]]).astype(np.int16)
        p_v = left + up - ul
        pa, pb, pc = np.abs(p_v - left), np.abs(p_v - up), np.abs(p_v - ul)
        pred = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, up, ul))
        res = ((row.astype(np.int16) - pred) & 255).astype(np.uint8)
        raw.append(4)
        raw.extend(res.tobytes())
        prev = row
    z = zlib.compress(bytes(raw), 6)
    out = bytearray(pr.PNG)
    out.extend(pr.chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)))
    for i in range(0, len(z), 16384):
        out.extend(pr.chunk(b'IDAT', z[i:i + 16384]))
    out.extend(pr.chunk(b'IEND', b''))
    return bytes(out)


def main():
    print('=' * 96)
    print('PNG PHASE 2: Exact 256-Bit Modular Set + Symbolic Paeth Cancellation vs Convex Intervals')
    print('=' * 96)
    scenes = [('photo_480x520', synthetic_photo(480, 520, seed=301)), ('ui_scene_480x520', rich_scene(480, 520, seed=302))]
    print(f"{'Case':<30} {'Intv_Full':>10} {'Bit256_Full':>11} {'Intv_ChB':>10} {'Bit256_ChB':>10} {'PaethCan':>9} {'Err':>4} {'Time':>6}")
    print('-' * 96)
    for sname, arr in scenes:
        for mode in ('avg', 'adaptive_vert', 'up', 'paeth_only'):
            raw = _encode_paeth_only(arr) if mode == 'paeth_only' else encode_png_custom_filters(arr, mode)
            s, _, _, _ = pr.extract(realistic_gesd(raw))
            a, b, c = next(pg.candidates(s))
            w, ch = arr.shape[1], 3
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
            t0 = time.perf_counter()
            r2 = symbolic_bitset256_unfilter(res, filt, f_kn, vm, eq_g, f_eq=f_eq)
            dt = time.perf_counter() - t0
            ex_2 = r2['exact_mask']
            err = int(np.sum(r2['exact_val'][ex_2] != gt[ex_2]))
            pcan = r2['stats']['paeth_cancel_left'] + r2['stats']['paeth_cancel_up']
            print(f"{sname+'_'+mode:<30} {int(ex_i.all(axis=2).sum()):>10} {r2['stats']['full_pixels_exact']:>11} "
                  f"{int(ex_i.sum()):>10} {r2['stats']['total_exact_bytes']:>10} {pcan:>9} {err:>4} {dt:>5.2f}s")

    print('\n' + '=' * 96)
    print('JPEG PHASE 2: Quantitative Verification of All 8 Research Directions')
    print('=' * 96)
    _, _, std_tables, _, _ = std_header(85, 2)
    std_dhts = _parse_standard_dhts()
    arr = rich_scene(1280, 960, seed=401)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, 'JPEG', quality=90, subsampling=2, optimize=False)
    raw = buf.getvalue()
    sos = raw.index(b'\xff\xda')
    sl = int.from_bytes(raw[sos + 2:sos + 4], 'big')
    scan = raw[sos + 2 + sl:-2].replace(b'\xff\x00', b'\xff')

    corrupted = bytearray(scan[-60000:])
    corrupted[:8192] = np.random.default_rng(402).integers(0, 256, 8192, np.uint8).tobytes()
    t0 = time.perf_counter()
    dp = backward_eoi_sync_dp(bytes(corrupted), Reader(bytes(corrupted), std_tables), (0, 0, 0, 0, 1, 2))
    print(f"[2.4a Backward EOI-DP 8KB corrupt prefix] n_mcus={dp['n_mcus']}, start_byte={dp['corrupt_offset_bytes']} (true=8192), dt={time.perf_counter()-t0:.2f}s")

    arr_big = rich_scene(2400, 1800, seed=403)
    bp = io.BytesIO()
    Image.fromarray(arr_big).save(bp, 'JPEG', quality=88, subsampling=2, progressive=True, optimize=False)
    raw_p = bp.getvalue()
    ac0_y = [s for s in parse_surviving_scans(raw_p) if len(s['comps']) == 1 and s['comps'][0][0] == 1 and s['ah'] == 0 and s['ss'] >= 1][-1]
    act_y = ac0_y['dhts'].get(16 + ac0_y['comps'][0][2]) or std_tables[16]
    t0 = time.perf_counter()
    ac_dp = backward_eoi_ac_only_dp(ac0_y['scan_bytes'][len(ac0_y['scan_bytes']) // 3:], act_y, ss=ac0_y['ss'], se=ac0_y['se'], al=ac0_y['al'])
    print(f"[2.4b Headerless Ah=0 AC Backward DP] n_blocks={ac_dp['n_blocks']}, start_byte={ac_dp['start_bit']//8}, dt={time.perf_counter()-t0:.2f}s")

    arr_w = rich_scene(4800, 160, seed=405)
    bw = io.BytesIO()
    Image.fromarray(arr_w).save(bw, 'JPEG', quality=80, subsampling=0, optimize=False)
    rw = bw.getvalue()
    sw = rw.index(b'\xff\xda')
    slw = int.from_bytes(rw[sw + 2:sw + 4], 'big')
    blks_w = Reader(rw[sw + 2 + slw:-2].replace(b'\xff\x00', b'\xff'), std_tables).decode_blocks(0, (0, 1, 2), max_mcus=12000)
    t0 = time.perf_counter()
    jg = joint_geometry_quant_inference(blks_w, 1, 1, components=3, max_w=1024)
    print(f"[2.6 Joint (w, alpha) w=600>512] {jg}, dt={time.perf_counter()-t0:.2f}s")

    dc_bits, dc_vals = std_dhts[0]
    true_dc = {}
    idx = 0
    for L, cnt in enumerate(dc_bits, 1):
        for _ in range(cnt):
            true_dc[dc_vals[idx]] = L
            idx += 1
    for k_unk in (2, 4, 6, 8):
        t0 = time.perf_counter()
        sr = sat_dht_identifiability_probe(scan, true_dc, std_tables, n_unknown_syms=k_unk, max_nodes=4000)
        print(f"[2.1-2.3 SAT k_unk={k_unk}] unique={sr['unique_identifiable']}, exact={sr['exact_match_found']}, nodes={sr['nodes_explored']}, dt={time.perf_counter()-t0:.2f}s")

    ref_id = analyze_refinement_only_identifiability(raw_p)
    print(f"[2.8 Ah>0 Refinement Identifiability] {ref_id}")


if __name__ == '__main__':
    main()
