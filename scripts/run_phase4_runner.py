"""Unified P0 Phase 4 Research Runner (Synthetic Blind Evaluation + Optional Local Private Cohort).

Produces a single structured JSON summary containing:
- Environment metadata (git SHA, Python/Pillow/NumPy/zlib/open-source encoders, RNG seed, timings).
- Strict taxonomy separating:
    * `diagnostico`
    * `hipotesis_estructural`
    * `recuperacion_parcial_validada`
    * `copia_exacta`
- Strict separation between:
    * `tabla_verdadera_disponible` (searcher/verifier oracle control)
    * `ciego_sin_tabla` (true blind unseen-scene & unseen-encoder evaluation with Wilson 95% CIs)
- Optional `--private-dir` (strictly read-only; NEVER prints or stores private filenames,
  personal hashes, or images — outputs ONLY anonymized aggregate metrics!).

Run from repository root:
    python3 scripts/run_phase4_runner.py --out-json /tmp/phase4_report.json
    python3 scripts/run_phase4_runner.py --private-dir /path/to/local/gesd --out-json /tmp/phase4_priv.json
"""
import argparse
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import png_general as pg
import png_recovery as pr
from jpeg_recovery import find_eoi_candidates
from jpeg_progressive import parse_surviving_scans
from experimental.phase3.exact_eoi_dp import ExactEOI
from experimental.phase3.deflate_reverse import analyze_final_block_window_dependencies, parse_all_deflate_blocks
from experimental.phase3.jpeg_phase3_research import _generate_diverse_scene
from experimental.phase4.jpeg_dht_exact import (
    build_multi_encoder_dht_bank,
    encode_jpeg_with_encoder,
    evaluate_profile_with_diagnostics,
    extract_scan_and_gt,
    make_stuffed_random_noise,
    score_against_ground_truth,
    select_verified_hypothesis,
    wilson_ci_95,
)
from experimental.phase4.jpeg_classifier_calibrated import evaluate_calibrated_classifier_unseen_encoder
from experimental.phase4.deflate_phase4 import (
    ReverseDeflateEngineV4,
    _extract_raw_deflate_from_png,
    build_deflate_table_catalog,
    evaluate_deflate_catalog_on_stream,
    scan_preceding_blocks_v4,
    verify_replayed_png_hardened,
)


def _compile_if_needed(cpp_rel, out_so):
    if os.path.exists(out_so):
        return out_so
    cxx = shutil.which('c++') or shutil.which('g++')
    if not cxx:
        return None
    subprocess.run([cxx, '-O3', '-shared', '-fPIC', str(ROOT / cpp_rel), '-o', out_so], check=True)
    return out_so


def _git_sha():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=str(ROOT), text=True).strip()
    except Exception:
        return 'unknown'


def run_jpeg_blind_and_oracle_eval(eoi, seed=2026):
    """Run separated Oracle-In-Bank vs True-Blind (unseen scene & unseen encoder) JPEG evaluation."""
    t0 = time.perf_counter()
    bank = build_multi_encoder_dht_bank(
        encoders=('pillow_turbo', 'cjpeg9'),
        scene_seeds=(2000, 2001, 2002),
        qualities=(72, 82, 90),
        subsamplings=('420',),
    )
    rng = np.random.default_rng(seed)

    # 1) tabla_verdadera_disponible (searcher/verifier control: true optimized DHT IS in bank)
    oracle_cases = []
    for sd in (2000, 2001, 2002):
        arr = _generate_diverse_scene(960, 720, seed=sd)
        for enc in ('pillow_turbo', 'cjpeg9'):
            if enc == 'cjpeg9' and not shutil.which('cjpeg'):
                continue
            raw = encode_jpeg_with_encoder(arr, enc, quality=82, subsampling='420', optimize=True)
            for tsize in (8192, 32768):
                gt = extract_scan_and_gt(raw, tail_bytes=tsize)
                oracle_cases.append((f'oracle_{enc}_s{sd}_{tsize//1024}K', enc, tsize, gt, 60))

    oracle_acc = 0
    oracle_exact_coeff = 0
    oracle_geom_err = 0
    oracle_covs = []
    oracle_reasons = {}
    for _cid, _enc, _ts, gt, exp_w in oracle_cases:
        hyps = [evaluate_profile_with_diagnostics(gt['unstuffed'], eoi, prf) for prf in bank]
        win, status, _short = select_verified_hypothesis(hyps)
        oracle_reasons[status] = oracle_reasons.get(status, 0) + 1
        if win is not None:
            oracle_acc += 1
            sc = score_against_ground_truth(win, gt)
            oracle_covs.append(sc['exact_coeff_match_frac'])
            if sc['exact_coeff_match_frac'] >= 0.99:
                oracle_exact_coeff += 1
            if abs(win['w'] - exp_w) > 1:
                oracle_geom_err += 1

    # 2) ciego_sin_tabla (true blind: UNSEEN scenes + UNSEEN encoder `ffmpeg_mjpeg` + 4-12K / 32K / 72K + hard negatives)
    blind_opt_items = []
    blind_std_unseen_enc = []
    blind_neg_prog = []
    blind_neg_stuffed_noise = []

    for sd in (2100, 2101, 2102):
        arr = _generate_diverse_scene(1280, 960, seed=sd)
        for tsize in (8192, 32768, 73728):
            # Unseen scene + seen encoder optimize=True (true DHT NOT in bank)
            raw_o = encode_jpeg_with_encoder(arr, 'pillow_turbo', quality=82, subsampling='420', optimize=True)
            blind_opt_items.append(('pillow_turbo_opt_unseen_scene', tsize, extract_scan_and_gt(raw_o, tail_bytes=tsize), 80))
            # Unseen scene + UNSEEN encoder ffmpeg_mjpeg optimal & default!
            if shutil.which('ffmpeg'):
                raw_fo = encode_jpeg_with_encoder(arr, 'ffmpeg_mjpeg', quality=82, subsampling='420', optimize=True)
                blind_opt_items.append(('ffmpeg_mjpeg_opt_unseen_enc', tsize, extract_scan_and_gt(raw_fo, tail_bytes=tsize), 80))
                raw_fs = encode_jpeg_with_encoder(arr, 'ffmpeg_mjpeg', quality=82, subsampling='420', optimize=False)
                blind_std_unseen_enc.append(('ffmpeg_mjpeg_std_unseen_enc', tsize, extract_scan_and_gt(raw_fs, tail_bytes=tsize), 80))
            # Negative: progressive Ah=1->0 refinement tail
            raw_p = encode_jpeg_with_encoder(arr, 'pillow_turbo', quality=82, subsampling='420', optimize=True, progressive=True)
            refs = [s for s in parse_surviving_scans(raw_p) if len(s['comps']) == 1 and s['ah'] > 0 and s['al'] == 0]
            if refs:
                blind_neg_prog.append(('prog_refine', tsize, refs[-1]['scan_bytes'].replace(b'\xff\x00', b'\xff')[-tsize:]))
            # Negative: byte-stuffed random noise!
            _, un_sn = make_stuffed_random_noise(tsize, seed=int(rng.integers(1, 10**7)), ff00_per_kb=4.0)
            blind_neg_stuffed_noise.append(('stuffed_noise', tsize, un_sn))

    def _eval_group(items, is_gt_tuple=True, exp_true_recoverable=False):
        n = len(items)
        acc = 0
        exact_c = 0
        geom_err = 0
        short_diag_n = 0
        reasons = {}
        for item in items:
            if is_gt_tuple:
                _lbl, _ts, gt, exp_w = item
                un = gt['unstuffed']
            else:
                _lbl, _ts, un = item
                gt, exp_w = None, None
            hyps = [evaluate_profile_with_diagnostics(un, eoi, prf) for prf in bank]
            win, status, short_d = select_verified_hypothesis(hyps)
            reasons[status] = reasons.get(status, 0) + 1
            if short_d:
                short_diag_n += 1
            if win is not None:
                acc += 1
                if gt is not None:
                    sc = score_against_ground_truth(win, gt)
                    if sc['exact_coeff_match_frac'] >= 0.99:
                        exact_c += 1
                    if exp_w is not None and abs(win['w'] - exp_w) > 1:
                        geom_err += 1
        return dict(
            n=n,
            accepted=acc,
            accepted_rate=round(acc / max(n, 1), 4),
            accepted_wilson_95ci=list(wilson_ci_95(acc, n)),
            abstention_rate=round((n - acc) / max(n, 1), 4),
            exact_coeff_matches=exact_c if is_gt_tuple else None,
            geometry_errors=geom_err if is_gt_tuple else None,
            files_with_short_diagnostics=short_diag_n,
            reasons=reasons,
        )

    res = dict(
        bank_size_deduplicated=len(bank),
        bank_encoders=sorted(set(p.encoder for p in bank)),
        tabla_verdadera_disponible=dict(
            n=len(oracle_cases),
            accepted=oracle_acc,
            sensitivity=round(oracle_acc / max(len(oracle_cases), 1), 4),
            sensitivity_wilson_95ci=list(wilson_ci_95(oracle_acc, len(oracle_cases))),
            exact_coeff_verified=oracle_exact_coeff,
            mean_coeff_coverage=round(float(np.mean(oracle_covs)) if oracle_covs else 0.0, 4),
            geometry_errors=oracle_geom_err,
            reasons=oracle_reasons,
        ),
        ciego_sin_tabla=dict(
            unseen_encoder_std_in_annexK=_eval_group(blind_std_unseen_enc, is_gt_tuple=True),
            unseen_scene_and_encoder_opt_not_in_bank=_eval_group(blind_opt_items, is_gt_tuple=True),
            negative_progressive_refine=_eval_group(blind_neg_prog, is_gt_tuple=False),
            negative_stuffed_random_noise=_eval_group(blind_neg_stuffed_noise, is_gt_tuple=False),
        ),
        seconds=round(time.perf_counter() - t0, 2),
    )
    return res


def run_png_phase4_eval(def_eng):
    """Run separated positive-control (known previous table) vs blind (table NOT in catalog) PNG eval."""
    t0 = time.perf_counter()
    catalog = build_deflate_table_catalog(scene_seeds=(4000, 4001), include_ffmpeg=True)

    # Positive control: true previous table added to catalog (searcher + gate verification)
    arr_pos = _generate_diverse_scene(720, 960, seed=4101)
    bp = io.BytesIO()
    Image.fromarray(arr_pos).save(bp, 'PNG', compress_level=6)
    rd_pos = _extract_raw_deflate_from_png(bp.getvalue())
    blks_pos = parse_all_deflate_blocks(rd_pos)
    b_prev, b_last = blks_pos[-2], blks_pos[-1]
    cut_p = (b_prev['start_bit'] // 8) + 1500
    surv_pos = rd_pos[cut_p:]
    b_end_pos = b_last['start_bit'] - cut_p * 8

    cat_with_true = list(catalog) + [dict(table_id='TRUE_K1_ORACLE', lit_lens=list(b_prev['lit_lens']), dist_lens=list(b_prev['dist_lens']))]
    pos_eval = evaluate_deflate_catalog_on_stream(surv_pos, b_end_pos, def_eng, cat_with_true)
    blind_eval = evaluate_deflate_catalog_on_stream(surv_pos, b_end_pos, def_eng, catalog)

    # Verify hardened gate explicitly rejects artificial all-zero rows trap
    zero_rows = bytes(720 * 3 + 1) * 30
    zero_gate = verify_replayed_png_hardened(zero_rows, zero_rows, zero_rows, k1_len=(720 * 3 + 1) * 15, candidate_geometries=[(720, 3)])

    # Scanner verification on intact multi-block chain preceding anchor
    cut_chain = (blks_pos[-3]['start_bit'] // 8)
    surv_chain = rd_pos[cut_chain:]
    b_end_chain = b_last['start_bit'] - cut_chain * 8
    scan_chain = scan_preceding_blocks_v4(surv_chain, b_end_chain // 8, b_end_chain % 8)

    return dict(
        catalog_size_deduplicated=len(catalog),
        tabla_previa_verdadera=pos_eval,
        ciego_sin_tabla=blind_eval,
        artificial_all_zero_trap_rejected=(not zero_gate['passed']),
        artificial_all_zero_trap_reason=zero_gate['reason'],
        multi_block_chain_scanner_test=dict(
            chains_reaching_anchor=scan_chain['chains_reaching_anchor'],
            best_chain_len=len(scan_chain['best_chain_to_anchor']) if scan_chain['best_chain_to_anchor'] else 0,
        ),
        seconds=round(time.perf_counter() - t0, 2),
    )


def run_optional_private_dir_anonymized(private_dir, eoi, def_eng, clf):
    """Read-only anonymized aggregate diagnostics on a local private folder (ZERO private leaks!)."""
    import engine as eng_mod

    pdir = Path(private_dir)
    if not pdir.is_dir():
        return dict(error='private_dir_not_found')
    jpeg_diag_counts = {}
    jpeg_bank_accepted = 0
    jpeg_short_diag_files = 0
    jpeg_total = 0
    png_summaries = []
    bank = build_multi_encoder_dht_bank(encoders=('pillow_turbo', 'cjpeg9'), scene_seeds=(2000, 2001, 2002), qualities=(72, 82, 90))
    cat = build_deflate_table_catalog(scene_seeds=(4000, 4001), include_ffmpeg=True)

    for fp in eng_mod.collect(pdir):
        mn = eng_mod.media_name(fp)
        if mn is None:
            continue
        _stem, ext = mn
        blob = fp.read_bytes()
        if len(blob) <= pr.KNOWN_PREFIX + pr.FOOTER + 64:
            continue
        if ext in ('jpg', 'jpeg'):
            jpeg_total += 1
            payload = blob[:-pr.FOOTER]
            try:
                eois = find_eoi_candidates(payload)
            except Exception:
                jpeg_diag_counts['NO_EOI'] = jpeg_diag_counts.get('NO_EOI', 0) + 1
                continue
            raw_tail = payload[pr.KNOWN_PREFIX:eois[0]]
            pred = clf.predict_one(raw_tail)
            lbl = pred['predicted_class']
            jpeg_diag_counts[lbl] = jpeg_diag_counts.get(lbl, 0) + 1
            unstuffed = raw_tail.replace(b'\xff\x00', b'\xff')
            if eoi is not None and 64 <= len(unstuffed) <= 1024 * 1024:
                hyps = [evaluate_profile_with_diagnostics(unstuffed, eoi, prf) for prf in bank]
                win, _st, short_d = select_verified_hypothesis(hyps)
                if short_d:
                    jpeg_short_diag_files += 1
                if win is not None:
                    jpeg_bank_accepted += 1
        elif ext == 'png':
            try:
                stream, idat_cnt, pref_len, _first = pr.extract(blob)
            except Exception:
                continue
            # Find first accepted final block anchor cleanly
            anchor = None
            for bit in range(8):
                s = pg._shift_numpy(stream, bit)
                view = memoryview(s)
                for i in range(len(s) - 4):
                    if not pr.header_candidate(s, i, allow_fixed=False):
                        continue
                    if ((s[i] >> 1) & 3) == 0 and bit:
                        continue
                    a = pr.inflate_candidate(view, i, bit, pg.DICT_LO, 64 * 1024 * 1024)
                    if a is not None:
                        anchor = (i, bit)
                        break
                if anchor is not None:
                    break
            if anchor is not None:
                sc4 = scan_preceding_blocks_v4(stream, anchor[0], anchor[1])
                wdep = analyze_final_block_window_dependencies(stream, anchor[0], anchor[1])
                ceval = evaluate_deflate_catalog_on_stream(stream, anchor[0] * 8 + anchor[1], def_eng, cat)
                png_summaries.append(dict(
                    compressed_bytes=len(stream),
                    anchor_bit=anchor[0] * 8 + anchor[1],
                    chains_reaching_anchor=sc4['chains_reaching_anchor'],
                    verified_idat_in_prefix=len(sc4['verified_idat_chunks']),
                    casual_idat_in_prefix=len(sc4['casual_idat_offsets']),
                    direct_cross_window_refs=wdep['direct_cross_window_refs'] if wdep else None,
                    window_bytes_needed=wdep['window_bytes_needed'] if wdep else None,
                    catalog_accepted=ceval['accepted'],
                    catalog_reason=ceval['reason'],
                ))
    return dict(
        note='Agregado 100% anonimizado: sin nombres de archivo, hashes ni imagenes privadas.',
        jpeg_total_analizados=jpeg_total,
        jpeg_diagnostico_calibrado=jpeg_diag_counts,
        jpeg_hipotesis_banco_aceptadas=jpeg_bank_accepted,
        jpeg_con_diagnostico_corto=jpeg_short_diag_files,
        png_resumenes_anonimizados=png_summaries,
    )


def main():
    ap = argparse.ArgumentParser(description='Unified Phase 4 reproducible research runner.')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--private-dir', default=None, help='Optional local private .gesd directory (read-only, anonymized output only).')
    ap.add_argument('--out-json', default=None, help='Optional path to write full JSON output.')
    args = ap.parse_args()

    t_all = time.perf_counter()
    eoi_so = os.getenv('OLIMPO_EOI_LIB') or _compile_if_needed('experimental/phase3/exact_eoi_dp.cpp', '/tmp/exact_eoi_dp.so')
    def_so = os.getenv('OLIMPO_DEFLATE_V4_LIB') or _compile_if_needed('experimental/phase4/deflate_reverse_v4.cpp', '/tmp/deflate_reverse_v4.so')
    eoi = ExactEOI(eoi_so) if eoi_so else None
    def_eng = ReverseDeflateEngineV4(def_so)

    clf_eval = evaluate_calibrated_classifier_unseen_encoder(seed=args.seed)
    clf_obj = clf_eval.pop('classifier')
    jpeg_eval = run_jpeg_blind_and_oracle_eval(eoi, seed=args.seed) if eoi else dict(skipped='no_cxx_compiler')
    png_eval = run_png_phase4_eval(def_eng)

    report = dict(
        environment=dict(
            git_commit=_git_sha(),
            platform=platform.platform(),
            python=platform.python_version(),
            pillow=Image.__version__,
            numpy=np.__version__,
            zlib=zlib.ZLIB_VERSION,
            encoders=dict(
                pillow_turbo=True,
                cjpeg=bool(shutil.which('cjpeg')),
                ffmpeg=bool(shutil.which('ffmpeg')),
                optipng=bool(shutil.which('optipng')),
            ),
            seed=args.seed,
        ),
        taxonomy_legend=dict(
            diagnostico='Orientacion probabilistica o estructural no concluyente (nunca prueba origen).',
            hipotesis_estructural='Modelo candidato con sincronizacion/geometria compatible pendiente de equivalencia.',
            recuperacion_parcial_validada='Coeficientes/pixeles originales demostrados con 0 divergencia verificada.',
            copia_exacta='Respaldo integro verificado bit a bit (fuera del alcance de reconstruccion de sufijo).',
        ),
        jpeg_blind_and_oracle=jpeg_eval,
        jpeg_calibrated_classifier=clf_eval,
        png_reverse_deflate_v4=png_eval,
        total_seconds=round(time.perf_counter() - t_all, 2),
    )
    if args.private_dir:
        report['private_cohort_anonymized'] = run_optional_private_dir_anonymized(args.private_dir, eoi, def_eng, clf_obj)

    txt = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out_json:
        Path(args.out_json).write_text(txt, encoding='utf-8')
        print(f'Wrote Phase 4 JSON report to {args.out_json} ({report["total_seconds"]}s)')
    else:
        print(txt)


if __name__ == '__main__':
    main()
