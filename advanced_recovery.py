"""Integrated Phase 3/4 advanced recovery bridge for Olimpo Recovery Beta.

Operates strictly on intact surviving GESD suffixes (never decrypts the encrypted
153,605-byte prefix and never modifies original files):
- JPEG: Native C++ exact EOI-DP (`exact_eoi_dp.dll`/`.so`) + exact CanonicalDHT
  preservation (`BITS` + ordered `HUFFVAL`), strict AC/DC coefficient-equivalence
  gating across all accepted models, explicit separation between preserved original
  coefficients and estimated parameters (quantization, geometry, initial DC),
  and OOD-calibrated suffix diagnostics.
- PNG: Complete preceding-block scanner (`BTYPE=0/1/2` chaining + CRC-verified IDAT),
  native C++ hardened Reverse DEFLATE (`deflate_reverse_v4.dll`/`.so` with pure-Python
  exact parity fallback), exact per-byte LZ77 provenance tracking, multi-evidence
  verification gate, and strict pixel-value + validity-mask equivalence comparison
  across competing hypotheses (never equating reconstructions by dimensions alone).
"""
from functools import lru_cache
import io
import os
from pathlib import Path
import sys
import time
import zlib

import numpy as np
from PIL import Image

import png_general as pg
import png_recovery as pr
from jpeg_recovery import (
    Reader,
    _patch_sos_tables,
    find_eoi_candidates,
    header as std_header,
    write_bits,
)
from experimental.phase3.exact_eoi_dp import ExactEOI
from experimental.phase3.deflate_reverse import (
    analyze_final_block_window_dependencies,
    parse_all_deflate_blocks,
)
from experimental.phase3.jpeg_phase3_research import _generate_diverse_scene
from experimental.phase4.jpeg_dht_exact import (
    encode_jpeg_with_encoder,
    evaluate_profile_with_diagnostics,
    parse_exact_jpeg_profile,
    select_verified_hypothesis,
)
from experimental.phase4.jpeg_classifier_calibrated import (
    CalibratedSuffixClassifier,
    _sample_cohort,
)
from experimental.phase4.deflate_phase4 import (
    ReverseDeflateEngineV4,
    _extract_raw_deflate_from_png,
    build_deflate_table_catalog,
    scan_preceding_blocks_v4,
    verify_replayed_png_hardened,
)


def find_native_lib(base_name, env_var=None):
    """Locate a compiled native C++ shared library (.dll on Windows, .so on Linux)."""
    if env_var:
        env_path = os.getenv(env_var, '').strip()
        if env_path and Path(env_path).is_file():
            return str(Path(env_path).resolve())

    exts = ('.dll',) if os.name == 'nt' else ('.so', '.dylib')
    candidates = []
    if getattr(sys, 'frozen', False):
        meipass = Path(getattr(sys, '_MEIPASS', Path(sys.executable).resolve().parent))
        exe_dir = Path(sys.executable).resolve().parent
        roots = [meipass / 'native', meipass, exe_dir / 'native', exe_dir / 'bin', exe_dir]
    else:
        here = Path(__file__).resolve().parent
        roots = [here / 'native', here / 'bin', here, Path('/tmp')]

    for root in roots:
        for ext in exts:
            p = root / f'{base_name}{ext}'
            candidates.append(p)
            if p.is_file():
                if os.name == 'nt' and hasattr(os, 'add_dll_directory'):
                    try:
                        os.add_dll_directory(str(p.parent))
                    except OSError:
                        pass
                return str(p.resolve())
    return None


@lru_cache(maxsize=1)
def get_eoi_engine():
    path = find_native_lib('exact_eoi_dp', 'OLIMPO_EOI_LIB')
    if not path:
        return None
    try:
        return ExactEOI(path)
    except OSError:
        return None


@lru_cache(maxsize=1)
def get_deflate_v4_engine():
    path = find_native_lib('deflate_reverse_v4', 'OLIMPO_DEFLATE_V4_LIB')
    try:
        return ReverseDeflateEngineV4(path)
    except OSError:
        return ReverseDeflateEngineV4(None)


def native_capabilities():
    eoi_path = find_native_lib('exact_eoi_dp', 'OLIMPO_EOI_LIB')
    def_path = find_native_lib('deflate_reverse_v4', 'OLIMPO_DEFLATE_V4_LIB')
    return dict(
        exact_eoi_native=bool(eoi_path and get_eoi_engine() is not None),
        exact_eoi_path=eoi_path,
        deflate_v4_native=bool(def_path and get_deflate_v4_engine().lib is not None),
        deflate_v4_path=def_path,
    )


@lru_cache(maxsize=1)
def _builtin_jpeg_dht_bank():
    """Fast, pure-Pillow/Annex-K deduplicated bank (no external CLI binaries required)."""
    bank = []
    seen = set()
    for sub_code, (sx, sy) in ((2, (2, 2)), (1, (2, 1)), (0, (1, 1))):
        hdr_std = std_header(85, sub_code)[0] + b'\xff\xd9'
        p_std = parse_exact_jpeg_profile(hdr_std, profile_id=f'annexK_{sx}x{sy}', encoder='annexK', quality=85)
        if p_std.dedup_key not in seen:
            seen.add(p_std.dedup_key)
            bank.append(p_std)
    for sd in (2000, 2001):
        arr = _generate_diverse_scene(640, 480, seed=sd)
        for q in (75, 85):
            raw = encode_jpeg_with_encoder(arr, 'pillow_turbo', quality=q, subsampling='420', optimize=True)
            prof = parse_exact_jpeg_profile(raw, profile_id=f'pillow_opt_s{sd}_q{q}_420', encoder='pillow_turbo', quality=q)
            if prof.dedup_key not in seen:
                seen.add(prof.dedup_key)
                bank.append(prof)
    return tuple(bank)


def _load_exact_jpeg_references(reference_dir):
    """Parse exact CanonicalDHT profiles from healthy JPEG files in reference_dir."""
    if not reference_dir:
        return []
    rdir = Path(reference_dir)
    if not rdir.is_dir():
        return []
    out = []
    seen = set()
    for root, _dirs, files in os.walk(rdir, followlinks=False):
        for fname in sorted(files):
            if not fname.lower().endswith(('.jpg', '.jpeg')):
                continue
            fp = Path(root) / fname
            if not fp.is_file() or fp.is_symlink() or fp.stat().st_size > 32 * 1024 * 1024:
                continue
            try:
                raw = fp.read_bytes()
                prof = parse_exact_jpeg_profile(raw, profile_id=f'ref:{fp.name}', encoder='reference')
            except Exception:
                continue
            if prof.dedup_key not in seen:
                seen.add(prof.dedup_key)
                out.append(prof)
    return out


@lru_cache(maxsize=1)
def _builtin_calibrated_classifier():
    """Lightweight in-process calibrated OOD JPEG suffix classifier (Pillow-only, <1.5s)."""
    x_tr, y_tr, _ = _sample_cohort(
        scene_seeds=(3000, 3001, 3002),
        encoders=('pillow_turbo',),
        qualities=(72, 85),
        subsamplings=('420',),
        tail_sizes=(8192, 24576),
        rng_seed=901,
    )
    x_cal, y_cal, _ = _sample_cohort(
        scene_seeds=(3100, 3101),
        encoders=('pillow_turbo',),
        qualities=(75, 88),
        subsamplings=('420',),
        tail_sizes=(12288, 24576),
        rng_seed=902,
    )
    clf = CalibratedSuffixClassifier(min_confidence=0.60, ood_mahalanobis_quantile=0.98)
    clf.fit(x_tr, y_tr)
    clf.calibrate(x_cal, y_cal)
    return clf


def _subsampling_code_from_layout(layout):
    if layout == (0, 0, 0, 0, 1, 2):
        return 2, 2, 2, 3
    if layout == (0, 0, 1, 2):
        return 1, 2, 1, 3
    if layout == (0, 1, 2):
        return 0, 1, 1, 3
    if layout == (0,):
        return -1, 1, 1, 1
    return 2, 2, 2, 3


def _build_header_with_exact_dhts(prof, est_quality, width, height):
    """Build a valid baseline JPEG header replacing DHT segments with exact CanonicalDHTs."""
    sub_code, _sx, _sy, _comps = _subsampling_code_from_layout(prof.layout)
    base_hdr, sof, _tables, _enc, _q = std_header(est_quality, sub_code)
    # Strip standard 0xFFC4 segments and inject exact prof.dhts in order
    out = bytearray(base_hdr[:2])
    i = 2
    inserted = False
    while i < len(base_hdr) - 2:
        if base_hdr[i] != 0xFF:
            break
        mk = base_hdr[i + 1]
        ln = int.from_bytes(base_hdr[i + 2:i + 4], 'big')
        seg = base_hdr[i:i + 2 + ln]
        if mk == 0xC4:
            if not inserted:
                for tid in sorted(prof.dhts):
                    out.extend(prof.dhts[tid].to_dht_segment())
                inserted = True
        else:
            if mk == 0xDA and not inserted:
                for tid in sorted(prof.dhts):
                    out.extend(prof.dhts[tid].to_dht_segment())
                inserted = True
            out.extend(seg)
        i += 2 + ln
        if mk == 0xDA:
            break
    # Locate SOF0 in rebuilt header and patch height/width + SOS tables
    sof_pos = out.find(b'\xff\xc0')
    if sof_pos < 0:
        raise pr.RecoveryError('Cabecera SOF0 inválida en reconstrucción avanzada.')
    sof_data = sof_pos + 4
    out[sof_data + 1:sof_data + 3] = height.to_bytes(2, 'big')
    out[sof_data + 3:sof_data + 5] = width.to_bytes(2, 'big')
    _patch_sos_tables(out, prof.comp_tables)
    return bytes(out)


def assemble_exact_jpeg_from_hypothesis(unstuffed, prof, hyp, quality_override=0, equivalence_status='modelo_unico_aceptado'):
    """Assemble a valid baseline JPEG preserving 100% of original AC and differential DC bits.

    Explicitly separates preserved original coefficients from estimated parameters
    (quantization table, geometry, initial DC offset, subsampling).
    """
    starts = hyp.get('starts') or []
    w = int(hyp.get('w') or 0)
    layout = tuple(hyp.get('layout') or prof.layout)
    if w < 4 or len(starts) < w * 2:
        raise pr.RecoveryError('Insuficientes MCU sincronizados para ensamblar JPEG.')

    sub_code, sx, sy, comps = _subsampling_code_from_layout(layout)
    skip = len(starts) % w
    rows = len(starts) // w
    if rows < 2 or rows * sy * 8 > 10000 or w * sx * 8 > 10000:
        raise pr.RecoveryError('Geometría JPEG avanzada fuera de rango.')

    start_bit = int(starts[skip])
    reader = Reader(unstuffed, prof.tables, prof.comp_tables)
    dc, r_starts, end_bit = reader.tail(start_bit, layout, min_mcus=rows * w, allow_zero_pad=True)
    if len(dc) < rows * w:
        # Fallback: compute exact end_bit from the last MCU in starts
        last_m = reader.mcu(int(starts[-1]), layout)
        if not last_m:
            raise pr.RecoveryError('No se pudo validar el último MCU en el sufijo.')
        end_bit = int(last_m[0])
        dc = np.asarray(hyp['blocks'][skip:, :, 0], dtype=np.int16)
    else:
        dc = dc[:rows * w]

    # Estimate quantization quality conservatively if manual quality == 0
    if quality_override and 1 <= quality_override <= 100:
        est_quality = int(quality_override)
        q_source = f'manual_Q{est_quality}'
    elif prof.quality:
        est_quality = int(prof.quality)
        q_source = f'perfil_referencia_Q{est_quality}'
    else:
        luma_dc = np.cumsum(dc[:, :sx * sy].reshape(-1), dtype=np.int64)
        delta = float(np.percentile(luma_dc, 99) - np.percentile(luma_dc, 1)) / 8.0
        if 10.0 <= delta < 180.0:
            target = max(1, min(16, round(205.0 / delta)))
            est_quality = min(range(60, 99), key=lambda q: (abs(std_header(q, sub_code)[4][0] - target), abs(q - 95)))
        else:
            est_quality = 85
        q_source = f'estimada_rango_DC_Q{est_quality}'

    # Conservative DC centering (lost absolute predictors are unknowable; AC & subsequent DC diffs verbatim!)
    l_cnt = sx * sy
    comp_arrays = [(0, dc[:, :l_cnt].reshape(-1))]
    if comps == 3:
        comp_arrays.extend([(1, dc[:, l_cnt]), (2, dc[:, l_cnt + 1])])
    fix = {}
    for c, ar in comp_arrays:
        cumulative = np.cumsum(ar, dtype=np.int64)
        median = float(np.median(cumulative))
        lower = float(np.percentile(cumulative, 1))
        upper = float(np.percentile(cumulative, 99))
        mid = (lower + upper) / 2.0
        shift = int(round(-mid if c == 0 else -median))
        fix[c] = max(-2047, min(2047, int(ar[0]) + shift))

    first = reader.mcu(start_bit, layout)
    if not first:
        raise pr.RecoveryError('No se pudo leer el primer MCU para centrar DC inicial.')
    enc_maps = {tid: dht.build_encoder_map() for tid, dht in prof.dhts.items()}
    replacements = []
    seen_c = set()
    for a, b, _e, c in first[2]:
        if c in seen_c:
            continue
        seen_c.add(c)
        v = fix[c]
        n = abs(v).bit_length()
        dc_id = prof.comp_tables[c][0]
        book = enc_maps[dc_id]
        if n not in book:
            allowed = [k for k in book if k <= 11]
            if not allowed:
                raise pr.RecoveryError('Perfil DHT sin códigos DC válidos.')
            n = min(allowed, key=lambda k: abs(k - n))
            mag = 0 if n == 0 else min((1 << n) - 1, max(1 << (n - 1), abs(v)))
            v = mag if v >= 0 else -mag
        code, k = book[n]
        val = v if v >= 0 else v + (1 << n) - 1
        replacements.append((a, b, (code << n) | val, k + n))

    width = w * sx * 8
    height = rows * sy * 8
    hdr = _build_header_with_exact_dhts(prof, est_quality, width, height)
    out = hdr + write_bits(unstuffed, start_bit, end_bit, replacements) + b'\xff\xd9'
    with Image.open(io.BytesIO(out), formats=['JPEG']) as im:
        im.load()
        if im.size != (width, height):
            raise pr.RecoveryError('El JPEG reconstruido en modo avanzado no pasó la validación de decodificación.')

    n_mcus_used = rows * w
    meta = dict(
        ancho=width,
        alto=height,
        submuestreo='1x1 (grises)' if comps == 1 else f'{sx}x{sy}',
        calidad_estimada=est_quality,
        perfil=f'JPEG avanzado Fase 4 ({prof.profile_id})',
        motor_avanzado='ExactEOI_C++_CanonicalDHT',
        equivalencia_modelos=equivalence_status,
        cobertura_sufijo_pct=round(float(hyp.get('cov', 0.0)) * 100.0, 2),
        coeficientes_preservados=dict(
            tipo='AC_Y_DIFERENCIAS_DC_ORIGINALES_VERBATIM',
            mcus_preservados=n_mcus_used,
            bloques_8x8=n_mcus_used * len(layout),
            bit_inicio_sufijo=start_bit,
            perfil_dht=prof.profile_id,
        ),
        parametros_estimados=dict(
            tabla_cuantizacion=q_source,
            geometria_px=f'{width}x{height}',
            geometria_mcus=f'{w}x{rows}',
            dc_inicial=fix,
            submuestreo='1x1' if comps == 1 else f'{sx}x{sy}',
            nota='Parámetros estimados desde el sufijo intacto; nunca leídos del prefijo cifrado.',
        ),
        advertencia_fidelidad=(
            'La coincidencia entre hipótesis descarta divergencia interna dentro del banco evaluado, '
            'pero no constituye por sí sola prueba suficiente de fidelidad al archivo original ni garantiza '
            'que la DHT, cuantización o DC inicial coincidan con el original.'
        ),
        nota=(
            f'Modo avanzado Fase 4 ({equivalence_status}): coeficientes AC y diferencias DC posteriores '
            f'al primer MCU preservados íntegros; tabla de cuantización ({q_source}), geometría '
            f'({width}x{height}) y DC inicial estimados. La coincidencia entre hipótesis no prueba fidelidad absoluta al original.'
        ),
    )
    return out, meta


def reconstruct_jpeg_advanced(d, settings, progress_cb=None, cancel=None):
    """Run Phase 4 exact canonical-DHT JPEG recovery when conventional paths fail.

    Supports live per-file progress updates (`progress_cb(msg)`), mid-search cancellation
    (`cancel()`), and explicit per-file time/memory budgets (`settings.max_advanced_seconds`).

    Returns (estado, img_bytes_or_None, meta_dict) where estado is one of:
      - 'RECUPERACION_PARCIAL' (strictly verified AC/DC consistency inside bank)
      - 'CANDIDATO_EXPERIMENTAL' (non-validated short-coverage structural candidate)
      - 'NO_RECUPERADO' (clean abstention with specific failure reason and OOD diagnostic)
    """
    max_seconds = max(1.0, float(getattr(settings, 'max_advanced_seconds', 45.0)))
    deadline = time.monotonic() + max_seconds
    emit = progress_cb if callable(progress_cb) else (lambda _m: None)
    is_canceled = cancel if callable(cancel) else (lambda: False)

    def _aborted():
        if is_canceled():
            return 'cancelado_por_usuario', 'Búsqueda avanzada JPEG cancelada por el usuario.'
        if time.monotonic() > deadline:
            return 'limite_tiempo_excedido', f'Límite de tiempo avanzado JPEG alcanzado ({max_seconds:.0f}s) sin hipótesis validada.'
        return None, None

    payload = d[:-pr.FOOTER] if len(d) > pr.KNOWN_PREFIX + pr.FOOTER else d
    try:
        eois = find_eoi_candidates(payload)
    except Exception as exc:
        return 'NO_RECUPERADO', None, dict(
            categoria_resultado='diagnostico',
            motivo_especifico='sin_eoi_jpeg',
            motivo_avanzado=f'Sin marcador EOI JPEG válido: {exc}',
        )

    raw_tail = payload[pr.KNOWN_PREFIX:eois[0]]
    unstuffed = raw_tail.replace(b'\xff\x00', b'\xff')
    if len(unstuffed) < 64:
        return 'NO_RECUPERADO', None, dict(
            categoria_resultado='diagnostico',
            motivo_especifico='sufijo_jpeg_muy_corto',
            motivo_avanzado='Sufijo JPEG demasiado corto (<64 B) para sincronización avanzada.',
        )

    ab_code, ab_msg = _aborted()
    if ab_code:
        return 'NO_RECUPERADO', None, dict(
            categoria_resultado='diagnostico',
            motivo_especifico=ab_code,
            motivo_avanzado=ab_msg,
        )

    # Calibrated OOD diagnostic (orientative only, never proof of origin)
    emit('Avanzado JPEG: ejecutando diagnóstico calibrado OOD…')
    diag_cal = None
    try:
        diag_cal = _builtin_calibrated_classifier().predict_one(raw_tail)
    except Exception:
        diag_cal = None

    eoi = get_eoi_engine()
    if eoi is None:
        return 'NO_RECUPERADO', None, dict(
            categoria_resultado='diagnostico',
            motivo_especifico='biblioteca_nativa_eoi_no_disponible',
            diagnostico_calibrado=diag_cal,
            motivo_avanzado='Biblioteca nativa C++ exact_eoi_dp no disponible en este entorno.',
        )

    max_window_bytes = 524288  # 512 KiB explicit memory budget for native exact EOI-DP
    if len(unstuffed) > max_window_bytes:
        eval_unstuffed = unstuffed[-max_window_bytes:]
    else:
        eval_unstuffed = unstuffed

    refs = _load_exact_jpeg_references(getattr(settings, 'reference_dir', ''))
    builtin = list(_builtin_jpeg_dht_bank())
    bank = []
    seen = set()
    for prof in refs + builtin:
        if prof.dedup_key not in seen:
            seen.add(prof.dedup_key)
            bank.append(prof)
    prof_by_id = {p.profile_id: p for p in bank}
    limites = dict(max_segundos=max_seconds, ventana_bytes=len(eval_unstuffed), perfiles_banco=len(bank))

    hyps = []
    evaluated = 0
    for idx, prof in enumerate(bank, 1):
        ab_code, ab_msg = _aborted()
        if ab_code:
            return 'NO_RECUPERADO', None, dict(
                categoria_resultado='diagnostico',
                motivo_especifico=ab_code,
                perfiles_evaluados=evaluated,
                limites_aplicados=limites,
                diagnostico_calibrado=diag_cal,
                motivo_avanzado=ab_msg,
            )
        emit(f'Avanzado JPEG: evaluando perfil DHT {idx}/{len(bank)} ({prof.profile_id})…')
        try:
            hyps.append(evaluate_profile_with_diagnostics(eval_unstuffed, eoi, prof))
            evaluated += 1
        except Exception:
            continue

    emit('Avanzado JPEG: verificando consistencia de coeficientes AC/DC…')
    win, status, short_diags = select_verified_hypothesis(hyps)
    if win is not None:
        prof = prof_by_id[win['profile_id']]
        try:
            img_bytes, meta = assemble_exact_jpeg_from_hypothesis(
                eval_unstuffed,
                prof,
                win,
                quality_override=getattr(settings, 'jpeg_quality', 0),
                equivalence_status=status,
            )
            meta['categoria_resultado'] = 'recuperacion_parcial_validada'
            meta['limites_aplicados'] = limites
            if diag_cal:
                meta['diagnostico_calibrado'] = diag_cal
            return 'RECUPERACION_PARCIAL', img_bytes, meta
        except Exception as exc:
            return 'NO_RECUPERADO', None, dict(
                categoria_resultado='diagnostico',
                motivo_especifico='ensamblado_jpeg_invalido',
                limites_aplicados=limites,
                diagnostico_calibrado=diag_cal,
                motivo_avanzado=f'Hipótesis aceptada pero falló ensamblado JPEG validado: {exc}',
            )

    # Separated non-validated experimental candidate (short coverage or divergent models)
    if getattr(settings, 'save_experimental_candidates', True) and short_diags:
        best_short = max(short_diags, key=lambda h: (h.get('cov', 0.0), h.get('n_mcus', 0)))
        if best_short.get('cov', 0.0) >= 0.35 and best_short.get('w') and best_short.get('starts'):
            prof = prof_by_id.get(best_short['profile_id'])
            if prof is not None:
                try:
                    img_bytes, meta = assemble_exact_jpeg_from_hypothesis(
                        eval_unstuffed,
                        prof,
                        best_short,
                        quality_override=getattr(settings, 'jpeg_quality', 0),
                        equivalence_status=f'candidato_corto_no_validado ({status})',
                    )
                    meta['categoria_resultado'] = 'candidato_experimental_no_validado'
                    meta['motivo_especifico'] = 'candidato_corto_no_validado'
                    meta['limites_aplicados'] = limites
                    meta['motivo_no_validado'] = (
                        f'Cobertura corta ({best_short.get("cov", 0.0)*100:.1f}%) o abstención ({status}); '
                        f'NO es una recuperación validada.'
                    )
                    if diag_cal:
                        meta['diagnostico_calibrado'] = diag_cal
                    return 'CANDIDATO_EXPERIMENTAL', img_bytes, meta
                except Exception:
                    pass

    fail_code = (
        'abstencion_modelos_divergentes'
        if 'divergentes' in str(status)
        else 'dht_desconocida_fuera_de_banco'
    )
    return 'NO_RECUPERADO', None, dict(
        categoria_resultado='diagnostico',
        motivo_especifico=fail_code,
        estado_verificador_avanzado=status,
        perfiles_evaluados=evaluated,
        candidatos_cortos=len(short_diags),
        limites_aplicados=limites,
        diagnostico_calibrado=diag_cal,
        motivo_avanzado=f'Abstención honesta Fase 4 ({status}); 0 hipótesis validadas en {evaluated} perfiles.',
    )


# =============================================================================
# PNG ADVANCED RECOVERY + PIXEL & MASK EQUIVALENCE VERIFICATION
# =============================================================================

def verify_png_hypotheses_equivalence(rendered_hits):
    """Compare pixel values AND validity masks across ALL competing PNG hypotheses.

    Never considers two reconstructions equivalent merely because they share dimensions!
    Each item in `rendered_hits` must provide:
      - 'rgba': np.ndarray (H, W, 4) uint8 where alpha == 255 marks proven-exact pixels
      - 'label': str identifier of the table/geometry hypothesis
    Returns (is_equivalent: bool, status_reason: str, details: dict).
    """
    if not rendered_hits:
        return False, 'sin_hipotesis_renderizadas', {}
    if len(rendered_hits) == 1:
        return True, 'hipotesis_unica_verificada', dict(
            hipotesis_comparadas=1,
            mascaras_diferentes_px=0,
            pixeles_divergentes=0,
        )

    ref = rendered_hits[0]
    ref_rgba = ref['rgba']
    ref_mask = ref_rgba[:, :, 3] == 255
    for cand in rendered_hits[1:]:
        c_rgba = cand['rgba']
        if c_rgba.shape != ref_rgba.shape:
            return False, f"dimensiones_divergentes({ref['label']}:{ref_rgba.shape[:2]}_vs_{cand['label']}:{c_rgba.shape[:2]})", dict(
                hipotesis_comparadas=len(rendered_hits),
                dimension_ref=list(ref_rgba.shape[:2]),
                dimension_comp=list(c_rgba.shape[:2]),
            )
        c_mask = c_rgba[:, :, 3] == 255
        mask_diff = int(np.sum(ref_mask != c_mask))
        if mask_diff > 0:
            return False, f"mascaras_pixeles_divergentes({ref['label']}_vs_{cand['label']}:diff={mask_diff})", dict(
                hipotesis_comparadas=len(rendered_hits),
                mascaras_diferentes_px=mask_diff,
                pixeles_divergentes=0,
            )
        rgb_diff = int(np.sum(np.any(ref_rgba[ref_mask] != c_rgba[c_mask], axis=-1)))
        if rgb_diff > 0:
            return False, f"valores_pixeles_divergentes({ref['label']}_vs_{cand['label']}:diff={rgb_diff})", dict(
                hipotesis_comparadas=len(rendered_hits),
                mascaras_diferentes_px=0,
                pixeles_divergentes=rgb_diff,
            )

    return True, '100%_identica_en_pixeles_y_mascaras', dict(
        hipotesis_comparadas=len(rendered_hits),
        mascaras_diferentes_px=0,
        pixeles_divergentes=0,
    )


@lru_cache(maxsize=1)
def _builtin_png_deflate_catalog():
    """Fast pure-Pillow/zlib deduplicated previous-block DEFLATE catalog (no FFmpeg required)."""
    return tuple(build_deflate_table_catalog(scene_seeds=(4000,), include_ffmpeg=False))


def _load_reference_png_tables(reference_dir):
    """Extract previous-block dynamic DEFLATE tables from healthy PNG files in reference_dir."""
    if not reference_dir:
        return []
    rdir = Path(reference_dir)
    if not rdir.is_dir():
        return []
    out = []
    seen = set()
    for root, _dirs, files in os.walk(rdir, followlinks=False):
        for fname in sorted(files):
            if not fname.lower().endswith('.png'):
                continue
            fp = Path(root) / fname
            if not fp.is_file() or fp.is_symlink() or fp.stat().st_size > 32 * 1024 * 1024:
                continue
            try:
                rd = _extract_raw_deflate_from_png(fp.read_bytes())
                blks = parse_all_deflate_blocks(rd)
            except Exception:
                continue
            for bi, b in enumerate(blks[:-1]):
                if b['btype'] != 2:
                    continue
                key = (tuple(b['lit_lens']), tuple(b['dist_lens']))
                if key not in seen:
                    seen.add(key)
                    out.append(dict(
                        table_id=f'ref:{fp.name}:b{bi}',
                        lit_lens=list(b['lit_lens']),
                        dist_lens=list(b['dist_lens']),
                    ))
    return out


def _find_png_final_anchor(stream):
    """Locate the earliest sound final DEFLATE block anchor in a surviving PNG IDAT suffix."""
    for allow_fixed in (False, True):
        for bit in range(8):
            s = pg._shift_numpy(stream, bit)
            view = memoryview(s)
            for i in range(len(s) - 4):
                if not pr.header_candidate(s, i, allow_fixed=allow_fixed):
                    continue
                if ((s[i] >> 1) & 3) == 0 and bit:
                    continue
                a = pr.inflate_candidate(view, i, bit, pg.DICT_LO, 64 * 1024 * 1024)
                if a is not None:
                    return i, bit
    return None


def _inflate_intact_chain_with_final(stream, chain_start_bit, final_bit_pos):
    """Inflate an intact preceding DEFLATE block chain + final block across 3 sentinel dicts."""
    byte_off = chain_start_bit // 8
    bit_off = chain_start_bit % 8
    shifted = pg._shift_numpy(stream[byte_off:], bit_off)
    outs = []
    for ddict in (pr.DICT0, pr.DICT255, pr.DICT_PRNG):
        dc = zlib.decompressobj(-15, zdict=ddict)
        try:
            raw = dc.decompress(shifted, 64 * 1024 * 1024) + dc.flush()
        except zlib.error:
            return None
        if not dc.eof:
            return None
        outs.append(raw)
    if not (len(outs[0]) == len(outs[1]) == len(outs[2]) and len(outs[0]) >= 256):
        return None
    # Measure final block length alone to determine exact k1_len
    f_sh = pg._shift_numpy(stream[final_bit_pos // 8:], final_bit_pos % 8)
    dc_k = zlib.decompressobj(-15, zdict=pr.DICT0)
    try:
        k_only = dc_k.decompress(f_sh, 64 * 1024 * 1024) + dc_k.flush()
    except zlib.error:
        return None
    k1_len = len(outs[0]) - len(k_only)
    if k1_len < 64:
        return None
    return outs[0], outs[1], outs[2], k1_len


def _encode_rgba_to_png_bytes(rgba):
    buf = io.BytesIO()
    Image.fromarray(rgba, mode='RGBA').save(buf, 'PNG')
    out = buf.getvalue()
    with Image.open(io.BytesIO(out), formats=['PNG']) as im:
        im.load()
        if im.size != (rgba.shape[1], rgba.shape[0]):
            raise pr.RecoveryError('PNG reconstruido no pasó la validación de decodificación.')
    return out


def reconstruct_png_advanced(d, settings, progress_cb=None, cancel=None):
    """Run Phase 4 preceding-block chaining + Reverse DEFLATE v4 when native PNG fails.

    Supports live per-file progress updates (`progress_cb(msg)`), mid-search cancellation
    (`cancel()`), and explicit per-file time/memory budgets (`settings.max_advanced_seconds`).

    Returns (estado, png_bytes_or_None, meta_dict) strictly separating validated recovery
    (unique or 100% pixel+mask consistent across hypotheses) from non-validated experimental candidates.
    """
    max_seconds = max(1.0, float(getattr(settings, 'max_advanced_seconds', 45.0)))
    deadline = time.monotonic() + max_seconds
    emit = progress_cb if callable(progress_cb) else (lambda _m: None)
    is_canceled = cancel if callable(cancel) else (lambda: False)

    def _aborted():
        if is_canceled():
            return 'cancelado_por_usuario', 'Búsqueda avanzada PNG cancelada por el usuario.'
        if time.monotonic() > deadline:
            return 'limite_tiempo_excedido', f'Límite de tiempo avanzado PNG alcanzado ({max_seconds:.0f}s) sin hipótesis validada.'
        return None, None

    try:
        stream, idat_cnt, _pref_len, _first = pr.extract(d)
    except Exception as exc:
        return 'NO_RECUPERADO', None, dict(
            categoria_resultado='diagnostico',
            motivo_especifico='extraccion_idat_fallida',
            motivo_avanzado=f'No se pudo extraer flujo IDAT intacto: {exc}',
        )

    ab_code, ab_msg = _aborted()
    if ab_code:
        return 'NO_RECUPERADO', None, dict(
            categoria_resultado='diagnostico',
            motivo_especifico=ab_code,
            motivo_avanzado=ab_msg,
        )

    emit('Avanzado PNG: buscando ancla DEFLATE final…')
    anchor = _find_png_final_anchor(stream)
    if anchor is None:
        return 'NO_RECUPERADO', None, dict(
            categoria_resultado='diagnostico',
            motivo_especifico='sin_ancla_deflate_final',
            motivo_avanzado='No se encontró un bloque final DEFLATE válido en el sufijo PNG.',
        )

    a_byte, a_bit = anchor
    b_end = a_byte * 8 + a_bit
    max_window_bytes = 65536
    max_tokens_budget = 200000
    max_out_budget = 16 * 1024 * 1024
    limites = dict(
        max_segundos=max_seconds,
        ventana_bytes=min(max_window_bytes, a_byte),
        max_tokens=max_tokens_budget,
        max_out_bytes=max_out_budget,
    )

    sc4 = scan_preceding_blocks_v4(
        stream,
        a_byte,
        a_bit,
        max_scan_bytes=max_window_bytes,
        cancel=is_canceled,
        deadline=deadline,
        progress_cb=emit,
    )
    if sc4.get('aborted_reason'):
        ab_code = sc4['aborted_reason']
        ab_msg = (
            'Búsqueda avanzada PNG cancelada por el usuario durante escaneo de bloques.'
            if ab_code == 'cancelado_por_usuario'
            else f'Límite de tiempo avanzado PNG alcanzado ({max_seconds:.0f}s) durante escaneo de bloques.'
        )
        return 'NO_RECUPERADO', None, dict(
            categoria_resultado='diagnostico',
            motivo_especifico=ab_code,
            limites_aplicados=limites,
            motivo_avanzado=ab_msg,
        )

    wdep = analyze_final_block_window_dependencies(stream, a_byte, a_bit)
    eng = get_deflate_v4_engine()

    rendered_hits = []
    ambiguous_candidates = []

    def _try_register(label, a_f, b_f, c_f, k1_len, provenance, coverage_pct):
        ver = verify_replayed_png_hardened(a_f, b_f, c_f, k1_len)
        if ver['passed']:
            w, ch, h = ver['best_geometry']
            rr = pg.render(a_f, b_f, c_f, w, ch, h)
            if rr is not None:
                rgba = rr[0]
                rendered_hits.append(dict(
                    label=label,
                    rgba=rgba,
                    geometry=(w, ch, h),
                    ver=ver,
                    provenance=provenance,
                    coverage_pct=coverage_pct,
                ))
        elif ver.get('ambiguous_geometry') and ver.get('candidates'):
            top_c = ver['candidates'][0]
            rr = pg.render(a_f, b_f, c_f, top_c['w'], top_c['ch'], top_c['h'])
            if rr is not None:
                ambiguous_candidates.append(dict(
                    label=label,
                    rgba=rr[0],
                    geometry=(top_c['w'], top_c['ch'], top_c['h']),
                    reason=ver['reason'],
                    provenance=provenance,
                    coverage_pct=coverage_pct,
                ))

    # Path A: Intact preceding block chain (BTYPE=0/1/2) reaching anchor cleanly,
    # OR an intact BFINAL=0 block at the anchor itself that decompresses cleanly to EOF!
    anchor_is_bfinal = bool((stream[a_byte] >> a_bit) & 1)
    if sc4['best_chain_to_anchor']:
        emit('Avanzado PNG: descomprimiendo cadena intacta de bloques precedentes…')
        c_start = sc4['best_chain_to_anchor'][0]['start_bit']
        infl = _inflate_intact_chain_with_final(stream, c_start, b_end)
        if infl is not None:
            a_f, b_f, c_f, k1_len = infl
            _try_register(
                'intact_preceding_chain',
                a_f, b_f, c_f, k1_len,
                dict(source='cadena_bloques_intacta', chain=sc4['best_chain_to_anchor']),
                100.0,
            )
    elif not anchor_is_bfinal:
        emit('Avanzado PNG: descomprimiendo cadena multi-bloque intacta desde ancla BFINAL=0…')
        shifted = pg._shift_numpy(stream[a_byte:], a_bit)
        outs = []
        for ddict in (pr.DICT0, pr.DICT255, pr.DICT_PRNG):
            dc = zlib.decompressobj(-15, zdict=ddict)
            try:
                raw_out = dc.decompress(shifted, 64 * 1024 * 1024) + dc.flush()
            except zlib.error:
                outs = []
                break
            if not dc.eof:
                outs = []
                break
            outs.append(raw_out)
        if len(outs) == 3 and len(outs[0]) == len(outs[1]) == len(outs[2]) and len(outs[0]) >= 512:
            _try_register(
                'intact_multiblock_from_anchor',
                outs[0], outs[1], outs[2], len(outs[0]) // 2,
                dict(source='cadena_multibloque_intacta_desde_ancla', anchor_bit=b_end),
                100.0,
            )

    # Path B: Hardened Reverse DEFLATE v4 over reference PNG tables + built-in catalog.
    # Run ONLY when no intact header-verified preceding block chain (Path A) succeeded;
    # deterministic RFC 1951 decompression of an intact block must not be polluted by
    # speculative table guesses. Window to the 64 KiB immediately preceding the anchor.
    catalog = []
    eob_passed = 0
    evaluated_tables = 0
    aborted_in_b = None
    if not rendered_hits:
        slice_start = max(0, a_byte - max_window_bytes)
        sub_stream = stream[slice_start:]
        sub_b_end = b_end - slice_start * 8

        ref_tables = _load_reference_png_tables(getattr(settings, 'reference_dir', ''))
        catalog = ref_tables + list(_builtin_png_deflate_catalog())
        for t_idx, entry in enumerate(catalog, 1):
            ab_code, ab_msg = _aborted()
            if ab_code:
                aborted_in_b = (ab_code, ab_msg)
                break
            if (t_idx == 1) or (t_idx % 5 == 0) or (t_idx == len(catalog)):
                emit(f'Avanzado PNG: DEFLATE inverso tabla {t_idx}/{len(catalog)}…')
            evaluated_tables += 1
            if not eng.pre_anchor_eob_matches(sub_stream, sub_b_end, entry['lit_lens']):
                continue
            eob_passed += 1
            res = eng.solve(
                sub_stream,
                sub_b_end,
                entry['lit_lens'],
                entry['dist_lens'],
                require_eob_match=True,
                max_tokens=max_tokens_budget,
                max_out_bytes=max_out_budget,
            )
            if not res['eob_matched'] or res['max_tokens'] < 256:
                continue
            try:
                rep = eng.replay_with_exact_provenance(
                    sub_stream,
                    sub_b_end,
                    res['best_start_bit'],
                    entry['lit_lens'],
                    entry['dist_lens'],
                    max_tokens=max_tokens_budget,
                    max_out_bytes=max_out_budget,
                )
            except Exception:
                continue
            _try_register(
                entry['table_id'],
                rep['a_full'], rep['b_full'], rep['c_full'], rep['k1_len'],
                rep['provenance'],
                res['coverage_pct'],
            )

    base_diag = dict(
        anchor_bit=b_end,
        bytes_comprimidos_sufijo=len(stream),
        cadenas_bloques_al_ancla=sc4['chains_reaching_anchor'],
        idat_verificados_crc=len(sc4['verified_idat_chunks']),
        idat_casuales=len(sc4['casual_idat_offsets']),
        tablas_catalogo=len(catalog),
        tablas_evaluadas=evaluated_tables,
        tablas_eob_compatible=eob_passed,
        motor_deflate_nativo=bool(eng.lib is not None),
        dependencias_ventana_final=wdep,
        limites_aplicados=limites,
    )

    if aborted_in_b and not rendered_hits:
        return 'NO_RECUPERADO', None, dict(
            categoria_resultado='diagnostico',
            motivo_especifico=aborted_in_b[0],
            diagnostico_deflate=base_diag,
            limites_aplicados=limites,
            motivo_avanzado=aborted_in_b[1],
        )

    if rendered_hits:
        emit('Avanzado PNG: comparando valores y máscaras de píxeles entre hipótesis…')
        eq, eq_reason, eq_details = verify_png_hypotheses_equivalence(rendered_hits)
        best = max(rendered_hits, key=lambda h: (h['ver']['delta_verifiable_pixels'], h['ver']['verifiable_pixels']))
        png_bytes = _encode_rgba_to_png_bytes(best['rgba'])
        w, ch, h = best['geometry']
        meta = dict(
            ancho=w,
            alto=h,
            canales=ch,
            pixeles_verificables=best['ver']['verifiable_pixels'],
            pixeles_nuevos_bloque_k1=best['ver']['k1_verifiable_pixels'],
            ganancia_pixeles_verificables=best['ver']['delta_verifiable_pixels'],
            perfil=f'PNG avanzado Fase 4 ({best["label"]})',
            motor_avanzado='ReverseDeflateV4_C++' if eng.lib is not None else 'ReverseDeflateV4_Python',
            procedencia_deflate=best['provenance'],
            equivalencia_pixeles=eq_reason,
            equivalencia_detalle=eq_details,
            diagnostico_deflate=base_diag,
            limites_aplicados=limites,
            advertencia_fidelidad=(
                'La coincidencia entre hipótesis compatibles descarta divergencia interna de píxeles '
                'y máscaras dentro del conjunto evaluado, pero no constituye por sí sola prueba suficiente '
                'de fidelidad al archivo original.'
            ),
        )
        if eq:
            meta['categoria_resultado'] = 'recuperacion_parcial_validada'
            meta['nota'] = (
                f'Reconstrucción PNG validada en modo avanzado ({eq_reason}): '
                f'{best["ver"]["verifiable_pixels"]} píxeles con consistencia modular y de filtros; '
                f'la coincidencia entre hipótesis no constituye por sí sola prueba absoluta de fidelidad al original.'
            )
            return 'RECUPERACION_PARCIAL', png_bytes, meta
        # Competing hypotheses diverged in pixel values or masks -> ABSTAIN from validated recovery!
        if getattr(settings, 'save_experimental_candidates', True):
            meta['categoria_resultado'] = 'candidato_experimental_no_validado'
            meta['motivo_especifico'] = 'hipotesis_png_divergentes_pixeles_o_mascaras'
            meta['motivo_no_validado'] = (
                f'Abstención por divergencia entre hipótesis PNG competidoras ({eq_reason}); '
                f'NO se consideran equivalentes aunque compartan dimensiones.'
            )
            meta['nota'] = meta['motivo_no_validado']
            return 'CANDIDATO_EXPERIMENTAL', png_bytes, meta
        return 'NO_RECUPERADO', None, dict(
            categoria_resultado='diagnostico',
            motivo_especifico='hipotesis_png_divergentes_pixeles_o_mascaras',
            equivalencia_pixeles=eq_reason,
            equivalencia_detalle=eq_details,
            diagnostico_deflate=base_diag,
            limites_aplicados=limites,
            motivo_avanzado=f'Abstención PNG: hipótesis divergentes en valores o máscaras ({eq_reason}).',
        )

    # Ambiguous geometry candidate saved ONLY as experimental non-validated candidate if enabled
    if getattr(settings, 'save_experimental_candidates', True) and ambiguous_candidates:
        cand = ambiguous_candidates[0]
        try:
            png_bytes = _encode_rgba_to_png_bytes(cand['rgba'])
            w, ch, h = cand['geometry']
            return 'CANDIDATO_EXPERIMENTAL', png_bytes, dict(
                ancho=w,
                alto=h,
                canales=ch,
                perfil=f'PNG candidato experimental ({cand["label"]})',
                categoria_resultado='candidato_experimental_no_validado',
                motivo_especifico='geometria_png_ambigua',
                motivo_no_validado=f'Geometría ambigua ({cand["reason"]}); NO validado.',
                procedencia_deflate=cand['provenance'],
                diagnostico_deflate=base_diag,
                limites_aplicados=limites,
                nota=f'Candidato experimental NO validado por geometría ambigua ({cand["reason"]}).',
            )
        except Exception:
            pass

    return 'NO_RECUPERADO', None, dict(
        categoria_resultado='diagnostico',
        motivo_especifico='bloque_k1_truncado_tabla_desconocida',
        diagnostico_deflate=base_diag,
        limites_aplicados=limites,
        motivo_avanzado=(
            f'Abstención honesta PNG Fase 4: {sc4["chains_reaching_anchor"]} cadenas al ancla, '
            f'0/{len(catalog)} tablas verificadas ({eob_passed} con EOB compatible).'
        ),
    )
