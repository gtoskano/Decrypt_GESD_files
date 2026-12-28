"""Local, read-only GESD recovery. No uploads, no deletion, no key guessing."""
from dataclasses import dataclass
from tempfile import TemporaryDirectory
from ctypes.util import find_library
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import csv
import hashlib
import json
import os
import re
import shutil
import sys

import png_recovery as png
from avc_reference import (
    reconstruct as reference_mp4,
    recover_aac_standalone,
    recover_with_untrunc,
    candidate_access_units,
    _collect_references,
)
from aac_multiframe import reconstruct as grouped_audio, grouped_gaps
from advanced_recovery import reconstruct_jpeg_advanced, reconstruct_png_advanced
from backup_search import BackupIndex
from gesd_inspect import format_matches_extension, inspect_file, sha256_file
from jpeg_profiles import load_profiles
from jpeg_progressive import classify_jpeg_suffix, reconstruct_progressive_ac
from jpeg_recovery import reconstruct as native_jpeg
from jpeg_restart import reconstruct as restart_jpeg
from png_general import reconstruct as native_png
from video_recovery import indexed_mp4, recover_m4a, recover_mp4, extract_audio_config_from_moov

EXTENSIONS = ('.png.gesd', '.jpg.gesd', '.jpeg.gesd', '.m4a.gesd', '.mp4.gesd')
VERSION = '0.6.1-rc1'


@dataclass
class Settings:
    width: int = 1242
    channels: int = 3
    jpeg_quality: int = 0
    ffmpeg: str = ''
    faad: str = ''
    max_mib: int = 256
    reference_dir: str = ''
    untrunc: str = ''
    backup_dir: str = ''
    advanced_mode: bool = True
    save_experimental_candidates: bool = True
    max_advanced_seconds: float = 45.0


def nearby(names):
    base = Path(sys.executable).resolve().parent if getattr(sys, 'frozen', False) else Path(__file__).resolve().parent
    for folder in (base, base / 'bin'):
        for name in names:
            f = folder / name
            if f.is_file():
                return str(f)
    return None


def media_name(p):
    m = re.fullmatch(r'(.+)\.(png|jpe?g|m4a|mp4)(\s*\(\d+\))?\.gesd', p.name, re.I)
    if not m:
        return None
    return m[1] + (m[3] or ''), m[2].lower()


def suitable(p):
    return bool(media_name(p)) and not p.is_symlink() and p.is_file()


def collect(folder):
    ps = []
    for root, dirs, files in os.walk(folder, followlinks=False):
        dirs[:] = sorted(
            d for d in dirs
            if not d.startswith('Olimpo_Recovery_') and not (Path(root) / d).is_symlink()
        )
        ps.extend(p for f in sorted(files) if suitable(p := Path(root) / f))
    return ps


def digest(d):
    return hashlib.sha256(d).hexdigest()


def _classify_diagnostic(msg, key_type=''):
    if 'JPEG_PROGRESIVO_SOF2' in msg:
        return 'JPEG_PROGRESIVO_SOF2'
    if 'JPEG_PROGRESIVO_SOLO_REFINAMIENTO' in msg:
        return 'JPEG_PROGRESIVO_SOLO_REFINAMIENTO'
    if 'JPEG_ENTROPIA_NO_SINCRONIZADA' in msg:
        return 'JPEG_ENTROPIA_NO_SINCRONIZADA'
    if 'JPEG_SIN_ENTROPIA_VALIDA' in msg:
        return 'JPEG_SIN_ENTROPIA_VALIDA'
    if 'PNG_DEPENDENCIA_LZ77' in msg:
        return 'PNG_DEPENDENCIA_LZ77'
    if 'PNG_DEPENDENCIA_VERTICAL' in msg:
        return 'PNG_DEPENDENCIA_VERTICAL'
    if 'FIRMA_NO_COINCIDE' in msg:
        return 'FIRMA_NO_COINCIDE'
    if 'DOBLE_PIE_GESD' in msg:
        return 'DOBLE_PIE_GESD'
    if 'No se encontró EOI JPEG' in msg:
        return 'JPEG_SIN_EOI'
    if 'No se pudo sincronizar JPEG' in msg:
        return 'JPEG_SIN_SINCRONIZACION'
    if 'SPS/PPS perdidos' in msg:
        return 'MP4_SIN_SPS_PPS'
    if not msg and key_type == 'offline_t1':
        return 'CLAVE_REQUERIDA_OFFLINE_T1'
    if not msg and key_type == 'online':
        return 'CLAVE_REQUERIDA_ONLINE'
    return ''


def recover_jpeg(d, out, settings):
    try:
        img, meta = native_jpeg(d, settings.jpeg_quality)
    except png.RecoveryError as initial:
        if 'JPEG_PROGRESIVO_SOF2' in str(initial):
            try:
                img, meta = reconstruct_progressive_ac(d)
            except png.RecoveryError as prog_err:
                raise png.RecoveryError(f'{initial} {prog_err}') from initial
        else:
            try:
                img, meta = restart_jpeg(d, settings.jpeg_quality)
            except png.RecoveryError as restart:
                for ref in load_profiles(settings.reference_dir):
                    try:
                        img, meta = native_jpeg(d, settings.jpeg_quality, ref)
                        break
                    except png.RecoveryError:
                        try:
                            img, meta = restart_jpeg(d, settings.jpeg_quality, ref)
                            break
                        except png.RecoveryError:
                            continue
                else:
                    diag_code, bstats = classify_jpeg_suffix(d)
                    stat_txt = (
                        f' [{diag_code}: FF00/KB={bstats.get("ff00_por_kb")}, '
                        f'bits1={bstats.get("porcentaje_bits_1")}%, '
                        f'H={bstats.get("entropia_bytes")}]'
                        if bstats and 'ff00_por_kb' in bstats
                        else (f' [{diag_code}]' if diag_code else '')
                    )
                    raise png.RecoveryError(
                        f'{initial} Reinicios: {restart}{stat_txt} '
                        f'Una referencia JPEG con tablas DHT idénticas puede ayudar si faltan tablas.'
                    ) from initial
    with out.open('xb') as f:
        f.write(img)
    return meta


def _recover_staged(p, out, settings, backups=None, progress_cb=None, cancel=None):
    p = Path(p)
    out = Path(out)
    result = {'archivo': p.name, 'estado': 'NO_RECUPERADO'}
    actual_out = out
    emit = progress_cb if callable(progress_cb) else (lambda _m: None)
    is_canceled = cancel if callable(cancel) else (lambda: False)
    try:
        if is_canceled():
            result['motivo_especifico'] = 'cancelado_por_usuario'
            raise png.RecoveryError('Cancelado por el usuario.')
        if not suitable(p):
            result['motivo_especifico'] = 'tipo_no_soportado'
            raise png.RecoveryError('Tipo no soportado o archivo no regular.')
        info = inspect_file(p)
        result.update(
            bytes_entrada=info.size,
            firma_real=info.header_detail,
            tipo_clave_gesd=info.key_type,
            bytes_sufijo_intacto=info.surviving_bytes,
        )
        if info.size > settings.max_mib * 1024 * 1024:
            result['motivo_especifico'] = 'limite_tamano_excedido'
            raise png.RecoveryError('Límite de entrada superado; amplíe el límite si hay memoria suficiente.')
        # Streaming SHA-256 avoids keeping two full copies of large inputs in RAM.
        h = sha256_file(p)
        result['sha256_entrada'] = h
        if not info.has_marker:
            result['motivo_especifico'] = 'sin_marcador_gesd'
            raise png.RecoveryError('Marcador GESD no encontrado; variante fuera del perfil.')
        if info.double_footer:
            result['motivo_especifico'] = 'doble_pie_gesd'
            raise png.RecoveryError('DOBLE_PIE_GESD: el archivo contiene un doble pie STOP/Djvu (posible doble cifrado).')
        if backups is not None:
            emit('Buscando coincidencia en respaldos…')
            d_backup = p.read_bytes()
            ff = settings.ffmpeg or nearby(('ffmpeg.exe','ffmpeg')) or shutil.which('ffmpeg')
            match, review = backups.match(d_backup, p.name[:-5], settings.max_mib*1024*1024, ff)
            del d_backup
            if review:
                result['respaldos_por_revisar'] = review
            if match:
                entry, recovered = match
                ext = Path(entry.name).suffix.lower()
                actual_out = out.with_name(out.stem.replace('_RECUPERACION_PARCIAL','') + '_RESPALDO_COINCIDENTE' + ext)
                with actual_out.open('xb') as f:
                    f.write(recovered)
                if sha256_file(p) != h:
                    raise png.RecoveryError('La entrada cambió durante el análisis.')
                result.update(estado='RESPALDO_COINCIDENTE', salida=actual_out.name,
                              sha256_salida=sha256_file(actual_out), respaldo_origen=entry.label,
                              nota='Copia sana de respaldo con longitud, prefijo y sufijo intacto idénticos; '
                                   'el tramo cifrado no pudo autenticarse. No es descifrado.')
                return result
        if info.fully_encrypted:
            result['estado'] = 'CLAVE_REQUERIDA'
            result['diagnostico'] = _classify_diagnostic('', info.key_type)
            result['motivo_especifico'] = result['diagnostico'].lower() if result['diagnostico'] else 'archivo_completamente_cifrado'
            key_hint = (
                ' Indicador de pie: clave OFFLINE (t1); verifique con el descifrador oficial de Emsisoft sobre una copia.'
                if info.key_type == 'offline_t1'
                else ' Indicador de pie: clave ONLINE (no descifrable sin clave privada o respaldo).'
                if info.key_type == 'online'
                else ''
            )
            raise png.RecoveryError(
                'El archivo cabe por completo en el prefijo cifrado observado; no hay sufijo recuperable por reconstrucción. '
                'Se necesita una clave válida o respaldo.' + key_hint
            )

        ext = media_name(p)[1]
        if not format_matches_extension(info.real_format, ext):
            # If a real PNG was renamed with a .jpg/.jpeg extension, route safely to PNG recovery.
            if ext in ('jpg', 'jpeg') and info.real_format == 'png':
                ext = 'png'
                actual_out = out.with_suffix('.png')
                result['nota_firma'] = 'Extensión .jpg/.jpeg pero firma inicial real es PNG; se intenta reconstrucción PNG.'
            else:
                result['motivo_especifico'] = 'firma_no_coincide'
                raise png.RecoveryError(
                    f'FIRMA_NO_COINCIDE: extensión .{ext} pero los 5 bytes iniciales intactos corresponden a {info.header_detail}.'
                )

        d = p.read_bytes()
        result['modo_avanzado'] = bool(settings.advanced_mode)
        status = 'RECUPERACION_PARCIAL'
        if ext == 'png':
            try:
                emit('PNG: intentando reconstrucción convencional…')
                recovered, meta = native_png(d, settings.width, settings.channels)
                with actual_out.open('xb') as f:
                    f.write(recovered)
                meta.setdefault('categoria_resultado', 'recuperacion_parcial_validada')
            except png.RecoveryError as png_err:
                if not settings.advanced_mode or is_canceled():
                    if is_canceled():
                        result['motivo_especifico'] = 'cancelado_por_usuario'
                    raise
                emit('PNG: activando recuperación avanzada Fase 3/4…')
                adv_status, adv_img, adv_meta = reconstruct_png_advanced(d, settings, progress_cb=emit, cancel=is_canceled)
                if adv_status == 'RECUPERACION_PARCIAL' and adv_img is not None:
                    with actual_out.open('xb') as f:
                        f.write(adv_img)
                    meta = adv_meta
                elif adv_status == 'CANDIDATO_EXPERIMENTAL' and adv_img is not None:
                    actual_out = actual_out.with_name(
                        actual_out.stem.replace('_RECUPERACION_PARCIAL', '') + '_CANDIDATO_NO_VALIDADO.png'
                    )
                    with actual_out.open('xb') as f:
                        f.write(adv_img)
                    status = 'CANDIDATO_EXPERIMENTAL'
                    meta = adv_meta
                else:
                    result['diagnostico_avanzado'] = adv_meta
                    if adv_meta.get('motivo_especifico'):
                        result['motivo_especifico'] = adv_meta['motivo_especifico']
                    raise png.RecoveryError(f'{png_err} Modo avanzado: {adv_meta.get("motivo_avanzado", "")}') from png_err
        elif ext in ('jpg', 'jpeg'):
            try:
                emit('JPEG: intentando reconstrucción convencional…')
                meta = recover_jpeg(d, actual_out, settings)
                meta.setdefault('categoria_resultado', 'recuperacion_parcial_validada')
            except png.RecoveryError as jpg_err:
                if not settings.advanced_mode or is_canceled():
                    if is_canceled():
                        result['motivo_especifico'] = 'cancelado_por_usuario'
                    raise
                emit('JPEG: activando recuperación avanzada Fase 3/4…')
                adv_status, adv_img, adv_meta = reconstruct_jpeg_advanced(d, settings, progress_cb=emit, cancel=is_canceled)
                if adv_status == 'RECUPERACION_PARCIAL' and adv_img is not None:
                    with actual_out.open('xb') as f:
                        f.write(adv_img)
                    meta = adv_meta
                elif adv_status == 'CANDIDATO_EXPERIMENTAL' and adv_img is not None:
                    actual_out = actual_out.with_name(
                        actual_out.stem.replace('_RECUPERACION_PARCIAL', '') + '_CANDIDATO_NO_VALIDADO.jpg'
                    )
                    with actual_out.open('xb') as f:
                        f.write(adv_img)
                    status = 'CANDIDATO_EXPERIMENTAL'
                    meta = adv_meta
                else:
                    result['diagnostico_avanzado'] = adv_meta
                    if adv_meta.get('motivo_especifico'):
                        result['motivo_especifico'] = adv_meta['motivo_especifico']
                    raise png.RecoveryError(f'{jpg_err} Modo avanzado: {adv_meta.get("motivo_avanzado", "")}') from jpg_err
        else:
            ffmpeg = settings.ffmpeg or nearby(('ffmpeg.exe', 'ffmpeg')) or shutil.which('ffmpeg')
            if not ffmpeg:
                raise png.RecoveryError('Falta FFmpeg; seleccione el ejecutable en Opciones.')
            faad = settings.faad or nearby(('libfaad-2.dll', 'libfaad.dll', 'faad.dll', 'libfaad.so.2')) or (find_library('faad') if os.name != 'nt' else None)
            untrunc = settings.untrunc or nearby(('untrunc.exe', 'untrunc')) or shutil.which('untrunc')
            if ext == 'm4a':
                meta = recover_m4a(d, actual_out, ffmpeg)
            else:
                try:
                    meta = indexed_mp4(d, actual_out, ffmpeg)
                except png.RecoveryError:
                    try:
                        meta = recover_mp4(d, actual_out, ffmpeg, faad)
                    except png.RecoveryError as initial:
                        try:
                            meta = reference_mp4(d, actual_out, ffmpeg, settings.reference_dir, faad=faad)
                        except png.RecoveryError as ref_err:
                            untrunc_err = None
                            if untrunc and settings.reference_dir:
                                try:
                                    meta = recover_with_untrunc(d, actual_out, ffmpeg, untrunc, settings.reference_dir)
                                except png.RecoveryError as u_err:
                                    untrunc_err = u_err
                                else:
                                    untrunc_err = False
                            if untrunc_err is not False:
                                # Independent audio-only fallback when H.264 video cannot be validated.
                                audio_out = out.with_name(out.stem.replace('_RECUPERACION_PARCIAL', '_SOLO_AUDIO_PARCIAL') + '.m4a')
                                if audio_out.exists():
                                    audio_out = out.with_name(out.stem + '_' + uuid4().hex[:8] + '_SOLO_AUDIO_PARCIAL.m4a')
                                flac_out = audio_out.with_suffix('.flac')
                                payload = d[png.KNOWN_PREFIX:-png.FOOTER]
                                configs = []
                                for ref in _collect_references(settings.reference_dir):
                                    try:
                                        cfg=extract_audio_config_from_moov(ref.read_bytes())
                                        if cfg and cfg not in configs:configs.append(cfg)
                                    except (OSError, png.RecoveryError):
                                        continue
                                aus = candidate_access_units(payload)
                                groups = grouped_gaps(payload, aus)
                                # Preserve the original single-packet M4A path
                                # for ordinary interleaving. Group-heavy clips
                                # need the FFmpeg multiframe PCM/FLAC path first.
                                group_heavy = len(groups)>=4 and sum(len(g.data)>2048 for g in groups)>=len(groups)/2
                                plans = ('grouped','single') if group_heavy else ('single','grouped')
                                errors=[]
                                for plan in plans:
                                    try:
                                        if plan=='grouped':
                                            meta = grouped_audio(payload, aus, flac_out, ffmpeg, configs)
                                            actual_out = flac_out
                                        else:
                                            meta = recover_aac_standalone(d, audio_out, ffmpeg, settings.reference_dir, faad=faad)
                                            actual_out = audio_out
                                        status = 'RECUPERACION_PARCIAL_SOLO_AUDIO'
                                        break
                                    except png.RecoveryError as err:
                                        errors.append(f'{plan}: {err}')
                                else:
                                    extra = f' untrunc: {untrunc_err}' if untrunc_err else ''
                                    raise png.RecoveryError(f'{initial} Referencias AVC: {ref_err}{extra} Audio AAC: {"; ".join(errors)}') from initial
        # Release input buffer before re-hashing source file via streaming.
        del d
        if sha256_file(p) != h:
            raise png.RecoveryError('La entrada cambió durante el análisis.')
        result.update(
            meta,
            estado=status,
            salida=actual_out.name,
            sha256_salida=sha256_file(actual_out),
        )
    except Exception as exc:
        msg = f'{type(exc).__name__}: {exc}'
        result['motivo'] = msg
        diag = _classify_diagnostic(msg, result.get('tipo_clave_gesd', ''))
        if diag:
            result['diagnostico'] = diag
        result.setdefault('motivo_especifico', diag.lower() if diag else 'error_reconstruccion')
        # Clean up any partial file if validation failed before completion.
        if result['estado'] not in ('RECUPERACION_PARCIAL', 'RECUPERACION_PARCIAL_SOLO_AUDIO', 'CANDIDATO_EXPERIMENTAL'):
            for candidate in (actual_out, out):
                if candidate.exists():
                    try:
                        candidate.unlink()
                    except OSError:
                        pass
    return result


SUCCESS_STATES = ('RECUPERACION_PARCIAL', 'RECUPERACION_PARCIAL_SOLO_AUDIO', 'RESPALDO_COINCIDENTE')
PUBLISHABLE_STATES = SUCCESS_STATES + ('CANDIDATO_EXPERIMENTAL',)


def recover_file(p, out, settings, backups=None, progress_cb=None, cancel=None):
    p, out = Path(p), Path(out)
    result = {'archivo': p.name, 'estado': 'NO_RECUPERADO'}
    if not out.parent.is_dir():
        return dict(result, motivo='Carpeta de destino inexistente.', motivo_especifico='destino_inexistente')
    if out.exists() or out.is_symlink():
        return dict(result, motivo='Destino ya existe; no se modifica.', motivo_especifico='destino_ya_existe')
    try:
        with TemporaryDirectory(prefix='.olimpo_stage_', dir=out.parent) as stage:
            r = _recover_staged(p, Path(stage) / out.name, settings, backups, progress_cb=progress_cb, cancel=cancel)
            r['origen'] = str(p.resolve())
            if r['estado'] not in PUBLISHABLE_STATES:
                r.setdefault('categoria_resultado', 'clave_requerida' if r['estado'] == 'CLAVE_REQUERIDA' else 'diagnostico')
                r.setdefault('motivo_especifico', 'no_recuperado')
                return r
            name = r.get('salida', '')
            if Path(name).name != name:
                raise png.RecoveryError('Nombre de salida inválido.')
            staged = Path(stage) / name
            if r['estado'] == 'CANDIDATO_EXPERIMENTAL':
                cand_dir = out.parent / 'candidatos_experimentales'
                cand_dir.mkdir(exist_ok=True)
                published = cand_dir / name
                if published.exists():
                    published = cand_dir / (Path(name).stem + '_' + uuid4().hex[:8] + Path(name).suffix)
                r['salida'] = f'candidatos_experimentales/{published.name}'
                r['ruta_salida'] = str(published)
                r.setdefault('categoria_resultado', 'candidato_experimental_no_validado')
            else:
                published = out.parent / name
                r['ruta_salida'] = str(published)
                r.setdefault(
                    'categoria_resultado',
                    'respaldo_coincidente' if r['estado'] == 'RESPALDO_COINCIDENTE' else 'recuperacion_parcial_validada',
                )
            if not staged.is_file() or staged.is_symlink():
                raise png.RecoveryError('No se produjo salida validada.')
            # Same-volume hard-link publishes the complete validated file
            # atomically and fails if the destination already exists.
            try:
                os.link(staged, published)
            except FileExistsError:
                raise
            except OSError:
                # FAT/exFAT and some network mounts lack hard-links. Use
                # exclusive creation, never overwrite. Remove only our newly
                # created output on failed copy, checking identity first.
                identity = None
                try:
                    with staged.open('rb') as src, published.open('xb') as dst:
                        identity = os.fstat(dst.fileno())
                        shutil.copyfileobj(src, dst, 1024 * 1024)
                    if sha256_file(published) != r['sha256_salida']:
                        raise png.RecoveryError('La salida no coincide con la copia validada.')
                except BaseException:
                    if identity is not None:
                        try:
                            if not published.is_symlink() and os.path.samestat(identity, published.stat()):
                                published.unlink()
                        except OSError:
                            pass
                    raise
            return r
    except Exception as exc:
        return dict(result, motivo=f'{type(exc).__name__}: {exc}', motivo_especifico='error_inesperado')


def _validate_settings(settings):
    if (
        not 1 <= settings.width <= 10000
        or settings.channels not in (3, 4)
        or not 0 <= settings.jpeg_quality <= 100
        or not 1 <= settings.max_mib <= 1024
        or not 1.0 <= float(getattr(settings, 'max_advanced_seconds', 45.0)) <= 600.0
    ):
        raise ValueError('Opciones fuera de rango.')
    if settings.backup_dir and not Path(settings.backup_dir).is_dir():
        raise ValueError('Carpeta de respaldo inexistente.')
    if settings.reference_dir and not Path(settings.reference_dir).is_dir():
        raise ValueError('Carpeta de referencia inexistente.')


def _load_existing_results(run_dir):
    report = Path(run_dir) / 'resultados.json'
    if not report.is_file():
        return []
    try:
        data = json.loads(report.read_text(encoding='utf-8'))
        rows = data.get('resultados', [])
        return rows if isinstance(rows, list) else []
    except (OSError, json.JSONDecodeError, AttributeError):
        return []


def run(files, dest, settings, progress=lambda *a: None, cancel=lambda: False, resume_dir=None, source_roots=(), detail_cb=None):
    _validate_settings(settings)
    load_profiles.cache_clear()
    backups = BackupIndex(settings.backup_dir) if settings.backup_dir else None
    files = list(dict.fromkeys(Path(p).resolve() for p in files if suitable(Path(p))))
    if not files:
        raise ValueError('No hay archivos reconocidos.')
    target = Path(resume_dir if resume_dir is not None else dest).resolve()
    for root in source_roots:
        if target.is_relative_to(Path(root).resolve()):
            raise ValueError('Seleccione destino fuera de las carpetas de entrada.')
    if resume_dir is not None:
        run_dir = Path(resume_dir).resolve()
        if not run_dir.is_dir() or not run_dir.name.startswith('Olimpo_Recovery_') or not (run_dir/'resultados.json').is_file():
            raise ValueError('Carpeta de lote a reanudar inexistente.')
        results = _load_existing_results(run_dir)
        done_keys = {}
        for r in results:
            name=r.get('salida','')
            candidate=run_dir/name
            if (r.get('estado') in SUCCESS_STATES and name and Path(name).name==name
                and candidate.is_file() and not candidate.is_symlink()
                and r.get('sha256_salida')==sha256_file(candidate)):
                done_keys[(r.get('origen'),r.get('archivo'), r.get('sha256_entrada'))]=r
    else:
        dest = Path(dest).resolve()
        if not dest.is_dir():
            raise ValueError('Seleccione carpeta de destino existente.')
        run_dir = dest / ('Olimpo_Recovery_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:8])
        run_dir.mkdir(exist_ok=False)
        results = []
        done_keys = {}

    for i, p in enumerate(files, 1):
        if cancel():
            break
        if resume_dir is not None:
            try:
                sig = (str(p),p.name,sha256_file(p))
            except OSError:
                sig = None
            if sig in done_keys:
                progress(i, len(files), p.name, done_keys[sig])
                continue
            # Retry unresolved/missing outputs with new settings; do not duplicate rows.
            if sig:
                results=[r for r in results if not (r.get('archivo')==p.name and r.get('sha256_entrada')==sig[2] and r.get('origen') in (None,str(p)))]
        progress(i - 1, len(files), p.name, None)
        stem, ext = media_name(p)
        out = run_dir / (stem + '_RECUPERACION_PARCIAL.' + ext)
        if any(x.name.startswith(stem + '_') for x in run_dir.iterdir()):
            out = run_dir / (stem + '_' + uuid4().hex[:8] + '_RECUPERACION_PARCIAL.' + ext)
        sub_cb = (lambda msg, idx=i - 1, tot=len(files), nm=p.name: detail_cb(idx, tot, nm, msg)) if callable(detail_cb) else None
        r = recover_file(p, out, settings, backups, progress_cb=sub_cb, cancel=cancel)
        results.append(r)
        progress(i, len(files), p.name, r)
        write_report(run_dir, results, len(files))
    write_report(run_dir, results, len(files))
    return run_dir, results


def _atomic_write_text(path, content, encoding='utf-8'):
    tmp = path.with_name(path.name + '.' + uuid4().hex + '.tmp')
    with tmp.open('x', encoding=encoding, newline='') as f:
        f.write(content)
    os.replace(tmp, path)


def _csv_safe_value(v):
    if isinstance(v, (dict, list)):
        v = json.dumps(v, ensure_ascii=False, separators=(',', ':'))
    if isinstance(v, str) and v.startswith(('=', '+', '-', '@', '\t', '\r')):
        return "'" + v
    return v


def write_report(run_dir, results, total):
    run_dir = Path(run_dir)
    fields = list(dict.fromkeys(k for r in results for k in r)) or ['archivo', 'estado']
    csv_tmp = run_dir / ('resultados.csv.' + uuid4().hex + '.tmp')
    with csv_tmp.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        # Prevent CSV formula injection when opened in spreadsheet apps.
        for r in results:
            w.writerow({k: _csv_safe_value(v) for k, v in r.items()})
    os.replace(csv_tmp, run_dir / 'resultados.csv')
    resumen = dict(
        parciales_validadas=sum(r.get('estado') in ('RECUPERACION_PARCIAL', 'RECUPERACION_PARCIAL_SOLO_AUDIO') for r in results),
        candidatos_experimentales_no_validados=sum(r.get('estado') == 'CANDIDATO_EXPERIMENTAL' for r in results),
        respaldos_coincidentes=sum(r.get('estado') == 'RESPALDO_COINCIDENTE' for r in results),
        clave_requerida=sum(r.get('estado') == 'CLAVE_REQUERIDA' for r in results),
        no_recuperados=sum(r.get('estado') == 'NO_RECUPERADO' for r in results),
    )
    payload = json.dumps(
        dict(version=VERSION, solicitados=total, procesados=len(results), resumen=resumen, resultados=results),
        ensure_ascii=False,
        indent=2,
    )
    _atomic_write_text(run_dir / 'resultados.json', payload, encoding='utf-8')


