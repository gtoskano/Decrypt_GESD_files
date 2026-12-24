"""Local, read-only GESD recovery. No uploads, no deletion, no key guessing."""
from dataclasses import dataclass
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
)
from gesd_inspect import format_matches_extension, inspect_file, sha256_file
from jpeg_profiles import load_profiles
from jpeg_recovery import reconstruct as native_jpeg
from jpeg_restart import reconstruct as restart_jpeg
from png_general import reconstruct as native_png
from video_recovery import indexed_mp4, recover_m4a, recover_mp4

EXTENSIONS = ('.png.gesd', '.jpg.gesd', '.jpeg.gesd', '.m4a.gesd', '.mp4.gesd')
VERSION = '0.5.0-dev'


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
    if key_type == 'offline_t1':
        return 'CLAVE_REQUERIDA_OFFLINE_T1'
    if key_type == 'online':
        return 'CLAVE_REQUERIDA_ONLINE'
    return ''


def recover_jpeg(d, out, settings):
    try:
        img, meta = native_jpeg(d, settings.jpeg_quality)
    except png.RecoveryError as initial:
        if 'JPEG_PROGRESIVO_SOF2' in str(initial):
            raise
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
                raise png.RecoveryError(
                    f'{initial} Reinicios: {restart} Una referencia JPEG compatible puede ayudar si faltan tablas DHT/DQT.'
                ) from initial
    with out.open('xb') as f:
        f.write(img)
    return meta


def recover_file(p, out, settings):
    p = Path(p)
    out = Path(out)
    result = {'archivo': p.name, 'estado': 'NO_RECUPERADO'}
    actual_out = out
    try:
        if not suitable(p):
            raise png.RecoveryError('Tipo no soportado o archivo no regular.')
        info = inspect_file(p)
        result.update(
            bytes_entrada=info.size,
            firma_real=info.header_detail,
            tipo_clave_gesd=info.key_type,
            bytes_sufijo_intacto=info.surviving_bytes,
        )
        if info.size > settings.max_mib * 1024 * 1024:
            raise png.RecoveryError('Límite de entrada superado; amplíe el límite si hay memoria suficiente.')
        # Streaming SHA-256 avoids keeping two full copies of large inputs in RAM.
        h = sha256_file(p)
        result['sha256_entrada'] = h
        if not info.has_marker:
            raise png.RecoveryError('Marcador GESD no encontrado; variante fuera del perfil.')
        if info.double_footer:
            raise png.RecoveryError('DOBLE_PIE_GESD: el archivo contiene un doble pie STOP/Djvu (posible doble cifrado).')
        if info.fully_encrypted:
            result['estado'] = 'CLAVE_REQUERIDA'
            result['diagnostico'] = _classify_diagnostic('', info.key_type)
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
                raise png.RecoveryError(
                    f'FIRMA_NO_COINCIDE: extensión .{ext} pero los 5 bytes iniciales intactos corresponden a {info.header_detail}.'
                )

        d = p.read_bytes()
        status = 'RECUPERACION_PARCIAL'
        if ext == 'png':
            recovered, meta = native_png(d, settings.width, settings.channels)
            with actual_out.open('xb') as f:
                f.write(recovered)
        elif ext in ('jpg', 'jpeg'):
            meta = recover_jpeg(d, actual_out, settings)
        else:
            ffmpeg = settings.ffmpeg or nearby(('ffmpeg.exe', 'ffmpeg')) or shutil.which('ffmpeg')
            if not ffmpeg:
                raise png.RecoveryError('Falta FFmpeg; seleccione el ejecutable en Opciones.')
            faad = settings.faad or nearby(('libfaad-2.dll', 'libfaad.dll', 'faad.dll', 'libfaad.so.2'))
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
                                try:
                                    meta = recover_aac_standalone(d, audio_out, ffmpeg, settings.reference_dir, faad=faad)
                                    actual_out = audio_out
                                    status = 'RECUPERACION_PARCIAL_SOLO_AUDIO'
                                except png.RecoveryError as aac_err:
                                    extra = f' untrunc: {untrunc_err}' if untrunc_err else ''
                                    raise png.RecoveryError(
                                        f'{initial} Referencias AVC: {ref_err}{extra} Audio AAC independiente: {aac_err}'
                                    ) from initial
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
        # Clean up any partial file if validation failed before completion.
        if result['estado'] not in ('RECUPERACION_PARCIAL', 'RECUPERACION_PARCIAL_SOLO_AUDIO'):
            for candidate in (actual_out, out):
                if candidate.exists():
                    try:
                        candidate.unlink()
                    except OSError:
                        pass
    return result


def _validate_settings(settings):
    if (
        not 1 <= settings.width <= 10000
        or settings.channels not in (3, 4)
        or not 0 <= settings.jpeg_quality <= 100
        or not 1 <= settings.max_mib <= 1024
    ):
        raise ValueError('Opciones fuera de rango.')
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


def run(files, dest, settings, progress=lambda *a: None, cancel=lambda: False, resume_dir=None):
    _validate_settings(settings)
    load_profiles.cache_clear()
    files = list(dict.fromkeys(Path(p).resolve() for p in files if suitable(Path(p))))
    if not files:
        raise ValueError('No hay archivos reconocidos.')
    if resume_dir is not None:
        run_dir = Path(resume_dir).resolve()
        if not run_dir.is_dir():
            raise ValueError('Carpeta de lote a reanudar inexistente.')
        results = _load_existing_results(run_dir)
        done_keys = {
            (r.get('archivo'), r.get('sha256_entrada'))
            for r in results
            if r.get('archivo') and r.get('sha256_entrada')
        }
    else:
        dest = Path(dest).resolve()
        if not dest.is_dir():
            raise ValueError('Seleccione carpeta de destino existente.')
        run_dir = dest / ('Olimpo_Recovery_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:8])
        run_dir.mkdir(exist_ok=False)
        results = []
        done_keys = set()

    for i, p in enumerate(files, 1):
        if cancel():
            break
        if done_keys:
            try:
                sig = (p.name, sha256_file(p))
            except OSError:
                sig = None
            if sig in done_keys:
                prev = next((r for r in results if (r.get('archivo'), r.get('sha256_entrada')) == sig), None)
                progress(i, len(files), p.name, prev)
                continue
        progress(i - 1, len(files), p.name, None)
        stem, ext = media_name(p)
        out = run_dir / (stem + '_RECUPERACION_PARCIAL.' + ext)
        if out.exists():
            out = run_dir / (stem + '_' + uuid4().hex[:8] + '_RECUPERACION_PARCIAL.' + ext)
        r = recover_file(p, out, settings)
        if r['estado'] not in ('RECUPERACION_PARCIAL', 'RECUPERACION_PARCIAL_SOLO_AUDIO') and out.exists():
            out.unlink()
        results.append(r)
        progress(i, len(files), p.name, r)
        write_report(run_dir, results, len(files))
    write_report(run_dir, results, len(files))
    return run_dir, results


def _atomic_write_text(path, content, encoding='utf-8'):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding=encoding, newline='') as f:
        f.write(content)
    os.replace(tmp, path)


def write_report(run_dir, results, total):
    run_dir = Path(run_dir)
    fields = list(dict.fromkeys(k for r in results for k in r)) or ['archivo', 'estado']
    csv_tmp = run_dir / 'resultados.csv.tmp'
    with csv_tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        # Prevent CSV formula injection when opened in spreadsheet apps.
        for r in results:
            w.writerow({
                k: "'" + v if isinstance(v, str) and v.startswith(('=', '+', '-', '@', '\t', '\r')) else v
                for k, v in r.items()
            })
    os.replace(csv_tmp, run_dir / 'resultados.csv')
    payload = json.dumps(
        dict(version=VERSION, solicitados=total, procesados=len(results), resultados=results),
        ensure_ascii=False,
        indent=2,
    )
    _atomic_write_text(run_dir / 'resultados.json', payload, encoding='utf-8')
