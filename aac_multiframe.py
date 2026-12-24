"""Independent recovery of grouped raw AAC-LC packets using FFmpeg only.

ADTS is used as a temporary input envelope, not as the output container:
a gap may hold several raw_data_blocks. Decode to PCM and store in FLAC,
instead of claiming the synthetic ADTS framing is an original AAC index.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import namedtuple
import re
import subprocess
import shutil
from png_recovery import RecoveryError
from video_recovery import adts, ffmpeg_run, verify

PROFILES = ((4, 2, 44100), (3, 2, 48000), (5, 2, 32000),
            (4, 1, 44100), (3, 1, 48000), (5, 1, 32000))
FPS = (15, 20, 23.976, 24, 25, 29.97, 30, 50, 59.94, 60)
Gap = namedtuple('Gap', 'data video_units')

def grouped_gaps(d, aus):
    # Small holes can occur at SEI or otherwise uninterrupted video boundaries.
    # Estimate cadence across substantial gaps only, not across every byte hole.
    gaps = []
    n = 0
    for a, b in zip(aus, aus[1:]):
        n += 1
        size = b[0] - a[1]
        if size >= 500:
            if size <= 8184:
                gaps.append(Gap(d[a[1]:b[0]], n))
            n = 0
    return gaps

def _decode_count(ffmpeg, src, rate, channels):
    # FFmpeg's native AAC decoder can consume multiple raw AAC blocks inside
    # a packet. Reset timestamps to the actual decoded sample count.
    md = ffmpeg_run(ffmpeg, ['-xerror', '-err_detect', 'explode', '-f', 'aac', '-i', src,
                              '-map', '0:a:0', '-af', 'asetpts=N/SR/TB',
                              '-c:a', 'pcm_s16le', '-f', 'framemd5', '-'])
    if not re.search(rb'#sample_rate 0: ' + str(rate).encode() + rb'\s', md):
        raise RecoveryError('Frecuencia del decodificador no coincide.')
    rows = [r.split(b',') for r in md.splitlines() if r and not r.startswith(b'#')]
    if not rows:
        raise RecoveryError('No se decodificaron muestras AAC.')
    durations = [int(x[3]) for x in rows]
    if any(x != 1024 for x in durations):
        raise RecoveryError('Duración de trama fuera de AAC-LC.')
    # PCM s16le: size = duration * channels * 2.
    if any(int(x[4]) != n * channels * 2 for x, n in zip(rows, durations)):
        raise RecoveryError('Canales AAC no coinciden.')
    return len(rows)

def _probe(gaps, ffmpeg, temp, idx, channels, rate):
    # Split failed groups recursively. Keep only fully decoding batches, in
    # physical order. No silence or invented frames are inserted.
    probe = temp / 'batch.aac'
    good, count = [], 0
    stack = [gaps]
    while stack:
        batch = stack.pop()
        if not batch:
            continue
        probe.write_bytes(b''.join(adts(g.data, idx, channels) for g in batch))
        try:
            decoded = _decode_count(ffmpeg, probe, rate, channels)
        except (RecoveryError, ValueError, subprocess.TimeoutExpired):
            if len(batch) > 1:
                mid = len(batch) // 2
                stack.append(batch[mid:]); stack.append(batch[:mid])
            continue
        if decoded < len(batch):
            continue
        count += decoded
        good.extend(batch)
    return good, count

def _cadence(good, nframes, rate):
    ratio = nframes / max(1, sum(g.video_units for g in good))
    return min((abs(rate / (1024 * f) - ratio) / ratio, f) for f in FPS)

def reconstruct(d, aus, out, ffmpeg, audio_configs=()):
    gaps = grouped_gaps(d, aus)
    if len(gaps) < 4:
        raise RecoveryError('No hay suficientes bloques AAC agrupados.')
    profiles = tuple(dict.fromkeys(tuple(audio_configs) + PROFILES))
    with TemporaryDirectory(prefix='olimpo_aac_grouped_') as td:
        td = Path(td)
        # A distributed sample limits expensive full probing of invalid profiles.
        sample = gaps[::max(1, len(gaps)//12)][:12]
        candidates = []
        for idx, ch, rate in profiles:
            partial, frames = _probe(sample, ffmpeg, td, idx, ch, rate)
            if len(partial) >= max(3, len(sample)//2) and frames >= 2*len(partial):
                candidates.append((len(partial), frames, idx, ch, rate))
        if not candidates:
            raise RecoveryError('No se validaron bloques AAC multitrama.')
        max_good = max(s[0] for s in candidates)
        scored = []
        for _, _, idx, ch, rate in [s for s in candidates if s[0] >= max_good-1]:
            good, nframes = _probe(gaps, ffmpeg, td, idx, ch, rate)
            if len(good) < 4 or nframes < max(30, 2*len(good)):
                continue
            error, fps = _cadence(good, nframes, rate)
            scored.append((good, nframes, error, fps, idx, ch, rate))
        if not scored:
            raise RecoveryError('No se validaron suficientes tramas AAC agrupadas.')
        max_frames = max(x[1] for x in scored)
        viable = [x for x in scored if x[1] >= .98*max_frames]
        good, nf, error, fps, idx, ch, rate = min(viable,
            key=lambda x: ((x[4],x[5],x[6]) not in audio_configs,x[2],-x[1]))
        reference = (idx,ch,rate) in audio_configs
        ambiguous = error > .05 or any(
            x[6] != rate and abs(x[2]-error)<.015 for x in viable)
        adtsfile = td / 'joined.aac'
        adtsfile.write_bytes(b''.join(adts(g.data,idx,ch) for g in good))
        if _decode_count(ffmpeg, adtsfile, rate, ch) != nf:
            raise RecoveryError('El conteo de audio conjunto no coincide.')
        flac = td / 'joined.flac'
        ffmpeg_run(ffmpeg, ['-xerror','-err_detect','explode','-f','aac','-i',adtsfile,
                            '-map','0:a:0','-af','asetpts=N/SR/TB','-c:a','flac','-sample_fmt','s32',flac])
        verify(ffmpeg, flac)
        with out.open('xb') as f:
            with flac.open('rb') as src:
                shutil.copyfileobj(src, f)
    return dict(muestras_aac=nf, bloques_audio_validados=len(good),
                bloques_audio_omitidos=len(gaps)-len(good), frecuencia_hz=rate,
                frecuencia_estimada=True, frecuencia_ambigua=ambiguous,
                frecuencia_origen='referencia compatible' if reference else 'cadencia aproximada',
                fps_video_estimado=fps, canales=ch, duracion_audio_s=round(nf*1024/rate,3),
                motor_aac='FFmpeg AAC multitrama → PCM/FLAC',
                perfil='Solo audio AAC agrupado (FLAC)',
                nota='Video no recuperado. Audio decodificado de bloques intactos; sin relleno. '
                     'Frecuencia inferida o tomada de referencia; puede haber saltos y no es el contenedor original.')
