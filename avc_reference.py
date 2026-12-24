"""H.264/AAC codec reference and independent carving for indexless MP4 suffixes.

Extract only decoder parameters (SPS/PPS and AudioSpecificConfig) from an
independently supplied healthy MP4/MOV/M4A; never copy reference media payload.
Supports:
- Interleaved H.264 + AAC payloads (does not require contiguous video NALs).
- Multi-slice frames, AUD (9), SEI (6), and embedded SPS/PPS (7/8).
- Single-IDR clips and retention of the final GOP.
- Lossless H.264 remux (`-c:v copy`) preferred over re-encoding (`libx264`/`mpeg4`).
- Independent AAC audio carving validated strictly by FFmpeg (with or without FAAD2),
  capable of muxing audio with recovered video OR rescuing standalone `.m4a` audio
  when video cannot be validated.
- Optional external `untrunc` CLI fallback (never bundled).
"""
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from png_recovery import RecoveryError, KNOWN_PREFIX, FOOTER
from video_recovery import (
    AAC_RATES,
    adts,
    decode_aac_buffer_faad,
    extract_audio_config_from_moov,
    ffmpeg_run,
    verify,
)

START = b'\0\0\0\1'
_VALID_AUX_NALS = {6, 7, 8, 9, 12}
_COMMON_AAC_PROFILES = ((3, 2, 48000), (4, 2, 44100), (3, 1, 48000), (4, 1, 44100))


def _has_encoder(ffmpeg, name):
    kw = {'creationflags': getattr(subprocess, 'CREATE_NO_WINDOW', 0)} if os.name == 'nt' else {}
    try:
        r = subprocess.run([str(ffmpeg), '-hide_banner', '-nostdin', '-encoders'], capture_output=True, timeout=15, **kw)
        return name.encode() in r.stdout
    except (OSError, subprocess.TimeoutExpired):
        return False


def parameters(p, ffmpeg):
    # h264_mp4toannexb exposes SPS/PPS without depending on the input sample
    # layout. Limit output to one packet and do not reuse reference pictures.
    raw = ffmpeg_run(ffmpeg, ['-i', p, '-map', '0:v:0', '-frames:v', '1', '-c', 'copy', '-bsf:v', 'h264_mp4toannexb', '-f', 'h264', '-'])
    units = re.split(rb'\x00\x00\x00?\x01', raw)
    useful = [n for n in units if n and n[0] & 31 in (7, 8)]
    if not useful or {n[0] & 31 for n in useful} != {7, 8}:
        raise RecoveryError('Referencia sin SPS y PPS H.264.')
    prefix = b''.join(START + n for n in useful)
    if len(prefix) > 65536:
        raise RecoveryError('Configuración AVC excesiva.')
    kw = {'creationflags': getattr(subprocess, 'CREATE_NO_WINDOW', 0)} if os.name == 'nt' else {}
    r = subprocess.run([str(ffmpeg), '-hide_banner', '-nostdin', '-i', str(p)], capture_output=True, timeout=30, **kw)
    match = re.search(rb'([\d.]+) fps', r.stderr)
    rate = float(match[1]) if match else 30.0
    if not 1 <= rate <= 120:
        rate = 30.0
    return prefix, rate


def _collect_references(folder, max_files=200, max_refs=16):
    if not folder or not Path(folder).is_dir():
        return []
    refs = []
    scanned = 0
    for root, dirs, files in os.walk(folder, followlinks=False):
        dirs[:] = sorted(
            d for d in dirs
            if not d.startswith('Olimpo_Recovery_') and not (Path(root) / d).is_symlink()
        )
        for name in sorted(files):
            if scanned >= max_files or len(refs) >= max_refs:
                return refs
            p = Path(root) / name
            if p.is_symlink() or not p.is_file() or p.suffix.lower() not in ('.mp4', '.mov', '.m4v', '.m4a'):
                continue
            scanned += 1
            refs.append(p)
    return refs


def slice_header_info(n):
    """Parse (first_mb_in_slice, slice_type, pps_id, kind) from an H.264 slice NAL."""
    if not n or n[0] & 0x80 or n[0] & 31 not in (1, 5):
        return None
    bits = ''.join(f'{x:08b}' for x in n[1:6])
    pos = 0

    def ue():
        nonlocal pos
        a = pos
        while pos < len(bits) and bits[pos] == '0':
            pos += 1
        k = pos - a
        pos += 1
        if k > 12 or pos + k > len(bits):
            raise ValueError()
        v = int(bits[pos:pos + k] or '0', 2) + (1 << k) - 1
        pos += k
        return v

    try:
        first = ue()
        kind = ue()
        pps = ue()
    except ValueError:
        return None
    if kind not in (0, 1, 2, 5, 6, 7) or pps > 31:
        return None
    if n[0] & 31 == 5 and kind % 5 != 2:
        return None
    return first, kind, pps, ('i' if n[0] & 31 == 5 else 'p')


def slice_kind(n):
    info = slice_header_info(n)
    if info is None or info[0] != 0:
        return None
    return info[3]


def _parse_access_unit(d, pos):
    """Parse one AVCC length-prefixed H.264 Access Unit starting at `pos`.

    Consumes optional leading AUD/SEI/SPS/PPS NALs, then the primary slice
    (`first_mb_in_slice == 0`) plus any contiguous additional slices of the
    same frame (`first_mb_in_slice > 0`).
    Returns (end_pos, kind, nals_list, pps_id) or None.
    """
    n_data = len(d)
    cur = pos
    nals = []
    frame_kind = None
    frame_pps = None
    aux_count = 0
    while cur + 5 <= n_data:
        size = int.from_bytes(d[cur:cur + 4], 'big')
        end = cur + 4 + size
        if not 2 <= size <= 2 * 1024 * 1024 or end > n_data:
            break
        nal_hdr = d[cur + 4]
        if nal_hdr & 0x80:
            break
        ntype = nal_hdr & 31
        if ntype in _VALID_AUX_NALS:
            if frame_kind is not None:
                break
            if size > 65536 or aux_count >= 6:
                break
            nals.append((cur + 4, end))
            aux_count += 1
            cur = end
            continue
        if ntype in (1, 5):
            if size < 8:
                break
            info = slice_header_info(d[cur + 4:cur + 11])
            if info is None:
                break
            first_mb, _st, pps_id, k = info
            if frame_kind is None:
                if first_mb != 0:
                    break
                frame_kind = k
                frame_pps = pps_id
                nals.append((cur + 4, end))
                cur = end
                continue
            # Additional slice of the same multi-slice picture.
            if first_mb > 0 and k == frame_kind and pps_id == frame_pps and len(nals) < 64:
                nals.append((cur + 4, end))
                cur = end
                continue
            break
        break
    if frame_kind is None:
        return None
    return cur, frame_kind, nals, frame_pps


def candidate_access_units(d):
    """Locate AVCC H.264 Access Units in both contiguous and AAC-interleaved payloads."""
    cand = {}
    # Prefilter for 4-byte length AVCC NALs starting an access unit (slice with first_mb==0 or AUD=9/SEI=6).
    for m in re.finditer(rb'\x00[\x00-\x20]..[\x01\x21\x41\x61\x05\x25\x45\x65][\x80-\xff]', d, re.S):
        i = m.start()
        if i in cand:
            continue
        au = _parse_access_unit(d, i)
        if au is not None:
            cand[i] = au
    # Also detect AUD-prefixed access units (0x09) whose length is small (2..8 bytes).
    for m in re.finditer(rb'\x00\x00\x00[\x02-\x08]\x09', d, re.S):
        i = m.start()
        if i in cand:
            continue
        au = _parse_access_unit(d, i)
        if au is not None:
            cand[i] = au

    if not cand:
        return []

    # Step 1: Link contiguous chains (back-to-back video frames, length >= 2).
    nxt = {au[0] for au in cand.values() if au[0] in cand}
    runs = []
    for a in sorted(cand):
        if a in nxt:
            continue
        run = []
        p = a
        while p in cand:
            end, k, nals, pps = cand[p]
            run.append((p, end, k, nals, pps))
            p = end
        if len(run) >= 2:
            runs.append(run)

    # Resolve overlapping contiguous chains by longest evidence first.
    selected = []
    for run in sorted(runs, key=lambda x: (-len(x), x[0][0])):
        a, b = run[0][0], run[-1][1]
        if any(a < r[-1][1] and b > r[0][0] for r in selected):
            continue
        selected.append(run)
    contiguous_aus = [x for r in sorted(selected, key=lambda r: r[0][0]) for x in r]

    # Step 2: Weighted Maximum-Cardinality Non-Overlapping Interval Scheduling DP.
    # A genuine interleaved video stream (e.g. V-A-V-A) forms many dense valid
    # frames separated by small audio gaps, whereas a spurious match inside media
    # bytes with a random huge length swallows dozens of real frames for count=1.
    from bisect import bisect_right

    items = sorted(
        (
            (i, au[0], au[1], au[2], au[3])
            for i, au in cand.items()
            if (au[1] == 'i' and au[0] - i >= 64) or (au[1] == 'p' and au[0] - i >= 16)
        ),
        key=lambda x: (x[1], x[0]),  # sort by end offset
    )
    if not items:
        return contiguous_aus

    # Bonus weight for frames that belong to a contiguous back-to-back run
    # or are immediately followed by another candidate within an audio chunk gap.
    contiguous_starts = {x[0] for x in contiguous_aus}
    starts_sorted = sorted(cand)
    ends = [x[1] for x in items]
    n_items = len(items)
    dp = [0.0] * (n_items + 1)
    take = [False] * n_items
    prev_idx = [0] * n_items

    for idx, (s, e, k, _nals, _pps) in enumerate(items):
        p = bisect_right(ends, s)
        prev_idx[idx] = p
        # Weight = 1.0 per frame, +0.5 if in a contiguous run, +0.2 if an AU starts
        # right after an audio-sized gap (<= 8 KiB), slight penalty for implausibly huge spans.
        w = 1.0
        if s in contiguous_starts:
            w += 0.5
        nxt_pos = bisect_right(starts_sorted, e - 1)
        if nxt_pos < len(starts_sorted) and starts_sorted[nxt_pos] - e <= 8192:
            w += 0.25
        if e - s > 256 * 1024:
            w -= 0.4
        cand_score = dp[p] + w
        if cand_score > dp[idx]:
            dp[idx + 1] = cand_score
            take[idx] = True
        else:
            dp[idx + 1] = dp[idx]

    chosen = []
    cur = n_items - 1
    while cur >= 0:
        if take[cur]:
            chosen.append(items[cur])
            cur = prev_idx[cur] - 1
        else:
            cur -= 1
    chosen.reverse()
    return chosen


def candidate_nals(d):
    """Backward-compatible wrapper returning (start, end, kind) tuples."""
    return [(a, b, k) for a, b, k, _, _ in candidate_access_units(d)]


def embedded_parameters(d):
    """Find intact length-prefixed SPS/PPS pairs within the preserved payload."""
    seen = set()
    for m in re.finditer(rb'\x00\x00[\x00-\x07].[\x27\x47\x67][\x42\x4d\x58\x64]', d, re.S):
        i = m.start()
        size = int.from_bytes(d[i:i + 4], 'big')
        e = i + 4 + size
        if not 6 <= size <= 2048 or e + 6 > len(d):
            continue
        size2 = int.from_bytes(d[e:e + 4], 'big')
        end = e + 4 + size2
        if not 2 <= size2 <= 2048 or end > len(d) or d[e + 4] & 31 != 8:
            continue
        prefix = START + d[i + 4:e] + START + d[e + 4:end]
        if prefix not in seen:
            seen.add(prefix)
            yield prefix, 30.0, 'AVC con SPS/PPS preservados'
        if len(seen) >= 8:
            return


def _validate_adts_frames_ffmpeg(frames, ffmpeg, td):
    """Strictly verify ADTS frames via FFmpeg; filter out invalid frames by binary split."""
    if not frames:
        return []
    probe = td / 'aac_probe.aac'

    def _ok(subset):
        probe.write_bytes(b''.join(subset))
        try:
            ffmpeg_run(ffmpeg, ['-xerror', '-err_detect', 'explode', '-f', 'aac', '-i', probe, '-f', 'null', '-'])
            return True
        except (RecoveryError, subprocess.TimeoutExpired):
            return False

    if _ok(frames):
        return frames
    # Binary-split filtering: quickly discards non-AAC gaps while retaining valid AAC frames.
    valid = []
    stack = [frames]
    while stack:
        chunk = stack.pop()
        if not chunk:
            continue
        if _ok(chunk):
            valid.extend(chunk)
        elif len(chunk) > 1:
            mid = len(chunk) // 2
            stack.append(chunk[mid:])
            stack.append(chunk[:mid])
    return valid


def _looks_like_raw_aac(buf, channels):
    if not 12 <= len(buf) <= 2048:
        return False
    syn_id = buf[0] >> 5
    # ID_SCE=0 (mono), ID_CPE=1 (stereo), ID_DSE=4, ID_FIL=6.
    if channels == 1:
        return syn_id in (0, 4, 6)
    return syn_id in (0, 1, 4, 6)


def recover_aac_from_gaps(d, aus, ffmpeg, audio_configs, faad=None, td=None):
    """Recover FFmpeg-validated AAC-LC frames from gaps between H.264 Access Units.

    Works both WITH FAAD2 (handles multi-frame audio chunks) and WITHOUT FAAD2
    (handles single-frame interleaved audio gaps using FFmpeg strict ADTS validation).
    """
    gaps = []
    for (_, prev_end, _, _, _), (next_start, _, _, _, _) in zip(aus, aus[1:]):
        if next_start > prev_end:
            gaps.append(d[prev_end:next_start])
    if not gaps:
        return None
    configs = list(audio_configs) + [c for c in _COMMON_AAC_PROFILES if c not in audio_configs]

    def _run(work_dir):
        best = None
        for freq_idx, channels, rate in configs:
            frames = []
            used_faad = False
            if faad:
                for g in gaps:
                    if len(g) < 12:
                        continue
                    try:
                        chunk_frames, complete = decode_aac_buffer_faad(g, faad, freq_idx, channels)
                        if chunk_frames and complete:
                            frames.extend(chunk_frames)
                            used_faad = True
                    except (OSError, AttributeError, RecoveryError):
                        break
            if not frames:
                # Pure FFmpeg path (no FAAD2 required): candidate single-frame gaps.
                cands = []
                for g in gaps:
                    if _looks_like_raw_aac(g, channels):
                        try:
                            cands.append(adts(g, freq_idx, channels))
                        except RecoveryError:
                            continue
                if len(cands) >= 8:
                    frames = _validate_adts_frames_ffmpeg(cands, ffmpeg, work_dir)
            else:
                frames = _validate_adts_frames_ffmpeg(frames, ffmpeg, work_dir)
            if len(frames) >= 8:
                if best is None or len(frames) > len(best[0]):
                    best = (frames, freq_idx, channels, rate, used_faad)
                # Reference-provided config succeeded strongly; stop early.
                if (freq_idx, channels, rate) in audio_configs:
                    break
        return best

    if td is not None:
        return _run(td)
    with TemporaryDirectory(prefix='olimpo_aac_') as tmp_td:
        return _run(Path(tmp_td))


def recover_aac_standalone(data, out, ffmpeg, folder='', faad=None):
    """Rescue standalone AAC-LC audio (`.m4a`) from an indexless MP4 when video fails."""
    d = data[KNOWN_PREFIX:-FOOTER]
    aus = candidate_access_units(d)
    refs = _collect_references(folder)
    audio_configs = []
    for p in refs:
        try:
            cfg = extract_audio_config_from_moov(p.read_bytes())
            if cfg and cfg not in audio_configs:
                audio_configs.append(cfg)
        except OSError:
            continue
    if len(aus) < 2:
        raise RecoveryError('No se delimitaron huecos AVC para aislar bloques AAC.')
    with TemporaryDirectory(prefix='olimpo_aac_only_') as td:
        td = Path(td)
        res = recover_aac_from_gaps(d, aus, ffmpeg, audio_configs, faad=faad, td=td)
        if res is None:
            raise RecoveryError('No se validaron bloques AAC recuperables en los huecos del flujo.')
        frames, freq_idx, channels, rate, used_faad = res
        aac_path = td / 'audio.aac'
        tmp = td / 'audio.m4a'
        aac_path.write_bytes(b''.join(frames))
        ffmpeg_run(ffmpeg, ['-y', '-f', 'aac', '-i', aac_path, '-c:a', 'copy', '-movflags', '+faststart', tmp])
        verify(ffmpeg, tmp)
        with out.open('xb') as f:
            f.write(tmp.read_bytes())
    return dict(
        muestras_aac=len(frames),
        frecuencia_hz=rate,
        frecuencia_estimada=True,
        frecuencia_ambigua=(freq_idx,channels,rate) not in audio_configs,
        canales=channels,
        duracion_audio_s=round(len(frames) * 1024 / rate, 3),
        motor_aac='FAAD2+FFmpeg' if used_faad else 'FFmpeg ADTS',
        perfil=f'Audio AAC independiente ({rate} Hz, {channels} ch)',
        nota='Video H.264 no validado; se rescató únicamente audio AAC en M4A; frecuencia/configuración estimadas y posibles saltos.',
    )


def recover_with_untrunc(data, out, ffmpeg, untrunc_exe, folder=''):
    """Optional external `untrunc` CLI fallback (never bundled; user-supplied binary)."""
    if not untrunc_exe or not Path(untrunc_exe).is_file():
        raise RecoveryError('untrunc no configurado.')
    refs = [p for p in _collect_references(folder) if p.suffix.lower() in ('.mp4', '.mov', '.m4v')]
    if not refs:
        raise RecoveryError('untrunc requiere al menos un MP4/MOV sano de referencia.')
    d = data[:-FOOTER]
    ftyp = b'\0\0\0\x18ftypisom\0\0\x02\0isomiso2'
    with TemporaryDirectory(prefix='olimpo_untrunc_') as td:
        td = Path(td)
        broken = td / 'damaged.mp4'
        with broken.open('wb') as f:
            f.write(ftyp)
            mdat_len = len(d) - len(ftyp)
            f.write(mdat_len.to_bytes(4, 'big') + b'mdat')
            f.write(bytes(KNOWN_PREFIX - f.tell()))
            f.write(d[KNOWN_PREFIX:])
        kw = {'creationflags': getattr(subprocess, 'CREATE_NO_WINDOW', 0)} if os.name == 'nt' else {}
        for ref in refs[:8]:
            fixed = td / 'fixed.mp4'
            if fixed.exists():
                fixed.unlink()
            try:
                r = subprocess.run(
                    [str(untrunc_exe), '-s', '-dst', str(fixed), str(ref), str(broken)],
                    capture_output=True,
                    timeout=300,
                    **kw,
                )
                if r.returncode != 0 or not fixed.is_file() or fixed.stat().st_size < 1024:
                    continue
                verify(ffmpeg, fixed)
                md5 = ffmpeg_run(ffmpeg, ['-xerror', '-i', fixed, '-map', '0:v:0', '-f', 'framemd5', '-'])
                count = sum(bool(row) and not row.startswith(b'#') for row in md5.splitlines())
                if count < 12:
                    continue
                with out.open('xb') as f:
                    f.write(fixed.read_bytes())
                return dict(
                    fotogramas=count,
                    perfil='MP4 reconstruido con untrunc + referencia',
                    nota='Reconstrucción delegada a untrunc externo y validada estrictamente con FFmpeg.',
                )
            except (OSError, RecoveryError, subprocess.TimeoutExpired):
                continue
    raise RecoveryError('untrunc no pudo validar una reconstrucción compatible.')


def _au_to_annexb(d, au):
    return b''.join(START + d[ns:ne] for ns, ne in au[3])


def _validate_gop(d, g, prefix, ffmpeg, probe):
    """Validate a GOP strictly via FFmpeg; retries trimming 1 truncated tail frame if needed."""
    candidates = [g]
    if len(g) >= 5:
        candidates.append(g[:-1])
    for sub_g in candidates:
        raw = prefix + b''.join(_au_to_annexb(d, au) for au in sub_g)
        probe.write_bytes(raw)
        try:
            hashes = ffmpeg_run(ffmpeg, ['-xerror', '-err_detect', 'explode', '-f', 'h264', '-i', probe, '-map', '0:v:0', '-f', 'framemd5', '-'])
            n = sum(bool(row) and not row.startswith(b'#') for row in hashes.splitlines())
            if n == len(sub_g):
                return sub_g, raw
        except (RecoveryError, subprocess.TimeoutExpired):
            continue
    return None


def reconstruct(data, out, ffmpeg, folder='', faad=None):
    d = data[KNOWN_PREFIX:-FOOTER]
    aus = candidate_access_units(d)
    starts = [j for j, x in enumerate(aus) if x[2] == 'i']
    if not starts:
        raise RecoveryError('No hay fotogramas clave (IDR) AVC en el sufijo.')
    # Include every GOP from each IDR through the next IDR, PLUS the final GOP.
    groups = [aus[a:b] for a, b in zip(starts, starts[1:]) if b - a >= 2]
    last_gop = aus[starts[-1]:]
    if len(last_gop) >= 2:
        groups.append(last_gop)
    if not groups:
        raise RecoveryError('No hay GOP AVC completos.')

    refs = _collect_references(folder)
    configs = list(embedded_parameters(d))
    audio_configs = []
    seen_prefixes = {cfg[0] for cfg in configs}
    for p in refs:
        try:
            acfg = extract_audio_config_from_moov(p.read_bytes())
            if acfg and acfg not in audio_configs:
                audio_configs.append(acfg)
        except OSError:
            pass
        if p.suffix.lower() not in ('.mp4', '.mov', '.m4v'):
            continue
        try:
            prefix, rate = parameters(p, ffmpeg)
            if prefix not in seen_prefixes:
                seen_prefixes.add(prefix)
                configs.append((prefix, rate, 'AVC con referencia'))
        except (RecoveryError, OSError, subprocess.TimeoutExpired):
            continue
    if not configs:
        raise RecoveryError('SPS/PPS perdidos; se necesita un video sano de perfil compatible.')

    has_x264 = _has_encoder(ffmpeg, 'libx264')
    with TemporaryDirectory(prefix='olimpo_avc_') as td:
        td = Path(td)
        probe = td / 'probe.h264'
        stream = td / 'stream.h264'
        aac_file = td / 'audio.aac'
        tmp = td / 'out.mp4'

        for prefix, rate, profile in configs:
            valid = []
            seen = 0
            for g in groups:
                if seen >= 4 and not valid:
                    break
                seen += 1
                ok = _validate_gop(d, g, prefix, ffmpeg, probe)
                if ok is not None:
                    valid.append(ok)
            total_frames = sum(len(g) for g, _ in valid)
            if total_frames < 8:
                continue

            # Optionally rescue interleaved AAC from gaps spanning the validated AUs.
            valid_aus = [au for g, _ in valid for au in g]
            aac_res = recover_aac_from_gaps(d, valid_aus, ffmpeg, audio_configs, faad=faad, td=td)
            has_audio = False
            audio_meta = {}
            if aac_res is not None:
                a_frames, _fidx, a_ch, a_rate, used_faad = aac_res
                aac_file.write_bytes(b''.join(a_frames))
                has_audio = True
                audio_meta = dict(
                    muestras_aac=len(a_frames),
                    duracion_audio_s=round(len(a_frames) * 1024 / a_rate, 3),
                    motor_aac='FAAD2+FFmpeg' if used_faad else 'FFmpeg ADTS',
                )

            with stream.open('wb') as f:
                for _g, raw in valid:
                    f.write(raw)

            # Prefer lossless copy first; fall back to libx264 (or mpeg4) if B-frame
            # timestamps require re-encoding.
            encode_plans = [
                (['-c:v', 'copy'], 'sin recodificar (copy)'),
            ]
            if has_x264:
                encode_plans.append((['-c:v', 'libx264', '-crf', '18', '-preset', 'fast', '-pix_fmt', 'yuv420p'], 'recodificado H.264'))
            encode_plans.append((['-c:v', 'mpeg4', '-q:v', '3'], 'recodificado MPEG-4'))

            for v_args, mode_desc in encode_plans:
                for use_audio in ((True, False) if has_audio else (False,)):
                    try:
                        cmd = ['-y', '-xerror', '-err_detect', 'explode', '-r', str(rate), '-f', 'h264', '-i', stream]
                        if use_audio:
                            cmd += ['-f', 'aac', '-i', aac_file, '-map', '0:v:0', '-map', '1:a:0', *v_args, '-c:a', 'copy']
                        else:
                            cmd += ['-map', '0:v:0', '-an', *v_args]
                        cmd += ['-movflags', '+faststart', tmp]
                        ffmpeg_run(ffmpeg, cmd)
                        verify(ffmpeg, tmp)
                        md5 = ffmpeg_run(ffmpeg, ['-xerror', '-i', tmp, '-map', '0:v:0', '-f', 'framemd5', '-'])
                        count = sum(bool(row) and not row.startswith(b'#') for row in md5.splitlines())
                        if count != total_frames:
                            continue
                        with out.open('xb') as f:
                            f.write(tmp.read_bytes())
                        meta = dict(
                            fotogramas=count,
                            gop_validados=len(valid),
                            gop_omitidos=len(groups) - len(valid),
                            fps_estimado=rate,
                            perfil=profile,
                            nota=(
                                f'SPS/PPS compatibles; GOP validados ({mode_desc}), '
                                + ('audio AAC recuperado (sincronización aproximada).' if use_audio else 'sin audio.')
                            ),
                        )
                        if use_audio:
                            meta.update(audio_meta)
                        return meta
                    except (RecoveryError, subprocess.TimeoutExpired):
                        continue
    raise RecoveryError('Ningún perfil AVC de referencia permitió validar los fotogramas.')

