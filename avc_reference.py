"""Optional H.264 codec reference recovery for indexless MP4 suffixes.

Extract only decoder parameters from an independently supplied healthy MP4;
never copy its media payload. Locate length-prefixed AVC access units, require
contiguous runs and retain only GOPs that a strict FFmpeg decode validates.
Frame rate is estimated from the reference, audio is not reconstructed here.
"""
import re,subprocess,os
from pathlib import Path
from tempfile import TemporaryDirectory
from png_recovery import RecoveryError,KNOWN_PREFIX,FOOTER
from video_recovery import ffmpeg_run,verify

START=b'\0\0\0\1'
def parameters(p,ffmpeg):
    # h264_mp4toannexb exposes SPS/PPS without depending on the input sample
    # layout. Limit output to one packet and do not reuse reference pictures.
    raw=ffmpeg_run(ffmpeg,['-i',p,'-map','0:v:0','-frames:v','1','-c','copy','-bsf:v','h264_mp4toannexb','-f','h264','-'])
    units=re.split(rb'\x00\x00\x00?\x01',raw)
    useful=[n for n in units if n and n[0]&31 in (7,8)]
    if not useful or {n[0]&31 for n in useful}!={7,8}:raise RecoveryError('Referencia sin SPS y PPS H.264.')
    prefix=b''.join(START+n for n in useful)
    if len(prefix)>65536:raise RecoveryError('Configuración AVC excesiva.')
    # Parse FFmpeg stream summary (reference fps only, not asserted original).
    kw={'creationflags':getattr(subprocess,'CREATE_NO_WINDOW',0)} if os.name=='nt' else {}
    r=subprocess.run([str(ffmpeg),'-hide_banner','-nostdin','-i',str(p)],capture_output=True,timeout=30,**kw)
    match=re.search(rb'([\d.]+) fps',r.stderr)
    rate=float(match[1]) if match else 30.
    if not 1<=rate<=120:rate=30.
    return prefix,rate

def slice_kind(n):
    if not n or n[0]&0x80 or n[0]&31 not in (1,5):return None
    # Single-slice progressive frame only; first_mb_in_slice == 0.
    bits=''.join(f'{x:08b}' for x in n[1:5])
    pos=0
    def ue():
        nonlocal pos
        a=pos
        while pos<len(bits) and bits[pos]=='0':pos+=1
        k=pos-a;pos+=1
        if k>10 or pos+k>len(bits):raise ValueError()
        v=int(bits[pos:pos+k] or '0',2)+(1<<k)-1;pos+=k;return v
    try:first=ue();kind=ue();pps=ue()
    except ValueError:return None
    if first!=0 or kind not in (0,1,2,5,6,7) or pps>31:return None
    if n[0]&31==5 and kind%5!=2:return None
    return 'i' if n[0]&31==5 else 'p'

def candidate_nals(d):
    # 4-byte length AVCC, length <= 2 MiB; regex prefilter avoids byte loop.
    # Slice prefix syntax and neighboring length checks reduce false carving.
    cand={}
    for m in re.finditer(rb'\x00[\x00-\x20]..[\x01\x21\x41\x61\x05\x25\x45\x65][\x80-\xff]',d,re.S):
        i=m.start();n=int.from_bytes(d[i:i+4],'big');e=i+4+n
        if not 8<=n<=2*1024*1024 or e>len(d):continue
        kind=slice_kind(d[i+4:i+10])
        if kind:cand[i]=(e,kind)
    # Accept chains of >= 2; a validated chain provides evidence of boundaries.
    nxt={end for end,k in cand.values() if end in cand}
    runs=[]
    for a in sorted(cand):
        if a in nxt:continue
        run=[];p=a
        while p in cand:
            e,k=cand[p];run.append((p,e,k));p=e
        if len(run)>=2:runs.append(run)
    # Resolve overlapping false chains by longest evidence, then sort.
    selected=[]
    for run in sorted(runs,key=lambda x:(-len(x),x[0][0])):
        a,b=run[0][0],run[-1][1]
        if any(a<r[-1][1] and b>r[0][0] for r in selected):continue
        selected.append(run)
    return [x for r in sorted(selected,key=lambda r:r[0][0]) for x in r]

def embedded_parameters(d):
    """Find intact length-prefixed SPS/PPS pairs within the preserved payload."""
    seen=set()
    for m in re.finditer(rb'\x00\x00[\x00-\x07].[\x27\x47\x67][\x42\x4d\x58\x64]',d,re.S):
        i=m.start();size=int.from_bytes(d[i:i+4],'big');e=i+4+size
        if not 6<=size<=2048 or e+6>len(d):continue
        size2=int.from_bytes(d[e:e+4],'big');end=e+4+size2
        if not 2<=size2<=2048 or end>len(d) or d[e+4]&31!=8:continue
        prefix=START+d[i+4:e]+START+d[e+4:end]
        if prefix not in seen:
            seen.add(prefix);yield prefix,30.,'AVC con SPS/PPS preservados'
        if len(seen)>=8:return

def reconstruct(data,out,ffmpeg,folder=''):
    d=data[KNOWN_PREFIX:-FOOTER];nal=candidate_nals(d)
    starts=[j for j,x in enumerate(nal) if x[2]=='i']
    if len(starts)<2:raise RecoveryError('No hay GOP AVC delimitados por fotogramas clave suficientes.')
    # Ignore the final unterminated GOP; earlier GOPs can be validated in full.
    groups=[nal[a:b] for a,b in zip(starts,starts[1:]) if b-a>=4]
    if not groups:raise RecoveryError('No hay GOP AVC completos.')
    refs=[p for p in sorted(Path(folder).iterdir())[:200] if p.is_file() and not p.is_symlink() and p.suffix.lower() in ('.mp4','.mov','.m4v')][:8] if folder and Path(folder).is_dir() else []
    configs=list(embedded_parameters(d))
    for p in refs:
        try:
            prefix,rate=parameters(p,ffmpeg);configs.append((prefix,rate,'AVC con referencia'))
        except (RecoveryError,OSError,subprocess.TimeoutExpired):continue
    if not configs:raise RecoveryError('SPS/PPS perdidos; se necesita un video sano de perfil compatible.')
    with TemporaryDirectory(prefix='olimpo_avc_') as td:
        td=Path(td);probe=td/'probe.h264';stream=td/'stream.h264';tmp=td/'out.mp4'
        for prefix,rate,profile in configs:
            # Small qualification set before decoding all GOPs.
            valid=[];seen=0
            for g in groups:
                if seen>=4 and not valid:break
                seen+=1
                raw=prefix+b''.join(START+d[a+4:b] for a,b,k in g)
                probe.write_bytes(raw)
                try:
                    hashes=ffmpeg_run(ffmpeg,['-xerror','-err_detect','explode','-f','h264','-i',probe,'-map','0:v:0','-f','framemd5','-'])
                    n=sum(bool(row) and not row.startswith(b'#') for row in hashes.splitlines())
                    if n!=len(g):continue
                    valid.append((g,raw))
                except (RecoveryError,subprocess.TimeoutExpired):continue
            if sum(len(g) for g,raw in valid)<12:continue
            # Re-encode for trustworthy monotonically increasing timestamps when
            # the surviving stream contains B frames. Source FPS is an estimate.
            with stream.open('wb') as f:
                for g,raw in valid:f.write(raw)
            try:
                ffmpeg_run(ffmpeg,['-y','-xerror','-err_detect','explode','-r',str(rate),'-f','h264','-i',stream,'-map','0:v','-an','-c:v','mpeg4','-q:v','3','-movflags','+faststart',tmp]);verify(ffmpeg,tmp)
                md5=ffmpeg_run(ffmpeg,['-xerror','-i',tmp,'-map','0:v:0','-f','framemd5','-'])
                count=sum(bool(row) and not row.startswith(b'#') for row in md5.splitlines())
                if count!=sum(len(g) for g,raw in valid):continue
                with out.open('xb') as f:f.write(tmp.read_bytes())
                return dict(fotogramas=count,gop_validados=len(valid),gop_omitidos=len(groups)-len(valid),fps_estimado=rate,perfil=profile,nota='SPS/PPS compatibles; GOP validados, tiempos estimados, video recodificado sin audio.')
            except (RecoveryError,subprocess.TimeoutExpired):continue
    raise RecoveryError('Ningún perfil AVC de referencia permitió validar los fotogramas.')
