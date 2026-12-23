"""JPEG baseline reconstruction from validated, surviving restart intervals.

Restart markers reset the DC predictors: unlike an arbitrary entropy suffix, a
complete interval has known predictors at its first MCU. No image data from
the encrypted prefix are used. The width and quantization tables are estimates.
"""
import io,re
import numpy as np
from PIL import Image
from png_recovery import RecoveryError,KNOWN_PREFIX,FOOTER
from jpeg_recovery import Reader,header,width_guess

LAYOUTS=((2,2,2),(2,1,1),(1,1,0))

def segments(payload):
    eoi=payload.rfind(b'\xff\xd9')
    if eoi<=KNOWN_PREFIX or not (eoi+2==len(payload) or len(payload)-eoi-2<=4096 and payload.endswith(b'SEFT')):
        raise RecoveryError('No se encontró EOI JPEG conservado.')
    d=payload[KNOWN_PREFIX:eoi]
    markers=list(re.finditer(rb'\xff+[\xd0-\xd7]',d))
    if len(markers)<2:raise RecoveryError('No hay intervalos JPEG de reinicio completos suficientes.')
    # Reject mixed progressive or unknown markers rather than silently joining.
    for a,b in zip(markers,markers[1:]):
        if ((a.group()[-1]-0xd0+1)%8)!=b.group()[-1]-0xd0:
            raise RecoveryError('Secuencia de reinicios JPEG inconsistente.')
    raw=[d[a.end():b.start()] for a,b in zip(markers,markers[1:])]+[d[markers[-1].end():]]
    if any(not z or re.search(rb'\xff[^\x00]',z) or z.endswith(b'\xff') for z in raw):
        raise RecoveryError('Intervalos JPEG contienen marcadores no admitidos.')
    return [z.replace(b'\xff\0',b'\xff') for z in raw]

def decode(parts,layout,tables):
    decoded=[];interval=None
    for i,d in enumerate(parts):
        r=Reader(d,tables);a=r.tail(0,layout,min_mcus=1)
        if a is None:return None
        dc,starts,end=a
        if i<len(parts)-1:
            if interval is None:interval=len(dc)
            if len(dc)!=interval:return None
        elif len(dc)>interval:return None
        decoded.append((r,dc,starts,end))
    return decoded

def reconstruct(src,quality=0,profile=None):
    parts=segments(src[:-FOOTER])
    _,_,tables,_,_=header(97,2)
    if profile:tables=profile.tables
    choices=[]
    for sx,sy,sub in ([(profile.sx,profile.sy,0)] if profile else LAYOUTS):
        l=sx*sy;layout=(0,)*l+(1,2)
        decoded=decode(parts,layout,tables)
        if not decoded:continue
        absolute=[]
        for r,dc,starts,end in decoded:
            a=dc.copy().astype(np.int64)
            a[:,:l]=np.cumsum(a[:,:l].reshape(-1)).reshape(len(a),l)
            a[:,l:]=np.cumsum(a[:,l:],axis=0)
            # Baseline DC coefficients cannot be arbitrarily large.
            if np.any(np.abs(a)>2047):break
            absolute.append(a)
        else:
            dc=np.concatenate(absolute)
            guess=width_guess(dc,sy,sx,absolute=True)
            if profile and not guess:
                w=(profile.width+sx*8-1)//(sx*8)
                if 4*w<=len(dc)<=w*((profile.height+sy*8-1)//(sy*8)):guess=(w,.84)
            if guess:
                w,conf,*_=guess
                rows=len(dc)//w
                if rows>=4 and rows*sy*8<=10000 and w*sx*8<=10000:
                    choices.append((conf,sx,sy,sub,layout,decoded,absolute,w,rows))
    if not choices:raise RecoveryError('No se pudo validar geometría de los intervalos JPEG.')
    conf,sx,sy,sub,layout,decoded,absolute,w,rows=min(choices,key=lambda a:a[0])
    l=sx*sy;skip=sum(len(x) for x in absolute)%w
    if profile:quality=None
    elif not quality:
        y=np.concatenate([a[:,:l].ravel() for a in absolute])
        delta=float(np.percentile(y,99)-np.percentile(y,1))/8
        target=max(1,min(16,round(205/max(delta,1))))
        quality=min(range(65,99),key=lambda q:(abs(header(q,sub)[4][0]-target),abs(q-95)))
    if profile:hdr,sof,enc=profile.header,profile.sof,profile.codes
    else:hdr,sof,_,enc,_=header(quality,sub)
    # Re-encode DC relative to previous block across interval boundaries.
    # Copy all surviving AC entropy bits exactly. Stream bytes with stuffing.
    prev=[0,0,0];obuf=bytearray();acc=0;nb=0
    def push(value,n):
        nonlocal acc,nb
        if not n:return
        acc=(acc<<n)|value;nb+=n
        while nb>=8:
            nb-=8;b=(acc>>nb)&255;obuf.append(b)
            if b==255:obuf.append(0)
            acc&=(1<<nb)-1
    for (r,delta,starts,end),a in zip(decoded,absolute):
        for j,p in enumerate(starts):
            if skip:skip-=1;continue
            q=r.mcu(p,layout)
            if q is None:raise RecoveryError('MCU JPEG no válido.')
            for k,(bit,ac,stop,c) in enumerate(q[2]):
                val=int(a[j,k])-prev[c];prev[c]=int(a[j,k])
                n=abs(val).bit_length()
                if n>11 or n not in enc[0 if c==0 else 1]:raise RecoveryError('Diferencia DC excede perfil baseline.')
                code,sz=enc[0 if c==0 else 1][n]
                push(code,sz);push(val if val>=0 else val+(1<<n)-1,n)
                while ac<stop:
                    sz=min(16,stop-ac);push(r.peek(ac)>>(16-sz),sz);ac+=sz
    if nb:push((1<<(8-nb))-1,8-nb)
    hdr=bytearray(hdr);h=rows*sy*8;width=w*sx*8
    hdr[sof+1:sof+3]=h.to_bytes(2,'big');hdr[sof+3:sof+5]=width.to_bytes(2,'big')
    out=bytes(hdr)+bytes(obuf)+b'\xff\xd9'
    with Image.open(io.BytesIO(out)) as im:im.load()
    return out,dict(ancho=width,alto=h,calidad_estimada=quality,confianza_geometria=round(1-conf,3),submuestreo=f'{sx}x{sy}',intervalos_reinicio=len(parts),perfil='Reinicios JPEG con referencia' if profile else 'Reinicios JPEG estándar',nota='Intervalos JPEG con reinicio recuperados; DC absoluto preservado, geometría y cuantización estimadas.')
