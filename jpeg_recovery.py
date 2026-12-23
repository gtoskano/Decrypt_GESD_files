"""Independent baseline-JPEG suffix reconstruction (standard Huffman tables).

The encrypted prefix is never decoded. Geometry and DC offsets are inferred
from surviving differential coefficients. This is not exact decryption.
"""
import io
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
from png_recovery import RecoveryError, KNOWN_PREFIX, FOOTER

# Standard baseline Huffman tables are obtained from Pillow's non-optimized
# encoder, rather than copying a third-party recovery implementation.
@lru_cache(maxsize=16)
def header(quality,subsampling):
    b=io.BytesIO();Image.new('RGB',(16,16)).save(b,'JPEG',quality=quality,subsampling=subsampling,optimize=False)
    d=b.getvalue();i=2;tables={};codebook={};quant={};sof=None
    while i<len(d):
        k=d[i+1];n=int.from_bytes(d[i+2:i+4],'big');part=d[i+4:i+2+n]
        if k==0xc0:sof=i+4
        if k==0xdb:
            j=0
            while j<len(part):
                t=part[j];quant[t]=part[j+1];j+=65
        if k==0xc4:
            j=0
            while j<len(part):
                t=part[j];counts=part[j+1:j+17];j+=17
                lookup=[0]*65536; enc={};c=0
                for bits,count in enumerate(counts,1):
                    for _ in range(count):
                        v=part[j];j+=1;enc[v]=(c,bits)
                        start=c<<(16-bits);stop=start+(1<<(16-bits))
                        lookup[start:stop]=[(bits<<8)|v]*(stop-start);c+=1
                    c<<=1
                tables[t]=lookup;codebook[t]=enc
        i+=2+n
        if k==0xda:return d[:i],sof,tables,codebook,quant
    raise RecoveryError('No se pudo generar cabecera JPEG estándar.')

def entropy(payload):
    eoi=payload.rfind(b'\xff\xd9')
    if eoi<=KNOWN_PREFIX or not(eoi+2==len(payload) or len(payload)-eoi-2<=4096 and payload.endswith(b'SEFT')):
        raise RecoveryError('No se encontró EOI JPEG conservado.')
    d=payload[KNOWN_PREFIX:eoi]
    # The encrypted boundary may bisect a stuffed pair. Skip only the invalid
    # leading marker, never silently concatenate across a restart marker.
    if d and d[0]==0xff and len(d)>1 and d[1]!=0: d=d[1:]
    cleaned=d.replace(b'\xff\x00',b'\xff')
    # Metadata segments (COM, APPn) can follow a completed entropy scan.
    # Accept only a well-formed chain that ends exactly at EOI.
    import re
    m=re.search(rb'\xff[^\x00]',d)
    if m:
        pos=m.start();cur=pos
        while cur+4<=len(d) and d[cur]==255 and (d[cur+1]==0xfe or 0xe0<=d[cur+1]<=0xef):
            n=int.from_bytes(d[cur+2:cur+4],'big')
            if n<2 or cur+n+2>len(d):break
            cur+=n+2
        if cur!=len(d):raise RecoveryError('JPEG contiene marcadores de reinicio u otro perfil no admitido.')
        d=d[:pos];cleaned=d.replace(b'\xff\x00',b'\xff')
    if d.endswith(b'\xff'):raise RecoveryError('JPEG contiene marcador incompleto.')
    return cleaned

class Reader:
    def __init__(self,d,tables):
        self.d=d+b'\0\0\0';self.end=len(d)*8;self.t=tables
    def peek(self,p):
        i=p>>3
        return ((self.d[i]<<16|self.d[i+1]<<8|self.d[i+2])>>(8-(p&7)))&65535
    def block(self,p,comp):
        dct=self.t[0 if comp==0 else 1];act=self.t[16 if comp==0 else 17]
        if p>=self.end:return None
        val=dct[self.peek(p)];bits=val>>8;n=val&255
        if not bits or n>11 or p+bits+n>self.end:return None
        p+=bits;dc=0
        if n:
            dc=self.peek(p)>>(16-n);p+=n
            if dc<1<<(n-1):dc-=((1<<n)-1)
        ac_start=p;k=1
        while k<64:
            if p>=self.end:return None
            v=act[self.peek(p)];bits=v>>8;x=v&255
            if not bits:return None
            p+=bits
            if x==0:break
            if x==240:k+=16
            else:
                run=x>>4;n=x&15
                if not n or n>10:return None
                k+=run
                if k>=64:return None
                p+=n;k+=1
            if k>64 or p>self.end:return None
        return p,dc,ac_start
    def mcu(self,p,layout):
        dd=[];info=[]
        for c in layout:
            a=self.block(p,c)
            if a is None:return None
            q,dc,ac=a;dd.append(dc);info.append((p,ac,q,c));p=q
        return p,dd,info
    def tail(self,p,layout,min_mcus=40):
        vals=[];starts=[]
        while self.end-p>7:
            a=self.mcu(p,layout)
            if a is None:return None
            starts.append(p);p,dc,_=a;vals.append(dc)
        if p>self.end or (self.end-p and self.peek(p)>>(16-(self.end-p))!=(1<<(self.end-p))-1):return None
        if len(vals)<min_mcus:return None
        return np.array(vals,dtype=np.int32),starts,p

def width_guess(dc,sy,sx,absolute=False):
    # Relative DC values for a continuous scan, absolute values when reset
    # intervals were recovered. Estimate vertical periodicity without filename.
    n=len(dc);l=sy*sx
    y=(dc[:,:l] if absolute else np.cumsum(dc[:,:l].reshape(-1),dtype=np.int64).reshape(n,l)).mean(axis=1)
    cb=dc[:,l] if absolute else np.cumsum(dc[:,l],dtype=np.int64)
    cr=dc[:,l+1] if absolute else np.cumsum(dc[:,l+1],dtype=np.int64)
    feats=[]
    for a in (y,cb,cr):
        scale=max(float(np.percentile(a,90)-np.percentile(a,10)),1)
        feats.append(a/scale)
    f=np.stack(feats,axis=-1)
    # Short tails need fewer rows, but require a stronger periodicity signal.
    hi=min(1000 if absolute else 512,n//(4 if n<500 else 5));lo=4 if n<500 else 12
    if hi<lo:return None
    stride=max(1,n//16000)
    scores=[]
    for w in range(lo,hi+1):
        diff=np.abs(f[w::stride]-f[:-w:stride])
        score=float(np.mean(np.minimum(diff,0.5)*np.array([.6,.2,.2])))
        scores.append((score,w))
    scores.sort();loc={w:s for s,w in scores}
    # Do not extrapolate geometry when all offsets look alike.
    candidates=[(s,w) for s,w in scores if all(s<=loc.get(w+k,999) for k in (-2,-1,1,2))]
    if not candidates:return None
    best=candidates[0]
    for s,k in candidates[:12]:
        if k<best[1] and abs(best[1]/k-round(best[1]/k))<.025 and s<best[0]*1.18:
            best=(s,k)
    score,w=best
    baseline=float(np.median([x[0] for x in scores]))
    if not baseline or score/baseline>(.64 if n<500 else .82):return None
    if n<500 and w==lo:return None
    return w,score/baseline,y,cb,cr

def write_bits(d,start,stop,replacements):
    # The exact entropy bits are copied except the first DC of each component.
    # Process large segments with integer shifts, not a bit-by-bit Python loop.
    parts=[];acc=0;bits=0
    def push(value,n):
        nonlocal acc,bits
        if n<=0:return
        acc=(acc<<n)|value;bits+=n
    def copy(a,b):
        if b<=a:return
        begin=a//8;end=(b+7)//8;v=int.from_bytes(d[begin:end],'big')
        excess=end*8-b
        push((v>>excess)&((1<<(b-a))-1),b-a)
    cursor=start
    for a,b,val,k in replacements:
        copy(cursor,a);push(val,k);cursor=b
    copy(cursor,stop)
    fill=(-bits)%8;push((1<<fill)-1,fill)
    return acc.to_bytes(bits//8,'big').replace(b'\xff',b'\xff\0')

def reconstruct(src,quality=0,profile=None):
    d=entropy(src[:-FOOTER])
    if len(d)<32:raise RecoveryError('Sufijo JPEG demasiado pequeño.')
    _,_,tables,_,_=header(97,2)
    if profile:tables=profile.tables
    reader=Reader(d,tables);choices=[]
    # Synchronization: try each possible bit start in the first small window.
    # False paths converge, so group equivalent decoder states after a probe.
    layouts=[(profile.sx,profile.sy,0)] if profile else [(2,2,2),(2,1,1),(1,1,0)]
    for sx,sy,sub in layouts:
        layout=(0,)*(sx*sy)+(1,2);states={}
        for p0 in range(min(4096,reader.end-32)):
            p=p0
            for _ in range(8 if len(d)<32000 else 16):
                a=reader.mcu(p,layout)
                if a is None:break
                p=a[0]
            else:
                if p not in states:states[p]=p0
        # Full decoding only on distinct viable branches; typically very few.
        # Probe further before paying for a full scan. Group converging states.
        viable={}
        for p,p0 in states.items():
            for _ in range(8 if len(d)<32000 else 96):
                a=reader.mcu(p,layout)
                if a is None:break
                p=a[0]
            else:viable.setdefault(p,p0)
        for p0 in list(viable.values())[:20]:
            result=reader.tail(p0,layout,min_mcus=20 if len(d)<32000 else 40)
            if result is None:continue
            dc,starts,end=result
            guess=width_guess(dc,sy,sx)
            if profile and not guess:
                w=(profile.width+sx*8-1)//(sx*8)
                if 4*w<=len(dc) and len(dc)<=w*((profile.height+sy*8-1)//(sy*8)):
                    guess=(w,.84)
            if guess:
                w,conf,*_=guess;choices.append((conf,-len(dc),sx,sy,sub,layout,dc,starts,end,w))
                # Same layout generally synchronizes to a single scan.
                break
    if not choices:raise RecoveryError('No se pudo sincronizar JPEG estándar o deducir ancho con confianza.')
    conf,_,sx,sy,sub,layout,dc,starts,end,w=min(choices,key=lambda x:(x[0],x[1]))
    skip=len(dc)%w;rows=len(dc)//w
    if rows<4 or rows*sy*8>10000 or w*sx*8>10000:raise RecoveryError('Geometría JPEG deducida fuera de rango.')
    start=starts[skip];dc=dc[skip:]
    # Estimate contrast from relative luma DC range; keep manual override.
    if profile:quality=None
    elif quality==0:
        y=np.cumsum(dc[:,:sx*sy].reshape(-1),dtype=np.int64)
        delta=float(np.percentile(y,99)-np.percentile(y,1))/8
        if 12<=delta<120:
            target=max(1,min(4,round(205/delta)))
            quality=min(range(90,98),key=lambda q:(abs(header(q,sub)[4][0]-target),abs(q-97)))
        else:quality=97
    if profile:hdr,sof,enc,q=profile.header,profile.sof,profile.codes,profile.quant
    else:hdr,sof,_,enc,q=header(quality,sub)
    # Centre DC image distribution conservatively because the lost initial
    # absolute predictors are unknowable. Preserve all AC coefficients.
    l=sx*sy;fix={}
    for c,ar in [(0,dc[:,:l].reshape(-1)),(1,dc[:,l]),(2,dc[:,l+1])]:
        cumulative=np.cumsum(ar,dtype=np.int64)
        median=float(np.median(cumulative));lower=float(np.percentile(cumulative,1));upper=float(np.percentile(cumulative,99))
        
        mid=(lower+upper)/2
        shift=int(round(-mid if c==0 else -median))
        fix[c]=max(-2047,min(2047,int(ar[0])+shift))
    first=reader.mcu(start,layout)
    replacements=[];seen=set()
    for a,b,e,c in first[2]:
        if c in seen:continue
        seen.add(c);v=fix[c];n=abs(v).bit_length();book=enc[0 if c==0 else 1]
        if n not in book:
            allowed=[k for k in book if k<=11]
            if not allowed:raise RecoveryError('Referencia sin códigos DC válidos.')
            n=min(allowed,key=lambda k:abs(k-n));mag=0 if n==0 else min((1<<n)-1,max(1<<(n-1),abs(v)))
            v=mag if v>=0 else -mag
        code,k=book[n]
        val=(v if v>=0 else v+(1<<n)-1)
        replacements.append((a,b,(code<<n)|val,k+n))
    hdr=bytearray(hdr);height=rows*sy*8;width=w*sx*8
    hdr[sof+1:sof+3]=height.to_bytes(2,'big');hdr[sof+3:sof+5]=width.to_bytes(2,'big')
    out=bytes(hdr)+write_bits(d,start,end,replacements)+b'\xff\xd9'
    with Image.open(io.BytesIO(out)) as im:
        im.load()
        if im.size!=(width,height):raise RecoveryError('JPEG de salida no valida.')
    return out,dict(ancho=width,alto=height,confianza_geometria=round(1-conf,3),calidad_estimada=quality,submuestreo=f'{sx}x{sy}',perfil='JPEG con referencia' if profile else 'JPEG estándar',nota='Tablas de referencia, geometría y DC estimados; no se recuperan datos cifrados originales.' if profile else 'Geometría, cuantización y DC estimados; no se recuperan datos cifrados originales.')

