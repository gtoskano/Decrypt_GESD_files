"""General 8-bit RGB/RGBA PNG suffix recovery.

No pixels are synthesized: a conservative dependency mask marks any pixel
whose reconstruction relies on a missing dictionary byte or prior scanline.
"""
import io,struct,zlib
import numpy as np
from PIL import Image
import png_recovery as p

COMMON=(320,360,480,540,600,640,720,768,800,828,900,960,1080,1125,1170,1200,1242,1280,1440,1536,1600,1920,2048,2160,2560,2880,3024,3840,4000,4032,4096,4128)

def candidates(payload):
    n=len(payload);big=int.from_bytes(payload,'little')
    streams=[payload]+[(big>>b).to_bytes(n,'little') for b in range(1,8)];del big
    views=[memoryview(s) for s in streams]
    for i in range(min(n-1,150000)):
        for bit,s in enumerate(streams):
            if not p.header_candidate(s,i) or ((s[i]>>1)&3)==0 and bit:continue
            a=p.inflate_candidate(views[bit],i,bit,p.DICT0,64*1024*1024)
            if a is None:continue
            b=p.inflate_candidate(views[bit],i,bit,p.DICT255,64*1024*1024)
            if b is not None and len(a)==len(b):yield a,b
def geometry(a,b,hint):
    a=np.frombuffer(a,dtype=np.uint8);b=np.frombuffer(b,dtype=np.uint8);n=len(a)
    eligible=[]
    for ch in (3,4):
        for w in range(100,4501):
            step=w*ch+1;h=n//step
            if h<8 or h>10000:continue
            off=n-h*step;x=a[off::step];y=b[off::step];known=x==y;goods=known&(x<=4)
            count=int(goods.sum())
            if count<8 or count/h<.30 or np.any(known&~goods):continue
            # A real stride usually has a large number of proven valid filter bytes.
            # Use common widths only as a tiebreaker and do not infer by filename.
            score=count*np.sqrt(count/h)*(1.06 if w in COMMON else 1)*(1.04 if w==hint else 1)
            eligible.append((score,w,ch,h))
    return sorted(eligible,reverse=True)[:12]
def build_filtered(raw,w,h,ch):
    return p.PNG+p.chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2 if ch==3 else 6,0,0,0))+p.chunk(b'IDAT',zlib.compress(raw.tobytes(),3))+p.chunk(b'IEND',b'')
def render(a,b,w,ch,h):
    step=w*ch+1;off=len(a)-h*step
    aa=np.frombuffer(a[off:],dtype=np.uint8).reshape(h,step).copy()
    bb=np.frombuffer(b[off:],dtype=np.uint8).reshape(h,step)
    masks=aa==bb;known=np.zeros((h,w*ch),dtype=bool)
    last=np.zeros(w*ch,dtype=bool)
    for j in range(h):
        f=int(aa[j,0]);v=masks[j,1:].copy()
        if not masks[j,0] or f>4:
            aa[j,0]=0;last=np.zeros(w*ch,dtype=bool);continue
        if f in (2,3,4):v &= last
        if f==4:v[ch:] &= last[:-ch]
        if f in (1,3,4):
            v=np.logical_and.accumulate(v.reshape(w,ch),axis=0).reshape(-1)
        known[j]=v;last=v
    with Image.open(io.BytesIO(build_filtered(aa,w,h,ch))) as im:
        im.load();pix=np.asarray(im).copy()
    pixel_known=known.reshape(h,w,ch).all(axis=2)
    count=int(pixel_known.sum())
    if count<100:return None
    rgba=np.zeros((h,w,4),dtype=np.uint8);rgba[:,:,:3]=pix[:,:,:3]
    rgba[:,:,3]=pix[:,:,3] if ch==4 else 255;rgba[~pixel_known]=0
    # RGBA screenshots are overwhelmingly opaque. Reject wrong channel alignment.
    opaque=float((pix[:,:,3][pixel_known]==255).mean()) if ch==4 else 1.
    # Strong non-opaque variation is allowed, but lower confidence than opaque/RGB.
    score=count*(.3+.7*opaque)
    # Penalize implausible channel alignment, validated filter masks remain primary.
    return rgba,count,score,opaque
def reconstruct(d,hint=1242,channels=3):
    s,c,prefix,first=p.extract(d)
    if not prefix and first>p.KNOWN_PREFIX+4 and first-p.KNOWN_PREFIX<=65536:
        s=d[p.KNOWN_PREFIX:first-4]+s
    saw_geometry=False
    for a,b in candidates(s):
        # Retain the verified filter-0 implementation as primary for width hint.
        if p.good_rows(a,b,hint*channels+1):
            out,h,valid,unknown=p.render(a,b,hint,channels)
            return out,dict(ancho=hint,filas=h,pixeles_validos=valid,pixeles_desconocidos=unknown,nota='Ancho supuesto, faltan filas iniciales; transparencia indica incertidumbre.')
        ranked=[]
        for g,w,ch,h in geometry(a,b,hint):
            saw_geometry=True
            try:r=render(a,b,w,ch,h)
            except Exception:continue
            if r is not None:
                img,count,score,opaque=r;ranked.append((score*g*(1.04 if w in COMMON else 1),w,ch,h,img,count,g,opaque))
        if not ranked:continue
        _,w,ch,h,img,count,g,opaque=max(ranked,key=lambda x:x[0])
        out=io.BytesIO();Image.fromarray(img,'RGBA').save(out,'PNG')
        return out.getvalue(),dict(ancho=w,filas=h,canales_estimados=ch,pixeles_validos=count,pixeles_desconocidos=w*h-count,nota='Ancho/canales inferidos, filtros PNG reconstruidos; zonas dependientes de datos perdidos son transparentes.')
    if saw_geometry:raise p.RecoveryError('PNG: se detectaron dimensiones candidatas, pero no se alcanzó el mínimo de píxeles verificables sin usar datos perdidos.')
    raise p.RecoveryError('No se pudo inferir geometría y filtros del PNG preservado.')

