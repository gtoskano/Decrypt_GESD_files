"""Load baseline JPEG coding parameters from an optional healthy reference.

APP and COM metadata are never copied. Only codec parameters are retained, and
the recovered entropy must parse completely before a candidate is returned.
"""
from dataclasses import dataclass
from pathlib import Path
from functools import lru_cache
from png_recovery import RecoveryError

@dataclass
class Profile:
    header:bytes
    sof:int
    tables:dict
    codes:dict
    quant:dict
    sx:int
    sy:int
    width:int
    height:int

def profile(data):
    if not data.startswith(b'\xff\xd8'):raise RecoveryError('Referencia no es JPEG.')
    i=2;hdr=bytearray(b'\xff\xd8');sof_pos=None;tables={};codes={};quant={};frame=None
    while i+4<=len(data):
        if data[i]!=255:break
        marker=data[i+1];length=int.from_bytes(data[i+2:i+4],'big')
        if length<2 or i+2+length>len(data):break
        part=data[i+4:i+2+length]
        if marker==0xc0:
            if len(part)!=15 or part[0]!=8 or part[5]!=3:break
            h=int.from_bytes(part[1:3],'big');w=int.from_bytes(part[3:5],'big')
            comp=[tuple(part[j:j+3]) for j in (6,9,12)]
            sx=comp[0][1]>>4;sy=comp[0][1]&15
            if not 1<=sx<=2 or not 1<=sy<=2 or any(z[1]!=0x11 for z in comp[1:]):break
            frame=(w,h,comp,sx,sy);sof_pos=len(hdr)+4
        elif marker==0xc4:
            j=0
            while j<len(part):
                if j+17>len(part):raise RecoveryError('DHT truncada.')
                t=part[j];cnt=part[j+1:j+17];j+=17;c=0;lookup=[0]*65536;enc={}
                if j+sum(cnt)>len(part):raise RecoveryError('DHT truncada.')
                for n,count in enumerate(cnt,1):
                    for _ in range(count):
                        v=part[j];j+=1
                        if c>=1<<n or v in enc:raise RecoveryError('DHT no válida.')
                        enc[v]=(c,n);a=c<<(16-n);b=a+(1<<(16-n));lookup[a:b]=[(n<<8)|v]*(b-a);c+=1
                    c<<=1
                tables[t]=lookup;codes[t]=enc
        elif marker==0xdb:
            j=0
            while j<len(part):
                if part[j]>>4 or j+65>len(part):raise RecoveryError('DQT fuera del perfil.')
                quant[part[j]]=part[j+1];j+=65
        elif marker==0xda:
            if not frame or len(part)!=10 or part[0]!=3 or part[-3:]!=b'\0\x3f\0':break
            w,h,comp,sx,sy=frame
            if [part[1],part[3],part[5]]!=[z[0] for z in comp] or part[4]!=part[6]:break
            selectors={}
            for dst,src in ((0,part[2]>>4),(16,16+(part[2]&15)),(1,part[4]>>4),(17,16+(part[4]&15))):selectors[dst]=src
            if any(t not in tables for t in selectors.values()) or any(z[2] not in quant for z in comp):break
            hdr.extend(data[i:i+2+length])
            return Profile(bytes(hdr),sof_pos,{k:tables[t] for k,t in selectors.items()},{k:codes[t] for k,t in selectors.items()},quant,sx,sy,w,h)
        elif marker in (0xc1,0xc2,0xc3,0xc5,0xc6,0xc7,0xc9,0xca,0xcb,0xcd,0xce,0xcf):
            break
        if marker in (0xc0,0xc4,0xdb):hdr.extend(data[i:i+2+length])
        i+=2+length
    raise RecoveryError('Referencia JPEG no es baseline intercalada de tres canales compatible.')

@lru_cache(maxsize=4)
def load_profiles(folder):
    if not folder:return ()
    base=Path(folder)
    if not base.is_dir():return ()
    found=[];keys=set()
    for p in sorted(base.iterdir())[:200]:
        if len(found)>=12:break
        if p.is_symlink() or p.suffix.lower() not in ('.jpeg','.jpg') or not p.is_file():continue
        try:
            with p.open('rb') as f:pr=profile(f.read(1024*1024))
            if pr.header not in keys:keys.add(pr.header);found.append(pr)
        except (OSError,RecoveryError,ValueError):continue
    return tuple(found)
