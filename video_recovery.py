"""Experimental recovery for the H.264/AAC profile observed in two GESD WhatsApp MP4s."""
import ctypes as C
import os
from pathlib import Path
from collections import Counter
from tempfile import TemporaryDirectory
from png_recovery import RecoveryError, MARKER, FOOTER, KNOWN_PREFIX
import subprocess
class Bits:
    def __init__(self): self.b=''
    def n(self,v,n): self.b+=format(v,f'0{n}b')
    def ue(self,v):
        t=bin(v+1)[2:];self.b+='0'*(len(t)-1)+t
    def se(self,v):self.ue(2*v-1 if v>0 else -2*v)
    def end(self):
        self.b+='1';self.b+='0'*(-len(self.b)%8)
        out=bytes(int(self.b[i:i+8],2) for i in range(0,len(self.b),8));result=bytearray()
        for x in out:
            if len(result)>=2 and result[-2:]==b'\0\0' and x<=3:result.append(3)
            result.append(x)
        return bytes(result)

def sps(w=848,h=480,refs=4,fn=5,poc=6):
    b=Bits(); b.n(66,8);b.n(0xc0,8);b.n(31,8);b.ue(0);b.ue(fn-4);b.ue(0);b.ue(poc-4);b.ue(refs);b.n(0,1)
    mw=(w+15)//16;mh=(h+15)//16;b.ue(mw-1);b.ue(mh-1);b.n(1,1);b.n(1,1)
    crop=(mw*16-w)//2,(mh*16-h)//2;b.n(bool(sum(crop)),1)
    if sum(crop):b.ue(0);b.ue(crop[0]);b.ue(0);b.ue(crop[1])
    b.n(0,1);return b'\x00\x00\x00\x01\x67'+b.end()
def pps():
    b=Bits();b.ue(0);b.ue(0);b.n(0,1);b.n(0,1);b.ue(0);b.ue(0);b.ue(0);b.n(0,1);b.n(0,2);b.se(0);b.se(0);b.se(0);b.n(1,1);b.n(0,1);b.n(0,1)
    return b'\x00\x00\x00\x01\x68'+b.end()
def readnal(d,i):
    if i+8>len(d) or d[i]!=0:return None
    n=int.from_bytes(d[i:i+4],'big')
    if n<3 or n>200000 or i+4+n>len(d):return None
    a=d[i+4:i+8]
    if a[0]==0x21 and a[1]>>5==7 and (a[2]>>2)==2*(a[1]&31)%64:return i+4+n,'p',a[1]&31
    if a[0]==0x25 and a[1]==0xb8 and a[2] in (0x10,0x20):return i+4+n,'i',0
    if a==b'\x06\x05\x19\x47' and n==33:return i+4+n,'s',0
    return None
def scan(d):
    i=KNOWN_PREFIX;last=None;res=[]
    while i<len(d)-8:
        r=readnal(d,i)
        if r:
            e,t,f=r; follow=readnal(d,e)
            valid=t=='i' or t=='p' and last is not None and f==(last+1)%32 or t=='s' and last is not None
            if valid and (last is not None or follow and follow[1]=='p' and follow[2]==1):
                if t in 'pi':last=f
                res.append((i,e,t,f));i=e;continue
        j=i+1
        while j<len(d)-8:
            rr=readnal(d,j)
            if rr:
                e,t,f=rr;fr=readnal(d,e)
                if fr and (t=='s' and last is not None and fr[1]=='i' or t=='i' and fr[1]=='p' and fr[2]==1 or t=='p' and last is not None and f==(last+1)%32 and (fr[1] in 'is' or fr[1]=='p' and fr[2]==(f+1)%32)):break
            j+=1
        i=j
    return res
def adts(frame,idx=4,ch=2):
    n=len(frame)+7
    if not 7<n<8192 or not 0<=idx<=12 or ch not in (1,2):raise RecoveryError('ADTS fuera del perfil.')
    return bytes([255,241,64|(idx<<2)|(ch>>2),((ch&3)<<6)|(n>>11),(n>>3)&255,((n&7)<<5)|31,252])+frame

class Info(C.Structure):
    _fields_=[('consumed',C.c_ulong),('samples',C.c_ulong),('channels',C.c_ubyte),('error',C.c_ubyte),('samplerate',C.c_ulong),('rest',C.c_ubyte*256)]

def recover_aac_gaps(data,r,library):
    lib=C.CDLL(str(library))
    lib.NeAACDecOpen.restype=C.c_void_p
    lib.NeAACDecInit2.argtypes=[C.c_void_p,C.c_void_p,C.c_ulong,C.POINTER(C.c_ulong),C.POINTER(C.c_ubyte)]
    lib.NeAACDecInit2.restype=C.c_byte
    lib.NeAACDecDecode.argtypes=[C.c_void_p,C.POINTER(Info),C.c_void_p,C.c_ulong]
    lib.NeAACDecDecode.restype=C.c_void_p
    lib.NeAACDecClose.argtypes=[C.c_void_p]
    h=lib.NeAACDecOpen()
    if not h:raise RecoveryError('FAAD2 no se pudo inicializar.')
    result=[];bad=0
    try:
        sr=C.c_ulong();cc=C.c_ubyte()
        if lib.NeAACDecInit2(h,b'\x12\x10',2,C.byref(sr),C.byref(cc))!=0:raise RecoveryError('Configuración AAC no admitida.')
        for (_,e,_,_),(ii,_,_,_) in zip(r,r[1:]):
            if ii-e<=100:continue
            g=data[e:ii];pos=0
            while pos<len(g):
                inf=Info();buf=g[pos:]+bytes(1024)
                lib.NeAACDecDecode(h,C.byref(inf),buf,len(buf))
                if inf.error or not 0<inf.consumed<=len(g)-pos or inf.channels!=2:break
                result.append(adts(g[pos:pos+inf.consumed]));pos+=inf.consumed
            if pos!=len(g):bad+=1
        return b''.join(result),len(result),bad
    finally:lib.NeAACDecClose(h)

def ffmpeg_run(exe,args):
    kw={'creationflags':getattr(subprocess,'CREATE_NO_WINDOW',0)} if os.name=='nt' else {}
    r=subprocess.run([str(exe),'-nostdin','-hide_banner','-v','error',*map(str,args)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=600,**kw)
    if r.returncode:raise RecoveryError('FFmpeg: '+r.stderr.decode(errors='replace')[-500:])
def verify(exe,p):
    ffmpeg_run(exe,['-xerror','-err_detect','explode','-i',p,'-map','0:v?','-map','0:a?','-f','null','-'])

def recover_mp4(data,out,ffmpeg,faad=None):
    d=data[:-FOOTER];r=scan(d)
    n=sum(t in 'pi' for _,_,t,_ in r)
    if n<30 or not r or r[0][2]!='i':raise RecoveryError('No se encontró secuencia H.264 del perfil comprobado.')
    with TemporaryDirectory(prefix='olimpo_') as td:
        td=Path(td);v=td/'video.h264';a=td/'audio.aac';tmp=td/'rec.mp4'
        v.write_bytes(sps()+pps()+b''.join(b'\0\0\0\1'+d[i+4:e] for i,e,t,f in r))
        af=0;bad=0;note='FAAD2 no configurado; salida sin sonido.'
        if faad:
            try:
                audio,af,bad=recover_aac_gaps(d,r,faad)
                if af:a.write_bytes(audio);note='Sincronización aproximada; verificar manualmente.'
                else:note='Sin bloques AAC reconocidos; salida sin sonido.'
            except (OSError,AttributeError,RecoveryError) as e:note='No se recuperó el audio: '+str(e);af=0
        args=['-f','h264','-i',v]
        if af:args+=['-f','aac','-i',a]
        args+=['-map','0:v']
        if af:args+=['-map','1:a']
        args+=['-c','copy','-bsf:v','setts=pts=N*40000:dts=N*40000:duration=40000','-movflags','+faststart',tmp]
        ffmpeg_run(ffmpeg,args);verify(ffmpeg,tmp)
        with out.open('xb') as f:f.write(tmp.read_bytes())
    return {'fotogramas':n,'duracion_video_s':round(n/30,3),'duracion_audio_s':round(af*1024/44100,3),'bloques_audio_incompletos':bad,'perfil':'H.264 848×480, 30 fps; AAC-LC 44,1 kHz estéreo (inferidos)','nota':note}

def boxes(d,start,end):
    """Strict 32-bit, bounded MP4 boxes; unsupported layouts fail closed."""
    pos=start
    while pos+8<=end:
        n=int.from_bytes(d[pos:pos+4],'big')
        if n<8 or pos+n>end:raise RecoveryError('Tabla MP4 inválida.')
        yield d[pos+4:pos+8],pos+8,pos+n
        pos+=n
    if pos!=end:raise RecoveryError('Tabla MP4 truncada.')
def one_box(d,start,end,name):
    found=[(a,b) for k,a,b in boxes(d,start,end) if k==name]
    if len(found)!=1:raise RecoveryError('Caja MP4 no única: '+str(name))
    return found[0]
def uint(d,i):return int.from_bytes(d[i:i+4],'big')
def recover_m4a(data,out,ffmpeg):
    d=data[:-FOOTER];idx=d.rfind(b'moov')
    if idx<KNOWN_PREFIX or uint(d,idx-4)!=len(d)-(idx-4):raise RecoveryError('MOOV final intacto no encontrado.')
    a,b=idx+4,len(d)
    a,b=one_box(d,a,b,b'trak');a,b=one_box(d,a,b,b'mdia');a,b=one_box(d,a,b,b'minf');a,b=one_box(d,a,b,b'stbl')
    sz,se=one_box(d,a,b,b'stsz');co,ce=one_box(d,a,b,b'stco');sc,sce=one_box(d,a,b,b'stsc');sd,sde=one_box(d,a,b,b'stsd')
    num=uint(d,sz+8)
    if not 0<num<=1000000 or uint(d,sz+4)!=0 or se-sz!=12+4*num or ce-co!=12 or uint(d,co+4)!=1 or sce-sc!=20 or uint(d,sc+4)!=1 or uint(d,sc+8)!=1 or uint(d,sc+12)!=num or uint(d,sc+16)!=1:raise RecoveryError('Índice de audio fuera del perfil de un solo chunk.')
    if uint(d,sd+4)!=1:raise RecoveryError('Más de una descripción de audio.')
    ma,me=one_box(d,sd+8,sde,b'mp4a')
    channels=int.from_bytes(d[ma+16:ma+18],'big');rate=uint(d,ma+24)>>16
    # Known sample description from verified AAC-LC mono 44.1 kHz sample.
    if channels!=1 or rate!=44100 or b'\x05\x02\x12\x08' not in d[ma+28:me]:raise RecoveryError('Perfil AAC M4A no admitido.')
    pos=uint(d,co+8);frames=[];discard=0
    for i in range(num):
        n=uint(d,sz+12+4*i)
        if not 0<n<8185 or pos+n>idx-4:raise RecoveryError('Tamaño/offset de muestra inválido.')
        if pos>=KNOWN_PREFIX:frames.append(adts(d[pos:pos+n],4,1))
        else:discard+=1
        pos+=n
    if pos!=idx-4 or not frames:raise RecoveryError('Índice de audio no coincide con la carga preservada.')
    with TemporaryDirectory(prefix='olimpo_') as td:
        aa=Path(td)/'audio.aac';tmp=Path(td)/'rec.m4a'
        aa.write_bytes(b''.join(frames));ffmpeg_run(ffmpeg,['-f','aac','-i',aa,'-c:a','copy','-movflags','+faststart',tmp]);verify(ffmpeg,tmp)
        with out.open('xb') as f:f.write(tmp.read_bytes())
    return {'muestras_aac':len(frames),'muestras_omitidas':discard,'duracion_s':round(len(frames)*1024/44100,3)}
