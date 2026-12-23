"""Local, read-only GESD recovery. No uploads, no deletion, no key guessing."""
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime,timezone
from uuid import uuid4
import csv,hashlib,io,json,os,shutil,sys,subprocess,re
import png_recovery as png
from video_recovery import recover_m4a,recover_mp4,indexed_mp4
from jpeg_recovery import reconstruct as native_jpeg
from jpeg_restart import reconstruct as restart_jpeg
from jpeg_profiles import load_profiles
from avc_reference import reconstruct as reference_mp4
from png_general import reconstruct as native_png

EXTENSIONS=('.png.gesd','.jpg.gesd','.jpeg.gesd','.m4a.gesd','.mp4.gesd')
@dataclass
class Settings:
    width:int=1242
    channels:int=3
    jpeg_quality:int=0
    ffmpeg:str=''
    faad:str=''
    max_mib:int=256
    reference_dir:str=''

def nearby(names):
    base=Path(sys.executable).resolve().parent if getattr(sys,'frozen',False) else Path(__file__).resolve().parent
    for folder in (base,base/'bin'):
        for name in names:
            f=folder/name
            if f.is_file():return str(f)
    return None

def media_name(p):
    m=re.fullmatch(r'(.+)\.(png|jpe?g|m4a|mp4)(\s*\(\d+\))?\.gesd',p.name,re.I)
    if not m:return None
    return m[1]+(m[3] or ''),m[2].lower()
def suitable(p):
    return bool(media_name(p)) and not p.is_symlink() and p.is_file()
def collect(folder):
    ps=[]
    for root,dirs,files in os.walk(folder,followlinks=False):
        dirs[:]=sorted(d for d in dirs if not (Path(root)/d).is_symlink())
        ps.extend(p for f in sorted(files) if suitable(p:=Path(root)/f))
    return ps
def digest(d):return hashlib.sha256(d).hexdigest()

def recover_jpeg(d,out,settings):
    try:img,meta=native_jpeg(d,settings.jpeg_quality)
    except png.RecoveryError as initial:
        try:img,meta=restart_jpeg(d,settings.jpeg_quality)
        except png.RecoveryError as restart:
            for ref in load_profiles(settings.reference_dir):
                try:
                    img,meta=native_jpeg(d,settings.jpeg_quality,ref)
                    break
                except png.RecoveryError:
                    try:
                        img,meta=restart_jpeg(d,settings.jpeg_quality,ref)
                        break
                    except png.RecoveryError:continue
            else:raise png.RecoveryError(f"{initial} Reinicios: {restart} Una referencia JPEG compatible puede ayudar si faltan tablas DHT/DQT.") from initial
    with out.open('xb') as f:f.write(img)
    return meta

def recover_file(p,out,settings):
    p=Path(p);out=Path(out)
    result={'archivo':p.name,'estado':'NO_RECUPERADO'}
    try:
        if not suitable(p):raise png.RecoveryError('Tipo no soportado o archivo no regular.')
        size=p.stat().st_size;result['bytes_entrada']=size
        if size>settings.max_mib*1024*1024:raise png.RecoveryError('Límite de entrada superado; amplíe el límite si hay memoria suficiente.')
        d=p.read_bytes();h=digest(d);result.update(sha256_entrada=h,bytes_entrada=len(d))
        if not d.endswith(png.MARKER):raise png.RecoveryError('Marcador GESD no encontrado; variante fuera del perfil.')
        if len(d)<=png.KNOWN_PREFIX+png.FOOTER:
            result['estado']='CLAVE_REQUERIDA'
            raise png.RecoveryError('El archivo cabe por completo en el prefijo cifrado observado; no hay sufijo recuperable por reconstrucción. Se necesita una clave válida o respaldo.')
        ext=media_name(p)[1]
        if ext=='png':
            recovered,meta=native_png(d,settings.width,settings.channels)
            with out.open('xb') as f:f.write(recovered)
        elif ext in ('jpg','jpeg'):meta=recover_jpeg(d,out,settings)
        else:
            ffmpeg=settings.ffmpeg or nearby(('ffmpeg.exe','ffmpeg')) or shutil.which('ffmpeg')
            if not ffmpeg:raise png.RecoveryError('Falta FFmpeg; seleccione el ejecutable en Opciones.')
            if ext=='m4a':meta=recover_m4a(d,out,ffmpeg)
            else:
                try:meta=indexed_mp4(d,out,ffmpeg)
                except png.RecoveryError:
                    try:meta=recover_mp4(d,out,ffmpeg,settings.faad or nearby(('libfaad-2.dll','libfaad.dll','faad.dll','libfaad.so.2')))
                    except png.RecoveryError as initial:
                        try:meta=reference_mp4(d,out,ffmpeg,settings.reference_dir)
                        except png.RecoveryError as ref:raise png.RecoveryError(f'{initial} Referencias AVC: {ref}') from initial
        if digest(p.read_bytes())!=h:raise png.RecoveryError('La entrada cambió durante el análisis.')
        result.update(meta,estado='RECUPERACION_PARCIAL',salida=out.name,sha256_salida=digest(out.read_bytes()))
    except Exception as exc:
        result['motivo']=f'{type(exc).__name__}: {exc}'
    return result

def run(files,dest,settings,progress=lambda *a:None,cancel=lambda:False):
    if not 1<=settings.width<=10000 or settings.channels not in (3,4) or not 0<=settings.jpeg_quality<=100 or not 1<=settings.max_mib<=1024:raise ValueError('Opciones fuera de rango.')
    if settings.reference_dir and not Path(settings.reference_dir).is_dir():raise ValueError('Carpeta de referencia inexistente.')
    load_profiles.cache_clear()
    files=list(dict.fromkeys(Path(p).resolve() for p in files if suitable(Path(p))))
    if not files:raise ValueError('No hay archivos reconocidos.')
    dest=Path(dest).resolve()
    if not dest.is_dir():raise ValueError('Seleccione carpeta de destino existente.')
    run_dir=dest/('Olimpo_Recovery_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8])
    run_dir.mkdir(exist_ok=False);results=[]
    for i,p in enumerate(files,1):
        if cancel():break
        progress(i-1,len(files),p.name,None)
        stem,ext=media_name(p);out=run_dir/(stem+'_RECUPERACION_PARCIAL.'+ext)
        if out.exists():out=run_dir/(stem+'_'+uuid4().hex[:8]+'_RECUPERACION_PARCIAL.'+ext)
        r=recover_file(p,out,settings)
        # An output that fails validation is never offered as a recovered file.
        if r['estado']!='RECUPERACION_PARCIAL' and out.exists():out.unlink()
        results.append(r);progress(i,len(files),p.name,r)
        write_report(run_dir,results,len(files))
    write_report(run_dir,results,len(files))
    return run_dir,results

def write_report(run_dir,results,total):
    fields=list(dict.fromkeys(k for r in results for k in r)) or ['archivo','estado']
    with (run_dir/'resultados.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        # Prevent CSV formula injection when opened in spreadsheet apps.
        for r in results:
            w.writerow({k:"'"+v if isinstance(v,str) and v.startswith(('=','+','-','@','\t','\r')) else v for k,v in r.items()})
    with (run_dir/'resultados.json').open('w',encoding='utf-8') as f:
        json.dump(dict(version='0.4.0-alpha',solicitados=total,procesados=len(results),resultados=results),f,ensure_ascii=False,indent=2)

