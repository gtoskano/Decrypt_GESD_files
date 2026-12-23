"""Local, read-only GESD recovery. No uploads, no deletion, no key guessing."""
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime,timezone
from uuid import uuid4
import csv,hashlib,io,json,os,shutil,sys,subprocess
import png_recovery as png
from video_recovery import recover_m4a,recover_mp4

EXTENSIONS=('.png.gesd','.jpg.gesd','.jpeg.gesd','.m4a.gesd','.mp4.gesd')
@dataclass
class Settings:
    width:int=1242
    channels:int=3
    jpeg_quality:int=97
    ffmpeg:str=''
    faad:str=''
    jpeg_module:str=''
    max_mib:int=64

def suitable(p):
    return p.name.lower().endswith(EXTENSIONS) and not p.is_symlink() and p.is_file()
def collect(folder):
    ps=[]
    for root,dirs,files in os.walk(folder,followlinks=False):
        dirs[:]=sorted(d for d in dirs if not (Path(root)/d).is_symlink())
        ps.extend(p for f in sorted(files) if suitable(p:=Path(root)/f))
    return ps
def digest(d):return hashlib.sha256(d).hexdigest()

def recover_jpeg(d,out,settings):
    # External plugin is not distributed: user must install trusted upstream module.
    if settings.jpeg_module:
        mod=Path(settings.jpeg_module).resolve()
        if not (mod/'jpegmedic'/'core'/'sampleless.py').is_file():raise png.RecoveryError('La carpeta elegida no contiene jpegmedic/core/sampleless.py.')
        if str(mod) not in sys.path:sys.path.insert(0,str(mod))
    try:
        from jpegmedic.core.sampleless import recover_without_sample,standard_quant_tables
        from jpegmedic.core.jpeg import replace_quant_tables
        from jpegmedic.core.colorfix import auto_adjust_colors
        from PIL import Image
    except ImportError as exc:raise png.RecoveryError('JPEG requiere módulo externo JPEG_Recovery y Pillow; consulta README.') from exc
    payload=d[:-png.FOOTER]
    eoi=payload.rfind(b'\xff\xd9')
    if eoi< png.KNOWN_PREFIX or not (eoi+2==len(payload) or len(payload)-eoi-2<=4096 and payload.endswith(b'SEFT')):raise png.RecoveryError('Marcador final JPEG no coincide con perfil.')
    r=recover_without_sample(d[:-png.FOOTER],png.KNOWN_PREFIX,quality=100,search_bytes=1024)
    img=replace_quant_tables(r.data,standard_quant_tables(settings.jpeg_quality))
    changed=False
    try:img,changed=auto_adjust_colors(img,max_passes=3)
    except Exception:pass
    with Image.open(io.BytesIO(img)) as im:
        im.load()
        if im.size!=(r.width,r.height):raise png.RecoveryError('Geometría JPEG incompatible.')
    with out.open('xb') as f:f.write(img)
    return dict(ancho=r.width,alto=r.height,calidad_estimada=settings.jpeg_quality,ajuste_dc=changed,nota='Tablas, color, orientación y geometría inferidos; no se recuperan datos cifrados originales.')

def recover_file(p,out,settings):
    p=Path(p);out=Path(out)
    result={'archivo':p.name,'estado':'NO_RECUPERADO'}
    try:
        if not suitable(p):raise png.RecoveryError('Tipo no soportado o archivo no regular.')
        if p.stat().st_size>settings.max_mib*1024*1024:raise png.RecoveryError('Límite de entrada superado.')
        d=p.read_bytes();h=digest(d);result.update(sha256_entrada=h,bytes_entrada=len(d))
        if len(d)<png.KNOWN_PREFIX+png.FOOTER or not d.endswith(png.MARKER):raise png.RecoveryError('No coincide con el perfil GESD de 334 bytes.')
        ext=p.name.lower().removesuffix('.gesd').rsplit('.',1)[-1]
        if ext=='png':
            payload,count,prefix,first=png.extract(d)
            a,b,i,bit=png.find_suffix(payload,settings.width*settings.channels+1,150000,64*1024*1024)
            recovered,height,valid,unknown=png.render(a,b,settings.width,settings.channels)
            with out.open('xb') as f:f.write(recovered)
            meta=dict(ancho=settings.width,filas=height,pixeles_validos=valid,pixeles_desconocidos=unknown,nota='Ancho supuesto, faltan filas iniciales; transparencia indica incertidumbre.')
        elif ext in ('jpg','jpeg'):meta=recover_jpeg(d,out,settings)
        else:
            ffmpeg=settings.ffmpeg or shutil.which('ffmpeg')
            if not ffmpeg:raise png.RecoveryError('Falta FFmpeg; seleccione el ejecutable en Opciones.')
            if ext=='m4a':meta=recover_m4a(d,out,ffmpeg)
            else:meta=recover_mp4(d,out,ffmpeg,settings.faad or None)
        if digest(p.read_bytes())!=h:raise png.RecoveryError('La entrada cambió durante el análisis.')
        result.update(meta,estado='RECUPERACION_PARCIAL',salida=out.name,sha256_salida=digest(out.read_bytes()))
    except Exception as exc:
        result['motivo']=f'{type(exc).__name__}: {exc}'
    return result

def run(files,dest,settings,progress=lambda *a:None,cancel=lambda:False):
    if not 1<=settings.width<=10000 or settings.channels not in (3,4) or not 1<=settings.jpeg_quality<=100 or not 1<=settings.max_mib<=256:raise ValueError('Opciones fuera de rango.')
    files=list(dict.fromkeys(Path(p).resolve() for p in files if suitable(Path(p))))
    if not files:raise ValueError('No hay archivos reconocidos.')
    dest=Path(dest).resolve()
    if not dest.is_dir():raise ValueError('Seleccione carpeta de destino existente.')
    run_dir=dest/('Olimpo_Recovery_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8])
    run_dir.mkdir(exist_ok=False);results=[]
    for i,p in enumerate(files,1):
        if cancel():break
        progress(i-1,len(files),p.name,None)
        stem=Path(p.name[:-5]);out=run_dir/(stem.stem+'_RECUPERACION_PARCIAL'+stem.suffix.lower())
        if out.exists():out=run_dir/(stem.stem+'_'+uuid4().hex[:8]+'_RECUPERACION_PARCIAL'+stem.suffix.lower())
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
        json.dump(dict(version='0.2.1-alpha',solicitados=total,procesados=len(results),resultados=results),f,ensure_ascii=False,indent=2)
