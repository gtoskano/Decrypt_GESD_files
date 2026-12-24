"""Local read-only candidate search. Select an Olimpo JSON, backups and a CSV destination."""
import csv, json, os, re, stat, zipfile
from pathlib import Path, PurePosixPath
from collections import defaultdict

def key(name):
    stem=PurePosixPath(name).stem.casefold()
    return re.sub(r'\s*\(\d+\)$','',stem)

def inventory(root, warnings):
    def error(e): warnings.append(str(e))
    for parent,dirs,files in os.walk(root,onerror=error,followlinks=False):
        def regular(n):
            p=Path(parent)/n
            try:
                return not p.is_symlink() and not getattr(p.lstat(),'st_file_attributes',0)&1024
            except OSError as e:
                error(e); return False
        dirs[:]=[n for n in dirs if regular(n) and not n.startswith('Olimpo_Recovery_')]
        for n in files:
            p=Path(parent)/n
            if not regular(n): continue
            try:
                if not p.is_file(): continue
                if p.suffix.lower()=='.zip':
                    with zipfile.ZipFile(p) as z:
                        for i in z.infolist():
                            q=PurePosixPath(i.filename.replace(chr(92),'/'))
                            if i.is_dir() or q.is_absolute() or '..' in q.parts or stat.S_ISLNK(i.external_attr>>16):continue
                            if i.flag_bits&1:
                                warnings.append('Entrada ZIP protegida: '+str(p)+' :: '+q.name);continue
                            yield q.name,i.file_size,str(p)+' :: '+str(q)
                else: yield n,p.stat().st_size,str(p)
            except (OSError,zipfile.BadZipFile,ValueError,UnicodeError) as e: error(str(p)+' '+str(e))

def search(report, root):
    byname=defaultdict(list); bysize=defaultdict(list); targets=[]; warnings=[]
    for x in report['resultados']:
        name=x['archivo']
        if x['estado'] not in ('NO_RECUPERADO','CLAVE_REQUERIDA') or not name.lower().endswith(('.jpg.gesd','.jpeg.gesd','.png.gesd')):continue
        # Size hint only, conditional on the 334-byte trailer for this profile.
        t=(len(targets),name,key(name[:-5]),int(x['bytes_entrada'])-334)
        targets.append(t);byname[t[2]].append(t);bysize[t[3]].append(t)
    hits=defaultdict(list)
    for n,size,loc in inventory(root,warnings):
        if not n.lower().endswith(('.jpg','.jpeg','.png','.webp','.heic','.avif')):continue
        k=key(n)
        for i,name,stem,expected in set(byname.get(k,[])+bysize.get(size,[])):
            rank=0 if k==stem and size==expected else 1 if k==stem else 2
            hits[i].append((rank,loc,size))
    rows=[]
    for i,name,stem,expected in targets:
        for rank,loc,size in sorted(hits.get(i, [])) or [(3,'','')]:
            rows.append([name,expected,('Nombre y tamaño','Solo nombre','Solo tamaño (débil)','Sin candidato')[rank],loc,size])
    rows.extend(['','','Advertencia de lectura',w,''] for w in warnings)
    return rows,len(targets),len(hits),len(warnings)

def save(path,rows):
    def safe(v):
        return "'"+v if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')) else v
    with open(path,'x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,delimiter=';')
        w.writerow(['Pendiente','Bytes estimados','Indicio para revisión manual','Ubicación','Bytes encontrados'])
        w.writerows([safe(v) for v in row] for row in rows)

if __name__=='__main__':
    from tkinter import Tk,filedialog as dialog,messagebox as msg
    root=Tk();root.withdraw()
    try:
        src=dialog.askopenfilename(title='Selecciona resultados.json de Olimpo',filetypes=[('JSON','*.json')])
        if not src:raise SystemExit
        folder=dialog.askdirectory(title='Selecciona una carpeta de respaldos locales con fotos o ZIP')
        if not folder:raise SystemExit
        out=dialog.asksaveasfilename(title='Guarda un CSV nuevo fuera de los respaldos',initialfile='Candidatas.csv',defaultextension='.csv')
        if not out:raise SystemExit
        if Path(out).resolve().is_relative_to(Path(folder).resolve()) or Path(out).suffix.lower()!='.csv':
            raise ValueError('Elige un CSV fuera de la carpeta analizada.')
        rows,total,hits,errors=search(json.loads(Path(src).read_text(encoding='utf-8-sig')),folder)
        save(out,rows)
        msg.showinfo('Revisión manual',f'{hits} de {total} imágenes con posibles copias. Avisos de lectura: {errors}. Ninguna coincidencia se confirma solo por nombre o tamaño.')
    except Exception as e: msg.showerror('No se completó la búsqueda',str(e))
