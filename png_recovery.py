#!/usr/bin/env python3
"""Olimpo Recovery 1.0. Recupera parcialmente PNG RGB sin filtro; inventaría JPEG .gesd.
Solo analiza datos y escribe copias nuevas. No ejecuta ni descifra ransomware.
Python 3.10+; sin dependencias externas ni red.
"""
import argparse
import csv
import hashlib
import json
import os
import struct
import sys
import zlib
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

MARKER = b'{36A698B9-D67C-4E07-BE82-0EC5B14B4DF5}'
PNG = b'\x89PNG\r\n\x1a\n'
FOOTER = 334
KNOWN_PREFIX = 153605
DICT0 = bytes(32768)
DICT255 = b'\xff' * 32768

class RecoveryError(Exception):
    pass

def sha256(d):
    return hashlib.sha256(d).hexdigest()

def chunk(kind, data):
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))

def parse_chunk(d, pos, end):
    if pos < 0 or pos + 12 > end:
        return None
    n = int.from_bytes(d[pos:pos+4], 'big')
    stop = pos + n + 12
    if stop > end:
        return None
    kind = d[pos+4:pos+8]
    payload = d[pos+8:stop-4]
    if zlib.crc32(kind + payload) != int.from_bytes(d[stop-4:stop], 'big'):
        return None
    return kind, payload, stop

def extract(d):
    # Profile: observed STOP/Djvu new footer and surviving PNG IDAT chain.
    if not d.startswith(PNG[:5]) or not d.endswith(MARKER):
        raise RecoveryError('Firma PNG/STOP-Djvu no coincide con perfil verificado.')
    end = len(d) - FOOTER
    if end < 12 or parse_chunk(d, end-12, end) != (b'IEND', b'', end):
        raise RecoveryError('IEND válido no encontrado antes del pie de 334 bytes.')
    iend = end-12
    # Find the earliest verified consecutive chain of IDAT chunks reaching IEND.
    candidates = []
    pos = 5
    while True:
        at = d.find(b'IDAT', pos, iend)
        if at < 0: break
        pos = at + 4
        c = parse_chunk(d, at-4, iend)
        if c and c[0] == b'IDAT':
            candidates.append(at-4)
    chain = []
    first = None
    if not candidates:
        raise RecoveryError('No se encontraron bloques IDAT con CRC válido.')
    # Build suffix backwards; avoids reparsing the same data repeatedly.
    by_stop = {}
    for start in candidates:
        c = parse_chunk(d, start, iend)
        if c and c[0] == b'IDAT':
            by_stop[c[2]] = (start, c[1])
    cur = iend
    while cur in by_stop:
        start, p = by_stop[cur]
        chain.append(p)
        first = start
        cur = start
    if not chain:
        raise RecoveryError('No hay cadena IDAT verificada que termine en IEND.')
    chain.reverse()
    prefix = b''
    # Specific Apple PNG layout observed in all nine source files.
    # The suffix of the preceding partly encrypted chunk is not CRC-verified;
    # it is searched only for a valid DEFLATE restart, not silently trusted.
    if first == 164513 and len(chain) >= 2 and len(chain[0]) == 16384:
        prefix = d[KNOWN_PREFIX:first-4]
    stream = prefix + b''.join(chain)
    if len(stream) <= 4:
        raise RecoveryError('Flujo comprimido insuficiente.')
    return stream[:-4], len(chain), len(prefix), first

def header_candidate(s, i):
    v = s[i]
    typ = (v >> 1) & 3
    if typ == 0:
        # Stored block byte alignment after the three header bits, in this
        # shifted stream. Only LEN/NLEN pairs that complement are candidates.
        return i+5 <= len(s) and (s[i+1] ^ s[i+3]) == 255 and (s[i+2] ^ s[i+4]) == 255
    if typ != 2 or v >> 3 > 29 or i+10 > len(s):
        return False
    hdr = int.from_bytes(s[i:i+10], 'little')
    hclen = 4 + ((hdr >> 13) & 15)
    bits = hdr >> 17
    kraft = 0
    for _ in range(hclen):
        k = bits & 7
        bits >>= 3
        if k: kraft += 1 << (7-k)
    return kraft == 128

def inflate_candidate(view, i, bit, dictionary, limit):
    try:
        dec = zlib.decompressobj(-15, zdict=dictionary)
        raw = dec.decompress(view[i:], limit)
        if not dec.eof or dec.unconsumed_tail or len(dec.unused_data) > int(bit > 0):
            return None
        return raw if len(raw) >= 32768 else None
    except zlib.error:
        return None

def good_rows(a, b, stride):
    h = len(a) // stride
    if h < 20 or len(a) != len(b):
        return False
    offset = len(a) - h*stride
    f0 = a[offset::stride]
    f1 = b[offset::stride]
    # This 1.0 implementation only reconstructs unfiltered RGB/RGBA 8-bit.
    # Every known row filter must be exactly zero; unknown filters are excluded.
    return all(x == 0 and y in (0,255) for x,y in zip(f0,f1)) and f0.count(0) == h and f1.count(0) >= h*0.85

def find_suffix(payload, stride, scan_bytes, max_inflate):
    n = len(payload)
    big = int.from_bytes(payload, 'little')
    streams = [payload] + [(big >> b).to_bytes(n, 'little') for b in range(1,8)]
    del big
    views = [memoryview(s) for s in streams]
    # Search dynamic DEFLATE headers in bit order; do not brute-force a key.
    for i in range(min(n-1, scan_bytes)):
        for bit,s in enumerate(streams):
            if not header_candidate(s,i): continue
            # Stored blocks must be byte-aligned in the original stream
            # for our simplified alignment test (dynamic blocks are arbitrary).
            if ((s[i] >> 1) & 3) == 0 and bit != 0: continue
            a = inflate_candidate(views[bit],i,bit,DICT0,max_inflate)
            if a is None: continue
            b = inflate_candidate(views[bit],i,bit,DICT255,max_inflate)
            if b is None or not good_rows(a,b,stride): continue
            return a,b,i,bit
    raise RecoveryError('No se halló reinicio DEFLATE compatible con el ancho/canales indicados.')

def render(a,b,width,channels):
    stride = width*channels+1
    h = len(a)//stride
    offset = len(a)-h*stride
    rows = bytearray()
    valid = unknown = 0
    for y in range(h):
        i = offset+y*stride
        rows.append(0)
        ar = a[i+1:i+stride]; br=b[i+1:i+stride]
        if a[i] == b[i] == 0:
            # Fast path for complete rows; otherwise mark each ambiguous pixel.
            if ar == br and channels == 3:
                rgba = bytearray(b'\xff'*(4*width))
                rgba[0::4] = ar[0::3]; rgba[1::4] = ar[1::3]; rgba[2::4] = ar[2::3]
                rows.extend(rgba); valid += width; continue
            for x in range(width):
                p = x*channels
                px = ar[p:p+channels]
                if px == br[p:p+channels]:
                    rows.extend(px if channels==4 else px+b'\xff'); valid += 1
                else:
                    rows.extend(b'\0\0\0\0'); unknown += 1
        else:
            rows.extend(bytes(4*width)); unknown += width
    out = PNG + chunk(b'IHDR',struct.pack('>IIBBBBB',width,h,8,6,0,0,0)) + chunk(b'IDAT',zlib.compress(rows,6)) + chunk(b'IEND',b'')
    # Validate encoding from our own output, including CRC and scanline length.
    pos=8
    for kind in (b'IHDR',b'IDAT',b'IEND'):
        c=parse_chunk(out,pos,len(out))
        if not c or c[0]!=kind: raise RecoveryError('PNG de salida no válido.')
        if kind==b'IDAT' and len(zlib.decompress(c[1])) != h*(width*4+1):
            raise RecoveryError('Longitud de salida inesperada.')
        pos=c[2]
    if pos!=len(out): raise RecoveryError('Estructura de salida inesperada.')
    return out,h,valid,unknown

def supported_name(name):
    return name.lower().endswith(('.png.gesd','.jpg.gesd','.jpeg.gesd'))

def inputs(base):
    if base.is_file():
        return [(base,Path(base.name))] if supported_name(base.name) and not base.is_symlink() else []
    result=[]
    for root, dirs, files in os.walk(base,followlinks=False):
        dirs[:] = sorted(x for x in dirs if not (Path(root)/x).is_symlink())
        for name in sorted(files):
            p=Path(root)/name
            if supported_name(name) and not p.is_symlink() and p.is_file():
                result.append((p,p.relative_to(base)))
    return result

def recover_one(p,rel,run,args):
    meta={'archivo':str(rel),'estado':'OMITIDO'}
    try:
        if p.stat().st_size > args.max_entrada_mib*1024*1024:
            raise RecoveryError('Excede el límite de tamaño de entrada.')
        d=p.read_bytes()
        meta['sha256_entrada']=sha256(d)
        meta['bytes_entrada']=len(d)
        if p.name.lower().endswith(('.jpg.gesd','.jpeg.gesd')):
            meta.update(estado='PENDIENTE_JPEG',formato='JPEG',
                        marcador_stop_djvu=d.endswith(MARKER),
                        marcador_eoi_en_posicion_esperada=len(d)>FOOTER+2 and d[-FOOTER-2:-FOOTER]==b'\xff\xd9',
                        motivo='JPEG requiere un módulo distinto; no se ha reconstruido ni descifrado.')
            return meta
        meta['formato']='PNG'
        payload,count,prefix,first=extract(d)
        meta.update(idat_validos=count,primer_idat=first,cola_previa_explorada_bytes=prefix)
        stride=args.ancho*args.canales+1
        a,b,byte,bit=find_suffix(payload,stride,args.explorar_bytes,args.max_descomprimido_mib*1024*1024)
        out,h,valid,unknown=render(a,b,args.ancho,args.canales)
        if args.alto_original and h>args.alto_original:
            raise RecoveryError('Las filas recuperadas exceden el alto original indicado.')
        # Check source unchanged before writing output. No overwrite, no delete.
        if sha256(p.read_bytes()) != meta['sha256_entrada']:
            raise RecoveryError('La entrada cambió durante el análisis; no se guarda resultado.')
        name=rel.name[:-len('.PNG.gesd')]+'_RECUPERACION_PARCIAL.png'
        output=run/'imagenes'/rel.parent/name
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('xb') as f: f.write(out)
        meta.update(estado='RECUPERACION_PARCIAL',salida=str(output.relative_to(run)),sha256_salida=sha256(out),
                    reinicio_byte=byte,reinicio_bit=bit,ancho=args.ancho,filas=h,pixeles_validos=valid,pixeles_desconocidos=unknown,
                    porcentaje_estimado_original=round(100*valid/(args.ancho*args.alto_original),2) if args.alto_original else None)
    except (RecoveryError,OSError,ValueError,zlib.error,MemoryError) as e:
        meta['motivo']=str(e)
    return meta

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--entrada',required=True,type=Path,help='Archivo .PNG/.JPG/.JPEG.gesd o carpeta de copias.')
    p.add_argument('--salida',required=True,type=Path,help='Carpeta separada para una nueva ejecución.')
    p.add_argument('--ancho',type=int,default=1242,help='Ancho original supuesto, perfil probado: 1242.')
    p.add_argument('--canales',type=int,choices=[3,4],default=3,help='RGB=3 (perfil probado); RGBA=4 (experimental).')
    p.add_argument('--alto-original',type=int,default=0,help='Opcional; solo para estimar proporción recuperada.')
    p.add_argument('--explorar-bytes',type=int,default=150000)
    p.add_argument('--max-entrada-mib',type=int,default=64)
    p.add_argument('--max-descomprimido-mib',type=int,default=64)
    args=p.parse_args()
    if args.entrada.is_symlink() or not args.entrada.exists():
        p.error('Entrada ausente o enlace simbólico.')
    base=args.entrada.resolve(); dst=args.salida.resolve()
    if base.is_dir() and (dst == base or dst.is_relative_to(base)):
        p.error('La salida debe estar fuera de la carpeta de entrada.')
    if not 1<=args.ancho<=10000 or args.alto_original<0 or not 1<=args.explorar_bytes<=1000000 or not 1<=args.max_entrada_mib<=256 or not 1<=args.max_descomprimido_mib<=256:
        p.error('Límites inválidos.')
    todo=inputs(base)
    if not todo:
        print('No se encontraron archivos .PNG/.JPG/.JPEG.gesd. No se ha escrito nada.')
        return 2
    run=dst/('Olimpo_Recovery_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8])
    run.mkdir(parents=True,exist_ok=False)
    results=[]
    print(f'Entrada: {len(todo)} archivo(s); salida: {run}',flush=True)
    for i,(src,rel) in enumerate(todo,1):
        r=recover_one(src,rel,run,args)
        results.append(r)
        print(f'[{i}/{len(todo)}] {rel}: {r["estado"]}'+(f' ({r["filas"]} filas, {r["pixeles_validos"]} píxeles)' if r["estado"]=='RECUPERACION_PARCIAL' else ': '+r.get('motivo','')),flush=True)
    keys=list(dict.fromkeys(k for r in results for k in r))
    with (run/'resultados.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(results)
    with (run/'resultados.json').open('x',encoding='utf-8') as f:
        json.dump({'version':'1.0','perfil':'GESD PNG no interlazado; filtro 0; 8 bits','ancho_supuesto':args.ancho,'canales_supuesto':args.canales,'alto_original_supuesto':args.alto_original or None,'resultados':results},f,ensure_ascii=False,indent=2)
    recovered=sum(r['estado']=='RECUPERACION_PARCIAL' for r in results)
    pending=sum(r['estado']=='PENDIENTE_JPEG' for r in results)
    print(f'Fin: {recovered}/{len(todo)} recuperaciones parciales; {pending} JPEG pendientes. Originales no modificados.',flush=True)
    return 0 if recovered==len(todo) else 1

if __name__=='__main__':
    sys.exit(main())
