import io
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from pathlib import Path
from PIL import Image
from test_improvements import realistic_gesd, synthetic_photo
from backup_search import BackupIndex
from aac_multiframe import reconstruct, grouped_gaps
from engine import recover_file, run, Settings
from gesd_inspect import sha256_file
from png_recovery import KNOWN_PREFIX

class Recovery051Tests(unittest.TestCase):
    def photo(self):
        b=io.BytesIO()
        Image.fromarray(synthetic_photo(640,480,seed=99)).save(b,'JPEG',quality=95)
        self.assertGreater(len(b.getvalue()),KNOWN_PREFIX+4096)
        return b.getvalue()

    def test_backup_renamed_and_zip(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td); original=self.photo()
            src=base/'old.jpg.gesd';src.write_bytes(realistic_gesd(original))
            backups=base/'backups';backups.mkdir()
            with zipfile.ZipFile(backups/'copy.zip','w') as z:
                z.writestr('folder/different.jpg',original)
                z.writestr('../unsafe.jpg',original)
            h=sha256_file(src)
            s=Settings(backup_dir=str(backups))
            r=recover_file(src,base/'result_RECUPERACION_PARCIAL.jpg',s,BackupIndex(backups))
            self.assertEqual(r['estado'],'RESPALDO_COINCIDENTE',r)
            self.assertEqual((base/r['salida']).read_bytes(),original)
            self.assertEqual(sha256_file(src),h)
            self.assertFalse((base/'unsafe.jpg').exists())

    def test_backup_decoder_only_allows_jpeg_png(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            original = self.photo()
            p = base/'original.jpg.gesd'; p.write_bytes(realistic_gesd(original))
            bk = base/'backup'; bk.mkdir(); (bk/'original.jpg').write_bytes(original)
            with patch('backup_search.Image.open', wraps=Image.open) as decoder:
                match, _ = BackupIndex(bk).match(p.read_bytes(), 'original.jpg', 1024*1024)
                self.assertIsNotNone(match)
                self.assertEqual(decoder.call_count, 2)
                for call in decoder.call_args_list:
                    self.assertEqual(call.kwargs['formats'], ['JPEG','PNG'])

    def test_short_backup_only_review_and_resume(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td); bk=base/'bk';bk.mkdir()
            b=io.BytesIO();Image.new('RGB',(30,30),(70,100,30)).save(b,'JPEG');img=b.getvalue()
            p=base/'short.jpg.gesd';p.write_bytes(realistic_gesd(img))
            rd,rows=run([p],base,Settings())
            self.assertEqual(rows[0]['estado'],'CLAVE_REQUERIDA')
            (bk/'short.jpg').write_bytes(img)
            rd,rows=run([p],base,Settings(backup_dir=str(bk)),resume_dir=rd)
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['estado'],'CLAVE_REQUERIDA')
            self.assertTrue(rows[0]['respaldos_por_revisar'])
            self.assertEqual(len(list(rd.glob('*.jpg'))),0)

    def test_backup_wrong_suffix(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td);raw=self.photo()
            p=base/'original.jpg.gesd';p.write_bytes(realistic_gesd(raw))
            bk=base/'bk';bk.mkdir(); b=bytearray(raw);b[-20]^=1;(bk/'original.jpg').write_bytes(b)
            match,review=BackupIndex(bk).match(p.read_bytes(),'original.jpg',1024*1024)
            self.assertIsNone(match)
            self.assertFalse(review)

    def test_backup_ambiguous_prefix_never_selected(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td);raw=self.photo();p=base/'original.jpg.gesd';p.write_bytes(realistic_gesd(raw))
            bk=base/'bk';bk.mkdir(); (bk/'one.jpg').write_bytes(raw)
            # Different JFIF density metadata, same size and intact suffix.
            b=bytearray(raw); b[13]^=1;(bk/'two.jpg').write_bytes(b)
            match,review=BackupIndex(bk).match(p.read_bytes(),'original.jpg',1024*1024)
            self.assertIsNone(match);self.assertEqual(len(review),2)

    def test_existing_output_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td);p=base/'short.jpg.gesd'
            p.write_bytes(realistic_gesd(b'\xff\xd8\xff\xe0\0'+b'A'*5000))
            o=base/'existing.jpg';o.write_bytes(b'keep')
            r=recover_file(p,o,Settings())
            self.assertEqual(o.read_bytes(),b'keep')
            self.assertEqual(r['estado'],'NO_RECUPERADO')

    def test_nested_destination_rejected_for_imported_folder(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td);src=base/'source';src.mkdir();dest=src/'nested';dest.mkdir()
            p=src/'short.jpg.gesd';p.write_bytes(realistic_gesd(b'\xff\xd8\xff\xe0\0'+b'A'*5000))
            with self.assertRaises(ValueError):
                run([p],dest,Settings(),source_roots=[src])

    def test_grouped_aac_ffmpeg_no_faad(self):
        ff=shutil.which('ffmpeg')
        self.assertTrue(ff,'FFmpeg required in CI')
        with tempfile.TemporaryDirectory() as td:
            base=Path(td);encoded=base/'test.aac'
            subprocess.run([ff,'-nostdin','-v','error','-f','lavfi','-i','sine=frequency=630:sample_rate=44100',
                            '-t','4','-ac','2','-c:a','aac','-b:a','128k','-f','adts',str(encoded)],check=True)
            raw=encoded.read_bytes();pos=0;frames=[]
            while pos+7<len(raw):
                n=((raw[pos+3]&3)<<11)|(raw[pos+4]<<3)|(raw[pos+5]>>5)
                self.assertGreater(n,7);frames.append(raw[pos+7:pos+n]);pos+=n
            # Actual contiguous raw AAC blocks, fragmented by mock AU boundaries.
            # Frames per chunk: 20; video cadence alternates 11/12 at 25 fps.
            d=bytearray();aus=[];nchunks=0
            for k in range(0,len(frames)-19,20):
                for j in range(11 if nchunks%5 in (0,1) else 12):
                    start=len(d);d.extend(b'V'*40);aus.append((start,len(d),'p',[],0))
                d.extend(b''.join(frames[k:k+20]));nchunks+=1
            start=len(d);d.extend(b'V'*40);aus.append((start,len(d),'p',[],0))
            out=base/'audio.flac'
            r=reconstruct(bytes(d),aus,out,ff,[(4,2,44100)])
            self.assertEqual(r['muestras_aac'],nchunks*20)
            self.assertEqual(r['frecuencia_hz'],44100)
            self.assertTrue(out.is_file())

if __name__=='__main__':unittest.main()
