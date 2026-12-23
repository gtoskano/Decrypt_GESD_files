import io, tempfile, unittest, shutil, subprocess
from pathlib import Path
import numpy as np
from PIL import Image
from engine import recover_file,Settings
from png_recovery import KNOWN_PREFIX,FOOTER,MARKER

def simulate(data):
    return bytes(KNOWN_PREFIX)+data[KNOWN_PREFIX:]+bytes(FOOTER-len(MARKER))+MARKER

class MediaTests(unittest.TestCase):
    def test_jpeg_no_external_recovery_module(self):
        rng=np.random.default_rng(7);y,x=np.mgrid[0:640,0:960]
        a=np.stack([(x*.2+y*.1)%256,(x*.1+y*.25)%256,(x*.2-y*.1)%256],axis=2)
        a=np.uint8(np.clip(a+rng.normal(0,12,a.shape),0,255))
        buf=io.BytesIO();Image.fromarray(a).save(buf,'JPEG',quality=97,subsampling=2,optimize=False)
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'example.jpg.gesd';o=Path(t)/'out.jpg';p.write_bytes(simulate(buf.getvalue()))
            r=recover_file(p,o,Settings());self.assertEqual(r['estado'],'RECUPERACION_PARCIAL',r)
            self.assertEqual(r['ancho'],960)
            with Image.open(o) as im:im.load();self.assertEqual(im.width,960)
    def test_fully_encrypted_classification(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'short.jpg.gesd';o=Path(t)/'out.jpg'
            p.write_bytes(b'\xff\xd8\xff\xe0'+bytes(10000)+bytes(FOOTER-len(MARKER))+MARKER)
            r=recover_file(p,o,Settings());self.assertEqual(r['estado'],'CLAVE_REQUERIDA');self.assertFalse(o.exists())
    @unittest.skipUnless(shutil.which('ffmpeg'),'FFmpeg not installed')
    def test_indexed_mp4_different_dimensions(self):
        with tempfile.TemporaryDirectory() as t:
            t=Path(t);v=t/'plain.mp4';p=t/'sample.mp4.gesd';o=t/'out.mp4'
            r=subprocess.run(['ffmpeg','-nostdin','-v','error','-f','lavfi','-i','testsrc2=size=640x360:rate=25','-f','lavfi','-i','sine=frequency=440:sample_rate=44100','-t','9','-c:v','libx264','-preset','ultrafast','-g','25','-c:a','aac','-y',str(v)],capture_output=True)
            if r.returncode:self.skipTest('FFmpeg test encoder unavailable')
            p.write_bytes(simulate(v.read_bytes()))
            r=recover_file(p,o,Settings());self.assertEqual(r['estado'],'RECUPERACION_PARCIAL',r)
            self.assertIn('MOOV',r['perfil'])
