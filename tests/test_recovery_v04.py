import io,shutil,subprocess,tempfile,unittest
from pathlib import Path
import numpy as np
from PIL import Image
from engine import run,Settings,media_name
from jpeg_profiles import profile
from jpeg_recovery import reconstruct as baseline
from jpeg_restart import reconstruct as restarted
from avc_reference import reconstruct as avc_reconstruct
from png_recovery import KNOWN_PREFIX,FOOTER,MARKER

def damaged(data):
    assert len(data)>KNOWN_PREFIX
    return b'\0'*KNOWN_PREFIX+data[KNOWN_PREFIX:]+b'\0'*(FOOTER-len(MARKER))+MARKER

def synthetic_jpeg(w,h,**kw):
    rng=np.random.default_rng(22)
    y,x=np.mgrid[:h,:w]
    a=np.stack([120+75*np.sin(x/53)+25*np.cos(y/63),120+70*np.sin(x/90+y/80),120+60*np.sin(x/64)*np.cos(y/49)],axis=2)
    a=np.clip(a+rng.normal(0,31,a.shape),0,255).astype('uint8')
    buf=io.BytesIO();Image.fromarray(a).save(buf,'JPEG',quality=95,**kw)
    return buf.getvalue()

class ExpandedTests(unittest.TestCase):
    def test_restart_rows(self):
        raw=synthetic_jpeg(640,480,restart_marker_rows=1)
        d=damaged(raw);out,meta=restarted(d,95)
        self.assertEqual(meta['ancho'],640);self.assertGreater(meta['alto'],64)
        self.assertGreater(meta['intervalos_reinicio'],2)
        with Image.open(io.BytesIO(out)) as im:
            im.load();self.assertEqual(im.width,640)
    def test_restart_nonrow(self):
        raw=synthetic_jpeg(960,720,restart_marker_blocks=20)
        out,meta=restarted(damaged(raw),95)
        self.assertEqual(meta['ancho'],960)
        self.assertGreater(meta['intervalos_reinicio'],2)
    def test_comment_after_entropy(self):
        raw=synthetic_jpeg(800,600)
        raw=raw[:-2]+b'\xff\xfe\x00\x06test'+raw[-2:]
        out,meta=baseline(damaged(raw),95)
        self.assertEqual(meta['ancho'],800)
        with Image.open(io.BytesIO(out)) as im:im.load()
    def test_optimized_reference(self):
        raw=synthetic_jpeg(800,600,optimize=True)
        result,meta=baseline(damaged(raw),profile=profile(raw))
        self.assertEqual(meta['ancho'],800)
        self.assertEqual(meta['perfil'],'JPEG con referencia')
        with Image.open(io.BytesIO(result)) as im:im.load()
    def test_reference_metadata_not_copied(self):
        raw=synthetic_jpeg(640,480,comment=b'not copied')
        pr=profile(raw)
        self.assertNotIn(b'not copied',pr.header)
    def test_duplicate_suffix(self):
        self.assertEqual(media_name(Path('foto.JPG(1).gesd')),('foto(1)','jpg'))
    @unittest.skipUnless(shutil.which('ffmpeg'),'FFmpeg not installed')
    def test_avc_reference(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'ref.mp4';out=Path(td)/'out.mp4'
            r=subprocess.run(['ffmpeg','-nostdin','-v','error','-f','lavfi','-i','testsrc2=size=640x360:rate=25','-t','8','-c:v','libx264','-g','25','-bf','2','-crf','18','-movflags','+faststart','-an',str(p)],capture_output=True)
            if r.returncode:self.skipTest('No libx264 test encoder')
            m=avc_reconstruct(damaged(p.read_bytes()),out,'ffmpeg',td)
            self.assertGreaterEqual(m['fotogramas'],25);self.assertTrue(out.is_file())

if __name__=='__main__':unittest.main()
