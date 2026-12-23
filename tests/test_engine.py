import unittest,tempfile,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine import run,Settings
from video_recovery import adts,readnal
from png_recovery import MARKER,KNOWN_PREFIX,FOOTER
class SafetyTests(unittest.TestCase):
    def test_bad_input_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td);p=d/'bad.png.gesd';data=b'invalid';p.write_bytes(data)
            r,rows=run([p],d,Settings())
            self.assertEqual(p.read_bytes(),data)
            self.assertEqual(rows[0]['estado'],'NO_RECUPERADO')
            self.assertEqual(sorted(x.name for x in r.iterdir()),['resultados.csv','resultados.json'])
    def test_unique_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td);p=d/'bad.mp4.gesd';p.write_bytes(b'\0'*(KNOWN_PREFIX+FOOTER-len(MARKER))+MARKER)
            a,_=run([p],d,Settings());b,_=run([p],d,Settings());self.assertNotEqual(a,b)
    def test_adts(self):
        a=adts(b'abc',4,2)
        self.assertEqual(a[-3:],b'abc');self.assertEqual(((a[3]&3)<<11)|(a[4]<<3)|(a[5]>>5),len(a))
    def test_bad_nal(self):self.assertIsNone(readnal(b'\x00\x00\xff\xff\x25\xb8\x10abcd',0))
if __name__=='__main__':unittest.main()
