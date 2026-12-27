"""Run: from repo root, c++ -O3 -shared -fPIC experimental/phase3/exact_eoi_dp.cpp -o /tmp/exact_eoi_dp.so
OLIMPO_EOI_LIB=/tmp/exact_eoi_dp.so python -m unittest experimental.phase3.test_exact_eoi_dp
"""
import io
import os
import unittest
import numpy as np
from PIL import Image,ImageFilter
from jpeg_recovery import Reader,header,width_guess_idct_edges
from experimental.phase3.exact_eoi_dp import ExactEOI,longest_path

@unittest.skipUnless(os.getenv("OLIMPO_EOI_LIB"),"Optional native research library not built")
class ExactEOITests(unittest.TestCase):
    def setUp(self):
        self.dp=ExactEOI(os.environ["OLIMPO_EOI_LIB"])
        self.tables=header(85,2)[2]
        self.ct=((0,16),(1,17),(1,17))
        self.layout=(0,0,0,0,1,2)

    def encode(self,seed):
        x=np.random.default_rng(seed).integers(0,256,(1024,1280,3),dtype=np.uint8)
        im=Image.fromarray(x).filter(ImageFilter.GaussianBlur(1.2))
        b=io.BytesIO();im.save(b,"JPEG",quality=95,subsampling=2,optimize=False)
        raw=b.getvalue();sos=raw.index(b"\xff\xda")
        start=sos+2+int.from_bytes(raw[sos+2:sos+4],"big")
        return raw[start:-2].replace(b"\xff\x00",b"\xff")[-40000:]

    def test_exhaustive_small_against_python_oracle(self):
        for seed in range(4):
            data=self.encode(seed)[-120:]
            r=Reader(data,self.tables,self.ct)
            l,_=self.dp.solve(self.dp.prepare(data,self.tables,self.ct),self.ct,self.layout)
            for p in range(r.end-1,-1,-1):
                tail=r.tail(p,self.layout,min_mcus=1)
                if tail is None:
                    self.assertLessEqual(l[p],0)
                else:
                    self.assertEqual(l[p],len(tail[0]))

    def test_geometry_three_synthetic_held_out(self):
        for seed in range(3):
            data=self.encode(seed);r=Reader(data,self.tables,self.ct)
            l,n=self.dp.solve(self.dp.prepare(data,self.tables,self.ct),self.ct,self.layout)
            starts,end=longest_path(l,n)
            self.assertGreater(len(starts),300)
            self.assertLess(starts[0],len(data)*8*0.01)
            blocks=r.decode_blocks(starts[0],self.layout,max_mcus=len(starts))
            self.assertEqual(width_guess_idct_edges(blocks,2,2)[0],80)

    def test_noise_no_substantial_standard_chain(self):
        for seed in range(20,23):
            data=np.random.default_rng(seed).integers(0,256,20000,dtype=np.uint8).tobytes()
            l,_=self.dp.solve(self.dp.prepare(data,self.tables,self.ct),self.ct,self.layout)
            self.assertLess(int(l.max()),24)

if __name__=="__main__": unittest.main()
