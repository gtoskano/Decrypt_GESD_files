"""Isolated diagnostic exact EOI-DP. Requires explicitly built native library.
Input is an **already unstuffed, intact JPEG scan suffix**, not ciphertext.
Returns syntax hypotheses only. No file-writing, recovery status, or GUI integration.
"""
import ctypes as C
import numpy as np

P = C.c_void_p
MAX_SCAN_BYTES = 1024 * 1024  # limit native arrays, experimental only

def ptr(a):
    return a.ctypes.data

class ExactEOI:
    def __init__(self, library_path):
        self.lib = C.CDLL(str(library_path))
        self.lib.block_next.argtypes = [P,C.c_int,P,P,P]
        self.lib.block_next.restype = None
        self.lib.mcu_dp.argtypes = [P,C.c_int,P,C.c_int,C.c_int,P,P]
        self.lib.mcu_dp.restype = None

    def prepare(self, suffix, tables, table_pairs):
        if not isinstance(suffix, bytes) or not 1 <= len(suffix) <= MAX_SCAN_BYTES:
            raise ValueError("Expected 1..1 MiB of intact, unstuffed JPEG entropy")
        d = np.frombuffer(suffix+b"\0"*3,dtype=np.uint8)
        E = len(suffix)*8
        trans = {}
        for dc,ac in set(table_pairs):
            dt = np.asarray(tables[dc],dtype=np.uint16)
            at = np.asarray(tables[ac],dtype=np.uint16)
            if dt.shape != (65536,) or at.shape != (65536,) or (dt >> 8).max() > 16 or (at >> 8).max() > 16:
                raise ValueError("Invalid DHT lookup")
            out = np.empty(E,np.int32)
            self.lib.block_next(ptr(d),E,ptr(dt),ptr(at),ptr(out))
            trans[dc,ac] = out
        return d,E,trans

    def solve(self, prepared, component_tables, layout, allow_zero_pad=False):
        d,E,trans = prepared
        if not 1 <= len(layout) <= 12:
            raise ValueError("Invalid MCU layout")
        choices = (P*len(layout))(*(ptr(trans[component_tables[c]]) for c in layout))
        length = np.empty(E+1,np.int32)
        next_ = np.empty(E+1,np.int32)
        self.lib.mcu_dp(ptr(d),E,choices,len(layout),int(allow_zero_pad),ptr(length),ptr(next_))
        return length,next_

def longest_path(length,next_):
    p = int(np.argmax(length)); n = int(length[p]); starts = []
    while p >= 0 and next_[p] >= 0:
        starts.append(p); p = int(next_[p])
    if len(starts) != n:
        raise ValueError("Invalid native path")
    return starts,p
