// Experimental baseline JPEG suffix research. No decryption, no file I/O.
// Build on Linux: c++ -O3 -shared -fPIC exact_eoi_dp.cpp -o exact_eoi_dp.so
#include <cstdint>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

// d has E bits (byte-aligned), followed by three zero guard bytes.
// dt/at are 65536-entry Annex K or validated DHT lookup tables.
// For each bit position return the end of one syntactically valid block, or -1.
EXPORT void block_next(const uint8_t *d, int E, const uint16_t *dt,
                       const uint16_t *at, int32_t *out) {
    auto peek = [&](int p) -> int {
        int i = p >> 3;
        return ((d[i] << 16 | d[i+1] << 8 | d[i+2]) >> (8-(p&7))) & 65535;
    };
    for (int i = 0; i < E; ++i) {
        int p = i, v = dt[peek(p)], bits = v >> 8, n = v & 255;
        out[i] = -1;
        if (!bits || n > 11 || p+bits+n > E) continue;
        p += bits+n;
        int k = 1;
        while (k < 64) {
            if (p >= E) { p = -1; break; }
            v = at[peek(p)]; bits = v >> 8;
            int x = v & 255;
            if (!bits) { p = -1; break; }
            p += bits;
            if (!x) break;
            if (x == 240) k += 16;
            else {
                n = x & 15;
                if (!n || n > 10) { p = -1; break; }
                k += x >> 4;
                if (k >= 64) { p = -1; break; }
                p += n; ++k;
            }
            if (k > 64 || p > E) { p = -1; break; }
        }
        if (p > i && p <= E) out[i] = p;
    }
}

// Exact DAG recurrence, not a chunk probe. Process every bit in reverse.
// len[p] counts MCUs from p to a legal EOI pad; next[p] gives the next MCU.
// This establishes syntactic reachability under the supplied tables only,
// NOT the original encoding, geometry, fidelity or absence of false positives.
EXPORT void mcu_dp(const uint8_t *d, int E, const int32_t *const *trans,
                   int ncomp, int zero_pad, int32_t *len, int32_t *next) {
    for (int p = E; p >= 0; --p) { len[p] = -1; next[p] = -1; }
    for (int r = 0; r < 8 && r <= E; ++r) {
        int p = E-r;
        if (!r) { len[p] = 0; continue; }
        int b = d[p>>3] & ((1<<r)-1);
        if (b == (1<<r)-1 || (zero_pad && !b)) len[p] = 0;
    }
    for (int p = E-1; p >= 0; --p) {
        int z = p; bool ok = true;
        for (int j = 0; j < ncomp; ++j) {
            if (z < 0 || z >= E) { ok = false; break; }
            z = trans[j][z];
        }
        if (ok && z > p && len[z] >= 0 && len[z]+1 > len[p]) {
            len[p] = len[z]+1; next[p] = z;
        }
    }
}
