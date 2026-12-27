// Experimental Phase 3 Reverse DEFLATE (RFC 1951) exact DAG reachability kernel.
// Anchored to a known final-block start bit (E_end = B_end_byte * 8 + B_end_bit).
// Build on Linux: c++ -O3 -shared -fPIC experimental/phase3/deflate_reverse_dp.cpp -o /tmp/deflate_reverse_dp.so
#include <cstdint>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

static const uint16_t LEN_BASE[29] = {
    3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,
    35,43,51,59,67,83,99,115,131,163,195,227,258
};
static const uint8_t LEN_EXTRA[29] = {
    0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,
    3,3,3,3,4,4,4,4,5,5,5,5,0
};
static const uint8_t DIST_EXTRA[30] = {
    0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,
    7,7,8,8,9,9,10,10,11,11,12,12,13,13
};

// d has at least ((E_eob + 7) / 8) + 8 zero guard bytes.
// lit_tab[32768]: (nbits << 9) | sym (nbits in 1..15, sym in 0..285; 0 = invalid).
// dist_tab[32768]: (nbits << 5) | dsym (nbits in 1..15, dsym in 0..29; 0 = invalid).
// For each bit position p in [0 .. E_eob - 1], computes next bit position and
// uncompressed byte count of ONE valid non-EOB RFC 1951 token, or -1 if invalid.
EXPORT void deflate_token_next(const uint8_t *d, int E_eob,
                               const uint16_t *lit_tab, const uint16_t *dist_tab,
                               int32_t *next_bit, int32_t *out_bytes) {
    auto peek15 = [&](int p) -> uint32_t {
        int i = p >> 3;
        uint32_t w = (uint32_t)d[i] | ((uint32_t)d[i+1] << 8) | ((uint32_t)d[i+2] << 16);
        return (w >> (p & 7)) & 32767u;
    };
    auto read_bits = [&](int p, int n) -> uint32_t {
        if (n <= 0) return 0;
        int i = p >> 3;
        uint32_t w = (uint32_t)d[i] | ((uint32_t)d[i+1] << 8) | ((uint32_t)d[i+2] << 16);
        return (w >> (p & 7)) & ((1u << n) - 1u);
    };
    for (int p = 0; p < E_eob; ++p) {
        next_bit[p] = -1;
        out_bytes[p] = 0;
        uint16_t lv = lit_tab[peek15(p)];
        int lb = lv >> 9;
        int sym = lv & 511;
        if (!lb || p + lb > E_eob) continue;
        if (sym < 256) {
            next_bit[p] = p + lb;
            out_bytes[p] = 1;
        } else if (sym == 256 || sym > 285) {
            // EOB (256) is forbidden strictly before E_eob; 286..287 are invalid RFC 1951 codes.
            continue;
        } else {
            int li = sym - 257;
            int le = LEN_EXTRA[li];
            int q = p + lb;
            if (q + le >= E_eob) continue;
            int mlen = LEN_BASE[li] + (int)read_bits(q, le);
            q += le;
            uint16_t dv = dist_tab[peek15(q)];
            int db = dv >> 5;
            int dsym = dv & 31;
            if (!db || dsym >= 30) continue;
            int de = DIST_EXTRA[dsym];
            q += db + de;
            if (q > E_eob) continue;
            next_bit[p] = q;
            out_bytes[p] = mlen;
        }
    }
}

// Backward DAG propagation from exact EOB start bit E_eob down to 0.
// reach_tok[p] = exact number of valid RFC 1951 tokens reaching E_eob, or -1 if unreachable.
// reach_bytes[p] = corresponding uncompressed output byte count along that chain.
EXPORT void deflate_reverse_dp(int E_eob, const int32_t *next_bit, const int32_t *out_bytes,
                               int32_t *reach_tok, int32_t *reach_bytes) {
    for (int p = 0; p <= E_eob; ++p) {
        reach_tok[p] = -1;
        reach_bytes[p] = 0;
    }
    reach_tok[E_eob] = 0;
    reach_bytes[E_eob] = 0;
    for (int p = E_eob - 1; p >= 0; --p) {
        int q = next_bit[p];
        if (q > p && q <= E_eob && reach_tok[q] >= 0) {
            reach_tok[p] = reach_tok[q] + 1;
            reach_bytes[p] = reach_bytes[q] + out_bytes[p];
        }
    }
}
