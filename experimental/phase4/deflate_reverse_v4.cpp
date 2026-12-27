// Phase 4 Hardened RFC 1951 Reverse DEFLATE DAG kernel.
// Improvements over Phase 3:
// - Uses int64_t for reach_bytes to prevent int32 overflow on large RLE expansions.
// - Enforces explicit max_tokens and max_out_bytes resource budgets.
// - Strict RFC 1951 bounds validation on every lookup entry.
// Build on Linux:
//   c++ -O3 -shared -fPIC experimental/phase4/deflate_reverse_v4.cpp -o /tmp/deflate_reverse_v4.so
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

EXPORT void deflate_token_next_v4(const uint8_t *d, int E_eob,
                                  const uint16_t *lit_tab, const uint16_t *dist_tab,
                                  int32_t *next_bit, int32_t *out_bytes) {
    auto peek15 = [&](int p) -> uint32_t {
        int i = p >> 3;
        uint32_t w = (uint32_t)d[i] | ((uint32_t)d[i + 1] << 8) | ((uint32_t)d[i + 2] << 16);
        return (w >> (p & 7)) & 32767u;
    };
    auto read_bits = [&](int p, int n) -> uint32_t {
        if (n <= 0) return 0;
        int i = p >> 3;
        uint32_t w = (uint32_t)d[i] | ((uint32_t)d[i + 1] << 8) | ((uint32_t)d[i + 2] << 16);
        return (w >> (p & 7)) & ((1u << n) - 1u);
    };
    for (int p = 0; p < E_eob; ++p) {
        next_bit[p] = -1;
        out_bytes[p] = 0;
        uint16_t lv = lit_tab[peek15(p)];
        int lb = lv >> 9;
        int sym = lv & 511;
        if (lb < 1 || lb > 15 || p + lb > E_eob) continue;
        if (sym < 256) {
            next_bit[p] = p + lb;
            out_bytes[p] = 1;
        } else if (sym == 256 || sym > 285) {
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
            if (db < 1 || db > 15 || dsym >= 30) continue;
            int de = DIST_EXTRA[dsym];
            q += db + de;
            if (q > E_eob) continue;
            next_bit[p] = q;
            out_bytes[p] = mlen;
        }
    }
}

// Backward DAG propagation with int64_t reach_bytes and explicit resource budgets.
EXPORT void deflate_reverse_dp_v4(int E_eob, const int32_t *next_bit, const int32_t *out_bytes,
                                  int32_t max_tokens, int64_t max_out_bytes,
                                  int32_t *reach_tok, int64_t *reach_bytes) {
    for (int p = 0; p <= E_eob; ++p) {
        reach_tok[p] = -1;
        reach_bytes[p] = 0;
    }
    reach_tok[E_eob] = 0;
    reach_bytes[E_eob] = 0;
    for (int p = E_eob - 1; p >= 0; --p) {
        int q = next_bit[p];
        if (q > p && q <= E_eob && reach_tok[q] >= 0) {
            int32_t nt = reach_tok[q] + 1;
            int64_t nb = reach_bytes[q] + (int64_t)out_bytes[p];
            if (nt <= max_tokens && nb <= max_out_bytes) {
                reach_tok[p] = nt;
                reach_bytes[p] = nb;
            }
        }
    }
}
