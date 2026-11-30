// Moltiplicazione di interi enormi con NTT parallela (OpenMP) e vettorizzata (AVX2).
//  - schema "four-step" con lunghezze 2^k, 3*2^k e 5*2^k (meno spreco di padding)
//  - farfalle radix-4 con tabelle dei twiddle contigue per ogni passo
//  - colonne trasformate 8 alla volta "a lotti" (una linea di cache per riga)
//  - radice quarta dell'unita' = +-2^48 (solo shift + riduzione)
//  - AVX2: 4 elementi alla volta (se disponibile), altrimenti codice scalare
// Primo "Goldilocks" p = 2^64 - 2^32 + 1  (p-1 = 2^32 * 3 * 5 * 17 * 257 * 65537).
// Cifre da 16 bit -> coefficienti < 2^63 < p, quindi il prodotto e' esatto.
#pragma once
#include <omp.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>

#if defined(__AVX2__)
#include <immintrin.h>
#define BIGMUL_AVX2 1
#endif

namespace bigmul {

using u64 = std::uint64_t;
using u128 = unsigned __int128;

constexpr u64 P = 0xFFFFFFFF00000001ULL;   // 2^64 - 2^32 + 1
constexpr u64 EPS = 0xFFFFFFFFULL;         // 2^64 - P  (cioe' 2^64 = EPS mod P)
constexpr u64 TWO48 = u64(1) << 48;        // radice quarta dell'unita' (a meno del segno)
constexpr u64 GEN = 7;                     // generatore del gruppo moltiplicativo
constexpr std::size_t SMALL = std::size_t(1) << 14; // fino a qui: trasformata diretta in cache
constexpr std::size_t COLS = 8;            // colonne elaborate insieme (una linea di cache)
constexpr std::size_t SCHOOL_LIMIT = 48;   // sotto: moltiplicazione scolastica
constexpr std::size_t MIXED_MIN_K = 14;    // lunghezze 3*2^k e 5*2^k solo per k >= questo
static_assert(COLS == 8, "il kernel a lotti lavora su 8 colonne");

// ---------------- statistiche (per capire dove va il tempo) ----------------
struct Stats {
    double split = 0, forward = 0, pointwise = 0, inverse = 0, carry = 0;
};
inline Stats stats;
inline double t_cols = 0, t_rows = 0;      // tempi interni delle trasformate grandi

inline const char* simd_name() {
#ifdef BIGMUL_AVX2
    return "AVX2";
#else
    return "nessuna (scalare)";
#endif
}

// ---------------- aritmetica modulo P, scalare ----------------
inline u64 add_mod(u64 a, u64 b) {         // a, b < P
    const u64 nb = P - b;                  // a + b - P = a - (P - b)
    const u64 d = a - nb;
    return a >= nb ? d : d + P;
}
inline u64 sub_mod(u64 a, u64 b) {
    const u64 d = a - b;
    return a >= b ? d : d + P;
}
inline u64 reduce(u128 x) {                // x = lo + hl*2^64 + hh*2^96 = lo + hl*EPS - hh
    const u64 lo = (u64)x, hi = (u64)(x >> 64);
    const u64 hh = hi >> 32, hl = hi & EPS;
    u64 t0;
    const bool borrow = __builtin_sub_overflow(lo, hh, &t0);
    t0 -= EPS & (0 - (u64)borrow);
    const u64 t1 = hl * EPS;
    u64 r;
    const bool carry = __builtin_add_overflow(t0, t1, &r);
    r += EPS & (0 - (u64)carry);
    return r >= P ? r - P : r;
}
inline u64 mul_mod(u64 a, u64 b) { return reduce((u128)a * b); }
inline u64 mul_j(u64 x, bool neg) {        // x * (+-2^48)
    const u64 r = reduce((u128)x << 48);
    return neg ? (r ? P - r : 0) : r;
}
inline u64 pow_mod(u64 b, u64 e) {
    u64 r = 1;
    while (e) {
        if (e & 1) r = mul_mod(r, b);
        b = mul_mod(b, b);
        e >>= 1;
    }
    return r;
}
inline u64 inv_mod(u64 x) { return pow_mod(x, P - 2); }
inline u64 root_of_order(std::size_t k) { return pow_mod(GEN, (P - 1) / k); }

// ---------------- aritmetica modulo P, AVX2 (4 elementi alla volta) ----------------
#ifdef BIGMUL_AVX2
using v4 = __m256i;
inline v4 vset1(u64 x) { return _mm256_set1_epi64x((long long)x); }
inline v4 vload(const u64* p) { return _mm256_loadu_si256((const v4*)p); }
inline void vstore(u64* p, v4 v) { _mm256_storeu_si256((v4*)p, v); }
inline v4 ugt(v4 a, v4 b) {                // a > b (senza segno), maschera per elemento
    const v4 s = vset1(0x8000000000000000ULL);
    return _mm256_cmpgt_epi64(_mm256_xor_si256(a, s), _mm256_xor_si256(b, s));
}
inline v4 vadd(v4 a, v4 b) {
    const v4 p = vset1(P);
    const v4 nb = _mm256_sub_epi64(p, b);
    const v4 d = _mm256_sub_epi64(a, nb);
    return _mm256_add_epi64(d, _mm256_and_si256(ugt(nb, a), p));
}
inline v4 vsub(v4 a, v4 b) {
    const v4 d = _mm256_sub_epi64(a, b);
    return _mm256_add_epi64(d, _mm256_and_si256(ugt(b, a), vset1(P)));
}
inline v4 vreduce(v4 lo, v4 hi) {
    const v4 eps = vset1(EPS);
    const v4 hh = _mm256_srli_epi64(hi, 32);
    const v4 hl = _mm256_and_si256(hi, eps);
    v4 t0 = _mm256_sub_epi64(lo, hh);
    t0 = _mm256_sub_epi64(t0, _mm256_and_si256(ugt(hh, lo), eps));
    const v4 t1 = _mm256_sub_epi64(_mm256_slli_epi64(hl, 32), hl);   // hl * EPS
    v4 r = _mm256_add_epi64(t0, t1);
    r = _mm256_add_epi64(r, _mm256_and_si256(ugt(t0, r), eps));
    const v4 p = vset1(P);
    return _mm256_sub_epi64(r, _mm256_andnot_si256(ugt(p, r), p));  // se r >= P: r - P
}
inline v4 vmul(v4 a, v4 b) {               // prodotto 64x64 -> 128 con 4 moltiplicazioni 32x32
    const v4 m32 = vset1(0xFFFFFFFFULL);
    const v4 ah = _mm256_srli_epi64(a, 32), bh = _mm256_srli_epi64(b, 32);
    const v4 ll = _mm256_mul_epu32(a, b);
    const v4 lh = _mm256_mul_epu32(a, bh);
    const v4 hl = _mm256_mul_epu32(ah, b);
    const v4 hh = _mm256_mul_epu32(ah, bh);
    const v4 t = _mm256_add_epi64(_mm256_add_epi64(_mm256_srli_epi64(ll, 32), _mm256_and_si256(lh, m32)),
                                  _mm256_and_si256(hl, m32));
    const v4 lo = _mm256_or_si256(_mm256_and_si256(ll, m32), _mm256_slli_epi64(t, 32));
    const v4 hi = _mm256_add_epi64(_mm256_add_epi64(hh, _mm256_srli_epi64(lh, 32)),
                                   _mm256_add_epi64(_mm256_srli_epi64(hl, 32), _mm256_srli_epi64(t, 32)));
    return vreduce(lo, hi);
}
inline v4 vmul_j(v4 x, bool neg) {         // x * (+-2^48)
    const v4 r = vreduce(_mm256_slli_epi64(x, 48), _mm256_srli_epi64(x, 16));
    if (!neg) return r;
    const v4 z = _mm256_cmpeq_epi64(r, _mm256_setzero_si256());
    return _mm256_andnot_si256(z, _mm256_sub_epi64(vset1(P), r));
}
#endif

// ---------------- utilita' ----------------
inline unsigned log2_exact(std::size_t n) {
    unsigned k = 0;
    while ((std::size_t(1) << k) < n) ++k;
    return k;
}
inline std::size_t bitrev(std::size_t x, unsigned bits) {
    std::size_t r = 0;
    for (unsigned i = 0; i < bits; ++i) { r = (r << 1) | (x & 1); x >>= 1; }
    return r;
}
// Tabella completa t[j] = w^j per j < L.
inline std::unique_ptr<u64[]> make_full_table(std::size_t L, u64 w) {
    std::unique_ptr<u64[]> t(new u64[std::max<std::size_t>(L, 1)]);
    t[0] = 1;
    for (std::size_t j = 1; j < L; ++j) t[j] = mul_mod(t[j - 1], w);
    return t;
}

// Tabelle per i kernel radix-4: per ogni passo (q = L/4, L/16, ...) tre array contigui
// [w^j | w^2j | w^3j] per j < q, con w = radice di ordine 4q.
struct KTable {
    std::unique_ptr<u64[]> tw;
    std::size_t off[32] = {};
    std::size_t nst = 0;
    bool jneg = false;   // true se la radice quarta e' -2^48
};
inline KTable make_ktable(std::size_t L, u64 w) {
    KTable k;
    const auto full = make_full_table(L, w);
    k.jneg = L >= 4 && full[L / 4] != TWO48;
    std::size_t total = 0;
    for (std::size_t q = L / 4; q >= 1; q /= 4) { k.off[k.nst++] = total; total += 3 * q; }
    k.tw.reset(new u64[std::max<std::size_t>(total, 1)]);
    std::size_t s = 0;
    for (std::size_t q = L / 4; q >= 1; q /= 4, ++s) {
        const std::size_t st = L / (4 * q);
        u64* d = k.tw.get() + k.off[s];
        for (std::size_t j = 0; j < q; ++j) {
            d[j] = full[j * st];
            d[q + j] = full[2 * j * st];
            d[2 * q + j] = full[3 * j * st];
        }
    }
    return k;
}

// ---------------- farfalle radix-4 (dati contigui) ----------------
inline void dif4_block(u64* x, std::size_t q, const u64* w1, const u64* w2, const u64* w3, bool jneg) {
    u64* x0 = x;
    u64* x1 = x0 + q;
    u64* x2 = x1 + q;
    u64* x3 = x2 + q;
    std::size_t j = 0;
#ifdef BIGMUL_AVX2
    for (; j + 4 <= q; j += 4) {
        const v4 a0 = vload(x0 + j), a1 = vload(x1 + j), a2 = vload(x2 + j), a3 = vload(x3 + j);
        const v4 t0 = vadd(a0, a2), t2 = vsub(a0, a2);
        const v4 t1 = vadd(a1, a3), t3 = vmul_j(vsub(a1, a3), jneg);
        vstore(x0 + j, vadd(t0, t1));
        vstore(x1 + j, vmul(vsub(t0, t1), vload(w2 + j)));
        vstore(x2 + j, vmul(vadd(t2, t3), vload(w1 + j)));
        vstore(x3 + j, vmul(vsub(t2, t3), vload(w3 + j)));
    }
#endif
    for (; j < q; ++j) {
        const u64 a0 = x0[j], a1 = x1[j], a2 = x2[j], a3 = x3[j];
        const u64 t0 = add_mod(a0, a2), t2 = sub_mod(a0, a2);
        const u64 t1 = add_mod(a1, a3), t3 = mul_j(sub_mod(a1, a3), jneg);
        x0[j] = add_mod(t0, t1);
        x1[j] = mul_mod(sub_mod(t0, t1), w2[j]);
        x2[j] = mul_mod(add_mod(t2, t3), w1[j]);
        x3[j] = mul_mod(sub_mod(t2, t3), w3[j]);
    }
}
inline void dit4_block(u64* x, std::size_t q, const u64* w1, const u64* w2, const u64* w3, bool jneg) {
    u64* x0 = x;
    u64* x1 = x0 + q;
    u64* x2 = x1 + q;
    u64* x3 = x2 + q;
    std::size_t j = 0;
#ifdef BIGMUL_AVX2
    for (; j + 4 <= q; j += 4) {
        const v4 a0 = vload(x0 + j);
        const v4 y1 = vmul(vload(x1 + j), vload(w2 + j));
        const v4 y2 = vmul(vload(x2 + j), vload(w1 + j));
        const v4 y3 = vmul(vload(x3 + j), vload(w3 + j));
        const v4 u0 = vadd(a0, y1), u1 = vsub(a0, y1);
        const v4 u2 = vadd(y2, y3), u3 = vmul_j(vsub(y2, y3), jneg);
        vstore(x0 + j, vadd(u0, u2));
        vstore(x2 + j, vsub(u0, u2));
        vstore(x1 + j, vadd(u1, u3));
        vstore(x3 + j, vsub(u1, u3));
    }
#endif
    for (; j < q; ++j) {
        const u64 a0 = x0[j];
        const u64 y1 = mul_mod(x1[j], w2[j]);
        const u64 y2 = mul_mod(x2[j], w1[j]);
        const u64 y3 = mul_mod(x3[j], w3[j]);
        const u64 u0 = add_mod(a0, y1), u1 = sub_mod(a0, y1);
        const u64 u2 = add_mod(y2, y3), u3 = mul_j(sub_mod(y2, y3), jneg);
        x0[j] = add_mod(u0, u2);
        x2[j] = sub_mod(u0, u2);
        x1[j] = add_mod(u1, u3);
        x3[j] = sub_mod(u1, u3);
    }
}

// ---------------- trasformate corte a potenza di 2 (in cache) ----------------
// DIF: ingresso naturale -> uscita bit-reversed.
inline void dif_kernel(u64* x, std::size_t L, const KTable& k) {
    std::size_t q = L / 4;
    for (std::size_t s = 0; s < k.nst; ++s, q /= 4) {
        const u64* w1 = k.tw.get() + k.off[s];
        for (std::size_t b = 0; b < L; b += 4 * q) dif4_block(x + b, q, w1, w1 + q, w1 + 2 * q, k.jneg);
    }
    if (log2_exact(L) & 1) {   // esponente dispari: resta un passo radix-2 (twiddle = 1)
        for (std::size_t s = 0; s < L; s += 2) {
            const u64 u = x[s], v = x[s + 1];
            x[s] = add_mod(u, v);
            x[s + 1] = sub_mod(u, v);
        }
    }
}
// DIT inversa: ingresso bit-reversed -> uscita naturale (senza il fattore 1/L).
inline void dit_kernel(u64* x, std::size_t L, const KTable& k) {
    if (log2_exact(L) & 1) {
        for (std::size_t s = 0; s < L; s += 2) {
            const u64 u = x[s], v = x[s + 1];
            x[s] = add_mod(u, v);
            x[s + 1] = sub_mod(u, v);
        }
    }
    for (std::size_t s = k.nst; s-- > 0;) {
        const std::size_t q = L >> (2 * (s + 1));
        const u64* w1 = k.tw.get() + k.off[s];
        for (std::size_t b = 0; b < L; b += 4 * q) dit4_block(x + b, q, w1, w1 + q, w1 + 2 * q, k.jneg);
    }
}

#ifdef BIGMUL_AVX2
// ---------------- trasformate di 8 colonne insieme ("a lotti") ----------------
// buf[r*8 + c]: riga r delle 8 colonne = 2 vettori AVX2; stesso twiddle per tutte le colonne.
inline void dif_kernel_b8(u64* buf, std::size_t L, const KTable& k) {
    std::size_t h = L / 4;
    for (std::size_t s = 0; s < k.nst; ++s, h /= 4) {
        const u64* w1 = k.tw.get() + k.off[s];
        const u64* w2 = w1 + h;
        const u64* w3 = w2 + h;
        for (std::size_t b = 0; b < L; b += 4 * h) {
            for (std::size_t j = 0; j < h; ++j) {
                u64* p0 = buf + (b + j) * 8;
                u64* p1 = p0 + h * 8;
                u64* p2 = p1 + h * 8;
                u64* p3 = p2 + h * 8;
                const v4 W1 = vset1(w1[j]), W2 = vset1(w2[j]), W3 = vset1(w3[j]);
                for (std::size_t o = 0; o < 8; o += 4) {
                    const v4 a0 = vload(p0 + o), a1 = vload(p1 + o), a2 = vload(p2 + o), a3 = vload(p3 + o);
                    const v4 t0 = vadd(a0, a2), t2 = vsub(a0, a2);
                    const v4 t1 = vadd(a1, a3), t3 = vmul_j(vsub(a1, a3), k.jneg);
                    vstore(p0 + o, vadd(t0, t1));
                    vstore(p1 + o, vmul(vsub(t0, t1), W2));
                    vstore(p2 + o, vmul(vadd(t2, t3), W1));
                    vstore(p3 + o, vmul(vsub(t2, t3), W3));
                }
            }
        }
    }
    if (log2_exact(L) & 1) {
        for (std::size_t r = 0; r < L; r += 2) {
            u64* p0 = buf + r * 8;
            u64* p1 = p0 + 8;
            for (std::size_t o = 0; o < 8; o += 4) {
                const v4 u = vload(p0 + o), v = vload(p1 + o);
                vstore(p0 + o, vadd(u, v));
                vstore(p1 + o, vsub(u, v));
            }
        }
    }
}
inline void dit_kernel_b8(u64* buf, std::size_t L, const KTable& k) {
    if (log2_exact(L) & 1) {
        for (std::size_t r = 0; r < L; r += 2) {
            u64* p0 = buf + r * 8;
            u64* p1 = p0 + 8;
            for (std::size_t o = 0; o < 8; o += 4) {
                const v4 u = vload(p0 + o), v = vload(p1 + o);
                vstore(p0 + o, vadd(u, v));
                vstore(p1 + o, vsub(u, v));
            }
        }
    }
    for (std::size_t s = k.nst; s-- > 0;) {
        const std::size_t h = L >> (2 * (s + 1));
        const u64* w1 = k.tw.get() + k.off[s];
        const u64* w2 = w1 + h;
        const u64* w3 = w2 + h;
        for (std::size_t b = 0; b < L; b += 4 * h) {
            for (std::size_t j = 0; j < h; ++j) {
                u64* p0 = buf + (b + j) * 8;
                u64* p1 = p0 + h * 8;
                u64* p2 = p1 + h * 8;
                u64* p3 = p2 + h * 8;
                const v4 W1 = vset1(w1[j]), W2 = vset1(w2[j]), W3 = vset1(w3[j]);
                for (std::size_t o = 0; o < 8; o += 4) {
                    const v4 a0 = vload(p0 + o);
                    const v4 y1 = vmul(vload(p1 + o), W2);
                    const v4 y2 = vmul(vload(p2 + o), W1);
                    const v4 y3 = vmul(vload(p3 + o), W3);
                    const v4 u0 = vadd(a0, y1), u1 = vsub(a0, y1);
                    const v4 u2 = vadd(y2, y3), u3 = vmul_j(vsub(y2, y3), k.jneg);
                    vstore(p0 + o, vadd(u0, u2));
                    vstore(p2 + o, vsub(u0, u2));
                    vstore(p1 + o, vadd(u1, u3));
                    vstore(p3 + o, vsub(u1, u3));
                }
            }
        }
    }
}
#endif

// Moltiplica row[c] per step^c (twiddle del four-step), 4 alla volta se possibile.
inline void twiddle_row(u64* row, std::size_t C, u64 step) {
    std::size_t c = 0;
    u64 tw = 1;
#ifdef BIGMUL_AVX2
    if (C >= 8) {
        const u64 s2 = mul_mod(step, step), s3 = mul_mod(s2, step), s4 = mul_mod(s3, step);
        v4 t = _mm256_set_epi64x((long long)s3, (long long)s2, (long long)step, 1LL);
        const v4 st4 = vset1(s4);
        for (; c + 4 <= C; c += 4) {
            vstore(row + c, vmul(vload(row + c), t));
            t = vmul(t, st4);
        }
        tw = pow_mod(step, c);
    }
#endif
    for (; c < C; ++c) { row[c] = mul_mod(row[c], tw); tw = mul_mod(tw, step); }
}

// ---------------- righe di lunghezza C = m * M  (m = 1, 3, 5;  M = 2^b) ----------------
// Tabelle del passo radix-m, preparate una volta per trasformata:
//   W[a][b] = w_m^(a*b mod m),   tk[(k-1)*M + j] = w_C^(j*k)  (contigue per la vettorizzazione)
struct RowTables {
    std::size_t m = 1, M = 0;
    u64 W[5][5] = {};
    std::unique_ptr<u64[]> tk;
};
inline RowTables make_row_tables(std::size_t m, std::size_t M, u64 wC) {
    RowTables rt;
    rt.m = m;
    rt.M = M;
    if (m == 1) return rt;
    const std::size_t C = m * M;
    const auto full = make_full_table(C, wC);
    for (std::size_t a = 0; a < m; ++a)
        for (std::size_t b = 0; b < m; ++b) rt.W[a][b] = full[((a * b) % m) * M];
    rt.tk.reset(new u64[(m - 1) * M]);
    for (std::size_t k = 1; k < m; ++k)
        for (std::size_t j = 0; j < M; ++j) rt.tk[(k - 1) * M + j] = full[j * k];
    return rt;
}

// Diretta: passo radix-m (con twiddle w_C^(j1*k1)), poi m trasformate DIF di lunghezza M.
inline void row_forward(u64* x, const RowTables& rt, const KTable& kM) {
    const std::size_t m = rt.m, M = rt.M;
    if (m > 1) {
        const u64* tk = rt.tk.get();
        std::size_t j1 = 0;
#ifdef BIGMUL_AVX2
        v4 WB[5][5];
        for (std::size_t a = 0; a < m; ++a)
            for (std::size_t b = 0; b < m; ++b) WB[a][b] = vset1(rt.W[a][b]);
        for (; j1 + 4 <= M; j1 += 4) {
            v4 v[5];
            for (std::size_t j2 = 0; j2 < m; ++j2) v[j2] = vload(x + j1 + M * j2);
            v4 s0 = v[0];
            for (std::size_t j2 = 1; j2 < m; ++j2) s0 = vadd(s0, v[j2]);
            vstore(x + j1, s0);
            for (std::size_t k1 = 1; k1 < m; ++k1) {
                v4 s = v[0];
                for (std::size_t j2 = 1; j2 < m; ++j2) s = vadd(s, vmul(v[j2], WB[k1][j2]));
                vstore(x + j1 + M * k1, vmul(s, vload(tk + (k1 - 1) * M + j1)));
            }
        }
#endif
        for (; j1 < M; ++j1) {
            u64 v[5];
            for (std::size_t j2 = 0; j2 < m; ++j2) v[j2] = x[j1 + M * j2];
            u64 s0 = v[0];
            for (std::size_t j2 = 1; j2 < m; ++j2) s0 = add_mod(s0, v[j2]);
            x[j1] = s0;
            for (std::size_t k1 = 1; k1 < m; ++k1) {
                u64 s = v[0];
                for (std::size_t j2 = 1; j2 < m; ++j2) s = add_mod(s, mul_mod(v[j2], rt.W[k1][j2]));
                x[j1 + M * k1] = mul_mod(s, tk[(k1 - 1) * M + j1]);
            }
        }
    }
    for (std::size_t b = 0; b < m; ++b) dif_kernel(x + b * M, M, kM);
}
// Inversa esatta di row_forward (a meno del fattore C, recuperato alla fine).
inline void row_inverse(u64* x, const RowTables& rt, const KTable& ikM) {
    const std::size_t m = rt.m, M = rt.M;
    for (std::size_t b = 0; b < m; ++b) dit_kernel(x + b * M, M, ikM);
    if (m > 1) {
        const u64* tk = rt.tk.get();
        std::size_t j1 = 0;
#ifdef BIGMUL_AVX2
        v4 WB[5][5];
        for (std::size_t a = 0; a < m; ++a)
            for (std::size_t b = 0; b < m; ++b) WB[a][b] = vset1(rt.W[a][b]);
        for (; j1 + 4 <= M; j1 += 4) {
            v4 v[5];
            v[0] = vload(x + j1);
            for (std::size_t k1 = 1; k1 < m; ++k1)
                v[k1] = vmul(vload(x + j1 + M * k1), vload(tk + (k1 - 1) * M + j1));
            v4 s0 = v[0];
            for (std::size_t k1 = 1; k1 < m; ++k1) s0 = vadd(s0, v[k1]);
            vstore(x + j1, s0);
            for (std::size_t j2 = 1; j2 < m; ++j2) {
                v4 s = v[0];
                for (std::size_t k1 = 1; k1 < m; ++k1) s = vadd(s, vmul(v[k1], WB[j2][k1]));
                vstore(x + j1 + M * j2, s);
            }
        }
#endif
        for (; j1 < M; ++j1) {
            u64 v[5];
            v[0] = x[j1];
            for (std::size_t k1 = 1; k1 < m; ++k1) v[k1] = mul_mod(x[j1 + M * k1], tk[(k1 - 1) * M + j1]);
            u64 s0 = v[0];
            for (std::size_t k1 = 1; k1 < m; ++k1) s0 = add_mod(s0, v[k1]);
            x[j1] = s0;
            for (std::size_t j2 = 1; j2 < m; ++j2) {
                u64 s = v[0];
                for (std::size_t k1 = 1; k1 < m; ++k1) s = add_mod(s, mul_mod(v[k1], rt.W[j2][k1]));
                x[j1 + M * j2] = s;
            }
        }
    }
}

// ---------------- colonne (lunghezza R = 2^a), 8 alla volta ----------------
inline void columns_pass(u64* a, std::size_t R, std::size_t C, const KTable& k, bool forward) {
    #pragma omp parallel
    {
        std::unique_ptr<u64[]> buf(new u64[R * COLS]);
        u64* bp = buf.get();
        #pragma omp for schedule(static)
        for (long long cb = 0; cb < (long long)(C / COLS); ++cb) {
            const std::size_t c0 = (std::size_t)cb * COLS;
#ifdef BIGMUL_AVX2
            // copia di una linea di cache per riga, senza trasporre
            for (std::size_t r = 0; r < R; ++r) {
                const u64* src = a + r * C + c0;
                vstore(bp + r * 8, vload(src));
                vstore(bp + r * 8 + 4, vload(src + 4));
            }
            if (forward) dif_kernel_b8(bp, R, k);
            else dit_kernel_b8(bp, R, k);
            for (std::size_t r = 0; r < R; ++r) {
                u64* dst = a + r * C + c0;
                vstore(dst, vload(bp + r * 8));
                vstore(dst + 4, vload(bp + r * 8 + 4));
            }
#else
            for (std::size_t r = 0; r < R; ++r)
                for (std::size_t q = 0; q < COLS; ++q) bp[q * R + r] = a[r * C + c0 + q];
            for (std::size_t q = 0; q < COLS; ++q) {
                if (forward) dif_kernel(bp + q * R, R, k);
                else dit_kernel(bp + q * R, R, k);
            }
            for (std::size_t r = 0; r < R; ++r)
                for (std::size_t q = 0; q < COLS; ++q) a[r * C + c0 + q] = bp[q * R + r];
#endif
        }
    }
}

// ---------------- trasformate grandi: four-step ----------------
// n = R * C,  R = 2^a (colonne),  C = m * M (righe), M = 2^b.
struct Plan {
    std::size_t n, m, R, C, M;
    unsigned logR;
};
inline Plan make_plan(std::size_t n, std::size_t m) {
    const unsigned k = log2_exact(n / m);
    Plan p;
    p.n = n;
    p.m = m;
    p.M = std::size_t(1) << (k / 2);
    p.C = m * p.M;
    p.R = n / p.C;
    p.logR = k - k / 2;
    return p;
}

inline void ntt_forward(u64* a, std::size_t n, std::size_t m) {
    if (n <= SMALL) {   // qui m == 1
        const KTable k = make_ktable(n, root_of_order(n));
        dif_kernel(a, n, k);
        return;
    }
    const Plan p = make_plan(n, m);
    const u64 w = root_of_order(n);
    const KTable kR = make_ktable(p.R, root_of_order(p.R));
    const KTable kM = make_ktable(p.M, root_of_order(p.M));
    const RowTables rt = make_row_tables(m, p.M, root_of_order(p.C));

    double t = omp_get_wtime();
    columns_pass(a, p.R, p.C, kR, true);
    t_cols += omp_get_wtime() - t;

    t = omp_get_wtime();
    #pragma omp parallel for schedule(static)
    for (long long r = 0; r < (long long)p.R; ++r) {
        u64* row = a + (std::size_t)r * p.C;
        twiddle_row(row, p.C, pow_mod(w, bitrev((std::size_t)r, p.logR)));
        row_forward(row, rt, kM);
    }
    t_rows += omp_get_wtime() - t;
}

inline void ntt_inverse(u64* a, std::size_t n, std::size_t m) {
    if (n <= SMALL) {
        const KTable k = make_ktable(n, inv_mod(root_of_order(n)));
        dit_kernel(a, n, k);
        return;
    }
    const Plan p = make_plan(n, m);
    const u64 winv = inv_mod(root_of_order(n));
    const KTable ikR = make_ktable(p.R, inv_mod(root_of_order(p.R)));
    const KTable ikM = make_ktable(p.M, inv_mod(root_of_order(p.M)));
    const RowTables irt = make_row_tables(m, p.M, inv_mod(root_of_order(p.C)));

    double t = omp_get_wtime();
    #pragma omp parallel for schedule(static)
    for (long long r = 0; r < (long long)p.R; ++r) {
        u64* row = a + (std::size_t)r * p.C;
        row_inverse(row, irt, ikM);
        twiddle_row(row, p.C, pow_mod(winv, bitrev((std::size_t)r, p.logR)));
    }
    t_rows += omp_get_wtime() - t;

    t = omp_get_wtime();
    columns_pass(a, p.R, p.C, ikR, false);
    t_cols += omp_get_wtime() - t;
}

// Sceglie la lunghezza piu' conveniente tra 2^k, 3*2^k e 5*2^k (stima del costo).
inline void choose_size(std::size_t need, std::size_t& n_out, std::size_t& m_out) {
    double best = -1;
    for (std::size_t m : {std::size_t(1), std::size_t(3), std::size_t(5)}) {
        std::size_t k = 0;
        while ((m << k) < need) ++k;
        if (k > 32) continue;
        const std::size_t n = m << k;
        if (m > 1 && (n <= SMALL || k < MIXED_MIN_K)) continue;
        const double extra = m == 1 ? 0.0 : (m == 3 ? 2.0 : 4.0);
        const double cost = (double)n * (0.5 * (double)k + extra + 2.0);
        if (best < 0 || cost < best) { best = cost; n_out = n; m_out = m; }
    }
    if (best < 0) throw std::length_error("prodotto troppo grande per la NTT");
}

// ---------------- moltiplicazione ----------------
inline void school_mul(const u64* a, std::size_t na, const u64* b, std::size_t nb, u64* out) {
    std::fill(out, out + na + nb, 0);
    for (std::size_t i = 0; i < na; ++i) {
        u64 carry = 0;
        for (std::size_t j = 0; j < nb; ++j) {
            const u128 t = (u128)a[i] * b[j] + out[i + j] + carry;
            out[i + j] = (u64)t;
            carry = (u64)(t >> 64);
        }
        out[i + nb] = carry;
    }
}
// Spezza i limb da 64 bit in cifre da 16 bit (zero oltre la fine).
inline void split16(const u64* a, std::size_t na, u64* f, std::size_t n) {
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)n; ++i) {
        const std::size_t li = (std::size_t)i >> 2;
        f[i] = li < na ? (a[li] >> (16 * (i & 3))) & 0xFFFF : 0;
    }
}
// f[i] = f[i] * g[i] * ninv  (g puo' coincidere con f: quadrato).
inline void pointwise(u64* f, const u64* g, std::size_t n, u64 ninv) {
#ifdef BIGMUL_AVX2
    const long long n4 = (long long)(n / 4);
    const v4 vn = vset1(ninv);
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < n4; ++i) {
        const std::size_t o = 4 * (std::size_t)i;
        vstore(f + o, vmul(vmul(vload(f + o), vload(g + o)), vn));
    }
    for (std::size_t i = 4 * (std::size_t)n4; i < n; ++i) f[i] = mul_mod(mul_mod(f[i], g[i]), ninv);
#else
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)n; ++i) f[i] = mul_mod(mul_mod(f[i], g[i]), ninv);
#endif
}
// Riporti in parallelo: ogni thread propaga nel suo tratto, poi un passaggio
// sequenziale (brevissimo) passa i riporti da un tratto al successivo.
inline void carry_pack(u64* f, std::size_t nd, u64* out, std::size_t nout) {
    const std::size_t T = std::min<std::size_t>(nd, (std::size_t)omp_get_max_threads() * 4);
    std::unique_ptr<u64[]> cout(new u64[T]);

    #pragma omp parallel for schedule(static)
    for (long long k = 0; k < (long long)T; ++k) {
        const std::size_t s = nd * (std::size_t)k / T, e = nd * (std::size_t)(k + 1) / T;
        u64 carry = 0;
        for (std::size_t i = s; i < e; ++i) {
            const u64 c = f[i] + carry;   // f[i] < 2^63, carry < 2^48
            f[i] = c & 0xFFFF;
            carry = c >> 16;
        }
        cout[k] = carry;
    }
    u64 incoming = 0;
    for (std::size_t k = 0; k < T; ++k) {
        const std::size_t s = nd * k / T, e = nd * (k + 1) / T;
        for (std::size_t i = s; incoming != 0 && i < e; ++i) {
            const u64 c = f[i] + incoming;
            f[i] = c & 0xFFFF;
            incoming = c >> 16;
        }
        incoming += cout[k];
    }
    #pragma omp parallel for schedule(static)
    for (long long L = 0; L < (long long)nout; ++L) {
        const u64* d = f + 4 * (std::size_t)L;
        out[L] = d[0] | (d[1] << 16) | (d[2] << 32) | (d[3] << 48);
    }
}
// out (na+nb limb) = a * b.   a == b con na == nb -> quadrato (una trasformata in meno).
inline void mul(const u64* a, std::size_t na, const u64* b, std::size_t nb, u64* out) {
    if (na == 0 || nb == 0) { std::fill(out, out + na + nb, 0); return; }
    if (std::min(na, nb) < SCHOOL_LIMIT) { school_mul(a, na, b, nb, out); return; }

    const std::size_t da = 4 * na, db = 4 * nb;
    std::size_t n = 0, m = 1;
    choose_size(da + db - 1, n, m);

    const bool sq = (a == b && na == nb);
    std::unique_ptr<u64[]> fa(new u64[n + 1]);   // +1: spazio per l'ultima cifra del riporto
    std::unique_ptr<u64[]> fb(sq ? nullptr : new u64[n]);

    double t = omp_get_wtime();
    split16(a, na, fa.get(), n);
    if (!sq) split16(b, nb, fb.get(), n);
    stats.split += omp_get_wtime() - t;

    t = omp_get_wtime();
    ntt_forward(fa.get(), n, m);
    if (!sq) ntt_forward(fb.get(), n, m);
    stats.forward += omp_get_wtime() - t;

    t = omp_get_wtime();
    pointwise(fa.get(), sq ? fa.get() : fb.get(), n, inv_mod((u64)n));
    fb.reset();
    stats.pointwise += omp_get_wtime() - t;

    t = omp_get_wtime();
    ntt_inverse(fa.get(), n, m);
    stats.inverse += omp_get_wtime() - t;

    t = omp_get_wtime();
    fa[n] = 0;
    carry_pack(fa.get(), 4 * (na + nb), out, na + nb);
    stats.carry += omp_get_wtime() - t;
}

} // namespace bigmul