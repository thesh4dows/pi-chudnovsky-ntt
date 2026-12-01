// Moltiplicazione di interi enormi con NTT parallela (OpenMP) e vettorizzata (AVX2).
//
// Versione a TRE PRIMI da 31 bit (prima: un solo primo Goldilocks da 64 bit).
//  - AVX2 non ha la moltiplicazione 64x64, ma ha quella 32x32 -> 64 (vpmuludq):
//    con primi da 31 bit e riduzione di Montgomery si lavora su 8 elementi alla volta
//    con ~14 istruzioni, contro ~45 istruzioni per 4 elementi del vecchio Goldilocks.
//  - cifre da 32 bit (2 per limb, prima 4 da 16): i coefficienti della convoluzione
//    (< 2^91) si ricostruiscono con il teorema cinese del resto (Garner) dai tre residui.
//  - primi p = c * 2^25 + 1 con 3 | p-1:  lunghezze 2^k e 3*2^k fino a 3*2^25 cifre
//    (prodotti fino a ~50 milioni di limb); oltre si spezza (blocchi o Karatsuba).
//  - schema "four-step": colonne a lotti di 16 (una linea di cache), righe contigue;
//    gli ultimi 3 livelli di ogni riga si fanno su blocchi 8x8 trasposti (l'ordine
//    delle frequenze non conta: serve solo che diretta e inversa siano coerenti).
//  - tabelle dei twiddle in forma di Montgomery, con w*p^-1 precalcolato, in una cache.
#pragma once
#include <omp.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#define BIGMUL_AVX2 1
#endif

namespace bigmul {

using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i64 = std::int64_t;
using u128 = unsigned __int128;

// ---------------- parametri ----------------
constexpr u32 P0 = 2113929217u;   // 63 * 2^25 + 1
constexpr u32 P1 = 2013265921u;   // 15 * 2^27 + 1
constexpr u32 P2 = 1811939329u;   // 27 * 2^26 + 1
constexpr u32 PRIMES[3] = {P0, P1, P2};
constexpr unsigned MAX_LOG2 = 25;                       // 2^25 divide p-1 per tutti e tre
constexpr std::size_t MAX_DIGITS = std::size_t(3) << MAX_LOG2;   // lunghezza massima della NTT
#ifdef BIGMUL_TEST_MAX_PROD   // solo per i test dei prodotti spezzati
constexpr std::size_t MAX_PROD_LIMBS = BIGMUL_TEST_MAX_PROD;
#else
constexpr std::size_t MAX_PROD_LIMBS = MAX_DIGITS / 2;           // prodotto diretto piu' grande
#endif
constexpr std::size_t SMALL = std::size_t(1) << 14;     // fino a qui: trasformata diretta in cache
constexpr std::size_t COLS = 16;                        // colonne per lotto (una linea di cache)
constexpr std::size_t SCHOOL_LIMIT = 48;                // sotto: moltiplicazione scolastica
constexpr std::size_t MIXED_MIN_K = 14;                 // lunghezze 3*2^k solo per k >= questo
constexpr std::size_t MIN_LEN = 64;                     // lunghezza minima della NTT

inline const char* simd_name() {
#ifdef BIGMUL_AVX2
    return "AVX2 (3 primi da 31 bit)";
#else
    return "nessuna (scalare, 3 primi da 31 bit)";
#endif
}

// ---------------- statistiche (per capire dove va il tempo) ----------------
struct Stats {
    double split = 0, forward = 0, pointwise = 0, inverse = 0, carry = 0;
};
inline Stats stats;
inline double t_cols = 0, t_rows = 0;

// ---------------- aritmetica scalare modulo p (p < 2^31) ----------------
struct Field {
    u32 p, pinv, r1, r2;   // pinv = p^-1 mod 2^32;  r1 = 2^32 mod p;  r2 = 2^64 mod p
    u32 g;                 // generatore del gruppo moltiplicativo
};
inline u32 fadd(u32 a, u32 b, u32 p) { const u32 s = a + b; return s >= p ? s - p : s; }
inline u32 fsub(u32 a, u32 b, u32 p) { return a >= b ? a - b : a + p - b; }
// Riduzione di Montgomery: t < 2^32 * p  ->  t * 2^-32 mod p, in [0, p).
inline u32 mredc(u64 t, u32 p, u32 pinv) {
    const u32 q = (u32)t * pinv;
    const i64 r = (i64)(t >> 32) - (i64)(((u64)q * p) >> 32);
    return (u32)(r < 0 ? r + p : r);
}
inline u32 mmul(u32 a, u32 b, const Field& f) { return mredc((u64)a * b, f.p, f.pinv); }
inline u32 pow_mod(u64 b, u64 e, u32 p) {
    u64 r = 1;
    b %= p;
    while (e) {
        if (e & 1) r = r * b % p;
        b = b * b % p;
        e >>= 1;
    }
    return (u32)r;
}
inline u32 inv_mod(u32 x, u32 p) { return pow_mod(x, p - 2, p); }
inline u32 to_mont(u32 a, const Field& f) { return mmul(a, f.r2, f); }

inline Field make_field(u32 p) {
    Field f;
    f.p = p;
    u32 x = p;                                  // Newton per p^-1 mod 2^32
    for (int i = 0; i < 5; ++i) x *= 2 - p * x;
    f.pinv = x;
    f.r1 = (u32)((u64(1) << 32) % p);
    f.r2 = (u32)((u64)f.r1 * f.r1 % p);
    std::vector<u64> fac;                       // fattori primi di p-1
    u64 v = p - 1;
    for (u64 d = 2; d * d <= v; ++d)
        if (v % d == 0) { fac.push_back(d); while (v % d == 0) v /= d; }
    if (v > 1) fac.push_back(v);
    for (u32 g = 2;; ++g) {
        bool ok = true;
        for (u64 q : fac) if (pow_mod(g, (p - 1) / q, p) == 1) { ok = false; break; }
        if (ok) { f.g = g; break; }
    }
    return f;
}
inline const Field& field(int i) {
    static const Field F[3] = {make_field(P0), make_field(P1), make_field(P2)};
    return F[i];
}
inline u32 root_of_order(const Field& f, std::size_t L) { return pow_mod(f.g, (f.p - 1) / L, f.p); }

// ---------------- aritmetica vettoriale (8 elementi da 32 bit) ----------------
#ifdef BIGMUL_AVX2
using v8 = __m256i;
struct VF { v8 p, pinv; };
inline VF vfield(const Field& f) { return {_mm256_set1_epi32((int)f.p), _mm256_set1_epi32((int)f.pinv)}; }
inline v8 vload(const u32* x) { return _mm256_loadu_si256((const v8*)x); }
inline void vstore(u32* x, v8 v) { _mm256_storeu_si256((v8*)x, v); }
inline v8 vset(u32 x) { return _mm256_set1_epi32((int)x); }
inline v8 vadd(v8 a, v8 b, const VF& F) {
    const v8 s = _mm256_add_epi32(a, b);
    return _mm256_min_epu32(s, _mm256_sub_epi32(s, F.p));
}
inline v8 vsub(v8 a, v8 b, const VF& F) {
    const v8 d = _mm256_sub_epi32(a, b);
    return _mm256_min_epu32(d, _mm256_add_epi32(d, F.p));
}
// te/to: prodotti (64 bit) delle corsie pari/dispari; qe/qo: in basso q = lo(prodotto) * p^-1.
inline v8 vfinish(v8 te, v8 to, v8 qe, v8 qo, const VF& F) {
    const v8 re = _mm256_sub_epi64(te, _mm256_mul_epu32(qe, F.p));
    const v8 ro = _mm256_sub_epi64(to, _mm256_mul_epu32(qo, F.p));
    const v8 r = _mm256_blend_epi32(_mm256_srli_epi64(re, 32), ro, 0xAA);   // in (-p, p)
    return _mm256_min_epu32(r, _mm256_add_epi32(r, F.p));
}
inline v8 vmul(v8 a, v8 b, const VF& F) {              // a*b*2^-32, entrambi variabili
    const v8 ao = _mm256_srli_epi64(a, 32), bo = _mm256_srli_epi64(b, 32);
    const v8 te = _mm256_mul_epu32(a, b), to = _mm256_mul_epu32(ao, bo);
    return vfinish(te, to, _mm256_mul_epu32(te, F.pinv), _mm256_mul_epu32(to, F.pinv), F);
}
inline v8 vmulq(v8 a, v8 w, v8 wq, const VF& F) {      // w per corsia, wq = w * p^-1 precalcolato
    const v8 ao = _mm256_srli_epi64(a, 32);
    const v8 te = _mm256_mul_epu32(a, w), to = _mm256_mul_epu32(ao, _mm256_srli_epi64(w, 32));
    const v8 qe = _mm256_mul_epu32(a, wq), qo = _mm256_mul_epu32(ao, _mm256_srli_epi64(wq, 32));
    return vfinish(te, to, qe, qo, F);
}
inline v8 vmulc(v8 a, v8 w, v8 wq, const VF& F) {      // w, wq uguali in tutte le corsie
    const v8 ao = _mm256_srli_epi64(a, 32);
    return vfinish(_mm256_mul_epu32(a, w), _mm256_mul_epu32(ao, w),
                   _mm256_mul_epu32(a, wq), _mm256_mul_epu32(ao, wq), F);
}
inline void transpose8(v8* r) {
    const v8 t0 = _mm256_unpacklo_epi32(r[0], r[1]), t1 = _mm256_unpackhi_epi32(r[0], r[1]);
    const v8 t2 = _mm256_unpacklo_epi32(r[2], r[3]), t3 = _mm256_unpackhi_epi32(r[2], r[3]);
    const v8 t4 = _mm256_unpacklo_epi32(r[4], r[5]), t5 = _mm256_unpackhi_epi32(r[4], r[5]);
    const v8 t6 = _mm256_unpacklo_epi32(r[6], r[7]), t7 = _mm256_unpackhi_epi32(r[6], r[7]);
    const v8 s0 = _mm256_unpacklo_epi64(t0, t2), s1 = _mm256_unpackhi_epi64(t0, t2);
    const v8 s2 = _mm256_unpacklo_epi64(t1, t3), s3 = _mm256_unpackhi_epi64(t1, t3);
    const v8 s4 = _mm256_unpacklo_epi64(t4, t6), s5 = _mm256_unpackhi_epi64(t4, t6);
    const v8 s6 = _mm256_unpacklo_epi64(t5, t7), s7 = _mm256_unpackhi_epi64(t5, t7);
    r[0] = _mm256_permute2x128_si256(s0, s4, 0x20);
    r[1] = _mm256_permute2x128_si256(s1, s5, 0x20);
    r[2] = _mm256_permute2x128_si256(s2, s6, 0x20);
    r[3] = _mm256_permute2x128_si256(s3, s7, 0x20);
    r[4] = _mm256_permute2x128_si256(s0, s4, 0x31);
    r[5] = _mm256_permute2x128_si256(s1, s5, 0x31);
    r[6] = _mm256_permute2x128_si256(s2, s6, 0x31);
    r[7] = _mm256_permute2x128_si256(s3, s7, 0x31);
}
#else
// Emulazione scalare con la stessa interfaccia: stesso algoritmo, senza SIMD.
struct v8 { u32 x[8]; };
struct VF { u32 p, pinv; };
inline VF vfield(const Field& f) { return {f.p, f.pinv}; }
inline v8 vload(const u32* x) { v8 r; std::memcpy(r.x, x, 32); return r; }
inline void vstore(u32* x, v8 v) { std::memcpy(x, v.x, 32); }
inline v8 vset(u32 x) { v8 r; for (auto& e : r.x) e = x; return r; }
inline v8 vadd(v8 a, v8 b, const VF& F) { for (int i = 0; i < 8; ++i) a.x[i] = fadd(a.x[i], b.x[i], F.p); return a; }
inline v8 vsub(v8 a, v8 b, const VF& F) { for (int i = 0; i < 8; ++i) a.x[i] = fsub(a.x[i], b.x[i], F.p); return a; }
inline v8 vmul(v8 a, v8 b, const VF& F) {
    for (int i = 0; i < 8; ++i) a.x[i] = mredc((u64)a.x[i] * b.x[i], F.p, F.pinv);
    return a;
}
inline v8 vmulq(v8 a, v8 w, v8, const VF& F) { return vmul(a, w, F); }
inline v8 vmulc(v8 a, v8 w, v8, const VF& F) { return vmul(a, w, F); }
inline void transpose8(v8* r) {
    for (int i = 0; i < 8; ++i)
        for (int j = i + 1; j < 8; ++j) std::swap(r[i].x[j], r[j].x[i]);
}
#endif

// ---------------- tabelle dei twiddle (forma di Montgomery, con w * p^-1) ----------------
struct Tw {
    std::vector<u32> w, q;
    void push(u32 wm, const Field& f) { w.push_back(wm); q.push_back(wm * f.pinv); }
};
// Potenze full[j] = r^j (Montgomery) per j < L.
inline std::vector<u32> full_table(std::size_t L, u32 root, const Field& f) {
    std::vector<u32> t(std::max<std::size_t>(L, 1));
    const u32 rm = to_mont(root, f);
    t[0] = f.r1;   // 1 in forma di Montgomery
    for (std::size_t j = 1; j < L; ++j) t[j] = mmul(t[j - 1], rm, f);
    return t;
}

// Righe (dati contigui, L >= 64, potenza di 2):
//   [passo radix-2 iniziale se serve] + passi radix-4 (q >= 8) + 3 livelli finali su blocchi 8x8 trasposti.
struct RowK {
    std::size_t L = 0;
    bool head2 = false;
    Tw h2;                          // r^j, j < L/2
    std::vector<std::size_t> qs;    // q dei passi radix-4 (decrescenti, l'ultimo = 8)
    std::vector<Tw> st;             // per passo: [r1^j | r1^2j | r1^3j], r1 di ordine 4q
    u32 J = 0, Jq = 0;              // radice quarta dell'unita'
    u32 t8[4] = {}, t8q[4] = {};    // radici ottave ^k
};
inline std::shared_ptr<RowK> make_rowk(const Field& f, std::size_t L, u32 root) {
    auto k = std::make_shared<RowK>();
    k->L = L;
    const auto full = full_table(L, root, f);
    unsigned lg = 0;
    while ((std::size_t(1) << lg) < L) ++lg;
    k->head2 = ((lg - 3) & 1) != 0;
    if (k->head2)
        for (std::size_t j = 0; j < L / 2; ++j) k->h2.push(full[j], f);
    const std::size_t B0 = k->head2 ? L / 2 : L;
    for (std::size_t q = B0 / 4; q >= 8; q /= 4) {
        const std::size_t s = L / (4 * q);
        Tw t;
        for (std::size_t j = 0; j < q; ++j) t.push(full[j * s], f);
        for (std::size_t j = 0; j < q; ++j) t.push(full[2 * j * s], f);
        for (std::size_t j = 0; j < q; ++j) t.push(full[3 * j * s], f);
        k->qs.push_back(q);
        k->st.push_back(std::move(t));
    }
    k->J = full[L / 4];
    k->Jq = k->J * f.pinv;
    for (int j = 0; j < 4; ++j) { k->t8[j] = full[j * (L / 8)]; k->t8q[j] = k->t8[j] * f.pinv; }
    return k;
}
// Colonne (a lotti): passi radix-4 da q = L/4 fino a q = 1, poi radix-2 senza twiddle se log2(L) e' dispari.
struct ColK {
    std::size_t L = 0;
    std::vector<std::size_t> qs;
    std::vector<Tw> st;
    u32 J = 0, Jq = 0;
};
inline std::shared_ptr<ColK> make_colk(const Field& f, std::size_t L, u32 root) {
    auto k = std::make_shared<ColK>();
    k->L = L;
    const auto full = full_table(L, root, f);
    for (std::size_t q = L / 4; q >= 1; q /= 4) {
        const std::size_t s = L / (4 * q);
        Tw t;
        for (std::size_t j = 0; j < q; ++j) t.push(full[j * s], f);
        for (std::size_t j = 0; j < q; ++j) t.push(full[2 * j * s], f);
        for (std::size_t j = 0; j < q; ++j) t.push(full[3 * j * s], f);
        k->qs.push_back(q);
        k->st.push_back(std::move(t));
    }
    k->J = L >= 4 ? full[L / 4] : f.r1;
    k->Jq = k->J * f.pinv;
    return k;
}
// Passo radix-m delle righe (C = m*M):  W[a][b] = w_m^(ab),  tk[(k-1)M + j] = w_C^(jk).
struct RadK {
    std::size_t m = 1, M = 0;
    u32 W[3][3] = {}, Wq[3][3] = {};
    Tw tk;
};
inline std::shared_ptr<RadK> make_radk(const Field& f, std::size_t m, std::size_t M, u32 rootC) {
    auto k = std::make_shared<RadK>();
    k->m = m;
    k->M = M;
    if (m == 1) return k;
    const std::size_t C = m * M;
    const auto full = full_table(C, rootC, f);
    for (std::size_t a = 0; a < m; ++a)
        for (std::size_t b = 0; b < m; ++b) {
            k->W[a][b] = full[((a * b) % m) * M];
            k->Wq[a][b] = k->W[a][b] * f.pinv;
        }
    for (std::size_t kk = 1; kk < m; ++kk)
        for (std::size_t j = 0; j < M; ++j) k->tk.push(full[j * kk], f);
    return k;
}
// Cache delle tabelle (protetta da mutex: bigmul puo' essere chiamata da piu' thread).
template <class T>
inline std::shared_ptr<const T> cached(int kind, int prime, std::size_t a, std::size_t b, bool inv,
                                       std::shared_ptr<T> (*build)(int, std::size_t, std::size_t, bool)) {
    static std::mutex mtx;
    static std::map<std::tuple<int, int, std::size_t, std::size_t, bool>, std::shared_ptr<const T>> cache;
    const auto key = std::make_tuple(kind, prime, a, b, inv);
    std::lock_guard<std::mutex> lock(mtx);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    auto v = std::shared_ptr<const T>(build(prime, a, b, inv));
    cache.emplace(key, v);
    return v;
}
inline u32 root_dir(const Field& f, std::size_t L, bool inv) {
    const u32 r = root_of_order(f, L);
    return inv ? inv_mod(r, f.p) : r;
}
inline std::shared_ptr<const RowK> rowk(int i, std::size_t L, bool inv) {
    return cached<RowK>(0, i, L, 0, inv, [](int pi, std::size_t a, std::size_t, bool iv) {
        return make_rowk(field(pi), a, root_dir(field(pi), a, iv));
    });
}
inline std::shared_ptr<const ColK> colk(int i, std::size_t L, bool inv) {
    return cached<ColK>(1, i, L, 0, inv, [](int pi, std::size_t a, std::size_t, bool iv) {
        return make_colk(field(pi), a, root_dir(field(pi), a, iv));
    });
}
inline std::shared_ptr<const RadK> radk(int i, std::size_t m, std::size_t M, bool inv) {
    return cached<RadK>(2, i, m, M, inv, [](int pi, std::size_t a, std::size_t b, bool iv) {
        return make_radk(field(pi), a, b, root_dir(field(pi), a * b, iv));
    });
}

// ---------------- farfalle ----------------
// DIF radix-4 su 4 vettori (twiddle per corsia, con q precalcolati).
#define BIGMUL_DIF4(a0, a1, a2, a3, W1, W1q, W2, W2q, W3, W3q, Jv, Jqv, F, MUL)   \
    {                                                                            \
        const v8 t0 = vadd(a0, a2, F), t2 = vsub(a0, a2, F);                      \
        const v8 t1 = vadd(a1, a3, F), t3 = vmulc(vsub(a1, a3, F), Jv, Jqv, F);   \
        a0 = vadd(t0, t1, F);                                                     \
        a1 = MUL(vsub(t0, t1, F), W2, W2q, F);                                    \
        a2 = MUL(vadd(t2, t3, F), W1, W1q, F);                                    \
        a3 = MUL(vsub(t2, t3, F), W3, W3q, F);                                    \
    }
#define BIGMUL_DIT4(a0, a1, a2, a3, W1, W1q, W2, W2q, W3, W3q, Jv, Jqv, F, MUL)   \
    {                                                                            \
        const v8 y1 = MUL(a1, W2, W2q, F);                                        \
        const v8 y2 = MUL(a2, W1, W1q, F);                                        \
        const v8 y3 = MUL(a3, W3, W3q, F);                                        \
        const v8 u0 = vadd(a0, y1, F), u1 = vsub(a0, y1, F);                      \
        const v8 u2 = vadd(y2, y3, F), u3 = vmulc(vsub(y2, y3, F), Jv, Jqv, F);   \
        a0 = vadd(u0, u2, F);                                                     \
        a2 = vsub(u0, u2, F);                                                     \
        a1 = vadd(u1, u3, F);                                                     \
        a3 = vsub(u1, u3, F);                                                     \
    }

// ---------------- trasformate delle righe (contigue, L >= 64) ----------------
inline void row_dif(u32* x, const RowK& k, const VF& F) {
    const std::size_t L = k.L;
    if (k.head2) {
        const std::size_t h = L / 2;
        for (std::size_t j = 0; j < h; j += 8) {
            const v8 a = vload(x + j), b = vload(x + j + h);
            vstore(x + j, vadd(a, b, F));
            vstore(x + j + h, vmulq(vsub(a, b, F), vload(&k.h2.w[j]), vload(&k.h2.q[j]), F));
        }
    }
    const v8 Jv = vset(k.J), Jqv = vset(k.Jq);
    for (std::size_t s = 0; s < k.qs.size(); ++s) {
        const std::size_t q = k.qs[s];
        const u32* w = k.st[s].w.data();
        const u32* wq = k.st[s].q.data();
        for (std::size_t b = 0; b < L; b += 4 * q) {
            u32* x0 = x + b;
            for (std::size_t j = 0; j < q; j += 8) {
                v8 a0 = vload(x0 + j), a1 = vload(x0 + q + j), a2 = vload(x0 + 2 * q + j), a3 = vload(x0 + 3 * q + j);
                BIGMUL_DIF4(a0, a1, a2, a3, vload(w + j), vload(wq + j), vload(w + q + j), vload(wq + q + j),
                            vload(w + 2 * q + j), vload(wq + 2 * q + j), Jv, Jqv, F, vmulq)
                vstore(x0 + j, a0);
                vstore(x0 + q + j, a1);
                vstore(x0 + 2 * q + j, a2);
                vstore(x0 + 3 * q + j, a3);
            }
        }
    }
    // ultimi 3 livelli: 8 blocchi da 8 alla volta, trasposti (l'uscita resta trasposta)
    const v8 W1 = vset(k.t8[1]), W1q = vset(k.t8q[1]), W2 = vset(k.t8[2]), W2q = vset(k.t8q[2]);
    const v8 W3 = vset(k.t8[3]), W3q = vset(k.t8q[3]);
    for (std::size_t g = 0; g < L; g += 64) {
        v8 V[8];
        for (int i = 0; i < 8; ++i) V[i] = vload(x + g + 8 * i);
        transpose8(V);
        // livello h = 4
        {
            v8 u, d;
            u = vadd(V[0], V[4], F); d = vsub(V[0], V[4], F); V[0] = u; V[4] = d;
            u = vadd(V[1], V[5], F); d = vsub(V[1], V[5], F); V[1] = u; V[5] = vmulc(d, W1, W1q, F);
            u = vadd(V[2], V[6], F); d = vsub(V[2], V[6], F); V[2] = u; V[6] = vmulc(d, W2, W2q, F);
            u = vadd(V[3], V[7], F); d = vsub(V[3], V[7], F); V[3] = u; V[7] = vmulc(d, W3, W3q, F);
        }
        // livello h = 2 (twiddle 1 e J = W2)
        for (int b = 0; b < 8; b += 4) {
            v8 u, d;
            u = vadd(V[b], V[b + 2], F); d = vsub(V[b], V[b + 2], F); V[b] = u; V[b + 2] = d;
            u = vadd(V[b + 1], V[b + 3], F); d = vsub(V[b + 1], V[b + 3], F); V[b + 1] = u; V[b + 3] = vmulc(d, W2, W2q, F);
        }
        // livello h = 1
        for (int b = 0; b < 8; b += 2) {
            const v8 u = vadd(V[b], V[b + 1], F), d = vsub(V[b], V[b + 1], F);
            V[b] = u;
            V[b + 1] = d;
        }
        for (int i = 0; i < 8; ++i) vstore(x + g + 8 * i, V[i]);
    }
}
// Inversa esatta di row_dif (tabelle costruite con la radice inversa), senza il fattore 1/L.
inline void row_dit(u32* x, const RowK& k, const VF& F) {
    const std::size_t L = k.L;
    const v8 W1 = vset(k.t8[1]), W1q = vset(k.t8q[1]), W2 = vset(k.t8[2]), W2q = vset(k.t8q[2]);
    const v8 W3 = vset(k.t8[3]), W3q = vset(k.t8q[3]);
    for (std::size_t g = 0; g < L; g += 64) {
        v8 V[8];
        for (int i = 0; i < 8; ++i) V[i] = vload(x + g + 8 * i);
        for (int b = 0; b < 8; b += 2) {
            const v8 u = vadd(V[b], V[b + 1], F), d = vsub(V[b], V[b + 1], F);
            V[b] = u;
            V[b + 1] = d;
        }
        for (int b = 0; b < 8; b += 4) {
            v8 y;
            y = V[b + 2]; V[b + 2] = vsub(V[b], y, F); V[b] = vadd(V[b], y, F);
            y = vmulc(V[b + 3], W2, W2q, F); V[b + 3] = vsub(V[b + 1], y, F); V[b + 1] = vadd(V[b + 1], y, F);
        }
        {
            v8 y;
            y = V[4]; V[4] = vsub(V[0], y, F); V[0] = vadd(V[0], y, F);
            y = vmulc(V[5], W1, W1q, F); V[5] = vsub(V[1], y, F); V[1] = vadd(V[1], y, F);
            y = vmulc(V[6], W2, W2q, F); V[6] = vsub(V[2], y, F); V[2] = vadd(V[2], y, F);
            y = vmulc(V[7], W3, W3q, F); V[7] = vsub(V[3], y, F); V[3] = vadd(V[3], y, F);
        }
        transpose8(V);
        for (int i = 0; i < 8; ++i) vstore(x + g + 8 * i, V[i]);
    }
    const v8 Jv = vset(k.J), Jqv = vset(k.Jq);
    for (std::size_t s = k.qs.size(); s-- > 0;) {
        const std::size_t q = k.qs[s];
        const u32* w = k.st[s].w.data();
        const u32* wq = k.st[s].q.data();
        for (std::size_t b = 0; b < L; b += 4 * q) {
            u32* x0 = x + b;
            for (std::size_t j = 0; j < q; j += 8) {
                v8 a0 = vload(x0 + j), a1 = vload(x0 + q + j), a2 = vload(x0 + 2 * q + j), a3 = vload(x0 + 3 * q + j);
                BIGMUL_DIT4(a0, a1, a2, a3, vload(w + j), vload(wq + j), vload(w + q + j), vload(wq + q + j),
                            vload(w + 2 * q + j), vload(wq + 2 * q + j), Jv, Jqv, F, vmulq)
                vstore(x0 + j, a0);
                vstore(x0 + q + j, a1);
                vstore(x0 + 2 * q + j, a2);
                vstore(x0 + 3 * q + j, a3);
            }
        }
    }
    if (k.head2) {
        const std::size_t h = L / 2;
        for (std::size_t j = 0; j < h; j += 8) {
            const v8 a = vload(x + j);
            const v8 y = vmulq(vload(x + j + h), vload(&k.h2.w[j]), vload(&k.h2.q[j]), F);
            vstore(x + j, vadd(a, y, F));
            vstore(x + j + h, vsub(a, y, F));
        }
    }
}

// ---------------- colonne: 16 alla volta (buf[r*16 + c], 2 vettori per riga) ----------------
inline void col_dif16(u32* buf, const ColK& k, const VF& F) {
    const std::size_t L = k.L;
    const v8 Jv = vset(k.J), Jqv = vset(k.Jq);
    for (std::size_t s = 0; s < k.qs.size(); ++s) {
        const std::size_t h = k.qs[s];
        const u32* w = k.st[s].w.data();
        const u32* wq = k.st[s].q.data();
        for (std::size_t b = 0; b < L; b += 4 * h) {
            for (std::size_t j = 0; j < h; ++j) {
                u32* p0 = buf + (b + j) * COLS;
                u32* p1 = p0 + h * COLS;
                u32* p2 = p1 + h * COLS;
                u32* p3 = p2 + h * COLS;
                const v8 W1 = vset(w[j]), W1q = vset(wq[j]), W2 = vset(w[h + j]), W2q = vset(wq[h + j]);
                const v8 W3 = vset(w[2 * h + j]), W3q = vset(wq[2 * h + j]);
                for (std::size_t o = 0; o < COLS; o += 8) {
                    v8 a0 = vload(p0 + o), a1 = vload(p1 + o), a2 = vload(p2 + o), a3 = vload(p3 + o);
                    BIGMUL_DIF4(a0, a1, a2, a3, W1, W1q, W2, W2q, W3, W3q, Jv, Jqv, F, vmulc)
                    vstore(p0 + o, a0);
                    vstore(p1 + o, a1);
                    vstore(p2 + o, a2);
                    vstore(p3 + o, a3);
                }
            }
        }
    }
    if (((std::size_t)1 << (2 * k.qs.size())) < L) {   // log2(L) dispari: resta un passo radix-2
        for (std::size_t r = 0; r < L; r += 2) {
            u32* p0 = buf + r * COLS;
            u32* p1 = p0 + COLS;
            for (std::size_t o = 0; o < COLS; o += 8) {
                const v8 u = vload(p0 + o), v = vload(p1 + o);
                vstore(p0 + o, vadd(u, v, F));
                vstore(p1 + o, vsub(u, v, F));
            }
        }
    }
}
inline void col_dit16(u32* buf, const ColK& k, const VF& F) {
    const std::size_t L = k.L;
    if (((std::size_t)1 << (2 * k.qs.size())) < L) {
        for (std::size_t r = 0; r < L; r += 2) {
            u32* p0 = buf + r * COLS;
            u32* p1 = p0 + COLS;
            for (std::size_t o = 0; o < COLS; o += 8) {
                const v8 u = vload(p0 + o), v = vload(p1 + o);
                vstore(p0 + o, vadd(u, v, F));
                vstore(p1 + o, vsub(u, v, F));
            }
        }
    }
    const v8 Jv = vset(k.J), Jqv = vset(k.Jq);
    for (std::size_t s = k.qs.size(); s-- > 0;) {
        const std::size_t h = k.qs[s];
        const u32* w = k.st[s].w.data();
        const u32* wq = k.st[s].q.data();
        for (std::size_t b = 0; b < L; b += 4 * h) {
            for (std::size_t j = 0; j < h; ++j) {
                u32* p0 = buf + (b + j) * COLS;
                u32* p1 = p0 + h * COLS;
                u32* p2 = p1 + h * COLS;
                u32* p3 = p2 + h * COLS;
                const v8 W1 = vset(w[j]), W1q = vset(wq[j]), W2 = vset(w[h + j]), W2q = vset(wq[h + j]);
                const v8 W3 = vset(w[2 * h + j]), W3q = vset(wq[2 * h + j]);
                for (std::size_t o = 0; o < COLS; o += 8) {
                    v8 a0 = vload(p0 + o), a1 = vload(p1 + o), a2 = vload(p2 + o), a3 = vload(p3 + o);
                    BIGMUL_DIT4(a0, a1, a2, a3, W1, W1q, W2, W2q, W3, W3q, Jv, Jqv, F, vmulc)
                    vstore(p0 + o, a0);
                    vstore(p1 + o, a1);
                    vstore(p2 + o, a2);
                    vstore(p3 + o, a3);
                }
            }
        }
    }
}

// Moltiplica row[c] per step^c (twiddle del four-step), 8 alla volta.  C multiplo di 8.
inline void twiddle_row(u32* row, std::size_t C, u32 step, const Field& f, const VF& F) {
    const u32 sm = to_mont(step, f);
    u32 t0[8];
    t0[0] = f.r1;
    for (int i = 1; i < 8; ++i) t0[i] = mmul(t0[i - 1], sm, f);
    const u32 s8 = mmul(t0[7], sm, f);
    v8 t = vload(t0);
    const v8 S8 = vset(s8), S8q = vset(s8 * f.pinv);
    for (std::size_t c = 0; c < C; c += 8) {
        vstore(row + c, vmul(vload(row + c), t, F));
        t = vmulc(t, S8, S8q, F);
    }
}

// Riga di lunghezza C = m*M: passo radix-m, poi m trasformate di lunghezza M.
inline void row_forward(u32* x, const RadK& rk, const RowK& kM, const VF& F) {
    const std::size_t m = rk.m, M = rk.M;
    if (m > 1) {
        v8 WB[3][3], WQ[3][3];
        for (std::size_t a = 0; a < m; ++a)
            for (std::size_t b = 0; b < m; ++b) { WB[a][b] = vset(rk.W[a][b]); WQ[a][b] = vset(rk.Wq[a][b]); }
        const u32* tk = rk.tk.w.data();
        const u32* tq = rk.tk.q.data();
        for (std::size_t j1 = 0; j1 < M; j1 += 8) {
            v8 v[3];
            for (std::size_t j2 = 0; j2 < m; ++j2) v[j2] = vload(x + j1 + M * j2);
            v8 s0 = v[0];
            for (std::size_t j2 = 1; j2 < m; ++j2) s0 = vadd(s0, v[j2], F);
            vstore(x + j1, s0);
            for (std::size_t k1 = 1; k1 < m; ++k1) {
                v8 s = v[0];
                for (std::size_t j2 = 1; j2 < m; ++j2) s = vadd(s, vmulc(v[j2], WB[k1][j2], WQ[k1][j2], F), F);
                vstore(x + j1 + M * k1, vmulq(s, vload(tk + (k1 - 1) * M + j1), vload(tq + (k1 - 1) * M + j1), F));
            }
        }
    }
    for (std::size_t b = 0; b < m; ++b) row_dif(x + b * M, kM, F);
}
inline void row_inverse(u32* x, const RadK& rk, const RowK& kM, const VF& F) {
    const std::size_t m = rk.m, M = rk.M;
    for (std::size_t b = 0; b < m; ++b) row_dit(x + b * M, kM, F);
    if (m > 1) {
        v8 WB[3][3], WQ[3][3];
        for (std::size_t a = 0; a < m; ++a)
            for (std::size_t b = 0; b < m; ++b) { WB[a][b] = vset(rk.W[a][b]); WQ[a][b] = vset(rk.Wq[a][b]); }
        const u32* tk = rk.tk.w.data();
        const u32* tq = rk.tk.q.data();
        for (std::size_t j1 = 0; j1 < M; j1 += 8) {
            v8 v[3];
            v[0] = vload(x + j1);
            for (std::size_t k1 = 1; k1 < m; ++k1)
                v[k1] = vmulq(vload(x + j1 + M * k1), vload(tk + (k1 - 1) * M + j1), vload(tq + (k1 - 1) * M + j1), F);
            v8 s0 = v[0];
            for (std::size_t k1 = 1; k1 < m; ++k1) s0 = vadd(s0, v[k1], F);
            vstore(x + j1, s0);
            for (std::size_t j2 = 1; j2 < m; ++j2) {
                v8 s = v[0];
                for (std::size_t k1 = 1; k1 < m; ++k1) s = vadd(s, vmulc(v[k1], WB[j2][k1], WQ[j2][k1], F), F);
                vstore(x + j1 + M * j2, s);
            }
        }
    }
}

// Colonne (lunghezza R) di una matrice R x C, 16 alla volta.
inline void columns_pass(u32* a, std::size_t R, std::size_t C, const ColK& k, const VF& F, bool forward) {
    #pragma omp parallel
    {
        std::unique_ptr<u32[]> buf(new u32[R * COLS]);
        u32* bp = buf.get();
        #pragma omp for schedule(static)
        for (long long cb = 0; cb < (long long)(C / COLS); ++cb) {
            const std::size_t c0 = (std::size_t)cb * COLS;
            for (std::size_t r = 0; r < R; ++r) {
                const u32* src = a + r * C + c0;
                vstore(bp + r * COLS, vload(src));
                vstore(bp + r * COLS + 8, vload(src + 8));
            }
            if (forward) col_dif16(bp, k, F);
            else col_dit16(bp, k, F);
            for (std::size_t r = 0; r < R; ++r) {
                u32* dst = a + r * C + c0;
                vstore(dst, vload(bp + r * COLS));
                vstore(dst + 8, vload(bp + r * COLS + 8));
            }
        }
    }
}

// Riduce cifre da 32 bit modulo p (2^32 < 3p): due sottrazioni condizionate.
inline v8 vreduce_digits(v8 v, const VF& F) {
#ifdef BIGMUL_AVX2
    v = _mm256_min_epu32(v, _mm256_sub_epi32(v, F.p));
    return _mm256_min_epu32(v, _mm256_sub_epi32(v, F.p));
#else
    for (auto& e : v.x) { e = e >= F.p ? e - F.p : e; e = e >= F.p ? e - F.p : e; }
    return v;
#endif
}
// Passo diretto sulle colonne leggendo le cifre direttamente dai limb di a (niente passata di "split").
// L'elemento (r, c) della matrice e' la cifra r*C + c di a (zero oltre la fine).
inline void columns_from(const u64* a, std::size_t na, u32* out, std::size_t R, std::size_t C,
                         const ColK& k, const VF& F) {
    const std::size_t nd = 2 * na;
    const u32* src = reinterpret_cast<const u32*>(a);   // little endian: la cifra i e' src[i]
    #pragma omp parallel
    {
        std::unique_ptr<u32[]> buf(new u32[R * COLS]);
        u32* bp = buf.get();
        #pragma omp for schedule(static)
        for (long long cb = 0; cb < (long long)(C / COLS); ++cb) {
            const std::size_t c0 = (std::size_t)cb * COLS;
            std::size_t r = 0;
            for (; r < R; ++r) {
                const std::size_t i0 = r * C + c0;
                if (i0 + COLS > nd) break;
                vstore(bp + r * COLS, vreduce_digits(vload(src + i0), F));
                vstore(bp + r * COLS + 8, vreduce_digits(vload(src + i0 + 8), F));
            }
            for (; r < R; ++r) {
                const std::size_t i0 = r * C + c0;
                u32 t[COLS];
                for (std::size_t q = 0; q < COLS; ++q) {
                    const std::size_t i = i0 + q;
                    t[q] = i < nd ? (u32)(a[i >> 1] >> (32 * (i & 1))) : 0;
                }
                vstore(bp + r * COLS, vreduce_digits(vload(t), F));
                vstore(bp + r * COLS + 8, vreduce_digits(vload(t + 8), F));
            }
            col_dif16(bp, k, F);
            for (std::size_t rr = 0; rr < R; ++rr) {
                u32* dst = out + rr * C + c0;
                vstore(dst, vload(bp + rr * COLS));
                vstore(dst + 8, vload(bp + rr * COLS + 8));
            }
        }
    }
}

// ---------------- trasformate complete ----------------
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

inline void ntt_forward(int pi, u32* a, std::size_t n, std::size_t m) {
    const Field& f = field(pi);
    const VF F = vfield(f);
    if (n <= SMALL) {   // qui m == 1
        row_dif(a, *rowk(pi, n, false), F);
        return;
    }
    const Plan p = make_plan(n, m);
    const u32 w = root_of_order(f, n);
    const auto kR = colk(pi, p.R, false);
    const auto kM = rowk(pi, p.M, false);
    const auto rk = radk(pi, m, p.M, false);

    double t = omp_get_wtime();
    columns_pass(a, p.R, p.C, *kR, F, true);
    t_cols += omp_get_wtime() - t;

    t = omp_get_wtime();
    #pragma omp parallel for schedule(static)
    for (long long r = 0; r < (long long)p.R; ++r) {
        u32* row = a + (std::size_t)r * p.C;
        twiddle_row(row, p.C, pow_mod(w, bitrev((std::size_t)r, p.logR), f.p), f, F);
        row_forward(row, *rk, *kM, F);
    }
    t_rows += omp_get_wtime() - t;
}

inline void ntt_inverse(int pi, u32* a, std::size_t n, std::size_t m) {
    const Field& f = field(pi);
    const VF F = vfield(f);
    if (n <= SMALL) {
        row_dit(a, *rowk(pi, n, true), F);
        return;
    }
    const Plan p = make_plan(n, m);
    const u32 winv = inv_mod(root_of_order(f, n), f.p);
    const auto ikR = colk(pi, p.R, true);
    const auto ikM = rowk(pi, p.M, true);
    const auto irk = radk(pi, m, p.M, true);

    double t = omp_get_wtime();
    #pragma omp parallel for schedule(static)
    for (long long r = 0; r < (long long)p.R; ++r) {
        u32* row = a + (std::size_t)r * p.C;
        row_inverse(row, *irk, *ikM, F);
        twiddle_row(row, p.C, pow_mod(winv, bitrev((std::size_t)r, p.logR), f.p), f, F);
    }
    t_rows += omp_get_wtime() - t;

    t = omp_get_wtime();
    columns_pass(a, p.R, p.C, *ikR, F, false);
    t_cols += omp_get_wtime() - t;
}

// Sceglie la lunghezza piu' conveniente tra 2^k e 3*2^k (>= need). false se troppo grande.
inline bool choose_size(std::size_t need, std::size_t& n_out, std::size_t& m_out) {
    need = std::max(need, MIN_LEN);
    double best = -1;
    for (std::size_t m : {std::size_t(1), std::size_t(3)}) {
        std::size_t k = 0;
        while ((m << k) < need) ++k;
        if (k > MAX_LOG2) continue;
        const std::size_t n = m << k;
        if (m > 1 && (n <= SMALL || k < MIXED_MIN_K)) continue;
        const double extra = m == 1 ? 0.0 : 1.5;
        const double cost = (double)n * (0.5 * (double)k + extra + 2.0);
        if (best < 0 || cost < best) { best = cost; n_out = n; m_out = m; }
    }
    return best >= 0;
}

// ---------------- cifre, prodotto punto per punto, CRT ----------------
// Cifre da 32 bit di a, ridotte modulo p (zero oltre la fine).
inline void split32(const u64* a, std::size_t na, u32* f, std::size_t n, u32 p) {
    const std::size_t nd = std::min(2 * na, n);
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)nd; ++i) {
        u32 d = (u32)(a[(std::size_t)i >> 1] >> (32 * (i & 1)));
        d = d >= p ? d - p : d;
        d = d >= p ? d - p : d;   // 2^32 < 3p
        f[i] = d;
    }
    if (nd < n) std::memset(f + nd, 0, (n - nd) * sizeof(u32));
}
// f[i] = f[i] * g[i] / n  (g puo' coincidere con f).
inline void pointwise(int pi, u32* f, const u32* g, std::size_t n) {
    const Field& fl = field(pi);
    const VF F = vfield(fl);
    // mmul(mmul(a,b), K) = a*b*K/R^2:  K = R^2 / n
    const u32 K = mmul(fl.r2, mmul(inv_mod((u32)(n % fl.p), fl.p), fl.r2, fl), fl);   // = R^2 * n^-1
    const v8 Kv = vset(K), Kq = vset(K * fl.pinv);
    const long long n8 = (long long)(n / 8);
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < n8; ++i) {
        const std::size_t o = 8 * (std::size_t)i;
        vstore(f + o, vmulc(vmul(vload(f + o), vload(g + o), F), Kv, Kq, F));
    }
    for (std::size_t i = 8 * (std::size_t)n8; i < n; ++i) f[i] = mmul(mmul(f[i], g[i], fl), K, fl);
}

// Garner: dai tre residui al coefficiente (< P0*P1*P2 < 2^93).
constexpr u64 P01 = (u64)P0 * P1;
constexpr u32 crt_c1() {   // P0^-1 mod P1
    u64 r = 1, b = P0 % P1, e = P1 - 2;
    while (e) { if (e & 1) r = r * b % P1; b = b * b % P1; e >>= 1; }
    return (u32)r;
}
constexpr u32 crt_c2() {   // (P0*P1)^-1 mod P2
    u64 r = 1, b = P01 % P2, e = P2 - 2;
    while (e) { if (e & 1) r = r * b % P2; b = b * b % P2; e >>= 1; }
    return (u32)r;
}
constexpr u32 C1 = crt_c1(), C2 = crt_c2(), P0M2 = P0 % P2;
inline u128 crt(u32 r0, u32 r1, u32 r2) {
    const u32 v0 = r0;
    const u32 r0m1 = v0 >= P1 ? v0 - P1 : v0;
    const u32 v1 = (u32)((u64)fsub(r1, r0m1, P1) * C1 % P1);
    const u32 t = (u32)(((u64)v0 + (u64)v1 * P0M2) % P2);
    const u32 v2 = (u32)((u64)fsub(r2, t, P2) * C2 % P2);
    return (u128)v2 * P01 + ((u64)v1 * P0 + v0);
}
// Dai tre residui (cifre 0..nd-1, convoluzione ciclica) ai limb out[0..nout); il riporto finale si scarta.
inline void crt_carry(u32* const r[3], std::size_t nd, u64* out, std::size_t nout) {
    const std::size_t T = std::max<std::size_t>(1, std::min<std::size_t>(nout, (std::size_t)omp_get_max_threads() * 4));
    std::unique_ptr<u64[]> cout(new u64[T]);
    #pragma omp parallel for schedule(static)
    for (long long k = 0; k < (long long)T; ++k) {
        const std::size_t s = nout * (std::size_t)k / T, e = nout * (std::size_t)(k + 1) / T;
        u128 acc = 0;
        for (std::size_t j = s; j < e; ++j) {
            const std::size_t d = 2 * j;
            if (d < nd) acc += crt(r[0][d], r[1][d], r[2][d]);
            const u64 lo = (u32)acc;
            acc >>= 32;
            if (d + 1 < nd) acc += crt(r[0][d + 1], r[1][d + 1], r[2][d + 1]);
            const u64 hi = (u32)acc;
            acc >>= 32;
            out[j] = lo | (hi << 32);
        }
        cout[k] = (u64)acc;   // < 2^62
    }
    u64 incoming = 0;
    for (std::size_t k = 0; k < T; ++k) {
        const std::size_t s = nout * k / T, e = nout * (k + 1) / T;
        for (std::size_t j = s; incoming != 0 && j < e; ++j) {
            const u64 v = out[j] + incoming;
            incoming = v < incoming ? 1 : 0;
            out[j] = v;
        }
        incoming += cout[k];
    }
}

// ---------------- passaggi fusi (meno traffico di memoria) ----------------
inline u32 scale_const(const Field& f, std::size_t n) {   // K = R^2 / n: mmul(mmul(a,b),K) = a*b/n
    return mmul(f.r2, mmul(inv_mod((u32)(n % f.p), f.p), f.r2, f), f);
}
// Righe dopo il passo sulle colonne: righe dirette di x, prodotto punto per punto con y (spettro
// completo; nullptr = quadrato), righe inverse; il risultato va in dst (puo' coincidere con x o y).
// Tutto mentre la riga e' in cache: una sola passata sulla memoria invece di tre.
inline void fused_rows(int pi, u32* x, const u32* y, u32* dst, const Plan& p) {
    const Field& f = field(pi);
    const VF F = vfield(f);
    const u32 w = root_of_order(f, p.n), winv = inv_mod(w, f.p);
    const auto kM = rowk(pi, p.M, false);
    const auto ikM = rowk(pi, p.M, true);
    const auto rk = radk(pi, p.m, p.M, false);
    const auto irk = radk(pi, p.m, p.M, true);
    const u32 K = scale_const(f, p.n);
    const v8 Kv = vset(K), Kq = vset(K * f.pinv);
    #pragma omp parallel for schedule(static)
    for (long long r = 0; r < (long long)p.R; ++r) {
        const std::size_t br = bitrev((std::size_t)r, p.logR);
        u32* row = x + (std::size_t)r * p.C;
        twiddle_row(row, p.C, pow_mod(w, br, f.p), f, F);
        row_forward(row, *rk, *kM, F);
        u32* d = dst + (std::size_t)r * p.C;
        const u32* yr = y ? y + (std::size_t)r * p.C : row;
        for (std::size_t c = 0; c < p.C; c += 8)
            vstore(d + c, vmulc(vmul(vload(row + c), vload(yr + c), F), Kv, Kq, F));
        row_inverse(d, *irk, *ikM, F);
        twiddle_row(d, p.C, pow_mod(winv, br, f.p), f, F);
    }
}
// Spettro completo (trasformata diretta) delle cifre di a modulo il primo pi.
inline void forward_prime(int pi, const u64* a, std::size_t na, u32* dst, std::size_t n, std::size_t m) {
    if (n <= SMALL) {
        split32(a, na, dst, n, PRIMES[pi]);
        ntt_forward(pi, dst, n, 1);
        return;
    }
    const Field& f = field(pi);
    const VF F = vfield(f);
    const Plan p = make_plan(n, m);
    const u32 w = root_of_order(f, n);
    const auto kR = colk(pi, p.R, false);
    const auto kM = rowk(pi, p.M, false);
    const auto rk = radk(pi, m, p.M, false);
    columns_from(a, na, dst, p.R, p.C, *kR, F);
    #pragma omp parallel for schedule(static)
    for (long long r = 0; r < (long long)p.R; ++r) {
        u32* row = dst + (std::size_t)r * p.C;
        twiddle_row(row, p.C, pow_mod(w, bitrev((std::size_t)r, p.logR), f.p), f, F);
        row_forward(row, *rk, *kM, F);
    }
}
// dst = antitrasformata( trasformata(cifre di b) * spec / n )  modulo il primo pi.
// spec = spettro completo dell'altro fattore, oppure nullptr per il quadrato di b.
inline void conv_prime(int pi, const u64* b, std::size_t nb, const u32* spec, u32* dst,
                       std::size_t n, std::size_t m) {
    if (n <= SMALL) {
        split32(b, nb, dst, n, PRIMES[pi]);
        ntt_forward(pi, dst, n, 1);
        pointwise(pi, dst, spec ? spec : dst, n);
        ntt_inverse(pi, dst, n, 1);
        return;
    }
    const Field& f = field(pi);
    const VF F = vfield(f);
    const Plan p = make_plan(n, m);
    columns_from(b, nb, dst, p.R, p.C, *colk(pi, p.R, false), F);
    fused_rows(pi, dst, spec, dst, p);
    columns_pass(dst, p.R, p.C, *colk(pi, p.R, true), F, false);
}

// ---------------- "spettro": le tre trasformate di un numero ----------------
struct Spectrum {
    std::size_t n = 0, m = 1;
    std::unique_ptr<u32[]> d[3];
};
inline void forward(const u64* a, std::size_t na, Spectrum& s, std::size_t n, std::size_t m) {
    s.n = n;
    s.m = m;
    for (int i = 0; i < 3; ++i) {
        s.d[i].reset(new u32[n]);
        forward_prime(i, a, na, s.d[i].get(), n, m);
    }
}
inline void copy(const Spectrum& src, Spectrum& dst) {
    dst.n = src.n;
    dst.m = src.m;
    for (int i = 0; i < 3; ++i) {
        dst.d[i].reset(new u32[src.n]);
        std::memcpy(dst.d[i].get(), src.d[i].get(), src.n * sizeof(u32));
    }
}
inline void multiply(Spectrum& x, const Spectrum& y) {   // x = x * y   (y puo' essere x)
    for (int i = 0; i < 3; ++i) pointwise(i, x.d[i].get(), y.d[i].get(), x.n);
}
// Antitrasformata + CRT + riporti: out[0..nout) (convoluzione ciclica di lunghezza n cifre). Distrugge x.
inline void inverse_to(Spectrum& x, u64* out, std::size_t nout) {
    for (int i = 0; i < 3; ++i) ntt_inverse(i, x.d[i].get(), x.n, x.m);
    u32* r[3] = {x.d[0].get(), x.d[1].get(), x.d[2].get()};
    crt_carry(r, x.n, out, nout);
}
// out[0..nout) = x * y (convoluzione ciclica di lunghezza x.n cifre), con i passaggi fusi.
inline void conv_spectrum(const Spectrum& x, const u64* y, std::size_t ny, u64* out, std::size_t nout) {
    std::unique_ptr<u32[]> res[3];
    for (int i = 0; i < 3; ++i) {
        res[i].reset(new u32[x.n]);
        conv_prime(i, y, ny, x.d[i].get(), res[i].get(), x.n, x.m);
    }
    u32* r[3] = {res[0].get(), res[1].get(), res[2].get()};
    crt_carry(r, x.n, out, nout);
}
// Lunghezza (in cifre da 32 bit) per un prodotto di out_limbs limb; false se troppo grande.
inline bool plan_limbs(std::size_t out_limbs, std::size_t& n, std::size_t& m) {
    return choose_size(2 * out_limbs - 1, n, m);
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
// out (na+nb limb) = a * b con una sola convoluzione (richiede plan_limbs(na+nb) possibile).
// Per ogni primo: spettro di a, poi [colonne di b] + [righe di b * spettro di a + righe inverse]
// + [colonne inverse]; alla fine CRT e riporti. Memoria: 4 n cifre da 32 bit.
inline void mul_direct(const u64* a, std::size_t na, const u64* b, std::size_t nb, u64* out) {
    std::size_t n = 0, m = 1;
    if (!plan_limbs(na + nb, n, m)) throw std::length_error("prodotto troppo grande per la NTT");
    const bool sq = (a == b && na == nb);
    std::unique_ptr<u32[]> res[3];
    std::unique_ptr<u32[]> spec(sq ? nullptr : new u32[n]);
    for (int i = 0; i < 3; ++i) {
        res[i].reset(new u32[n]);
        double t = omp_get_wtime();
        if (!sq) forward_prime(i, a, na, spec.get(), n, m);
        stats.forward += omp_get_wtime() - t;
        t = omp_get_wtime();
        conv_prime(i, sq ? a : b, sq ? na : nb, spec.get(), res[i].get(), n, m);
        stats.pointwise += omp_get_wtime() - t;
    }
    spec.reset();
    const double t = omp_get_wtime();
    u32* r[3] = {res[0].get(), res[1].get(), res[2].get()};
    crt_carry(r, n, out, na + nb);
    stats.carry += omp_get_wtime() - t;
}
// out[0..no) += s[0..ns)  (ns <= no; il riporto oltre no si scarta).
inline void add_into(u64* out, std::size_t no, const u64* s, std::size_t ns) {
    u64 c = 0;
    std::size_t i = 0;
    for (; i < ns; ++i) {
        const u128 t = (u128)out[i] + s[i] + c;
        out[i] = (u64)t;
        c = (u64)(t >> 64);
    }
    for (; c && i < no; ++i) { out[i] += 1; c = out[i] == 0; }
}
inline void sub_into(u64* out, std::size_t no, const u64* s, std::size_t ns) {   // out -= s, out >= s
    u64 b = 0;
    std::size_t i = 0;
    for (; i < ns; ++i) {
        const u64 x = out[i], y = s[i];
        const u64 d = x - y - b;
        b = (x < y) || (x == y && b) ? 1 : 0;
        out[i] = d;
    }
    for (; b && i < no; ++i) { b = out[i] == 0; out[i] -= 1; }
}

// out (na+nb limb) = a * b.   a == b con na == nb -> quadrato (meno trasformate).
inline void mul(const u64* a, std::size_t na, const u64* b, std::size_t nb, u64* out) {
    if (na == 0 || nb == 0) { std::fill(out, out + na + nb, 0); return; }
    if (std::min(na, nb) < SCHOOL_LIMIT) {
        if (na >= nb) school_mul(a, na, b, nb, out);
        else school_mul(b, nb, a, na, out);
        return;
    }
    if (na + nb <= MAX_PROD_LIMBS) { mul_direct(a, na, b, nb, out); return; }
    // Troppo grande per una convoluzione sola.
    if (na < nb) { std::swap(a, b); std::swap(na, nb); }
    const bool sq = (a == b && na == nb);
    const std::size_t room = nb < MAX_PROD_LIMBS ? MAX_PROD_LIMBS - nb : 0;
    const std::size_t chunks = room >= SCHOOL_LIMIT ? (na + room - 1) / room : 0;
    if (chunks >= 1 && chunks <= 4) {
        // a in pezzi uguali, ciascuno per b: lo spettro di b si calcola una volta sola.
        const std::size_t len = (na + chunks - 1) / chunks;
        std::size_t n = 0, m = 1;
        plan_limbs(len + nb, n, m);
        Spectrum sb;
        forward(b, nb, sb, n, m);
        std::fill(out, out + na + nb, 0);
        std::vector<u64> tmp(len + nb);
        for (std::size_t off = 0; off < na; off += len) {
            const std::size_t l = std::min(len, na - off);
            conv_spectrum(sb, a + off, l, tmp.data(), l + nb);
            add_into(out + off, na + nb - off, tmp.data(), l + nb);
        }
        return;
    }
    // Karatsuba (un livello; i tre prodotti possono a loro volta spezzarsi)
    const std::size_t h = (na + 1) / 2;
    if (nb <= h) {   // b corto: due prodotti a0*b, a1*b
        std::fill(out, out + na + nb, 0);
        std::vector<u64> tmp(h + nb);
        mul(a, h, b, nb, tmp.data());
        add_into(out, na + nb, tmp.data(), tmp.size());
        tmp.assign(na - h + nb, 0);
        mul(a + h, na - h, b, nb, tmp.data());
        add_into(out + h, na + nb - h, tmp.data(), tmp.size());
        return;
    }
    const u64 *a0 = a, *a1 = a + h, *b0 = b, *b1 = b + h;
    const std::size_t n1a = na - h, n1b = nb - h;
    std::vector<u64> sa(h + 1, 0), sb(h + 1, 0);
    std::copy(a0, a0 + h, sa.begin());
    add_into(sa.data(), h + 1, a1, n1a);
    std::copy(b0, b0 + h, sb.begin());
    add_into(sb.data(), h + 1, b1, n1b);
    std::vector<u64> z1(2 * h + 2);
    if (sq) mul(sa.data(), h + 1, sa.data(), h + 1, z1.data());
    else mul(sa.data(), h + 1, sb.data(), h + 1, z1.data());
    std::vector<u64>().swap(sa);
    std::vector<u64>().swap(sb);
    std::fill(out, out + na + nb, 0);
    mul(a0, h, sq ? a0 : b0, h, out);                         // z0 in out[0, 2h)
    std::vector<u64> z2(n1a + n1b);
    mul(a1, n1a, sq ? a1 : b1, n1b, z2.data());
    std::copy(z2.begin(), z2.end(), out + 2 * h);            // z2 in out[2h, na+nb)
    sub_into(z1.data(), z1.size(), out, 2 * h);              // z1 -= z0
    sub_into(z1.data(), z1.size(), z2.data(), z2.size());    // z1 -= z2
    std::size_t nz = z1.size();
    while (nz > 0 && z1[nz - 1] == 0) --nz;
    add_into(out + h, na + nb - h, z1.data(), nz);
}

// Prodotto "ripiegato": convoluzione ciclica di lunghezza n >= 2*min_limbs cifre da 32 bit;
// out ha N = n/2 limb (N >= min_limbs): i limb oltre N si sommano a quelli bassi, il riporto
// finale si scarta. Richiede na, nb <= N. Restituisce false se la lunghezza non e' disponibile.
inline bool mul_cyclic(const u64* a, std::size_t na, const u64* b, std::size_t nb, std::size_t min_limbs,
                       std::vector<u64>& out) {
    std::size_t n = 0, m = 1;
    if (!choose_size(2 * min_limbs, n, m)) return false;
    if (2 * na > n || 2 * nb > n) return false;
    Spectrum x;
    forward(a, na, x, n, m);
    out.assign(n / 2, 0);
    conv_spectrum(x, b, nb, out.data(), out.size());
    return true;
}

} // namespace bigmul
