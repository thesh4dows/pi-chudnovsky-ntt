// pi_ntt.cpp - Pi greco con la formula di Chudnovsky:
//   0) in parallelo al binary splitting: 1/sqrt(10005) e le potenze di 10 della conversione
//   1) binary splitting a blocchi con GMP, togliendo i fattori comuni tra P e Q
//   2) unione dei blocchi con precisione troncata (GMP in parallelo o la nostra NTT a 3 primi)
//   3) Q/T con Karp-Markstein, poi pi = 33366675 * z * Q/T
//   4) conversione in decimale divide et impera, con prodotti "ripiegati" ai livelli alti
//
// Uso:  pi_ntt.exe CIFRE [FILE_OUTPUT] [--verifica] [--laterale=N] [--soglia=X] [--conv=N] [--blocco=N] [--unione=R]

#include "bigmul.hpp"
#include <gmp.h>
#include <gmpxx.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using u64 = bigmul::u64;
using Nat = std::vector<u64>;   // intero naturale: limb da 64 bit, little endian, senza zeri in testa
static_assert(sizeof(mp_limb_t) == sizeof(u64), "servono limb GMP a 64 bit");

constexpr std::size_t NTT_MIN = 20000;                 // limb: sotto, la moltiplicazione la fa GMP
constexpr double GMP_SAFE_BITS = 3.8e9;                // bit: verificato corretto fino a 4,1e9 su Windows
constexpr std::size_t GUARD_LIMBS = 2;
constexpr std::size_t BASE = 2048;                     // cifre del caso base della conversione
constexpr double LOG2_10 = 3.321928094887362;
constexpr double DIGITS_PER_TERM = 14.181647462725477;
static double g_conv_jobs = 0;   // pezzi in parallelo nella conversione (0 = automatico)
static double g_block_terms = 1.0e6;   // termini per blocco del binary splitting (--blocco)
static double g_merge_ratio = 6.0;     // unione: quante volte la NTT (tutti i thread) batte GMP (1 thread); 0 = sempre GMP in parallelo
static int g_merge_lv_gmp = 0, g_merge_lv_ntt = 0;   // livelli dell'unione fatti con GMP in parallelo / con la NTT
static inline mp_limb_t* LP(u64* p) { return reinterpret_cast<mp_limb_t*>(p); }
static inline const mp_limb_t* LP(const u64* p) { return reinterpret_cast<const mp_limb_t*>(p); }

// ======================= aritmetica sugli interi naturali =======================
static void normalize(Nat& a) { while (!a.empty() && a.back() == 0) a.pop_back(); }
static void release(Nat& a) { Nat().swap(a); }

// Prodotto: GMP per numeri piccoli/medi, la nostra NTT per quelli grandi.
static Nat mul_ptr(const u64* a, std::size_t na, const u64* b, std::size_t nb, bool allow_ntt) {
    if (na == 0 || nb == 0) return {};
    Nat r(na + nb);
    const std::size_t mn = std::min(na, nb);
    const bool huge = (double)(na + nb) * 64.0 > GMP_SAFE_BITS;
    if ((allow_ntt && mn >= NTT_MIN) || huge)
        bigmul::mul(a, na, b, nb, r.data());
    else if (na >= nb)
        mpn_mul(LP(r.data()), LP(a), (mp_size_t)na, LP(b), (mp_size_t)nb);
    else
        mpn_mul(LP(r.data()), LP(b), (mp_size_t)nb, LP(a), (mp_size_t)na);
    normalize(r);
    return r;
}
static Nat mul(const Nat& a, const Nat& b, bool allow_ntt = true) {
    return mul_ptr(a.data(), a.size(), b.data(), b.size(), allow_ntt);
}

// Prodotto "ripiegato": convoluzione ciclica lunga N >= min_limbs limb, anche se piu' corta
// del prodotto: i limb oltre N si sommano a quelli bassi (il riporto finale si scarta).
// Restituisce false se la lunghezza non e' disponibile (prodotti enormi).
static bool mul_wrap(const u64* a, std::size_t na, const u64* b, std::size_t nb, std::size_t min_limbs, Nat& out) {
    return bigmul::mul_cyclic(a, na, b, nb, min_limbs, out);
}

// Moltiplicazioni ripetute per lo stesso x: lo "spettro" di x (le 3 trasformate) si calcola una volta sola.
class Reuse {
public:
    Reuse(const Nat& x, std::size_t max_out) : x_(x), max_(max_out) {
        if (x.size() < NTT_MIN) return;
        std::size_t n = 0, m = 1;
        if (!bigmul::plan_limbs(max_out, n, m)) return;
        ntt_ = true;
        bigmul::forward(x.data(), x.size(), fx_, n, m);
    }
    Nat times(const Nat& y) {
        if (y.empty() || x_.empty()) return {};
        if (!ntt_ || y.size() < NTT_MIN || x_.size() + y.size() > max_) return mul(x_, y);
        Nat out(x_.size() + y.size());
        if (&y == &x_) {   // quadrato: basta lo spettro di x
            bigmul::Spectrum w;
            bigmul::copy(fx_, w);
            bigmul::multiply(w, fx_);
            bigmul::inverse_to(w, out.data(), out.size());
        } else {
            bigmul::conv_spectrum(fx_, y.data(), y.size(), out.data(), out.size());
        }
        normalize(out);
        return out;
    }

private:
    const Nat& x_;
    std::size_t max_;
    bool ntt_ = false;
    bigmul::Spectrum fx_;
};

static Nat mul_small(const Nat& a, u64 v) {
    if (a.empty() || v == 0) return {};
    Nat r(a.size() + 1);
    r[a.size()] = mpn_mul_1(LP(r.data()), LP(a.data()), (mp_size_t)a.size(), v);
    normalize(r);
    return r;
}
static int cmp(const Nat& a, const Nat& b) {
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    return a.empty() ? 0 : mpn_cmp(LP(a.data()), LP(b.data()), (mp_size_t)a.size());
}
static Nat add(const Nat& a, const Nat& b) {
    const Nat& x = a.size() >= b.size() ? a : b;
    const Nat& y = a.size() >= b.size() ? b : a;
    if (y.empty()) return x;
    Nat r(x.size() + 1);
    r[x.size()] = mpn_add(LP(r.data()), LP(x.data()), (mp_size_t)x.size(), LP(y.data()), (mp_size_t)y.size());
    normalize(r);
    return r;
}
static Nat sub(const Nat& a, const Nat& b) {   // richiede a >= b
    if (b.empty()) return a;
    Nat r(a.size());
    mpn_sub(LP(r.data()), LP(a.data()), (mp_size_t)a.size(), LP(b.data()), (mp_size_t)b.size());
    normalize(r);
    return r;
}
static bool abs_diff(const Nat& a, const Nat& b, Nat& d) {   // d = |a - b|; true se a < b
    if (cmp(a, b) >= 0) { d = sub(a, b); return false; }
    d = sub(b, a);
    return true;
}
static Nat shift_down(const Nat& a, std::size_t k) {   // a / 2^(64k), troncato
    if (k >= a.size()) return {};
    return Nat(a.begin() + (std::ptrdiff_t)k, a.end());
}
static Nat shift_up(const Nat& a, std::size_t k) {     // a * 2^(64k)
    if (a.empty()) return {};
    Nat r(k + a.size(), 0);
    std::copy(a.begin(), a.end(), r.begin() + (std::ptrdiff_t)k);
    return r;
}
static Nat lshift_bits(const Nat& a, unsigned s) {     // a * 2^s, 0 <= s < 64
    if (s == 0 || a.empty()) return a;
    Nat r(a.size() + 1);
    r[a.size()] = mpn_lshift(LP(r.data()), LP(a.data()), (mp_size_t)a.size(), s);
    normalize(r);
    return r;
}
static Nat rshift_bits(const Nat& a, unsigned s) {     // a / 2^s, 0 <= s < 64
    if (s == 0 || a.empty()) return a;
    Nat r(a.size());
    mpn_rshift(LP(r.data()), LP(a.data()), (mp_size_t)a.size(), s);
    normalize(r);
    return r;
}
static Nat from_mpz(const mpz_class& z) {
    const std::size_t n = mpz_size(z.get_mpz_t());
    const u64* p = reinterpret_cast<const u64*>(mpz_limbs_read(z.get_mpz_t()));
    return Nat(p, p + n);
}

// Intero con segno
struct Int {
    Nat m;
    bool neg = false;
};
static Int add_signed(Int a, Int b) {
    if (a.m.empty()) return b;
    if (b.m.empty()) return a;
    if (a.neg == b.neg) return {add(a.m, b.m), a.neg};
    const int c = cmp(a.m, b.m);
    if (c == 0) return {};
    if (c > 0) return {sub(a.m, b.m), a.neg};
    return {sub(b.m, a.m), b.neg};
}

// Numero "a virgola mobile" in limb: valore = m * 2^(64 e)
struct Big {
    Nat m;
    long long e = 0;
};
static void trunc_big(Big& x, std::size_t prec) {     // tiene i prec limb piu' significativi
    if (x.m.size() > prec) {
        const std::size_t d = x.m.size() - prec;
        x.m = shift_down(x.m, d);
        x.e += (long long)d;
    }
}
static Big big_mul(const Big& a, const Big& b, std::size_t prec) {
    Big r{mul(a.m, b.m), a.e + b.e};
    trunc_big(r, prec);
    return r;
}
static long long mag(const Big& x) {   // grandezza in limb; per zero un valore molto negativo
    return x.m.empty() ? -(1LL << 40) : (long long)x.m.size() + x.e;
}
// a*b usando solo i pa (pb) limb piu' significativi di a (b); risultato troncato a prec limb.
static Big mul_trunc(const Big& a, std::size_t pa, const Big& b, std::size_t pb,
                     std::size_t prec, bool allow_ntt) {
    const std::size_t da = a.m.size() > pa ? a.m.size() - pa : 0;
    const std::size_t db = b.m.size() > pb ? b.m.size() - pb : 0;
    Big r{mul_ptr(a.m.data() + da, a.m.size() - da, b.m.data() + db, b.m.size() - db, allow_ntt),
          a.e + (long long)da + b.e + (long long)db};
    trunc_big(r, prec);
    return r;
}
// Somma con segno di due Big, allineando gli esponenti; risultato troncato a prec limb.
static Big add_signed_big(Big x, bool xneg, Big y, bool yneg, bool& rneg, std::size_t prec) {
    if (x.m.empty()) { rneg = yneg; trunc_big(y, prec); return y; }
    if (y.m.empty()) { rneg = xneg; trunc_big(x, prec); return x; }
    const long long top = std::max(mag(x), mag(y));
    const long long et = std::max(std::min(x.e, y.e), top - (long long)prec - 2);
    auto align = [et](Big& v) {
        if (v.e < et) v.m = shift_down(v.m, (std::size_t)(et - v.e));
        else if (v.e > et) v.m = shift_up(v.m, (std::size_t)(v.e - et));
        v.e = et;
    };
    align(x);
    align(y);
    Int s = add_signed(Int{std::move(x.m), xneg}, Int{std::move(y.m), yneg});
    rneg = s.neg;
    Big r{std::move(s.m), et};
    trunc_big(r, prec);
    return r;
}

// ======================= Newton =======================
// Reciproco: A (nA limb, bit piu' alto acceso) rappresenta a = A / 2^(64 nA) in [1/2, 1).
// Restituisce X con x = X / 2^(64 p) ~ 1/a.
static Nat reciprocal(const Nat& A, std::size_t p) {
    const std::size_t nA = A.size();
    const std::size_t k = std::min<std::size_t>(4, nA);
    std::vector<mp_limb_t> num(2 * k + 1, 0), qq(k + 2, 0), rr(k, 0);
    num[2 * k] = 1;
    mpn_tdiv_qr(qq.data(), rr.data(), 0, num.data(), (mp_size_t)(2 * k + 1),
                LP(A.data() + (nA - k)), (mp_size_t)k);
    Nat X(reinterpret_cast<u64*>(qq.data()), reinterpret_cast<u64*>(qq.data()) + qq.size());
    normalize(X);
    std::size_t px = k;
    while (px < p) {
        const std::size_t q = std::min(p, 2 * px - 1);
        const std::size_t m = std::min(nA, q + 1);
        const Nat Aq(A.end() - (std::ptrdiff_t)m, A.end());
        Nat Xnew;
        {
            Reuse rx(X, X.size() + m + 2);
            const Nat Pr = rx.times(Aq);
            Nat one(m + px + 1, 0);
            one[m + px] = 1;
            Nat D;
            const bool neg = abs_diff(one, Pr, D);
            const Nat c = shift_down(rx.times(D), 2 * px + m - q);
            const Nat Xn = shift_up(X, q - px);
            Xnew = neg ? sub(Xn, c) : add(Xn, c);
        }
        X = std::move(Xnew);
        px = q;
    }
    return X;
}

// Q/T con Karp-Markstein: reciproco di T a meta' precisione, poi
//   y0 = Q*x  (meta' precisione),   y = y0 + x*(Q - T*y0)   (piena precisione, W limb).
static Big divide_km(const Big& Qb, const Big& Tb, std::size_t W) {
    const unsigned s = (unsigned)__builtin_clzll(Tb.m.back());
    const Nat A = lshift_bits(Tb.m, s);
    const std::size_t nA = A.size();
    const Nat& B = Qb.m;
    const std::size_t nQ = B.size();
    const std::size_t h = W / 2 + 2;

    const Nat X = reciprocal(A, h);
    const std::size_t m1 = std::min(nQ, h + 1);
    const Nat Bh(B.end() - (std::ptrdiff_t)m1, B.end());
    const std::size_t m2 = std::min(nA, W + 1);
    const Nat Aw(A.end() - (std::ptrdiff_t)m2, A.end());
    const std::size_t m3 = std::min(nQ, W + 1);
    const Nat Bw(B.end() - (std::ptrdiff_t)m3, B.end());

    Nat Y;
    {
        Reuse rx(X, X.size() + std::max(m1, h + 4));
        const Nat Y0 = shift_down(rx.times(Bh), m1);
        const Nat lhs = shift_up(Bw, W + 1 + h - m3);
        const Nat rhs = shift_up(mul(Aw, Y0), W + 1 - m2);
        Nat E;
        const bool neg = abs_diff(lhs, rhs, E);
        const std::size_t tE = W > h + 1 ? W - h - 1 : 0;
        const Nat Et = shift_down(E, tE);
        const Nat c = shift_down(rx.times(Et), 2 * h + 1 - tE);
        const Nat Yb = shift_up(Y0, W - h);
        Y = neg ? sub(Yb, c) : add(Yb, c);
    }
    return Big{lshift_bits(Y, s), (long long)nQ + Qb.e - Tb.e - (long long)nA - (long long)W};
}

// Inversa della radice: Z con z = Z / 2^(64 p) ~ 1/sqrt(c'), c' = 10005 / 2^14  (z = 2^7 / sqrt(10005)).
static Nat inv_sqrt_10005(std::size_t p) {
    const std::size_t k = 4;
    std::vector<mp_limb_t> num(2 * k + 1, 0), N(2 * k + 1, 0);
    num[2 * k] = mp_limb_t(1) << 14;
    mpn_divrem_1(N.data(), 0, num.data(), (mp_size_t)(2 * k + 1), 10005);
    mp_size_t nn = (mp_size_t)(2 * k + 1);
    while (nn > 0 && N[nn - 1] == 0) --nn;
    std::vector<mp_limb_t> sq((nn + 1) / 2, 0), rem(nn, 0);
    mpn_sqrtrem(sq.data(), rem.data(), N.data(), nn);
    Nat Z(reinterpret_cast<u64*>(sq.data()), reinterpret_cast<u64*>(sq.data()) + sq.size());
    normalize(Z);
    std::size_t pz = k;
    while (pz < p) {
        const std::size_t q = std::min(p, 2 * pz - 1);
        Nat Znew;
        {
            Reuse rz(Z, 2 * Z.size() + 1);
            const Nat S = mul_small(rz.times(Z), 10005);
            Nat one(2 * pz + 1, 0);
            one[2 * pz] = u64(1) << 14;
            Nat D;
            const bool neg = abs_diff(one, S, D);
            const Nat c = rshift_bits(shift_down(rz.times(D), 3 * pz - q), 15);
            const Nat Zn = shift_up(Z, q - pz);
            Znew = neg ? sub(Zn, c) : add(Zn, c);
        }
        Z = std::move(Znew);
        pz = q;
    }
    return Z;
}

// ======================= fattorizzazione dei termini (per togliere i fattori comuni) =======================
struct Fac {
    std::vector<std::uint32_t> p, e;   // primi crescenti e loro esponenti
};
static std::vector<std::uint32_t> g_spf;   // fattore primo minimo del dispari x: g_spf[x/2] (0 = x primo)
static std::uint64_t g_pmax = 0;           // nelle liste si tengono solo i primi <= g_pmax
static bool g_reduce = false;              // togliere i fattori comuni? (falso durante la verifica)
static double g_alpha = 0.0;               // soglia di convenienza (--soglia)

// Tempi CPU (sommati su tutti i thread) del lavoro sui fattori, e contatori.
static double g_t_fact = 0, g_t_lists = 0, g_t_value = 0, g_t_div = 0;
static long long g_n_red = 0, g_n_skip = 0;
static inline void add_time(double& acc, double t0) {
    const double d = omp_get_wtime() - t0;
    #pragma omp atomic
    acc += d;
}

static void build_sieve(std::uint64_t limit) {   // dispari fino a limit
    g_spf.assign(limit / 2 + 1, 0);
    for (std::uint64_t i = 3; i * i <= limit; i += 2)
        if (g_spf[i >> 1] == 0)
            for (std::uint64_t j = i * i; j <= limit; j += 2 * i)
                if (g_spf[j >> 1] == 0) g_spf[j >> 1] = (std::uint32_t)i;
}
using FacPairs = std::vector<std::pair<std::uint32_t, std::uint32_t>>;
// Aggiunge i fattori primi (<= g_pmax) del dispari x, con esponenti moltiplicati per mult.
static void add_odd(std::uint32_t x, std::uint32_t mult, FacPairs& out) {
    while (x > 1) {
        std::uint32_t p = g_spf[x >> 1];
        if (p == 0) p = x;
        std::uint32_t c = 0;
        do { x /= p; ++c; } while (x % p == 0);
        if (p <= g_pmax) out.push_back({p, c * mult});
    }
}
static Fac to_fac(FacPairs& v) {
    std::sort(v.begin(), v.end());
    Fac f;
    for (const auto& pr : v) {
        if (!f.p.empty() && f.p.back() == pr.first) f.e.back() += pr.second;
        else { f.p.push_back(pr.first); f.e.push_back(pr.second); }
    }
    return f;
}
static Fac fac_merge(const Fac& a, const Fac& b) {   // prodotto: somma degli esponenti
    Fac r;
    r.p.reserve(a.p.size() + b.p.size());
    r.e.reserve(a.p.size() + b.p.size());
    std::size_t i = 0, j = 0;
    while (i < a.p.size() || j < b.p.size()) {
        if (j == b.p.size() || (i < a.p.size() && a.p[i] < b.p[j])) {
            r.p.push_back(a.p[i]); r.e.push_back(a.e[i]); ++i;
        } else if (i == a.p.size() || b.p[j] < a.p[i]) {
            r.p.push_back(b.p[j]); r.e.push_back(b.e[j]); ++j;
        } else {
            r.p.push_back(a.p[i]); r.e.push_back(a.e[i] + b.e[j]); ++i; ++j;
        }
    }
    return r;
}
static Fac fac_gcd(const Fac& a, const Fac& b) {      // MCD: minimo degli esponenti comuni
    Fac g;
    std::size_t i = 0, j = 0;
    while (i < a.p.size() && j < b.p.size()) {
        if (a.p[i] < b.p[j]) ++i;
        else if (b.p[j] < a.p[i]) ++j;
        else { g.p.push_back(a.p[i]); g.e.push_back(std::min(a.e[i], b.e[j])); ++i; ++j; }
    }
    return g;
}
static void fac_sub(Fac& a, const Fac& g) {           // a = a / g   (g divide a)
    Fac r;
    r.p.reserve(a.p.size());
    r.e.reserve(a.p.size());
    std::size_t j = 0;
    for (std::size_t i = 0; i < a.p.size(); ++i) {
        std::uint32_t e = a.e[i];
        if (j < g.p.size() && g.p[j] == a.p[i]) { e -= g.e[j]; ++j; }
        if (e) { r.p.push_back(a.p[i]); r.e.push_back(e); }
    }
    a = std::move(r);
}
static double fac_bits(const Fac& g) {                // dimensione stimata in bit
    double s = 0;
    for (std::size_t i = 0; i < g.p.size(); ++i) s += (double)g.e[i] * std::log2((double)g.p[i]);
    return s;
}
// Il numero g: i primi vengono prima moltiplicati dentro parole da 64 bit,
// poi le parole (e le potenze alte) si moltiplicano con un albero di prodotti.
static mpz_class fac_value(const Fac& g) {
    std::vector<mpz_class> v;
    v.reserve(g.p.size() / 2 + 1);
    u64 acc = 1;
    auto flush = [&]() {
        if (acc > 1) {
            mpz_class z;
            mpz_import(z.get_mpz_t(), 1, -1, sizeof(u64), 0, 0, &acc);
            v.push_back(std::move(z));
            acc = 1;
        }
    };
    for (std::size_t i = 0; i < g.p.size(); ++i) {
        const u64 p = g.p[i];
        if (g.e[i] > 4) {
            mpz_class z;
            mpz_ui_pow_ui(z.get_mpz_t(), (unsigned long)p, g.e[i]);
            v.push_back(std::move(z));
            continue;
        }
        for (std::uint32_t k = 0; k < g.e[i]; ++k) {
            if (acc > ~u64(0) / p) flush();
            acc *= p;
        }
    }
    flush();
    while (v.size() > 1) {
        std::vector<mpz_class> w((v.size() + 1) / 2);
        for (std::size_t i = 0; i + 1 < v.size(); i += 2) w[i / 2] = v[i] * v[i + 1];
        if (v.size() % 2) w.back() = std::move(v.back());
        v = std::move(w);
    }
    return v.empty() ? mpz_class(1) : v[0];
}

// ======================= binary splitting con GMP =======================
static const unsigned long CA = 13591409UL;
static const unsigned long CB = 545140134UL;
static const mpz_class C3_OVER_24("10939058860032000");   // 640320^3 / 24 = 2^15 3^2 5^3 23^3 29^3
static const std::uint64_t LEAF = 32, PAR_SPLIT = 1 << 10, PAR_MUL = 1 << 13;

struct PQT {
    mpz_class P, Q, T;
    Fac fp, fq;   // fattorizzazioni di P e Q (solo se g_reduce)
};
static void release_z(mpz_class& x) { mpz_class().swap(x); }

static PQT leaf(std::uint64_t a, std::uint64_t b, bool need_p) {
    PQT r;
    r.P = 1;
    r.Q = 1;
    r.T = 0;
    mpz_class p, q, t;
    for (std::uint64_t k = a; k < b; ++k) {
        if (k == 0) {
            p = 1;
            q = 1;
            t = CA;
        } else {
            const unsigned long kk = (unsigned long)k;
            p = 6 * kk - 5;
            p *= 2 * kk - 1;
            p *= 6 * kk - 1;
            q = kk;
            q *= kk;
            q *= kk;
            q *= C3_OVER_24;
            t = CB;
            t *= kk;
            t += CA;
            t *= p;
            if (k & 1) mpz_neg(t.get_mpz_t(), t.get_mpz_t());
        }
        r.T *= q;
        mpz_addmul(r.T.get_mpz_t(), r.P.get_mpz_t(), t.get_mpz_t());
        r.Q *= q;
        r.P *= p;
    }
    if (g_reduce) {
        const double t0 = omp_get_wtime();
        FacPairs vp, vq;
        for (std::uint64_t k = std::max<std::uint64_t>(a, 1); k < b; ++k) {
            const std::uint32_t k32 = (std::uint32_t)k;
            if (need_p) {   // p(k) = (6k-5)(2k-1)(6k-1): tutti dispari
                add_odd(6 * k32 - 5, 1, vp);
                add_odd(2 * k32 - 1, 1, vp);
                add_odd(6 * k32 - 1, 1, vp);
            }
            // q(k) = k^3 * 2^15 * 3^2 * 5^3 * 23^3 * 29^3
            const unsigned tz = (unsigned)__builtin_ctz(k32);
            vq.push_back({2u, 3u * tz + 15u});
            vq.push_back({3u, 2u});
            vq.push_back({5u, 3u});
            vq.push_back({23u, 3u});
            vq.push_back({29u, 3u});
            add_odd(k32 >> tz, 3, vq);
        }
        r.fq = to_fac(vq);
        if (need_p) r.fp = to_fac(vp);
        add_time(g_t_fact, t0);
    }
    if (!need_p) release_z(r.P);
    return r;
}
// Toglie g = MCD(P_sinistra, Q_destra), ricavato dalle fattorizzazioni, se conviene.
static void remove_common(PQT& L, PQT& R) {
    if (!g_reduce) return;
    double t0 = omp_get_wtime();
    const Fac g = fac_gcd(L.fp, R.fq);
    add_time(g_t_lists, t0);
    if (g.p.empty()) return;
    if (g_alpha > 0) {
        const double gb = fac_bits(g);
        const double nb = (double)mpz_sizeinbase(L.P.get_mpz_t(), 2) + (double)mpz_sizeinbase(R.Q.get_mpz_t(), 2);
        if (gb < g_alpha * nb) {
            #pragma omp atomic
            ++g_n_skip;
            return;
        }
    }
    #pragma omp atomic
    ++g_n_red;

    t0 = omp_get_wtime();
    const mpz_class G = fac_value(g);
    add_time(g_t_value, t0);

    t0 = omp_get_wtime();
    mpz_divexact(L.P.get_mpz_t(), L.P.get_mpz_t(), G.get_mpz_t());
    mpz_divexact(R.Q.get_mpz_t(), R.Q.get_mpz_t(), G.get_mpz_t());
    add_time(g_t_div, t0);

    t0 = omp_get_wtime();
    fac_sub(L.fp, g);
    fac_sub(R.fq, g);
    add_time(g_t_lists, t0);
}
static PQT combine(PQT&& L, PQT&& R, bool need_p, bool par) {
    remove_common(L, R);
    if (!par) {
        L.T *= R.Q;
        mpz_addmul(L.T.get_mpz_t(), L.P.get_mpz_t(), R.T.get_mpz_t());
        release_z(R.T);
        L.Q *= R.Q;
        release_z(R.Q);
        if (need_p) L.P *= R.P;
        else release_z(L.P);
        if (g_reduce) {
            const double t0 = omp_get_wtime();
            L.fq = fac_merge(L.fq, R.fq);
            if (need_p) L.fp = fac_merge(L.fp, R.fp);
            else L.fp = Fac();
            add_time(g_t_lists, t0);
        }
        return std::move(L);
    }
    PQT out;
    mpz_class t2;
    PQT* l = &L;
    PQT* r = &R;
    #pragma omp task shared(out) firstprivate(l, r)
    out.T = r->Q * l->T;
    #pragma omp task shared(t2) firstprivate(l, r)
    t2 = l->P * r->T;
    if (need_p) {
        #pragma omp task shared(out) firstprivate(l, r)
        out.P = l->P * r->P;
    }
    out.Q = l->Q * r->Q;
    if (g_reduce) {
        const double t0 = omp_get_wtime();
        out.fq = fac_merge(L.fq, R.fq);
        if (need_p) out.fp = fac_merge(L.fp, R.fp);
        add_time(g_t_lists, t0);
    }
    #pragma omp taskwait
    out.T += t2;
    return out;
}
static PQT binary_split(std::uint64_t a, std::uint64_t b, bool need_p) {
    const std::uint64_t n = b - a;
    if (n <= LEAF) return leaf(a, b, need_p);
    const std::uint64_t m = a + n / 2;
    PQT L, R;
    if (n >= PAR_SPLIT) {
        #pragma omp task shared(L) firstprivate(a, m)
        L = binary_split(a, m, true);
        R = binary_split(m, b, need_p);
        #pragma omp taskwait
    } else {
        L = binary_split(a, m, true);
        R = binary_split(m, b, need_p);
    }
    return combine(std::move(L), std::move(R), need_p, n >= PAR_MUL);
}

// ======================= unione dei blocchi (precisione troncata) =======================
struct Part {
    Big P, Q, T;
    bool tneg = false;
};
struct MulJob {
    const Big* a;
    std::size_t pa;
    const Big* b;
    std::size_t pb;
    Big* out;
};
// Rp = precisione relativa (limb) con cui servono Q e T alla fine.
static Part merge_all(std::vector<Part> parts, int threads, std::size_t Rp) {
    while (parts.size() > 1) {
        const std::size_t nm = parts.size() / 2;
        std::vector<Part> next(nm + parts.size() % 2);
        std::vector<Big> t1(nm), t2(nm);
        std::vector<MulJob> jobs;
        for (std::size_t i = 0; i < nm; ++i) {
            Part& l = parts[2 * i];
            Part& r = parts[2 * i + 1];
            const bool need_p = 2 * i + 2 < parts.size();
            const long long gap = (mag(r.Q) + mag(l.T)) - (mag(l.P) + mag(r.T));
            const long long nd = (long long)Rp - gap;
            const std::size_t p2 = nd > 2 ? (std::size_t)nd + 1 : 3;
            jobs.push_back({&r.Q, Rp, &l.T, Rp, &t1[i]});
            jobs.push_back({&l.P, p2, &r.T, p2, &t2[i]});
            jobs.push_back({&l.Q, Rp, &r.Q, Rp, &next[i].Q});
            if (need_p) jobs.push_back({&l.P, Rp, &r.P, Rp, &next[i].P});
        }
        auto job_limbs = [](const MulJob& j) {
            return std::min(j.a->m.size(), j.pa) + std::min(j.b->m.size(), j.pb);
        };
        double max_bits = 0;
        for (const auto& j : jobs) max_bits = std::max(max_bits, (double)job_limbs(j) * 64.0);
        const bool gmp_ok = max_bits <= GMP_SAFE_BITS;
        std::size_t big_min = 0;   // operando piu' corto del prodotto piu' grande
        for (const auto& j : jobs)
            big_min = std::max(big_min, std::min(std::min(j.a->m.size(), j.pa), std::min(j.b->m.size(), j.pb)));
        const int nthr = max_bits > 1073741824.0 ? std::max(1, threads / 2) : threads;
        bool parallel = gmp_ok && jobs.size() >= (std::size_t)std::max(2, threads / 2);
        // Prodotti grandi: meglio la NTT (tutti i thread, un prodotto alla volta) che GMP (un thread
        // per prodotto) quando  jobs / g_merge_ratio  <  ondate di GMP = ceil(jobs / nthr).
        if (parallel && g_merge_ratio > 0 && big_min >= 8 * NTT_MIN) {
            const double waves = std::ceil((double)jobs.size() / (double)nthr);
            if ((double)jobs.size() < g_merge_ratio * waves) parallel = false;
        }
        if (parallel) ++g_merge_lv_gmp;
        else ++g_merge_lv_ntt;
        if (parallel) {
            #pragma omp parallel for schedule(dynamic, 1) num_threads(nthr)
            for (long long j = 0; j < (long long)jobs.size(); ++j)
                *jobs[j].out = mul_trunc(*jobs[j].a, jobs[j].pa, *jobs[j].b, jobs[j].pb, Rp, false);
        } else {
            for (const auto& j : jobs) *j.out = mul_trunc(*j.a, j.pa, *j.b, j.pb, Rp, true);
        }
        for (std::size_t i = 0; i < nm; ++i)
            next[i].T = add_signed_big(std::move(t1[i]), parts[2 * i].tneg,
                                       std::move(t2[i]), parts[2 * i + 1].tneg, next[i].tneg, Rp);
        if (parts.size() % 2) next[nm] = std::move(parts.back());
        parts = std::move(next);
    }
    return std::move(parts[0]);
}

// ======================= conversione in decimale =======================
static std::vector<Nat> g_pow10;   // g_pow10[k] = 10^(BASE * 2^k)

static std::size_t limbs_for(std::size_t d) {
    return (std::size_t)std::ceil((double)d * LOG2_10 / 64.0) + GUARD_LIMBS;
}
// Potenze 10^(BASE * 2^k) fino a quelle che servono per D cifre (non dipendono da pi).
static void build_pow10(std::size_t D) {
    g_pow10.clear();
    {
        mpz_class p;
        mpz_ui_pow_ui(p.get_mpz_t(), 10, (unsigned long)BASE);
        g_pow10.push_back(from_mpz(p));
    }
    while ((BASE << g_pow10.size()) < D) g_pow10.push_back(mul(g_pow10.back(), g_pow10.back(), true));
}
static void base_case(const u64* F, std::size_t L, std::size_t D, char* out) {
    mpz_t f, p;
    mpz_init(f);
    mpz_init(p);
    mp_limb_t* fp = mpz_limbs_write(f, (mp_size_t)L);
    std::memcpy(fp, F, L * sizeof(u64));
    mpz_limbs_finish(f, (mp_size_t)L);
    mpz_ui_pow_ui(p, 10, (unsigned long)D);
    mpz_mul(f, f, p);
    mpz_tdiv_q_2exp(f, f, (mp_bitcnt_t)(64 * L));
    std::string s(mpz_sizeinbase(f, 10) + 2, '\0');
    mpz_get_str(&s[0], 10, f);
    s.resize(std::strlen(s.c_str()));
    const std::size_t len = std::min(s.size(), D);
    std::memset(out, '0', D - len);
    std::memcpy(out + (D - len), s.data() + (s.size() - len), len);
    mpz_clear(f);
    mpz_clear(p);
}
static void choose_split(std::size_t D, std::size_t& h, std::size_t& k) {
    k = 0;
    while ((BASE << (k + 1)) < D) ++k;
    h = BASE << k;
}
// Parte frazionaria di f * 10^h (Ll limb): sono i limb [Lt-Ll, Lt) del prodotto.
static Nat low_fraction(const u64* F, std::size_t L, const Nat& P10, std::size_t Ll, bool allow_ntt) {
    const std::size_t n10 = P10.size();
    const std::size_t need = Ll + n10 + 1;
    const std::size_t off = L > need ? L - need : 0;
    const std::size_t Lt = L - off;
    Nat prod;
    if (allow_ntt && off > 0 && std::min(Lt, n10) >= NTT_MIN && mul_wrap(F + off, Lt, P10.data(), n10, Lt, prod)) {
        // Prodotto ripiegato: basta una convoluzione lunga Lt limb invece di Lt + n10.
        // La parte intera (gli n10 limb alti, che non servono) si ripiega sui limb [0, n10),
        // anch'essi non usati: la finestra parte da Lt - Ll = n10 + 1. Il riporto spurio
        // che ne deriva cambia al piu' di 1 l'ultimo limb della finestra (limb di guardia).
    } else {
        prod = mul_ptr(F + off, Lt, P10.data(), n10, allow_ntt);
    }
    if (prod.size() < Lt) prod.resize(Lt, 0);
    return Nat(prod.begin() + (std::ptrdiff_t)(Lt - Ll), prod.begin() + (std::ptrdiff_t)Lt);
}
static void conv_seq(const u64* F, std::size_t L, std::size_t D, char* out) {
    if (D <= BASE) { base_case(F, L, D, out); return; }
    std::size_t h, k;
    choose_split(D, h, k);
    const std::size_t Lh = std::min(limbs_for(h), L);
    const std::size_t Ll = std::min(limbs_for(D - h), L);
    const Nat low = low_fraction(F, L, g_pow10[k], Ll, false);
    conv_seq(F + (L - Lh), Lh, h, out);
    conv_seq(low.data(), low.size(), D - h, out + h);
}
struct Job {
    Nat F;
    std::size_t D;
    char* out;
};
static void conv_top(const u64* F, std::size_t L, std::size_t D, char* out,
                     std::size_t job_digits, std::vector<Job>& jobs) {
    if (D <= job_digits || D <= BASE) { jobs.push_back({Nat(F, F + L), D, out}); return; }
    std::size_t h, k;
    choose_split(D, h, k);
    const std::size_t Lh = std::min(limbs_for(h), L);
    const std::size_t Ll = std::min(limbs_for(D - h), L);
    const Nat low = low_fraction(F, L, g_pow10[k], Ll, true);
    conv_top(F + (L - Lh), Lh, h, out, job_digits, jobs);
    conv_top(low.data(), low.size(), D - h, out + h, job_digits, jobs);
}
// Richiede g_pow10 gia' pronta (build_pow10). Restituisce anche i tempi delle due parti.
static std::string fraction_digits(const Nat& F, std::size_t D, int threads,
                                   double& t_top, double& t_jobs, std::size_t& n_jobs) {
    std::string out(D, '0');
    const double target = g_conv_jobs > 0 ? g_conv_jobs : 2.0 * threads;
    const std::size_t job_digits = std::max<std::size_t>((std::size_t)((double)D / target), 4 * BASE);
    std::vector<Job> jobs;
    double t0 = omp_get_wtime();
    conv_top(F.data(), F.size(), D, &out[0], job_digits, jobs);
    t_top = omp_get_wtime() - t0;
    t0 = omp_get_wtime();
    #pragma omp parallel for schedule(dynamic, 1)
    for (long long i = 0; i < (long long)jobs.size(); ++i)
        conv_seq(jobs[i].F.data(), jobs[i].F.size(), jobs[i].D, jobs[i].out);
    t_jobs = omp_get_wtime() - t0;
    n_jobs = jobs.size();
    return out;
}

// ======================= verifica con il metodo classico di GMP =======================
// (senza eliminazione dei fattori comuni: e' un calcolo indipendente)
static std::string reference_digits(std::size_t digits) {
    g_reduce = false;
    const std::size_t work = digits + 20;
    const std::uint64_t n_terms = (std::uint64_t)((double)work / DIGITS_PER_TERM) + 2;
    PQT r;
    #pragma omp parallel
    #pragma omp single
    r = binary_split(0, n_terms, false);
    mpz_class s;
    mpz_ui_pow_ui(s.get_mpz_t(), 10, (unsigned long)(2 * work));
    s *= 10005u;
    mpz_sqrt(s.get_mpz_t(), s.get_mpz_t());
    mpz_class num = r.Q * 426880u;
    num *= s;
    mpz_class pi;
    mpz_tdiv_q(pi.get_mpz_t(), num.get_mpz_t(), r.T.get_mpz_t());
    const std::string str = pi.get_str();
    return str.substr(1, digits);
}

// ======================= main =======================
int main(int argc, char** argv) {
    std::size_t digits = 1000000;
    const char* output = nullptr;
    bool verify = false, have_digits = false;
    const int threads = omp_get_max_threads();
    int side_threads = std::max(1, threads / 3);
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--verifica") verify = true;
        else if (a.rfind("--soglia=", 0) == 0) g_alpha = std::atof(a.c_str() + 9);
        else if (a.rfind("--laterale=", 0) == 0) side_threads = std::max(1, std::atoi(a.c_str() + 11));
        else if (a.rfind("--conv=", 0) == 0) g_conv_jobs = std::atof(a.c_str() + 7);
        else if (a.rfind("--blocco=", 0) == 0) g_block_terms = std::max(1000.0, std::atof(a.c_str() + 9));
        else if (a.rfind("--unione=", 0) == 0) g_merge_ratio = std::atof(a.c_str() + 9);
        else if (!have_digits) { digits = std::strtoull(a.c_str(), nullptr, 10); have_digits = true; }
        else output = argv[i];
    }
    if (digits < 1) {
        std::fprintf(stderr, "Numero di cifre non valido.\n");
        return 1;
    }
    std::printf("Pi (Chudnovsky + NTT) | cifre: %zu | thread: %d | SIMD: %s | laterale: %d thread\n",
                digits, threads, bigmul::simd_name(), side_threads);
    const double t_start = omp_get_wtime();

    const std::size_t D = digits + 20;         // 20 cifre di guardia
    const std::uint64_t n_terms = (std::uint64_t)((double)D / DIGITS_PER_TERM) + 2;
    const std::size_t L0 = limbs_for(D) + 2;   // limb della parte frazionaria
    const std::size_t W = L0 + 4;              // precisione di lavoro (limb)
    const std::size_t Rp = W + 5;              // precisione relativa di Q e T nell'unione

    // 0) In parallelo a crivello e binary splitting: 1/sqrt(10005) e le potenze di 10.
    Big Zb;
    double t_side = 0;
    std::thread side([&]() {
        omp_set_num_threads(side_threads);
        const double t0 = omp_get_wtime();
        Zb = Big{inv_sqrt_10005(W), -(long long)W};
        build_pow10(D);
        t_side = omp_get_wtime() - t0;
    });

    // crivello per fattorizzare i termini (numeri dispari fino a 6N)
    double t = omp_get_wtime();
    g_reduce = true;
    g_pmax = std::max<std::uint64_t>(n_terms, 29);
    build_sieve(6 * n_terms + 1);
    std::fprintf(stderr, "  crivello:                     %8.2f s\n", omp_get_wtime() - t);

    // 1) binary splitting a blocchi con GMP (togliendo i fattori comuni)
    const double qbits = (double)n_terms *
                         (std::log2(10939058860032000.0) + 3.0 * std::log2((double)n_terms + 1.0));
    std::size_t K = 1;
    while ((double)n_terms / (double)K > g_block_terms) K <<= 1;       // termini per blocco (--blocco, 1 milione di default)
    while (0.55 * qbits / (double)K > (double)(1ull << 29)) K <<= 1;    // e comunque sotto i limiti di GMP
    while (K > 1 && n_terms / K < 64) K >>= 1;

    t = omp_get_wtime();
    std::vector<PQT> chunks(K);
    std::vector<std::uint64_t> bounds(K + 1);
    for (std::size_t i = 0; i <= K; ++i) bounds[i] = n_terms * (std::uint64_t)i / K;
    #pragma omp parallel
    #pragma omp single
    {
        for (std::size_t i = 0; i < K; ++i) {
            #pragma omp task firstprivate(i) shared(chunks, bounds)
            {
                chunks[i] = binary_split(bounds[i], bounds[i + 1], i + 1 < K);
                chunks[i].fp = Fac();   // le fattorizzazioni non servono piu'
                chunks[i].fq = Fac();
            }
        }
        #pragma omp taskwait
    }
    std::vector<std::uint32_t>().swap(g_spf);   // libera il crivello
    std::vector<Part> parts(K);
    for (std::size_t i = 0; i < K; ++i) {
        parts[i].Q = Big{from_mpz(chunks[i].Q), 0};
        parts[i].T = Big{from_mpz(chunks[i].T), 0};
        parts[i].tneg = mpz_sgn(chunks[i].T.get_mpz_t()) < 0;
        if (i + 1 < K) parts[i].P = Big{from_mpz(chunks[i].P), 0};
        chunks[i] = PQT();
    }
    const double t_bs = omp_get_wtime() - t;
    std::fprintf(stderr, "  binary splitting (%zu blocchi): %8.2f s\n", K, t_bs);
    std::fprintf(stderr, "     tempo CPU sommato sui thread (disponibile ~%.0f s):\n", t_bs * threads);
    std::fprintf(stderr, "     fattorizzazione termini %.1f s | liste %.1f s | costruzione g %.1f s | divisioni esatte %.1f s\n",
                 g_t_fact, g_t_lists, g_t_value, g_t_div);

    // il lavoro in parallelo deve essere finito prima di proseguire
    t = omp_get_wtime();
    side.join();
    std::fprintf(stderr, "  in parallelo: 1/sqrt(10005) + potenze di 10: %.2f s (attesa a fine binary splitting: %.2f s)\n",
                 t_side, omp_get_wtime() - t);

    // 2) unione dei blocchi (precisione troncata a Rp limb)
    t = omp_get_wtime();
    Part root = merge_all(std::move(parts), threads, Rp);
    release(root.P.m);
    if (root.tneg || root.T.m.empty()) {
        std::fprintf(stderr, "Errore interno: T non positivo.\n");
        return 1;
    }
    std::fprintf(stderr, "  unione dei blocchi:           %8.2f s   (livelli: %d con GMP in parallelo, %d con la NTT)\n",
                 omp_get_wtime() - t, g_merge_lv_gmp, g_merge_lv_ntt);

    // 3) pi = 33366675 * z * (Q/T),  con z = 2^7 / sqrt(10005)
    Big Qb = std::move(root.Q);
    trunc_big(Qb, W + 2);
    Big Tb = std::move(root.T);
    trunc_big(Tb, W + 2);

    t = omp_get_wtime();
    const Big QT = divide_km(Qb, Tb, W);
    std::fprintf(stderr, "  Q/T (Karp-Markstein):         %8.2f s\n", omp_get_wtime() - t);

    t = omp_get_wtime();
    Big pi = big_mul(QT, Zb, W + 2);
    pi.m = mul_small(pi.m, 33366675ULL);
    trunc_big(pi, W + 2);
    if (pi.e >= 0) {
        std::fprintf(stderr, "Errore interno: precisione insufficiente.\n");
        return 1;
    }
    const std::size_t fl = (std::size_t)(-pi.e);
    const Nat ipart = shift_down(pi.m, fl);
    if (ipart.size() != 1 || ipart[0] != 3) {
        std::fprintf(stderr, "Errore interno: la parte intera non e' 3.\n");
        return 1;
    }
    Nat F;
    if (fl >= L0) {
        F.assign(pi.m.begin() + (std::ptrdiff_t)(fl - L0), pi.m.begin() + (std::ptrdiff_t)fl);
    } else {
        F.assign(L0 - fl, 0);
        F.insert(F.end(), pi.m.begin(), pi.m.begin() + (std::ptrdiff_t)fl);
    }
    std::fprintf(stderr, "  prodotto finale:              %8.2f s\n", omp_get_wtime() - t);

    // 4) conversione in decimale (le potenze di 10 sono gia' pronte)
    t = omp_get_wtime();
    double t_top = 0, t_jobs = 0;
    std::size_t n_jobs = 0;
    const std::string frac = fraction_digits(F, D, threads, t_top, t_jobs, n_jobs);
    std::fprintf(stderr, "  conversione in decimale:      %8.2f s\n", omp_get_wtime() - t);
    std::fprintf(stderr, "     di cui: livelli alti (NTT, ripiegati) %.2f s | %zu blocchi in parallelo (GMP) %.2f s\n",
                 t_top, n_jobs, t_jobs);

    std::printf("Calcolo completato in %.2f s\n", omp_get_wtime() - t_start);

    if (verify) {
        if (digits > 100000000) {
            std::printf("Verifica saltata: oltre 100 milioni di cifre il metodo classico e' troppo pesante.\n");
        } else {
            std::printf("Verifica con il metodo classico di GMP...\n");
            const std::string ref = reference_digits(digits);
            std::size_t bad = digits;
            for (std::size_t i = 0; i < digits; ++i)
                if (ref[i] != frac[i]) { bad = i; break; }
            if (bad == digits) std::printf("VERIFICA OK: tutte le %zu cifre coincidono.\n", digits);
            else std::printf("VERIFICA FALLITA: prima cifra diversa in posizione %zu.\n", bad + 1);
        }
    }

    if (output) {
        FILE* f = std::fopen(output, "wb");
        if (!f) {
            std::fprintf(stderr, "Impossibile creare %s\n", output);
            return 1;
        }
        std::fputs("3.", f);
        std::fwrite(frac.data(), 1, digits, f);
        std::fputc('\n', f);
        std::fclose(f);
        std::printf("Salvato in %s\n", output);
    } else {
        const std::size_t h = std::min<std::size_t>(digits, 58);
        const std::size_t tl = std::min<std::size_t>(digits, 50);
        std::printf("3.%.*s ... %.*s\n", (int)h, frac.data(), (int)tl, frac.data() + (digits - tl));
    }
    return 0;
}