// Confronta la moltiplicazione NTT con quella di GMP: correttezza e velocita'.
// Uso: test_mul.exe [LIMB_MASSIMI]   (default 10 milioni di limb = ~190 milioni di cifre)
#include "bigmul.hpp"
#include <gmp.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static_assert(sizeof(mp_limb_t) == 8, "servono limb GMP a 64 bit");

int main(int argc, char** argv) {
    const std::size_t max_limbs = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 10000000;
    using clk = std::chrono::steady_clock;
    auto secs = [](clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); };

    std::printf("Thread: %d | SIMD: %s\n\n", omp_get_max_threads(), bigmul::simd_name());
    std::printf("%10s %14s %10s %10s %8s  %s\n", "limb", "cifre prod.", "GMP [s]", "NTT [s]", "GMP/NTT", "esito");

    gmp_randstate_t rs;
    gmp_randinit_default(rs);
    gmp_randseed_ui(rs, 12345);
    mpz_t a, b, c, d;
    mpz_inits(a, b, c, d, NULL);

    for (std::size_t n = 100; n <= max_limbs; n *= 10) {
        const mp_bitcnt_t bits = (mp_bitcnt_t)(64 * n);
        mpz_urandomb(a, rs, bits);
        mpz_urandomb(b, rs, bits);
        mpz_setbit(a, bits - 1); // forza esattamente n limb
        mpz_setbit(b, bits - 1);
        const std::size_t na = mpz_size(a), nb = mpz_size(b);

        auto t0 = clk::now();
        mpz_mul(c, a, b);
        const double tg = secs(t0);

        std::vector<bigmul::u64> out(na + nb);
        bigmul::stats = bigmul::Stats{};
        bigmul::t_cols = bigmul::t_rows = 0;
        t0 = clk::now();
        bigmul::mul((const bigmul::u64*)mpz_limbs_read(a), na,
                    (const bigmul::u64*)mpz_limbs_read(b), nb, out.data());
        const double tn = secs(t0);

        mp_limb_t* p = mpz_limbs_write(d, (mp_size_t)(na + nb));
        std::memcpy(p, out.data(), (na + nb) * sizeof(mp_limb_t));
        mpz_limbs_finish(d, (mp_size_t)(na + nb));
        const bool ok = mpz_cmp(c, d) == 0;

        const double digits = (double)(na + nb) * 64 * 0.30102999566;
        std::printf("%10zu %14.0f %10.3f %10.3f %8.2f  %s\n",
                    n, digits, tg, tn, tn > 0 ? tg / tn : 0.0, ok ? "OK" : "ERRATO");
        if (n >= 1000000) {
            const auto& s = bigmul::stats;
            std::printf("           fasi NTT: split %.3f | dirette %.3f | puntuale %.3f | inversa %.3f | riporti %.3f\n",
                        s.split, s.forward, s.pointwise, s.inverse, s.carry);
            std::printf("           di cui: colonne %.3f | righe+twiddle %.3f\n", bigmul::t_cols, bigmul::t_rows);
        }
        if (!ok) return 1;
    }
    mpz_clears(a, b, c, d, NULL);
    return 0;
}