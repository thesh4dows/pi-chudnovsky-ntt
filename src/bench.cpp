// Banco di prova per bigmul::mul: correttezza (confronto modulo primi + scolastica) e tempi.
#include BIGMUL_HEADER
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <string>

using bigmul::u64;
using u128 = unsigned __int128;

static u64 mod_of(const u64* a, std::size_t n, u64 q) {
    const u64 r64 = (u64)(((u128)1 << 64) % q);
    u128 v = 0;
    for (std::size_t i = n; i-- > 0;) v = (u64)((v * r64 + a[i] % q) % q);
    return (u64)v;
}
static bool check(const std::vector<u64>& a, const std::vector<u64>& b, const std::vector<u64>& o) {
    for (u64 q : {2305843009213693951ULL, 4611686018427387847ULL, 1000000000000000003ULL}) {
        const u64 x = mod_of(a.data(), a.size(), q), y = mod_of(b.data(), b.size(), q);
        const u64 z = mod_of(o.data(), o.size(), q);
        if ((u64)((u128)x * y % q) != z) return false;
    }
    return true;
}

int main(int argc, char** argv) {
    std::mt19937_64 rng(12345);
    // 1) correttezza su molte dimensioni (anche sbilanciate, anche cifre tutte a 1)
    int bad = 0, tests = 0;
    std::vector<std::pair<std::size_t, std::size_t>> sz = {
        {48, 48}, {100, 77}, {1000, 999}, {4097, 300}, {5000, 5000}, {40000, 40000},
        {65536, 65536}, {100000, 37}, {123457, 98765}, {300000, 300000}, {1 << 20, 1 << 20},
        {1500000, 1200000}, {3000000, 3000000}};
    for (auto [na, nb] : sz) {
        for (int allones = 0; allones < 2; ++allones) {
            std::vector<u64> a(na), b(nb), o(na + nb), r;
            for (auto& x : a) x = allones ? ~u64(0) : rng();
            for (auto& x : b) x = allones ? ~u64(0) : rng();
            bigmul::mul(a.data(), na, b.data(), nb, o.data());
            bool ok = check(a, b, o);
            if (na * nb <= 30000000ULL) {
                r.resize(na + nb);
                bigmul::school_mul(a.data(), na, b.data(), nb, r.data());
                ok = ok && r == o;
            }
            // quadrato
            std::vector<u64> s(2 * na);
            bigmul::mul(a.data(), na, a.data(), na, s.data());
            ok = ok && check(a, a, s);
            ++tests;
            if (!ok) { ++bad; std::printf("ERRORE na=%zu nb=%zu allones=%d\n", na, nb, allones); }
        }
    }
    std::printf("correttezza: %d/%d ok\n", tests - bad, tests);
    if (bad) return 1;

    // 2) tempi
    std::vector<std::size_t> bench = {100000, 400000, 1000000, 3000000, 8000000};
    if (argc > 1) { bench.clear(); for (int i = 1; i < argc; ++i) bench.push_back(std::strtoull(argv[i], 0, 10)); }
    for (std::size_t n : bench) {
        std::vector<u64> a(n), b(n), o(2 * n);
        for (auto& x : a) x = rng();
        for (auto& x : b) x = rng();
        bigmul::mul(a.data(), n, b.data(), n, o.data());   // riscaldamento
        double best = 1e9, bestsq = 1e9;
        const int reps = n >= 3000000 ? 2 : 4;
        for (int r = 0; r < reps; ++r) {
            double t = omp_get_wtime();
            bigmul::mul(a.data(), n, b.data(), n, o.data());
            best = std::min(best, omp_get_wtime() - t);
            t = omp_get_wtime();
            bigmul::mul(a.data(), n, a.data(), n, o.data());
            bestsq = std::min(bestsq, omp_get_wtime() - t);
        }
        std::printf("limb %9zu x %9zu : prodotto %8.4f s | quadrato %8.4f s\n", n, n, best, bestsq);
    }
    return 0;
}