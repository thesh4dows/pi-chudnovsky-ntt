# π with Chudnovsky + NTT

A C++ program that computes the decimal digits of π with the Chudnovsky formula.
It combines GMP with a big-integer multiplication written from scratch (a parallel,
AVX2-vectorized number-theoretic transform), and runs on both **Windows** (through MSYS2)
and **Linux**.

This is an educational and experimental project, inspired by the techniques of
[y-cruncher](https://www.numberworld.org/y-cruncher/). For world records, y-cruncher remains the reference tool.

## Features

- **Chudnovsky formula** with parallel *binary splitting* (OpenMP).
- **Common-factor removal** between P and Q during binary splitting: every number is kept
  together with its factorization (obtained from a sieve) and simplified at each merge,
  as in the `gmp-chudnovsky` program. Q and T end up 40–46% shorter.
- **Custom NTT multiplication with three 31-bit primes**
  (2113929217, 2013265921, 1811939329):
  - Montgomery arithmetic on 8 lanes at a time with AVX2, using the native 32×32→64-bit multiplier;
  - 32-bit digits, with the result rebuilt from the three residues via the Chinese remainder theorem (Garner);
  - four-step scheme, radix-4 butterflies, transform lengths 2ᵏ and 3·2ᵏ;
  - fused passes (digit splitting inside the column pass; forward rows, pointwise product and
    inverse rows in a single sweep) to save memory bandwidth;
  - scalar fallback if AVX2 is not available.
- **Very large products** (above ~50 million limbs) are split into pieces that reuse the transform
  of the other factor, or handled with Karatsuba.
- **Q/T with Karp–Markstein** and **1/√10005 with Newton's method**, reusing transforms.
- **Truncated precision** in the final merges: only what is actually needed gets computed.
- **Decimal conversion** by divide and conquer, with "wrapped" (cyclic) products at the top levels.
- **No GMP size limit on Windows**: numbers above ~4 billion bits never go through GMP.
- **Verification mode** that compares the result with the classic method, digit by digit.

## Performance

Measured on an AMD Zen 2 with 6 cores / 12 threads, Windows, MSYS2:

| Digits        | Classic GMP program         | Previous version (Goldilocks NTT) | This version (3-prime NTT) |
|---------------|-----------------------------|-----------------------------------|----------------------------|
| 20 million    | –                           | –                                 | ~3.2 s                     |
| 100 million   | 38.7 s                      | ~25–27 s                          | ~18–20 s                   |
| 1 billion     | 698 s (Linux/WSL only)      | ~360 s                            | not measured yet           |

Times vary by 5–10% between runs and depend heavily on the processor and memory.

On a single thread, the new multiplication computes a 3-million-limb product in about 1.0 s,
versus 3.0 s for the previous NTT and 1.4 s for GMP's `mpn_mul`.

## Requirements

- An **x86-64** processor (AVX2 recommended: Intel Haswell / AMD Zen or later).
- **g++** with C++17 and **OpenMP** support.
- The **GMP** library with its C++ bindings (`gmpxx`).
- **RAM**: 100 million digits fit comfortably in a few GB. For 1 billion digits the memory peak
  is several GB: 16 GB or more is recommended.
- **Disk**: the output file takes about 1 byte per digit (1 GB for 1 billion digits).

## Building

### Windows (MSYS2)

1. Install [MSYS2](https://www.msys2.org) and open the **MSYS2 MINGW64** terminal from the Start menu
   (not "UCRT64" or "MSYS").
2. Update the system (if the terminal closes, reopen it and run the command again):
   ```bash
   pacman -Syu
   ```
3. Install the compiler, GMP, OpenMP and git:
   ```bash
   pacman -S --needed mingw-w64-x86_64-gcc mingw-w64-x86_64-gmp mingw-w64-x86_64-libgomp git
   ```
4. Download the project and build it:
   ```bash
   git clone https://github.com/YOUR_USERNAME/pi-chudnovsky-ntt.git
   cd pi-chudnovsky-ntt
   ./build.sh
   ```

The compiled program uses the MSYS2 DLLs. Run it from the MSYS2 MINGW64 terminal, or copy
the DLLs listed by `ldd pi_ntt.exe | grep mingw64` next to `pi_ntt.exe`
(they are in `C:\msys64\mingw64\bin`). Alternatively, add `-static` when compiling.

### Linux

Install the compiler and GMP with your distribution's package manager:

```bash
# Debian / Ubuntu
sudo apt install g++ libgmp-dev git
# Fedora
sudo dnf install gcc-c++ gmp-devel git
# Arch Linux
sudo pacman -S gcc gmp git
```

Then:
```bash
git clone https://github.com/YOUR_USERNAME/pi-chudnovsky-ntt.git
cd pi-chudnovsky-ntt
chmod +x build.sh
./build.sh
```

On Linux GMP has no size limits, and everything works the same way.

### Manual build

If you prefer not to use `build.sh`:
```bash
g++ -O3 -march=native -fopenmp -std=c++17 src/pi_ntt.cpp -o pi_ntt -lgmpxx -lgmp
```

`-march=native` optimizes for the processor of the machine you compile on. For an executable
meant to run on other PCs, replace it with `-mavx2` (or remove it entirely for the scalar version).

The first line printed by the program shows the SIMD mode in use: it should read
`SIMD: AVX2 (3 primi da 31 bit)`. If it says `scalare`, AVX2 is not enabled: rebuild with
`-march=native` or `-mavx2`.

## Usage

```
pi_ntt DIGITS [OUTPUT_FILE] [options]
```

The first argument that is not an option is the number of digits; the second, if present,
is the output file. Options can appear in any order. The option names are in Italian, as
in the program.

In the MSYS2 / Linux shell, programs in the current folder are started with `./`
(for example `./pi_ntt.exe 1000000`).

### Arguments and options

| Argument / option | Default | Description |
|---|---|---|
| `DIGITS` | 1000000 | Number of decimal digits to compute (after the decimal point). |
| `OUTPUT_FILE` | none | If given, writes `3.` followed by the digits to this file. Otherwise only the first 58 and last 50 digits are printed. |
| `--verifica` | off | After the computation, recomputes the digits with the classic GMP method (independent binary splitting, GMP square root and division) and compares them one by one. Skipped above 100 million digits, where it would be too slow. |
| `--blocco=N` | 1000000 | Number of series terms per binary-splitting block. Blocks are computed in parallel with GMP; the levels above them are merged with truncated precision (and the NTT for large products). Smaller blocks keep more threads busy but lose some common-factor removal between blocks. Each term gives about 14.18 digits. |
| `--unione=R` | 6 | Block merge strategy. At each merge level the program chooses between GMP in parallel (one product per thread) and the NTT (one product at a time, on all threads). R is how many times faster the NTT on all threads is assumed to be than GMP on one thread; the NTT is chosen when its estimated time is lower and the products are large. `--unione=0` always uses GMP in parallel when there are enough products (the previous behaviour). |
| `--laterale=N` | threads / 3 | Threads used to compute 1/√10005 and the powers of 10 for the decimal conversion, in parallel with the binary splitting. |
| `--conv=N` | 2 × threads | Number of pieces the decimal conversion is split into before handing them to GMP in parallel (the top levels use the NTT). |
| `--soglia=X` | 0 | Removes a common factor only if its size is at least X times the size of the two numbers involved (0 = always remove). For experiments only. |

### Number of threads

The program uses all available threads (OpenMP). To change that, set `OMP_NUM_THREADS` before running it:

```bash
export OMP_NUM_THREADS=8          # MSYS2 / Linux shell
set OMP_NUM_THREADS=8             # Windows Command Prompt
$env:OMP_NUM_THREADS=8            # PowerShell
```

### Examples

```bash
./pi_ntt 1000000                          # 1 million digits, prints the first and last digits
./pi_ntt 20000000 --verifica              # 20 million digits, with verification
./pi_ntt 100000000 pi.txt                 # 100 million digits, saved to pi.txt
./pi_ntt 100000000 --blocco=500000        # 100 million digits with smaller blocks (16 instead of 8)
./pi_ntt 100000000 --unione=0             # previous merge strategy, for comparison
./pi_ntt 1000000000 pi.txt                # 1 billion digits, saved to pi.txt
./pi_ntt 1000000000 pi.txt 2>/dev/null    # without the per-phase timing lines
```

### Program output

- On **standard output**: the parameters (digits, threads, SIMD mode), the total time, the
  verification result and either the start and end of the digits or the name of the saved file.
- On **standard error**: the time of each phase (sieve, binary splitting, block merge,
  Q/T, final product, decimal conversion) with some details: CPU time spent on common-factor
  removal, how many merge levels used GMP or the NTT, and how the conversion time is split.
  These lines help you see where the time goes on your PC and tune the options.

## Verifying the result

- `--verifica` compares the result with an independent computation, digit by digit.
  It is recommended up to 100 million digits.
- `test_mul` checks the NTT multiplication against GMP on increasingly large random numbers,
  and measures its speed:
  ```bash
  ./test_mul            # up to 10 million limbs (~385 million digits of product)
  ./test_mul 1000000    # up to 1 million limbs
  ```
- Beyond 100 million digits, you can compare two files produced with different settings
  (for example with and without an option) with `cmp file1.txt file2.txt`.

## Tuning

The defaults were tuned on a 6-core Zen 2. On a different machine:

1. Run the size you care about a few times with different `--blocco` values
   (for example 2000000, 1000000, 500000) and keep the fastest.
   Run each setting at least twice: times vary between runs.
2. Look at the "binary splitting" and "unione dei blocchi" lines: smaller blocks move time
   from the first to the second; what matters is their sum.
3. Optionally compare `--unione=0`, the default and `--unione=10`.

## How it works

1. **Sieve.** For every odd number up to 6N, the smallest prime factor is stored.
   This makes factoring every term of the series instantaneous.
2. **Block binary splitting (GMP).** The terms are split into blocks (1 million terms each by
   default, see `--blocco`), computed in parallel. At each merge the greatest common divisor
   between P_left and Q_right is removed, derived by comparing the factorizations.
3. **In parallel:** 1/√10005 (Newton) and the powers of 10 for the conversion, which do not depend on the series.
4. **Block merge.** Numbers are truncated to the precision that is actually needed. At each level
   the program estimates whether it is faster to run many GMP products in parallel (one per core)
   or the NTT on all cores, one product at a time (see `--unione`).
5. **Q/T with Karp–Markstein.** The reciprocal of T is computed at half precision; a single correction
   brings Q/T to full precision.
6. **π = 33366675 · z · Q/T**, with z = 2⁷/√10005.
7. **Decimal conversion**, divide and conquer: huge multiplications with the NTT at the top
   levels, then many independent pieces with GMP in parallel.

### The NTT multiplication

AVX2 has no 64×64-bit multiplication, so the previous version (a single 64-bit prime,
p = 2⁶⁴ − 2³² + 1) needed about 45 instructions for 4 modular products and used only 16 useful
bits per 64-bit element. The current version uses three primes below 2³¹ with Montgomery
reduction: about 14 instructions for 8 products, and 32-bit digits. Each product is computed
modulo the three primes and the exact coefficients (below 2⁹³) are rebuilt with the Chinese
remainder theorem.

The transforms use the four-step scheme: columns in batches of 16 (one cache line per row),
then contiguous rows. The last three levels of each row are done on transposed 8×8 blocks, so
every butterfly stays vectorized; the order of the frequencies does not matter, because the
forward and inverse transforms are consistent with each other. Twiddle tables are kept in
Montgomery form with w·p⁻¹ precomputed, and cached between calls.

## Project structure

```
src/pi_ntt.cpp      main program
src/bigmul.hpp      NTT multiplication (three 31-bit primes, four-step, radix-4, AVX2)
tests/test_mul.cpp  verification and benchmark of the multiplication against GMP
build.sh            build script (Linux and MSYS2)
```

## Known limitations

- The practical limit is **RAM**: an NTT product uses roughly 4–6 times the memory of its result.
- The sieve and the factorization use 32-bit arithmetic: the program is meant for fewer than
  ~10 billion digits.
- A single convolution handles products up to ~50 million limbs (about 480 million digits of π
  for the largest products). Beyond that, products are split into pieces, which still works but is
  less efficient.
- The parameters (block size, thresholds, `--conv`, `--unione`) were tuned on a 6-core Zen 2
  processor. On other machines the best values may differ.

## References and acknowledgements

- D. V. Chudnovsky and G. V. Chudnovsky, the formula for 1/π (1988).
- The *binary splitting* method for hypergeometric series.
- `gmp-chudnovsky` by Hanhong Xue, for the idea of removing common factors with a sieve.
- [y-cruncher](https://www.numberworld.org/y-cruncher/) by Alexander J. Yee, the inspiration for the four-step NTT and many of the techniques used.
- P. L. Montgomery, "Modular multiplication without trial division" (1985), for the modular reduction used in the NTT.
- [GMP](https://gmplib.org/), the GNU Multiple Precision Arithmetic Library.

## License

The code of this project is distributed under the MIT license (see `LICENSE`).
The program uses the GMP library, distributed under the GNU LGPL v3 / GNU GPL v2.
