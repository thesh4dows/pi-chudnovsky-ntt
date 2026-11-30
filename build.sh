#!/usr/bin/env bash
# Compila pi_ntt e il test della moltiplicazione.
# Funziona su Linux e nel terminale MSYS2 MINGW64 su Windows.
set -e
CXX="${CXX:-g++}"
CXXFLAGS="${CXXFLAGS:--O3 -march=native -fopenmp}"

echo "Compilo pi_ntt..."
$CXX $CXXFLAGS src/pi_ntt.cpp -o pi_ntt -lgmpxx -lgmp

echo "Compilo test_mul..."
$CXX $CXXFLAGS -Isrc tests/test_mul.cpp -o test_mul -lgmp

echo "Fatto. Prova:  ./pi_ntt 1000000 --verifica"