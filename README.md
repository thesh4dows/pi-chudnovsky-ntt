# π con Chudnovsky + NTT

Programma in C++ che calcola le cifre decimali di π con la formula di Chudnovsky.
Usa una moltiplicazione di interi enormi scritta da zero (NTT parallela e vettorizzata AVX2)
insieme a GMP, e funziona sia su **Windows** (tramite MSYS2) sia su **Linux**.

È un progetto didattico e sperimentale, ispirato alle tecniche di
[y-cruncher](https://www.numberworld.org/y-cruncher/). Per i record mondiali resta y-cruncher lo strumento di riferimento.

## Caratteristiche

- **Formula di Chudnovsky** con *binary splitting* parallelo (OpenMP).
- **Eliminazione dei fattori comuni** tra P e Q durante il binary splitting: i numeri vengono
  tenuti insieme alla loro fattorizzazione (ottenuta con un crivello) e semplificati a ogni unione,
  come nel programma `gmp-chudnovsky`. Q e T risultano più corti del 40–46%.
- **Moltiplicazione NTT propria** sul primo p = 2⁶⁴ − 2³² + 1: schema four-step, farfalle radix-4,
  lunghezze 2ᵏ, 3·2ᵏ e 5·2ᵏ, istruzioni AVX2 (con ripiego scalare se AVX2 non c'è).
- **Q/T con Karp–Markstein** e **1/√10005 con il metodo di Newton**, con riuso delle trasformate.
- **Precisione troncata** nelle unioni finali: si calcola solo quello che serve.
- **Conversione in decimale** divide et impera, con prodotti "ripiegati" ai livelli alti.
- **Nessun limite di GMP su Windows**: i numeri oltre ~4 miliardi di bit non passano mai da GMP.
- **Modalità di verifica** che confronta il risultato con il metodo classico, cifra per cifra.

## Prestazioni

Misurate su un AMD Zen 2 con 6 core / 12 thread, Windows, MSYS2:

| Cifre         | Programma GMP classico      | Questo programma |
|---------------|-----------------------------|------------------|
| 100 milioni   | 38,7 s                      | ~25–27 s         |
| 1 miliardo    | 698 s (solo su Linux/WSL)   | ~360 s           |

I tempi variano del 5–10% da un'esecuzione all'altra e dipendono molto dal processore e dalla memoria.

## Requisiti

- Un processore **x86-64** (AVX2 consigliato: Intel Haswell / AMD Zen o successivi).
- **g++** con supporto C++17 e **OpenMP**.
- La libreria **GMP** con i binding C++ (`gmpxx`).
- **RAM**: 100 milioni di cifre stanno comodamente in pochi GB. Per 1 miliardo il picco di memoria
  è di diversi GB: indicativamente sono consigliati 16 GB o più.
- **Disco**: il file di output occupa circa 1 byte per cifra (1 GB per 1 miliardo di cifre).

## Compilazione

### Windows (MSYS2)

1. Installa [MSYS2](https://www.msys2.org) e apri il terminale **MSYS2 MINGW64** dal menu Start
   (non "UCRT64" né "MSYS").
2. Aggiorna il sistema (se il terminale si chiude, riaprilo e ripeti il comando):
   ```bash
   pacman -Syu
   ```
3. Installa compilatore, GMP, OpenMP e git:
   ```bash
   pacman -S --needed mingw-w64-x86_64-gcc mingw-w64-x86_64-gmp mingw-w64-x86_64-libgomp git
   ```
4. Scarica il progetto e compila:
   ```bash
   git clone https://github.com/TUO_UTENTE/pi-chudnovsky-ntt.git
   cd pi-chudnovsky-ntt
   ./build.sh
   ```

Il programma compilato usa le DLL di MSYS2. Lancialo dal terminale MSYS2 MINGW64, oppure copia
accanto a `pi_ntt.exe` le DLL elencate da `ldd pi_ntt.exe | grep mingw64`
(si trovano in `C:\msys64\mingw64\bin`).

### Linux

Installa compilatore e GMP con il gestore di pacchetti della tua distribuzione:

```bash
# Debian / Ubuntu
sudo apt install g++ libgmp-dev git
# Fedora
sudo dnf install gcc-c++ gmp-devel git
# Arch Linux
sudo pacman -S gcc gmp git
```

Poi:
```bash
git clone https://github.com/TUO_UTENTE/pi-chudnovsky-ntt.git
cd pi-chudnovsky-ntt
chmod +x build.sh
./build.sh
```

Su Linux GMP non ha limiti di dimensione, e tutto funziona allo stesso modo.

### Compilazione manuale

Se preferisci non usare `build.sh`:
```bash
g++ -O3 -march=native -fopenmp src/pi_ntt.cpp -o pi_ntt -lgmpxx -lgmp
```

`-march=native` ottimizza per il processore della macchina su cui compili. Per un eseguibile
da usare su altri PC, sostituiscilo con `-mavx2` (o toglilo del tutto per la versione scalare).

## Uso

```
pi_ntt CIFRE [FILE_OUTPUT] [opzioni]
```

| Argomento / opzione | Significato |
|---|---|
| `CIFRE` | Numero di cifre decimali da calcolare (dopo la virgola). |
| `FILE_OUTPUT` | Se indicato, salva `3.` seguito dalle cifre in questo file. Altrimenti stampa l'inizio e la fine. |
| `--verifica` | Ricalcola le cifre con il metodo classico di GMP e le confronta una per una (fino a 100 milioni di cifre). |
| `--laterale=N` | Thread usati per calcolare 1/√10005 e le potenze di 10 in parallelo al binary splitting (default: thread/3). |
| `--conv=N` | In quanti pezzi dividere la conversione prima di passarla a GMP in parallelo (default: numero di thread). |
| `--soglia=X` | Toglie un fattore comune solo se vale almeno X volte la dimensione dei numeri (default 0 = sempre). Serve solo per esperimenti. |

Esempi:
```bash
./pi_ntt 1000000                      # 1 milione di cifre, stampa inizio e fine
./pi_ntt 100000000 --verifica         # 100 milioni, con verifica
./pi_ntt 1000000000 pi.txt            # 1 miliardo, salvato in pi.txt
./pi_ntt 1000000000 pi.txt 2>/dev/null   # senza le righe con i tempi delle fasi
```

Durante il calcolo il programma stampa, sul canale degli errori, i tempi di ogni fase.
Sono utili per capire dove va il tempo sul tuo PC.

## Verificare il risultato

- `--verifica` confronta il risultato con un calcolo indipendente (binary splitting classico,
  radice e divisione di GMP), cifra per cifra. È consigliato fino a 100 milioni di cifre.
- `test_mul` controlla la moltiplicazione NTT confrontandola con GMP su numeri casuali sempre più
  grandi, e ne misura la velocità:
  ```bash
  ./test_mul            # fino a 10 milioni di limb (~385 milioni di cifre di prodotto)
  ./test_mul 1000000    # fino a 1 milione di limb
  ```
- Oltre i 100 milioni di cifre, puoi confrontare due file prodotti con impostazioni diverse
  (ad esempio con e senza un'opzione) usando `cmp file1.txt file2.txt`.

## Come funziona

1. **Crivello.** Per ogni numero dispari fino a 6N si calcola il fattore primo più piccolo.
   Serve a fattorizzare istantaneamente ogni termine della serie.
2. **Binary splitting a blocchi (GMP).** I termini sono divisi in blocchi di circa 5 milioni
   ciascuno, calcolati in parallelo. A ogni unione si toglie il massimo comun divisore tra
   P_sinistra e Q_destra, ricavato confrontando le fattorizzazioni.
3. **In parallelo:** 1/√10005 (Newton) e le potenze di 10 per la conversione, che non dipendono dalla serie.
4. **Unione dei blocchi.** Quando le moltiplicazioni indipendenti sono tante si usa GMP, una per
   core; quando sono poche e enormi si usa la NTT su tutti i core. I numeri vengono troncati alla
   precisione che serve davvero.
5. **Q/T con Karp–Markstein.** Il reciproco di T si calcola a metà precisione; una sola correzione
   porta Q/T alla precisione piena.
6. **π = 33366675 · z · Q/T**, con z = 2⁷/√10005.
7. **Conversione in decimale**, divide et impera: moltiplicazioni enormi con la NTT ai livelli
   alti, poi tanti pezzi indipendenti con GMP in parallelo.

## Struttura del progetto

```
src/pi_ntt.cpp      programma principale
src/bigmul.hpp      moltiplicazione NTT (four-step, radix-4, AVX2)
tests/test_mul.cpp  verifica e benchmark della moltiplicazione contro GMP
build.sh            script di compilazione (Linux e MSYS2)
```

## Limiti noti

- Il limite pratico è la **RAM**: le trasformate NTT usano circa 4 volte la memoria dei numeri
  che moltiplicano.
- Il crivello e la fattorizzazione usano aritmetica a 32 bit: il programma è pensato per meno di
  ~10 miliardi di cifre.
- I parametri (dimensione dei blocchi, soglie, `--conv`) sono stati tarati su un processore Zen 2
  a 6 core. Su altre macchine i valori ottimali possono essere diversi.

## Riferimenti e ringraziamenti

- D. V. Chudnovsky e G. V. Chudnovsky, la formula per 1/π (1988).
- Il metodo del *binary splitting* per le serie ipergeometriche.
- `gmp-chudnovsky` di Hanhong Xue, per l'idea dell'eliminazione dei fattori comuni con il crivello.
- [y-cruncher](https://www.numberworld.org/y-cruncher/) di Alexander J. Yee, fonte di ispirazione per la NTT four-step e per molte delle tecniche usate.
- [GMP](https://gmplib.org/), la GNU Multiple Precision Arithmetic Library.

## Licenza

Il codice di questo progetto è distribuito con licenza MIT (vedi `LICENSE`).
Il programma usa la libreria GMP, distribuita con licenza GNU LGPL v3 / GNU GPL v2.