# C Code Optimization — One Matrix Pipeline, Three Implementations

A small numerical benchmark that solves the same dense linear-algebra problem three times —
unoptimized, hand-optimized, and with BLAS — and measures the gap in runtime, cache behaviour,
and instruction count.

For `N × N` matrices `A`, `B` and vector `x` (all `double`), the pipeline computes

```
C = B · Aᵀ
D = Cᵀ · A
repeat N times:  x ← C · (Cᵀ · x)
y = D · x
```

That is roughly `2N³` flops for each of `C` and `D`, plus `4N³` flops in the update loop.

## Implementations

| Variant | Source | Strategy |
|---|---|---|
| `tema3_neopt` | `src/solver_neopt.c` | Reference implementation. `N × N` arrays of row pointers, textbook `ijk` loops, temporaries allocated per call. |
| `tema3_opt_m` | `src/solver_opt.c` | Flat row-major buffers, precomputed transposes (`Aᵀ`, `Cᵀ`), `ikj` loop order so the inner loop walks memory sequentially, loop-invariant values hoisted into scalars (`B_ik`, `Ct_ik`), reused `x_work` buffer instead of reallocating. |
| `tema3_blas` | `src/solver_blas.c` | `cblas_dgemm` for `C` and `D`, `cblas_dgemv` for the update loop and the final product. Links against ATLAS. |

The harness (`src/main.c`), the shared header (`src/utils.h`), and the `Makefile` come from the
course skeleton and are marked "do not modify".

## Build

Dependencies: `gcc`, `make`, ATLAS, and optionally `valgrind`.

```bash
# Debian / Ubuntu
sudo apt install build-essential libatlas-base-dev valgrind
# Fedora / RHEL
sudo dnf install gcc make atlas-devel valgrind

cd src
make          # builds compare, tema3_neopt, tema3_opt_m, tema3_blas
```

The `Makefile` hardcodes `-L/usr/lib64/atlas -lsatlas`. If ATLAS lives elsewhere on your system
(e.g. `/usr/lib/x86_64-linux-gnu`), adjust `LIBDIRS`, or switch to OpenBLAS with `-lopenblas`.
Only `tema3_blas` needs the BLAS library; the other two targets build with plain `gcc`.

## Run

The program takes an input file describing the test cases:

```
5
200 42  out_200.bin
600 42  out_600.bin
800 42  out_800.bin
1000 42 out_1000.bin
1200 42 out_1200.bin
```

Format: `num_tests` on the first line, then one `N seed output_file` per line. Each run prints
the elapsed time to stdout and writes the resulting vector as raw doubles to `output_file`.

```bash
./tema3_neopt input.txt
# Run=./tema3_neopt: N=200: Time=0.143469
```

Inputs are generated in-process from `seed` (rows sum to 1), so no data files are stored in the
repository. Only the profiling logs under `cache/` and `memory/` are shipped.

## Verifying correctness

All three variants must agree within a tolerance. Compare the raw output files:

```bash
./compare out_200.bin out_200_opt.bin 1e-9
# ./compare out_200.bin out_200_opt.bin 1e-9 OK
```

## Results

Measured on a Haswell compute node (SLURM), `-O0 -march=native`, from `grafice/grafic`:

| N | neopt (s) | opt_m (s) | blas (s) | speedup opt_m | speedup blas |
|---:|---:|---:|---:|---:|---:|
| 200 | 0.143 | 0.101 | 0.0070 | 1.4× | 20.6× |
| 600 | 5.907 | 2.837 | 0.192 | 2.1× | 30.8× |
| 800 | 11.645 | 6.670 | 0.439 | 1.7× | 26.6× |
| 1000 | 26.493 | 13.199 | 0.849 | 2.0× | 31.2× |
| 1200 | 43.929 | 22.013 | 1.473 | 2.0× | 29.8× |

The hand-optimized version is roughly **2× faster** than the naive one; BLAS is roughly
**30× faster**, and its curve grows almost linearly on this range, as expected from a tuned
blocked implementation.

### Cachegrind (N = 400)

| Variant | I refs | D1 misses | D1 miss rate | LLd misses |
|---|---:|---:|---:|---:|
| neopt | 10.74 G | 142.5 M | 2.8 % | 83 K |
| opt_m | 7.74 G | 32.6 M | 0.8 % | 123 K |
| blas | 0.49 G | 17.5 M | 9.7 % | 140 K |

The optimized version cuts L1 data misses by ~77 % — the transposes and `ikj` ordering turn the
inner loop into a sequential read, so each cache line is used fully. BLAS executes ~22× fewer
instructions than the naive code while touching far less memory.

### Memcheck

All three binaries report **0 errors and 0 leaks** (`memory/*.memory`). Heap usage shows the
allocation difference clearly: 812 allocs for `neopt` (one per row), 14 for `opt_m`, 35 for `blas`.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Sources, `Makefile`, and the `compare` correctness checker |
| `cache/` | Cachegrind logs for the three variants (N = 400) |
| `memory/` | Valgrind Memcheck logs (leak checks) |
| `grafice/` | Timing runs and the plot (`grafic.png`) |
| `LLM/` | Prompts and answers used while developing, including the ATLAS linker error and Cachegrind interpretation |

## Notes

- `src/main.c`, `src/utils.h`, and `src/Makefile` are part of the course skeleton and should not
  be edited; keep changes in the `solver_*.c` files.
- The `-O0` flag is intentional: the assignment measures *source-level* optimization, not what the
  compiler does for you.
- `LLM/prompts` is documentation of AI-assisted debugging (GPT-4o/4.1). It is not needed to build
  or run anything.
- Timings are machine-dependent; reproduce them on your own hardware before drawing conclusions.
