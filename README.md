# Parallelised Inference in the Event Calculus — Code & Data Supplement

This supplement contains the code and data required to reproduce the empirical
evaluation of the paper *"Parallelised Inference in the Event Calculus"*. It
covers two experiments:

1. **Inertia evaluation** (Figures 3–6): parallel-scan evaluation of the Event
   Calculus (EC) inertia axiom ("Parallel-Scan") against a sequential baseline
   ("Serial-Scan") and against the linear-algebra core of the tensor-based
   frameworks Tensor-EC / Tensor-pEC, on synthetic and real data (CAVIAR
   activity recognition and Brest maritime monitoring), for both the Boolean
   and the probabilistic inertia axioms.
2. **Initiation/termination evaluation** (Section 5.2): KLay evaluation of the
   fluent initiation/termination d-DNNF circuits, over increasing timeline
   lengths.

## Repository layout

```
requirements.txt             Python dependencies for the inertia experiment.

code/
  inertia_eval/              Inertia-evaluation experiment (Figures 3–6).
    parallel-ec.py             Entry point: synthetic and real-data benchmark
                               sweeps (command-line interface; see below).
    inertia_scans.py           The inertia recurrence as sequential (lax.scan)
                               and parallel (lax.associative_scan) JAX scans,
                               for the Boolean semiring and the probabilistic
                               semiring in linear and log space.
    tensor_methods.py          Linear-solve baselines standing in for
                               Tensor-EC / Tensor-pEC: the bidiagonal
                               triangular system solved with scipy.sparse
                               (CPU) and, optionally, a dense JAX triangular
                               solve (CPU/GPU).
    synthetic_input_gen.py     Random well-formed initiation/termination
                               interval inputs (Boolean and probabilistic).
    real_data_helpers.py       Loading and slicing of the real initiation /
                               termination tensors (CAVIAR, Brest).
    benchmarking_helpers.py    Timing harness (warm-ups, repeats, time budget)
                               and table printing.
    config.py                  Global knobs: time budget per configuration
                               (TIME_BUDGET_S), floating dtype for the
                               probabilistic kernels (float32/float64).

  init_term_eval/           Initiation/termination experiment (Section 5.2).
    benchmark_scaling.py       Entry point: times KLay evaluation of each
                               fluent's matrix_B / matrix_C circuit over
                               increasing timeline lengths.
    klay_eval.py               KLay circuit construction, evaluation and
                               timing, with a pure-JAX interpreter fallback.
    user_verify.py             d-DNNF text-format parser and decomposability /
                               determinism checks.
    requirements.txt           Extra dependency for this experiment (KLay).

data/
  inertia_eval_input/
    real/                   Real initiation/termination tensors, one scipy
                            matrix per fluent/chunk: caviar_crisp/ and
                            brest_crisp/ (Boolean), caviar_prob/ and
                            maritime_prob/ (probabilistic). Input to the
                            real-data inertia sweeps (Figures 5–6).
  circuits/                 The fluent initiation/termination d-DNNF circuit
                            files (caviar/, maritime/) and manifest.json, used
                            by the initiation/termination experiment.
  prob_events/              Probabilistic event streams (CSV) from which the
                            real tensors and circuit leaves are derived. The
                            maritime stream is the first month of the Brest
                            dataset (see data/prob_events/maritime/README.md).
  klay_export/              Reference timing results reported in the paper
                            (scaling_results.csv).

results/                    Output directory for freshly generated results.
```

## Requirements

Python ≥ 3.10. Install the dependencies for the inertia experiment with:

```bash
pip install -r requirements.txt
```

This installs `numpy`, `scipy`, and `jax`. To reproduce the GPU columns,
install a CUDA-enabled JAX build instead of the default CPU wheel, e.g.:

```bash
pip install "jax[cuda12]"
```

All scripts also run CPU-only, in which case the GPU columns are skipped
automatically. The paper's experiments used JAX 0.10.0 on CUDA 12.9 and SciPy
1.17.1, on an Intel i9-13900KS (24 cores), 96 GB RAM, and an NVIDIA RTX 4090
(24 GB).

The initiation/termination experiment additionally needs KLay; from
`code/init_term_eval/` run:

```bash
pip install -r requirements.txt
```

which pulls in the top-level dependencies plus `klaycircuits` (import name
`klay`). Without it, `benchmark_scaling.py` falls back to a pure-JAX
interpreter of the same circuits and reports the backend as `jax-interp`
instead of `klay`; only `klay` numbers are comparable to the paper's.

## Reproducing the inertia experiment (Figures 3–6)

Run from `code/inertia_eval/`. Every sweep prints a table with one timing
column per method and device (`seq_cpu`, `par_cpu`, `seq_gpu`, `par_gpu`,
`tensorpec_scipy`, …), reporting mean ± std in milliseconds over 30 runs after
5 warm-up runs. Configurations exceeding the 10-second budget are terminated
early and skipped for larger timelines (adjustable with `--budget`).

### Synthetic sweeps (Figures 3 and 4)

Boolean inputs, for a number of constants `m` (flag `--c-values`; each value
yields `m²` FVPs) and timeline lengths `n` (flag `--n-values`):

```bash
python parallel-ec.py synthetic --kind boolean \
    --c-values 8 --n-values 2**10 2**12 2**14 2**16 2**18 2**20 2**22 2**24 \
    --max-bytes 2**31
```

Probabilistic inputs (linear space, recurrence (13) of the paper):

```bash
python parallel-ec.py synthetic --kind prob_nolog \
    --c-values 8 --n-values 2**10 2**12 2**14 2**16 2**18 2**20 2**22 \
    --max-bytes 2**31
```

Repeat with `--c-values 32` and `--c-values 128` for the other panels
(`--kind prob` runs the probabilistic scan in log space). `--max-bytes` skips
(n, m) pairs whose arrays would not fit in memory before allocating them.

### Real-data sweeps (Figures 5 and 6)

Boolean (crisp) inertia on CAVIAR and Brest:

```bash
python parallel-ec.py real --data ../../data/inertia_eval_input/real/caviar_crisp \
    --dataset-label caviar --kind boolean --chunk-selection largest

python parallel-ec.py real --data ../../data/inertia_eval_input/real/brest_crisp \
    --dataset-label brest --kind boolean --chunk-selection largest --max-bytes 2**31
```

Probabilistic inertia:

```bash
python parallel-ec.py real --data ../../data/inertia_eval_input/real/caviar_prob \
    --dataset-label caviar --kind prob_nolog --chunk-selection largest

python parallel-ec.py real --data ../../data/inertia_eval_input/real/maritime_prob \
    --dataset-label brest --kind prob_nolog --chunk-selection largest \
    --n-values 256 512 1024 2048 4096 8192 16384 32768 65536 131072
```

Each fluent/chunk is an independent timeline; `n` is swept only up to the
chunk's own time dimension. `--chunk-selection` accepts `largest` (default),
`all`, a chunk number, or a comma-separated list. When a solver baseline runs,
the parallel scan and the solver are verified to agree cell-for-cell (Boolean)
or within numerical tolerance (probabilistic) on the non-boundary columns.

### Full command-line reference

```bash
python parallel-ec.py --help
python parallel-ec.py synthetic --help
python parallel-ec.py real --help
```

Common flags: `--kind {boolean, prob_nolog, prob}`, `--n-values` (accepts
`2**k` notation), `--budget` (seconds per configuration), `--max-bytes`,
`--no-tensorpec-scipy` (drop the sparse solver baseline column), and
`--include-tensorpec-jax` (also time the dense JAX triangular solve on every
available device; O(M²) memory, small problems only).

## Reproducing the initiation/termination experiment (Section 5.2)

Run from `code/init_term_eval/` after installing that directory's
`requirements.txt`. `benchmark_scaling.py` times KLay evaluation of each
fluent's `matrix_B` / `matrix_C` d-DNNF circuit
(`data/circuits/<dataset>/`) over increasing timeline lengths `T`, on leaf
tensors built from the real probabilistic event streams
(`data/prob_events/<dataset>/`).

```bash
python benchmark_scaling.py --dataset maritime --header
python benchmark_scaling.py --dataset caviar   --header
```

Each run prints one row per timeline length and appends the results to
`results/scaling_results.csv` (`--output` to change the path, `--header` to
start a fresh file, `--t-list` to set the timeline lengths, e.g.
`--t-list 2**8 2**10 2**12`). The `backend` column reports `klay` when KLay is
installed and `jax-interp` for the fallback interpreter.

The reference timings reported in the paper are provided, unchanged, in
`data/klay_export/scaling_results.csv`; that file additionally carries the
published Tensor-pEC comparison columns (`tpec_mean_ms`, `tpec_std_ms`), which
this KLay-only benchmark no longer recomputes.

## Notes

* GPU timings require a CUDA-capable device; on a CPU-only machine the same
  commands produce the CPU columns.
* For very long probabilistic timelines, switch `PROB_DTYPE`/`NP_PROB` in
  `code/inertia_eval/config.py` to float64.
* `code/klay-ec.py` evaluates a single circuit text file directly, e.g.
  `python klay-ec.py ../data/circuits/circuit_example.txt`.
* This supplement is anonymised for review. Please do not distribute.
