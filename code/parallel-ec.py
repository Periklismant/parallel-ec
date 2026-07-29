"""
Parallel-scan inference for the Event Calculus inertia axiom, in JAX.

The inertia recurrence  h[t] = f_{(a_t, b_t)}(h[t-1])  with
    f_{(a, b)}(x) = add(mult(a, x), b)
is solved either sequentially (lax.scan, span O(N)) or by parallel-scan
(lax.associative_scan, span O(log N)). 
associative_scan returns the inclusive scan [c_1, c_1 o c_2, ..., c_1 o ... o c_N]; 
we obtain every (a*_t, b*_t) in one call and then apply f_{(a*_t, b*_t)} to h[0] elementwise.

Two axes of variation, and nothing else:

  * Semiring
      BOOL : ({0,1}, AND, OR)   -- the deterministic inertia axiom (eq. 7)
      PROB_NOLOG : (R,     *,   +)    -- the probabilistic inertia axiom (eq. 13)
      PROB  : (R,  +, logaddexp) -- the probabilistic axiom in log space
  * Algorithm
      parallel=False : sequential reference (lax.scan)
      parallel=True  : parallel-scan       (lax.associative_scan)

Shape is NOT an axis. Time is always the leading axis; the trailing shape is
free. (N,) models one fluent-value pair; (N, C, C) models C^2 independent FVPs
evaluated in parallel. The same code path serves both, because every operator
broadcasts elementwise and the boundary shift is along axis 0.

Operand-order convention: the later element sits on the LEFT of the composition,
    (a*_t, b*_t) = (a_t, b_t) o (a*_{t-1}, b*_{t-1}),
and associative_scan calls fn(earlier, later), so the callback returns
later o earlier.

BASELINE. The tensor-based baselines (Tensor-EC / Tensor-pEC) are compared
through their essential linear-algebra core -- the bidiagonal triangular solve
of `tensorpec_scipy` (CPU, scipy.sparse) -- rather than by importing the full frameworks.
This isolates the inertia solve from framework/object overhead, so the scan-vs-tensor comparison
is like-for-like. See the "Linear-solve baselines" section below.
"""

from __future__ import annotations

import functools
import math
import time
import os
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
import numpy as np
from inertia_scans import *
from tensor_methods import *
from benchmarking_helpers import *
from real_data_helpers import *

# Floating dtype for the probabilistic kernels. For very long windows, switch to
# float64 (and call jax.config.update("jax_enable_x64", True) before any array op).
_PROB_DTYPE = jnp.float32


def run_sweep(kind, C_values, N_values, budget=TIME_BUDGET_S, max_bytes=None, seed=0,
              include_tensorpec_scipy=None, include_tensorpec_jax=False, save_inputs_dir=None):
    """Sweep all available {CPU, GPU} x {sequential, parallel} scan configurations
    against the linear-solve baseline(s).

    kind:      "boolean", "prob_nolog", or "prob".
    budget:    per-configuration time cap in seconds (see _bench); larger N at the
               same C are skipped once a configuration exceeds it.
    max_bytes: if set, (N, C) pairs whose scan arrays would not fit are skipped
               before allocation. Also caps the dense tensorpec_jax solver matrix
               (M*M float32, M = C*C*N), so the dense baseline drops out well
               before the sparse scans do.
    include_tensorpec_scipy: include the tensorpec_scipy baseline column ("tensorpec_scipy",
                             CPU sparse). Default True (tensorpec_scipy is always present).
    include_tensorpec_jax: also include the dense tensorpec_jax baseline on every
                             available device ("tensorpec_jax_cpu", "tensorpec_jax_gpu").
                             Default False: dense O(M^2) memory, only small M.

    Returns the list of result rows; each row maps a column key like "seq_gpu" or
    "tensorpec_scipy" to a Timing (or None if skipped)."""
    if kind == "boolean":
        seq = functools.partial(boolean_ec, parallel=False)
        par = functools.partial(boolean_ec, parallel=True)
        bytes_per_elem = 1
        method = "crisp"
    elif kind == "prob_nolog":
        seq = functools.partial(prob_nolog_ec, parallel=False)
        par = functools.partial(prob_nolog_ec, parallel=True)
        bytes_per_elem = 4
        method = "prob"
    elif kind == "prob":
        seq = functools.partial(prob_ec, parallel=False)
        par = functools.partial(prob_ec, parallel=True)
        bytes_per_elem = 4
        method = "prob"
    else:
        raise ValueError(kind)

    # Backward-compatible flag: the solver stands in for Tensor-EC and Tensor-pEC.
    if include_tensorpec_scipy is None:
        include_tensorpec_scipy = True   # solver baseline is on by default (scipy always available)

    is_prob = kind in ("prob_nolog", "prob")

    # When any solver baseline participates, feed every method well-formed
    # interval data so the scan and the solve compute the same holdsAt (the scans
    # are data-independent, so their timings are unaffected by the switch).
    make_inputs = random_prob_interval_inputs if is_prob else random_interval_inputs

    def scan_fits(N, C):
        return max_bytes is None or N * C * C * bytes_per_elem * 2 <= max_bytes

    def dense_fits(N, C):
        M = C * C * N
        return max_bytes is None or M * M * 4 <= max_bytes

    # (algorithm label, device label, device, fn) for every available device.
    configs = []
    for dev_label, dev in (("cpu", _device("cpu")), ("gpu", _device("gpu"))):
        if dev is None:
            print(f"[info] no {dev_label} backend; skipping {dev_label} columns")
            continue
        configs.append(("seq", dev_label, dev, seq))
        configs.append(("par", dev_label, dev, par))

    col_keys = [f"{a}_{d}" for (a, d, _, _) in configs]
    if include_tensorpec_scipy:
        col_keys.append("tensorpec_scipy")                    # CPU scipy sparse solve
    jax_solve_devs = []
    if include_tensorpec_jax:
        for dev_label, dev in (("cpu", _device("cpu")), ("gpu", _device("gpu"))):
            if dev is not None:
                jax_solve_devs.append((dev_label, dev))
                col_keys.append(f"tensorpec_jax_{dev_label}")  # dense jax solve

    print(f"\n=== {kind} sweep (budget {budget}s/config) ===")
    if include_tensorpec_scipy:
        print("[tensorpec_scipy] timing tensorpec_scipy (bidiagonal "
              "spsolve_triangular, CPU/scipy); inputs are well-formed intervals so "
              "every method computes the identical holdsAt.")
    if include_tensorpec_jax:
        print("[tensorpec_jax_*] timing tensorpec_jax (DENSE triangular "
              "solve); O(M^2) memory, so it drops out for large M.")
    _print_header(col_keys)

    def solver_BC(inputs):
        """(matrix_B_rt, matrix_C_rt) for this kind, query boundary forced."""
        if is_prob:
            B, C = _solver_BC_prob_synth(*inputs)
        else:
            B, C = _solver_BC_boolean_synth(*inputs)
        return _force_query_boundary(B, C)

    rows = []
    for C in C_values:
        skipped = set()  # (algo, device)/baseline keys that blew the budget at this C
        for N in N_values:
            if not scan_fits(N, C):
                continue                        # too large to allocate; skip
            inputs = make_inputs(N, C, seed)
            if save_inputs_dir is not None:
                _save_inputs(kind, inputs, N, C, save_inputs_dir)
            row = {"N": N, "C": C}

            # --- scan columns (seq/par x cpu/gpu) ---
            for algo, dev_label, dev, fn in configs:
                key = f"{algo}_{dev_label}"
                if key in skipped:
                    row[key] = None
                    continue
                dev_inputs = []
                for arr in inputs:
                    d = jax.device_put(arr, dev)
                    d.block_until_ready()       # finish transfer BEFORE timing
                    dev_inputs.append(d)
                dt = _bench(fn, *dev_inputs, budget=budget)
                if math.isinf(dt.mean):
                    skipped.add(key)            # skip larger N for this config
                    row[key] = None
                else:
                    row[key] = dt

            # --- scipy_solver baseline (built outside the timed region) ---
            if include_tensorpec_scipy:
                tensor_label = "tensorpec_scipy"
                if tensor_label in skipped:
                    row[tensor_label] = None
                else:
                    Bf, Cf = solver_BC(inputs)
                    try:
                        runner = _scipy_solve_runner(Bf, Cf, method)
                        dt = _bench_callable(runner, budget=budget)
                        if math.isinf(dt.mean):
                            skipped.add(tensor_label)
                            row[tensor_label] = "TIME"
                            print(f"[{tensor_label}] N={N} C={C}: exceeded {budget}s; skipping larger N")
                        else:
                            row[tensor_label] = dt
                    except (RuntimeError, MemoryError) as e:
                        skipped.add(tensor_label)
                        row[tensor_label] = "OOM"
                        print(f"[{tensor_label}] N={N} C={C}: {type(e).__name__} ({e}); skipping larger N")

            # --- dense tensorpec_jax baseline on each device ---
            for dev_label, dev in jax_solve_devs:
                key = f"tensorpec_jax_{dev_label}"
                if key in skipped:
                    row[key] = None
                    continue
                if not dense_fits(N, C):
                    row[key] = None             # dense (M,M) too large; leave blank
                    continue
                Bf, Cf = solver_BC(inputs)
                try:
                    runner = _jax_solve_runner(Bf, Cf, method, dev)
                    dt = _bench_callable(runner, budget=budget, block=True)
                    if math.isinf(dt.mean):
                        skipped.add(key)
                        row[key] = "TIME"
                        print(f"[{key}] N={N} C={C}: exceeded {budget}s; skipping larger N")
                    else:
                        row[key] = dt
                except (RuntimeError, MemoryError) as e:
                    skipped.add(key)
                    row[key] = "OOM"
                    print(f"[{key}] N={N} C={C}: {type(e).__name__} ({e}); skipping larger N")

            rows.append(row)
            _print_row(row, col_keys)
        print()
    return rows


def run_real_sweep(npz_path, dataset_label="real", kind="boolean", fluents=None,
                   arities=None, chunk_selection="largest", n_values=None, n_steps=5,
                   budget=TIME_BUDGET_S, max_bytes=None, include_solver=None,
                   include_solver_jax=False, include_tensorec=None, check_correctness=True):
    """Benchmark {seq, par} x {CPU, GPU} JAX scans + the linear-solve
    baseline on REAL data.

    kind:  "boolean" -> crisp {0,1} data, boolean_ec scans vs scipy_solver;
           "prob_nolog" -> probabilistic data in linear space, prob_nolog_ec vs
           scipy_solver; "prob" -> same data, scan in LOG space (prob_ec, output
           exponentiated for the check) vs scipy_solver.
    chunk_selection: "largest" (most FVP rows), "all", or an int / iterable of
           chunk numbers.
    n_values: explicit timeline lengths, each clamped to the chunk's time
           dimension; default auto-picks powers of two.
    include_solver:     scipy_solver baseline column ("solve_scipy"). Default True.
    include_solver_jax: also the dense tensor_jax baseline ("solve_jax_cpu/gpu").
    include_tensorec:   DEPRECATED alias -- if given, it sets include_solver.
    check_correctness:  verify the parallel scan and the solver agree on columns
           0..N-2 of each benchmarked (chunk, N) (the last column is a forced
           query boundary). exact for boolean, np.allclose for the prob kinds."""
    if kind not in _REAL_KINDS:
        raise ValueError(f"kind must be one of {_REAL_KINDS}, got {kind!r}")
    is_prob = kind != "boolean"
    method = "crisp" if kind == "boolean" else "prob"

    _EC = {"boolean": boolean_ec, "prob_nolog": prob_nolog_ec, "prob": prob_ec}[kind]
    seq = functools.partial(_EC, parallel=False)
    par = functools.partial(_EC, parallel=True)

    # The solver stands in for Tensor-EC (crisp) / Tensor-pEC (prob).
    if include_solver is None:
        include_solver = (include_tensorec is None) or bool(include_tensorec)

    # (algorithm label, device label, device, fn) for every available device.
    configs = []
    for dev_label, dev in (("cpu", _device("cpu")), ("gpu", _device("gpu"))):
        if dev is None:
            print(f"[info] no {dev_label} backend; skipping {dev_label} columns")
            continue
        configs.append(("seq", dev_label, dev, seq))
        configs.append(("par", dev_label, dev, par))
    col_keys = [f"{a}_{d}" for (a, d, _, _) in configs]
    if include_solver:
        col_keys.append("solve_scipy")
    jax_solve_devs = []
    if include_solver_jax:
        for dev_label, dev in (("cpu", _device("cpu")), ("gpu", _device("gpu"))):
            if dev is not None:
                jax_solve_devs.append((dev_label, dev))
                col_keys.append(f"solve_jax_{dev_label}")

    bytes_per_elem = (np.dtype(_NP_PROB).itemsize if is_prob else 1)
    copy_factor = (12 if is_prob else 8)
    def scan_fits(N, n_rows):
        return max_bytes is None or N * n_rows * bytes_per_elem * copy_factor <= max_bytes
    def dense_fits(N, n_rows):
        M = n_rows * N
        return max_bytes is None or M * M * 4 <= max_bytes

    chunks = load_real_chunks(npz_path, kind=kind, fluents=fluents, arities=arities)
    if not chunks:
        print(f"[warn] no usable (initiation, termination) chunks found in {npz_path}")
        return []

    by_fluent = {}
    for c in chunks:
        by_fluent.setdefault(c.fluent, []).append(c)

    def select(cs):
        if chunk_selection == "all":
            return cs
        if chunk_selection == "largest":
            return [max(cs, key=lambda c: (c.n_rows, -c.chunk))]
        if isinstance(chunk_selection, int):
            return [c for c in cs if c.chunk == chunk_selection]
        wanted = set(chunk_selection)
        return [c for c in cs if c.chunk in wanted]

    def baseline_BC(c, N):
        """Sliced, query-boundary-forced (matrix_B, matrix_C) for this chunk (kept
        sparse when the source is sparse)."""
        if is_prob:
            B, C = c.matrix_B_rt[:, :N], c.matrix_C_rt[:, :N]
        else:
            B, C = c.init_rt[:, :N], c.term_rt[:, :N]
        return _force_query_boundary(B, C)

    axiom = "probabilistic" if is_prob else "Boolean"
    print(f"\n=== {dataset_label} real-data {axiom} inertia sweep "
          f"(kind={kind}, budget {budget}s/config) ===")
    print(f"file: {npz_path}")
    if include_solver:
        space = "linear sparse solve" if is_prob else "crisp sparse solve"
        print(f"[tensorpec_scipy] timing the tensorpec_scipy ({space}, CPU/scipy) "
              "on the real initiation/termination tensors, query boundary forced.")
    if include_solver_jax:
        print("[tensor_jax_*] timing tensor_jax (DENSE); drops out for large M.")
    if check_correctness and include_solver:
        how = "within tolerance (np.allclose)" if is_prob else "cell-for-cell"
        print(f"[check] verifying the parallel scan and scipy_solver agree {how} on "
              "columns 0..N-2 (the last column is a forced query boundary).")

    rows_out = []
    for fluent in sorted(by_fluent):
        for c in select(by_fluent[fluent]):
            Ns = ([n for n in n_values if 4 <= n <= c.N] if n_values is not None
                  else _auto_n_values(c.N, n_steps=n_steps))
            if not Ns:
                print(f"[info] fluent={fluent} chunk={c.chunk:02d}: no N in range for "
                      f"N_max={c.N}; skipping")
                continue
            if is_prob:
                nnz_msg = f"matrix_B_nnz={_nnz(c.matrix_B_rt)}  matrix_C_nnz={_nnz(c.matrix_C_rt)}"
            else:
                nnz_msg = f"init_nnz={_nnz(c.init_rt)}  term_nnz={_nnz(c.term_rt)}"
            print(f"\n-- fluent={fluent}  chunk={c.chunk:02d}  ndim={c.ndim}  dim1={c.dim1}  "
                  f"rows(FVPs)={c.n_rows}  N_max={c.N}  {nnz_msg} --")
            _print_real_header(col_keys)

            skipped = set()
            for N in Ns:
                if not scan_fits(N, c.n_rows):
                    continue
                inputs = (_real_scan_inputs_prob(c.matrix_B_rt, c.matrix_C_rt, N) if is_prob
                          else _real_scan_inputs(c.init_rt, c.term_rt, N))
                row = {"N": N, "rows": c.n_rows}

                for algo, dev_label, dev, fn in configs:
                    key = f"{algo}_{dev_label}"
                    if key in skipped:
                        row[key] = None
                        continue
                    dev_inputs = []
                    for arr in inputs:
                        d = jax.device_put(arr, dev)
                        d.block_until_ready()
                        dev_inputs.append(d)
                    dt = _bench(fn, *dev_inputs, budget=budget)
                    if math.isinf(dt.mean):
                        skipped.add(key)
                        row[key] = None
                    else:
                        row[key] = dt

                # scipy_solver baseline (system built outside the timed region).
                if include_solver:
                    if "solve_scipy" in skipped:
                        row["solve_scipy"] = None
                    else:
                        try:
                            Bf, Cf = baseline_BC(c, N)
                            runner = _scipy_solve_runner(Bf, Cf, method)
                            dt = _bench_callable(runner, budget=budget)
                            if math.isinf(dt.mean):
                                skipped.add("solve_scipy")
                                row["solve_scipy"] = "TIME"
                                print(f"[solve_scipy] N={N}: exceeded {budget}s; skipping larger N")
                            else:
                                row["solve_scipy"] = dt
                        except (RuntimeError, MemoryError) as e:
                            skipped.add("solve_scipy")
                            row["solve_scipy"] = "OOM"
                            print(f"[solve_scipy] N={N}: {type(e).__name__} ({e}); skipping larger N")

                # dense tensor_jax baseline on each device.
                for dev_label, dev in jax_solve_devs:
                    key = f"solve_jax_{dev_label}"
                    if key in skipped:
                        row[key] = None
                        continue
                    if not dense_fits(N, c.n_rows):
                        row[key] = None
                        continue
                    try:
                        Bf, Cf = baseline_BC(c, N)
                        runner = _jax_solve_runner(Bf, Cf, method, dev)
                        dt = _bench_callable(runner, budget=budget, block=True)
                        if math.isinf(dt.mean):
                            skipped.add(key)
                            row[key] = "TIME"
                            print(f"[{key}] N={N}: exceeded {budget}s; skipping larger N")
                        else:
                            row[key] = dt
                    except (RuntimeError, MemoryError) as e:
                        skipped.add(key)
                        row[key] = "OOM"
                        print(f"[{key}] N={N}: {type(e).__name__} ({e}); skipping larger N")

                if check_correctness and include_solver and "solve_scipy" not in skipped:
                    par_h = np.asarray(_EC(*inputs, parallel=True))               # (N, rows)
                    Bf, Cf = baseline_BC(c, N)
                    ref = scipy_solver(Bf, Cf, method)                            # (rows, N)
                    if is_prob:
                        ph = np.exp(par_h) if kind == "prob" else par_h
                        a, b = ph.T[:, :-1], ref[:, :-1]                          # drop forced boundary
                        if not np.allclose(a, b, rtol=1e-3, atol=1e-5):
                            md = float(np.max(np.abs(a - b)))
                            print(f"[check] WARNING fluent={fluent} chunk={c.chunk:02d} N={N}: "
                                  f"scan vs solver max|delta|={md:.2e} exceeds tol")
                    else:
                        a = par_h.T[:, :-1]
                        b = (ref[:, :-1] > 0.5)
                        if not np.array_equal(a, b):
                            n_diff = int((a != b).sum())
                            print(f"[check] WARNING fluent={fluent} chunk={c.chunk:02d} N={N}: "
                                  f"scan vs solver differ in {n_diff}/{a.size} cells")

                rows_out.append({"fluent": fluent, "chunk": c.chunk, **row})
                _print_real_row(row, col_keys)
        print()
    return rows_out


def run_caviar_real_sweep(data_dir=None, **kwargs):
    """Convenience: locate the caviar_crisp dataset and run_real_sweep on it."""
    path = _locate_real_npz("caviar_crisp", data_dir=data_dir)
    if path is None:
        raise FileNotFoundError(
            "caviar_crisp not found (looked for a caviar_crisp/ directory or "
            "caviar_crisp.npz); pass data_dir=... or set REAL_DATA_DIR")
    return run_real_sweep(path, dataset_label="caviar", **kwargs)


def run_brest_real_sweep(data_dir=None, **kwargs):
    """Convenience: locate the brest_crisp dataset and run_real_sweep on it.

    BREST is large (1102 x ~1.05M per matrix): the dense JAX scans only run at
    truncated N (bound with max_bytes); the sparse scipy_solver column can take
    larger N. BREST stores -1 as well as 1 and has boundary events, so the boolean
    scan reads any nonzero as an event and the cell-exact check may flag interior
    boundary cells (set check_correctness=False to silence it)."""
    path = _locate_real_npz("brest_crisp", data_dir=data_dir)
    if path is None:
        raise FileNotFoundError(
            "brest_crisp not found (looked for a brest_crisp/ directory or "
            "brest_crisp.npz); pass data_dir=... or set REAL_DATA_DIR")
    return run_real_sweep(path, dataset_label="brest", **kwargs)

if __name__ == "__main__":
    print(f"JAX backend: {jax.default_backend()}, devices: {jax.devices()}\n")

    # ---- Real-data inertia benchmarks: {seq, par} x {CPU, GPU} JAX scans plus the
    # linear-solve baseline (tensorpec_scipy on CPU; add include_tensorpec_jax=True for 
    # the dense GPU/CPU tensor_jax). The data is a
    # directory of scipy.sparse files per dataset (caviar_crisp/, brest_crisp/,
    # ...), loaded with scipy.sparse.load_npz and kept sparse into the solver. Each
    # chunk is an independent timeline, so N is swept only up to that matrix's own
    # time dimension. "largest" benchmarks the biggest chunk of each fluent.

    # CAVIAR: crisp Boolean inertia (N=26452 -- fits dense easily).
    #run_caviar_real_sweep(chunk_selection="largest",
    #                      data_dir="/home/periklis/frameworks/parallel-ec/data/inertia_eval_input/real")

    # BREST (1102 x ~1.05M per matrix): the dense scans only run at truncated N, so
    # bound them with max_bytes; the sparse tensorpec_scipy column can take larger N.
    # run_brest_real_sweep(chunk_selection="largest", max_bytes=2 ** 31, data_dir="/home/periklis/frameworks/parallel-ec/data/inertia_eval_input/real")

    # Probabilistic data (same directory/sparse layout, probabilities in the cells).
    # kind="prob_nolog" times prob_nolog_ec vs tensorpec_scipy in linear space;
    # kind="prob" runs the scan in log space.
    #run_real_sweep("/home/periklis/frameworks/parallel-ec/data/inertia_eval_input/real/caviar_prob",
    #               dataset_label="caviar", kind="prob_nolog", chunk_selection="largest")
    #run_real_sweep(
    #    "/home/periklis/frameworks/parallel-ec/data/inertia_eval_input/real/maritime_prob_no_hierarchies",
    #    dataset_label="brest", kind="prob_nolog", chunk_selection="largest",
    #    n_values=[256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072],
    #)
    

    # Synthetic sweeps. C=1 is the scalar case; C>1 is the tensor case. N stepped by
    # powers of two; max_bytes keeps the largest (N, C) pairs from OOMing the GPU.
    # The tensorpec_scipy baseline column is on by default; add include_tensorpec_jax=True
    # for the dense tensor_jax (small M only). The old include_tensorec /
    # include_tensorpec flags still work (they now switch on tensorpec_scipy).
    
    C_values = [2 ** i for i in range(3, 4)]
    N_values = [2 ** i for i in range(2, 33)]
    
    run_sweep(
        "boolean",
        C_values=C_values,
        N_values=N_values,
        budget=TIME_BUDGET_S,
        max_bytes=2 ** 31,
        save_inputs_dir=None,
        include_tensorpec_scipy=True,          # scipy_solver baseline (was include_tensorec=True)
        include_tensorpec_jax=True,    # also the dense tensor_jax (CPU/GPU), small M
    )

    '''
    run_sweep(
        "prob_nolog",
        C_values=C_values,
        N_values=N_values,
        budget=TIME_BUDGET_S,
        max_bytes=2 ** 31,
        save_inputs_dir=None,
        include_tensorpec_scipy=True,          # was include_tensorpec=True
        include_tensorpec_jax=True,
    )
    '''
    
