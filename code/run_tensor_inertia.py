#!/usr/bin/env python3
"""
run_tensor_inertia.py -- time ONLY the Tensor-EC / Tensor-pEC inertia solve.

Runs the co-author's scipy solver over every experimental case in the paper:

  synthetic Boolean       m in {8, 32, 128}, increasing n
  synthetic probabilistic m in {8, 32, 128}, increasing n
  real Boolean            CAVIAR, Brest
  real probabilistic      CAVIAR, Brest   (if probabilistic .npy/.npz dirs given)

Nothing else is executed: no parallel-scan, no serial-scan, no JAX.

Two solver variants from tensor_methods.py are timed on the identical
assembled system:

  triangular  spsolve_triangular  (scipy_solver_new)
  spsolve     spsolve / SuperLU   (old_scipy_solver)

They produce identical results (verified max|difference| = 0); the gap is
purely general sparse LU versus exploiting the known bidiagonal structure.

The system matrix G is built in two ways, matching tensor_methods.py:

  sum   G = G1 + G2 with G2 subdiagonal -1  -> subdiagonal vector_t - 1,
        so h[k] = b[k] + (1 - C[k-1]) h[k-1] and C = 1 - a.
        Used by old_scipy_solver / scipy_solver_new, and here for all
        Boolean cases and all real data.

  prod  G = G1 * G2 with G2 = diag 1 / subdiag -1, as in
        scipy_solver_only_synthetic_probabilistic. For scipy sparray '*'
        is ELEMENTWISE, so the subdiagonal is -vector_t and
        h[k] = b[k] + C[k-1] h[k-1], i.e. C = a directly.
        Used here for the synthetic probabilistic case (--synth-prob-form).

Both forms are checked against recurrence (14) by --verify.

Timing protocol matches the paper: 5 warm-ups, then mean/std over 30 runs,
reported in milliseconds, with configurations exceeding a wall-clock budget
skipped. Only the linear solve is timed -- matrix assembly (building G, the
U-shift of the initiation matrix, reshapes) happens outside the timed region,
exactly as in the co-author's functions.

Usage
-----
  python run_tensor_inertia.py --all
  python run_tensor_inertia.py --synthetic --m 8 32 128
  python run_tensor_inertia.py --real --caviar-dir DIR --brest-dir DIR
  python run_tensor_inertia.py --all --csv results.csv

Real-data layout: either

  (a) a DIRECTORY of per-FVP chunk files named
      <fluent>_<initiation|termination>_chunk_<NN>.npy, each loadable with
      scipy.sparse.load_npz (or numpy .npy holding a sparse/dense array); or

  (b) a single .npz ARCHIVE bundling those same chunks as members (each
      member itself a saved sparse matrix).

Chunks are paired by (fluent, chunk). Two member conventions are accepted:

  * <fluent>_<initiation|termination>_chunk_NN  -- raw init/term (crisp);
    termination = tau, and the sum solver takes C = 1 - a = tau.
  * <fluent>_<matrix_B|matrix_C>_chunk_NN       -- pre-assembled (prob);
    matrix_B is the source b, matrix_C = 1 - a, fed to the sum solver as-is.

Some exports already force the last column (query boundary); the script
re-forces it at each truncation point, so both variants agree exactly.
"""

# --- thread control MUST precede numpy/scipy import (libs read these at load) --
import os
_NT = os.environ.get("TENSOR_THREADS")
if _NT:
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_v] = _NT

import argparse
import csv as csvmod
import glob
import re
import statistics
import sys
import time

import numpy as np
import scipy
from scipy import sparse as sp
from scipy.sparse import linalg as lg


# ===========================================================================
# The solver under test (co-author's scipy_solver_new, assembly/solve split)
# ===========================================================================
# The second argument is the "broken" matrix C, i.e. C = 1 - a where a is the
# per-step persistence factor of recurrence (14):
#     h[T] = a[T-1] h[T-1] + iota[T-1],   a = nu - iota_nu
# Verified: solver(B=iota, C=1-a) reproduces that recurrence exactly.
# In the crisp case a = 1 - tau, so C = tau (the termination matrix) directly.

def assemble(matrix_B, matrix_C, form='sum'):
    """Build (G, b) for the bidiagonal system. NOT timed.

    form='sum'   G = G1 + G2, G2 subdiagonal -1  (old_scipy_solver,
                 scipy_solver_new). Subdiagonal becomes vector_t - 1, so
                 h[k] = b[k] + (1 - C[k-1]) h[k-1]  ->  pass C = 1 - a.

    form='prod'  G = G1 * G2, G2 = diag 1 / subdiag -1
                 (scipy_solver_only_synthetic_probabilistic). NOTE: for
                 scipy sparray, '*' is ELEMENTWISE, so the subdiagonal
                 becomes -vector_t and h[k] = b[k] + C[k-1] h[k-1]
                 ->  pass C = a directly (the persistence factor).

    The two forms therefore take the second argument with OPPOSITE
    conventions; both are verified against recurrence (14).
    """
    if not isinstance(matrix_B, sp.sparray):
        matrix_B = sp.csr_array(matrix_B)
    if not isinstance(matrix_C, sp.sparray):
        matrix_C = sp.csr_array(matrix_C)

    shape = matrix_B.shape
    if len(shape) == 1:
        shape = (1,) + shape
    new_shape = (shape[0] * shape[1], 1)

    U = sp.diags_array([1.0], offsets=1, shape=(shape[1], shape[1]))
    vector_b = (matrix_B @ U).reshape(new_shape, order='C').toarray()

    vector_t = np.reshape(matrix_C.toarray(), shape=(new_shape[0],), order='C')
    matrix_G1 = sp.diags_array([[1.0], vector_t], offsets=[0, -1],
                               shape=(new_shape[0], new_shape[0]), format='csc')
    if form == 'prod':
        matrix_G2 = sp.diags_array([[1.0], [-1.0]], offsets=[0, -1],
                                   shape=(new_shape[0], new_shape[0]), format='csc')
        matrix_G = matrix_G1 * matrix_G2        # elementwise (scipy sparray)
    else:
        matrix_G2 = sp.diags_array([-1.0], offsets=[-1],
                                   shape=(new_shape[0], new_shape[0]), format='csc')
        matrix_G = matrix_G1 + matrix_G2
    return matrix_G.tocsc(), vector_b, shape


def solve_only(matrix_G, vector_b, method, shape, solver='triangular'):
    """The TIMED region: the sparse solve (plus the crisp clamp).

    solver='triangular' -> spsolve_triangular   (scipy_solver_new)
    solver='spsolve'    -> spsolve, SuperLU LU  (old_scipy_solver)

    Both are given the identical assembled system; they agree exactly
    (verified max|difference| = 0), so the timing difference is purely the
    cost of general sparse LU versus exploiting the known triangular
    structure. overwrite_* are False: the timed loop reuses the same
    matrices, and overwriting would corrupt every run after the first.
    """
    if solver == 'spsolve':
        vector_h = lg.spsolve(matrix_G, vector_b)
    else:
        vector_h = lg.spsolve_triangular(matrix_G, vector_b, lower=True,
                                         overwrite_A=False, overwrite_b=False,
                                         unit_diagonal=True)
    if method == 'crisp':
        vector_h[vector_h > 1.0] = 1.0
    return vector_h.reshape(shape, order='C')


def force_query_boundary(matrix_C, form='sum'):
    """Force a=0 in the last column (the query boundary).

    form='sum'  C = 1 - a, so a=0 means C=1.
    form='prod' C = a,     so a=0 means C=0.

    The (rows x N) grid is flattened row-major, so without this the subdiagonal
    couples the last cell of FVP r to the first cell of FVP r+1 and probability
    mass leaks across FVPs. Forcing the boundary makes each FVP an independent
    timeline -- the same 'termAtQt' device Tensor-pEC uses.
    """
    C = np.asarray(matrix_C, dtype=float).copy()
    C[:, -1] = 1.0 if form == 'sum' else 0.0
    return C


# ===========================================================================
# Timing harness (paper protocol: 5 warm-ups, 30 timed runs)
# ===========================================================================

def time_solve(matrix_G, vector_b, method, shape, warmups=5, repeats=30,
               budget_s=10.0, solver='triangular'):
    """Returns (mean_ms, std_ms, cores_used) or None if over budget."""
    t0 = time.perf_counter()
    solve_only(matrix_G, vector_b, method, shape, solver)
    first = time.perf_counter() - t0
    if first > budget_s:
        return None

    for _ in range(warmups):
        solve_only(matrix_G, vector_b, method, shape, solver)

    times = []
    c0, w0 = time.process_time(), time.perf_counter()
    for _ in range(repeats):
        t0 = time.perf_counter()
        solve_only(matrix_G, vector_b, method, shape, solver)
        times.append(time.perf_counter() - t0)
        if sum(times) > budget_s and len(times) >= 3:
            break
    cpu, wall = time.process_time() - c0, time.perf_counter() - w0
    cores = cpu / wall if wall > 0 else float('nan')

    mean_ms = statistics.mean(times) * 1e3
    std_ms = statistics.stdev(times) * 1e3 if len(times) > 1 else 0.0
    return mean_ms, std_ms, cores


# ===========================================================================
# Synthetic data (same generators as parallel_ec.py, paper settings)
# ===========================================================================
# Boolean: matched (initiation, termination) interval pairs, event rate p=0.1.
# Probabilistic: same intervals with probabilities drawn from [0.1, 0.4].
# Events are confined to t in [1, N-2]; t=0 and t=N-1 stay event-free.

def synth_boolean(N, C, seed=0, p=0.1):
    rng = np.random.default_rng(seed)
    n_rows = C * C
    init = np.zeros((n_rows, N), dtype=float)
    term = np.zeros((n_rows, N), dtype=float)
    candidates = np.arange(1, N - 1)
    n_int = max(1, int(round(p * (N - 2) / 2.0)))
    for r in range(n_rows):
        npts = min(2 * n_int, candidates.size)
        npts -= npts % 2
        if npts < 2:
            continue
        pts = np.sort(rng.choice(candidates, size=npts, replace=False))
        init[r, pts[0::2]] = 1.0
        term[r, pts[1::2]] = 1.0
    return init, 1.0 - term          # (B, a) -- a = 1 - tau


def synth_prob(N, C, seed=0, p=0.1, p_lo=0.1, p_hi=0.4):
    rng = np.random.default_rng(seed)
    n_rows = C * C
    p_iota = np.zeros((n_rows, N))
    p_tau = np.zeros((n_rows, N))
    candidates = np.arange(1, N - 1)
    n_int = max(1, int(round(p * (N - 2) / 2.0)))
    for r in range(n_rows):
        npts = min(2 * n_int, candidates.size)
        npts -= npts % 2
        if npts < 2:
            continue
        pts = np.sort(rng.choice(candidates, size=npts, replace=False))
        ip, tp = pts[0::2], pts[1::2]
        p_iota[r, ip] = rng.uniform(p_lo, p_hi, size=ip.size)
        p_tau[r, tp] = rng.uniform(p_lo, p_hi, size=tp.size)
    # a = nu - iota_nu; init/term never co-occur, so a = 1 - p_iota - p_tau
    a = 1.0 - p_iota - p_tau
    return p_iota, a                # (B, a) -- caller converts to C per form


# ===========================================================================
# Real data loading
# ===========================================================================

_KEY_RE = re.compile(
    r"^(?P<fluent>.+?)_(?P<kind>initiation|termination|matrix_B|matrix_C)"
    r"_chunk_(?P<chunk>\d+)\.np[yz]$")


def _load_any(path):
    try:
        return sp.load_npz(path)
    except Exception:
        arr = np.load(path, allow_pickle=True)
        return arr.item() if arr.dtype == object else arr


_ARCHIVE_KEY_RE = re.compile(
    r"^(?P<fluent>.+?)_(?P<kind>initiation|termination|matrix_B|matrix_C)"
    r"_chunk_(?P<chunk>\d+)(\.npy)?$")


def _load_archive(path):
    """Load a single .npz archive whose members are per-FVP chunks.

    Supports the layout where each member is itself a saved sparse matrix
    (i.e. a nested npz), which is what scipy.sparse.save_npz produces when
    several chunks are bundled into one file.
    """
    import io
    import zipfile

    buckets = {}
    with zipfile.ZipFile(path) as zf:
        for member in zf.namelist():
            m = _ARCHIVE_KEY_RE.match(member)
            if not m:
                continue
            blob = zf.read(member)
            try:                                   # nested npz -> sparse matrix
                mat = sp.load_npz(io.BytesIO(blob))
            except Exception:                      # plain .npy -> dense/object
                arr = np.load(io.BytesIO(blob), allow_pickle=True)
                mat = arr.item() if arr.dtype == object else arr
            buckets.setdefault((m.group("fluent"), m.group("chunk")), {})[m.group("kind")] = mat

    return _finalise_buckets(buckets)


def _finalise_buckets(buckets):
    out = []
    for (fluent, chunk), d in sorted(buckets.items()):
        if "matrix_B" in d and "matrix_C" in d:
            # pre-assembled: B is the source b, C is 1 - a (query boundary
            # already forced). Feed the sum solver directly, no conversion.
            out.append((fluent, chunk, d["matrix_B"], d["matrix_C"], True))
        elif "initiation" in d and "termination" in d:
            # raw init/term: term = tau, and sum form takes C = 1 - a = tau.
            out.append((fluent, chunk, d["initiation"], d["termination"], False))
    return out


def load_real_pairs(source):
    """-> list of (fluent, chunk, init_matrix, term_matrix), sorted.

    `source` may be either a DIRECTORY of per-chunk files named
    <fluent>_<initiation|termination>_chunk_<NN>.np[yz], or a single .npz
    ARCHIVE bundling those same chunks as members.
    """
    if os.path.isfile(source):
        return _load_archive(source)

    buckets = {}
    for path in sorted(glob.glob(os.path.join(source, "*.np[yz]"))):
        m = _KEY_RE.match(os.path.basename(path))
        if not m:
            continue
        key = (m.group("fluent"), m.group("chunk"))
        buckets.setdefault(key, {})[m.group("kind")] = _load_any(path)
    return _finalise_buckets(buckets)


def as_sparse2d(m):
    """Keep chunks sparse: full Brest chunks are 1102 x 1,048,578 and must not
    be densified before column truncation."""
    if sp.issparse(m):
        return m.tocsr()
    return sp.csr_matrix(np.asarray(m, dtype=float))


def dense_slice(m, N):
    """Densify only the first N columns."""
    sub = m[:, :N]
    a = sub.toarray() if sp.issparse(sub) else np.asarray(sub)
    return a.astype(float, copy=False)


# ===========================================================================
# Runners
# ===========================================================================

def _reference(B, a):
    """Recurrence (14): h[T] = a[T-1] h[T-1] + iota[T-1], h[0] = 0."""
    R, N = B.shape
    h = np.zeros((R, N))
    for t in range(1, N):
        h[:, t] = B[:, t - 1] + a[:, t - 1] * h[:, t - 1]
    return h


def _verify_solvers(args):
    """Check both solvers, and both G forms, against recurrence (14)."""
    for kind, gen in (("boolean", synth_boolean), ("prob", synth_prob)):
        B, a = gen(256, 4, seed=args.seed)
        a = force_query_boundary(a, 'prod')
        method = 'crisp' if kind == 'boolean' else 'prob'
        for form in ("sum", "prod"):
            C = a if form == 'prod' else 1.0 - a
            G, b, shape = assemble(sp.csr_array(B), sp.csr_array(C), form=form)
            out = {sv: solve_only(G, b, method, shape, sv)
                   for sv in ("triangular", "spsolve")}
            agree = np.max(np.abs(out["triangular"] - out["spsolve"]))
            ref = _reference(B, a)
            if method == 'crisp':
                ref = np.minimum(ref, 1.0)
            err = np.max(np.abs(out["triangular"] - ref))
            print(f"  [verify] {kind:8s} form={form:4s} "
                  f"triangular vs spsolve = {agree:.2e} | vs recurrence(14) = {err:.2e}")


def _fmt_row(res, solvers):
    """Format the per-solver timings, plus the LU/triangular ratio."""
    tri = res.get('triangular')
    lu = res.get('spsolve')
    def cell(v, w=10, p=3):
        return f"{v[0]:>{w}.{p}f} {v[1]:>8.{p}f}" if v else f"{'--':>{w}s} {'--':>8s}"
    parts = []
    if 'triangular' in solvers:
        parts.append(cell(tri))
    if 'spsolve' in solvers:
        parts.append(cell(lu))
    ratio = f"{lu[0]/tri[0]:>7.2f}" if (tri and lu and tri[0] > 0) else f"{'--':>7s}"
    cores = tri[2] if tri else (lu[2] if lu else float('nan'))
    return " ".join(parts) + f" {ratio} {cores:>6.2f}"


def run_synthetic(kinds, m_values, n_values, args, writer):
    for kind in kinds:
        method = 'crisp' if kind == 'boolean' else 'prob'
        for m in m_values:
            print(f"\n=== synthetic {kind}, m={m} ({m*m} FVPs) ===")
            print(f"{'n':>10s} {'rows':>7s} {'cells':>13s}"
                  f" {'tri_ms':>10s} {'tri_sd':>8s} {'lu_ms':>10s} {'lu_sd':>8s}"
                  f" {'lu/tri':>7s} {'cores':>6s}")
            for N in n_values:
                cells = m * m * N
                if cells > args.max_cells:
                    print(f"{N:>10d} {m*m:>7d} {cells:>13,d}   skipped (>{args.max_cells:,} cells)")
                    break
                if kind == 'boolean':
                    B, a = synth_boolean(N, m, seed=args.seed)
                else:
                    B, a = synth_prob(N, m, seed=args.seed)
                # follow the co-author: the synthetic PROBABILISTIC case uses the
                # product form (scipy_solver_only_synthetic_probabilistic);
                # everything else uses the sum form.
                form = 'prod' if (kind == 'prob' and args.synth_prob_form == 'prod') else 'sum'
                a = force_query_boundary(a, 'prod')     # a=0 at the boundary
                C = a if form == 'prod' else 1.0 - a
                G, b, shape = assemble(sp.csr_array(B), sp.csr_array(C), form=form)

                res = {}
                for sv in args.solvers:
                    res[sv] = time_solve(G, b, method, shape,
                                         warmups=args.warmups, repeats=args.repeats,
                                         budget_s=args.budget, solver=sv)
                if all(v is None for v in res.values()):
                    print(f"{N:>10d} {m*m:>7d} {cells:>13,d}   skipped (>{args.budget}s)")
                    break
                row = _fmt_row(res, args.solvers)
                print(f"{N:>10d} {m*m:>7d} {cells:>13,d} {row}")
                if writer:
                    for sv, v in res.items():
                        if v is None:
                            continue
                        writer.writerow(["synthetic", kind, f"m={m}", "", sv, N, m * m,
                                         cells, f"{v[0]:.6f}", f"{v[1]:.6f}", f"{v[2]:.3f}"])


def run_real(dataset, directory, kind, n_values, args, writer):
    method = 'crisp' if kind == 'boolean' else 'prob'
    pairs = load_real_pairs(directory)
    if not pairs:
        print(f"\n[warn] no (initiation, termination) chunk pairs found in {directory}")
        return
    print(f"\n=== real {kind}, {dataset}  ({len(pairs)} FVP chunk(s)) ===")
    print(f"file: {directory}")

    for fluent, chunk, first_m, second_m, preassembled in pairs:
        first = as_sparse2d(first_m)
        second = as_sparse2d(second_m)
        rows, N_max = first.shape
        tag = "B/C" if preassembled else "init/term"
        print(f"\n-- fluent={fluent} chunk={chunk} rows={rows} N_max={N_max} "
              f"[{tag}] nnz1={first.nnz} nnz2={second.nnz} --")
        print(f"{'n':>10s} {'cells':>13s}"
              f" {'tri_ms':>10s} {'tri_sd':>8s} {'lu_ms':>10s} {'lu_sd':>8s}"
              f" {'lu/tri':>7s} {'cores':>6s}")

        ns = [n for n in n_values if n <= N_max] or [N_max]
        if args.include_full and N_max not in ns:
            ns.append(N_max)
        for N in ns:
            cells = rows * N
            if cells > args.max_cells:
                print(f"{N:>10d} {cells:>13,d}   skipped (>{args.max_cells:,} cells)")
                break
            B = dense_slice(first, N)
            if preassembled:
                # already matrix_B / matrix_C: C = 1 - a, boundary pre-forced.
                # Re-force at the truncation point (each N cuts the timeline).
                C = force_query_boundary(dense_slice(second, N), 'sum')
            else:
                # raw init/term: term = tau, sum form takes C = 1 - a = tau.
                C = force_query_boundary(dense_slice(second, N), 'sum')
            G, b, shape = assemble(sp.csr_array(B), sp.csr_array(C), form='sum')

            res = {}
            for sv in args.solvers:
                res[sv] = time_solve(G, b, method, shape,
                                     warmups=args.warmups, repeats=args.repeats,
                                     budget_s=args.budget, solver=sv)
            if all(v is None for v in res.values()):
                print(f"{N:>10d} {cells:>13,d}   skipped (>{args.budget}s)")
                break
            print(f"{N:>10d} {cells:>13,d} {_fmt_row(res, args.solvers)}")
            if writer:
                for sv, v in res.items():
                    if v is None:
                        continue
                    writer.writerow(["real", kind, dataset, f"{fluent}#{chunk}", sv, N,
                                     rows, cells, f"{v[0]:.6f}", f"{v[1]:.6f}", f"{v[2]:.3f}"])


# ===========================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="run synthetic + real")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--m", type=int, nargs="+", default=[8, 32, 128])
    ap.add_argument("--kinds", nargs="+", default=["boolean", "prob"],
                    choices=["boolean", "prob"])
    ap.add_argument("--n-min-exp", type=int, default=8)
    ap.add_argument("--n-max-exp", type=int, default=24)
    ap.add_argument("--caviar-dir", default=None,
                    help="CAVIAR Boolean (crisp): chunk directory OR a single .npz archive")
    ap.add_argument("--brest-dir", default=None,
                    help="Brest Boolean (crisp): chunk directory OR a single .npz archive")
    ap.add_argument("--caviar-prob-dir", default=None)
    ap.add_argument("--brest-prob-dir", default=None)
    ap.add_argument("--warmups", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--budget", type=float, default=10.0, help="seconds per config")
    ap.add_argument("--max-cells", type=int, default=2**28,
                    help="skip configs whose rows*N exceeds this (RAM guard)")
    ap.add_argument("--include-full", action="store_true",
                    help="also run each real chunk at its full N")
    ap.add_argument("--solvers", nargs="+", default=["triangular", "spsolve"],
                    choices=["triangular", "spsolve"],
                    help="triangular = spsolve_triangular (scipy_solver_new); "
                         "spsolve = general SuperLU LU (old_scipy_solver)")
    ap.add_argument("--synth-prob-form", choices=["prod", "sum"], default="prod",
                    help="synthetic probabilistic G construction: 'prod' follows "
                         "scipy_solver_only_synthetic_probabilistic (default), "
                         "'sum' uses the same form as the other cases")
    ap.add_argument("--verify", action="store_true",
                    help="check both solvers agree before timing")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    if args.all:
        args.synthetic = args.real = True
    if not (args.synthetic or args.real):
        ap.error("choose --all, --synthetic and/or --real")

    print(f"scipy {scipy.__version__} | numpy {np.__version__} | "
          f"threads={os.environ.get('OMP_NUM_THREADS', 'default')}")
    names = {"triangular": "spsolve_triangular (scipy_solver_new)",
             "spsolve": "spsolve/SuperLU (old_scipy_solver)"}
    print("solvers: " + " | ".join(names[s_] for s_ in args.solvers))
    print("timing: solve only (assembly excluded), "
          f"{args.warmups} warm-ups + up to {args.repeats} runs, budget {args.budget}s/config")
    if args.verify:
        _verify_solvers(args)

    fh = writer = None
    if args.csv:
        fh = open(args.csv, "w", newline="")
        writer = csvmod.writer(fh)
        writer.writerow(["source", "kind", "dataset", "fluent", "solver", "n",
                         "rows", "cells", "mean_ms", "std_ms", "cores_used"])

    n_values = [2 ** k for k in range(args.n_min_exp, args.n_max_exp + 1)]

    if args.synthetic:
        run_synthetic(args.kinds, args.m, n_values, args, writer)

    if args.real:
        targets = [("CAVIAR", args.caviar_dir, "boolean"),
                   ("Brest", args.brest_dir, "boolean"),
                   ("CAVIAR", args.caviar_prob_dir, "prob"),
                   ("Brest", args.brest_prob_dir, "prob")]
        any_real = False
        for name, d, kind in targets:
            if d and kind in args.kinds:
                any_real = True
                run_real(name, d, kind, n_values, args, writer)
        if not any_real:
            print("\n[warn] --real given but no data directories supplied "
                  "(--caviar-dir / --brest-dir / --caviar-prob-dir / --brest-prob-dir)")

    if fh:
        fh.close()
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
