# ===========================================================================
# Real-data inertia benchmark (e.g. CAVIAR, BREST)
# ===========================================================================
# The sweeps above synthesise dense (N, C, C) inputs. This section runs the SAME
# comparison -- {sequential, parallel} x {CPU, GPU} JAX scans plus the 
# linear-solve baseline -- on the REAL initiation/termination tensors.
#
# Supported input layouts (load_real_chunks auto-detects which):
#   * a DIRECTORY (e.g. caviar_crisp/, brest_crisp/) holding one file per
#     fluent/chunk, named "<fluent>_<initiation|termination>_chunk_<NN>.npy"
#     (or .npz), each a scipy.sparse matrix saved with scipy.sparse.save_npz --
#     this is the current format and the matrices are kept SPARSE end-to-end
#     (BREST is 1102 x ~1.05M, far too large to densify whole);
#   * a legacy single .npz archive of dense named arrays (np.load).
#
# Either way an entry is a (n_rows, N) matrix: row = flattened FVP, col = time --
# ALREADY the (row=FVP, col=time) layout the solver consumes, so it is sliced to
# the first N columns and passed to the solver SPARSE (preserving the sparse-solve
# advantage that is the whole point of the tensor method); the scans receive its
# dense transpose (N, n_rows).
#
# Independence of chunks. Every matrix is a self-contained timeline; chunks are
# NEVER concatenated along time, so the N sweep never exceeds a single matrix's
# time dimension.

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

import re as _re

_REAL_KEY_RE = _re.compile(
    r"^(?P<fluent>.+)_(?P<kind>initiation|termination|matrix_B|matrix_C)_chunk_(?P<chunk>\d+)$")

def _densify(m):
    """Return a dense 2-D float ndarray from a scipy.sparse matrix or an ndarray."""
    return m.toarray() if sp.issparse(m) else np.asarray(m)


def _nnz(m):
    """Number of stored nonzeros, for a scipy.sparse matrix or a dense ndarray."""
    return int(m.nnz) if sp.issparse(m) else int(np.count_nonzero(m))


class RealChunk(NamedTuple):
    """One real (initiation, termination) tensor pair for a fluent/chunk.

    init_rt, term_rt (crisp) or matrix_B_rt, matrix_C_rt (probabilistic) are
    (n_rows, N) matrices in the file's native (row=FVP, col=time) layout -- a
    scipy.sparse matrix for the current per-file format, or a dense ndarray for
    the legacy .npz archive. ndim/dim1 satisfy n_rows == dim1 ** ndim and only
    label the FVP-row decoding; they do NOT affect the scans or the solve."""
    fluent: str
    chunk: int
    ndim: int
    dim1: int
    n_rows: int
    N: int
    init_rt: object
    term_rt: object
    matrix_B_rt: object
    matrix_C_rt: object


def _infer_ndim_dim1(n_rows, arity=None):
    """Recover (ndim, dim1) from an FVP-row count: n_rows == dim1 ** ndim.

    With an explicit arity, dim1 is the integer arity-th root (checked). Without
    one, treat the fluent as binary (ndim=2) when n_rows is a perfect square,
    else unary (ndim=1). The choice only labels the FVP-row decoding -- it changes
    neither the scans nor the computed holdsAt."""
    n_rows = int(n_rows)
    if arity is not None:
        if arity == 1:
            return 1, n_rows
        root = round(n_rows ** (1.0 / arity))
        if root ** arity != n_rows:
            raise ValueError(
                f"n_rows={n_rows} is not a perfect {arity}-th power (arity={arity})")
        return arity, root
    r = math.isqrt(n_rows)
    if r * r == n_rows:
        return 2, r
    return 1, n_rows


def load_real_chunks(npz_path, kind="boolean", fluents=None, arities=None):
    """Load and group a real dataset into a list of RealChunk (sorted by
    (fluent, chunk)).

    `npz_path` may be a DIRECTORY of per-fluent/chunk scipy.sparse files (current
    format; loaded with scipy.sparse.load_npz and kept SPARSE) or a legacy single
    .npz archive of dense named arrays. For kind="boolean" the initiation and
    termination halves are required; for the probabilistic kinds matrix_B and
    matrix_C are required.

    fluents: optional iterable restricting which fluents to keep (default: all).
    arities: optional {fluent: ndim} overriding the perfect-square inference."""
    arities = arities or {}
    want = set(fluents) if fluents is not None else None
    pairs = {}

    if os.path.isdir(npz_path):
        for fname in sorted(os.listdir(npz_path)):
            stem, ext = os.path.splitext(fname)
            if ext.lower() not in (".npy", ".npz"):
                continue
            m = _REAL_KEY_RE.match(stem)
            if not m:
                continue
            fluent = m.group("fluent")
            if want is not None and fluent not in want:
                continue
            mat = sp.load_npz(os.path.join(npz_path, fname))   # scipy.sparse.load_npz
            if mat.ndim != 2:
                continue
            pairs.setdefault((fluent, int(m.group("chunk"))), {})[m.group("kind")] = mat.tocsr()
    else:
        data = np.load(npz_path, allow_pickle=True)
        for key in data.files:
            m = _REAL_KEY_RE.match(key)
            if not m:
                continue
            fluent = m.group("fluent")
            if want is not None and fluent not in want:
                continue
            arr = data[key]
            if not isinstance(arr, np.ndarray) or arr.dtype == object or arr.ndim != 2:
                continue
            pairs.setdefault((fluent, int(m.group("chunk"))), {})[m.group("kind")] = arr

    chunks = []
    for (fluent, chunk), halves in sorted(pairs.items()):
        if kind == "boolean":
            if "initiation" not in halves or "termination" not in halves:
                continue
            init = halves["initiation"]
            term = halves["termination"]
            if init.shape != term.shape:
                raise ValueError(
                    f"{fluent} chunk {chunk}: initiation {init.shape} != termination {term.shape}")
            n_rows, N = int(init.shape[0]), int(init.shape[1])
            ndim, dim1 = _infer_ndim_dim1(n_rows, arities.get(fluent))
            chunks.append(RealChunk(fluent, chunk, ndim, dim1, n_rows, N,
                                    init, term, None, None))
        else:
            if "matrix_B" not in halves or "matrix_C" not in halves:
                continue
            matrix_B = halves["matrix_B"]
            matrix_C = halves["matrix_C"]
            if matrix_B.shape != matrix_C.shape:
                raise ValueError(
                    f"{fluent} chunk {chunk}: matrix_B {matrix_B.shape} != matrix_C {matrix_C.shape}")
            n_rows, N = int(matrix_B.shape[0]), int(matrix_B.shape[1])
            ndim, dim1 = _infer_ndim_dim1(n_rows, arities.get(fluent))
            chunks.append(RealChunk(fluent, chunk, ndim, dim1, n_rows, N,
                                    None, None, matrix_B, matrix_C))
    return chunks


def _real_scan_inputs(init_rt, term_rt, N):
    """(n_rows, N_full) init/term  ->  two bool (N, n_rows) arrays for the scans.

    Truncates to the first N time columns, densifies that slice, and transposes to
    the time-leading layout the scans expect. Any nonzero is read as an event
    (BREST stores -1 as well as 1)."""
    iota = np.ascontiguousarray(_densify(init_rt[:, :N]).astype(bool).T)
    tau = np.ascontiguousarray(_densify(term_rt[:, :N]).astype(bool).T)
    return iota, tau


_NP_PROB = np.float32   # host dtype mirroring _PROB_DTYPE (jnp.float32) for the scans


def _real_scan_inputs_prob(matrix_B_rt, matrix_C_rt, N):
    """Real probabilistic matrix_B / matrix_C -> JAX probabilistic scan inputs.

    matrix_B is the fresh-initiation term b[t]; matrix_C is the broken-probability
    term c[t] = 1 - a[t]. The scans form a = p_nu_tau - p_iota_nu_tau and
    b = p_iota, so we encode p_iota = matrix_B, p_nu_tau = 1 - matrix_C,
    p_iota_nu_tau = 0  ->  a = 1 - matrix_C, b = matrix_B."""
    matrix_B = _densify(matrix_B_rt[:, :N]).astype(_NP_PROB)
    matrix_C = _densify(matrix_C_rt[:, :N]).astype(_NP_PROB)
    p_iota = matrix_B
    p_nu_tau = 1.0 - matrix_C
    p_iota_nu_tau = np.zeros_like(p_iota, dtype=_NP_PROB)
    tr = lambda a: np.ascontiguousarray(a.T)
    return tr(p_iota), tr(p_nu_tau), tr(p_iota_nu_tau)


def _auto_n_values(N_max, n_steps=1, n_min=256):
    """Powers of two in [n_min, N_max). N is always clamped to the array's time
    dimension, so it can never exceed N_max."""
    n_min = max(4, min(n_min, N_max))
    vals, k = [], n_min
    while k < N_max:
        vals.append(k)
        k *= 2
    print(vals)
    return vals


def _print_real_header(col_keys):
    cols = "".join(f"{k:>{_COL_W}}" for k in col_keys)
    has_base = _primary_baseline_key(col_keys) is not None
    extra = f"{'speedup':>10}" + (f"{'par/solve':>12}" if has_base else "")
    print(f"{'N':>10}{'rows':>8}{cols}{extra}")
    print("-" * (10 + 8 + _COL_W * len(col_keys) + 10 + (12 if has_base else 0)))


def _print_real_row(row, col_keys):
    cells = "".join(f"{_ms(row[k]):>{_COL_W}}" for k in col_keys)
    seqs = [row[k].mean for k in col_keys
            if k.startswith("seq") and isinstance(row.get(k), Timing) and math.isfinite(row[k].mean)]
    pars = [row[k].mean for k in col_keys
            if k.startswith("par") and isinstance(row.get(k), Timing) and math.isfinite(row[k].mean)]
    extra = f"{(f'{min(seqs) / min(pars):.1f}x' if seqs and pars else '--'):>10}"
    base_key = _primary_baseline_key(col_keys)
    if base_key is not None:
        base = row.get(base_key)
        base_ok = isinstance(base, Timing) and math.isfinite(base.mean)
        extra += f"{(f'{base.mean / min(pars):.1f}x' if (base_ok and pars) else '--'):>12}"
    print(f"{row['N']:>10}{row['rows']:>8}{cells}{extra}")


_REAL_KINDS = ("boolean", "prob_nolog", "prob")


def _locate_real_npz(name, data_dir=None):
    """Find a real dataset by base name: a DIRECTORY `name/` (current per-file
    scipy.sparse format) or a legacy `name` / `name.npz` archive."""
    roots = []
    if data_dir:
        roots.append(data_dir)
    env = os.environ.get("REAL_DATA_DIR")
    if env:
        roots.append(env)
    try:
        here = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        here = os.getcwd()
    for base in (os.getcwd(), here):
        roots += [os.path.join(base, "data", "real"),
                  os.path.join(base, "..", "data", "real"),
                  base]
    for root in roots:
        for cand in (os.path.join(root, name),
                     os.path.join(root, name + ".npz")):
            if cand and (os.path.isdir(cand) or os.path.isfile(cand)):
                return os.path.abspath(cand)
    return None


