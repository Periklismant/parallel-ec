"""
Parallel-scan inference for the Event Calculus inertia axiom, in JAX.

The inertia recurrence  h[t] = f_{(a_t, b_t)}(h[t-1])  with
    f_{(a, b)}(x) = add(mult(a, x), b)
is solved either sequentially (lax.scan, span O(N)) or by parallel-scan
(lax.associative_scan, span O(log N)). associative_scan returns the inclusive
scan [c_1, c_1 o c_2, ..., c_1 o ... o c_N]; we obtain every (a*_t, b*_t) in one
call and then apply f_{(a*_t, b*_t)} to h[0] elementwise.

Two axes of variation, and nothing else:

  * Semiring
      BOOL : ({0,1}, AND, OR)   -- the deterministic inertia axiom (rules 5-6)
      PROB_NOLOG : (R,     *,   +)    -- the probabilistic inertia axiom (eq. 15)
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
of a co-author's `scipy_solver` (CPU, scipy.sparse) and `jax_solver` (dense,
CPU or GPU) -- rather than by importing the full frameworks. This isolates the
inertia solve from framework/object overhead, so the scan-vs-tensor comparison
is like-for-like (and, via jax_solver, GPU-vs-GPU). See the "Linear-solve
baselines" section below.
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

# Floating dtype for the probabilistic kernels. For very long windows, switch to
# float64 (and call jax.config.update("jax_enable_x64", True) before any array op).
_PROB_DTYPE = jnp.float32


# ===========================================================================
# Semirings
# ===========================================================================

class Semiring(NamedTuple):
    """A (mult, add) pair. mult is the AND-analogue, add the OR-analogue."""
    mult: Callable
    add: Callable


BOOL = Semiring(mult=jnp.logical_and, add=jnp.logical_or)
PROB_NOLOG = Semiring(mult=jnp.multiply, add=jnp.add)
PROB = Semiring(mult=jnp.add, add=jnp.logaddexp)


def _compose(sr: Semiring) -> Callable:
    """Parameter-pair composition for semiring `sr`, mirroring function composition.

    (a_l, b_l) o (a_r, b_r) = (a_l * a_r,  a_l * b_r + b_l)   [in semiring ops]
    """
    def rec(left, right):
        a_l, b_l = left
        a_r, b_r = right
        return sr.mult(a_l, a_r), sr.add(sr.mult(a_l, b_r), b_l)
    return rec


# ===========================================================================
# Core: build (a, b), then scan
# ===========================================================================

def _shift(x: jnp.ndarray, boundary) -> jnp.ndarray:
    """Prepend a boundary slice along the time axis and drop the last step.

    Works for any leading-axis shape: `boundary` may be a scalar (broadcast to
    x.shape[1:]) or already shaped like a single time slice.
    """
    boundary = jnp.broadcast_to(jnp.asarray(boundary, x.dtype), x.shape[1:])
    return jnp.concatenate([boundary[None, ...], x[:-1]], axis=0)


def _inertia(a, b, h0, sr: Semiring, parallel: bool) -> jnp.ndarray:
    """Apply the inertia recurrence given precomputed parameter arrays a, b."""
    if parallel:
        rec = _compose(sr)
        fn = lambda earlier, later: rec(later, earlier)  # later o earlier
        a_star, b_star = lax.associative_scan(fn, (a, b))
        return sr.add(sr.mult(a_star, h0), b_star)

    def step(h_prev, ab):
        a_t, b_t = ab
        h_t = sr.add(sr.mult(a_t, h_prev), b_t)
        return h_t, h_t

    _, h = lax.scan(step, h0, (a, b))
    return h


def _boolean(iota, tau, h0, iota0, tau0, parallel):
    iota = jnp.asarray(iota, jnp.bool_)
    tau = jnp.asarray(tau, jnp.bool_)
    a = ~_shift(tau, tau0)        # a_t = not tau[t-1]
    b = _shift(iota, iota0)       # b_t = iota[t-1]
    h0 = jnp.broadcast_to(jnp.asarray(h0, jnp.bool_), iota.shape[1:])
    return _inertia(a, b, h0, BOOL, parallel)


def _prob_nolog(p_iota, p_nu_tau, p_iota_nu_tau,
          ph0, p_iota0, p_nu_tau0, p_iota_nu_tau0, parallel):
    p_iota = jnp.asarray(p_iota, _PROB_DTYPE)
    p_nu_tau = jnp.asarray(p_nu_tau, _PROB_DTYPE)
    p_iota_nu_tau = jnp.asarray(p_iota_nu_tau, _PROB_DTYPE)
    a = _shift(p_nu_tau, p_nu_tau0) - _shift(p_iota_nu_tau, p_iota_nu_tau0)
    b = _shift(p_iota, p_iota0)
    ph0 = jnp.broadcast_to(jnp.asarray(ph0, _PROB_DTYPE), p_iota.shape[1:])
    return _inertia(a, b, ph0, PROB_NOLOG, parallel)


def _prob(p_iota, p_nu_tau, p_iota_nu_tau,
             ph0, p_iota0, p_nu_tau0, p_iota_nu_tau0, parallel):
    """Probabilistic inertia in log space. Same LINEAR inputs as _prob_nolog.

    The per-step parameters a, b are single-step probabilities in [0, 1]; we form
    them in linear space -- the subtraction p_nu_tau - p_iota_nu_tau is the one
    operation with no native log-semiring analogue -- and only then move to log
    space. The long product the scan accumulates (and that would underflow in
    linear float) therefore never leaves the log domain. Output is log(ph).
    """
    p_iota = jnp.asarray(p_iota, _PROB_DTYPE)
    p_nu_tau = jnp.asarray(p_nu_tau, _PROB_DTYPE)
    p_iota_nu_tau = jnp.asarray(p_iota_nu_tau, _PROB_DTYPE)
    a = _shift(p_nu_tau, p_nu_tau0) - _shift(p_iota_nu_tau, p_iota_nu_tau0)
    b = _shift(p_iota, p_iota0)
    la = jnp.log(jnp.maximum(a, 0.0))   # clamp float noise below 0 -> log = -inf
    lb = jnp.log(b)
    lph0 = jnp.broadcast_to(jnp.log(jnp.asarray(ph0, _PROB_DTYPE)), p_iota.shape[1:])
    return _inertia(la, lb, lph0, PROB, parallel)


# ===========================================================================
# Public API. One function per semiring; the single `parallel` flag selects
# the algorithm. `parallel` is a static jit argument (it picks the control flow).
# ===========================================================================

@functools.partial(jax.jit, static_argnames=("parallel",))
def boolean_ec(iota, tau, *, h0=False, iota0=False, tau0=False, parallel=True):
    """Deterministic inertia. iota, tau: bool arrays, shape (N, ...). Returns h."""
    return _boolean(iota, tau, h0, iota0, tau0, parallel)


@functools.partial(jax.jit, static_argnames=("parallel",))
def prob_nolog_ec(p_iota, p_nu_tau, p_iota_nu_tau, *,
            ph0=0.0, p_iota0=0.0, p_nu_tau0=1.0, p_iota_nu_tau0=0.0, parallel=True):
    """Probabilistic inertia (eq. 15). Float arrays, shape (N, ...). Returns ph."""
    return _prob_nolog(p_iota, p_nu_tau, p_iota_nu_tau,
                 ph0, p_iota0, p_nu_tau0, p_iota_nu_tau0, parallel)


@functools.partial(jax.jit, static_argnames=("parallel",))
def prob_ec(p_iota, p_nu_tau, p_iota_nu_tau, *,
               ph0=0.0, p_iota0=0.0, p_nu_tau0=1.0, p_iota_nu_tau0=0.0, parallel=True):
    """Probabilistic inertia (eq. 15) computed in the PROB semiring.

    Takes the SAME linear-probability inputs as prob_nolog_ec and returns log(ph),
    so the scan's cumulative products never underflow. Recover ph with jnp.exp
    (which may itself underflow for genuinely tiny probabilities -- that is the
    point: log space keeps the information that exp / linear space would lose).
    """
    return _prob(p_iota, p_nu_tau, p_iota_nu_tau,
                    ph0, p_iota0, p_nu_tau0, p_iota_nu_tau0, parallel)


# ===========================================================================
# Random inputs (time = leading axis; C=1 gives the scalar / single-FVP case)
# ===========================================================================

def random_boolean_inputs(N, C=1, seed=0, p=0.1):
    k1, k2 = jax.random.split(jax.random.key(seed))
    iota = jax.random.bernoulli(k1, p=p, shape=(N, C, C))
    tau = jax.random.bernoulli(k2, p=p, shape=(N, C, C))
    return iota, tau


def random_prob_inputs(N, C=1, seed=0):
    k1, k2, k3 = jax.random.split(jax.random.key(seed), 3)
    p_iota = jax.random.uniform(k1, shape=(N, C, C)) * 0.3
    p_tau = jax.random.uniform(k2, shape=(N, C, C)) * 0.3
    p_nu_tau = 1.0 - p_tau
    # P(I and NT) constrained to the Frechet bounds given the marginals.
    lo = jnp.maximum(0.0, p_iota + p_nu_tau - 1.0)
    hi = jnp.minimum(p_iota, p_nu_tau)
    p_iota_nu_tau = lo + (hi - lo) * jax.random.uniform(k3, shape=(N, C, C))
    return p_iota, p_nu_tau, p_iota_nu_tau


def random_interval_inputs(N, C=1, seed=0, p=0.1, density=1.0):
    """Well-formed random EC input: matched (initiation, termination) interval
    pairs, returned as bool arrays of shape (N, C, C) -- the SAME layout and
    interface as random_boolean_inputs.

    Why a second Boolean generator. On these inputs the deterministic scan
    (boolean_ec) and the tensor interval walk compute the IDENTICAL holdsAt:
    every initiation opens an interval that a strictly later termination closes,
    so the two definitions of "holds" coincide cell-for-cell. Independent
    Bernoulli inputs (random_boolean_inputs) do NOT have this property -- an
    initiation that lands inside an already-open interval is a no-op for the
    recurrence but is handled differently by the interval walk, so on Bernoulli
    data the two methods would be timing DIFFERENT functions. To benchmark the
    scan against the solver baseline on the same bits, feed both this generator.

    p sets the event rate (expected interval pairs per active row ~ p*(N-2)/2);
    density in [0, 1] is the fraction of the C*C fluent-value-pair rows that
    carry any events. The scans are data-independent (dense (N, C, C), identical
    ops regardless of contents), so neither p nor density changes their timing.
    """
    if N < 4:
        raise ValueError("random_interval_inputs needs N >= 4")
    rng = np.random.default_rng(seed)
    n_rows = C * C
    init_rt = np.zeros((n_rows, N), dtype=bool)   # (C^2, N): row = flattened FVP, col = time
    term_rt = np.zeros((n_rows, N), dtype=bool)

    n_active = min(n_rows, max(1, int(round(density * n_rows))))
    active = rng.choice(n_rows, size=n_active, replace=False)
    candidates = np.arange(1, N - 1)              # leave t=0 and t=N-1 free, as the harness does
    n_int = max(1, int(round(p * (N - 2) / 2.0)))
    for r in active:
        npts = min(2 * n_int, candidates.size)
        npts -= npts % 2                          # even count: pair starts with ends
        if npts < 2:
            continue
        pts = np.sort(rng.choice(candidates, size=npts, replace=False))
        init_rt[int(r), pts[0::2]] = True         # initiations
        term_rt[int(r), pts[1::2]] = True         # matched terminations (strictly later)

    # (C^2, N) row=FVP, col=time  ->  (N, C, C). The C-order reshape sends row
    # i*C + j to FVP (i, j), matching the en_pos = i*C + j convention and the
    # (N, C, C) layout the scans use. _to_rt is the exact inverse.
    iota = init_rt.T.reshape(N, C, C)
    tau = term_rt.T.reshape(N, C, C)
    return jnp.asarray(iota), jnp.asarray(tau)


def random_prob_interval_inputs(N, C=1, seed=0, p=0.1, density=1.0, p_lo=0.1, p_hi=0.4):
    """Well-formed random *probabilistic* EC input: sparse probabilistic
    initiation/termination events, returned as the SAME (p_iota, p_nu_tau,
    p_iota_nu_tau) triple of (N, C, C) float arrays that random_prob_inputs
    returns -- the probabilistic analogue of random_interval_inputs.

    On these inputs the probabilistic scans (prob_nolog_ec / prob_ec) and the
    solver baseline compute the IDENTICAL holdsAt probability tensor, because all
    evaluate the same single-step recurrence h[t] = a[t-1] h[t-1] + b[t-1] with
    a = P(neither initiated nor terminated), b = P(initiated), h0 = 0.

    p sets the event rate (~ p*(N-2)/2 pairs per active row); density in [0, 1]
    is the fraction of the C*C FVP rows carrying any events; [p_lo, p_hi] is the
    per-event probability range. The scans are data-independent, so none of these
    change their timing.
    """
    if N < 4:
        raise ValueError("random_prob_interval_inputs needs N >= 4")
    rng = np.random.default_rng(seed)
    n_rows = C * C
    p_iota_rt = np.zeros((n_rows, N))             # (C^2, N): row = flattened FVP, col = time
    p_tau_rt = np.zeros((n_rows, N))

    n_active = min(n_rows, max(1, int(round(density * n_rows))))
    active = rng.choice(n_rows, size=n_active, replace=False)
    candidates = np.arange(1, N - 1)              # leave t=0 and t=N-1 free, as the harness does
    n_int = max(1, int(round(p * (N - 2) / 2.0)))
    for r in active:
        npts = min(2 * n_int, candidates.size)
        npts -= npts % 2                          # even count: init points pair with term points
        if npts < 2:
            continue
        pts = np.sort(rng.choice(candidates, size=npts, replace=False))
        init_pts, term_pts = pts[0::2], pts[1::2]
        p_iota_rt[int(r), init_pts] = rng.uniform(p_lo, p_hi, size=init_pts.size)  # initiations
        p_tau_rt[int(r), term_pts] = rng.uniform(p_lo, p_hi, size=term_pts.size)   # terminations

    p_nu_tau_rt = 1.0 - p_tau_rt
    # init/term disjoint per cell -> this realises the semantically exact joint:
    # = p_iota at init cells (p_tau=0), = 0 at term cells (p_iota=0), = 0 elsewhere.
    p_iota_nu_tau_rt = np.minimum(p_iota_rt, p_nu_tau_rt)

    p_iota = p_iota_rt.T.reshape(N, C, C)
    p_nu_tau = p_nu_tau_rt.T.reshape(N, C, C)
    p_iota_nu_tau = p_iota_nu_tau_rt.T.reshape(N, C, C)
    return jnp.asarray(p_iota), jnp.asarray(p_nu_tau), jnp.asarray(p_iota_nu_tau)

# ===========================================================================
# Linear-solve baselines (co-author's scipy_solver / jax_solver)
# ===========================================================================
# The tensor-based methods (Tensor-EC for the Boolean axiom, Tensor-pEC for the
# probabilistic one) evaluate inertia by solving a single bidiagonal triangular
# system. This section benchmarks that essential solve directly, using the
# co-author's reference solvers, INSTEAD of importing the Tensor-EC / Tensor-pEC
# framework folders. Two back-ends, matching the two functions the co-author
# supplied:
#
#   scipy_solver : scipy.sparse spsolve_triangular, single-threaded CPU. This is
#                  the natural stand-in for Tensor-EC / Tensor-pEC, which are
#                  themselves scipy-sparse CPU methods -- but without the object /
#                  interval / framework overhead, so the comparison isolates the
#                  inertia solve. Column key: "solve_scipy".
#   jax_solver   : jax.scipy.linalg.solve_triangular on a DENSE (M, M) matrix,
#                  M = n_rows * N. Runs on CPU or GPU, giving a GPU baseline the
#                  frameworks never had (so the scan's GPU column is matched by a
#                  tensor GPU column). Because it is dense it is O(M^2) memory and
#                  only viable for small M -- gated by max_bytes / the time budget,
#                  opt-in via include_solver_jax. Keys: "solve_jax_cpu/gpu".
#
# System solved (both back-ends, both semirings):
#   h[t] = a[t] h[t-1] + b[t], flattened over all FVP rows in C order, as the
#   unit-lower-bidiagonal system G h = b with subdiagonal (matrix_C - 1) = -a and
#   b = matrix_B shifted one step. For the Boolean axiom matrix_B = initiations,
#   matrix_C = terminations, and the crisp clip caps h at 1.
#
# Query-time boundary. The whole (n_rows x N) grid is flattened into ONE vector,
# so the subdiagonal would couple FVP row r's first time-point to row r-1's last
# one. Forcing the last time column (matrix_B[:, -1] = 0, matrix_C[:, -1] = 1)
# zeroes that coupling coefficient and decouples the rows -- exactly the role
# Tensor-pEC's termAtQt plays. _force_query_boundary applies it; the scan and the
# solver then agree cell-for-cell on columns 0..N-2 (the last column is a forced
# boundary and is excluded from correctness checks).

from scipy import sparse as sp
from scipy.sparse import linalg as splg
from jax.scipy import linalg as jlg
from time import process_time


def _to_rt(arr_NCC):
    """(N, C, C) array -> dense (C**2, N) float, row = flattened FVP, col = time.

    The C-order flatten of the trailing (C, C) grid puts FVP (i, j) on row
    i*C + j -- the inverse of the reshape in random_interval_inputs. This is the
    (row=FVP, col=time) layout the solvers consume."""
    a = np.asarray(arr_NCC, dtype=float)
    N, C = a.shape[0], a.shape[1]
    return a.reshape(N, C * C).T


def _force_query_boundary(matrix_B_rt, matrix_C_rt):
    """Return copies of (matrix_B, matrix_C) with the last time column forced:
    matrix_B[:, -1] = 0, matrix_C[:, -1] = 1. This decouples the flattened FVP
    rows in the single-vector solve (see section header). Accepts dense ndarrays
    or scipy.sparse matrices and preserves that kind."""
    def force(m, val):
        if sp.issparse(m):
            m = m.tolil()
            m[:, -1] = val
            return m.tocsr()
        m = np.array(m, dtype=float, copy=True)
        m[:, -1] = val
        return m
    return force(matrix_B_rt, 0.0), force(matrix_C_rt, 1.0)


# ---------------------------------------------------------------------------
# Co-author's reference solvers (verbatim except: the unconditional print is
# gated behind `verbose`, and the crisp clip in jax_solver is assigned back).
# Used for correctness (solve_holdsAt); the benchmark times the split
# prep/solve runners below so that, exactly as for the scans, only the solve
# (not building the system) sits inside the timed region.
# ---------------------------------------------------------------------------

def scipy_solver(initiations_or_matrix_B, terminations_or_matrix_C, method='crisp', verbose=False):
    if not isinstance(initiations_or_matrix_B, sp.sparray) or not isinstance(terminations_or_matrix_C, sp.sparray):
        initiations_or_matrix_B = sp.csr_array(initiations_or_matrix_B)
        terminations_or_matrix_C = sp.csr_array(terminations_or_matrix_C)
    shape = initiations_or_matrix_B.shape
    if len(shape) == 1:
        shape = (1,) + shape
    new_shape = (shape[0] * shape[1], 1)

    U = sp.diags_array([1.0], offsets=1, shape=(shape[1], shape[1]))
    vector_b = initiations_or_matrix_B @ U
    vector_b = vector_b.reshape(new_shape, order='C').toarray()
    vector_t = np.reshape(terminations_or_matrix_C.toarray(), shape=(new_shape[0],), order='C')
    matrix_G1 = sp.diags_array([vector_t], offsets=[-1], shape=(new_shape[0], new_shape[0]), format='csc')
    matrix_G2 = sp.diags_array([-1.0], offsets=[-1], shape=(new_shape[0], new_shape[0]), format='csc')
    # start timer here
    er_start = process_time()
    # linear equation solving
    matrix_G = matrix_G1 + matrix_G2
    vector_h = splg.spsolve_triangular(matrix_G, vector_b, lower=True, overwrite_A=True, overwrite_b=True, unit_diagonal=True)
    if method == 'crisp':
        vector_h[vector_h > 1.0] = 1.0
    # stop timer here
    er_end = process_time()
    if verbose:
        print(int(round(((er_end - er_start) * 1000))))
    holdsAt = vector_h.reshape(shape, order='C')
    return holdsAt


def jax_solver(initiations_or_matrix_B, terminations_or_matrix_C, method='crisp'):
    if not isinstance(initiations_or_matrix_B, sp.sparray) or not isinstance(terminations_or_matrix_C, sp.sparray):
        initiations_or_matrix_B = sp.csr_array(initiations_or_matrix_B)
        terminations_or_matrix_C = sp.csr_array(terminations_or_matrix_C)
    shape = initiations_or_matrix_B.shape
    if len(shape) == 1:
        shape = (1,) + shape
    new_shape = (shape[0] * shape[1], 1)

    U = sp.diags_array([1.0], offsets=1, shape=(shape[1], shape[1]))
    vector_b = initiations_or_matrix_B @ U
    vector_b = jnp.array(vector_b.reshape(new_shape, order='C').toarray())
    vector_t = np.reshape(terminations_or_matrix_C.toarray(), shape=(new_shape[0],), order='C')
    matrix_G1 = jnp.array(sp.diags_array([vector_t], offsets=[-1], shape=(new_shape[0], new_shape[0])).toarray())
    matrix_G2 = jnp.array(sp.diags_array([-1.0], offsets=[-1], shape=(new_shape[0], new_shape[0])).toarray())

    matrix_G = matrix_G1 + matrix_G2
    vector_h = jlg.solve_triangular(matrix_G, vector_b, trans=0, lower=True, unit_diagonal=True)
    if method == 'crisp':
        vector_h = jnp.clip(vector_h, max=1.0)
    holdsAt = jnp.reshape(vector_h, shape=shape, order='C')
    return np.array(holdsAt)


# ---------------------------------------------------------------------------
# Split prep / timed-solve runners (mirror the co-author's solvers; the system
# is built ONCE outside the timed region, so the benchmark times only the solve,
# matching how _bench times only the scan on device-resident inputs).
# ---------------------------------------------------------------------------

def _solve_prep(matrix_B_rt, matrix_C_rt):
    """Build the bidiagonal system (matrix_G1, matrix_G2, vector_b, shape) from
    (matrix_B, matrix_C) exactly as scipy_solver does. Caller has already applied
    _force_query_boundary. Accepts dense or sparse; kept sparse where sparse."""
    B = matrix_B_rt if isinstance(matrix_B_rt, sp.sparray) else sp.csr_array(matrix_B_rt)
    C = matrix_C_rt if isinstance(matrix_C_rt, sp.sparray) else sp.csr_array(matrix_C_rt)
    shape = B.shape
    if len(shape) == 1:
        shape = (1,) + shape
    M = shape[0] * shape[1]
    U = sp.diags_array([1.0], offsets=1, shape=(shape[1], shape[1]))
    vector_b = (B @ U).reshape((M, 1), order='C').toarray()
    vector_t = np.reshape(C.toarray(), (M,), order='C')
    G1 = sp.diags_array([vector_t], offsets=[-1], shape=(M, M), format='csc')
    G2 = sp.diags_array([-1.0], offsets=[-1], shape=(M, M), format='csc')
    return G1, G2, vector_b, shape


def _scipy_solve_runner(matrix_B_rt, matrix_C_rt, method):
    """Zero-arg callable computing one holdsAt via scipy_solver's solve. The
    system is built here (untimed); each call rebuilds matrix_G (= G1 + G2) and a
    fresh RHS copy so overwrite_A / overwrite_b stay repeat-safe."""
    G1, G2, vector_b, shape = _solve_prep(matrix_B_rt, matrix_C_rt)

    def run():
        matrix_G = G1 + G2
        b = vector_b.copy()
        vector_h = splg.spsolve_triangular(matrix_G, b, lower=True,
                                           overwrite_A=True, overwrite_b=True, unit_diagonal=True)
        if method == 'crisp':
            vector_h[vector_h > 1.0] = 1.0
        return vector_h
    return run


def _jax_solve_runner(matrix_B_rt, matrix_C_rt, method, device):
    """Zero-arg callable computing one holdsAt via jax_solver's dense solve on
    `device`. The dense (M, M) G and the RHS are built and moved to the device
    ONCE (untimed); only the triangular solve is timed. DENSE: O(M^2) memory --
    guard the call site with a byte budget."""
    G1, G2, vector_b, shape = _solve_prep(matrix_B_rt, matrix_C_rt)
    G = jax.device_put(jnp.asarray((G1 + G2).toarray(), _PROB_DTYPE), device)
    b = jax.device_put(jnp.asarray(vector_b, _PROB_DTYPE), device)
    G.block_until_ready()
    b.block_until_ready()

    def run():
        h = jlg.solve_triangular(G, b, trans=0, lower=True, unit_diagonal=True)
        if method == 'crisp':
            h = jnp.clip(h, max=1.0)
        return h
    return run


def solve_holdsAt(matrix_B_rt, matrix_C_rt, method, backend='scipy'):
    """Reference holdsAt (n_rows, N) via the co-author's solver, query boundary
    forced. For correctness checks only (untimed). backend in {'scipy','jax'}."""
    Bf, Cf = _force_query_boundary(matrix_B_rt, matrix_C_rt)
    solver = scipy_solver if backend == 'scipy' else jax_solver
    return solver(Bf, Cf, method)


# --- Mapping raw EC inputs onto the solver's (matrix_B, matrix_C) pair ---------
# For the deterministic axiom matrix_B = initiations and matrix_C = terminations.
# For the probabilistic axiom (eq. 15) the recurrence is h[t]=a[t]h[t-1]+b[t]
# with a = P(nu_tau) - P(iota_nu_tau) and b = P(iota); the solver's subdiagonal
# is matrix_C - 1 = -a, so matrix_C = 1 - (P(nu_tau) - P(iota_nu_tau)) and
# matrix_B = P(iota).

def _solver_BC_boolean_synth(iota_NCC, tau_NCC):
    return _to_rt(iota_NCC), _to_rt(tau_NCC)


def _solver_BC_prob_synth(p_iota_NCC, p_nu_tau_NCC, p_iota_nu_tau_NCC):
    B = _to_rt(p_iota_NCC)
    C = 1.0 - (_to_rt(p_nu_tau_NCC) - _to_rt(p_iota_nu_tau_NCC))
    return B, C

# ===========================================================================
# Saving generated inputs to .npz (one subfolder per (N, C) pair)
# ===========================================================================

def _input_files(kind, inputs):
    """Map a kind's generated inputs onto one file per array."""
    if kind == "boolean":
        iota, tau = inputs
        return [("iota.npz", "iota", iota),
                ("tau.npz",  "tau",  tau)]
    if kind in ("prob", "prob_nolog"):
        p_iota, p_nu_tau, p_iota_nu_tau = inputs
        return [("p_iota.npz",        "p_iota",        p_iota),
                ("p_nu_tau.npz",      "p_nu_tau",      p_nu_tau),
                ("p_iota_nu_tau.npz", "p_iota_nu_tau", p_iota_nu_tau)]
    raise ValueError(kind)


def _save_inputs(kind, inputs, N, C, data_dir):
    """Write one compressed .npz per array under data_dir/N{N}_C{C}/."""
    folder = os.path.join(data_dir, f"N{N}_C{C}")
    os.makedirs(folder, exist_ok=True)
    for fname, key, arr in _input_files(kind, inputs):
        np.savez_compressed(os.path.join(folder, fname),
                            **{key: np.asarray(arr)})


# ===========================================================================
# Benchmarking
# ===========================================================================

# Any single configuration whose runtime exceeds this many seconds is skipped,
# and all larger N (at the same C) are skipped too.
TIME_BUDGET_S = 10.0


def _device(kind):
    """Return the first device of `kind`, or None if that backend is unavailable."""
    try:
        return jax.devices(kind)[0]
    except (RuntimeError, ValueError, IndexError):
        return None


class Timing(NamedTuple):
    """One benchmark result: mean per-call time and sample std of the timed runs,
    both in seconds. An over-budget / skipped configuration is Timing(inf, inf)."""
    mean: float
    std: float


def _bench(fn, *args, n_warmup=5, n_repeat=30, budget=TIME_BUDGET_S):
    """Mean wall-clock seconds per call, plus sample std, for a JAX callable.

    Inputs in *args are expected device-resident (transfer is NOT timed).
    block_until_ready() forces JAX's async dispatch to complete. The first call
    is an untimed warm-up (JIT compile); the budget is checked against a single
    post-compile execution."""
    fn(*args).block_until_ready()                      # warm-up: compile (untimed)

    t0 = time.perf_counter()
    fn(*args).block_until_ready()                      # gate: one compiled execution
    if budget is not None and (time.perf_counter() - t0) > budget:
        return Timing(math.inf, math.inf)

    for _ in range(n_warmup):
        fn(*args).block_until_ready()

    times = []
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        fn(*args).block_until_ready()
        times.append(time.perf_counter() - t0)
    times = np.sort(np.asarray(times, dtype=float))
    mean = sum(times) / len(times)
    std = float(times.std(ddof=1)) if times.size > 1 else 0.0
    return Timing(mean, std)


def _bench_callable(run, n_warmup=5, n_repeat=30, budget=TIME_BUDGET_S, block=False):
    """Wall-clock analogue of _bench for a zero-arg callable (the solver runners).

    Same protocol -- untimed warm-up, one budget-gated execution, then n_repeat
    timed runs reduced to Timing(mean, std). block=True calls .block_until_ready()
    on the result (needed for the JAX dense solver; the scipy solver is synchronous
    so its default block=False is correct)."""
    def call():
        r = run()
        if block:
            r.block_until_ready()
        return r

    call()                                             # warm-up (untimed)

    t0 = time.perf_counter()
    call()                                             # gate: one execution
    if budget is not None and (time.perf_counter() - t0) > budget:
        return Timing(math.inf, math.inf)

    for _ in range(n_warmup):
        call()

    times = []
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        call()
        times.append(time.perf_counter() - t0)
    times = np.sort(np.asarray(times, dtype=float))
    mean = sum(times) / len(times)
    std = float(times.std(ddof=1)) if times.size > 1 else 0.0
    return Timing(mean, std)


# Width of each timing column; wide enough for the "mean +- std" cells below.
_COL_W = 24


def _ms(t):
    """Format a Timing (or a status string / None) as 'mean +- std' in ms."""
    if isinstance(t, str):
        return t
    if t is None or math.isinf(t.mean):
        return "  --  "
    return f"{t.mean * 1e3:.3f} +- {t.std * 1e3:.3f}"


def _baseline_keys_present(col_keys):
    """The solver-baseline columns among col_keys, in display order."""
    return [k for k in ("solve_scipy", "solve_jax_cpu", "solve_jax_gpu") if k in col_keys]


def _primary_baseline_key(col_keys):
    """The column used for the par/solve ratio: prefer scipy, else the first
    available solver column."""
    bks = _baseline_keys_present(col_keys)
    if "solve_scipy" in bks:
        return "solve_scipy"
    return bks[0] if bks else None


def _print_header(col_keys):
    cols = "".join(f"{k:>{_COL_W}}" for k in col_keys)
    has_base = _primary_baseline_key(col_keys) is not None
    extra = f"{'speedup':>10}" + (f"{'par/solve':>12}" if has_base else "")
    print(f"{'N':>12}{'C':>6}{cols}{extra}")
    print("-" * (12 + 6 + _COL_W * len(col_keys) + 10 + (12 if has_base else 0)))


def _print_row(row, col_keys):
    cells = "".join(f"{_ms(row[k]):>{_COL_W}}" for k in col_keys)
    seqs = [row[k].mean for k in col_keys
            if k.startswith("seq") and isinstance(row.get(k), Timing) and math.isfinite(row[k].mean)]
    pars = [row[k].mean for k in col_keys
            if k.startswith("par") and isinstance(row.get(k), Timing) and math.isfinite(row[k].mean)]
    speed = f"{min(seqs) / min(pars):.1f}x" if seqs and pars else "--"
    extra = f"{speed:>10}"
    base_key = _primary_baseline_key(col_keys)
    if base_key is not None:
        base = row.get(base_key)
        base_ok = isinstance(base, Timing) and math.isfinite(base.mean)
        vs = f"{base.mean / min(pars):.1f}x" if (base_ok and pars) else "--"
        extra += f"{vs:>12}"
    print(f"{row['N']:>12}{row['C']:>6}{cells}{extra}")

def run_sweep(kind, C_values, N_values, budget=TIME_BUDGET_S, max_bytes=None, seed=0,
              include_solver=None, include_solver_jax=False, save_inputs_dir=None,
              include_tensorec=None, include_tensorpec=None):
    """Sweep all available {CPU, GPU} x {sequential, parallel} scan configurations
    against the co-author's linear-solve baseline(s).

    kind:      "boolean", "prob_nolog", or "prob".
    budget:    per-configuration time cap in seconds (see _bench); larger N at the
               same C are skipped once a configuration exceeds it.
    max_bytes: if set, (N, C) pairs whose scan arrays would not fit are skipped
               before allocation. Also caps the DENSE jax-solver matrix
               (M*M float32, M = C*C*N), so the dense baseline drops out well
               before the sparse scans do.
    include_solver:     include the scipy_solver baseline column ("solve_scipy",
                        CPU sparse). Default True (scipy is always present). This
                        replaces the old Tensor-EC / Tensor-pEC columns.
    include_solver_jax: also include the dense jax_solver baseline on every
                        available device ("solve_jax_cpu", "solve_jax_gpu").
                        Default False: dense O(M^2) memory, only small M.
    include_tensorec / include_tensorpec: DEPRECATED aliases kept for backward
                        compatibility -- either, if given True, turns on
                        include_solver (the solver now stands in for both).

    Returns the list of result rows; each row maps a column key like "seq_gpu" or
    "solve_scipy" to a Timing (or None if skipped)."""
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
    if include_solver is None:
        if include_tensorec or include_tensorpec:
            include_solver = True
        else:
            include_solver = True   # solver baseline is on by default (scipy always available)

    is_prob = kind in ("prob_nolog", "prob")

    # When any solver baseline participates, feed every method well-formed
    # interval data so the scan and the solve compute the same holdsAt (the scans
    # are data-independent, so their timings are unaffected by the switch).
    if include_solver or include_solver_jax:
        make_inputs = random_prob_interval_inputs if is_prob else random_interval_inputs
    else:
        make_inputs = random_prob_inputs if is_prob else random_boolean_inputs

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
    if include_solver:
        col_keys.append("solve_scipy")                    # CPU scipy sparse solve
    jax_solve_devs = []
    if include_solver_jax:
        for dev_label, dev in (("cpu", _device("cpu")), ("gpu", _device("gpu"))):
            if dev is not None:
                jax_solve_devs.append((dev_label, dev))
                col_keys.append(f"solve_jax_{dev_label}")  # dense jax solve

    print(f"\n=== {kind} sweep (budget {budget}s/config) ===")
    if include_solver:
        print("[solve_scipy] timing the co-author's scipy_solver (bidiagonal "
              "spsolve_triangular, CPU/scipy); inputs are well-formed intervals so "
              "every method computes the identical holdsAt.")
    if include_solver_jax:
        print("[solve_jax_*] timing the co-author's jax_solver (DENSE triangular "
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
            if include_solver:
                if "solve_scipy" in skipped:
                    row["solve_scipy"] = None
                else:
                    Bf, Cf = solver_BC(inputs)
                    try:
                        runner = _scipy_solve_runner(Bf, Cf, method)
                        dt = _bench_callable(runner, budget=budget)
                        if math.isinf(dt.mean):
                            skipped.add("solve_scipy")
                            row["solve_scipy"] = "TIME"
                            print(f"[solve_scipy] N={N} C={C}: exceeded {budget}s; skipping larger N")
                        else:
                            row["solve_scipy"] = dt
                    except (RuntimeError, MemoryError) as e:
                        skipped.add("solve_scipy")
                        row["solve_scipy"] = "OOM"
                        print(f"[solve_scipy] N={N} C={C}: {type(e).__name__} ({e}); skipping larger N")

            # --- dense jax_solver baseline on each device ---
            for dev_label, dev in jax_solve_devs:
                key = f"solve_jax_{dev_label}"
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

# ===========================================================================
# Real-data inertia benchmark (e.g. CAVIAR, BREST)
# ===========================================================================
# The sweeps above synthesise dense (N, C, C) inputs. This section runs the SAME
# comparison -- {sequential, parallel} x {CPU, GPU} JAX scans plus the co-author's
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


def run_real_sweep(npz_path, dataset_label="real", kind="boolean", fluents=None,
                   arities=None, chunk_selection="largest", n_values=None, n_steps=5,
                   budget=TIME_BUDGET_S, max_bytes=None, include_solver=None,
                   include_solver_jax=False, include_tensorec=None, check_correctness=True):
    """Benchmark {seq, par} x {CPU, GPU} JAX scans + the co-author's linear-solve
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
    include_solver_jax: also the dense jax_solver baseline ("solve_jax_cpu/gpu").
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
        print(f"[solve_scipy] timing the co-author's scipy_solver ({space}, CPU/scipy) "
              "on the real initiation/termination tensors, query boundary forced.")
    if include_solver_jax:
        print("[solve_jax_*] timing the co-author's jax_solver (DENSE); drops out for large M.")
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

                # dense jax_solver baseline on each device.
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
    # co-author's linear-solve baseline (scipy_solver on CPU; add
    # include_solver_jax=True for the dense GPU/CPU jax_solver). The data is a
    # directory of scipy.sparse files per dataset (caviar_crisp/, brest_crisp/,
    # ...), loaded with scipy.sparse.load_npz and kept sparse into the solver. Each
    # chunk is an independent timeline, so N is swept only up to that matrix's own
    # time dimension. "largest" benchmarks the biggest chunk of each fluent.

    # CAVIAR: crisp Boolean inertia (N=26452 -- fits dense easily).
    #run_caviar_real_sweep(chunk_selection="largest",
    #                      data_dir="/home/periklis/frameworks/parallel-ec/data/inertia_eval_input/real")

    # BREST (1102 x ~1.05M per matrix): the dense scans only run at truncated N, so
    # bound them with max_bytes; the sparse scipy_solver column can take larger N.
    # run_brest_real_sweep(chunk_selection="largest", max_bytes=2 ** 31, data_dir="/home/periklis/frameworks/parallel-ec/data/inertia_eval_input/real")

    # Probabilistic data (same directory/sparse layout, probabilities in the cells).
    # kind="prob_nolog" times prob_nolog_ec vs scipy_solver in linear space;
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
    # The scipy_solver baseline column is on by default; add include_solver_jax=True
    # for the dense jax_solver (small M only). The old include_tensorec /
    # include_tensorpec flags still work (they now switch on include_solver).
    
    C_values = [2 ** i for i in range(3, 4)]
    N_values = [2 ** i for i in range(2, 33)]
    
    run_sweep(
        "boolean",
        C_values=C_values,
        N_values=N_values,
        budget=TIME_BUDGET_S,
        max_bytes=2 ** 31,
        save_inputs_dir=None,
        include_solver=True,          # scipy_solver baseline (was include_tensorec=True)
        include_solver_jax=True,    # also the dense jax_solver (CPU/GPU), small M
    )

    '''
    run_sweep(
        "prob_nolog",
        C_values=C_values,
        N_values=N_values,
        budget=TIME_BUDGET_S,
        max_bytes=2 ** 31,
        save_inputs_dir=None,
        include_solver=True,          # was include_tensorpec=True
        include_solver_jax=True,
    )
    '''
    
    '''
    run_sweep(
        "prob",
        C_values=C_values,
        N_values=N_values,
        budget=TIME_BUDGET_S,
        max_bytes=2 ** 31,
        save_inputs_dir=None,
        include_solver=True,
        include_solver_jax=True,
    )
    '''
