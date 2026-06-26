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
    """Probabilistic inertia in log space. Same LINEAR inputs as _prob.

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

    Takes the SAME linear-probability inputs as prob_ec and returns log(ph), so
    the scan's cumulative products never underflow. Recover ph with jnp.exp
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
    (boolean_ec) and the Tensor-EC interval walk compute the IDENTICAL holdsAt:
    every initiation opens an interval that a strictly later termination closes,
    so the two definitions of "holds" coincide cell-for-cell. Independent
    Bernoulli inputs (random_boolean_inputs) do NOT have this property -- an
    initiation that lands inside an already-open interval is a no-op for the
    recurrence but is handled differently by the interval walk, so on Bernoulli
    data the two methods would be timing DIFFERENT functions. To benchmark the
    scan against Tensor-EC on the same bits, feed both this generator.

    p sets the event rate (expected interval pairs per active row ~ p*(N-2)/2);
    density in [0, 1] is the fraction of the C*C fluent-value-pair rows that
    carry any events. The scans are data-independent (dense (N, C, C), identical
    ops regardless of contents), so neither p nor density changes their timing --
    both only scale the Tensor-EC interval-walk workload (its nonzero count).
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
    # i*C + j to FVP (i, j), matching Tensor-EC's en_pos = i*C + j convention and
    # the (N, C, C) layout the scans use. _to_tec_sparse is the exact inverse.
    iota = init_rt.T.reshape(N, C, C)
    tau = term_rt.T.reshape(N, C, C)
    return jnp.asarray(iota), jnp.asarray(tau)


def random_prob_interval_inputs(N, C=1, seed=0, p=0.1, density=1.0, p_lo=0.1, p_hi=0.4):
    """Well-formed random *probabilistic* EC input: sparse probabilistic
    initiation/termination events, returned as the SAME (p_iota, p_nu_tau,
    p_iota_nu_tau) triple of (N, C, C) float arrays that random_prob_inputs
    returns -- the probabilistic analogue of random_interval_inputs.

    Why a dedicated probabilistic generator. On these inputs the probabilistic
    scans (prob_nolog_ec / prob_ec) and the Tensor-pEC sparse solve compute the
    IDENTICAL holdsAt probability tensor, because all three evaluate the same
    single-step recurrence h[t] = a[t-1] h[t-1] + b[t-1] with a = P(neither
    initiated nor terminated), b = P(initiated), h0 = 0. Two properties make the
    two methods coincide cell-for-cell:
      * Events are confined to t in [1, N-2] (t=0 and t=N-1 left event-free).
        Tensor-pEC flattens every FVP timeline into one vector and uses termAtQt
        to force the last column broken; with the boundaries free that forcing
        only decouples the FVP rows -- which is exactly how the scans treat each
        FVP as an independent timeline.
      * Initiation and termination events never co-occur in the same cell (they
        sit on disjoint time points), so the joint P(init and not-term) is
        pinned: it equals p_iota at an init cell (termination impossible there)
        and 0 at a termination cell, which is what np.minimum(p_iota, p_nu_tau)
        returns. a then stays in [1 - p_hi, 1] and b in {0} U [p_lo, p_hi].

    p sets the event rate (expected probabilistic interval pairs per active row
    ~ p*(N-2)/2); density in [0, 1] is the fraction of the C*C FVP rows carrying
    any events; [p_lo, p_hi] is the per-event probability range. As with the
    Boolean generator the scans are data-independent (dense (N, C, C), identical
    ops regardless of contents), so none of these change their timing -- they
    only scale the Tensor-pEC input (its nonzero count); the solve itself is a
    dense bidiagonal spsolve of size C**2 * N either way.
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

    # (C^2, N) row=FVP, col=time -> (N, C, C). The C-order reshape sends row
    # i*C + j to FVP (i, j), matching Tensor-pEC's en_pos convention and the
    # (N, C, C) layout the scans use; _to_tpec_sparse is the exact inverse.
    p_iota = p_iota_rt.T.reshape(N, C, C)
    p_nu_tau = p_nu_tau_rt.T.reshape(N, C, C)
    p_iota_nu_tau = p_iota_nu_tau_rt.T.reshape(N, C, C)
    return jnp.asarray(p_iota), jnp.asarray(p_nu_tau), jnp.asarray(p_iota_nu_tau)

# ===========================================================================
# Tensor-EC bridge
# ===========================================================================
# Optional. Lets the benchmark time the holdsAt-tensor computation of the
# Tensor-EC framework (src.processSimpleFluents.SimpleFluent.__holdsAtMatrix__,
# the default "inertia" path) alongside the JAX sequential and parallel scans,
# on the *same* inputs. Tensor-EC is a scipy-sparse, single-threaded CPU method,
# so its column is always CPU regardless of the JAX backend.
#
# Discovery: set the environment variable TENSOR_EC_DIR to the Tensor-EC
# directory, or place that directory next to this file (or its parent) as
# "Tensor-EC". If it cannot be found/imported, the bridge stays disabled and the
# benchmark runs exactly as before (the Tensor-EC column is simply omitted).

import os as _os
import sys as _sys

_TEC_FLUENT = ("moving", "true")   # arbitrary stand-in for f(X, Y) = v; only the shape matters
_TENSOR_EC_IMPORT_ERROR = None

LINEAR_FLAG_TENSOREC = False


def _locate_tensor_ec():
    """Return an absolute path to a Tensor-EC directory, or None."""
    cands = []
    env = _os.environ.get("TENSOR_EC_DIR")
    if env:
        cands.append(env)
    try:
        here = _os.path.dirname(_os.path.abspath(__file__))
    except NameError:                              # __file__ undefined (e.g. REPL)
        here = _os.getcwd()
    for base in (_os.getcwd(), here):
        cands += [_os.path.join(base, "Tensor-EC"),
                  _os.path.join(base, "..", "Tensor-EC"),
                  base]                            # in case we are run from inside Tensor-EC
    for c in cands:
        if c and _os.path.isfile(_os.path.join(c, "src", "processSimpleFluents.py")):
            return _os.path.abspath(c)
    return None


_TEC_DIR = _locate_tensor_ec()
_TENSOR_EC_OK = False
if _TEC_DIR is not None:
    if _TEC_DIR not in _sys.path:
        _sys.path.insert(0, _TEC_DIR)
    try:
        from scipy import sparse as sp
        import benchmark_holdsAt as _BH                       # prepare / ensure_prepared
        from src.processSimpleFluents import SimpleFluent as _SF
        from src.eventRecognition import EventRecognition as _ER
        _TENSOR_EC_OK = True
    except Exception as _e:                        # noqa: BLE001  (any import failure -> disabled)
        _TENSOR_EC_IMPORT_ERROR = _e
        _TENSOR_EC_OK = False


def tensorec_available():
    """True iff the Tensor-EC framework was located and imported."""
    return _TENSOR_EC_OK


def _tec_prepare(C, N):
    """Configure exactly the class state __holdsAtMatrix__ reads for an ndim=2
    fluent over C entities and N time slices.

    Delegates to benchmark_holdsAt.prepare (via ensure_prepared) with
    linear=False, which sets only cheap scalar/dict state and -- crucially --
    does NOT build the dense (C**2, N) helper arrays that __updateParams__ would,
    so it stays light even for large C, N. Cached on (C, N), so repeated calls at
    the same size are free.
    """
    _BH.ensure_prepared(C, N, clock=1, linear=LINEAR_FLAG_TENSOREC)


def _to_tec_sparse(arr_NCC):
    """(N, C, C) bool/0-1 array -> (C**2, N) CSR (row = FVP, col = time).

    Inverse of the reshape in random_interval_inputs: the C-order flatten of the
    trailing (C, C) grid puts FVP (i, j) on row i*C + j, matching Tensor-EC's
    en_pos convention. Indices are sorted because the inertia walk assumes
    ascending time per row.
    """
    a = np.asarray(arr_NCC)
    N, C = a.shape[0], a.shape[1]
    m = sp.csr_matrix(np.asarray(a, dtype=float).reshape(N, C * C).T)
    m.sort_indices()
    return m


def _tec_make_runner(iota_NCC, tau_NCC, C, N):
    """Build a zero-arg callable that computes one holdsAt tensor, plus the
    fluent it writes to. The (C**2, N) inputs are built ONCE here (outside the
    timed region); the default inertia path only reads them, so they are reused
    across timed repeats with no per-call copy -- exactly the region Tensor-EC's
    own in-method process_time instrumentation measures. State that would leak
    between runs (intervals, open_interval) is reset on each call.
    """
    _tec_prepare(C, N)
    init = _to_tec_sparse(iota_NCC)
    term = _to_tec_sparse(tau_NCC)
    f = _SF.__createNewInstance__(_TEC_FLUENT, 2)

    def run():
        f.intervals = {}
        f.open_interval = None
        f.__holdsAtMatrix__(init, term, LINEAR_FLAG_TENSOREC)     # default ("inertia") path
        return f.matrix

    return run, f


def tensorec_holdsAt(iota_NCC, tau_NCC):
    """Compute one holdsAt tensor with Tensor-EC; return it as a (C**2, N) bool
    array (for correctness comparison against the scans)."""
    a = np.asarray(iota_NCC)
    N, C = a.shape[0], a.shape[1]
    run, _f = _tec_make_runner(iota_NCC, tau_NCC, C, N)
    out = run().toarray() > 0
    _SF.instances.pop(_TEC_FLUENT, None)
    return out


# ===========================================================================
# Tensor-pEC bridge (probabilistic)
# ===========================================================================
# Optional. The probabilistic analogue of the Tensor-EC bridge above: it times
# the holdsAt-tensor computation of the *probabilistic* Tensor-pEC framework
# (its src.processSimpleFluents.SimpleFluent.__holdsAtMatrix__, the linear /
# sparse-triangular-solve path) alongside the JAX probabilistic scans, on the
# *same* inputs. Tensor-pEC solves the probabilistic inertia (eq. 15) in LINEAR
# probability space via a bidiagonal spsolve, so its natural counterparts are
# prob_nolog_ec (same space) and prob_ec (same axiom, log space); both JAX
# kernels evaluate the identical single-step recurrence
#     h[t] = a[t-1] * h[t-1] + b[t-1],  a = P(neither init nor term), b = P(init),
# and so does the Tensor-pEC solve (see _tpec_make_runner for the matrix_B /
# matrix_C derivation). Like Tensor-EC it is a scipy-sparse single-threaded CPU
# method, so its column is always CPU regardless of the JAX backend.
#
# Discovery mirrors Tensor-EC: set TENSOR_PEC_DIR to the Tensor-pEC directory,
# or place that directory next to this file (or its parent) as "Tensor-pEC".
#
# Coexistence: Tensor-EC and Tensor-pEC each ship a top-level `src` package with
# a same-named `src.processSimpleFluents`, so they cannot both be imported under
# the real name. Tensor-pEC is therefore loaded in an ISOLATED module namespace
# (_import_isolated_src) that does not disturb Tensor-EC's already-imported
# `src`; the two SimpleFluent / EventRecognition classes stay fully independent
# (separate class-level state), which is required since both keep their window
# parameters and instances on the class object.

_TPEC_FLUENT = ("moving", "true")   # arbitrary stand-in for f(X, Y) = v; only the shape matters
_TENSOR_PEC_IMPORT_ERROR = None
_TPEC_ALIAS = "_tensor_pec_src"     # sys.modules namespace the isolated `src` is republished under


def _import_isolated_src(root_dir, alias):
    """Import the `src` package (and submodules) from `root_dir` into sys.modules
    under `alias` (and `alias.<submodule>`), isolated from any other top-level
    `src` package that is already imported (e.g. Tensor-EC's).

    Returns (alias_package_module, None) on success, (None, exception) on failure.

    Mechanism: snapshot and evict any cached `src*` modules, prepend `root_dir`
    so the framework's internal `from src.X import *` resolves against THIS
    directory, import `src` (its __init__ pulls in the submodules), snapshot the
    freshly loaded module objects, then restore sys.path / the original `src*`
    modules and republish the snapshot under `alias`. The module objects already
    hold direct references to one another, so renaming them in sys.modules
    afterwards does not break their cross-references.
    """
    import importlib
    real = "src"
    saved = {k: _sys.modules[k] for k in list(_sys.modules)
             if k == real or k.startswith(real + ".")}
    for k in saved:
        del _sys.modules[k]
    _sys.path.insert(0, root_dir)
    fresh, err = {}, None
    try:
        importlib.import_module(real)                  # runs src/__init__.py -> loads submodules
        fresh = {k: _sys.modules[k] for k in list(_sys.modules)
                 if k == real or k.startswith(real + ".")}
    except Exception as e:                             # noqa: BLE001
        err = e
    finally:
        try:
            _sys.path.remove(root_dir)
        except ValueError:
            pass
        for k in list(_sys.modules):
            if k == real or k.startswith(real + "."):
                del _sys.modules[k]
        _sys.modules.update(saved)                     # restore the original `src*` (if any)
    if err is not None:
        return None, err
    for k, v in fresh.items():                         # republish the snapshot under `alias`
        _sys.modules[alias + k[len(real):]] = v
    return _sys.modules.get(alias), None


def _locate_tensor_pec():
    """Return an absolute path to a Tensor-pEC directory, or None."""
    cands = []
    env = _os.environ.get("TENSOR_PEC_DIR")
    if env:
        cands.append(env)
    try:
        here = _os.path.dirname(_os.path.abspath(__file__))
    except NameError:                                  # __file__ undefined (e.g. REPL)
        here = _os.getcwd()
    for base in (_os.getcwd(), here):
        cands += [_os.path.join(base, "Tensor-pEC"),
                  _os.path.join(base, "..", "Tensor-pEC"),
                  base]                                # in case we are run from inside Tensor-pEC
    for c in cands:
        if c and _os.path.isfile(_os.path.join(c, "src", "processSimpleFluents.py")):
            return _os.path.abspath(c)
    return None


_TPEC_DIR = _locate_tensor_pec()
_TENSOR_PEC_OK = False
_TPEC_SF = None
_TPEC_ER = None
if _TPEC_DIR is not None:
    try:
        from scipy import sparse as sp                 # also imported by the Tensor-EC block; harmless
        _tpec_pkg, _tpec_err = _import_isolated_src(_TPEC_DIR, _TPEC_ALIAS)
        if _tpec_err is not None:
            raise _tpec_err
        _TPEC_SF = _sys.modules[_TPEC_ALIAS + ".processSimpleFluents"].SimpleFluent
        _TPEC_ER = _sys.modules[_TPEC_ALIAS + ".eventRecognition"].EventRecognition
        _TENSOR_PEC_OK = True
    except Exception as _e:                            # noqa: BLE001
        _TENSOR_PEC_IMPORT_ERROR = _e
        _TENSOR_PEC_OK = False


def tensorpec_available():
    """True iff the Tensor-pEC framework was located and imported."""
    return _TENSOR_PEC_OK


# Last (C, N) the Tensor-pEC class state was configured for, so repeated calls at
# the same size reuse it (the per-cell sweep changes N every step anyway).
_tpec_last_cn = None


def _tpec_prepare(C, N):
    """Configure exactly the class state the probabilistic __holdsAtMatrix__ reads
    for an ndim=2 fluent over C entities and N time slices.

    Sets only what the linear solve touches: the dimensions (dim1=C, dim2=N), the
    entity maps (for the open-interval read-back), the one-step shift U, and the
    termination-at-query-time tensors termAtQt / empty. It deliberately does NOT
    call EventRecognition.__updateParams__, because that also materialises the
    dense (dim2 x dim2) `upper` helper (O(N^2)) which the probabilistic path never
    uses and which would OOM at large N. U is built with sp.diags (O(N)) and
    termAtQt only touches the last column, so prepare stays light even for large
    C, N. Cached on (C, N).
    """
    global _tpec_last_cn
    if _tpec_last_cn == (C, N):
        return
    ER = _TPEC_ER
    ER.shape = N                                       # dim2 = shape = N time columns (0..N-1)
    ER.step = N - 2
    ER.clock = 1
    ER.dynamic_grounding = True
    ER.format_of_sparse = "csr"
    ER.initTime = 0
    ER.qt = N - 2                                      # query time; events live in [1, N-2]
    ER.map_entities = {}
    ER.inv_map_entities = {}
    ER.n_entities = 0
    for k in range(C):
        ER.__updateEntities__((str(k),))               # registers C entities -> dim1 = C
    ER.dim1 = ER.n_entities
    ER.dim2 = ER.shape
    ER.eye = np.ones((1, 1))                           # unused by the solve; set for completeness
    ER.U = sp.diags([1.0], 1, (N, N))                  # one-step shift (superdiagonal), O(N)
    ER.termAtQt = {}
    ER.empty = {}
    for dim in (1, 2):
        ER.empty[dim] = sp.csr_matrix((C ** dim, N))
        t = sp.dok_matrix((C ** dim, N))
        t[:, -1] = 1.0                                 # force termination at the query time
        ER.termAtQt[dim] = sp.csr_matrix(t)
    _tpec_last_cn = (C, N)


def _to_tpec_sparse(arr_NCC):
    """(N, C, C) float array -> (C**2, N) CSR (row = flattened FVP, col = time).

    Same layout/inverse as _to_tec_sparse: the C-order flatten of the trailing
    (C, C) grid puts FVP (i, j) on row i*C + j, matching Tensor-pEC's
    en_pos = i*C + j convention. Indices are sorted because the solve's row
    flatten assumes ascending time per FVP row.
    """
    a = np.asarray(arr_NCC, dtype=float)
    N, C = a.shape[0], a.shape[1]
    m = sp.csr_matrix(a.reshape(N, C * C).T)
    m.sort_indices()
    return m


def _tpec_make_runner(p_iota_NCC, p_nu_tau_NCC, p_iota_nu_tau_NCC, C, N):
    """Build a zero-arg callable that computes one probabilistic holdsAt tensor,
    plus the fluent it writes to.

    The probabilistic initiations/terminations are built ONCE here (outside the
    timed region) and handed to __holdsAtMatrix__ through the definition['holdsAt']
    callback, which simply returns them -- so, exactly as in the Tensor-EC bridge,
    the cost of constructing the inputs is excluded and only the holdsAt-tensor
    solve is timed. The two matrices encode the recurrence h[t]=a[t-1]h[t-1]+b[t-1]:

        matrix_B = P(initiated)                              ( = b, the fresh-init term )
        matrix_C = 1 - (P(not-term) - P(init and not-term))  ( = 1 - a, the 'broken' prob )
                   + termAtQt                                ( last column forced to 1 )

    The termAtQt term forces the last time column broken so the C-order flatten of
    all FVPs into one vector decouples cleanly at FVP-row boundaries (the inputs
    leave t=0 and t=N-1 event-free, so this only sets the boundary). State that
    would leak between runs (intervals, open_interval) is reset on each call.
    """
    _tpec_prepare(C, N)
    ER = _TPEC_ER
    matrix_B = _to_tpec_sparse(p_iota_NCC)
    broken = 1.0 - (np.asarray(p_nu_tau_NCC, dtype=float)
                    - np.asarray(p_iota_nu_tau_NCC, dtype=float))
    matrix_C = (_to_tpec_sparse(broken) + ER.termAtQt[2]).tocsr()
    matrix_C.sort_indices()
    definition = {"holdsAt": lambda open_m, term_qt: (matrix_B, matrix_C)}
    f = _TPEC_SF.__createNewInstance__(_TPEC_FLUENT, 2)
    empty2 = ER.empty[2]

    def run():
        f.intervals = {}
        f.open_interval = None
        f.__holdsAtMatrix__(definition, empty2, True)  # linear (sparse-solve) path
        return f.matrix

    return run, f


def tensorpec_holdsAt(p_iota_NCC, p_nu_tau_NCC, p_iota_nu_tau_NCC):
    """Compute one probabilistic holdsAt tensor with Tensor-pEC; return it as a
    (C**2, N) float array (for correctness comparison against prob_nolog_ec)."""
    run, _f = _tpec_make_runner(p_iota_NCC, p_nu_tau_NCC, p_iota_nu_tau_NCC,
                                np.asarray(p_iota_NCC).shape[1], np.asarray(p_iota_NCC).shape[0])
    out = run().toarray()
    _TPEC_SF.instances.pop(_TPEC_FLUENT, None)
    return out


# ===========================================================================
# Saving generated inputs to .npz (one subfolder per (N, C) pair)
# ===========================================================================

def _input_files(kind, inputs):
    """Map a kind's generated inputs onto one file per array.

    Each array is written to its own .npz, named after the array. The boolean
    kind has two inputs (iota = initiation, tau = termination); the
    probabilistic kinds have three (P(iota), P(not tau), and the joint
    P(iota and not tau)). The in-file key matches the filename stem, so a
    loader recovers the array with np.load(path)[stem].
    """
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
    """Write one compressed .npz per array under data_dir/N{N}_C{C}/.

    Arrays are copied to host with np.asarray and written with
    np.savez_compressed (DEFLATE-compressed .npz, loadable via numpy/scipy's
    np.load). Called outside any timed region, so the device->host copy never
    affects the benchmark.
    """
    folder = os.path.join(data_dir, f"N{N}_C{C}")
    os.makedirs(folder, exist_ok=True)
    for fname, key, arr in _input_files(kind, inputs):
        np.savez_compressed(os.path.join(folder, fname),
                            **{key: np.asarray(arr)})

# ===========================================================================
# Benchmarking
# ===========================================================================

# Any single configuration whose runtime exceeds this many seconds is skipped,
# and all larger N (at the same C) are skipped too. This is what keeps the slow
# sequential-on-GPU runs from stalling the sweep. Tune to taste.
TIME_BUDGET_S = 10.0


def _device(kind):
    """Return the first device of `kind`, or None if that backend is unavailable."""
    try:
        return jax.devices(kind)[0]
    except (RuntimeError, ValueError, IndexError):
        return None


class Timing(NamedTuple):
    """One benchmark result: the mean per-call time and the sample standard
    deviation of the timed runs, both in seconds. An over-budget / skipped
    configuration is represented by Timing(math.inf, math.inf)."""
    mean: float
    std: float


def _bench(fn, *args, n_warmup=5, n_repeat=30, budget=TIME_BUDGET_S):
    """Median wall-clock seconds per call, plus the sample std of the timed runs.

    Returns a Timing(mean, std). Both fields are math.inf when `budget` is
    exceeded, so callers can keep gating on isinf(result.mean) exactly as
    before; the std now travels alongside the mean everywhere the time is used.

    The inputs in *args are expected to be already device-resident, so transfer
    is NOT timed. block_until_ready() forces JAX's async dispatch to complete;
    without it we would only time work enqueueing.

    The first call is an UNtimed warm-up that triggers JIT compilation; the
    budget is then checked against a single post-compile execution, so the
    threshold reflects run time, not one-off compile time. If that one execution
    exceeds the budget we bail with inf, so a pathologically slow configuration
    (e.g. sequential-on-GPU at large N) costs ~one execution, not n_repeat.
    """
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
    #median = float(times[len(times) // 2])
    mean = sum(times)/len(times)
    std = float(times.std(ddof=1)) if times.size > 1 else 0.0  # sample std (ddof=1)
    return Timing(mean, std)

def _bench_callable(run, n_warmup=5, n_repeat=30, budget=TIME_BUDGET_S):
    """Wall-clock analogue of _bench for a zero-arg callable (the Tensor-EC
    runner). Same protocol -- untimed warm-up, a single budget-gated execution,
    then n_repeat timed runs reduced to Timing(mean, std) -- so the cell slots
    into the same table machinery as the JAX columns and is timed on the same
    clock (time.perf_counter). There is no async work to flush, so no
    block_until_ready; for a single-threaded scipy/CPU method wall time and the
    framework's internal process_time coincide to within timer noise.
    """
    run()                                              # warm-up (untimed)

    t0 = time.perf_counter()
    run()                                              # gate: one execution
    if budget is not None and (time.perf_counter() - t0) > budget:
        return Timing(math.inf, math.inf)

    for _ in range(n_warmup):
        run()

    times = []
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        run()
        times.append(time.perf_counter() - t0)
    times = np.sort(np.asarray(times, dtype=float))
    mean = sum(times) / len(times)
    std = float(times.std(ddof=1)) if times.size > 1 else 0.0
    return Timing(mean, std)


# Width of each timing column; wide enough for the "mean ± std" cells below.
_COL_W = 24


def _ms(t):
    """Format a Timing (or None) as 'mean ± std' in milliseconds."""
    if isinstance(t, str):
        return t
    if t is None or math.isinf(t.mean):
        return "  --  "
    return f"{t.mean * 1e3:.3f} ± {t.std * 1e3:.3f}"


def _print_header(col_keys, has_tec=False, has_tpec=False):
    cols = "".join(f"{k:>{_COL_W}}" for k in col_keys)
    extra = f"{'speedup':>10}" + (f"{'par/TEC':>12}" if has_tec else "") \
            + (f"{'par/TpEC':>12}" if has_tpec else "")
    print(f"{'N':>12}{'C':>6}{cols}{extra}")
    print("-" * (12 + 6 + _COL_W * len(col_keys) + 10
                 + (12 if has_tec else 0) + (12 if has_tpec else 0)))
    #print("(each cell = mean ± sample std, in ms, over n_repeat timed runs)")


def _print_row(row, col_keys, has_tec=False, has_tpec=False):
    cells = "".join(f"{_ms(row[k]):>{_COL_W}}" for k in col_keys)
    # Speedup = best sequential / best parallel (by mean), when both exist.
    seqs = [row[k].mean for k in col_keys
            if k.startswith("seq") and isinstance(row[k], Timing) and math.isfinite(row[k].mean)]
    pars = [row[k].mean for k in col_keys
            if k.startswith("par") and isinstance(row[k], Timing) and math.isfinite(row[k].mean)]
    speed = f"{min(seqs) / min(pars):.1f}x" if seqs and pars else "--"
    extra = f"{speed:>10}"
    if has_tec:
        # How much faster the best parallel scan is than Tensor-EC's holdsAt.
        tec = row.get("tensorec")
        tec_ok = isinstance(tec, Timing) and math.isfinite(tec.mean)
        vs = f"{tec.mean / min(pars):.1f}x" if (tec_ok and pars) else "--"
        extra += f"{vs:>12}"
    if has_tpec:
        # How much faster the best parallel scan is than Tensor-pEC's holdsAt.
        tpec = row.get("tensorpec")
        tpec_ok = isinstance(tpec, Timing) and math.isfinite(tpec.mean)
        vs = f"{tpec.mean / min(pars):.1f}x" if (tpec_ok and pars) else "--"
        extra += f"{vs:>12}"
    print(f"{row['N']:>12}{row['C']:>6}{cells}{extra}")


def run_sweep(kind, C_values, N_values, budget=TIME_BUDGET_S, max_bytes=None, seed=0,
              include_tensorec=None, include_tensorpec=None, save_inputs_dir=None):
    """Sweep all available {CPU, GPU} x {sequential, parallel} configurations.

    kind:      "boolean", "prob_nolog", or "prob".
    budget:    per-configuration time cap in seconds (see _bench); larger N at the
               same C are skipped once a configuration exceeds it.
    max_bytes: if set, (N, C) pairs whose arrays would not fit are skipped before
               allocation, so the sweep never OOMs the device. A single input is
               N*C*C * (1 byte bool | 4 byte float); the scan needs several copies,
               hence the conservative x8 factor below.

    Returns the list of result rows; each row maps a column key like "seq_gpu" to
    a mean time in seconds (or None if skipped).
    """
    if kind == "boolean":
        make_inputs = random_boolean_inputs
        seq = functools.partial(boolean_ec, parallel=False)
        par = functools.partial(boolean_ec, parallel=True)
        bytes_per_elem = 1
    elif kind == "prob_nolog":
        make_inputs = random_prob_inputs
        seq = functools.partial(prob_nolog_ec, parallel=False)
        par = functools.partial(prob_nolog_ec, parallel=True)
        bytes_per_elem = 4
    elif kind == "prob":
        make_inputs = random_prob_inputs
        seq = functools.partial(prob_ec, parallel=False)
        par = functools.partial(prob_ec, parallel=True)
        bytes_per_elem = 4
    else:
        raise ValueError(kind)
    # Resolve whether Tensor-EC participates in this sweep.
    if include_tensorec is None:
        include_tec = (kind == "boolean") and tensorec_available()
    elif include_tensorec:
        if kind != "boolean":
            print(f"[info] include_tensorec ignored for kind={kind!r} "
                  f"(Tensor-EC's holdsAt is the deterministic Boolean axiom).")
            include_tec = False
        elif not tensorec_available():
            hint = f" ({_TENSOR_EC_IMPORT_ERROR})" if _TENSOR_EC_IMPORT_ERROR else ""
            print("[info] include_tensorec requested but Tensor-EC was not found; "
                  "set TENSOR_EC_DIR to its directory." + hint)
            include_tec = False
        else:
            include_tec = True
    else:
        include_tec = False

    # Resolve whether Tensor-pEC participates. It is the probabilistic baseline,
    # so it attaches to the prob_nolog / prob sweeps (the probabilistic inertia),
    # never to the Boolean one.
    _PROB_KINDS = ("prob_nolog", "prob")
    if include_tensorpec is None:
        include_tpec = (kind in _PROB_KINDS) and tensorpec_available()
    elif include_tensorpec:
        if kind not in _PROB_KINDS:
            print(f"[info] include_tensorpec ignored for kind={kind!r} "
                  f"(Tensor-pEC's holdsAt is the probabilistic inertia axiom).")
            include_tpec = False
        elif not tensorpec_available():
            hint = f" ({_TENSOR_PEC_IMPORT_ERROR})" if _TENSOR_PEC_IMPORT_ERROR else ""
            print("[info] include_tensorpec requested but Tensor-pEC was not found; "
                  "set TENSOR_PEC_DIR to its directory." + hint)
            include_tpec = False
        else:
            include_tpec = True
    else:
        include_tpec = False

    # With Tensor-EC in the mix, feed every method well-formed interval data so
    # they all compute the same holdsAt (see random_interval_inputs). The scans
    # are data-independent, so their timings are unaffected by the switch.
    if include_tec:
        make_inputs = random_interval_inputs
    # Likewise for Tensor-pEC: well-formed sparse probabilistic intervals on which
    # the scans and the sparse solve compute the identical holdsAt probabilities.
    if include_tpec:
        make_inputs = random_prob_interval_inputs

    def fits(N, C):
        return max_bytes is None or N * C * C * bytes_per_elem * 2 <= max_bytes

    # (algorithm label, device label, device, fn) for every available device.
    configs = []
    for dev_label, dev in (("cpu", _device("cpu")), ("gpu", _device("gpu"))):
        if dev is None:
            print(f"[info] no {dev_label} backend; skipping {dev_label} columns")
            continue
        configs.append(("seq", dev_label, dev, seq))
        configs.append(("par", dev_label, dev, par))

    col_keys = [f"{a}_{d}" for (a, d, _, _) in configs]
    if include_tec:
        col_keys.append("tensorec")               # scipy-sparse CPU holdsAt (Tensor-EC)
    if include_tpec:
        col_keys.append("tensorpec")              # scipy-sparse CPU holdsAt (Tensor-pEC)

    print(f"\n=== {kind} sweep (budget {budget}s/config) ===")
    if include_tec:
        print("[tensorec] timing Tensor-EC SimpleFluent.__holdsAtMatrix__ (inertia "
              "path, CPU/scipy); inputs are well-formed intervals so every method "
              "computes the identical holdsAt.")
    if include_tpec:
        print("[tensorpec] timing Tensor-pEC SimpleFluent.__holdsAtMatrix__ (linear "
              "sparse-solve path, CPU/scipy); inputs are well-formed probabilistic "
              "intervals so every method computes the identical holdsAt.")
    _print_header(col_keys, has_tec=include_tec, has_tpec=include_tpec)

    rows = []
    for C in C_values:
        skipped = set()  # (algo, device) that blew the budget at this C
        for N in N_values:
            if not fits(N, C):
                continue                        # too large to allocate; skip
            inputs = make_inputs(N, C, seed)
            if save_inputs_dir is not None:
                _save_inputs(kind, inputs, N, C, save_inputs_dir)
            row = {"N": N, "C": C}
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
                    row[key] = dt               # Timing(mean, std)

            # Tensor-EC column. Built from the same host arrays as the scans;
            # the (C**2, N) CSR conversion and class-state setup happen outside
            # the timed region (inside _tec_make_runner), matching the work the
            # framework's own holdsAt timer measures.
            if include_tec:
                if "tensorec" in skipped:
                    row["tensorec"] = None
                else:
                    iota_np = np.asarray(inputs[0]); tau_np = np.asarray(inputs[1])
                    try:
                        runner, _f = _tec_make_runner(iota_np, tau_np, C, N)
                        dt = _bench_callable(runner, budget=budget)
                        _SF.instances.pop(_TEC_FLUENT, None)
                        if math.isinf(dt.mean):
                            skipped.add("tensorec")
                            row["tensorec"] = "TIME"           # exceeded the budget
                            print(f"[tensorec] N={N} C={C}: exceeded {budget}s budget; skipping larger N")
                        else:
                            row["tensorec"] = dt
                    except (RuntimeError, MemoryError) as e:
                        _SF.instances.pop(_TEC_FLUENT, None)
                        skipped.add("tensorec")
                        row["tensorec"] = "OOM"                # ran out of memory building/walking holdsAt
                        print(f"[tensorec] N={N} C={C}: {type(e).__name__} ({e}); skipping larger N")

            # Tensor-pEC column. As with Tensor-EC, the probabilistic
            # initiations/terminations (matrix_B / matrix_C) are built from the
            # same host arrays OUTSIDE the timed region (inside _tpec_make_runner);
            # only the linear holdsAt solve is timed, matching the framework's own
            # in-method holdsAt timer.
            if include_tpec:
                if "tensorpec" in skipped:
                    row["tensorpec"] = None
                else:
                    p_iota_np = np.asarray(inputs[0]); p_nu_tau_np = np.asarray(inputs[1]); p_iont_np = np.asarray(inputs[2])
                    try:
                        runner, _f = _tpec_make_runner(p_iota_np, p_nu_tau_np, p_iont_np, C, N)
                        dt = _bench_callable(runner, budget=budget)
                        _TPEC_SF.instances.pop(_TPEC_FLUENT, None)
                        if math.isinf(dt.mean):
                            skipped.add("tensorpec")
                            row["tensorpec"] = "TIME"           # exceeded the budget
                            print(f"[tensorpec] N={N} C={C}: exceeded {budget}s budget; skipping larger N")
                        else:
                            row["tensorpec"] = dt
                    except (RuntimeError, MemoryError) as e:
                        _TPEC_SF.instances.pop(_TPEC_FLUENT, None)
                        skipped.add("tensorpec")
                        row["tensorpec"] = "OOM"                # solver ran out of memory
                        print(f"[tensorpec] N={N} C={C}: {type(e).__name__} ({e}); skipping larger N")

            rows.append(row)
            _print_row(row, col_keys, has_tec=include_tec, has_tpec=include_tpec)
        print()
    return rows


if __name__ == "__main__":
    print(f"JAX backend: {jax.default_backend()}, devices: {jax.devices()}\n")
    #_correctness()
    #_underflow_demo()

    # Boolean sweep. C=1 is the scalar case; C>1 is the tensor case.
    # N stepped by powers of two so the monotonic per-C skip wastes at most one
    # over-budget run when a configuration (e.g. sequential-on-GPU) gets too slow.
    # max_bytes keeps the largest (N, C) pairs from OOMing a 24 GB GPU.

    C_values = [2**i for i in range(10,12)] #15)]
    N_values = [2**i for i in range(10,33)]

    run_sweep(
        "boolean",
        C_values=C_values,
        N_values=N_values,
        budget=TIME_BUDGET_S,
        max_bytes= 2 ** 31, 
        save_inputs_dir=None, 
        include_tensorec=True,
    )

    '''
    run_sweep(
        "prob_nolog",
        C_values=C_values,
        N_values=N_values,
        budget=TIME_BUDGET_S,
        max_bytes= 2 ** 31,
        save_inputs_dir=None,
        include_tensorpec=True,
    )
    '''
    
    '''
    run_sweep(
        "prob",
        C_values=C_values,
        N_values=N_values,
        budget=TIME_BUDGET_S,
        max_bytes= 2 ** 31,
        save_inputs_dir=None,
        include_tensorpec=True,
    )
    '''

    # Estimate the GPU's effective parallel width P for the Boolean parallel scan.
    # Wide, fine N sweep at small C so the depth-bound -> throughput-bound knee is
    # well sampled. Run a couple of C values; P_eff scales with C^2.
    #determine_P("boolean", C=1, N_values=[2 ** k for k in range(10, 27)], device_kind="gpu", budget=TIME_BUDGET_S)
    '''  
    determine_P_stats(
        "boolean",
        C=1,
        N_values=[2 ** k for k in range(10, 28)],
        n_seeds=100,
        n_repeat=50,
        budget=TIME_BUDGET_S,
        max_bytes=18 * 2 ** 30,
    )
    '''
