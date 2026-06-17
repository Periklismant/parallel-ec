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
    _BH.ensure_prepared(C, N, clock=1, linear=True)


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
        f.__holdsAtMatrix__(init, term, False)     # default ("inertia") path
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
    if t is None or math.isinf(t.mean):
        return "  --  "
    return f"{t.mean * 1e3:.3f} ± {t.std * 1e3:.3f}"


def _print_header(col_keys, has_tec=False):
    cols = "".join(f"{k:>{_COL_W}}" for k in col_keys)
    extra = f"{'speedup':>10}" + (f"{'par/TEC':>12}" if has_tec else "")
    print(f"{'N':>12}{'C':>6}{cols}{extra}")
    print("-" * (12 + 6 + _COL_W * len(col_keys) + 10 + (12 if has_tec else 0)))
    #print("(each cell = mean ± sample std, in ms, over n_repeat timed runs)")


def _print_row(row, col_keys, has_tec=False):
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
    print(f"{row['N']:>12}{row['C']:>6}{cells}{extra}")


def run_sweep(kind, C_values, N_values, budget=TIME_BUDGET_S, max_bytes=None, seed=0, include_tensorec=None, save_inputs_dir=None):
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

    # With Tensor-EC in the mix, feed every method well-formed interval data so
    # they all compute the same holdsAt (see random_interval_inputs). The scans
    # are data-independent, so their timings are unaffected by the switch.
    if include_tec:
        make_inputs = random_interval_inputs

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

    print(f"\n=== {kind} sweep (budget {budget}s/config) ===")
    if include_tec:
        print("[tensorec] timing Tensor-EC SimpleFluent.__holdsAtMatrix__ (inertia "
              "path, CPU/scipy); inputs are well-formed intervals so every method "
              "computes the identical holdsAt.")
    _print_header(col_keys, has_tec=include_tec)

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
                    iota_np = np.asarray(inputs[0])
                    tau_np = np.asarray(inputs[1])
                    runner, _f = _tec_make_runner(iota_np, tau_np, C, N)
                    dt = _bench_callable(runner, budget=budget)
                    _SF.instances.pop(_TEC_FLUENT, None)
                    if math.isinf(dt.mean):
                        skipped.add("tensorec")
                        row["tensorec"] = None
                    else:
                        row["tensorec"] = dt

            rows.append(row)
            _print_row(row, col_keys, has_tec=include_tec)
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

    C_values = [2**i for i in range(3, 15, 3)] # [2**i for i in range(0,15)]
    N_values = [2**i for i in range(10, 33, 3)] # [2**i for i in range(10,33)]

    run_sweep(
        "boolean",
        C_values=C_values,
        N_values=N_values,
        budget=TIME_BUDGET_S,
        max_bytes= 2 ** 31, 
        save_inputs_dir=None, 
        include_tensorec=True,
    )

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
