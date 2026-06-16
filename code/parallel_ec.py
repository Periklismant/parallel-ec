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


# Width of each timing column; wide enough for the "mean ± std" cells below.
_COL_W = 24


def _ms(t):
    """Format a Timing (or None) as 'mean ± std' in milliseconds."""
    if t is None or math.isinf(t.mean):
        return "  --  "
    return f"{t.mean * 1e3:.3f} ± {t.std * 1e3:.3f}"


def _print_header(col_keys):
    cols = "".join(f"{k:>{_COL_W}}" for k in col_keys)
    print(f"{'N':>12}{'C':>6}{cols}{'speedup':>10}")
    print("-" * (12 + 6 + _COL_W * len(col_keys) + 10))
    #print("(each cell = mean ± sample std, in ms, over n_repeat timed runs)")


def _print_row(row, col_keys):
    cells = "".join(f"{_ms(row[k]):>{_COL_W}}" for k in col_keys)
    # Speedup = best sequential / best parallel (by mean), when both exist.
    seqs = [row[k].mean for k in col_keys
            if k.startswith("seq") and isinstance(row[k], Timing) and math.isfinite(row[k].mean)]
    pars = [row[k].mean for k in col_keys
            if k.startswith("par") and isinstance(row[k], Timing) and math.isfinite(row[k].mean)]
    speed = f"{min(seqs) / min(pars):.1f}x" if seqs and pars else "--"
    print(f"{row['N']:>12}{row['C']:>6}{cells}{speed:>10}")


def run_sweep(kind, C_values, N_values, budget=TIME_BUDGET_S, max_bytes=None, seed=0):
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

    print(f"\n=== {kind} sweep (budget {budget}s/config) ===")
    _print_header(col_keys)

    rows = []
    for C in C_values:
        skipped = set()  # (algo, device) that blew the budget at this C
        for N in N_values:
            if not fits(N, C):
                continue                        # too large to allocate; skip
            inputs = make_inputs(N, C, seed)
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
            rows.append(row)
            _print_row(row, col_keys)
        print()
    return rows

# ===========================================================================
# Determining effective parallel width P (Brent-model fit)
# ===========================================================================

def _fit_brent(N_values, T_values):
    """Weighted least-squares fit of T(N) = a*N + b*log2(N) + c.

    Relative-error weighting (w = 1/T) so points spanning orders of magnitude
    all count; columns are rescaled for conditioning. Returns (a, b, c, max_rel).
    """
    N = np.asarray(N_values, dtype=float)
    T = np.asarray(T_values, dtype=float)
    X = np.column_stack([N, np.log2(N), np.ones_like(N)])
    w = 1.0 / T
    Xw, yw = X * w[:, None], T * w
    scale = np.linalg.norm(Xw, axis=0)
    scale[scale == 0] = 1.0
    coef, *_ = np.linalg.lstsq(Xw / scale, yw, rcond=None)
    a, b, c = coef / scale
    pred = X @ np.array([a, b, c])
    max_rel = float(np.max(np.abs(pred - T) / T))
    return float(a), float(b), float(c), max_rel


def _crossover(a, b):
    """Solve a*N = b*log2(N) for N > 1 by geometric bisection.

    None  -> throughput-bound even at the smallest N (no flat region).
    inf   -> depth-bound throughout the tested decades (never saturates).
    """
    g = lambda N: a * N - b * np.log2(N)
    lo, hi = 2.0, 1e12
    if g(lo) > 0:
        return None
    if g(hi) < 0:
        return math.inf
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if g(mid) > 0:
            hi = mid
        else:
            lo = mid
    return math.sqrt(lo * hi)


def _resolve_kind(kind):
    """Map a kind string to (make_inputs, parallel_fn, bytes_per_element)."""
    if kind == "boolean":
        return random_boolean_inputs, functools.partial(boolean_ec, parallel=True), 1
    if kind == "prob_nolog":
        return random_prob_inputs, functools.partial(prob_nolog_ec, parallel=True), 4
    if kind == "prob":
        return random_prob_inputs, functools.partial(prob_ec, parallel=True), 4
    raise ValueError(kind)


def _sweep_and_fit(fn, make_inputs, bytes_per_elem, C, N_values, dev,
                   budget, max_bytes, n_repeat, seed, record=None):
    """One seeded N-sweep of the parallel scan, then a Brent fit.

    Inputs are placed and synced before timing (transfer excluded). Returns a
    dict with the fit (a, b, c, max_rel), the sampled (Ns, Ts) and the matching
    per-N timing stds (Ss), or None if fewer than 4 points were measured. The
    fit uses the mean times (Ts); Ss carries the spread for reporting. If
    `record` is a list, (N, mean, std) rows are appended for the per-N table.
    """
    Ns, Ts, Ss = [], [], []
    for N in N_values:
        if max_bytes is not None and N * C * C * bytes_per_elem * 2 > max_bytes:
            continue
        inputs = [jax.device_put(arr, dev) for arr in make_inputs(N, C, seed)]
        for arr in inputs:
            arr.block_until_ready()             # finish transfer before timing
        t = _bench(fn, *inputs, budget=budget, n_repeat=n_repeat)
        if not math.isfinite(t.mean):
            break
        Ns.append(N)
        Ts.append(t.mean)
        Ss.append(t.std)
        if record is not None:
            record.append((N, t.mean, t.std))
    if len(Ns) < 4:
        return None
    a, b, c, max_rel = _fit_brent(Ns, Ts)
    return {"a": a, "b": b, "c": c, "max_rel": max_rel, "Ns": Ns, "Ts": Ts, "Ss": Ss}


def _extract(fit):
    """Turn a fit dict into (P, N*, throughput) or None if a<=0 or b<=0."""
    a, b = fit["a"], fit["b"]
    if not (a > 0 and b > 0):
        print(f"a = {a}")
        print(f"b = {b}")
        return None
    return {"P": 2 * b / a, "N_star": _crossover(a, b), "elems_per_s": 1.0 / a}


def determine_P(kind="boolean", C=1, N_values=None, budget=TIME_BUDGET_S,
                device_kind="gpu", max_bytes=18 * 2 ** 30, seed=0):
    """Estimate the effective parallel width P of the parallel-scan kernel.

    Times the parallel scan across N (fixed C), fits T(N) = a*N + b*log2(N) + c,
    and reports:
      * P_eff = 2b/a   -- effective combine-ops retired per depth step. For a
                          memory-bound kernel this is an effective figure tied to
                          bandwidth, NOT the literal core count.
      * crossover N*   -- where a*N = b*log2(N). Below it the run is depth-bound
                          (the log term wins; the doubled work is hidden); above
                          it is throughput-bound (the GPU is out of spare lanes).
      * throughput 1/a -- input elements per second in the saturated regime.

    Sweep at a fixed small C and over a wide geometric N range that straddles the
    expected knee. P_eff scales with C (work per time-step ~ C^2), so it is the
    effective width for THIS kernel at THIS C, not a hardware constant.
    """
    dev = _device(device_kind)
    if dev is None:
        print(f"[determine_P] no {device_kind} backend available.")
        return None
    if N_values is None:
        N_values = [2 ** k for k in range(10, 25)]

    if kind == "boolean":
        make_inputs = random_boolean_inputs
        fn = functools.partial(boolean_ec, parallel=True)
        bytes_per_elem = 1
    elif kind == "prob_nolog":
        make_inputs = random_prob_inputs
        fn = functools.partial(prob_nolog_ec, parallel=True)
        bytes_per_elem = 4
    elif kind == "prob":
        make_inputs = random_prob_inputs
        fn = functools.partial(prob_ec, parallel=True)
        bytes_per_elem = 4
    else:
        raise ValueError(kind)

    Ns, Ts, Ss = [], [], []
    print(f"\n=== determine_P: {kind} parallel scan on {device_kind}, C={C} ===")
    print(f"{'N':>12}{'T (ms)':>16}{'std (ms)':>14}")
    for N in N_values:
        if max_bytes is not None and N * C * C * bytes_per_elem * 2 > max_bytes:
            continue
        inputs = [jax.device_put(arr, dev) for arr in make_inputs(N, C, seed)]
        for arr in inputs:
            arr.block_until_ready()             # finish transfer before timing
        t = _bench(fn, *inputs, budget=budget)
        if not math.isfinite(t.mean):
            break
        Ns.append(N)
        Ts.append(t.mean)
        Ss.append(t.std)
        print(f"{N:>12}{t.mean * 1e3:>16.4f}{t.std * 1e3:>14.4f}")

    if len(Ns) < 4:
        print("[determine_P] not enough points to fit (need >= 4).")
        return None

    a, b, c, max_rel = _fit_brent(Ns, Ts)
    print(f"\nfit  T(N) = {a:.3e}*N + {b:.3e}*log2(N) + {c:.3e}"
          f"   (max relative error {max_rel:.1%})")

    out = {"a": a, "b": b, "c": c, "max_rel_err": max_rel, "Ns": Ns, "Ts": Ts, "Ss": Ss}
    if a > 0 and b > 0:
        P_eff = 2 * b / a
        Nstar = _crossover(a, b)
        thr = 1.0 / a
        out.update({"P_eff": P_eff, "N_star": Nstar, "elems_per_s": thr})
        print(f"effective P   = 2b/a = {P_eff:,.0f}")
        if Nstar is None:
            print("crossover N*  : below smallest N tested (throughput-bound throughout)")
        elif math.isinf(Nstar):
            print("crossover N*  : beyond tested range (depth-bound throughout)")
        else:
            print(f"crossover N*  = {Nstar:,.0f}   (depth-bound below, throughput-bound above)")
        print(f"throughput    = {thr:,.0f} input elem/s "
              f"(~{thr * bytes_per_elem / 1e9:.2f} GB/s of input; multiply by passes for total traffic)")
    else:
        print("[determine_P] fit gave non-positive a or b -- need a cleaner sweep "
              "(wider N, more repeats, quieter machine).")
    return out


def _summary(label, values, scale=1.0, pcts=(10, 90)):
    """Print mean + percentile range + min/max for a list of values."""
    v = np.asarray(values, dtype=float) / scale
    lo, hi = np.percentile(v, pcts)
    print(f"  {label:<16} mean {np.mean(v):.4g}   "
          f"{pcts[0]}-{pcts[1]}% [{lo:.4g}, {hi:.4g}]   "
          f"min {v.min():.4g}  max {v.max():.4g}")


def determine_P_stats(kind="boolean", C=1, N_values=None, n_seeds=30,
                      budget=TIME_BUDGET_S, device_kind="gpu",
                      max_bytes=18 * 2 ** 30, n_repeat=10, pcts=(10, 90)):
    """Estimate P over `n_seeds` independent seeded sweeps; report ranges.

    Each seed changes only the random CONTENTS of the arrays. The scan's work is
    data-independent (same shape => same operations), so the spread across seeds
    reflects run-to-run timing jitter -- clocks, scheduling, dispatch -- which is
    exactly the uncertainty error bars should capture. The reported range is the
    REPRODUCIBILITY of the estimate; the systematic uncertainty from separating
    the linear (a*N) and log (b*log2 N) terms is additional, and is reduced by a
    wider N range (more leverage in each regime), not by more seeds.

    Returns a dict of the raw per-seed P / N* / throughput lists.
    """
    dev = _device(device_kind)
    if dev is None:
        print(f"[determine_P_stats] no {device_kind} backend available.")
        return None
    if N_values is None:
        N_values = [2 ** k for k in range(10, 29)]
    make_inputs, fn, bpe = _resolve_kind(kind)

    Ps, Nstars, thrs, maxrels = [], [], [], []
    print(f"\n=== determine_P_stats: {kind} parallel scan on {device_kind}, "
          f"C={C}, {n_seeds} seeds ===")
    for s in range(n_seeds):
        fit = _sweep_and_fit(fn, make_inputs, bpe, C, N_values, dev,
                             budget, max_bytes, n_repeat, seed=s)
        if fit is None:
            print(f"  seed {s:>2}: too few points")
            continue
        maxrels.append(fit["max_rel"])
        res = _extract(fit)
        if res is None:
            print(f"  seed {s:>2}: fit rejected (a or b <= 0)")
            continue
        Ps.append(res["P"])
        thrs.append(res["elems_per_s"])
        if res["N_star"] is not None and math.isfinite(res["N_star"]):
            Nstars.append(res["N_star"])
        print(f"  seed {s:>2}: P = {res['P']:,.0f}")

    print(f"\nvalid fits: {len(Ps)}/{n_seeds}"
          + (f"   (mean max-rel-err {np.mean(maxrels):.1%})" if maxrels else ""))
    if len(Ps) < 2:
        print("[determine_P_stats] too few valid fits to summarise -- widen N range "
              "or raise n_repeat.")
        return {"P": Ps, "N_star": Nstars, "throughput": thrs}

    _summary("P_eff", Ps, pcts=pcts)
    if Nstars:
        _summary("N* (millions)", Nstars, scale=1e6, pcts=pcts)
    _summary("throughput (Gel/s)", thrs, scale=1e9, pcts=pcts)
    print(f"  (mean throughput ~{np.mean(thrs) * bpe / 1e9:.1f} GB/s of input)")
    return {"P": Ps, "N_star": Nstars, "throughput": thrs, "n_valid": len(Ps)}


# ===========================================================================
# Correctness checks + demo driver
# ===========================================================================

def _correctness():
    # Table 1 of the paper.
    iota = jnp.array([1, 0, 0, 1, 0, 1, 0, 0], dtype=jnp.bool_)
    tau = jnp.array([0, 0, 1, 0, 0, 0, 1, 0], dtype=jnp.bool_)
    expected = jnp.array([0, 1, 1, 0, 1, 1, 1, 0], dtype=jnp.bool_)

    h_par = boolean_ec(iota, tau, parallel=True)
    h_seq = boolean_ec(iota, tau, parallel=False)
    print("=== Boolean scalar (Table 1) ===")
    print(f"  par == seq:       {bool(jnp.array_equal(h_par, h_seq))}")
    print(f"  par == expected:  {bool(jnp.array_equal(h_par, expected))}")

    # Same function, matrix shape: replicate Table 1 across a (N, C, C) tensor.
    C = 4
    iota_M = jnp.broadcast_to(iota[:, None, None], (8, C, C))
    tau_M = jnp.broadcast_to(tau[:, None, None], (8, C, C))
    exp_M = jnp.broadcast_to(expected[:, None, None], (8, C, C))
    h_par_M = boolean_ec(iota_M, tau_M, parallel=True)
    h_seq_M = boolean_ec(iota_M, tau_M, parallel=False)
    print(f"=== Boolean matrix {C}x{C} (same function, replicated) ===")
    print(f"  par == expected:  {bool(jnp.array_equal(h_par_M, exp_M))}")
    print(f"  par == seq:       {bool(jnp.array_equal(h_par_M, h_seq_M))}")

    # Probabilistic: (a) 0/1 limit reproduces Table 1, (b) random matches seq.
    p_iota = iota.astype(_PROB_DTYPE)
    p_nu_tau = 1.0 - tau.astype(_PROB_DTYPE)
    p_int = p_iota * p_nu_tau
    ph_par = prob_nolog_ec(p_iota, p_nu_tau, p_int, parallel=True)
    print("=== Probabilistic scalar ===")
    print(f"  0/1 limit == expected:  "
          f"{bool(jnp.allclose(ph_par, expected.astype(_PROB_DTYPE), atol=1e-5))}")
    pr = random_prob_inputs(2 ** 14)
    diff = float(jnp.max(jnp.abs(prob_ec(*pr, parallel=True) - prob_ec(*pr, parallel=False))))
    print(f"  random par vs seq max|diff|:  {diff:.2e}")

    # Log-probabilistic: exp(log result) reproduces the linear result, and the
    # parallel and sequential log scans agree. allclose treats matching -inf
    # (the log of a zero probability) as equal, so it is the right comparison in
    # log space, where ph[0] = log(0) = -inf for the default p_iota0 = 0.
    lph_par = prob_ec(p_iota, p_nu_tau, p_int, parallel=True)
    lpr_par = prob_ec(*pr, parallel=True)
    lpr_seq = prob_ec(*pr, parallel=False)
    print("=== Log-probabilistic scalar ===")
    print(f"  exp(log) 0/1 == expected:   "
          f"{bool(jnp.allclose(jnp.exp(lph_par), expected.astype(_PROB_DTYPE), atol=1e-5))}")
    print(f"  log par allclose log seq:   "
          f"{bool(jnp.allclose(lpr_par, lpr_seq, atol=1e-4, rtol=1e-4))}")
    print(f"  exp(log) vs linear prob max|diff|:  "
          f"{float(jnp.max(jnp.abs(jnp.exp(lpr_par) - prob_ec(*pr, parallel=True)))):.2e}")
    print()


def _underflow_demo():
    """Show the dynamic-range win on a pure-persistence fluent (b == 0).

    A fluent is initiated once (at t=0, via ph0=1) and then NEITHER initiated nor
    terminated: ph[t] = (prod a) collapses geometrically. In linear float32 the
    product floors to exactly 0; in log space it keeps decaying linearly.
    """
    N = 200_000
    a_val = 0.9
    # p_iota = 0 everywhere (b == 0); p_nu_tau = a_val, p_iota_nu_tau = 0 => a = a_val.
    p_iota = jnp.zeros((N,), _PROB_DTYPE)
    p_nu_tau = jnp.full((N,), a_val, _PROB_DTYPE)
    p_int = jnp.zeros((N,), _PROB_DTYPE)

    ph = prob_nolog_ec(p_iota, p_nu_tau, p_int, ph0=1.0, parallel=True)
    lph = prob_ec(p_iota, p_nu_tau, p_int, ph0=1.0, parallel=True)

    n_zero = int(jnp.sum(ph == 0.0))
    true_log = float((N) * math.log(a_val))     # log of a_val ** N at the last step
    print("=== Underflow demo (b == 0, a = 0.9, N = 200000) ===")
    print(f"  linear: first underflow-to-0 step ~ {int(jnp.argmax(ph == 0.0))}, "
          f"{n_zero} of {N} steps are exactly 0")
    print(f"  log:    last value = {float(lph[-1]):.3f}  (exact a^N -> {true_log:.3f})")
    print(f"  linear last value = {float(ph[-1]):.3e}  (information lost)")
    print()


if __name__ == "__main__":
    print(f"JAX backend: {jax.default_backend()}, devices: {jax.devices()}\n")
    #_correctness()
    #_underflow_demo()

    # Boolean sweep. C=1 is the scalar case; C>1 is the tensor case.
    # N stepped by powers of two so the monotonic per-C skip wastes at most one
    # over-budget run when a configuration (e.g. sequential-on-GPU) gets too slow.
    # max_bytes keeps the largest (N, C) pairs from OOMing a 24 GB GPU.

    C_values = [2**i for i in range(0,15)]
    N_values = [2**i for i in range(10,33)]

    run_sweep(
        "prob",
        C_values=C_values,
        N_values=N_values,
        budget=TIME_BUDGET_S,
        max_bytes= 2 ** 31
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
