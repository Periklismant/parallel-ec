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
from config import *

__all__ = ["_device", "_print_header", "_bench", "_bench_callable", "_print_row"]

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
    return [k for k in ("tensorpec_scipy", "tensorpec_jax_cpu", "tensorpec_jax_gpu") if k in col_keys]


def _primary_baseline_key(col_keys):
    """The column used for the par/solve ratio: prefer scipy, else the first
    available solver column."""
    bks = _baseline_keys_present(col_keys)
    if "tensorpec_scipy" in bks:
        return "tensorpec_scipy"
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


