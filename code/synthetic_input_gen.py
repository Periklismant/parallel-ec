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


# ===========================================================================
# Random inputs (time = leading axis; C=1 gives the scalar / single-FVP case)
# ===========================================================================


def random_interval_inputs(N, C=1, seed=0, p=0.1, density=1.0):
    """Well-formed random EC input: matched (initiation, termination) interval
    pairs, returned as bool arrays of shape (N, C, C).

    Why a second Boolean generator. On these inputs the deterministic scan
    (boolean_ec) and the tensor interval walk compute the IDENTICAL holdsAt:
    every initiation opens an interval that a strictly later termination closes,
    so the two definitions of "holds" coincide cell-for-cell. Independent
    Bernoulli inputs (random_boolean_inputs) do NOT have this property -- an
    initiation that lands inside an already-open interval is a no-op for the
    recurrence but is handled differently by the interval walk, so on Bernoulli
    data the two methods would be timing different functions. To benchmark the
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
    """ The probabilistic analogue of random_interval_inputs.

    On these inputs the probabilistic scans (prob_nolog_ec / prob_ec) and the
    solver baseline compute the identical holdsAt probability tensor, because all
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


