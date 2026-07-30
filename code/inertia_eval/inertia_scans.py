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
    """Parameter-pair composition for semiring `sr`, mirroring function composition (Definition 2).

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
    """Apply the inertia recurrence given precomputed parameter arrays a, b. (eq. 9 and 15)"""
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
    '''Inertia computation for the Boolean case from iota and tau arrays (eq. 7 via eq. 9)'''
    iota = jnp.asarray(iota, jnp.bool_)
    tau = jnp.asarray(tau, jnp.bool_)
    a = ~_shift(tau, tau0)        # a_t = not tau[t-1]
    b = _shift(iota, iota0)       # b_t = iota[t-1]
    h0 = jnp.broadcast_to(jnp.asarray(h0, jnp.bool_), iota.shape[1:])
    return _inertia(a, b, h0, BOOL, parallel)


def _prob_nolog(p_iota, p_nu_tau, p_iota_nu_tau,
          ph0, p_iota0, p_nu_tau0, p_iota_nu_tau0, parallel):
    '''Inertia computation for the probabilistic case from iota, nu_tau and iota_nu_tau arrays (eq. 13 via eq. 15)'''
    p_iota = jnp.asarray(p_iota, PROB_DTYPE)
    p_nu_tau = jnp.asarray(p_nu_tau, PROB_DTYPE)
    p_iota_nu_tau = jnp.asarray(p_iota_nu_tau, PROB_DTYPE)
    a = _shift(p_nu_tau, p_nu_tau0) - _shift(p_iota_nu_tau, p_iota_nu_tau0)
    b = _shift(p_iota, p_iota0)
    ph0 = jnp.broadcast_to(jnp.asarray(ph0, PROB_DTYPE), p_iota.shape[1:])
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
    p_iota = jnp.asarray(p_iota, PROB_DTYPE)
    p_nu_tau = jnp.asarray(p_nu_tau, PROB_DTYPE)
    p_iota_nu_tau = jnp.asarray(p_iota_nu_tau, PROB_DTYPE)
    a = _shift(p_nu_tau, p_nu_tau0) - _shift(p_iota_nu_tau, p_iota_nu_tau0)
    b = _shift(p_iota, p_iota0)
    la = jnp.log(jnp.maximum(a, 0.0))   # clamp float noise below 0 -> log = -inf
    lb = jnp.log(b)
    lph0 = jnp.broadcast_to(jnp.log(jnp.asarray(ph0, PROB_DTYPE)), p_iota.shape[1:])
    return _inertia(la, lb, lph0, PROB, parallel)


# ===========================================================================
# Public API. One function per semiring; the single `parallel` flag selects
# the algorithm. `parallel` is a static jit argument (it picks the control flow).
# ===========================================================================

@functools.partial(jax.jit, static_argnames=("parallel",))
def boolean_ec(iota, tau, *, h0=False, iota0=False, tau0=False, parallel=True):
    """Deterministic inertia (eq. 7). iota, tau: bool arrays, shape (N, ...). Returns h."""
    return _boolean(iota, tau, h0, iota0, tau0, parallel)


@functools.partial(jax.jit, static_argnames=("parallel",))
def prob_nolog_ec(p_iota, p_nu_tau, p_iota_nu_tau, *,
            ph0=0.0, p_iota0=0.0, p_nu_tau0=1.0, p_iota_nu_tau0=0.0, parallel=True):
    """Probabilistic inertia (eq. 13). Float arrays, shape (N, ...). Returns ph."""
    return _prob_nolog(p_iota, p_nu_tau, p_iota_nu_tau,
                 ph0, p_iota0, p_nu_tau0, p_iota_nu_tau0, parallel)


@functools.partial(jax.jit, static_argnames=("parallel",))
def prob_ec(p_iota, p_nu_tau, p_iota_nu_tau, *,
               ph0=0.0, p_iota0=0.0, p_nu_tau0=1.0, p_iota_nu_tau0=0.0, parallel=True):
    """Probabilistic inertia (eq. 13) computed in the PROB semiring.

    Takes the SAME linear-probability inputs as prob_nolog_ec and returns log(ph),
    so the scan's cumulative products never underflow. Recover ph with jnp.exp
    (which may itself underflow for genuinely tiny probabilities -- that is the
    point: log space keeps the information that exp / linear space would lose).
    """
    return _prob(p_iota, p_nu_tau, p_iota_nu_tau,
                    ph0, p_iota0, p_nu_tau0, p_iota_nu_tau0, parallel)


