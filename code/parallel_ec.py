"""
Parallel-scan inference for the (deterministic) Event Calculus, in JAX.

Associative_scan returns the inclusive scan
    [a_1, a_1 o a_2, ..., a_1 o ... o a_N],
We obtain (a*_t, b*_t) for every t in W in one call to associative_scan and then
apply f_{(a*_t, b*_t)} to h[0] elementwise.

Operand-order convention. the later element is on the left of otimes_{B^2}:
    (a*_t, b*_t) = (a_t, b_t) o (a*_{t-1}, b*_{t-1}).
Associative_scan calls fn(earlier, later), so the binary callback
must be fn(earlier, later) = later o earlier.

Two modes:
- Scalar: each time-point's (a, b) pair is a single Boolean. Models a single
  fluent-value pair (FVP).
- Matrix: each time-point's (a, b) pair is a C x C Boolean array. Models
  C^2 independent FVPs evaluated in parallel via elementwise operations.

Convention: time is the LEADING axis throughout. iota and tau have shape
(N,) in the scalar case and (N, C, C) in the matrix case.

Semiring instantiations:
- Scalar:  ({0,1}, AND, OR)            -- the Boolean semiring
- Matrix:  ({0,1}^{C x C}, AND, OR)    -- the Boolean semiring lifted pointwise
- Prob:    (R, *, +)                   -- the (sum, product) semiring of reals
                                          for the probabilistic inertia axiom.
"""


from __future__ import annotations

import time
import os
#os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
#os.environ["OMP_NUM_THREADS"] = "1"
#os.environ["MKL_NUM_THREADS"] = "1"

import jax
import jax.numpy as jnp
from jax import lax
import math
import pprint


# Number of CPU devices JAX sees
print(f"CPU devices: {len(jax.devices('cpu'))}")
print(f"XLA threads: {os.environ.get('XLA_FLAGS', 'default')}")

# ---------------------------------------------------------------------------
# The composition operator otimes_{B^2} on parameter pairs.
# ---------------------------------------------------------------------------

def make_markov_rec(mult, add): 
    """Build the parameter-pair composition operator for a given semiring."""
    def markov_rec(left, right):
        a_l, b_l = left
        a_r, b_r = right
        return (mult(a_l, a_r), add(mult(a_l, b_r), b_l))
    return markov_rec
    
bool_markov_rec = make_markov_rec(mult=jnp.logical_and, add=jnp.logical_or)

# Probabilistic composition operator otimes_{R^2} (Definition 7):
#   (a_j, b_j) o (a_i, b_i) = (a_j * a_i,  a_j * b_i + b_j).
# This is exactly make_markov_rec with the real (sum, product) semiring, so the
# Boolean and probabilistic cases share the *same* combinator -- only the
# multiply/add primitives change.
prob_markov_rec = make_markov_rec(mult=jnp.multiply, add=jnp.add)

# Floating dtype used by the probabilistic kernels. Switch to jnp.float64 (and
# call jax.config.update("jax_enable_x64", True) before the first array op) if
# you need extra precision for very long windows.
_PROB_DTYPE = jnp.float32

"""
This is the same as logical and and or, so it not needed.
def clipped_add(a, b):
    return jnp.clip(a + b, 0, 1)

bool_matrix_markov_rec = make_markov_rec(mult=jnp.multiply, add=clipped_add)
"""

bool_matrix_markov_rec = make_markov_rec(mult=jnp.logical_and, add=jnp.logical_or)


'''
def otimes_B2(left, right):
    """
    Composition of parameter pairs: left o right = (a_l AND a_r, (a_l AND b_r) OR b_l).
    Inputs are bool arrays of identical shape.
    """
    a_l, b_l = left
    a_r, b_r = right
    a = a_l & a_r
    b = (a_l & b_r) | b_l
    return (a, b)
'''


# ---------------------------------------------------------------------------
# The parallel-scan inference algorithm.
# ---------------------------------------------------------------------------


@jax.jit
def parallel_ec(
    iota: jnp.ndarray,
    tau: jnp.ndarray,
    h0: bool = False,
    iota0: bool = False,
    tau0: bool = False,
) -> jnp.ndarray:
    """
    Compute h[1:N] from the initiation/termination arrays via parallel scan.

    Arguments:
      iota   : bool array of shape (N,),
      tau    : bool array of shape (N,).
      h0     : bool, boundary value before h[0].
      iota0  : bool, boundary value before iota[0].
      tau0   : bool, boundary value before tau[0].

    Returns:
      h : bool array of shape (N,).
    """
    iota = jnp.asarray(iota, dtype=jnp.bool_)
    tau = jnp.asarray(tau, dtype=jnp.bool_)

    # Step 1: build the parameter pairs (a_t, b_t) for t = 1, ..., N.
    #   a_t = nu_tau[t-1] = NOT tau[t-1]
    #   b_t = iota[t-1]
    # Indices are shifted by one: for t = 1, we use the boundary values.
    iota_shifted = jnp.concatenate([jnp.array([iota0], dtype=jnp.bool_), iota[:-1]])
    tau_shifted = jnp.concatenate([jnp.array([tau0], dtype=jnp.bool_), tau[:-1]])
    a = ~tau_shifted  # shape (N,)
    b = iota_shifted  # shape (N,)

    # Step 2: prefix-compose under otimes_{B^2}.
    # JAX's associative_scan calls fn(earlier, later); we need later o earlier.
    def fn(earlier, later):
        return bool_markov_rec(later, earlier)

    a_star, b_star = lax.associative_scan(fn, (a, b))  # both shape (N,)

    # Step 3: apply f_{(a*_t, b*_t)} to h[0] in parallel.
    # f_{(a, b)}(x) = (a AND x) OR b.
    h0_b = jnp.bool_(h0)
    h = (a_star & h0_b) | b_star  # shape (N,)
    return h

# ---------------------------------------------------------------------------
# Sequential reference: Applies the Boolean scalar recurrence one step at a time.
# Used as ground truth and as a baseline for timing.
# ---------------------------------------------------------------------------

@jax.jit
def sequential_ec(
    iota: jnp.ndarray,
    tau: jnp.ndarray,
    h0: bool = False,
    iota0: bool = False,
    tau0: bool = False,
) -> jnp.ndarray:
    """Sequential implementation for Boolean scalar case."""
    iota = jnp.asarray(iota, dtype=jnp.bool_)
    tau = jnp.asarray(tau, dtype=jnp.bool_)

    iota_shifted = jnp.concatenate([jnp.array([iota0], dtype=jnp.bool_), iota[:-1]])
    tau_shifted = jnp.concatenate([jnp.array([tau0], dtype=jnp.bool_), tau[:-1]])
    nu_tau_shifted = ~tau_shifted

    def step(h_prev, inputs):
        i_prev, nt_prev = inputs
        h_t = i_prev | (h_prev & nt_prev)
        return h_t, h_t

    _, h = lax.scan(step, jnp.bool_(h0), (iota_shifted, nu_tau_shifted))
    return h


# ===========================================================================
# Probabilistic EC (scalar): Prob-EC inertia axiom via parallel scan.
#
# Following the paper (Section 4.2), the probability that f = v holds obeys
#   ph[t] = (p_nu_tau[t-1] - p_iota_nu_tau[t-1]) * ph[t-1] + p_iota[t-1]   (eq. 15)
# i.e. ph[t] = phi^R_t(ph[t-1]) with the affine recurrence
#   phi^R_{(a,b)}(x) = a * x + b,    a_t = p_nu_tau[t-1] - p_iota_nu_tau[t-1],
#                                    b_t = p_iota[t-1].
# Composition of these affine maps is mirrored by otimes_{R^2} (Definition 7),
# which is `prob_markov_rec`. The only structural changes vs. the Boolean case:
#   * a_t now subtracts p_iota_nu_tau (the joint P(initiated AND not-terminated))
#     instead of being ~tau, so there is one extra input array;
#   * AND/OR become product/sum, and the final apply is `a* * ph0 + b*`.
#
# Inputs are the three quantities Prob-EC derives offline via arithmetic
# circuits, all of shape (N,) with values in [0, 1]:
#   p_iota        : p_iota[t]        = P(initiatedAt(f=v, t))
#   p_nu_tau      : p_nu_tau[t]      = P(not terminatedAt(f=v, t)) = 1 - p_tau[t]
#   p_iota_nu_tau : p_iota_nu_tau[t] = P(initiatedAt(f=v,t) AND not terminatedAt(f=v,t))
# ===========================================================================


@jax.jit
def parallel_ec_prob(
    p_iota: jnp.ndarray,
    p_nu_tau: jnp.ndarray,
    p_iota_nu_tau: jnp.ndarray,
    ph0: float = 0.0,
    p_iota0: float = 0.0,
    p_nu_tau0: float = 1.0,
    p_iota_nu_tau0: float = 0.0,
) -> jnp.ndarray:
    """
    Compute ph[1:N] for the probabilistic inertia axiom via parallel scan.

    Arguments:
      p_iota        : float array (N,), initiation probabilities.
      p_nu_tau      : float array (N,), non-termination probabilities (1 - p_tau).
      p_iota_nu_tau : float array (N,), P(initiated AND not-terminated).
      ph0           : float, P(holdsAt) boundary value before ph[0].
      p_iota0       : float, boundary value before p_iota[0].
      p_nu_tau0     : float, boundary value before p_nu_tau[0] (default 1.0).
      p_iota_nu_tau0: float, boundary value before p_iota_nu_tau[0].

    Returns:
      ph : float array (N,), holding probabilities.
    """
    p_iota        = jnp.asarray(p_iota,        dtype=_PROB_DTYPE)
    p_nu_tau      = jnp.asarray(p_nu_tau,      dtype=_PROB_DTYPE)
    p_iota_nu_tau = jnp.asarray(p_iota_nu_tau, dtype=_PROB_DTYPE)

    # Step 1: build parameter pairs (a_t, b_t), shifted by one (see Boolean case).
    #   a_t = p_nu_tau[t-1] - p_iota_nu_tau[t-1]
    #   b_t = p_iota[t-1]
    p_iota_shifted        = jnp.concatenate([jnp.array([p_iota0],        dtype=_PROB_DTYPE), p_iota[:-1]])
    p_nu_tau_shifted      = jnp.concatenate([jnp.array([p_nu_tau0],      dtype=_PROB_DTYPE), p_nu_tau[:-1]])
    p_iota_nu_tau_shifted = jnp.concatenate([jnp.array([p_iota_nu_tau0], dtype=_PROB_DTYPE), p_iota_nu_tau[:-1]])
    a = p_nu_tau_shifted - p_iota_nu_tau_shifted  # shape (N,)
    b = p_iota_shifted                            # shape (N,)

    # Step 2: prefix-compose under otimes_{R^2} (same operand order as Boolean).
    def fn(earlier, later):
        return prob_markov_rec(later, earlier)

    a_star, b_star = lax.associative_scan(fn, (a, b))  # both shape (N,)

    # Step 3: apply f_{(a*_t, b*_t)}(ph0) = a*_t * ph0 + b*_t in parallel.
    ph0_f = jnp.asarray(ph0, dtype=_PROB_DTYPE)
    ph = a_star * ph0_f + b_star  # shape (N,)
    return ph


@jax.jit
def sequential_ec_prob(
    p_iota: jnp.ndarray,
    p_nu_tau: jnp.ndarray,
    p_iota_nu_tau: jnp.ndarray,
    ph0: float = 0.0,
    p_iota0: float = 0.0,
    p_nu_tau0: float = 1.0,
    p_iota_nu_tau0: float = 0.0,
) -> jnp.ndarray:
    """Sequential reference for the probabilistic scalar case (eq. 15)."""
    p_iota        = jnp.asarray(p_iota,        dtype=_PROB_DTYPE)
    p_nu_tau      = jnp.asarray(p_nu_tau,      dtype=_PROB_DTYPE)
    p_iota_nu_tau = jnp.asarray(p_iota_nu_tau, dtype=_PROB_DTYPE)

    p_iota_shifted        = jnp.concatenate([jnp.array([p_iota0],        dtype=_PROB_DTYPE), p_iota[:-1]])
    p_nu_tau_shifted      = jnp.concatenate([jnp.array([p_nu_tau0],      dtype=_PROB_DTYPE), p_nu_tau[:-1]])
    p_iota_nu_tau_shifted = jnp.concatenate([jnp.array([p_iota_nu_tau0], dtype=_PROB_DTYPE), p_iota_nu_tau[:-1]])
    a_shifted = p_nu_tau_shifted - p_iota_nu_tau_shifted
    b_shifted = p_iota_shifted

    def step(ph_prev, inputs):
        a_prev, b_prev = inputs
        ph_t = a_prev * ph_prev + b_prev
        return ph_t, ph_t

    _, ph = lax.scan(step, jnp.asarray(ph0, dtype=_PROB_DTYPE), (a_shifted, b_shifted))
    return ph


# ===========================================================================
# Matrix EC: each time-point's (a, b) is a C x C Boolean array.
# Time is the leading axis: inputs have shape (N, C, C).
# ===========================================================================


@jax.jit
def parallel_ec_matrix(iota: jnp.ndarray,
                       tau: jnp.ndarray,
                       h0: jnp.ndarray = None,
                       iota0: jnp.ndarray = None,
                       tau0: jnp.ndarray = None) -> jnp.ndarray:
    """
    Compute h[1:N] from (N, C, C) Boolean inputs via parallel scan.
 
    iota, tau : bool arrays of shape (N, C, C); time is axis 0.
    h0, iota0, tau0 : (C, C) Boolean boundary values; if None, zeros are used.
    Returns h of shape (N, C, C).
    """
    iota = jnp.asarray(iota, dtype=jnp.bool_)
    tau  = jnp.asarray(tau,  dtype=jnp.bool_)
    N, C, _ = iota.shape
 
    if h0    is None: h0    = jnp.zeros((C, C), dtype=jnp.bool_)
    if iota0 is None: iota0 = jnp.zeros((C, C), dtype=jnp.bool_)
    if tau0  is None: tau0  = jnp.zeros((C, C), dtype=jnp.bool_)
 
    # Shift along the leading (time) axis: prepend boundary, drop last.
    iota_shifted = jnp.concatenate([iota0[None, ...], iota[:-1]], axis=0)
    tau_shifted  = jnp.concatenate([tau0 [None, ...], tau [:-1]], axis=0)
    a = ~tau_shifted                          # (N, C, C)
    b = iota_shifted                          # (N, C, C)
 
    def fn(earlier, later):
        return bool_matrix_markov_rec(later, earlier)
 
    # Scan along the leading axis (the default). Each "element" of the scan
    # is a (C, C) slice; otimes_B operates elementwise via logical_and / logical_or.
    a_star, b_star = lax.associative_scan(fn, (a, b))
 
    # Broadcast h0 across the time axis when applying f_{(a*, b*)}.
    return (a_star & h0[None, ...]) | b_star


@jax.jit
def sequential_ec_matrix(iota: jnp.ndarray,
                         tau: jnp.ndarray,
                         h0: jnp.ndarray = None,
                         iota0: jnp.ndarray = None,
                         tau0: jnp.ndarray = None) -> jnp.ndarray:
    """Sequential reference for the matrix case."""
    iota = jnp.asarray(iota, dtype=jnp.bool_)
    tau  = jnp.asarray(tau,  dtype=jnp.bool_)
    N, C, _ = iota.shape
 
    if h0    is None: h0    = jnp.zeros((C, C), dtype=jnp.bool_)
    if iota0 is None: iota0 = jnp.zeros((C, C), dtype=jnp.bool_)
    if tau0  is None: tau0  = jnp.zeros((C, C), dtype=jnp.bool_)
 
    iota_shifted = jnp.concatenate([iota0[None, ...], iota[:-1]], axis=0)
    tau_shifted  = jnp.concatenate([tau0 [None, ...], tau [:-1]], axis=0)
    nu_tau_shifted = ~tau_shifted
 
    def step(h_prev, inputs):
        i_prev, nt_prev = inputs
        h_t = i_prev | (h_prev & nt_prev)
        return h_t, h_t
 
    _, h = lax.scan(step, h0, (iota_shifted, nu_tau_shifted))
    return h


# ===========================================================================
# Probabilistic EC (matrix): Tensor-pEC inertia axiom via parallel scan.
# Each time-point's (a, b) is a C x C float array; time is axis 0. This handles
# all m^2 = C^2 groundings of an FVP in parallel (one independent affine
# recurrence per (x, y) position), the probabilistic counterpart of
# parallel_ec_matrix. Inputs have shape (N, C, C) with values in [0, 1].
# ===========================================================================


@jax.jit
def parallel_ec_prob_matrix(p_iota: jnp.ndarray,
                            p_nu_tau: jnp.ndarray,
                            p_iota_nu_tau: jnp.ndarray,
                            ph0: jnp.ndarray = None,
                            p_iota0: jnp.ndarray = None,
                            p_nu_tau0: jnp.ndarray = None,
                            p_iota_nu_tau0: jnp.ndarray = None) -> jnp.ndarray:
    """
    Compute ph[1:N] from (N, C, C) float inputs via parallel scan.

    p_iota, p_nu_tau, p_iota_nu_tau : float arrays (N, C, C); time is axis 0.
    ph0, p_iota0, p_iota_nu_tau0    : (C, C) boundaries; default zeros.
    p_nu_tau0                       : (C, C) boundary; default ones.
    Returns ph of shape (N, C, C).
    """
    p_iota        = jnp.asarray(p_iota,        dtype=_PROB_DTYPE)
    p_nu_tau      = jnp.asarray(p_nu_tau,      dtype=_PROB_DTYPE)
    p_iota_nu_tau = jnp.asarray(p_iota_nu_tau, dtype=_PROB_DTYPE)
    N, C, _ = p_iota.shape

    if ph0            is None: ph0            = jnp.zeros((C, C), dtype=_PROB_DTYPE)
    if p_iota0        is None: p_iota0        = jnp.zeros((C, C), dtype=_PROB_DTYPE)
    if p_nu_tau0      is None: p_nu_tau0      = jnp.ones((C, C),  dtype=_PROB_DTYPE)
    if p_iota_nu_tau0 is None: p_iota_nu_tau0 = jnp.zeros((C, C), dtype=_PROB_DTYPE)

    # Shift along the leading (time) axis.
    p_iota_shifted        = jnp.concatenate([p_iota0[None, ...],        p_iota[:-1]],        axis=0)
    p_nu_tau_shifted      = jnp.concatenate([p_nu_tau0[None, ...],      p_nu_tau[:-1]],      axis=0)
    p_iota_nu_tau_shifted = jnp.concatenate([p_iota_nu_tau0[None, ...], p_iota_nu_tau[:-1]], axis=0)
    a = p_nu_tau_shifted - p_iota_nu_tau_shifted   # (N, C, C)
    b = p_iota_shifted                             # (N, C, C)

    def fn(earlier, later):
        return prob_markov_rec(later, earlier)

    a_star, b_star = lax.associative_scan(fn, (a, b))

    return a_star * ph0[None, ...] + b_star


@jax.jit
def sequential_ec_prob_matrix(p_iota: jnp.ndarray,
                              p_nu_tau: jnp.ndarray,
                              p_iota_nu_tau: jnp.ndarray,
                              ph0: jnp.ndarray = None,
                              p_iota0: jnp.ndarray = None,
                              p_nu_tau0: jnp.ndarray = None,
                              p_iota_nu_tau0: jnp.ndarray = None) -> jnp.ndarray:
    """Sequential reference for the probabilistic matrix case."""
    p_iota        = jnp.asarray(p_iota,        dtype=_PROB_DTYPE)
    p_nu_tau      = jnp.asarray(p_nu_tau,      dtype=_PROB_DTYPE)
    p_iota_nu_tau = jnp.asarray(p_iota_nu_tau, dtype=_PROB_DTYPE)
    N, C, _ = p_iota.shape

    if ph0            is None: ph0            = jnp.zeros((C, C), dtype=_PROB_DTYPE)
    if p_iota0        is None: p_iota0        = jnp.zeros((C, C), dtype=_PROB_DTYPE)
    if p_nu_tau0      is None: p_nu_tau0      = jnp.ones((C, C),  dtype=_PROB_DTYPE)
    if p_iota_nu_tau0 is None: p_iota_nu_tau0 = jnp.zeros((C, C), dtype=_PROB_DTYPE)

    p_iota_shifted        = jnp.concatenate([p_iota0[None, ...],        p_iota[:-1]],        axis=0)
    p_nu_tau_shifted      = jnp.concatenate([p_nu_tau0[None, ...],      p_nu_tau[:-1]],      axis=0)
    p_iota_nu_tau_shifted = jnp.concatenate([p_iota_nu_tau0[None, ...], p_iota_nu_tau[:-1]], axis=0)
    a_shifted = p_nu_tau_shifted - p_iota_nu_tau_shifted
    b_shifted = p_iota_shifted

    def step(ph_prev, inputs):
        a_prev, b_prev = inputs
        ph_t = a_prev * ph_prev + b_prev
        return ph_t, ph_t
    
    _, ph = lax.scan(step, ph0, (a_shifted, b_shifted))
    return ph


# Parallelisation via vmap
inner_vmap = jax.vmap(parallel_ec, in_axes=(1, 1), out_axes=1)
vmap_parallel_ec = jax.jit(jax.vmap(inner_vmap, in_axes=(1, 1), out_axes=1)) 

# Probabilistic vmap counterpart: map the scalar prob kernel over both C axes of
# a (N, C, C) tensor. Boundary kwargs stay scalar and broadcast across positions;
# pass (C, C) boundary arrays via parallel_ec_prob_matrix if you need per-position
# boundaries instead.
inner_vmap_prob = jax.vmap(parallel_ec_prob, in_axes=(1, 1, 1), out_axes=1)
vmap_parallel_ec_prob = jax.jit(jax.vmap(inner_vmap_prob, in_axes=(1, 1, 1), out_axes=1))


# ---------------------------------------------------------------------------
# Helpers for benchmarking.
# ---------------------------------------------------------------------------


def _bench(fn, *args, n_warmup: int = 10, n_repeat: int = 50) -> float:
    """
    Time fn(*args) over n_repeat calls after n_warmup untimed calls.

    block_until_ready() forces JAX to wait for asynchronous device dispatch
    to complete; without it, the elapsed time would only measure the time
    to enqueue work, not to execute it.

    Returns the median wall-clock time per call, in seconds.
    """
    # Warm-up: triggers JIT compilation on the first call and pre-warms caches.
    for _ in range(n_warmup):
        out = fn(*args)
        out.block_until_ready()

    timings = []
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        out = fn(*args)
        out.block_until_ready()
        t1 = time.perf_counter()
        timings.append(t1 - t0)
    timings.sort()
    return timings[len(timings) // 2]


def _random_inputs(N: int, seed: int = 0):
    """Generate a random (iota, tau) window of length N."""
    key = jax.random.key(seed)
    k1, k2 = jax.random.split(key)
    # Sparse-ish events: ~10% initiations, ~10% terminations.
    iota = jax.random.bernoulli(k1, p=0.1, shape=(N,))
    tau = jax.random.bernoulli(k2, p=0.1, shape=(N,))
    return iota, tau

def _random_inputs_matrix(N: int, C: int, seed: int = 0):
    """Random (iota, tau) of shape (N, C, C); sparse-ish events."""
    key = jax.random.key(seed)
    k1, k2 = jax.random.split(key)
    iota = jax.random.bernoulli(k1, p=0.1, shape=(N, C, C))
    tau  = jax.random.bernoulli(k2, p=0.1, shape=(N, C, C))
    return iota, tau


def _random_inputs_prob(N: int, seed: int = 0):
    """
    Random probabilistic window of length N: (p_iota, p_nu_tau, p_iota_nu_tau).
    p_iota_nu_tau is kept within the Frechet bounds for P(I AND NT), i.e.
    max(0, p_iota + p_nu_tau - 1) <= p_iota_nu_tau <= min(p_iota, p_nu_tau).
    """
    key = jax.random.key(seed)
    k1, k2, k3 = jax.random.split(key, 3)
    p_iota   = jax.random.uniform(k1, shape=(N,)) * 0.3
    p_tau    = jax.random.uniform(k2, shape=(N,)) * 0.3
    p_nu_tau = 1.0 - p_tau
    lo = jnp.maximum(0.0, p_iota + p_nu_tau - 1.0)
    hi = jnp.minimum(p_iota, p_nu_tau)
    p_iota_nu_tau = lo + (hi - lo) * jax.random.uniform(k3, shape=(N,))
    return p_iota, p_nu_tau, p_iota_nu_tau


def _random_inputs_prob_matrix(N: int, C: int, seed: int = 0):
    """Random probabilistic inputs of shape (N, C, C); see _random_inputs_prob."""
    key = jax.random.key(seed)
    k1, k2, k3 = jax.random.split(key, 3)
    p_iota   = jax.random.uniform(k1, shape=(N, C, C)) * 0.3
    p_tau    = jax.random.uniform(k2, shape=(N, C, C)) * 0.3
    p_nu_tau = 1.0 - p_tau
    lo = jnp.maximum(0.0, p_iota + p_nu_tau - 1.0)
    hi = jnp.minimum(p_iota, p_nu_tau)
    p_iota_nu_tau = lo + (hi - lo) * jax.random.uniform(k3, shape=(N, C, C))
    return p_iota, p_nu_tau, p_iota_nu_tau




# ---------------------------------------------------------------------------
# Demo: correctness on running example + timing benchmark over a range of N.
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"JAX backend: {jax.default_backend()}, devices: {jax.devices()}")
    print()

    cpu = jax.devices("cpu")[0]
    gpu = jax.devices("gpu")[0]

    # --- Correctness check on Table 1 -------------------------------------
    iota_tbl = jnp.array([1, 0, 0, 1, 0, 1, 0, 0], dtype=jnp.bool_)
    tau_tbl = jnp.array([0, 0, 1, 0, 0, 0, 1, 0], dtype=jnp.bool_)
    expected = jnp.array([0, 1, 1, 0, 1, 1, 1, 0], dtype=jnp.bool_)

    h_par = parallel_ec(iota_tbl, tau_tbl)
    h_seq = sequential_ec(iota_tbl, tau_tbl)

    print("=== Correctness check on paper example ===")
    print(f"  iota[1:8]    = {iota_tbl.astype(int).tolist()}")
    print(f"  tau[1:8]     = {tau_tbl.astype(int).tolist()}")
    print(f"  h_par[1:8]   = {h_par.astype(int).tolist()}")
    print(f"  h_seq[1:8]   = {h_seq.astype(int).tolist()}")
    print(f"  expected     = {expected.astype(int).tolist()}")
    print(f"  parallel matches sequential:    {bool(jnp.array_equal(h_par, h_seq))}")
    print(f"  parallel matches ground truth:  {bool(jnp.array_equal(h_par, expected))}")
    print()

        # ----------------------------------------------------------------------
    # Correctness check (N×N Boolean case): C independent copies of Table 1
    # arranged as a (T, C, C) tensor. Result should equal Table 1's h
    # broadcast across all CxC positions.
    # ----------------------------------------------------------------------
    C_test = 4
    T = iota_tbl.shape[0]

    iota_M = jnp.broadcast_to(iota_tbl[:, None, None], (T, C_test, C_test))
    tau_M  = jnp.broadcast_to(tau_tbl [:, None, None], (T, C_test, C_test))
    expected_M = jnp.broadcast_to(expected[:, None, None], (T, C_test, C_test))

    h_par_M = parallel_ec_matrix(iota_M, tau_M)
    h_seq_M = sequential_ec_matrix(iota_M, tau_M)

    print(f"=== Correctness (matrix {C_test}x{C_test}, replicated running example) ===")
    print(f"  par matches expected:   {bool(jnp.array_equal(h_par_M, expected_M))}")
    print(f"  par matches sequential: {bool(jnp.array_equal(h_par_M, h_seq_M))}")
    print()

    # ----------------------------------------------------------------------
    # Correctness check (probabilistic case). Two checks:
    #  (a) Degenerate 0/1 limit: setting probabilities to the Boolean values of
    #      Table 1 (with p_iota_nu_tau = p_iota * p_nu_tau, the deterministic
    #      joint) must reproduce Table 1's h exactly.
    #  (b) Random probabilities: parallel-scan must match the sequential
    #      recurrence (eq. 15) up to floating-point reassociation error.
    # ----------------------------------------------------------------------
    p_iota_tbl        = iota_tbl.astype(_PROB_DTYPE)
    p_nu_tau_tbl      = 1.0 - tau_tbl.astype(_PROB_DTYPE)
    p_iota_nu_tau_tbl = p_iota_tbl * p_nu_tau_tbl

    ph_par = parallel_ec_prob(p_iota_tbl, p_nu_tau_tbl, p_iota_nu_tau_tbl)
    ph_seq = sequential_ec_prob(p_iota_tbl, p_nu_tau_tbl, p_iota_nu_tau_tbl)

    print("=== Correctness (probabilistic scalar) ===")
    print(f"  ph_par[1:8]  = {[round(float(x), 3) for x in ph_par]}")
    print(f"  expected     = {expected.astype(int).tolist()}")
    print(f"  par matches sequential:          {bool(jnp.allclose(ph_par, ph_seq, atol=1e-5))}")
    print(f"  par matches ground truth (0/1):  {bool(jnp.allclose(ph_par, expected.astype(_PROB_DTYPE), atol=1e-5))}")

    p_iota_r, p_nu_tau_r, p_iota_nu_tau_r = _random_inputs_prob(2 ** 14)
    ph_par_r = parallel_ec_prob(p_iota_r, p_nu_tau_r, p_iota_nu_tau_r)
    ph_seq_r = sequential_ec_prob(p_iota_r, p_nu_tau_r, p_iota_nu_tau_r)
    print(f"  random par vs seq allclose:      {bool(jnp.allclose(ph_par_r, ph_seq_r, atol=1e-5, rtol=1e-4))}")
    print(f"  random max abs diff:             {float(jnp.max(jnp.abs(ph_par_r - ph_seq_r))):.2e}")
    print()

    # Probabilistic matrix check: replicate Table 1 across a (T, C, C) tensor.
    p_iota_M        = jnp.broadcast_to(p_iota_tbl[:, None, None],        (T, C_test, C_test))
    p_nu_tau_M      = jnp.broadcast_to(p_nu_tau_tbl[:, None, None],      (T, C_test, C_test))
    p_iota_nu_tau_M = jnp.broadcast_to(p_iota_nu_tau_tbl[:, None, None], (T, C_test, C_test))
    expected_pM     = jnp.broadcast_to(expected.astype(_PROB_DTYPE)[:, None, None], (T, C_test, C_test))

    ph_par_M = parallel_ec_prob_matrix(p_iota_M, p_nu_tau_M, p_iota_nu_tau_M)
    ph_seq_M = sequential_ec_prob_matrix(p_iota_M, p_nu_tau_M, p_iota_nu_tau_M)

    print(f"=== Correctness (probabilistic matrix {C_test}x{C_test}) ===")
    print(f"  par matches expected:   {bool(jnp.allclose(ph_par_M, expected_pM, atol=1e-5))}")
    print(f"  par matches sequential: {bool(jnp.allclose(ph_par_M, ph_seq_M, atol=1e-5))}")
    print()


    def bench_matrix_bool():
        # ---------------------------------------------------------------
        # Timing benchmark.
        #
        # Memory per timing: each (N, C, C) bool array is N * C^2 bytes,
        # and the scan needs a few of them. Adjust the max N per C below
        # for your hardware. The values here are conservative — feel free
        # to push the upper bounds on a 24 GB GPU.
        # ---------------------------------------------------------------

        
        benchmarks = [(2**i, [2**k for k in range(0,31-2*i,2)]) for i in range(0,15)]

        #benchmarks = [(2**8, [2**4, 2**6, 2**8, 2**10, 2**12, 2**14])]
        #benchmarks = [(2**10, [2**0, 2**2, 2**4, 2**6, 2**8, 2**10]), 
        #             (2**12, [2**0, 2**2, 2**4, 2**6]),
        #             (2**14, [2**0, 2**2])
        #              ]
        #benchmarks = [(2**14, [2**0, 2**2])]

        print("Running the following benchmarks: ")
        print()
        pprint.pprint(benchmarks)
        print()
     
        for C, N_values in benchmarks:
            print(f"=== Timing benchmark, C={C} ({C*C} FVPs per time-point) ===")
            print(f"  {'N':>15}  {'C':>10}  {'cpu seq (ms)':>14}  {'gpu par (ms)':>14} {'vmap par (ms)':>14} {'speedup':>10}")
            print(f"  {'-'*15}  {'-'*10}  {'-'*14}  {'-'*14} {'-'*14} {'-'*10}")
     
            for N in N_values:
                iota_N, tau_N = _random_inputs_matrix(N, C)
     
                iota_cpu = jax.device_put(iota_N, cpu)
                tau_cpu  = jax.device_put(tau_N,  cpu)
                iota_gpu = jax.device_put(iota_N, gpu)
                tau_gpu  = jax.device_put(tau_N,  gpu)
     
                t_seq = _bench(sequential_ec_matrix, iota_cpu, tau_cpu)
                t_par = _bench(parallel_ec_matrix,   iota_gpu, tau_gpu)
                t_vmap = _bench(vmap_parallel_ec, iota_gpu, tau_gpu)
     
                speedup = f"{t_seq/t_par:.2f}x"
                print(f" 2^{math.log2(N):>3}={N:>10} {C:>10}  {t_seq*1e3:>14.3f}  {t_par*1e3:>14.3f} {t_vmap*1e3:>14.3f} "
                      f"{speedup:>10}")
            print()


    def bench_matrix_prob():
        # ---------------------------------------------------------------
        # Probabilistic timing benchmark, mirroring bench_matrix_bool.
        # Each (N, C, C) float32 array is 4 * N * C^2 bytes (4x the Boolean
        # case), so reduce the upper bounds accordingly on smaller GPUs.
        # ---------------------------------------------------------------
        benchmarks = [(2**i, [2**k for k in range(0, 29 - 2*i, 2)]) for i in range(0, 13)]

        print("Running the following probabilistic benchmarks: ")
        print()
        pprint.pprint(benchmarks)
        print()

        for C, N_values in benchmarks:
            print(f"=== Prob timing benchmark, C={C} ({C*C} FVPs per time-point) ===")
            print(f"  {'N':>15}  {'C':>10}  {'cpu seq (ms)':>14}  {'gpu par (ms)':>14} {'vmap par (ms)':>14} {'speedup':>10}")
            print(f"  {'-'*15}  {'-'*10}  {'-'*14}  {'-'*14} {'-'*14} {'-'*10}")

            for N in N_values:
                pi_N, pnt_N, pin_N = _random_inputs_prob_matrix(N, C)

                pi_cpu,  pnt_cpu,  pin_cpu  = (jax.device_put(x, cpu) for x in (pi_N, pnt_N, pin_N))
                pi_gpu,  pnt_gpu,  pin_gpu  = (jax.device_put(x, gpu) for x in (pi_N, pnt_N, pin_N))

                t_seq  = _bench(sequential_ec_prob_matrix, pi_cpu, pnt_cpu, pin_cpu)
                t_par  = _bench(parallel_ec_prob_matrix,   pi_gpu, pnt_gpu, pin_gpu)
                t_vmap = _bench(vmap_parallel_ec_prob,     pi_gpu, pnt_gpu, pin_gpu)

                speedup = f"{t_seq/t_par:.2f}x"
                print(f" 2^{math.log2(N):>3}={N:>10} {C:>10}  {t_seq*1e3:>14.3f}  {t_par*1e3:>14.3f} {t_vmap*1e3:>14.3f} "
                      f"{speedup:>10}")
            print()

   
    def bench_scalar_bool():
        print("=== Timing benchmark ===")
        print(f"  {'N':>15}  {'seq_cpu (ms)':>15} {'par_cpu (ms)':>15} {'par_gpu (ms)':>15} {'seq_cpu/par_gpu':>17}")
        #print(f"  {'-'*15}  {'-'*12}  {'-'*12}  {'-'*10}")
        #for N in [2**k for k in (10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30)]:
        for N in [2**k for k in (10, 12, 14, 16, 18, 20, 22, 24, 26)]:
            iota_N, tau_N = _random_inputs(N)

            iota_cpu = jax.device_put(iota_N, cpu)
            tau_cpu = jax.device_put(tau_N, cpu)
            iota_gpu = jax.device_put(iota_N, gpu)
            tau_gpu = jax.device_put(tau_N, gpu)
            t_seq_cpu = _bench(sequential_ec, iota_cpu, tau_cpu)
            #t_seq_gpu = _bench(sequential_ec, iota_gpu, tau_gpu)
            # t_seq_gpu = bench(sequential_ec, iota_gpu, tau_gpu)\n",
            t_par_cpu = _bench(parallel_ec, iota_cpu, tau_cpu)
            t_par_gpu = _bench(parallel_ec, iota_gpu, tau_gpu)
            # Sanity check: outputs agree.
            '''
            assert jnp.array_equal(
                sequential_ec(iota_N, tau_N), parallel_ec(iota_N, tau_N)
            ), f"Mismatch at N={N}"
            '''
            print(
                f"2^{math.log2(N):>3}={N:>10} {t_seq_cpu*1e3:>14.3f}  {t_par_cpu*1e3:>14.3f} {t_par_gpu*1e3:>14.3f} {f'{t_seq_cpu/t_par_gpu:.2f}x':>17}"
            )

            # print(
            #    f"  2^{math.log2(N):>3}={N:>10}  {t_seq*1e3:>12.3f}  {t_par*1e3:>12.3f}  "
            #    f"{t_seq/t_par:>10.2f}x"
            # )

    #bench_matrix_bool() 
    bench_matrix_prob()
