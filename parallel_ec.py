"""
Parallel-scan inference for the (deterministic) Event Calculus, in JAX.

Implements Section 2 of the manuscript:
- The Boolean-pair composition operator (Definition 2):
      (a_j, b_j) otimes_{B^2} (a_i, b_i) = (a_j AND a_i, (a_j AND b_i) OR b_j)
- The parallel-scan computation of h[1:N] (Algorithm 1), built on
  jax.lax.associative_scan.
- A sequential reference implementation, used to verify correctness on
  Table 1's example and to benchmark wall-clock time.

JAX's associative_scan returns the inclusive scan
    [a_1, a_1 o a_2, ..., a_1 o ... o a_N],
which matches expression (15) directly. We therefore do not need the
prescan-shift trick used in Algorithm 1 lines 6-7 and 13-17; we obtain
(a*_t, b*_t) for every t in W in one call to associative_scan and then
apply f_{(a*_t, b*_t)} to h[0] elementwise.

Operand-order convention. The manuscript's recurrence (16) places the later
element on the left of otimes_{B^2}:
    (a*_t, b*_t) = (a_t, b_t) o (a*_{t-1}, b*_{t-1}).
JAX's associative_scan calls fn(earlier, later), so the binary callback
must be fn(earlier, later) = later o earlier.
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
from jax import lax
import math


# ---------------------------------------------------------------------------
# The composition operator otimes_{B^2} on parameter pairs.
# ---------------------------------------------------------------------------


def otimes_B2(left, right):
    """
    Composition of parameter pairs: left o right = (a_l AND a_r, (a_l AND b_r) OR b_l).

    Definition 2 verbatim. Inputs are bool arrays of identical shape.
    """
    a_l, b_l = left
    a_r, b_r = right
    a = a_l & a_r
    b = (a_l & b_r) | b_l
    return (a, b)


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
      iota   : bool array of shape (N,); iota[t-1] is iota[t] in the manuscript
               (Python is 0-indexed, the paper is 1-indexed).
      tau    : bool array of shape (N,), same convention.
      h0     : bool, boundary value h[0].
      iota0  : bool, boundary value iota[0].
      tau0   : bool, boundary value tau[0].

    Returns:
      h : bool array of shape (N,); h[t-1] is h[t] in the paper.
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
        return otimes_B2(later, earlier)

    a_star, b_star = lax.associative_scan(fn, (a, b))  # both shape (N,)

    # Step 3: apply f_{(a*_t, b*_t)} to h[0] in parallel.
    # f_{(a, b)}(x) = (a AND x) OR b.
    h0_b = jnp.bool_(h0)
    h = (a_star & h0_b) | b_star  # shape (N,)
    return h


# ---------------------------------------------------------------------------
# Sequential reference: directly applies rule (2) one step at a time.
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
    """Reference implementation: literal application of expression (8)."""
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


# ---------------------------------------------------------------------------
# Helpers for benchmarking.
# ---------------------------------------------------------------------------


def _bench(fn, *args, n_warmup: int = 3, n_repeat: int = 20) -> float:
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
    key = jax.random.PRNGKey(seed)
    k1, k2 = jax.random.split(key)
    # Sparse-ish events: ~10% initiations, ~10% terminations.
    iota = jax.random.bernoulli(k1, p=0.1, shape=(N,))
    tau = jax.random.bernoulli(k2, p=0.1, shape=(N,))
    return iota, tau


# ---------------------------------------------------------------------------
# Demo: correctness on Table 1 + timing benchmark over a range of N.
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"JAX backend: {jax.default_backend()}, devices: {jax.devices()}")
    print()

    # --- Correctness check on Table 1 -------------------------------------
    iota_tbl = jnp.array([1, 0, 0, 1, 0, 1, 0, 0], dtype=jnp.bool_)
    tau_tbl = jnp.array([0, 0, 1, 0, 0, 0, 1, 0], dtype=jnp.bool_)
    expected = jnp.array([0, 1, 1, 0, 1, 1, 1, 0], dtype=jnp.bool_)

    h_par = parallel_ec(iota_tbl, tau_tbl)
    h_seq = sequential_ec(iota_tbl, tau_tbl)

    print("=== Correctness check on Table 1 ===")
    print(f"  iota[1:8]    = {iota_tbl.astype(int).tolist()}")
    print(f"  tau[1:8]     = {tau_tbl.astype(int).tolist()}")
    print(f"  h_par[1:8]   = {h_par.astype(int).tolist()}")
    print(f"  h_seq[1:8]   = {h_seq.astype(int).tolist()}")
    print(f"  expected     = {expected.astype(int).tolist()}")
    print(f"  parallel matches sequential: {bool(jnp.array_equal(h_par, h_seq))}")
    print(f"  parallel matches Table 1:    {bool(jnp.array_equal(h_par, expected))}")
    print()

    # --- Timing benchmark over a range of window sizes --------------------
    cpu = jax.devices("cpu")[0]
    gpu = jax.devices("gpu")[0]

    print("=== Timing benchmark ===")
    print(f"  {'N':>15}  {'seq_cpu (ms)':>15} {'par_cpu (ms)':>15} {'par_gpu (ms)':>15} {'seq_cpu/par_gpu':>17}")
    #print(f"  {'-'*15}  {'-'*12}  {'-'*12}  {'-'*10}")
    #for N in [2**k for k in (10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30)]:
    for N in [2**k for k in (22, 24, 26, 28, 30)]:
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
        """assert jnp.array_equal(
            sequential_ec(iota_N, tau_N), parallel_ec(iota_N, tau_N)
        ), f"Mismatch at N={N}"
        """
        print(
            f"2^{math.log2(N):>3}={N:>10} {t_seq_cpu*1e3:>14.3f}  {t_par_cpu*1e3:>14.3f} {t_par_gpu*1e3:>14.3f} {f'{t_seq_cpu/t_par_gpu:.2f}x':>17}"
        )

        # print(
        #    f"  2^{math.log2(N):>3}={N:>10}  {t_seq*1e3:>12.3f}  {t_par*1e3:>12.3f}  "
        #    f"{t_seq/t_par:>10.2f}x"
        # )
