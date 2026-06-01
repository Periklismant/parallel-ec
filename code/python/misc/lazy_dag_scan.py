"""
Lazy-DAG parallel-scan for h[T] = c[T] * h[T-1] * h[T-2] + d[T]
over the probability semiring (R_{>=0}, +, *).

Each monoid element is a chunk-summary: a DAG (really a tree of compositions)
that represents the function
        (h_in, h_in')  ->  (h_out, h_out')
for that chunk, WITHOUT expanding it into a polynomial.

Composition: O(1) work, O(1) span -- we just create a new "Compose" node
pointing to the two children.

Evaluation: walks the DAG bottom-up, costs proportional to DAG size.

We count:
  - COMP work / span: chunk compositions during up-sweep + down-sweep
  - EVAL work / span: final per-position evaluation of the resulting chunks
                      applied to the initial state.
We compare against sequential, which is O(N) work and O(N) span.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Optional
import math

# ----------------------------------------------------------------------
# Chunk-summary DAG node.
# A node represents a function (h_in, h_in') -> (h_out, h_out')
# either as a single-step "leaf" capturing (c_T, d_T) or as a composition
# of two child chunks "left then right" (right is the later one).
# ----------------------------------------------------------------------

@dataclass
class Chunk:
    # Either a leaf step (one time-point) or a composition
    is_leaf: bool
    # Leaf data: the per-step constants for time T.
    # The step computes:  h_out  = c * h_in_prev * h_in_prev_prev + d
    #                     h_out' = h_in_prev      (the prior h becomes h_in' for next)
    c: float = 0.0
    d: float = 0.0
    # Composition data: left (earlier) and right (later) child chunks.
    left: Optional["Chunk"] = None
    right: Optional["Chunk"] = None
    # Cached size of this DAG (number of leaf steps it covers) for analysis.
    size: int = 1

    # Identity chunk (covers zero steps): (h_in, h_in') -> (h_in, h_in')
    @staticmethod
    def identity() -> "Chunk":
        c = Chunk(is_leaf=True, c=float("nan"), d=float("nan"), size=0)
        c._is_identity = True
        return c


# ----------------------------------------------------------------------
# Composition: O(1) work, O(1) span.  Just makes a parent node.
# ----------------------------------------------------------------------

def compose(left: Chunk, right: Chunk) -> Chunk:
    # Identity short-circuits (don't even allocate; these are free).
    if getattr(left, "_is_identity", False):
        return right
    if getattr(right, "_is_identity", False):
        return left
    return Chunk(
        is_leaf=False,
        left=left,
        right=right,
        size=left.size + right.size,
    )


# ----------------------------------------------------------------------
# Evaluation: walk the DAG, applying the function to (h_in, h_in').
# Cost = total number of internal+leaf nodes visited = O(chunk.size).
# Span = depth of the DAG.
# Returns (h_out, h_out', work_done, depth).
# ----------------------------------------------------------------------

def evaluate(chunk: Chunk, h_in_prev: float, h_in_prev_prev: float) -> Tuple[float, float, int, int]:
    if getattr(chunk, "_is_identity", False):
        return h_in_prev, h_in_prev_prev, 0, 0
    if chunk.is_leaf:
        h_out = chunk.c * h_in_prev * h_in_prev_prev + chunk.d
        h_out_prime = h_in_prev
        return h_out, h_out_prime, 1, 1
    # Composition: evaluate left first, then right.
    h1, h1p, w_left, d_left = evaluate(chunk.left, h_in_prev, h_in_prev_prev)
    h2, h2p, w_right, d_right = evaluate(chunk.right, h1, h1p)
    # Work adds; span is sequential here (right depends on left's output).
    return h2, h2p, w_left + w_right + 1, d_left + d_right + 1


# ----------------------------------------------------------------------
# Sequential reference.
# ----------------------------------------------------------------------

def sequential(c, d, h0, h1):
    """c, d are lists of length N+1 with valid entries at indices 2..N.
    h[0]=h0, h[1]=h1.  Returns h[0..N]."""
    N = len(c) - 1
    h = [None] * (N + 1)
    h[0] = h0
    h[1] = h1
    for t in range(2, N + 1):
        h[t] = c[t] * h[t - 1] * h[t - 2] + d[t]
    return h


# ----------------------------------------------------------------------
# Lazy-DAG parallel-scan (Blelloch up-sweep + down-sweep), instrumented.
# Input:  per-step leaf chunks for t=2..N (indexed 0..N-2 in a Python list).
# Output: prefix chunks P[t] for t=2..N representing the composition
#         leaf_2 ; leaf_3 ; ... ; leaf_t  (left-to-right means "earliest first").
# Then h[t] = evaluate(P[t], h1, h0).
# ----------------------------------------------------------------------

def parallel_scan(leaves: list[Chunk]):
    """
    leaves[i] is the chunk for time t = i+2 (so length n = N-1).
    Pads to next power of two with identity chunks.
    Returns (prefix_chunks, comp_work, comp_span)
      prefix_chunks[i] = composition leaf[0] ; leaf[1] ; ... ; leaf[i]
      comp_work        = total compose() calls
      comp_span        = number of parallel rounds (depth of compositions)
    """
    n = len(leaves)
    size = 1
    while size < n:
        size *= 2
    padded = list(leaves) + [Chunk.identity() for _ in range(size - n)]

    comp_work = 0
    comp_span = 0  # Blelloch is 2*log2(size) rounds (up + down).

    # ---- Up-sweep ----
    # tree[d][i] = composition of padded[i * 2^d .. (i+1) * 2^d - 1]
    # We do it in-place on `padded` per the standard Blelloch presentation.
    arr = list(padded)
    d = 1
    while d < size:
        # Round: combine pairs at stride 2d.
        for i in range(0, size, 2 * d):
            left = arr[i + d - 1]
            right = arr[i + 2 * d - 1]
            arr[i + 2 * d - 1] = compose(left, right)
            comp_work += 1
        comp_span += 1
        d *= 2

    # Save the total (root) for later, then clear root to identity (exclusive scan).
    total = arr[size - 1]
    arr[size - 1] = Chunk.identity()

    # ---- Down-sweep ----
    d = size // 2
    while d >= 1:
        for i in range(0, size, 2 * d):
            t = arr[i + d - 1]                # left subtree's value
            arr[i + d - 1] = arr[i + 2 * d - 1]    # left gets parent
            arr[i + 2 * d - 1] = compose(arr[i + 2 * d - 1], t)  # right = parent ; t
            comp_work += 1
        comp_span += 1
        d //= 2

    # Now arr is the EXCLUSIVE prefix: arr[i] = composition of padded[0..i-1].
    # We want INCLUSIVE: inclusive[i] = compose(arr[i], padded[i]) for i < n,
    # except inclusive[n-1] = total.
    inclusive = []
    for i in range(n):
        if i == n - 1:
            # The inclusive sum at the last real position is exactly `total`
            # only if size == n; otherwise it's the same composition because
            # padding is identity.
            inclusive.append(compose(arr[i], padded[i]))
            comp_work += 1
        else:
            inclusive.append(compose(arr[i], padded[i]))
            comp_work += 1
    # That last round is one more parallel step.
    comp_span += 1

    return inclusive, comp_work, comp_span


# ----------------------------------------------------------------------
# Run an experiment for a given N and report all complexity numbers.
# ----------------------------------------------------------------------

def run_experiment(N: int, seed: int = 0):
    import random
    random.seed(seed)

    # Make per-step coefficients.  c[t], d[t] for t = 2..N.
    # Keep them small so probability values stay in [0, 1] roughly.
    c = [None, None] + [random.uniform(0.5, 0.9) for _ in range(2, N + 1)]
    d = [None, None] + [random.uniform(0.0, 0.1) for _ in range(2, N + 1)]
    h0, h1 = 0.3, 0.4

    # ---- Sequential ----
    h_seq = sequential(c, d, h0, h1)
    seq_work = N - 1   # one step per t in 2..N
    seq_span = N - 1   # strict data dependence

    # ---- Parallel scan (lazy-DAG) ----
    leaves = [Chunk(is_leaf=True, c=c[t], d=d[t]) for t in range(2, N + 1)]
    prefix_chunks, comp_work, comp_span = parallel_scan(leaves)

    # Final per-position evaluation.
    # eval_work[i]: work to evaluate prefix_chunks[i] at (h1, h0).
    # All N-1 evaluations are independent (parallel), so:
    #   eval_work_total = sum of per-chunk work
    #   eval_span       = max of per-chunk depth
    eval_work_total = 0
    eval_span_max = 0
    chunk_sizes = []
    for i, chunk in enumerate(prefix_chunks):
        h_par, _, w, dep = evaluate(chunk, h1, h0)
        # Sanity: should match sequential.
        t = i + 2
        assert math.isclose(h_par, h_seq[t], rel_tol=1e-9, abs_tol=1e-12), \
            f"mismatch at t={t}: par={h_par}, seq={h_seq[t]}"
        eval_work_total += w
        eval_span_max = max(eval_span_max, dep)
        chunk_sizes.append(chunk.size)

    par_work = comp_work + eval_work_total
    par_span = comp_span + eval_span_max  # composition rounds then eval rounds

    return {
        "N": N,
        "seq_work": seq_work,
        "seq_span": seq_span,
        "comp_work": comp_work,
        "comp_span": comp_span,
        "eval_work_total": eval_work_total,
        "eval_span_max": eval_span_max,
        "par_work": par_work,
        "par_span": par_span,
        "max_chunk_size": max(chunk_sizes),
        "avg_chunk_size": sum(chunk_sizes) / len(chunk_sizes),
    }


def main():
    print(f"{'N':>6} | {'seq_work':>10} {'seq_span':>10} | "
          f"{'comp_work':>10} {'comp_span':>10} | "
          f"{'eval_work':>12} {'eval_span':>10} | "
          f"{'par_work':>10} {'par_span':>10} | "
          f"{'max_chunk':>10}")
    print("-" * 130)
    for N in [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]:
        r = run_experiment(N)
        print(f"{r['N']:>6} | {r['seq_work']:>10} {r['seq_span']:>10} | "
              f"{r['comp_work']:>10} {r['comp_span']:>10} | "
              f"{r['eval_work_total']:>12} {r['eval_span_max']:>10} | "
              f"{r['par_work']:>10} {r['par_span']:>10} | "
              f"{r['max_chunk_size']:>10}")

    # Now let's also print the work *ratio* and span *ratio* against N, to
    # diagnose the asymptotic behaviour.
    print()
    print("Ratios:")
    print(f"{'N':>6} | {'par_work/N^2':>14} {'par_work/N':>14} | "
          f"{'par_span/N':>14} {'par_span/logN':>16}")
    print("-" * 90)
    for N in [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]:
        r = run_experiment(N)
        print(f"{r['N']:>6} | "
              f"{r['par_work'] / (N * N):>14.4f} "
              f"{r['par_work'] / N:>14.4f} | "
              f"{r['par_span'] / N:>14.4f} "
              f"{r['par_span'] / math.log2(N):>16.4f}")


if __name__ == "__main__":
    main()
