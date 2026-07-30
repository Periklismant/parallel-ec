# ===========================================================================
# Linear-solve baselines 
# ===========================================================================
# The tensor-based methods (Tensor-EC for the Boolean axiom, Tensor-pEC for the
# probabilistic one) evaluate inertia by solving a single bidiagonal triangular
# system.
#
#   tensorpec_scipy: scipy.sparse spsolve_triangular, single-threaded CPU. This is
#                  the natural stand-in for Tensor-EC / Tensor-pEC, which are
#                  themselves scipy-sparse CPU methods -- but without the object /
#                  interval / framework overhead, so the comparison isolates the
#                  inertia solve. Column key: "solve_scipy".
#   tensorpec_jax   : jax.scipy.linalg.solve_triangular on a DENSE (M, M) matrix,
#                  M = n_rows * N. Runs on CPU or GPU, giving a GPU baseline the
#                  frameworks never had (so the scan's GPU column is matched by a
#                  tensor GPU column). Because it is dense it is O(M^2) memory and
#                  only viable for small M -- gated by max_bytes / the time budget,
#                  opt-in via include_tensorpec_jax. Keys: "solve_jax_cpu/gpu".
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

import jax
import jax.numpy as jnp
from scipy import sparse as sp
from scipy.sparse import linalg as splg
from jax.scipy import linalg as jlg
from time import process_time
import numpy as np
from config import PROB_DTYPE


__all__ = ["_solver_BC_boolean_synth", "_solver_BC_prob_synth", "_force_query_boundary", "_scipy_solve_runner", "_jax_solve_runner"]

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


def tensorpec_scipy(initiations_or_matrix_B, terminations_or_matrix_C, method='crisp', verbose=False):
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


def tensorpec_jax(initiations_or_matrix_B, terminations_or_matrix_C, method='crisp'):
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
# Split prep / timed-solve runners (the system is built ONCE outside the timed 
# region, so the benchmark times only the solve, matching how _bench times 
# only the scan on device-resident inputs).
# ---------------------------------------------------------------------------

def _solve_prep(matrix_B_rt, matrix_C_rt):
    """Build the bidiagonal system (matrix_G1, matrix_G2, vector_b, shape) from
    (matrix_B, matrix_C) exactly as tensorpec_scipy does. Caller has already applied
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
    """Zero-arg callable computing one holdsAt via tensorpec_scipy's solve. The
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
    """Zero-arg callable computing one holdsAt via tensorpec_jax's dense solve on
    `device`. The dense (M, M) G and the RHS are built and moved to the device
    ONCE (untimed); only the triangular solve is timed. DENSE: O(M^2) memory --
    guard the call site with a byte budget."""
    G1, G2, vector_b, shape = _solve_prep(matrix_B_rt, matrix_C_rt)
    G = jax.device_put(jnp.asarray((G1 + G2).toarray(), PROB_DTYPE), device)
    b = jax.device_put(jnp.asarray(vector_b, PROB_DTYPE), device)
    G.block_until_ready()
    b.block_until_ready()

    def run():
        h = jlg.solve_triangular(G, b, trans=0, lower=True, unit_diagonal=True)
        if method == 'crisp':
            h = jnp.clip(h, max=1.0)
        return h
    return run


def solve_holdsAt(matrix_B_rt, matrix_C_rt, method, backend='scipy'):
    Bf, Cf = _force_query_boundary(matrix_B_rt, matrix_C_rt)
    solver = tensorpec_scipy if backend == 'scipy' else tensorpec_jax
    return solver(Bf, Cf, method)


# --- Mapping raw EC inputs onto the solver's (matrix_B, matrix_C) pair ---------
# For the deterministic axiom matrix_B = initiations and matrix_C = terminations.
# For the probabilistic axiom (eq. 13) the recurrence is h[t]=a[t]h[t-1]+b[t]
# with a = P(nu_tau) - P(iota_nu_tau) and b = P(iota); the solver's subdiagonal
# is matrix_C - 1 = -a, so matrix_C = 1 - (P(nu_tau) - P(iota_nu_tau)) and
# matrix_B = P(iota).

def _solver_BC_boolean_synth(iota_NCC, tau_NCC):
    return _to_rt(iota_NCC), _to_rt(tau_NCC)


def _solver_BC_prob_synth(p_iota_NCC, p_nu_tau_NCC, p_iota_nu_tau_NCC):
    B = _to_rt(p_iota_NCC)
    C = 1.0 - (_to_rt(p_nu_tau_NCC) - _to_rt(p_iota_nu_tau_NCC))
    return B, C

