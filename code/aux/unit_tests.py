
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


def _tensorec_correctness(C=8, N=64):
    """Check the Tensor-EC holdsAt against the parallel scan on the same inputs.

    On well-formed interval data (random_interval_inputs) the two MUST agree
    cell-for-cell -- they are the same EC inertia computed two different ways. On
    independent Bernoulli data they are EXPECTED to differ wherever an initiation
    falls inside an already-open interval (the recurrence treats it as a no-op;
    the interval walk handles it differently). That divergence is precisely why
    the sweep feeds well-formed data whenever Tensor-EC participates.
    """
    if not tensorec_available():
        hint = f"  ({_TENSOR_EC_IMPORT_ERROR})" if _TENSOR_EC_IMPORT_ERROR else ""
        print("=== Tensor-EC agreement ===")
        print("  Tensor-EC not found; set TENSOR_EC_DIR to its directory to enable "
              "the comparison." + hint + "\n")
        return

    print("=== Tensor-EC vs parallel-scan holdsAt agreement ===")
    ok_all = True
    for s in range(3):
        iota, tau = random_interval_inputs(N, C, seed=s)
        h = np.asarray(boolean_ec(iota, tau, parallel=True)).reshape(N, C * C).T.astype(bool)
        g = tensorec_holdsAt(iota, tau)
        match = bool(np.array_equal(h, g))
        ok_all &= match
        print(f"  well-formed intervals, seed {s}: identical = {match}")
    print(f"  -> {'PASS' if ok_all else 'FAIL'}: on valid EC input the scan and "
          f"Tensor-EC produce the same holdsAt tensor")

    iota, tau = random_boolean_inputs(N, C, seed=0, p=0.1)
    h = np.asarray(boolean_ec(iota, tau, parallel=True)).reshape(N, C * C).T.astype(bool)
    g = tensorec_holdsAt(iota, tau)
    nmis = int(np.sum(h != g))
    print(f"  independent Bernoulli p=0.1: {nmis}/{h.size} cells differ "
          f"(overlapping intervals -- the two define holdsAt differently there)")
    print()

