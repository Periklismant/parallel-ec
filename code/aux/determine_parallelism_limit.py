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


