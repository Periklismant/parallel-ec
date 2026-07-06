# Benchmark: Tensor-pEC vs vmap-KLay evaluation of matrix_B / matrix_C

Compares two ways of evaluating each fluent's `matrix_B` and `matrix_C` on the **same
input data the Tensor-pEC repo uses** (the CAVIAR `smooth`/`strong` and maritime `Brest`
CSVs), at the repo's own window configuration (`run-exps.py`: caviar W=24360/clock=40,
maritime W=610/clock=1).

## What is timed
* **Tensor-pEC** — exactly the matrix_B/matrix_C evaluation, i.e. the call
  `matrix_B, matrix_C = definition['holdsAt'](open_matrix, termAtQt)`
  (`processSimpleFluents.py:151`). Everything after it (the `@U`, the bidiagonal
  `spsolve`) is the inertia solve and is **not** timed. Timed over warmups+repeats,
  steady-state median (scipy has no compile step).
* **vmap-KLay** — your `eval_klay_circuit_jax.py` path: parse the circuit, build the
  KLay circuit, `circuit.to_jax_function(semiring="real")`, `jax.jit(jax.vmap(...))`,
  and time with **your** `time_jax_function` (steady-state median, JIT compile excluded
  exactly as your harness does). The leaf tensors are the *same* input matrices, grounded
  to each fluent's argument positions (unary events `kron`-lifted to `_1`/`_2`, dim-2
  relations used directly) — i.e. exactly the tensors Tensor-pEC forms internally.

Per FVP both methods produce matrix_B **and** matrix_C, so the per-FVP number is
`holdsAt` for Tensor-pEC and `time(matrix_B) + time(matrix_C)` for the circuits.
We report mean ± std of those per-FVP times.

## KLay vs the JAX-interpreter fallback
`klay` pulls in torch + CUDA and would not fit on the sandbox disk, so the runs here used a
**pure-JAX interpreter of the identical circuits** through your same `time_jax_function`
harness (`klay_eval.make_batched_func` reports backend `jax-interp`). In your environment
the very same script imports `klay` and reports backend `klay` automatically — no code
change. Real KLay compiles an optimised layered kernel, so treat the `jax-interp` numbers
as a same-order proxy (typically an upper bound on KLay's steady-state time).

## Correctness
Every circuit is checked against the tensor code on the real data each run; max abs
difference was ≤ 5e-8 across all FVPs/groundings (fp noise from the sparse→dense path).

## Run it
```
python benchmark.py c smooth     # caviar, smooth dataset
python benchmark.py c strong     # caviar, strong dataset
python benchmark.py m Brest      # maritime
```
Edit the two path constants if your checkout differs: `setup_tpec.py` (the
`Tensor-pEC-code` repo root) and `benchmark.py` (`CIRC`, the circuits folder).
`moving` is excluded from the paired comparison because its `matrix_C` is the non-Boolean
condition (see the circuits README); `moving__matrix_B` is benchmarkable on its own.

---

## Scaling experiment (added): same window size for both datasets

`benchmark_scaling.py` sweeps the **window size** = number of timesteps
`T = W/clock` over `2^8 … 2^17` (256 … 131072), the **same T for both datasets**, and
records mean ± std of the per-FVP `matrix_B+matrix_C` eval time for each method. Run:

```
python benchmark_scaling.py c smooth header   # caviar, writes header + rows
python benchmark_scaling.py m Brest  append   # maritime, appends rows
python plot_scaling.py                        # -> scaling.png
```

Because matrix_B/matrix_C are computed **per timestep independently** (the only
cross-time coupling is the inertia `spsolve`, which is *not* timed), and the repo CSVs
don't span 2^17 distinct steps (maritime has ~600), each dataset's real per-window
detection matrices are **tiled along the time axis** to the target T (same values and
sparsity, just repeated). Entity count `dim1` stays at the data's value (caviar 4,
maritime 23); `T` is what scales. Results in `scaling_results.csv`, curve in `scaling.png`.

What the curves show here (backend `jax-interp`; real KLay will differ — typically faster,
and should scale better on the large caviar `matrix_C` circuits because KLay shares
subexpressions whereas the interpreter unrolls the tree): both methods scale ~linearly in
T; the vmap path is ~3–40x faster across the range, with the gap widest at small T (where
scipy's per-call overhead dominates) and narrowing as T grows. Re-run in your KLay
environment to populate the real-KLay curve.
