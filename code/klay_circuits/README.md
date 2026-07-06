# Tensor-pEC fluent definitions → d-DNNF circuits (KLay-parseable)

Generated from `eftsilio/Tensor-pEC-code` examples `caviar` and `maritime`.
Every file is in the text format your `eval_klay_circuit_jax.py` parses
(`*` = AND, `+` = OR, `n_x` = ¬x), and every file has been checked with **your own**
`parse_expression` + `verify_ddnnf` (decomposable ANDs, deterministic ORs) and
numerically verified to reproduce the original tensor code to ≤ 2e-16.

## Does `holdsAtPerson` == the d-DNNF of `person=true`?  (your question)

**Yes for the event logic, with one precise caveat.** Each definition computes a
fluent's **initiation** and **termination conditions** using a fixed probabilistic-logic
idiom set, which is exactly weighted model counting (WMC) of the fluent's Event-Calculus
rules — i.e. the value of its determinized d-DNNF in the real semiring:

| tensor code | logical meaning | real-semiring d-DNNF |
|---|---|---|
| `a + b - a.multiply(b)` | a ∨ b (noisy-OR)  | `a + n_a*b` |
| `a.multiply(b)` / `a*b` | a ∧ b | `a * b` |
| `a - a.multiply(b)` | a ∧ ¬b | `a * n_b` |
| `1 - a` (e.g. `1.0-term.toarray()`) | ¬a | `n_a` |
| `sp.kron(x, ones)` | ground unary event to argument **1** | literal `x_1` |
| `sp.kron(ones, x)` | ground unary event to argument **2** | literal `x_2` |
| `__getHoldsAtMatrix__(('person','true'))` | derived fluent literal | `person_true` |

`a + b - a*b` is just the *expanded value* of the determinized d-DNNF `a + n_a*b`
(evaluate the latter in the real semiring: `pa + (1-pa)pb = pa+pb-pa*pb`). So
`initiatedAtX`/`terminatedAtX` **are** the d-DNNFs of the fluent's init/term conditions.

**Caveat — `matrix_B`/`matrix_C` are not d-DNNFs as wholes.** `holdsAtX` assembles them
from the init/term circuits *plus the solver's boundary tensors* and the inertia coupling:

```
matrix_B = (init ∧ ¬term)  + open_tensor            # init only, for moving
matrix_C = (term-combination) + matrix_B + termAtQt # solver-specific per fluent
```

`open_tensor` and `termAtQt` are added **linearly** and can co-occur with the event logic
(so `matrix_B` can reach 2 — not Boolean). They are EC inertia bookkeeping, not part of the
fluent's logic, and the temporal inertia itself is the bidiagonal **recurrence**, not a static
circuit. The d-DNNF-compilable payload that KLay accelerates is therefore the init/term logic.

## What's in here

For every fluent we provide (all verified):
* `<fluent>__init.txt`            — the initiation condition d-DNNF
* `<fluent>__term[/_t1/_t2].txt`  — the termination condition(s); `_t1/_t2` when the rule has
                                    two termination tensors (matrix_C ORs them)
* `<fluent>__matrix_B.txt`        — `matrix_B` **event-logic core** (with `open_tensor`=0)
* `<fluent>__matrix_C.txt`        — `matrix_C` **event-logic core** (with `open_tensor`=`termAtQt`=0)

To get the full solver tensors, add the boundary tensors back elementwise:
`matrix_B = eval(matrix_B.txt) + open_tensor`, `matrix_C = eval(matrix_C.txt) + termAtQt`.

## Variable legend
* Bare name (`walking`, `gap_start`, `velocity_GrMin_LtMax`, `close_fightDist_true`,
  `orientation_true`) = an input event / relation literal. Two-argument relations
  (`close_*Dist_*`, `orientation_*`) are already per-pair and carry no suffix.
* `_1` / `_2` suffix = the unary event grounded to the **first / second** argument of a
  binary fluent (e.g. `walking_1` = person-1 walks, `walking_2` = person-2 walks).
* `person_true`, `withinArea_nearPorts_true`, `withinArea_nearCoast_true`, … = a *derived
  fluent* used as an input literal (its own holdsAt).
* `n_x` = ¬x (your convention).

## The one exception: `moving` termination
`terminatedAtMoving()[0]` (= `matrix_C` for moving) is **not** a free-variable d-DNNF.
Its hand-written tensor formula uses real-valued inclusion–exclusion (`*-1`, `A_2 − A_1`)
that takes values in **{-1, 0, 1}** on independent inputs, so it is not the WMC of any
Boolean function and KLay's real semiring cannot reproduce it. It collapses to **{0,1}**
only on the 196 inputs that respect activity exclusivity (per person ≤1 of
active/inactive/running/abrupt/walking/disappear) and `close_moveDist_true XOR false`.
`moving__init.txt` and `moving__matrix_B.txt` are fine and provided. To compile moving's
termination you'd first need its rule rewritten as an explicit Boolean formula (or compiled
with those mutual-exclusion constraints as evidence) — happy to do either.

## Reproduce / verify
`generator/` contains the full pipeline:
* `tracer.py`   — traces a definition into an exact multilinear polynomial (integer coeffs,
                  so the Boolean check is exact) and verifies the trace vs the real tensor code.
* `compiler.py` — polynomial → compact valid d-DNNF (forced-literal factoring + Cartesian
                  decomposition + Shannon split) → your text format; `eval_ast` re-checks.
* `user_verify.py` — your `parse_expression`/`verify_ddnnf`, used to gate every file.
* `generate.py` — drives both examples and writes these files + `manifest.json`.

`manifest.json` lists, per file: variables, circuit size, d-DNNF validity, and the measured
max error vs the tensor code.
