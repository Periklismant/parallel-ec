"""Your eval_klay_circuit_jax.py evaluation+timing code, verbatim, plus a pure-JAX
interpreter fallback for environments where `klay` (torch/CUDA deps) can't be installed.
In your environment the real-KLay path is taken automatically."""
from __future__ import annotations
import time, statistics
import jax, jax.numpy as jnp, numpy as np

# ---- verbatim from your script -------------------------------------------------
def block_until_ready(x):
    return jax.tree_util.tree_map(lambda y: y.block_until_ready(), x)

def time_jax_function(fn, *args, warmups=5, repeats=30):
    t0 = time.perf_counter(); y = fn(*args); block_until_ready(y)
    compile_plus_first_call = time.perf_counter() - t0
    for _ in range(warmups):
        y = fn(*args); block_until_ready(y)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter(); y = fn(*args); block_until_ready(y)
        times.append(time.perf_counter() - t0)
    return {"compile_plus_first_call_s": compile_plus_first_call,
            "mean_s": statistics.mean(times), "median_s": statistics.median(times),
            "min_s": min(times), "max_s": max(times), "repeats": repeats}

def _sign(name):  return -1 if (name.startswith("n_") and len(name) > 2) else 1
def _base(name):  return name[2:] if (name.startswith("n_") and len(name) > 2) else name

def build_klay_circuit(root, var_to_id):           # verbatim
    import klay
    circuit = klay.Circuit(); literal_cache = {}
    def build(n):
        from user_verify import Var, Mul, Add
        if isinstance(n, Var):
            lit_id = _sign(n.name) * var_to_id[_base(n.name)]
            if lit_id not in literal_cache: literal_cache[lit_id] = circuit.literal_node(lit_id)
            return literal_cache[lit_id]
        if isinstance(n, Mul): return circuit.and_node([build(c) for c in n.children])
        if isinstance(n, Add): return circuit.or_node([build(c) for c in n.children])
        raise TypeError(type(n))
    root_ptr = build(root); circuit.set_root(root_ptr); return circuit

# ---- pure-JAX interpreter of the SAME circuit (fallback when klay absent) -------
def build_jax_single_func(root, var_to_id):
    from user_verify import Var, Mul, Add
    def f(x):  # x: (n_vars,) real-semiring leaf values
        def ev(n):
            if isinstance(n, Var):
                v = x[var_to_id[_base(n.name)] - 1]
                return v if _sign(n.name) == 1 else 1.0 - v
            if isinstance(n, Mul):
                out = ev(n.children[0])
                for c in n.children[1:]: out = out * ev(c)
                return out
            out = ev(n.children[0])
            for c in n.children[1:]: out = out + ev(c)
            return out
        return ev(root)
    return f

def make_batched_func(root, variables):
    """Return (batched_func, backend_name). Uses real KLay if importable, else JAX interp.
    batched_func maps flat_inputs (M, n_vars) -> (M,) , matching your vmap pattern."""
    var_to_id = {v: i + 1 for i, v in enumerate(variables)}
    try:
        import klay  # noqa
        print("IMPORT KLAY SUCCEEDED")
        circuit = build_klay_circuit(root, var_to_id)
        single = circuit.to_jax_function(semiring="real")
        return jax.jit(jax.vmap(single)), "klay"
    except Exception:
        print("IMPORT KLAY FAILED")
        single = build_jax_single_func(root, var_to_id)
        return jax.jit(jax.vmap(single)), "jax-interp"
