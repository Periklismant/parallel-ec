import os, sys, json, time, statistics, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy import sparse as sp
sys.path.insert(0, "/home/periklis/frameworks/parallel-ec/data/circuits")

import jax, jax.numpy as jnp
import user_verify as U
import klay_eval as K
from setup_tpec import setup_window

EXAMPLE = sys.argv[1] if len(sys.argv) > 1 else 'c'
DATASET = sys.argv[2] if len(sys.argv) > 2 else 'smooth'
CIRC = {'c': "/mnt/user-data/outputs/klay_circuits/caviar",
        'm': "/mnt/user-data/outputs/klay_circuits/maritime"}[EXAMPLE]

# ---- 1. real Tensor-pEC state (same data/config as run-exps.py) ----
src, app, definitions, er = setup_window(EXAMPLE, DATASET, 0)
dim1, T = src.ER.dim1, src.ER.dim2
decls = app.declarations
# join('_') of a declaration key -> key  (to map circuit fluent-name back to FVP)
joinkey = {"_".join(k): k for k in decls}

def base_matrix(name, ndim):
    """dense (pre-grounding) matrix for a leaf base-name; zeros if absent this window."""
    k = joinkey.get(name)
    if k is not None and k in src.sev.instances:
        return src.sev.instances[k].matrix.toarray()
    if k is not None and k in src.simple.instances:
        return src.simple.instances[k].matrix.toarray()
    # absent -> zeros of the right pre-grounding shape
    nd = decls.get(k, {}).get("Ndim", 1) if k else 1
    return np.zeros((dim1 ** nd, T))

ones = np.ones((dim1, 1))
def leaf_tensor(varname, fluent_ndim):
    """grounded (dim1**fluent_ndim, T) tensor for a circuit variable."""
    if varname.endswith("_1") or varname.endswith("_2"):
        base = base_matrix(varname[:-2], 1)               # unary event/fluent
        if varname.endswith("_1"): g = np.kron(base, ones)         # row i*dim1+j -> base[i]
        else:                       g = np.kron(ones, base)        # row i*dim1+j -> base[j]
        return g
    base = base_matrix(varname, fluent_ndim)
    return base  # bare: dim2 event already (dim1**2,T), or unary fluent (dim1,T)

def fvp_key_from_fluent(fluent_name):
    if fluent_name in joinkey: return joinkey[fluent_name]
    # matrix_B/C files use full name e.g. 'person_true'; init/term use 'person'
    for k in decls:
        if "_".join(k) == fluent_name: return k
    raise KeyError(fluent_name)

# ---- 2. gather circuits from the manifest (matrix_B & matrix_C per FVP) ----
manifest = json.load(open("/mnt/user-data/outputs/klay_circuits/manifest.json"))
ds_name = {'c': 'caviar', 'm': 'maritime'}[EXAMPLE]
by_fvp = {}
for m in manifest:
    if m["dataset"] != ds_name or m["role"] not in ("matrix_B", "matrix_C"): continue
    by_fvp.setdefault(m["fluent"], {})[m["role"]] = m
# keep only FVPs that have BOTH matrix_B and matrix_C as valid circuits
fvps = [f for f, d in by_fvp.items() if "matrix_B" in d and "matrix_C" in d]
fvps.sort()

def time_scipy(fn, *a, warmups=5, repeats=30):
    fn(*a)
    for _ in range(warmups): fn(*a)
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter(); fn(*a); ts.append(time.perf_counter() - t0)
    return {"mean_s": statistics.mean(ts), "median_s": statistics.median(ts),
            "min_s": min(ts), "max_s": max(ts)}

backend = None
rows = []
print(f"=== {ds_name}/{DATASET}  dim1(entities)={dim1}  T(timesteps)={T} ===")
print(f"{'FVP':24s} {'ndim':4s} {'gnds':6s} {'TensorpEC mB+mC':>16s} {'circuit mB+mC':>15s} {'speedup':>8s} {'max|Δ|':>9s}")
for fluent in fvps:
    key = fvp_key_from_fluent(fluent)
    ndim = decls[key]["Ndim"]
    n_gnd = (dim1 ** ndim) * T
    # --- Tensor-pEC: time holdsAt (evaluates matrix_B AND matrix_C) ---
    open0 = src.ER.empty[ndim]; tq = src.ER.termAtQt[ndim]
    holds = definitions[key]["holdsAt"]
    tp = time_scipy(lambda: holds(open0, tq))
    # ground-truth matrix_B/matrix_C with boundaries zeroed (== what the circuits compute)
    mB_true, mC_true = holds(src.ER.empty[ndim], src.ER.empty[ndim])
    # --- circuits: build leaf tensors, time vmap eval with YOUR harness ---
    t_circ = 0.0; maxdiff = 0.0
    for role, truth in (("matrix_B", mB_true), ("matrix_C", mC_true)):
        text = open(os.path.join(CIRC, by_fvp[fluent][role]["file"].split("/")[-1])).read().strip()
        root = U.parse_expression(text)
        variables = sorted(U.scope(root))
        leaves = {v: jnp.asarray(leaf_tensor(v, ndim)) for v in variables}
        stacked = jnp.stack([leaves[v] for v in variables], axis=-1)        # (G,T,nv)
        flat = stacked.reshape((-1, len(variables)))
        bfn, backend = K.make_batched_func(root, variables)
        tj = K.time_jax_function(bfn, flat, warmups=5, repeats=30)
        t_circ += tj["median_s"]
        # correctness vs tensor code
        out = np.asarray(bfn(flat)).reshape(dim1 ** ndim, T)
        maxdiff = max(maxdiff, float(np.max(np.abs(out - truth.toarray()))))
    sp_up = tp["median_s"] / t_circ if t_circ else float('nan')
    rows.append((fluent, ndim, tp["median_s"], t_circ, sp_up, maxdiff))
    print(f"{fluent:24s} {ndim:^4d} {n_gnd:6d} {tp['median_s']*1e3:13.4f}ms {t_circ*1e3:12.4f}ms {sp_up:7.2f}x {maxdiff:9.1e}")

tpec = np.array([r[2] for r in rows]); circ = np.array([r[3] for r in rows])
print(f"\nbackend for circuits: {backend}   (FVPs compared: {len(rows)})")
print(f"Tensor-pEC  matrix_B+matrix_C eval:  mean={tpec.mean()*1e3:.4f} ms  std={tpec.std(ddof=1)*1e3:.4f} ms")
print(f"{backend:>11s} matrix_B+matrix_C eval:  mean={circ.mean()*1e3:.4f} ms  std={circ.std(ddof=1)*1e3:.4f} ms")
print(f"max |circuit - tensorcode| over all FVPs/groundings: {max(r[5] for r in rows):.1e}")
