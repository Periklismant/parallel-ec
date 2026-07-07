import os, sys, json, time, statistics, math, csv as csvmod, warnings, gc
warnings.filterwarnings("ignore")
import numpy as np
from scipy import sparse as sp
KLAY_EXPORT_PATH = "/home/periklis/frameworks/parallel-ec/data/klay_export"
sys.path.insert(0, KLAY_EXPORT_PATH)
import jax, jax.numpy as jnp

print("JAX version:", jax.__version__)
print("JAX default backend:", jax.default_backend())
print("JAX devices:", jax.devices())
print("JAX local devices:", jax.local_devices())

import user_verify as U
import klay_eval as K
from setup_tpec import setup_window


EXAMPLE = sys.argv[1]; DATASET = sys.argv[2]; WRITE_HEADER = (sys.argv[3] == "header")
T_LIST = [2**k for k in range(8, 18)]          # 256 ... 131072
CSVP = f"{KLAY_EXPORT_PATH}/scaling_results.csv"
ds_name = {'c': 'caviar', 'm': 'maritime'}[EXAMPLE]
CIRCUITS_PATH= "/home/periklis/frameworks/parallel-ec/data/circuits"
CIRC = f"{CIRCUITS_PATH}/{ds_name}"

# ---- real engine state once; keep ORIGINAL (T0) matrices to re-tile from ----
src, app, definitions, er = setup_window(EXAMPLE, DATASET, 0)
dim1 = src.ER.dim1
decls = app.declarations
joinkey = {"_".join(k): k for k in decls}
orig_ev = {k: inst.matrix.copy() for k, inst in src.sev.instances.items()}
orig_fl = {k: inst.matrix.copy() for k, inst in src.simple.instances.items()}

manifest = json.load(open(f"{CIRCUITS_PATH}/manifest.json"))
by_fvp = {}
for m in manifest:
    if m["dataset"] != ds_name or m["role"] not in ("matrix_B", "matrix_C"): continue
    by_fvp.setdefault(m["fluent"], {})[m["role"]] = m
fvps = sorted(f for f, d in by_fvp.items() if "matrix_B" in d and "matrix_C" in d)

def fvp_key(fluent):
    for k in decls:
        if "_".join(k) == fluent: return k
    raise KeyError(fluent)

def tile_to(M, T):
    t0 = M.shape[1]; reps = math.ceil(T / t0)
    return sp.hstack([M] * reps, format='csr')[:, :T]

ones = np.ones((dim1, 1))
def base_dense(name, fallback_ndim):
    k = joinkey.get(name)
    if k in src.sev.instances:    return src.sev.instances[k].matrix.toarray()
    if k in src.simple.instances: return src.simple.instances[k].matrix.toarray()
    nd = decls.get(k, {}).get("Ndim", fallback_ndim) if k else fallback_ndim
    return np.zeros((dim1 ** nd, src.ER.dim2))
def leaf_tensor(v, ndim):
    if v.endswith("_1"): return np.kron(base_dense(v[:-2], 1), ones)
    if v.endswith("_2"): return np.kron(ones, base_dense(v[:-2], 1))
    return base_dense(v, ndim)

def reps_for(M):
    return 20 if M < 100_000 else 12 if M < 500_000 else 8 if M < 2_000_000 else 5

def time_scipy(fn, warmups, repeats):
    fn()
    for _ in range(warmups): fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return statistics.median(ts)

rows_out = []
backend = None
for T in T_LIST:
    # re-tile all matrices from originals to width T; refresh class empties
    for k, M in orig_ev.items(): src.sev.instances[k].matrix = tile_to(M, T)
    for k, M in orig_fl.items(): src.simple.instances[k].matrix = tile_to(M, T)
    src.ER.dim2 = T
    src.sev.empty = {1: sp.csr_matrix((dim1, T)), 2: sp.csr_matrix((dim1**2, T))}
    src.simple.empty = {1: sp.csr_matrix((dim1, T)), 2: sp.csr_matrix((dim1**2, T))}
    open0 = {d: sp.csr_matrix((dim1**d, T)) for d in (1, 2)}
    tq = {}
    for d in (1, 2):
        m = sp.dok_matrix((dim1**d, T)); m[:, -1] = 1.0; tq[d] = sp.csr_matrix(m)

    t_tpec_list, t_circ_list = [], []
    for fluent in fvps:
        key = fvp_key(fluent); ndim = decls[key]["Ndim"]; M = (dim1**ndim) * T
        wu, rp = 2, reps_for(M)
        holds = definitions[key]["holdsAt"]
        t_tpec = time_scipy(lambda: holds(open0[ndim], tq[ndim]), wu, rp)
        t_circ = 0.0
        for role in ("matrix_B", "matrix_C"):
            text = open(os.path.join(CIRC, by_fvp[fluent][role]["file"].split("/")[-1])).read().strip()
            root = U.parse_expression(text); variables = sorted(U.scope(root))
            leaves = [jnp.asarray(leaf_tensor(v, ndim), dtype=jnp.float32) for v in variables]
            flat = jnp.stack(leaves, axis=-1).reshape((-1, len(variables)))
            del leaves
            bfn, backend = K.make_batched_func(root, variables)
            t_circ += K.time_jax_function(bfn, flat, warmups=wu, repeats=rp)["median_s"]
            del flat, bfn
        t_tpec_list.append(t_tpec); t_circ_list.append(t_circ)
    a = np.array(t_tpec_list); b = np.array(t_circ_list)
    rows_out.append([ds_name, DATASET, dim1, T, len(fvps),
                     a.mean()*1e3, a.std(ddof=1)*1e3, b.mean()*1e3, b.std(ddof=1)*1e3, backend])
    print(f"{ds_name:9s} T={T:7d} (dim1={dim1})  TensorpEC {a.mean()*1e3:8.3f}±{a.std(ddof=1)*1e3:6.3f} ms   "
          f"{backend} {b.mean()*1e3:8.3f}±{b.std(ddof=1)*1e3:6.3f} ms")
    jax.clear_caches(); gc.collect()

hdr = ["dataset","csv","dim1","T","n_fvps","tpec_mean_ms","tpec_std_ms","circ_mean_ms","circ_std_ms","backend"]
mode = "w" if WRITE_HEADER else "a"
with open(CSVP, mode, newline="") as f:
    w = csvmod.writer(f)
    if WRITE_HEADER: w.writerow(hdr)
    w.writerows(rows_out)
print(f"[wrote {len(rows_out)} rows for {ds_name} -> {CSVP}]")
