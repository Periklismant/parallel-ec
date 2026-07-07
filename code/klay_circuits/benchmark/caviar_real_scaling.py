import os, sys, json, time, statistics, math, csv as csvmod, warnings, gc
warnings.filterwarnings("ignore")
import numpy as np
from scipy import sparse as sp
sys.path.insert(0, "/home/periklis/frameworks/parallel-ec/data/klay_export")
import jax, jax.numpy as jnp
import user_verify as U, klay_eval as K
from setup_tpec import setup_window

EX="/home/periklis/frameworks/parallel-ec/code/Tensor-pEC_examples/caviar"
# full-span window so the base has the REAL 26k distinct timesteps
last=max(int(r[1]) for r in csvmod.reader(open(f"{EX}/datasets/smooth/smooth.csv"), delimiter='|') if len(r)>=2)
Wfull=((last//40)+2)*40
src, app, definitions, er = setup_window('c','smooth',0, window_size=Wfull)
dim1=src.ER.dim1; T0=src.ER.dim2; decls=app.declarations
joinkey={"_".join(k):k for k in decls}
orig_ev={k:i.matrix.copy() for k,i in src.sev.instances.items()}
orig_fl={k:i.matrix.copy() for k,i in src.simple.instances.items()}
print(f"REAL caviar data: dim1={dim1} entities, T0={T0} distinct timesteps (no tiling needed up to T0)")

manifest=json.load(open("/home/periklis/frameworks/parallel-ec/data/circuits/manifest.json"))
by_fvp={}
for m in manifest:
    if m["dataset"]=="caviar" and m["role"] in ("matrix_B","matrix_C"):
        by_fvp.setdefault(m["fluent"],{})[m["role"]]=m
fvps=sorted(f for f,d in by_fvp.items() if "matrix_B" in d and "matrix_C" in d)
def fkey(fl):
    for k in decls:
        if "_".join(k)==fl: return k
def slice_or_tile(M,T):
    if T<=M.shape[1]: return M[:,:T].tocsr()
    reps=math.ceil(T/M.shape[1]); return sp.hstack([M]*reps,format='csr')[:,:T]
ones=np.ones((dim1,1))
def bdense(name,nd):
    k=joinkey.get(name)
    if k in src.sev.instances: return src.sev.instances[k].matrix.toarray()
    if k in src.simple.instances: return src.simple.instances[k].matrix.toarray()
    n=decls.get(k,{}).get("Ndim",nd) if k else nd; return np.zeros((dim1**n,src.ER.dim2))
def leaf(v,nd):
    if v.endswith("_1"): return np.kron(bdense(v[:-2],1),ones)
    if v.endswith("_2"): return np.kron(ones,bdense(v[:-2],1))
    return bdense(v,nd)
def reps_for(M): return 20 if M<100_000 else 12 if M<500_000 else 8 if M<2_000_000 else 5
def tscipy(fn,wu,rp):
    fn()
    for _ in range(wu): fn()
    ts=[]
    for _ in range(rp):
        t=time.perf_counter(); fn(); ts.append(time.perf_counter()-t)
    return statistics.median(ts)

T_LIST=[2**k for k in range(8,15)]   # 256..16384, all <= T0=26451 -> REAL distinct columns
print(f"{'T':>7s} {'real?':6s} {'TensorpEC mean±std (ms)':>26s} {'circuit mean±std (ms)':>24s}")
rows=[]
for T in T_LIST:
    real = T<=T0
    for k,M in orig_ev.items(): src.sev.instances[k].matrix=slice_or_tile(M,T)
    for k,M in orig_fl.items(): src.simple.instances[k].matrix=slice_or_tile(M,T)
    src.ER.dim2=T
    src.sev.empty={1:sp.csr_matrix((dim1,T)),2:sp.csr_matrix((dim1**2,T))}
    src.simple.empty={1:sp.csr_matrix((dim1,T)),2:sp.csr_matrix((dim1**2,T))}
    open0={d:sp.csr_matrix((dim1**d,T)) for d in (1,2)}
    tq={}
    for d in (1,2):
        mm=sp.dok_matrix((dim1**d,T)); mm[:,-1]=1.0; tq[d]=sp.csr_matrix(mm)
    tp,tc=[],[]
    for fl in fvps:
        key=fkey(fl); nd=decls[key]["Ndim"]; M=(dim1**nd)*T; wu,rp=2,reps_for(M)
        holds=definitions[key]["holdsAt"]
        tp.append(tscipy(lambda: holds(open0[nd],tq[nd]),wu,rp))
        tcirc=0.0
        for role in ("matrix_B","matrix_C"):
            txt=open(os.path.join("/home/periklis/frameworks/parallel-ec/data/circuits/caviar",by_fvp[fl][role]["file"].split("/")[-1])).read().strip()
            root=U.parse_expression(txt); vrs=sorted(U.scope(root))
            flat=jnp.stack([jnp.asarray(leaf(v,nd),dtype=jnp.float32) for v in vrs],-1).reshape((-1,len(vrs)))
            bfn,backend=K.make_batched_func(root,vrs)
            tcirc+=K.time_jax_function(bfn,flat,warmups=wu,repeats=rp)["median_s"]
            del flat,bfn
        tc.append(tcirc)
    a=np.array(tp); b=np.array(tc)
    rows.append([dim1,T,int(real),a.mean()*1e3,a.std(ddof=1)*1e3,b.mean()*1e3,b.std(ddof=1)*1e3])
    print(f"{T:7d} {'real' if real else 'tiled':6s} {a.mean()*1e3:11.3f} ± {a.std(ddof=1)*1e3:7.3f}      {b.mean()*1e3:11.4f} ± {b.std(ddof=1)*1e3:7.4f}")
    jax.clear_caches(); gc.collect()
json.dump(rows, open("/home/periklis/frameworks/parallel-ec/data/klay_export/caviar_real_scaling.json","w"))
print("backend:", backend)
