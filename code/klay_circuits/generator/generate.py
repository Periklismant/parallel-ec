import re, os, json, shutil, numpy as np
from itertools import product
from scipy import sparse as sp
import tracer as T, compiler as C
import user_verify as U

def load_decls(path):
    src = open(path+"/declarations.py").read()
    src = "\n".join(l for l in src.splitlines() if not re.match(r"\s*(from|import)\s", l))
    ns = dict(InputEvent=object, SimpleFluent=object); exec(compile(src,"d","exec"), ns)
    return ns["declarations"]
def aspolys(x): return x if isinstance(x, tuple) else (x,)

ROOT = "/home/periklis/frameworks/parallel-ec/data/circuits"
if os.path.exists(ROOT): shutil.rmtree(ROOT)
manifest = []

def emit(name, base, jobs):
    """jobs: list of (fluent, ndim, fn_name, [role,...])"""
    decls = load_decls(base); defs = base + "/definitions.py"
    sym = T.trace(defs, decls)
    outdir = f"{ROOT}/{name}"; os.makedirs(outdir, exist_ok=True)
    results = []
    for fl, ndim, fn, roles in jobs:
        polys = aspolys(sym[fn]())
        for idx, (poly, role) in enumerate(zip(polys, roles)):
            V, sat, boolean = C.truth_table(poly)
            if not boolean:
                results.append((fl, role, len(V), "NON-BOOLEAN", None)); continue
            node = C.compile_function(V, sat); text = C.serialize(node)
            # 1) numeric check vs tensor code
            worst = 0.0
            for t in range(10):
                env = {}; rng = np.random.default_rng(5000+t)
                num = T.make_numeric_ns(defs, decls, 2, env, rng)
                M = (lambda m:(m.toarray() if sp.issparse(m) else np.asarray(m)).reshape(-1))(aspolys(num[fn]())[idx])
                for r in range(M.shape[0]):
                    i,j = divmod(r,2) if ndim==2 else (r,r)
                    a = {v: T.grounding_value(v,r,i,j,env,2) for v in V}
                    worst = max(worst, abs(C.eval_ast(node,a)-M[r]))
            # 2) structural d-DNNF validity via the USER's checker
            ast = U.parse_expression(text)
            issues = U.verify_ddnnf(ast)
            scope_ok = (U.scope(ast) == set(V))
            fname = f"{outdir}/{fl}__{role}.txt"
            open(fname,"w").write(text+"\n")
            results.append((fl, role, len(V), f"OK size={C.size(node)} verify={worst:.0e} "
                            f"ddnnf={'PASS' if not issues else issues} scope={'ok' if scope_ok else 'MISMATCH'}", text))
            manifest.append({"dataset":name,"fluent":fl,"role":role,"file":f"{name}/{fl}__{role}.txt",
                             "n_vars":len(V),"size":C.size(node),"max_abs_err_vs_tensor":worst,
                             "ddnnf_valid":(not issues),"variables":sorted(V)})
    return results

CAV = "/home/periklis/frameworks/parallel-ec/data/circuits/tensor-pec_format/caviar"
MAR = "/home/periklis/frameworks/parallel-ec/data/circuits/tensor-pec_format/maritime"

caviar_jobs = [
    ("person",1,"initiatedAtPerson",["init"]),
    ("person",1,"terminatedAtPerson",["term"]),
    ("fighting",2,"initiatedAtFighting",["init"]),
    ("fighting",2,"terminatedAtFighting",["term_t1","term_t2"]),
    ("meeting",2,"initiatedAtMeeting",["init"]),
    ("meeting",2,"terminatedAtMeeting",["term_t1","term_t2"]),
    ("moving",2,"initiatedAtMoving",["init"]),
    ("moving",2,"terminatedAtMoving",["term","_initdup"]),  # [0]=root_a term (non-bool), [1]=root_b dup of init
    ("leaving_object",2,"initiatedAtLeavingObject",["init"]),
    ("leaving_object",2,"terminatedAtLeavingObject",["term"]),
]
print("="*70,"\nCAVIAR\n","="*70)
for fl,role,nv,status,_ in emit("caviar", CAV, caviar_jobs):
    if role=="_initdup": continue
    print(f"  {fl:15s} {role:8s} vars={nv:2d}  {status}")

# maritime via auto-discovery
decls = load_decls(MAR); sym = T.trace(MAR+"/definitions.py", decls)
mar_jobs = []
for k,d in sym["definitions"].items():
    fl="_".join(k); ndim=decls.get(k,{}).get("Ndim",1)
    for kind in ("initiatedAt","terminatedAt"):
        fn=d.get(kind)
        if not fn: continue
        ncomp=len(aspolys(fn()))
        base_role = "init" if kind=="initiatedAt" else "term"
        roles=[base_role] if ncomp==1 else [f"{base_role}_t{i+1}" for i in range(ncomp)]
        mar_jobs.append((fl,ndim,fn.__name__,roles))
print("="*70,"\nMARITIME\n","="*70)
for fl,role,nv,status,_ in emit("maritime", MAR, mar_jobs):
    print(f"  {fl:30s} {role:8s} vars={nv:2d}  {status}")

# remove the redundant moving root_b dup file if created
dup = f"{ROOT}/caviar/moving___initdup.txt"
if os.path.exists(dup): os.remove(dup)
manifest[:] = [m for m in manifest if m["role"]!="_initdup"]

json.dump(manifest, open(f"{ROOT}/manifest.json","w"), indent=2)
print(f"\nTOTAL circuit files: {len(manifest)}   (all ddnnf_valid={all(m['ddnnf_valid'] for m in manifest)}, "
      f"max err={max(m['max_abs_err_vs_tensor'] for m in manifest):.0e})")
