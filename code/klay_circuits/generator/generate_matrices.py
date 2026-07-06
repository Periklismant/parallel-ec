import re, os, json, numpy as np
from scipy import sparse as sp
import tracer as T, compiler as C, user_verify as U

def load_decls(path):
    src=open(path+"/declarations.py").read()
    src="\n".join(l for l in src.splitlines() if not re.match(r"\s*(from|import)\s",l))
    ns=dict(InputEvent=object,SimpleFluent=object); exec(compile(src,"d","exec"),ns); return ns["declarations"]
def aspolys(x): return x if isinstance(x,tuple) else (x,)
ROOT="/home/claude/klay_export/circuits"
manifest=json.load(open(f"{ROOT}/manifest.json"))

def do(name, base):
    decls=load_decls(base); defs=base+"/definitions.py"
    sym=T.trace(defs,decls); outdir=f"{ROOT}/{name}"
    print(f"---- {name}: matrix_B / matrix_C (open_tensor=termAtQt=0) ----")
    for k,d in sym["definitions"].items():
        fl="_".join(k); ndim=decls.get(k,{}).get("Ndim",1); hold=d.get("holdsAt")
        if hold is None: continue
        # symbolic: open_tensor and termAtQt -> 0
        mB,mC = hold(T.Poly(), T.Poly())
        for role,poly in (("matrix_B",mB),("matrix_C",mC)):
            V,sat,boolean = C.truth_table(poly)
            if not boolean:
                print(f"  {fl:30s} {role:9s} vars={len(V):2d}  NON-BOOLEAN (skipped)"); continue
            node=C.compile_function(V,sat); text=C.serialize(node)
            # numeric check vs holdsAt(0,0)
            worst=0.0
            for t in range(8):
                env={}; rng=np.random.default_rng(3000+t)
                num=T.make_numeric_ns(defs,decls,2,env,rng)
                z=sp.csr_matrix((2**ndim,1))
                mats=num[hold.__name__](z,z)
                M=(lambda m:(m.toarray() if sp.issparse(m) else np.asarray(m)).reshape(-1))(mats[0 if role=="matrix_B" else 1])
                for r in range(M.shape[0]):
                    i,j=divmod(r,2) if ndim==2 else (r,r)
                    a={v:T.grounding_value(v,r,i,j,env,2) for v in V}
                    worst=max(worst,abs(C.eval_ast(node,a)-M[r]))
            issues=U.verify_ddnnf(U.parse_expression(text))
            open(f"{outdir}/{fl}__{role}.txt","w").write(text+"\n")
            print(f"  {fl:30s} {role:9s} vars={len(V):2d}  OK size={C.size(node):2d} verify={worst:.0e} ddnnf={'PASS' if not issues else 'FAIL'}")
            manifest.append({"dataset":name,"fluent":fl,"role":role,"file":f"{name}/{fl}__{role}.txt",
                             "n_vars":len(V),"size":C.size(node),"max_abs_err_vs_tensor":worst,
                             "ddnnf_valid":(not issues),"variables":sorted(V)})

do("caviar","/home/claude/Tensor-pEC-code/examples/caviar/Tensor_pEC_files")
do("maritime","/home/claude/Tensor-pEC-code/examples/maritime/Tensor_pEC_files")
json.dump(manifest, open(f"{ROOT}/manifest.json","w"), indent=2)
print(f"\nTOTAL files now: {len(manifest)}  all_valid={all(m['ddnnf_valid'] for m in manifest)}  "
      f"max_err={max(m['max_abs_err_vs_tensor'] for m in manifest):.0e}")
