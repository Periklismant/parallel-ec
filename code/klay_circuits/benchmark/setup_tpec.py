"""Stand up ONE real Tensor-pEC window (same data/config as run-exps.py) and
return the fully-materialised engine state."""
import os, sys, csv, warnings
warnings.filterwarnings("ignore")

def setup_window(example='c', dataset='smooth', window_index=0, window_size=None):
    TP = "/home/periklis/frameworks/parallel-ec/code/Tensor-pEC"
    examples = {'c': 'caviar', 'm': 'maritime'}
    EX = f"/home/periklis/frameworks/parallel-ec/data/prob_events/{examples[example]}"
    TENSOR_PEC_FILES_PATH = f"/home/periklis/frameworks/parallel-ec/code/Tensor-pEC_examples/{examples[example]}"
    os.chdir(TP)
    for p in (TP, EX, TENSOR_PEC_FILES_PATH):
        if p not in sys.path: sys.path.insert(0, p)
    import importlib
    import src
    from data_loader.data_loading import readAppDynamicData
    import Tensor_pEC_files as app

    fos='csr'; linear=True; dynamic_grounding=True
    times = {'c': [0, 24360], 'm': [1443650400, 610]}
    clock = 40 if example=='c' else 1
    start0, W = times[example]
    if window_size is not None: W = window_size
    step = W
    cand=[f"{EX}/{dataset}/{dataset}.csv", f"{EX}/{dataset}.csv"]
    print(cand)
    inputFile = next(c for c in cand if os.path.exists(c))

    er = src.ER(W, step, clock, dynamic_grounding, fos)
    cachingOrder, definitions, tensors_dim = app.readDefinitions()
    data = open(inputFile); csv_f = csv.reader(data, delimiter='|'); previous_row=None

    initTime = start0 + window_index*step; qt = initTime + step
    # fast-forward CSV reader to the requested window if window_index>0
    for _ in range(window_index):
        previous_row = readAppDynamicData(csv_f, initTime-step, initTime, app.declarations, previous_row)
        src.sev.__forget__()
    er.__windowParams__(initTime, qt)
    src.sev.__forget__()
    previous_row = readAppDynamicData(csv_f, initTime, qt, app.declarations, previous_row)
    if dynamic_grounding:
        app.dg(); er.__updateParams__(tensors_dim)
    src.sev.__finalize__()
    er.__run__(cachingOrder, app.declarations, definitions, linear)
    print(er)
    data.close()
    return src, app, definitions, er

if __name__ == "__main__":
    src, app, definitions, er = setup_window('c','smooth',0)
    print("dim1 (entities) =", src.ER.dim1, " dim2 (timesteps T) =", src.ER.dim2)
    print("\nInputEvent matrices (event: shape, nnz):")
    for ev, inst in list(src.sev.instances.items())[:50]:
        m = inst.matrix
        print(f"  {str(ev):40s} shape={m.shape}  nnz={m.nnz}")
    print("\nMaterialised fluents (SimpleFluent):")
    for fl, inst in src.simple.instances.items():
        m = inst.matrix
        print(f"  {str(fl):40s} shape={getattr(m,'shape',None)}  nnz={getattr(m,'nnz',0)}")
