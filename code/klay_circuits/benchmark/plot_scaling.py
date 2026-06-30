import csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("scaling_results.csv")))
def series(ds):
    r = [x for x in rows if x["dataset"] == ds]
    r.sort(key=lambda x: int(x["T"]))
    T = np.array([int(x["T"]) for x in r])
    return (T,
            np.array([float(x["tpec_mean_ms"]) for x in r]), np.array([float(x["tpec_std_ms"]) for x in r]),
            np.array([float(x["circ_mean_ms"]) for x in r]), np.array([float(x["circ_std_ms"]) for x in r]),
            r[0]["backend"])

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
for ax, ds, title in [(axes[0], "caviar", "CAVIAR (smooth)"), (axes[1], "maritime", "maritime (Brest)")]:
    T, tm, ts, cm, cs, backend = series(ds)
    ax.plot(T, tm, "o-", color="#c0392b", lw=2, label="Tensor-pEC (scipy)")
    ax.fill_between(T, np.clip(tm-ts, 1e-3, None), tm+ts, color="#c0392b", alpha=0.15)
    lbl = "KLay (vmap)" if backend == "klay" else "vmap circuit (jax-interp)"
    ax.plot(T, cm, "s-", color="#2471a3", lw=2, label=lbl)
    ax.fill_between(T, np.clip(cm-cs, 1e-3, None), cm+cs, color="#2471a3", alpha=0.15)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("window size  (timesteps T = W / clock)")
    ax.set_title(title); ax.grid(True, which="both", alpha=0.3); ax.legend()
    ax.set_xticks(T); ax.set_xticklabels([f"$2^{{{int(np.log2(t))}}}$" for t in T], rotation=45)
axes[0].set_ylabel("mean matrix_B+matrix_C eval time per FVP (ms)")
sub = "backend: " + series("caviar")[5] + "  (real KLay auto-used where installed)"
fig.suptitle("matrix_B/matrix_C evaluation: Tensor-pEC vs vmap circuits — scaling with window size\n"
             + sub + ";  band = ±1 std across FVPs", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig("/mnt/user-data/outputs/klay_circuits/benchmark/scaling.png", dpi=130)
print("saved scaling.png")
