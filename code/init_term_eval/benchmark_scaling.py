"""KLay scaling benchmark for FVP initiation/termination computation.

Times the evaluation of each fluent's matrix_B / matrix_C d-DNNF circuit
(data/circuits/<dataset>/) with KLay over increasing timeline lengths T, on
leaf tensors built from the real probabilistic event streams
(data/prob_events/<dataset>/). No Tensor-pEC code is required: the reference
Tensor-pEC timings reported in the paper are shipped in
data/klay_export/scaling_results.csv.

Leaf construction. Each circuit variable is a (dim1^ndim, T) tensor:
  * raw event literals (e.g. walking, gap_start, velocity_*) are read from the
    event CSV: row = entity, column = time-point (timestamp // clock), value =
    event probability; a `_1`/`_2` suffix grounds a unary event to the first /
    second argument of a binary fluent via a Kronecker lift;
  * derived-fluent literals (e.g. person_true, withinArea_nearPorts_true) are
    holdsAt tensors, computed here from the fluent's OWN matrix_B / matrix_C
    circuits followed by the probabilistic inertia recurrence
    h[t] = (1 - matrix_C[t-1]) * h[t-1] + matrix_B[t-1]  (eq. (13) of the paper);
  * contextual relations that are not part of the event streams (CAVIAR's
    close_* / orientation_*, which come from the video annotations) default to
    zero-valued leaves, as in the original benchmark. Leaf VALUES do not
    affect the measured evaluation time, which depends only on the circuit
    structure and the tensor shape.

Base leaves are built once on the engine's window-0 configuration
(caviar: dim1=10, clock=40, width 609; maritime: dim1=30, clock=1, width 610)
and tiled along time to reach each benchmark length T, exactly as in the runs
reported in the paper.

Backend. With the `klaycircuits` package installed (import name `klay`), the
circuits are compiled and evaluated by KLay; otherwise a pure-JAX interpreter
of the identical circuits is used and the backend column reads `jax-interp`
(see klay_eval.make_batched_func). Only `klay` numbers are comparable to the
paper's.

Usage (from code/init_term_eval/):
  python benchmark_scaling.py --dataset maritime
  python benchmark_scaling.py --dataset caviar --t-list 2**8 2**10 2**12
"""
from __future__ import annotations

import argparse
import csv as csvmod
import gc
import json
import math
import os
import statistics
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import jax
import jax.numpy as jnp

import user_verify as U
import klay_eval as K

CIRCUITS_PATH = "../../data/circuits"
EVENTS_PATH = "../../data/prob_events"
DEFAULT_OUT = "../../results/scaling_results.csv"

# Window-0 configuration of the engine that produced the paper's numbers. The
# event stream is shipped zipped; `csv` names the archive (a plain .csv of the
# same stem next to it is used instead when present).
DATASETS = {
    "caviar":   dict(csv="caviar/caviar.zip",     dim1=10, clock=40, width=609,
                     id_filter=lambda s: s.startswith("id")),
    "maritime": dict(csv="maritime/maritime.zip", dim1=30, clock=1,  width=610,
                     id_filter=lambda s: True, label="Brest"),
}


# ---------------------------------------------------------------------------
# Base leaf tensors from the real event streams
# ---------------------------------------------------------------------------

def _open_event_lines(path):
    """Yield decoded text lines from an event stream given either as a plain
    .csv or as a .zip holding a single .csv member (a plain .csv of the same
    stem next to the archive takes precedence when it exists)."""
    if path.endswith(".zip"):
        plain = path[:-4] + ".csv"
        if os.path.isfile(plain):
            with open(plain) as f:
                yield from f
            return
        import zipfile
        with zipfile.ZipFile(path) as z:
            members = [n for n in z.namelist() if n.endswith(".csv")]
            if not members:
                raise RuntimeError(f"no .csv member in {path}")
            with z.open(members[0]) as raw:
                for line in raw:
                    yield line.decode("utf-8", "replace")
    else:
        with open(path) as f:
            yield from f


def load_base_events(ds, known_event_names=()):
    """Read the event CSV into {event_name: (dim1, width) float array} over the
    first window: entities = ids seen in the window in order of first
    appearance (capped at dim1), column = (timestamp - t0) // clock.

    known_event_names are event types the circuits reference; each is
    pre-registered with an all-zero matrix, so an event that IS in the stream
    but does not fire within this first window still resolves to a (correct)
    zero leaf rather than falling through to the missing-leaf warning. Leaf
    values do not affect the measured timing."""
    cfg = DATASETS[ds]
    path = os.path.join(EVENTS_PATH, cfg["csv"])
    dim1, clock, width = cfg["dim1"], cfg["clock"], cfg["width"]
    rows = []
    for line in _open_event_lines(path):
        p = line.rstrip("\r\n").split("|")
        if len(p) != 5:
            continue
        ev, t, _, eid, pr = p[0], int(p[1]), p[2], p[3], float(p[4])
        if cfg["id_filter"](eid):
            rows.append((ev, t, eid, pr))
    if not rows:
        raise RuntimeError(f"no events parsed from {path}")
    stream_types = {ev for ev, _, _, _ in rows}
    t0 = min(t for _, t, _, _ in rows)
    ent = {}
    mats = {ev: np.zeros((dim1, width), dtype=np.float64)
            for ev in known_event_names if ev in stream_types}
    for ev, t, eid, pr in rows:
        col = (t - t0) // clock
        if col < 0 or col >= width:
            continue
        if eid not in ent:
            if len(ent) >= dim1:
                continue
            ent[eid] = len(ent)
        m = mats.setdefault(ev, np.zeros((dim1, width), dtype=np.float64))
        r = ent[eid]
        m[r, col] = max(m[r, col], pr)
    fired = sum(1 for v in mats.values() if v.any())
    print(f"[{ds}] base window: {len(ent)} entities (dim1={dim1}), width "
          f"{width}, {len(mats)} event types ({fired} fire in this window)")
    return mats


def load_manifest(ds):
    manifest = json.load(open(os.path.join(CIRCUITS_PATH, "manifest.json")))
    by_fvp = {}
    for m in manifest:
        if m["dataset"] != ds or m["role"] not in ("matrix_B", "matrix_C"):
            continue
        by_fvp.setdefault(m["fluent"], {})[m["role"]] = m
    return {f: d for f, d in by_fvp.items() if "matrix_B" in d and "matrix_C" in d}


def circuit_root(ds, entry):
    fname = entry["file"].split("/")[-1]
    text = open(os.path.join(CIRCUITS_PATH, ds, fname)).read().strip()
    return U.parse_expression(text)


def eval_circuit_np(root, leaves):
    """Evaluate a d-DNNF circuit in the real semiring with numpy leaves
    ({var_name: array}); `n_x` is 1 - x. Used only to derive the base-window
    holdsAt tensors of lower-level fluents (not part of the timed region)."""
    def ev(n):
        if isinstance(n, U.Var):
            base = U.base_var(n.name)
            v = leaves[base]
            return (1.0 - v) if U.is_negative_name(n.name) else v
        vals = [ev(c) for c in n.children]
        out = vals[0]
        for v in vals[1:]:
            out = out * v if isinstance(n, U.Mul) else out + v
        return out
    return ev(root)


def holds_from_BC(B, C):
    """Probabilistic inertia recurrence (eq. (13)): h[t] = (1 - C[t-1]) h[t-1]
    + B[t-1], h[0] = 0, applied column-wise."""
    h = np.zeros_like(B)
    for t in range(1, B.shape[1]):
        h[:, t] = (1.0 - C[:, t - 1]) * h[:, t - 1] + B[:, t - 1]
    return np.clip(h, 0.0, 1.0)


class LeafResolver:
    """Resolve circuit variable names to (dim1^ndim, width) base tensors.

    Resolution order for a base name: raw event from the CSV; holdsAt of a
    fluent that has its own matrix_B/matrix_C circuits (computed recursively);
    otherwise a zero tensor (contextual relations absent from the streams)."""

    def __init__(self, ds, events, by_fvp):
        self.ds, self.events, self.by_fvp = ds, events, by_fvp
        self.dim1 = DATASETS[ds]["dim1"]
        self.width = DATASETS[ds]["width"]
        self.ones = np.ones((self.dim1, 1))
        self._holds = {}
        self._warned = set()

    def base_dense(self, name, ndim):
        if name in self.events:
            return self.events[name]
        holds = self.holds_at(name)
        if holds is not None:
            return holds
        if name not in self._warned:
            print(f"[{self.ds}] leaf '{name}' is not an event stream nor a "
                  f"fluent with circuits; using a zero-valued leaf "
                  f"(does not affect timing)")
            self._warned.add(name)
        return np.zeros((self.dim1 ** ndim, self.width))

    def holds_at(self, name):
        """holdsAt tensor of a lower-level fluent via its own circuits, or
        None if `name` has no circuits. Fluents named `<f>_<v>` in the
        manifest may appear as leaves under the joined name (e.g. the leaf
        person_true for manifest fluent person_true)."""
        if name in self._holds:
            return self._holds[name]
        if name not in self.by_fvp:
            return None
        ndim = fluent_ndim(self.by_fvp[name])
        leaves = {}
        for role in ("matrix_B", "matrix_C"):
            root = circuit_root(self.ds, self.by_fvp[name][role])
            for v in sorted(U.scope(root)):
                leaves[v] = self.leaf_tensor(v, ndim)
            leaves[role] = eval_circuit_np(root, leaves)
        h = holds_from_BC(leaves["matrix_B"], leaves["matrix_C"])
        self._holds[name] = h
        return h

    def leaf_tensor(self, v, ndim):
        if v.endswith("_1"):
            return np.kron(self.base_dense(v[:-2], 1), self.ones)
        if v.endswith("_2"):
            return np.kron(self.ones, self.base_dense(v[:-2], 1))
        return self.base_dense(v, ndim)


def fluent_ndim(roles):
    """A fluent is binary iff any of its circuit variables is grounded to an
    argument position (`_1`/`_2` suffix); per-pair relations only co-occur
    with such variables."""
    for entry in roles.values():
        if any(v.endswith(("_1", "_2")) for v in entry["variables"]):
            return 2
    return 1


def tile_to(M, T):
    reps = math.ceil(T / M.shape[1])
    return np.tile(M, (1, reps))[:, :T]


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def reps_for(M):
    return 20 if M < 100_000 else 12 if M < 500_000 else 8 if M < 2_000_000 else 5


def parse_int_expr(s):
    for sep in ("**", "^"):
        if sep in s:
            base, exp = s.split(sep, 1)
            return int(base) ** int(exp)
    return int(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS),
                    help="Which real event stream / circuit set to benchmark.")
    ap.add_argument("--t-list", nargs="+", type=parse_int_expr,
                    default=[2 ** k for k in range(8, 18)], metavar="T",
                    help="Timeline lengths (accepts 2**k notation). "
                         "Default: 256 ... 131072.")
    ap.add_argument("--warmups", type=int, default=2,
                    help="Warm-up evaluations per circuit. Default: 2.")
    ap.add_argument("--output", default=DEFAULT_OUT,
                    help=f"Result CSV (appended). Default: {DEFAULT_OUT}. The "
                         f"paper's reference numbers in data/klay_export/ are "
                         f"never overwritten.")
    ap.add_argument("--header", action="store_true",
                    help="Write the CSV header (i.e. start a fresh file).")
    args = ap.parse_args()

    print("JAX version:", jax.__version__)
    print("JAX default backend:", jax.default_backend())
    print("JAX devices:", jax.devices())

    ds = args.dataset
    label = DATASETS[ds].get("label", ds)
    dim1 = DATASETS[ds]["dim1"]

    by_fvp = load_manifest(ds)
    fvps = sorted(by_fvp)

    # Every base name referenced by any circuit variable (suffix stripped), so
    # load_base_events can pre-register stream events that do not fire in the
    # first window.
    referenced = set()
    for roles in by_fvp.values():
        for entry in roles.values():
            for v in entry["variables"]:
                referenced.add(v[:-2] if v.endswith(("_1", "_2")) else v)

    events = load_base_events(ds, referenced)
    resolver = LeafResolver(ds, events, by_fvp)

    rows_out = []
    backend = None
    for T in args.t_list:
        t_circ_list = []
        for fluent in fvps:
            ndim = fluent_ndim(by_fvp[fluent])
            M = (dim1 ** ndim) * T
            wu, rp = args.warmups, reps_for(M)
            t_circ = 0.0
            for role in ("matrix_B", "matrix_C"):
                root = circuit_root(ds, by_fvp[fluent][role])
                variables = sorted(U.scope(root))
                leaves = [jnp.asarray(tile_to(resolver.leaf_tensor(v, ndim), T),
                                      dtype=jnp.float32) for v in variables]
                flat = jnp.stack(leaves, axis=-1).reshape((-1, len(variables)))
                del leaves
                bfn, backend = K.make_batched_func(root, variables)
                t_circ += K.time_jax_function(bfn, flat,
                                              warmups=wu, repeats=rp)["median_s"]
                del flat, bfn
            t_circ_list.append(t_circ)
        b = np.array(t_circ_list)
        rows_out.append([ds, label, dim1, T, len(fvps),
                         b.mean() * 1e3, b.std(ddof=1) * 1e3, backend])
        print(f"{ds:9s} T={T:7d} (dim1={dim1})  "
              f"{backend} {b.mean()*1e3:8.3f}±{b.std(ddof=1)*1e3:6.3f} ms per FVP")
        jax.clear_caches()
        gc.collect()

    hdr = ["dataset", "csv", "dim1", "T", "n_fvps",
           "circ_mean_ms", "circ_std_ms", "backend"]
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    mode = "w" if args.header else "a"
    with open(args.output, mode, newline="") as f:
        w = csvmod.writer(f)
        if args.header:
            w.writerow(hdr)
        w.writerows(rows_out)
    print(f"[wrote {len(rows_out)} rows for {ds} -> {args.output}]")


if __name__ == "__main__":
    main()
