#!/usr/bin/env python3
"""Average the sparsity of every tensor (.npy / .npz) in a folder.

Usage:
    python tensor_sparsity.py <folder> [--csv out.csv]

Sparsity = fraction of zero entries = 1 - nnz/size.
Reports both the mean over tensors and the pooled value over all cells.
Handles scipy.sparse matrices and dense numpy arrays.
"""
import argparse, glob, os
import numpy as np
import scipy.sparse as sp


def load(path):
    """Load a tensor saved as scipy.sparse (.npz) or numpy (.npy, dense or pickled sparse)."""
    try:
        return sp.load_npz(path)
    except Exception:
        arr = np.load(path, allow_pickle=True)
        return arr.item() if arr.dtype == object else arr


def nnz(m):
    return int(m.nnz) if sp.issparse(m) else int(np.count_nonzero(m))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="directory containing .npy/.npz tensors")
    ap.add_argument("--csv", help="optional path to write per-file results")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.folder, "*.npy")) +
                   glob.glob(os.path.join(args.folder, "*.npz")))
    if not files:
        print(f"no .npy/.npz tensors found in {args.folder}")
        return

    rows, sparsities = [], []
    total_nnz = total_cells = 0
    print(f"{'file':<52s} {'shape':>16s} {'nnz':>10s} {'density':>9s} {'sparsity':>9s}")
    for f in files:
        m = load(f)
        z = nnz(m)
        n = int(np.prod(m.shape))
        density = z / n if n else 0.0
        sparsity = 1.0 - density
        sparsities.append(sparsity)
        total_nnz += z
        total_cells += n
        rows.append((os.path.basename(f), m.shape, z, density, sparsity))
        print(f"{os.path.basename(f):<52s} {str(m.shape):>16s} {z:>10d} {density:>9.4f} {sparsity:>9.4f}")

    mean_sparsity = float(np.mean(sparsities))
    pooled_sparsity = 1.0 - total_nnz / total_cells if total_cells else 0.0
    print("-" * 100)
    print(f"{len(files)} tensors")
    print(f"  mean sparsity over tensors : {mean_sparsity:.4f}  (mean density {1 - mean_sparsity:.4f})")
    print(f"  pooled sparsity (all cells): {pooled_sparsity:.4f}  "
          f"(total nnz {total_nnz:,} / {total_cells:,} cells)")

    if args.csv:
        import csv
        with open(args.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "shape", "nnz", "density", "sparsity"])
            for name, shape, z, d, s in rows:
                w.writerow([name, "x".join(map(str, shape)), z, f"{d:.6f}", f"{s:.6f}"])
        print(f"  wrote per-file results to {args.csv}")


if __name__ == "__main__":
    main()

