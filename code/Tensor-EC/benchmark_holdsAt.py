"""
Benchmark the holdsAt-tensor computation on *provided* initiation and
termination tensors.

This script does no data generation. You hand it an initiations tensor and a
terminations tensor; it computes the holdsAt(f(...)=v, T) tensor via
SimpleFluent.__holdsAtMatrix__ and times only that computation (the load of the
two input tensors is excluded, and so is everything else).

Input tensors are scipy sparse matrices of shape

        (dim1 ** ndim, dim2)  ==  (|entities| ** ndim, |time slices|)

i.e. the X(,Y,...) entity arguments flattened onto one axis and time on the
other. For f(X, Y) = v use --ndim 2 (the default). dim1 and dim2 are inferred
from the tensor shape, so you do not pass them.

Accepted file formats (auto-detected by extension):
    .npz   scipy sparse, saved with scipy.sparse.save_npz   (recommended)
    .npy   dense numpy array, saved with numpy.save          (converted to sparse)
    .mtx   Matrix Market sparse                              (scipy.io.mmread)

Run from inside the Tensor-EC directory.

Single tensor pair (benchmark one computation, repeated for a stable estimate):
    python benchmark_holdsAt.py -i init.npz -t term.npz
    python benchmark_holdsAt.py -i init.npz -t term.npz --repeats 50 --out holdsAt.npz
    python benchmark_holdsAt.py -i init.npz -t term.npz --ndim 1
    python benchmark_holdsAt.py -i init.npz -t term.npz --linear

Several tensor pairs (treat each pair as one window -> per-window time + mean/std):
    python benchmark_holdsAt.py -i w0_init.npz w1_init.npz w2_init.npz \\
                                -t w0_term.npz w1_term.npz w2_term.npz
"""

import argparse
import os
import statistics

import numpy as np
from scipy import sparse as sp

import src
from src.eventRecognition import EventRecognition
from src.processSimpleFluents import SimpleFluent

FLUENT = ('moving', 'true')          # arbitrary stand-in for f(...)=v; only the shape matters
_PREPARED = (None, None, None)       # (dim1, dim2, clock) currently configured


def load_tensor(path):
	"""Load a tensor from .npz (scipy sparse), .npy (dense) or .mtx, as CSR."""
	ext = os.path.splitext(path)[1].lower()
	if ext == '.npz':
		m = sp.load_npz(path)
	elif ext == '.npy':
		m = sp.csr_matrix(np.load(path))
	elif ext == '.mtx':
		from scipy.io import mmread
		m = sp.csr_matrix(mmread(path))
	else:
		# best effort: try sparse, then dense
		try:
			m = sp.load_npz(path)
		except Exception:
			m = sp.csr_matrix(np.load(path))
	m = m.tocsr()
	m.sort_indices()    # the inertia walk assumes ascending column (time) order per row
	return m


def infer_dims(shape, ndim):
	"""Recover (dim1, dim2) from a (dim1**ndim, dim2) tensor shape."""
	n_rows, dim2 = shape
	if ndim == 1:
		dim1 = n_rows
	else:
		dim1 = round(n_rows ** (1.0 / ndim))
		if dim1 ** ndim != n_rows:
			raise ValueError(
				'tensor has %d rows, which is not a perfect %d-th power; '
				'cannot infer dim1 for ndim=%d (check --ndim)'
				% (n_rows, ndim, ndim))
	return dim1, dim2


def prepare(dim1, dim2, clock, linear):
	"""Configure exactly the class state __holdsAtMatrix__ reads, derived purely
	from the tensor dimensions. None of this is timed.

	We set the attributes directly rather than going through __updateParams__,
	because that method eagerly builds dense (dim1**ndim, dim2) helper arrays
	(termAtQt, empty) that __holdsAtMatrix__ never touches and that would blow up
	memory for large flattened dimensions.
	"""
	if dim2 < 2:
		raise ValueError('tensors must have >= 2 time columns (dim2)')

	EventRecognition.clock = clock
	EventRecognition.shape = dim2
	EventRecognition.dim2 = dim2
	EventRecognition.dim1 = dim1
	EventRecognition.n_entities = dim1
	EventRecognition.initTime = 0
	EventRecognition.qt = (dim2 - 2) * clock          # only affects interval-cap bookkeeping

	# Entity index <-> name maps for indices 0..dim1-1 (needed by the interval
	# bookkeeping inside the inertia path).
	EventRecognition.map_entities = {(f'e{i}',): i for i in range(dim1)}
	EventRecognition.inv_map_entities = {i: (f'e{i}',) for i in range(dim1)}

	if linear:
		# The linear path multiplies by an upper-triangular shift operator.
		EventRecognition.upper = sp.csr_matrix(np.triu(np.ones((dim2, dim2)), k=1))
		EventRecognition.U = sp.diags([1.0], 1, (dim2, dim2))


def ensure_prepared(dim1, dim2, clock, linear):
	global _PREPARED
	key = (dim1, dim2, clock, linear)
	if _PREPARED != key:
		prepare(dim1, dim2, clock, linear)
		_PREPARED = key


def time_one(init, term, ndim, clock, linear):
	"""Compute the holdsAt tensor once and return (tensor, cpu_ms).

	Inputs are copied (outside the timed region) because the linear path mutates
	them in place. The CPU time comes from the in-method instrumentation, so the
	copy and all setup are excluded.
	"""
	dim1, dim2 = infer_dims(init.shape, ndim)
	ensure_prepared(dim1, dim2, clock, linear)

	f = SimpleFluent.__createNewInstance__(FLUENT, ndim)
	f.intervals = {}
	f.open_interval = None

	SimpleFluent.__resetHoldsAtTimer__()
	f.__holdsAtMatrix__(init.copy(), term.copy(), linear)
	cpu_ms = SimpleFluent.__holdsAtTimingSummary__()['total_ms']

	holdsAt = f.matrix
	SimpleFluent.instances.pop(FLUENT, None)
	return holdsAt, cpu_ms


def check_pair(init, term, ndim):
	if init.shape != term.shape:
		raise ValueError('initiations %s and terminations %s must have the same shape'
		                 % (init.shape, term.shape))
	dim1, dim2 = infer_dims(init.shape, ndim)
	return dim1, dim2


def bench_single(init, term, ndim, clock, repeats, linear, out_path):
	dim1, dim2 = check_pair(init, term, ndim)

	# Untimed warm-up (first call pays one-off allocation/caching costs).
	holdsAt, _ = time_one(init, term, ndim, clock, linear)

	per_run = []
	for _ in range(repeats):
		holdsAt, ms = time_one(init, term, ndim, clock, linear)
		per_run.append(ms)

	path = 'linear (tensor-algebra)' if linear else 'inertia (default)'
	print('=' * 66)
	print('holdsAt(f(%s)=v, T) computation  --  %s path'
	      % (','.join(['X', 'Y', 'Z'][:ndim]) if ndim <= 3 else 'X..', path))
	print('-' * 66)
	print('input tensor shape         : %s' % (init.shape,))
	print('inferred dims              : dim1=%d, ndim=%d, dim2=%d' % (dim1, ndim, dim2))
	print('initiation nonzeros given  : %d' % init.nnz)
	print('termination nonzeros given : %d' % term.nnz)
	print('resulting holdsAt nonzeros : %d' % holdsAt.nnz)
	print('repeats                    : %d  (warm-up excluded)' % repeats)
	print('-' * 66)
	print('holdsAt computation time (CPU, process_time):')
	print('    min    : %.4f ms' % min(per_run))
	print('    mean   : %.4f ms' % statistics.fmean(per_run))
	print('    median : %.4f ms' % statistics.median(per_run))
	print('    std    : %.4f ms  (sample, n-1)'
	      % (statistics.stdev(per_run) if len(per_run) > 1 else 0.0))
	print('=' * 66)

	if out_path:
		sp.save_npz(out_path, holdsAt)
		print('holdsAt tensor saved to %s' % out_path)


def bench_windows(pairs, ndim, clock, repeats, linear):
	# Untimed warm-up using the first window.
	time_one(pairs[0][0], pairs[0][1], ndim, clock, linear)

	path = 'linear (tensor-algebra)' if linear else 'inertia (default)'
	print('Per-window holdsAt computation time  --  %s path' % path)
	print('(input tensors provided; CPU time via process_time; '
	      'min over %d run(s) per window)\n' % repeats)

	per_window = []
	for w, (init, term) in enumerate(pairs):
		check_pair(init, term, ndim)
		runs = [time_one(init, term, ndim, clock, linear)[1] for _ in range(repeats)]
		ms = min(runs)
		per_window.append(ms)
		print('  window %3d : %10.4f ms   (shape %s, init_nnz=%d)'
		      % (w, ms, init.shape, init.nnz))

	mean = statistics.fmean(per_window)
	std = statistics.stdev(per_window) if len(per_window) > 1 else 0.0
	print('-' * 66)
	print('windows=%d   mean=%.4f ms   std=%.4f ms (sample, n-1)'
	      % (len(per_window), mean, std))


def main():
	p = argparse.ArgumentParser(description=__doc__,
	                            formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument('-i', '--initiations', nargs='+', required=True,
	               help='path(s) to initiation tensor(s)')
	p.add_argument('-t', '--terminations', nargs='+', required=True,
	               help='path(s) to termination tensor(s)')
	p.add_argument('--ndim', type=int, default=2, help='number of entity arguments (default 2)')
	p.add_argument('--clock', type=int, default=1, help='clock step (default 1)')
	p.add_argument('--repeats', type=int, default=30,
	               help='timed repetitions (single pair) or runs per window (multi)')
	p.add_argument('--linear', action='store_true',
	               help='use the linear-algebra path instead of the inertia path')
	p.add_argument('--out', default=None,
	               help='save the resulting holdsAt tensor (single pair only)')
	args = p.parse_args()

	if len(args.initiations) != len(args.terminations):
		p.error('the number of initiation and termination files must match '
		        '(%d vs %d)' % (len(args.initiations), len(args.terminations)))

	pairs = [(load_tensor(i), load_tensor(t))
	         for i, t in zip(args.initiations, args.terminations)]

	if len(pairs) == 1:
		init, term = pairs[0]
		bench_single(init, term, args.ndim, args.clock, args.repeats, args.linear, args.out)
	else:
		if args.out:
			print('note: --out is ignored when several tensor pairs are given\n')
		bench_windows(pairs, args.ndim, args.clock, args.repeats, args.linear)


if __name__ == '__main__':
	main()
