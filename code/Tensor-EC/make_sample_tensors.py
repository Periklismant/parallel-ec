"""
Optional helper: write a sample (initiations, terminations) tensor pair so you
can try benchmark_holdsAt.py without your own data. This is only for testing the
benchmark harness -- in real experiments you supply your own tensors.

    python make_sample_tensors.py                       # -> sample_init.npz, sample_term.npz
    python make_sample_tensors.py --entities 80 --time 2000 --rows-active 1500 --out-prefix big

Tensors are scipy sparse, shape (entities ** ndim, time), saved with save_npz.
"""

import argparse
import numpy as np
from scipy import sparse as sp


def make(entities, time, ndim, rows_active, intervals, seed):
	rng = np.random.default_rng(seed)
	n_rows = entities ** ndim

	init = sp.dok_matrix((n_rows, time))
	term = sp.dok_matrix((n_rows, time))

	active = rng.choice(n_rows, size=min(rows_active, n_rows), replace=False)
	candidates = np.arange(1, time - 1)
	for e in active:
		e = int(e)
		npts = min(2 * intervals, len(candidates))
		npts -= npts % 2
		if npts < 2:
			continue
		pts = np.sort(rng.choice(candidates, size=npts, replace=False))
		for j in range(0, npts, 2):
			init[e, int(pts[j])] = 1.0
			term[e, int(pts[j + 1])] = 1.0

	return init.tocsr(), term.tocsr()


def main():
	p = argparse.ArgumentParser(description=__doc__,
	                            formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument('--entities', type=int, default=50)
	p.add_argument('--time', type=int, default=1000)
	p.add_argument('--ndim', type=int, default=2)
	p.add_argument('--rows-active', type=int, default=800)
	p.add_argument('--intervals', type=int, default=5)
	p.add_argument('--seed', type=int, default=0)
	p.add_argument('--out-prefix', default='sample')
	args = p.parse_args()

	init, term = make(args.entities, args.time, args.ndim,
	                  args.entities ** args.ndim, args.intervals, args.seed)
	sp.save_npz('%s_init.npz' % args.out_prefix, init)
	sp.save_npz('%s_term.npz' % args.out_prefix, term)
	print('wrote %s_init.npz  (shape %s, nnz %d)' % (args.out_prefix, init.shape, init.nnz))
	print('wrote %s_term.npz  (shape %s, nnz %d)' % (args.out_prefix, term.shape, term.nnz))


if __name__ == '__main__':
	main()
