"""Compile an exact multilinear Poly (Boolean over the free cube) into a compact,
valid d-DNNF (decomposable AND, deterministic OR) in the user's text format."""
from itertools import product

def truth_table(poly):
    V = sorted(poly.vars())
    sat, boolean = set(), True
    if len(V) > 22:
        return V, None, None
    for bits in product([0, 1], repeat=len(V)):
        val = poly.eval(dict(zip(V, bits)))
        rv = round(val)
        if abs(val - rv) > 1e-6 or rv not in (0, 1):
            boolean = False
        if rv == 1:
            sat.add(bits)
    return V, sat, boolean

def mk_and(ch):
    flat = []
    for c in ch:
        if c is True: continue
        if c is False: return False
        if isinstance(c, tuple) and c[0] == 'and': flat.extend(c[1])
        else: flat.append(c)
    if not flat: return True
    if len(flat) == 1: return flat[0]
    return ('and', tuple(flat))

def mk_or(ch):
    flat = []
    for c in ch:
        if c is False: continue
        if c is True: return True
        if isinstance(c, tuple) and c[0] == 'or': flat.extend(c[1])
        else: flat.append(c)
    if not flat: return False
    if len(flat) == 1: return flat[0]
    return ('or', tuple(flat))

def compile_function(V, sat):
    memo = {}
    def rec(vt, s):
        n = len(vt)
        if len(s) == 0: return False
        if len(s) == (1 << n): return True
        key = (vt, frozenset(s))
        if key in memo: return memo[key]
        # factor out variables that are constant across all satisfying rows
        const_lits, nonconst = [], []
        for bi in range(n):
            col = {a[bi] for a in s}
            if col == {1}: const_lits.append(('lit', vt[bi], 1))
            elif col == {0}: const_lits.append(('lit', vt[bi], -1))
            else: nonconst.append(bi)
        if const_lits:
            if not nonconst:
                node = mk_and(const_lits)
            else:
                nv = tuple(vt[bi] for bi in nonconst)
                ns = {tuple(a[bi] for bi in nonconst) for a in s}
                node = mk_and(const_lits + [rec(nv, ns)])
            memo[key] = node; return node
        # decompose into independent components (Cartesian-product factorisation)
        comp = decompose(vt, s)
        if len(comp) > 1:
            node = mk_and([rec(cv, cs) for cv, cs in comp]); memo[key] = node; return node
        # Shannon split on the first variable
        v = vt[0]; rest = vt[1:]
        s1 = {a[1:] for a in s if a[0] == 1}
        s0 = {a[1:] for a in s if a[0] == 0}
        node = mk_or([mk_and([('lit', v, 1), rec(rest, s1)]),
                      mk_and([('lit', v, -1), rec(rest, s0)])])
        memo[key] = node; return node
    return rec(tuple(V), set(sat))

def decompose(vt, s):
    """Partition vars so that s is the Cartesian product of its projections."""
    n = len(vt)
    if n <= 1: return [(vt, s)]
    # union-find by pairwise dependence
    parent = list(range(n))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b): parent[find(a)] = find(b)
    s = list(s)
    for i in range(n):
        for j in range(i + 1, n):
            pi = {a[i] for a in s}; pj = {a[j] for a in s}
            proj_ij = {(a[i], a[j]) for a in s}
            if proj_ij != {(x, y) for x in pi for y in pj}:
                union(i, j)
    groups = {}
    for i in range(n): groups.setdefault(find(i), []).append(i)
    if len(groups) == 1: return [(vt, set(s))]
    out = []
    prod_size = 1
    for g in groups.values():
        gv = tuple(vt[i] for i in g)
        gs = {tuple(a[i] for i in g) for a in s}
        out.append((gv, gs))
        prod_size *= len(gs)
    # Pairwise independence does NOT imply joint independence. Only accept the
    # split if sat is EXACTLY the Cartesian product of the block projections
    # (since sat is always a subset of that product, equal sizes => equality).
    if prod_size != len(s):
        return [(vt, set(s))]
    return out

def serialize(node):
    if node is True: return "1"
    if node is False: return "0"
    if node[0] == 'lit':
        return node[1] if node[2] == 1 else "n_" + node[1]
    sep = " * " if node[0] == 'and' else " + "
    return "(" + sep.join(serialize(c) for c in node[1]) + ")"

def eval_ast(node, a):
    if node is True: return 1.0
    if node is False: return 0.0
    if node[0] == 'lit':
        v = a[node[1]]; return v if node[2] == 1 else 1.0 - v
    if node[0] == 'and':
        r = 1.0
        for c in node[1]: r *= eval_ast(c, a)
        return r
    r = 0.0
    for c in node[1]: r += eval_ast(c, a)
    return r

def size(node):
    if node is True or node is False: return 0
    if node[0] == 'lit': return 1
    return 1 + sum(size(c) for c in node[1])
