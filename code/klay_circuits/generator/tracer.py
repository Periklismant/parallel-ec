"""Trace Tensor-pEC definition functions into multilinear polynomials over named
literals, and verify the trace numerically against the real tensor code."""
import re, itertools, random
from itertools import product

# ---------------- symbolic multilinear polynomial (Boolean vars: x*x=x) -------
class Poly:
    __slots__ = ('terms',)
    def __init__(self, terms=None):
        self.terms = {}
        if terms:
            for k, v in terms.items():
                if abs(v) > 1e-12:
                    self.terms[k] = v
    @staticmethod
    def const(c): return Poly({frozenset(): float(c)}) if abs(c) > 1e-12 else Poly()
    @staticmethod
    def var(name): return Poly({frozenset([name]): 1.0})
    def __add__(self, o):
        o = _poly(o); r = dict(self.terms)
        for k, v in o.terms.items(): r[k] = r.get(k, 0.0) + v
        return Poly(r)
    __radd__ = __add__
    def __sub__(self, o):
        o = _poly(o); r = dict(self.terms)
        for k, v in o.terms.items(): r[k] = r.get(k, 0.0) - v
        return Poly(r)
    def __rsub__(self, o): return _poly(o).__sub__(self)
    def __mul__(self, o):
        o = _poly(o); r = {}
        for k1, v1 in self.terms.items():
            for k2, v2 in o.terms.items():
                k = k1 | k2
                r[k] = r.get(k, 0.0) + v1 * v2
        return Poly(r)
    __rmul__ = __mul__
    def multiply(self, o): return self.__mul__(o)      # scipy elementwise
    def __neg__(self): return Poly({k: -v for k, v in self.terms.items()})
    def vars(self):
        s = set()
        for k in self.terms: s |= set(k)
        return s
    def toarray(self): return self
    def eval(self, a):
        tot = 0.0
        for k, v in self.terms.items():
            p = v
            for n in k: p *= a[n]
            tot += p
        return tot

class _Ones:  # marker for np.ones(...) used only inside sp.kron
    pass
def _poly(o):
    if isinstance(o, Poly): return o
    if isinstance(o, _Ones): return Poly.const(1.0)
    return Poly.const(float(o))

def _tag(p, suf):
    p = _poly(p); r = {}
    for k, v in p.terms.items():
        nk = frozenset(n + suf for n in k)
        r[nk] = r.get(nk, 0.0) + v
    return Poly(r)

# ---------------- mocks for symbolic tracing ----------------------------------
def name_of(key):  # ('close_fightDist','true') -> 'close_fightDist_true'
    return "_".join(key)

class _SymSparse:
    @staticmethod
    def kron(a, b, format=None):
        if isinstance(b, _Ones): return _tag(a, "_1")
        if isinstance(a, _Ones): return _tag(b, "_2")
        raise ValueError("kron of two non-ones")
    @staticmethod
    def csr_matrix(x): return _poly(x)
class _SymNp:
    @staticmethod
    def ones(shape): return _Ones()
class _SymInputEvent:
    @staticmethod
    def __getTimeMatrix__(key, dim=1): return Poly.var(name_of(key))
class _SymSimpleFluent:
    dim1 = 2
    @staticmethod
    def __getHoldsAtMatrix__(key, dim=1): return Poly.var(name_of(key))

def load_defs(path, ns_extra):
    src = open(path).read()
    src = "\n".join(l for l in src.splitlines()
                    if not re.match(r"\s*(from|import)\s", l))
    ns = dict(ns_extra)
    ns['process_time'] = lambda: 0.0
    exec(compile(src, path, 'exec'), ns)
    return ns

def trace(defs_path, decls):
    ns = load_defs(defs_path, dict(InputEvent=_SymInputEvent, SimpleFluent=_SymSimpleFluent,
                                   sp=_SymSparse, np=_SymNp, declarations=decls))
    return ns

# ---------------- numeric mocks (real scipy) for verification -----------------
import numpy as _np
from scipy import sparse as _sp

def make_numeric_ns(defs_path, decls, dim1, env, rng):
    def getTime(key, dim=1):
        nm = name_of(key); nd = decls.get(key, {}).get('Ndim', dim)
        if nm not in env:
            env[nm] = (nd, rng.random((dim1 ** nd, 1)))
        return _sp.csr_matrix(env[nm][1])
    def getHolds(key, dim=1):
        nm = name_of(key)
        if nm not in env:
            env[nm] = (dim, rng.random((dim1 ** dim, 1)))
        return _sp.csr_matrix(env[nm][1])
    IE = type('IE', (), {'__getTimeMatrix__': staticmethod(getTime)})
    SF = type('SF', (), {'dim1': dim1, '__getHoldsAtMatrix__': staticmethod(getHolds)})
    return load_defs(defs_path, dict(InputEvent=IE, SimpleFluent=SF,
                                     sp=_sp, np=_np, declarations=decls))

def grounding_value(varname, r, i, j, env, dim1):
    """value of a circuit variable at grounding row r=(i,j)."""
    if varname.endswith("_1"):
        base = varname[:-2]; idx = i
    elif varname.endswith("_2"):
        base = varname[:-2]; idx = j
    else:
        base = varname; idx = r
    return env[base][1][idx, 0]

def verify_poly(poly, numeric_matrix, env, dim1, fluent_ndim):
    """Compare poly.eval per grounding to the tensor-code result matrix."""
    M = numeric_matrix.toarray() if _sp.issparse(numeric_matrix) else _np.asarray(numeric_matrix)
    M = M.reshape(-1)
    maxerr = 0.0
    C = dim1
    for r in range(M.shape[0]):
        if fluent_ndim == 2:
            i, j = divmod(r, C)
        else:
            i = j = r
        assign = {v: grounding_value(v, r, i, j, env, dim1) for v in poly.vars()}
        maxerr = max(maxerr, abs(poly.eval(assign) - M[r]))
    return maxerr
