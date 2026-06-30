# Extracted verbatim from the user's eval_klay_circuit_jax.py (pure-python parts)
import re
from dataclasses import dataclass
from typing import FrozenSet

@dataclass(frozen=True)
class Var: name: str
@dataclass(frozen=True)
class Add: children: tuple
@dataclass(frozen=True)
class Mul: children: tuple

TOKEN_RE = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*|[()+*])")
def tokenize(text):
    tokens=[]; pos=0
    while pos < len(text):
        m=TOKEN_RE.match(text,pos)
        if not m:
            if text[pos:].strip()=="": break
            raise SyntaxError(f"bad char {text[pos]!r}")
        tokens.append(m.group(1)); pos=m.end()
    return tokens
class Parser:
    def __init__(s,t): s.tokens=t; s.i=0
    def peek(s): return s.tokens[s.i] if s.i<len(s.tokens) else None
    def eat(s,e=None):
        tok=s.peek()
        if tok is None: raise SyntaxError("eof")
        if e is not None and tok!=e: raise SyntaxError(f"want {e} got {tok}")
        s.i+=1; return tok
    def parse(s):
        n=s.parse_sum()
        if s.peek() is not None: raise SyntaxError("extra")
        return n
    def parse_sum(s):
        ch=[s.parse_product()]
        while s.peek()=="+": s.eat("+"); ch.append(s.parse_product())
        return ch[0] if len(ch)==1 else Add(tuple(ch))
    def parse_product(s):
        ch=[s.parse_factor()]
        while s.peek()=="*": s.eat("*"); ch.append(s.parse_factor())
        return ch[0] if len(ch)==1 else Mul(tuple(ch))
    def parse_factor(s):
        tok=s.peek()
        if tok=="(":
            s.eat("("); n=s.parse_sum(); s.eat(")"); return n
        if tok is None or tok in {")","+","*"}: raise SyntaxError(f"want var got {tok}")
        return Var(s.eat())
def parse_expression(t): return Parser(tokenize(t)).parse()
def is_negative_name(n): return n.startswith("n_") and len(n)>2
def base_var(n): return n[2:] if is_negative_name(n) else n
def sign(n): return -1 if is_negative_name(n) else 1
def scope(node):
    if isinstance(node,Var): return {base_var(node.name)}
    out=set()
    for c in node.children: out|=scope(c)
    return out
def inconsistent(t1,t2):
    vals=dict(t1)
    for v,s in t2:
        if v in vals and vals[v]!=s: return True
    return False
def dnf_terms(node):
    if isinstance(node,Var): return {frozenset({(base_var(node.name),sign(node.name))})}
    if isinstance(node,Add):
        out=set()
        for c in node.children: out|=dnf_terms(c)
        return out
    if isinstance(node,Mul):
        terms={frozenset()}
        for c in node.children:
            nxt=set()
            for t1 in terms:
                for t2 in dnf_terms(c):
                    if not inconsistent(t1,t2): nxt.add(frozenset(set(t1)|set(t2)))
            terms=nxt
        return terms
    raise TypeError
def verify_ddnnf(node):
    issues=[]
    def walk(n,path):
        if isinstance(n,Var): return
        if isinstance(n,Mul):
            seen=[]
            for i,c in enumerate(n.children):
                sc=scope(c)
                for j,prev in enumerate(seen):
                    ov=sc&prev
                    if ov: issues.append(f"{path}: non-decomposable; {j},{i} share {sorted(ov)}")
                seen.append(sc)
            for i,c in enumerate(n.children): walk(c,f"{path}.*{i}")
        elif isinstance(n,Add):
            ct=[dnf_terms(c) for c in n.children]
            for i in range(len(n.children)):
                for j in range(i+1,len(n.children)):
                    done=False
                    for t1 in ct[i]:
                        for t2 in ct[j]:
                            if not inconsistent(t1,t2):
                                issues.append(f"{path}: non-deterministic; {i},{j} compatible {sorted(t1)} {sorted(t2)}"); done=True; break
                        if done: break
            for i,c in enumerate(n.children): walk(c,f"{path}.+{i}")
    walk(node,"root")
    return issues
