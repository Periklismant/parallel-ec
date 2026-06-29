# eval_klay_circuit_jax.py
#
# Usage:
#   python eval_klay_circuit_jax.py circuit.txt
#   python eval_klay_circuit_jax.py circuit.txt --seed 123
#   python eval_klay_circuit_jax.py circuit.txt --independent-negatives
#
# Convention:
#   n_x means the negated literal of x.

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from typing import FrozenSet

import time
import statistics
import jax
import jax.numpy as jnp
import numpy as np


def block_until_ready(x):
    return jax.tree_util.tree_map(lambda y: y.block_until_ready(), x)


def time_jax_function(fn, *args, warmups=5, repeats=30):
    """
    Times a JAX/KLay function.

    The first call includes JIT compilation. Later calls measure execution
    after compilation. JAX dispatch is asynchronous, so we must block.
    """
    t0 = time.perf_counter()
    y = fn(*args)
    block_until_ready(y)
    compile_plus_first_call = time.perf_counter() - t0

    for _ in range(warmups):
        y = fn(*args)
        block_until_ready(y)

    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        y = fn(*args)
        block_until_ready(y)
        times.append(time.perf_counter() - t0)

    return {
        "compile_plus_first_call_s": compile_plus_first_call,
        "mean_s": statistics.mean(times),
        "median_s": statistics.median(times),
        "min_s": min(times),
        "max_s": max(times),
        "repeats": repeats,
    }


# ---------- AST ----------

@dataclass(frozen=True)
class Var:
    name: str


@dataclass(frozen=True)
class Add:
    children: tuple[object, ...]


@dataclass(frozen=True)
class Mul:
    children: tuple[object, ...]


TOKEN_RE = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*|[()+*])")


def tokenize(text: str) -> list[str]:
    tokens = []
    pos = 0
    while pos < len(text):
        m = TOKEN_RE.match(text, pos)
        if not m:
            if text[pos:].strip() == "":
                break
            raise SyntaxError(f"Unexpected character at position {pos}: {text[pos]!r}")
        tokens.append(m.group(1))
        pos = m.end()
    return tokens


class Parser:
    def __init__(self, tokens: list[str]):
        self.tokens = tokens
        self.i = 0

    def peek(self) -> str | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def eat(self, expected: str | None = None) -> str:
        tok = self.peek()
        if tok is None:
            raise SyntaxError("Unexpected end of input")
        if expected is not None and tok != expected:
            raise SyntaxError(f"Expected {expected!r}, got {tok!r}")
        self.i += 1
        return tok

    def parse(self) -> object:
        node = self.parse_sum()
        if self.peek() is not None:
            raise SyntaxError(f"Unexpected token {self.peek()!r}")
        return node

    def parse_sum(self) -> object:
        children = [self.parse_product()]
        while self.peek() == "+":
            self.eat("+")
            children.append(self.parse_product())
        return children[0] if len(children) == 1 else Add(tuple(children))

    def parse_product(self) -> object:
        children = [self.parse_factor()]
        while self.peek() == "*":
            self.eat("*")
            children.append(self.parse_factor())
        return children[0] if len(children) == 1 else Mul(tuple(children))

    def parse_factor(self) -> object:
        tok = self.peek()
        if tok == "(":
            self.eat("(")
            node = self.parse_sum()
            self.eat(")")
            return node
        if tok is None or tok in {")", "+", "*"}:
            raise SyntaxError(f"Expected variable or parenthesized expression, got {tok!r}")
        return Var(self.eat())


def parse_expression(text: str) -> object:
    return Parser(tokenize(text)).parse()


# ---------- Literal convention ----------

def is_negative_name(name: str) -> bool:
    return name.startswith("n_") and len(name) > 2


def base_var(name: str) -> str:
    return name[2:] if is_negative_name(name) else name


def sign(name: str) -> int:
    return -1 if is_negative_name(name) else 1


# ---------- d-DNNF verification ----------

def scope(node: object) -> set[str]:
    if isinstance(node, Var):
        return {base_var(node.name)}

    out: set[str] = set()
    for child in node.children:
        out |= scope(child)
    return out


Lit = tuple[str, int]
Term = FrozenSet[Lit]


def inconsistent(t1: Term, t2: Term) -> bool:
    vals = dict(t1)
    for var, sgn in t2:
        if var in vals and vals[var] != sgn:
            return True
    return False


def dnf_terms(node: object) -> set[Term]:
    if isinstance(node, Var):
        return {frozenset({(base_var(node.name), sign(node.name))})}

    if isinstance(node, Add):
        out: set[Term] = set()
        for child in node.children:
            out |= dnf_terms(child)
        return out

    if isinstance(node, Mul):
        terms: set[Term] = {frozenset()}
        for child in node.children:
            next_terms: set[Term] = set()
            for t1 in terms:
                for t2 in dnf_terms(child):
                    if not inconsistent(t1, t2):
                        next_terms.add(frozenset(set(t1) | set(t2)))
            terms = next_terms
        return terms

    raise TypeError(type(node))


def verify_ddnnf(node: object) -> list[str]:
    issues: list[str] = []

    def walk(n: object, path: str) -> None:
        if isinstance(n, Var):
            return

        if isinstance(n, Mul):
            seen_scopes: list[set[str]] = []
            for i, child in enumerate(n.children):
                s = scope(child)
                for j, prev in enumerate(seen_scopes):
                    overlap = s & prev
                    if overlap:
                        issues.append(
                            f"{path}: non-decomposable product; "
                            f"children {j} and {i} share {sorted(overlap)}"
                        )
                seen_scopes.append(s)

            for i, child in enumerate(n.children):
                walk(child, f"{path}.*{i}")

        elif isinstance(n, Add):
            child_terms = [dnf_terms(child) for child in n.children]

            for i in range(len(n.children)):
                for j in range(i + 1, len(n.children)):
                    found_counterexample = False
                    for t1 in child_terms[i]:
                        for t2 in child_terms[j]:
                            if not inconsistent(t1, t2):
                                issues.append(
                                    f"{path}: non-deterministic sum; "
                                    f"children {i} and {j} have compatible terms "
                                    f"{sorted(t1)} and {sorted(t2)}"
                                )
                                found_counterexample = True
                                break
                        if found_counterexample:
                            break

            for i, child in enumerate(n.children):
                walk(child, f"{path}.+{i}")

        else:
            raise TypeError(type(n))

    walk(node, "root")
    return issues


# ---------- KLay + JAX ----------

def build_klay_circuit(root: object, var_to_id: dict[str, int]):
    import klay

    circuit = klay.Circuit()
    literal_cache = {}

    def build(n: object):
        if isinstance(n, Var):
            lit_id = sign(n.name) * var_to_id[base_var(n.name)]
            if lit_id not in literal_cache:
                literal_cache[lit_id] = circuit.literal_node(lit_id)
            return literal_cache[lit_id]

        if isinstance(n, Mul):
            return circuit.and_node([build(child) for child in n.children])

        if isinstance(n, Add):
            return circuit.or_node([build(child) for child in n.children])

        raise TypeError(type(n))

    root_ptr = build(root)
    circuit.set_root(root_ptr)
    return circuit


def manual_eval(node: object, pos, neg, var_to_id: dict[str, int]) -> float:
    if isinstance(node, Var):
        idx = var_to_id[base_var(node.name)] - 1
        return float(neg[idx] if sign(node.name) < 0 else pos[idx])

    if isinstance(node, Mul):
        out = 1.0
        for child in node.children:
            out *= manual_eval(child, pos, neg, var_to_id)
        return out

    if isinstance(node, Add):
        return sum(manual_eval(child, pos, neg, var_to_id) for child in node.children)

    raise TypeError(type(node))


def evaluate_tensor_leaves_with_klay(circuit, variables, leaf_tensors):
    """
    Evaluate a KLay circuit where each leaf variable has a tensor value.

    Args:
        circuit:
            KLay circuit.
        variables:
            List of variable names in KLay literal-id order.
            Example: ["a1", "a2", "c", "h", ...]
        leaf_tensors:
            Dict mapping each positive variable name to a JAX array.
            Every tensor must have the same shape, e.g. (N, N, Omega).

    Returns:
        A tensor with the same shape as the leaf tensors.
        If the circuit has multiple roots, the result has shape
        (*tensor_shape, num_roots).
    """
    tensor_shape = leaf_tensors[variables[0]].shape

    for v in variables:
        if leaf_tensors[v].shape != tensor_shape:
            raise ValueError(
                f"All leaf tensors must have same shape. "
                f"{v} has {leaf_tensors[v].shape}, expected {tensor_shape}."
            )

    # Shape: (*tensor_shape, num_vars)
    stacked = jnp.stack([leaf_tensors[v] for v in variables], axis=-1)

    # Shape: (num_groundings, num_vars)
    flat_inputs = stacked.reshape((-1, len(variables)))

    # KLay evaluates one scalar assignment. vmap evaluates all tensor entries.
    single_func = circuit.to_jax_function(semiring="real")
    batched_func = jax.jit(jax.vmap(single_func))

    flat_outputs = batched_func(flat_inputs)

    # For a single-root circuit, KLay typically returns shape (M, 1).
    if flat_outputs.ndim == 2 and flat_outputs.shape[-1] == 1:
        flat_outputs = flat_outputs[:, 0]
        return flat_outputs.reshape(tensor_shape)

    # Multi-root circuit: output shape is (*tensor_shape, num_roots).
    return flat_outputs.reshape(tensor_shape + flat_outputs.shape[1:])


def main() -> None:
    argp = argparse.ArgumentParser()
    argp.add_argument("circuit_file", nargs="?", default="circuit.txt")
    argp.add_argument("--seed", type=int, default=0)
    args = argp.parse_args()

    with open(args.circuit_file, "r", encoding="utf-8") as f:
        expr = f.read().strip()

    root = parse_expression(expr)
    variables = sorted(scope(root))
    var_to_id = {v: i + 1 for i, v in enumerate(variables)}

    issues = verify_ddnnf(root)
    if issues:
        print("NOT d-DNNF:")
        for issue in issues:
            print("  -", issue)
        raise SystemExit(1)

    print("Verified: circuit is d-DNNF under n_x = ¬x.")
    print("Variables:")
    for v in variables:
        print(f"  {v:>4s} -> KLay literal id {var_to_id[v]}")

    # Example dimensions
    N = 128
    Omega = 256

    key = jax.random.PRNGKey(0)

    leaf_tensors = {
        v: jax.random.uniform(jax.random.fold_in(key, i), shape=(N, N, Omega))
        for i, v in enumerate(variables)
    }

    circuit = build_klay_circuit(root, var_to_id)

    single_func = circuit.to_jax_function(semiring="real")
    batched_func = jax.jit(jax.vmap(single_func))

    stacked = jnp.stack([leaf_tensors[v] for v in variables], axis=-1)
    flat_inputs = stacked.reshape((-1, len(variables)))

    timing = time_jax_function(batched_func, flat_inputs, warmups=5, repeats=50)

    print("\nBatched tensor KLay/JAX timing:")
    for k, v in timing.items():
        print(f"  {k}: {v}")


    out_tensor = evaluate_tensor_leaves_with_klay(circuit, variables, leaf_tensors)
    print(out_tensor.shape)



if __name__ == "__main__":
    main()
