"""Core decision-analysis engine.

Notation follows Howard & Abbas, *Foundations of Decision Analysis* (ISE 562):
  {A|&}      probability of A given state of information &
  e-value    probability-weighted average of a measure (Ch. 9)
  u-value    e-value of u-values (Ch. 9-10)
  x~ (CE)    certain equivalent (Ch. 10-11)
  rho        risk tolerance, gamma = 1/rho risk-aversion coefficient (Ch. 11)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Union

# ---------------------------------------------------------------------------
# u-curves (Ch. 11, Lecture 10)
# ---------------------------------------------------------------------------


class UCurve:
    """A u-curve with its inverse, so u-values can be turned back into dollars."""

    def u(self, x: float) -> float:
        raise NotImplementedError

    def u_inv(self, u: float) -> float:
        raise NotImplementedError

    def is_delta(self) -> bool:
        """True if the curve satisfies the delta property (linear or exponential)."""
        return False


class RiskNeutral(UCurve):
    """u(x) = x. Certain equivalent = e-value of the measure."""

    def u(self, x):
        return x

    def u_inv(self, u):
        return u

    def is_delta(self):
        return True


class Exponential(UCurve):
    """Deltaperson u-curve u(x) = -exp(-x/rho)  (equivalent to a - b e^{-gamma x}).

    Inverting gives the certain equivalent  x~ = -rho * ln( sum_i {x_i|&} e^{-x_i/rho} ).
    """

    def __init__(self, rho: float):
        if rho == 0:
            raise ValueError("rho must be non-zero; use RiskNeutral for rho = infinity")
        self.rho = rho

    @classmethod
    def from_risk_odds(cls, r1: float, unit: float = 1.0) -> "Exponential":
        """rho = 1 / ln r(1)   (Ch. 11.7). `unit` scales if r(1) is per $unit."""
        return cls(unit / math.log(r1))

    def u(self, x):
        return -math.exp(-x / self.rho)

    def u_inv(self, u):
        return -self.rho * math.log(-u)

    def is_delta(self):
        return True


class Logarithmic(UCurve):
    """u(x) = ln(w0 + x)  (Ch. 22). CE = geometric mean of total wealth - w0."""

    def __init__(self, w0: float):
        self.w0 = w0

    def u(self, x):
        return math.log(self.w0 + x)

    def u_inv(self, u):
        return math.exp(u) - self.w0


def certain_equivalent(probs: Sequence[float], xs: Sequence[float], curve: UCurve) -> float:
    """x~ = u^{-1}( sum_i {x_i|&} u(x_i) )."""
    _check_probs(probs)
    return curve.u_inv(sum(p * curve.u(x) for p, x in zip(probs, xs)))


def e_value(probs: Sequence[float], xs: Sequence[float]) -> float:
    _check_probs(probs)
    return sum(p * x for p, x in zip(probs, xs))


def approx_ce(probs, xs, rho: float) -> float:
    """Ch. 24 approximation: x~ ~= mean - variance / (2 rho)."""
    m = e_value(probs, xs)
    v = sum(p * (x - m) ** 2 for p, x in zip(probs, xs))
    return m - v / (2 * rho)


def rho_from_method1(X: float) -> float:
    """Lecture 10 / Ch. 11.8 Method 1: indifferent to 50/50 of +X or -X/2  ->  rho = 1.04 X."""
    # solve 2 = e^{-gX} + e^{gX/2}: s = e^{gX/2} is the golden ratio
    return X / (2 * math.log((1 + math.sqrt(5)) / 2))


def rho_from_method2(X: float) -> float:
    """Ch. 11.8 Method 2: indifferent to 0.75/0.25 of +X or -X  ->  rho = X / ln 3."""
    return X / math.log(3)


def _check_probs(probs):
    s = sum(probs)
    if abs(s - 1) > 1e-9 or any(p < -1e-12 for p in probs):
        raise ValueError(f"probabilities must be >= 0 and sum to 1, got sum={s}")


# ---------------------------------------------------------------------------
# Decision trees and rollback (Ch. 9-10)
# ---------------------------------------------------------------------------


@dataclass
class Chance:
    name: str
    branches: Dict[str, tuple]  # label -> (probability, child)


@dataclass
class Decision:
    name: str
    branches: Dict[str, "Node"]  # alternative -> child


Node = Union[Chance, Decision, float, int]


@dataclass
class Result:
    ce: float
    u: float
    policy: Dict[str, str] = field(default_factory=dict)


def rollback(node: Node, curve: UCurve, path: str = "") -> Result:
    """Roll back a tree: e-value of u-values at chance nodes, best CE at decision nodes.

    Returns the certain equivalent, the u-value, and the optimal policy keyed by node path.
    """
    if isinstance(node, (int, float)):
        return Result(ce=float(node), u=curve.u(float(node)))
    if isinstance(node, Chance):
        _check_probs([p for p, _ in node.branches.values()])
        u_val, policy = 0.0, {}
        for label, (p, child) in node.branches.items():
            r = rollback(child, curve, f"{path}/{node.name}={label}")
            u_val += p * r.u
            policy.update(r.policy)
        return Result(ce=curve.u_inv(u_val), u=u_val, policy=policy)
    if isinstance(node, Decision):
        best_alt, best = None, None
        sub = {}
        for alt, child in node.branches.items():
            r = rollback(child, curve, f"{path}/{node.name}:{alt}")
            sub[alt] = r
            if best is None or r.u > best.u:
                best_alt, best = alt, r
        policy = {path + "/" + node.name: best_alt}
        policy.update(sub[best_alt].policy)
        return Result(ce=best.ce, u=best.u, policy=policy)
    raise TypeError(f"unknown node {node!r}")


# ---------------------------------------------------------------------------
# Tree reversal / Bayes (Ch. 6-7, Lecture 4)
# ---------------------------------------------------------------------------


def reverse_tree(prior: Dict[str, float], likelihood: Dict[str, Dict[str, float]]):
    """Given {A|&} and {B|A,&}, return preposterior {B|&} and posterior {A|B,&}.

    likelihood[a][b] = {B=b | A=a, &}
    """
    _check_probs(list(prior.values()))
    signals = list(next(iter(likelihood.values())).keys())
    for a in prior:
        _check_probs([likelihood[a][b] for b in signals])
    pre = {b: sum(likelihood[a][b] * prior[a] for a in prior) for b in signals}
    post = {
        b: {a: (likelihood[a][b] * prior[a] / pre[b]) if pre[b] > 0 else 0.0 for a in prior}
        for b in signals
    }
    return pre, post


# ---------------------------------------------------------------------------
# Value of clairvoyance / information (Ch. 10, 13, 20)
# ---------------------------------------------------------------------------


def value_of_free_info(ce_with: float, ce_without: float, curve: UCurve) -> float:
    """For a deltaperson, value of free information = CE with it - CE without it."""
    if not curve.is_delta():
        raise ValueError("difference of CEs is only exact for deltapeople; use value_by_fee")
    return ce_with - ce_without


def value_by_fee(build_tree_with_fee: Callable[[float], Node], ce_without: float,
                 curve: UCurve, lo: float = 0.0, hi: float = 1e9, tol: float = 1e-6) -> float:
    """General VoI (any u-curve): the fee b at which CE(tree with info at fee b) = CE without info.

    Found by bisection; valid for non-delta u-curves too.
    """
    f = lambda b: rollback(build_tree_with_fee(b), curve).ce - ce_without
    if f(lo) <= 0:
        return 0.0
    while f(hi) > 0:
        hi *= 2
    while hi - lo > tol:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return (lo + hi) / 2


# ---------------------------------------------------------------------------
# Discretization (Ch. 35, Discretizing_Probability lecture)
# ---------------------------------------------------------------------------

EQUAL_AREAS_SHORTCUT = (0.25, 0.50, 0.25)   # 10-50-90 percentiles
MOMENT_MATCHING_SHORTCUT = (0.30, 0.40, 0.30)


def discretize_10_50_90(p10: float, p50: float, p90: float,
                        weights=EQUAL_AREAS_SHORTCUT):
    """Three-branch discrete approximation: returns (probs, values)."""
    return list(weights), [p10, p50, p90]
