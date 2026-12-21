"""Aircraft predictive maintenance advisor: decision model.

Builds the decision tree from the technical lead brief and evaluates it with da_core.
All money is in $ thousands. Value measure x = -(total cost), so higher is better.

Inputs marked DATA are placeholders until estimated from the NASA turbofan
degradation data; inputs marked ASSUMPTION are to be sourced and live on sliders.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict

from da_core import (Chance, Decision, Exponential, RiskNeutral, UCurve,
                     discretize_10_50_90, reverse_tree, rollback)

STATES = ("Healthy", "Degraded", "NearFailure")


@dataclass
class Params:
    # --- evidence model -----------------------------------------------------
    prior: Dict[str, float] = field(default_factory=lambda: {              # DATA
        "Healthy": 0.50, "Degraded": 0.35, "NearFailure": 0.15})
    p_strong_alert: Dict[str, float] = field(default_factory=lambda: {     # DATA {"Strong"|H,&}
        "Healthy": 0.20, "Degraded": 0.55, "NearFailure": 0.85})
    p_bore_distress: Dict[str, float] = field(default_factory=lambda: {    # ASSUMPTION {"Distress"|H,&}
        "Healthy": 0.05, "Degraded": 0.60, "NearFailure": 0.90})
    p_trend_worse: Dict[str, float] = field(default_factory=lambda: {      # ASSUMPTION {"Worsening"|H,&}
        "Healthy": 0.10, "Degraded": 0.50, "NearFailure": 0.90})
    # --- remaining useful life, cycles: (p10, p50, p90) per state ------------
    rul: Dict[str, tuple] = field(default_factory=lambda: {                # DATA
        "Healthy": (400, 900, 1600), "Degraded": (150, 350, 600), "NearFailure": (10, 40, 90)})
    cycles_to_check: int = 300        # cycles to next scheduled shop visit
    monitor_cycles: int = 40          # cycles flown under enhanced monitoring before D2
    # --- costs, $k (ASSUMPTION) ------------------------------------------------
    c_replace: float = 1500.0         # unscheduled engine change: swap, lease, lost life
    c_aog: float = 150.0              # revenue lost while aircraft is on the ground
    c_borescope: float = 15.0
    c_borescope_delay: float = 40.0
    c_monitor: float = 10.0
    c_ifsd: float = 3500.0            # in-flight shutdown: diversion + secondary damage + removal
    # --- safety (Ch. 34) -------------------------------------------------------
    p_serious_given_ifsd: float = 1e-3   # ASSUMPTION
    passengers: int = 180
    usd_per_micromort: float = 13.7      # ASSUMPTION ($ per micromort ~ VSL/1e6), in $ (not $k)
    micromort_limit: float = 1.0         # ethics guardrail: max micromorts per passenger

    @classmethod
    def from_nasa(cls, path=None, **overrides) -> "Params":
        """Fill the DATA inputs from estimates.json (made by estimate_from_nasa.py)."""
        import json
        from pathlib import Path
        path = Path(path or Path(__file__).parent / "data" / "estimates.json")
        est = json.loads(path.read_text())
        p = cls(prior=est["prior"], p_strong_alert=est["p_strong_alert"],
                p_trend_worse=est["p_trend_worse"],
                rul={h: tuple(v) for h, v in est["rul_10_50_90"].items()},
                cycles_to_check=60, monitor_cycles=est["settings"]["MONITOR"])
        for k, v in overrides.items():
            setattr(p, k, v)
        return p

    @property
    def c_safety(self) -> float:
        """Safety cost of one IFSD in $k: P(fatal) * 1e6 micromorts * pax * $/micromort / 1000."""
        return self.p_serious_given_ifsd * 1e6 * self.passengers * self.usd_per_micromort / 1000


def p_fail_within(p: Params, state: str, cycles: float) -> float:
    """{RUL < cycles | H, &} from the 10-50-90 equal-areas discretization (Ch. 35)."""
    probs, vals = discretize_10_50_90(*p.rul[state])
    return sum(w for w, v in zip(probs, vals) if v < cycles)


def _posterior(prior, lik_yes, observed_yes: bool):
    lik = {h: {"yes": lik_yes[h], "no": 1 - lik_yes[h]} for h in prior}
    pre, post = reverse_tree(prior, lik)
    key = "yes" if observed_yes else "no"
    return pre[key], post[key]


def _fly_to_check(p: Params, belief: Dict[str, float], cycles: float, sunk: float):
    """Chance over H, then failure before check (cost of IFSD + safety) or not."""
    return Chance("H", {
        h: (belief[h], Chance("fail", {
            "yes": (pf := p_fail_within(p, h, cycles), -(sunk + p.c_ifsd + p.c_safety)),
            "no": (1 - pf, -sunk)}))
        for h in STATES if belief[h] > 0
    })


def _replace(p: Params, sunk: float):
    return -(sunk + p.c_replace + p.c_aog)


def build_tree(p: Params, strong_alert: bool = True, allow=("replace", "borescope", "monitor", "fly"),
               clairvoyance: bool = False):
    """Decision tree after the sensor alert has been seen (alert strength is known at D1)."""
    _, belief = _posterior(p.prior, p.p_strong_alert, strong_alert)

    if clairvoyance:   # free clairvoyance on H: decide knowing the state
        return Chance("H_report", {
            h: (belief[h], Decision("D1", {
                "replace": _replace(p, 0),
                "fly": Chance("fail", {
                    "yes": (pf := p_fail_within(p, h, p.cycles_to_check), -(p.c_ifsd + p.c_safety)),
                    "no": (1 - pf, 0.0)}),
            })) for h in STATES if belief[h] > 0})

    alts = {}
    if "replace" in allow:
        alts["replace"] = _replace(p, 0)
    if "fly" in allow:
        alts["fly"] = _fly_to_check(p, belief, p.cycles_to_check, 0)
    if "borescope" in allow:
        sunk = p.c_borescope + p.c_borescope_delay
        branches = {}
        for label, yes in (("Distress", True), ("Clean", False)):
            pre, post = _posterior(belief, p.p_bore_distress, yes)
            branches[label] = (pre, Decision("D2", {
                "replace": _replace(p, sunk),
                "fly": _fly_to_check(p, post, p.cycles_to_check, sunk)}))
        alts["borescope"] = Chance("bore", branches)
    if "monitor" in allow:
        alts["monitor"] = _monitor(p, belief)
    return Decision("D1", alts)


def _monitor(p: Params, belief):
    """Fly monitor_cycles with closer monitoring; may fail meanwhile; then trend is seen, then D2."""
    n, sunk = p.monitor_cycles, p.c_monitor
    branches = {}
    for h in STATES:
        if belief[h] == 0:
            continue
        pf_n = p_fail_within(p, h, n)
        branches[h] = (belief[h], Chance("fail_during_monitoring", {
            "yes": (pf_n, -(sunk + p.c_ifsd + p.c_safety)),
            "no": (1 - pf_n, None)}))
    # Survivors: update belief on survival, then on the trend, then D2.
    surv = {h: belief[h] * (1 - p_fail_within(p, h, n)) for h in branches}
    z = sum(surv.values())
    surv = {h: v / z for h, v in surv.items()} if z > 0 else surv
    trend_branches = {}
    for label, yes in (("Worsening", True), ("Stable", False)):
        pre, post = _posterior(surv, p.p_trend_worse, yes)
        # remaining cycles to check after monitoring; failure probabilities conditional on survival
        trend_branches[label] = (pre, Decision("D2", {
            "replace": _replace(p, sunk),
            "fly": Chance("H", {
                h: (post[h], Chance("fail", {
                    "yes": (q := _cond_fail(p, h, n, p.cycles_to_check), -(sunk + p.c_ifsd + p.c_safety)),
                    "no": (1 - q, -sunk)}))
                for h in post if post[h] > 0})}))
    after = Chance("trend", trend_branches)
    for h, (w, node) in branches.items():
        node.branches["no"] = (node.branches["no"][0], after)
    return Chance("H", branches)


def _cond_fail(p, h, start, end):
    s = 1 - p_fail_within(p, h, start)
    return 0.0 if s <= 0 else (p_fail_within(p, h, end) - p_fail_within(p, h, start)) / s


def micromorts_per_pax(p: Params, belief, cycles) -> float:
    """Expected micromorts per passenger (one exposure) if the aircraft keeps flying."""
    pf = sum(belief[h] * p_fail_within(p, h, cycles) for h in STATES)
    return pf * p.p_serious_given_ifsd * 1e6


def evaluate(p: Params, curve: UCurve, strong_alert: bool = True) -> dict:
    """Best policy, CE of each D1 alternative, and the information/option values (Ch. 10, 13, 19)."""
    full = rollback(build_tree(p, strong_alert), curve)
    ce_by_alt = {a: rollback(build_tree(p, strong_alert, allow=(a,)), curve).ce
                 for a in ("replace", "borescope", "monitor", "fly")}
    no_info = rollback(build_tree(p, strong_alert, allow=("replace", "fly")), curve).ce
    free_bore = copy.deepcopy(p)
    free_bore.c_borescope = free_bore.c_borescope_delay = 0
    with_bore = rollback(build_tree(free_bore, strong_alert, allow=("replace", "fly", "borescope")), curve).ce
    voc = rollback(build_tree(p, strong_alert, clairvoyance=True), curve).ce - no_info
    without_monitor = rollback(build_tree(p, strong_alert, allow=("replace", "fly", "borescope")), curve).ce
    _, belief = _posterior(p.prior, p.p_strong_alert, strong_alert)
    return {
        "best": full.policy.get("/D1"),
        "ce": full.ce,
        "ce_by_alt": ce_by_alt,
        "value_free_borescope": with_bore - no_info,
        "voc_health": voc,
        "value_monitor_option": full.ce - without_monitor,
        "belief_after_alert": belief,
        "micromorts_fly_to_check": micromorts_per_pax(p, belief, p.cycles_to_check),
    }


if __name__ == "__main__":
    p = Params.from_nasa()
    for name, curve in (("risk neutral", RiskNeutral()), ("small airline rho=$5M", Exponential(5000)),
                        ("large airline rho=$50M", Exponential(50000))):
      for strong in (True, False):
        r = evaluate(p, curve, strong)
        print(f"\n== {name}, {'Strong' if strong else 'Weak'} alert")
        for k, v in r.items():
            print(f"  {k}: {v}")
