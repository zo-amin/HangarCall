"""Validate da_core against problems with known answers from the class materials.

Run:  python -m pytest -q test_validation.py
"""
import math

import pytest

from da_core import (Chance, Decision, Exponential, RiskNeutral, approx_ce,
                     certain_equivalent, discretize_10_50_90, e_value,
                     reverse_tree, rho_from_method1, rho_from_method2, rollback,
                     value_by_fee, value_of_free_info)

P_SUN = 0.4

# ---------------------------------------------------------------------------
# HW4, Q1: Jimmy's World Series bet (risk neutral, {Marlins|&} = 0.5)
# $300 if he backs the Marlins and they win, $150 if he backs the Yankees and they win.
# ---------------------------------------------------------------------------


def jimmy_tree(fee=0.0, clairvoyance=False):
    if not clairvoyance:
        return Decision("bet", {
            "Marlins": Chance("winner", {"M": (0.5, 300 - fee), "Y": (0.5, 0 - fee)}),
            "Yankees": Chance("winner", {"M": (0.5, 0 - fee), "Y": (0.5, 150 - fee)}),
        })
    return Chance("report", {
        "M": (0.5, Decision("bet", {"Marlins": 300 - fee, "Yankees": 0 - fee})),
        "Y": (0.5, Decision("bet", {"Marlins": 0 - fee, "Yankees": 150 - fee})),
    })


def test_hw4_jimmy_voc_risk_neutral():
    rn = RiskNeutral()
    without = rollback(jimmy_tree(), rn)
    with_c = rollback(jimmy_tree(clairvoyance=True), rn)
    assert without.ce == pytest.approx(150)          # backs the Marlins
    assert with_c.ce == pytest.approx(225)           # 0.5*300 + 0.5*150
    assert value_of_free_info(with_c.ce, without.ce, rn) == pytest.approx(75)
    # same answer by the general fee method
    fee = value_by_fee(lambda b: jimmy_tree(b, True), without.ce, rn, hi=1000)
    assert fee == pytest.approx(75, abs=1e-4)


# ---------------------------------------------------------------------------
# Party problem (Ch. 9-11). Kim's u-curve u(x) = 4/3 (1 - (1/2)^{x/50})
# is exponential with r(1) = 2^(1/50) per $  ->  rho = 72.13  (Ch. 11.7.1).
# ---------------------------------------------------------------------------

KIM = {"O": (100, 0), "P": (90, 20), "I": (40, 50)}      # (Sun, Rain) dollar values
MARY = {"O": (100, 0), "P": (95, 32), "I": (57, 67)}     # risk-neutral Mary, Fig. 10.19


def party_tree(values, clairvoyance=False):
    if not clairvoyance:
        return Decision("location", {
            a: Chance("weather", {"S": (P_SUN, s), "R": (1 - P_SUN, r)})
            for a, (s, r) in values.items()
        })
    return Chance("report", {
        "S": (P_SUN, Decision("location", {a: s for a, (s, _) in values.items()})),
        "R": (1 - P_SUN, Decision("location", {a: r for a, (_, r) in values.items()})),
    })


def test_kim_risk_tolerance():
    kim = Exponential.from_risk_odds(2 ** (1 / 50))
    assert kim.rho == pytest.approx(72.13, abs=0.01)                    # Ch. 11.7.1
    assert 1 / kim.rho == pytest.approx(0.01386, abs=1e-5)              # gamma


def test_kim_indoor_ce_and_voc():
    kim = Exponential(50 / math.log(2))
    without = rollback(party_tree(KIM), kim)
    assert without.policy["/location"] == "I"
    assert without.ce == pytest.approx(45.83, abs=0.01)                 # Ch. 10: $45.83
    with_c = rollback(party_tree(KIM, clairvoyance=True), kim)
    assert with_c.ce == pytest.approx(66.10, abs=0.01)                  # Fig. 11.12 region: $66.10
    assert value_of_free_info(with_c.ce, without.ce, kim) == pytest.approx(20.27, abs=0.01)  # "$20"


def test_kim_party_sensitivity_lines():
    """Sensitivity lecture: u-values linear in p = {Sun|&}. Kim's normalized u-values:
    O: u = p,  P: u = 0.323 + 0.627 p,  I: u = 0.667 - 0.099 p."""
    norm = lambda x: 4 / 3 * (1 - 0.5 ** (x / 50))
    for p in (0.0, 0.4, 1.0):
        assert e_value([p, 1 - p], [norm(100), norm(0)]) == pytest.approx(p, abs=1e-3)
        assert e_value([p, 1 - p], [norm(90), norm(20)]) == pytest.approx(0.323 + 0.627 * p, abs=2e-3)
        assert e_value([p, 1 - p], [norm(40), norm(50)]) == pytest.approx(0.667 - 0.099 * p, abs=2e-3)


def test_mary_risk_neutral_voc():
    rn = RiskNeutral()
    without = rollback(party_tree(MARY), rn)
    with_c = rollback(party_tree(MARY, clairvoyance=True), rn)
    assert without.ce == pytest.approx(63)                              # Fig. 10.19
    # 0.4*100 + 0.6*67 = 80.2; the textbook rounds to $80 and VoC to $17
    assert with_c.ce == pytest.approx(80.2)
    assert round(with_c.ce - without.ce) == 17                          # "$17"


# ---------------------------------------------------------------------------
# Risk tolerance assessment (Ch. 11.8) and Ch. 24 approximation
# ---------------------------------------------------------------------------


def test_rho_assessment_methods():
    assert rho_from_method1(1000) == pytest.approx(1039, abs=1)        # rho = 1.04 X
    assert rho_from_method2(1000) == pytest.approx(910.2, abs=0.1)     # rho = X / ln 3
    # both deals really are indifferent to $0 at those rho values
    for rho, probs, xs in ((rho_from_method1(1000), [0.5, 0.5], [1000, -500]),
                           (rho_from_method2(1000), [0.75, 0.25], [1000, -1000])):
        assert certain_equivalent(probs, xs, Exponential(rho)) == pytest.approx(0, abs=1e-6)


def test_ch24_approximation_close_for_small_deals():
    probs, xs = [0.5, 0.5], [100, 0]
    exact = certain_equivalent(probs, xs, Exponential(1000))
    assert approx_ce(probs, xs, 1000) == pytest.approx(exact, abs=0.05)


# ---------------------------------------------------------------------------
# Tree reversal (Lecture 4): {AB|&} = {A|&}{B|A,&} = {B|&}{A|B,&}
# ---------------------------------------------------------------------------


def test_tree_reversal_joint_consistency():
    prior = {"A1": 0.9, "A2": 0.1}
    lik = {"A1": {"B1": 0.4, "B2": 0.6}, "A2": {"B1": 0.8, "B2": 0.2}}
    pre, post = reverse_tree(prior, lik)
    assert pre["B1"] == pytest.approx(0.9 * 0.4 + 0.1 * 0.8)
    assert pre["B1"] * post["B1"]["A1"] == pytest.approx(0.36)          # Lecture 4: {A1B1|&} = 0.36
    for b in pre:
        assert sum(post[b].values()) == pytest.approx(1)


def test_discretize_shortcut_weights():
    probs, vals = discretize_10_50_90(10, 30, 70)
    assert probs == [0.25, 0.5, 0.25]
    assert e_value(probs, vals) == pytest.approx(35)


# ---------------------------------------------------------------------------
# Case-level checks for the maintenance model
# ---------------------------------------------------------------------------

from pm_model import Params, evaluate, _posterior  # noqa: E402


@pytest.mark.parametrize("curve", [RiskNeutral(), Exponential(5000), Exponential(50000)])
def test_pm_value_of_borescope_never_exceeds_voc(curve):
    r = evaluate(Params(), curve)
    assert -1e-6 <= r["value_free_borescope"] <= r["voc_health"] + 1e-6
    assert r["value_monitor_option"] >= -1e-6


def test_pm_posteriors_sum_to_one():
    p = Params()
    for strong in (True, False):
        pre, post = _posterior(p.prior, p.p_strong_alert, strong)
        assert sum(post.values()) == pytest.approx(1)
        assert 0 < pre < 1
