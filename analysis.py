"""Charts for the aircraft predictive maintenance advisor. Writes PNGs to figures/.

Base case: Weak alert, large airline (rho = $50M), NASA-estimated evidence model.
Money in $ thousands throughout.
"""
from __future__ import annotations

import copy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from da_core import Exponential, RiskNeutral, certain_equivalent
from pm_model import STATES, Params, _posterior, evaluate

HERE = Path(__file__).parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # validated categorical slots 1-4
INK, QUIET, GRID = "#191919", "#666666", "#e6e6e6"
ALTS = ["replace", "borescope", "monitor", "fly"]
NAMES = {"replace": "Replace now", "borescope": "Borescope first", "monitor": "Monitor 20 cycles",
         "fly": "Fly to scheduled check"}
COLOR = dict(zip(ALTS, SERIES))
BASE_RHO = 50000

plt.rcParams.update({"font.size": 10, "axes.edgecolor": QUIET, "axes.labelcolor": INK,
                     "xtick.color": QUIET, "ytick.color": QUIET, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "figure.dpi": 150})


def _end_labels(ax, x, items, gap):
    """Direct labels at line ends, nudged apart so they never collide."""
    items = sorted(items, key=lambda t: t[1])
    ys = []
    for _, y in items:
        ys.append(max(y, ys[-1] + gap) if ys else y)
    for (label, _), y in zip(items, ys):
        ax.text(x, y, label, color=INK, fontsize=9, va="center")


def _log_ticks(ax):
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def _title(ax, title, sub=None):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=18 if sub else 8)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9, color=QUIET)


def fig_degradation():
    hi = pd.read_csv(HERE / "data" / "health_index.csv")
    est = Params.from_nasa()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for unit in sorted(hi.unit.unique())[:25]:
        g = hi[hi.unit == unit]
        ax.plot(-g.rul, g.hi, color=SERIES[0], alpha=0.35, lw=1)
    ax.axhline(0.8, color=QUIET, lw=1, ls="--")
    ax.axhline(1.5, color=INK, lw=1, ls="--")
    ax.text(-355, 0.85, "alert threshold (Weak)", color=QUIET, fontsize=9)
    ax.text(-355, 1.55, "Strong alert", color=INK, fontsize=9)
    ax.set_xlabel("cycles before failure")
    ax.set_ylabel("health index (standardized)")
    ax.set_xlim(-360, 0)
    _title(ax, "Health index climbs steeply in the last ~80 cycles before failure",
           "25 NASA C-MAPSS engines (FD001), each line one engine run to failure")
    fig.tight_layout()
    fig.savefig(FIG / "1_degradation.png")
    plt.close(fig)


def fig_ce_vs_rho(strong=False):
    p = Params.from_nasa()
    rhos = np.geomspace(1000, 200000, 40)
    ce = {a: [] for a in ALTS}
    for r in rhos:
        res = evaluate(p, Exponential(r), strong)
        for a in ALTS:
            ce[a].append(-res["ce_by_alt"][a])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    shown = [a for a in ALTS if max(ce[a]) < 2 * min(ce["replace"])]
    for a in shown:
        ax.plot(rhos / 1000, ce[a], color=COLOR[a], lw=2)
    lo = min(min(ce[a]) for a in shown)
    hi = max(max(ce[a]) for a in shown)
    pad = (hi - lo) * 0.15 + 20
    ax.set_ylim(lo - pad, hi + pad)
    _end_labels(ax, rhos[-1] / 1000 * 1.06, [(NAMES[a], ce[a][-1]) for a in shown], (hi - lo + 2 * pad) * 0.06)
    off = [NAMES[a] for a in ALTS if a not in shown]
    if off:
        ax.text(1.05, hi + pad * 0.6, f"Off chart (far costlier): {', '.join(off)}", color=QUIET, fontsize=9)
    ax.set_xscale("log")
    _log_ticks(ax)
    ax.set_xlabel("risk tolerance \u03c1 ($M, log scale)")
    ax.set_ylabel("certain equivalent of cost ($k), lower is better")
    ax.set_xlim(1, 500)
    _title(ax, f"{'Strong' if strong else 'Weak'} alert: the best action depends on risk tolerance",
           "Certain equivalent cost of each first move, lower is better (Howard & Abbas Ch. 11)")
    fig.tight_layout()
    fig.savefig(FIG / f"2_ce_vs_rho_{'strong' if strong else 'weak'}.png")
    plt.close(fig)


def fig_voi_vs_rho():
    p = Params.from_nasa()
    rhos = np.geomspace(1000, 200000, 40)
    bore, voc = [], []
    for r in rhos:
        res = evaluate(p, Exponential(r), False)
        bore.append(res["value_free_borescope"])
        voc.append(res["voc_health"])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(rhos / 1000, voc, color=SERIES[0], lw=2)
    ax.plot(rhos / 1000, bore, color=SERIES[1], lw=2)
    ax.axhline(p.c_borescope + p.c_borescope_delay, color=QUIET, lw=1, ls="--")
    ax.text(1.05, p.c_borescope + p.c_borescope_delay + 15, "borescope cost incl. delay", color=QUIET, fontsize=9)
    ax.text(rhos[-1] / 1000 * 1.05, voc[-1], "Value of clairvoyance on health", fontsize=9, va="center")
    ax.text(rhos[-1] / 1000 * 1.05, bore[-1], "Value of a free borescope", fontsize=9, va="center")
    ax.set_xscale("log")
    ax.set_xlim(1, 900)
    _log_ticks(ax)
    ax.set_xlabel("risk tolerance \u03c1 ($M, log scale)")
    ax.set_ylabel("value of information ($k)")
    _title(ax, "A borescope pays for itself only for less risk-averse airlines",
           "Weak alert. Borescope value never exceeds the value of clairvoyance (Howard & Abbas Ch. 13, 20)")
    fig.tight_layout()
    fig.savefig(FIG / "3_voi_vs_rho.png")
    plt.close(fig)


TORNADO = [  # (label, attribute or (attribute, state), low, high)
    ("Engine change cost ($k)", "c_replace", 1000, 2500),
    ("Lost revenue while grounded ($k)", "c_aog", 50, 400),
    ("In-flight shutdown cost ($k)", "c_ifsd", 2000, 6000),
    ("P(serious event | shutdown)", "p_serious_given_ifsd", 1e-4, 3e-3),
    ("Value per micromort ($)", "usd_per_micromort", 5, 30),
    ("Borescope cost ($k)", "c_borescope", 5, 40),
    ("Borescope detection, Degraded", ("p_bore_distress", "Degraded"), 0.4, 0.8),
    ("Cycles to scheduled check", "cycles_to_check", 40, 80),
]


def _set(p, key, v):
    if isinstance(key, tuple):
        getattr(p, key[0])[key[1]] = v
    else:
        setattr(p, key, type(getattr(p, key))(v))


def fig_tornado():
    curve = Exponential(BASE_RHO)
    base_p = Params.from_nasa()
    base = -evaluate(base_p, curve, False)["ce"]
    rows = []
    for label, key, lo, hi in TORNADO:
        vals = []
        for v in (lo, hi):
            p = copy.deepcopy(base_p)
            _set(p, key, v)
            r = evaluate(p, curve, False)
            vals.append((-r["ce"], r["best"]))
        rows.append((label, lo, hi, vals))
    rows.sort(key=lambda r: abs(r[3][1][0] - r[3][0][0]))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for i, (label, lo, hi, ((c_lo, b_lo), (c_hi, b_hi))) in enumerate(rows):
        for c, col in ((c_lo, SERIES[0]), (c_hi, SERIES[1])):
            ax.barh(i, c - base, left=base, color=col, height=0.6, edgecolor="white", linewidth=1)
        ax.text(min(c_lo, c_hi) - 15, i, f"{lo:g}", ha="right", va="center", fontsize=8, color=QUIET)
        ax.text(max(c_lo, c_hi) + 15, i, f"{hi:g}", ha="left", va="center", fontsize=8, color=QUIET)
        if b_lo != b_hi:
            ax.text(1.07, i, f"{NAMES[b_lo]} \u2192 {NAMES[b_hi]}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.axvline(base, color=INK, lw=1)
    ax.set_xlabel("certain equivalent of cost of the best policy ($k)")
    ax.grid(axis="y", visible=False)
    _title(ax, "Time to the next check and engine change cost matter most",
           f"Weak alert, \u03c1 = \\$50M. Blue = low input value, orange = high. Base = \\${base:,.0f}k. "
           "Right: best action at low \u2192 high")
    fig.tight_layout()
    fig.savefig(FIG / "4_tornado.png")
    plt.close(fig)


def simulate(n=20000, seed=7, strong=False):
    """Monte Carlo (Howard & Abbas Ch. 36): health state from the posterior, RUL drawn from the NASA decision
    points of that state (empirical, not the 3-branch discretization). Fixed policies:
    borescope -> replace if Distress; monitor -> replace if Worsening."""
    rng = np.random.default_rng(seed)
    p = Params.from_nasa()
    pts = pd.read_csv(HERE / "data" / "decision_points.csv")
    _, belief = _posterior(p.prior, p.p_strong_alert, strong)
    states = rng.choice(STATES, size=n, p=[belief[h] for h in STATES])
    rul = np.array([rng.choice(pts.loc[pts.state == h, "rul"].values) for h in states])
    fail_cost = p.c_ifsd + p.c_safety
    replace = np.full(n, p.c_replace + p.c_aog)
    fly = np.where(rul < p.cycles_to_check, fail_cost, 0.0)
    distress = rng.random(n) < np.array([p.p_bore_distress[h] for h in states])
    sunk_b = p.c_borescope + p.c_borescope_delay
    bore = sunk_b + np.where(distress, p.c_replace + p.c_aog, fly)
    worse = rng.random(n) < np.array([p.p_trend_worse[h] for h in states])
    fail_mon = rul < p.monitor_cycles
    monitor = p.c_monitor + np.where(fail_mon, fail_cost,
                                     np.where(worse, p.c_replace + p.c_aog, fly))
    return {"replace": replace, "borescope": bore, "monitor": monitor, "fly": fly}


def dominance(a, b):
    """First/second order stochastic dominance of cost a over cost b (lower cost is better)."""
    grid = np.linspace(min(a.min(), b.min()), max(a.max(), b.max()), 2000)
    Fa = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    Fb = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    # Work in gains X = -cost (Howard & Abbas Ch. 25). First order: a's cost CDF never below b's.
    first = np.all(Fa >= Fb - 1e-9)
    # Second order (every risk-averse decision maker prefers a): for all t,
    # integral_t^inf (1 - F_a(c)) dc <= integral_t^inf (1 - F_b(c)) dc
    dx = grid[1] - grid[0]
    tail_a = np.cumsum(((1 - Fa) * dx)[::-1])[::-1]
    tail_b = np.cumsum(((1 - Fb) * dx)[::-1])[::-1]
    second = np.all(tail_a <= tail_b + 1e-6)
    return bool(first), bool(second)


def fig_monte_carlo():
    sims = simulate()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for a in ALTS:
        x = np.sort(sims[a])
        y = np.arange(1, len(x) + 1) / len(x)
        ax.step(x, y, where="post", color=COLOR[a], lw=2, label=NAMES[a])
    ax.set_xlabel("cost of the outcome ($k)")
    ax.set_ylabel("cumulative probability")
    ax.legend(frameon=False, loc="lower right")
    curve = Exponential(BASE_RHO)
    ce = {a: -certain_equivalent([1 / len(sims[a])] * len(sims[a]), -sims[a], curve) for a in ALTS}
    best = min(ce, key=ce.get)
    _title(ax, f"Simulation agrees: {NAMES[best].lower()} has the lowest certain-equivalent cost",
           "Weak alert, 20,000 runs with NASA remaining-life samples (Howard & Abbas Ch. 36)")
    fig.tight_layout()
    fig.savefig(FIG / "5_monte_carlo_cdf.png")
    plt.close(fig)
    return sims, ce


if __name__ == "__main__":
    fig_degradation()
    fig_ce_vs_rho(False)
    fig_ce_vs_rho(True)
    fig_voi_vs_rho()
    fig_tornado()
    sims, ce = fig_monte_carlo()
    print("Simulated CE of cost ($k, rho=$50M, weak alert):", {k: round(v, 1) for k, v in ce.items()})
    tree = evaluate(Params.from_nasa(), Exponential(BASE_RHO), False)["ce_by_alt"]
    print("Tree CE of cost ($k):", {k: round(-v, 1) for k, v in tree.items()})
    for a in ALTS:
        for b in ALTS:
            if a != b:
                f, s = dominance(sims[a], sims[b])
                if f or s:
                    print(f"{NAMES[a]} dominates {NAMES[b]}: first-order={f}, second-order={s}")
