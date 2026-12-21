"""Builds and executes aircraft_pm_advisor.ipynb from the project modules."""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).parent
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
md("""# Aircraft Predictive Maintenance Advisor
*A decision analysis of what to do when an engine health alert fires.*

**Problem.** An airline's engine health monitoring flags an engine. Maintenance control must choose:
replace the engine now, run a borescope first, fly 20 cycles under closer monitoring, or fly to the
next scheduled check. The engine's true health is hidden.

**Objective.** Choose the action with the best certain equivalent of cost, with safety risk priced
through micromorts (Ch. 34), for an airline with risk tolerance ρ.

**Sources.** Methods: Ronald A. Howard and Ali E. Abbas, *Foundations of Decision Analysis*, Global Edition (Pearson, 2016), the textbook for USC ISE 562 Decision Analysis. Every "Ch." in this notebook refers to that book; the chapter key is below. Data: NASA C-MAPSS
turbofan run-to-failure simulations, FD001 + FD003 (Saxena et al., 2008). Cost and safety inputs are
labelled assumptions, and each one appears in the tornado diagram so its effect is visible.

**Chapter key** (Howard & Abbas, *Foundations of Decision Analysis*)

| Chapter | Title |
|---|---|
| 6 | Handling Uncertainty |
| 7 | Relevance |
| 9 | The Party Problem |
| 10 | Using a Value Measure |
| 11 | Risk Attitude |
| 12 | Sensitivity Analysis |
| 13 | Basic Information Gathering |
| 14 | Decision Diagrams |
| 15 | Encoding a Probability Distribution on a Measure |
| 17 | Framing a Decision |
| 18 | Valuing Information from Multiple Sources |
| 19 | Options |
| 20 | Detectors with Multiple Indications |
| 25 | Deterministic and Probabilistic Dominance |
| 34 | Decisions with a High Probability of Death |
| 35 | Discretizing Continuous Probability Distributions |
| 36 | Solving Decision Problems by Simulation |
| 37 | The Decision Analysis Cycle |
| 40 | Decisions and Ethics |"""),
code("""import json, pandas as pd
from IPython.display import Image, display
from da_core import Exponential, RiskNeutral
from pm_model import Params, evaluate, _posterior, p_fail_within, STATES
import analysis"""),
md("""## 0. Validation first
The engine is checked against problems with known answers before the case is run: the HW4 World Series
bet from the course homework (VoC = $75), the textbook's party problem for Kim (ρ = 72.13, Indoor CE = $45.83,
VoC ≈ $20) and Mary (risk-neutral VoC $17), the risk-tolerance assessment methods of Ch. 11, a tree
reversal example, plus checks on the case itself."""),
code("""!python -m pytest -q test_validation.py -p no:cacheprovider"""),
md("""## 1. Structure (Ch. 14, 17)
Decisions: **D1** (replace, borescope, monitor, fly) and **D2** (replace or fly, after new evidence).
Uncertainties: hidden health state *H* ∈ {Healthy, Degraded, NearFailure}, the alert strength, the
borescope finding, the monitoring trend, and remaining useful life (RUL). Value: total cost including
safety. The decision diagram is in the technical lead brief."""),
md("""## 2. Detectors estimated from NASA data (Ch. 13, 20)
A health index (HI) averages 10 degradation-sensitive sensors, each standardized against the engine's own
first 30 cycles. The alert is active when HI ≥ 0.8 and is **Strong** when HI ≥ 1.5. Health state comes
from the true RUL: NearFailure ≤ 30 cycles, Degraded ≤ 80, otherwise Healthy."""),
code("""display(Image('figures/1_degradation.png'))
est = json.load(open('data/estimates.json'))
pd.DataFrame({'prior {H|alert,&}': est['prior'], '{"Strong"|H,&}': est['p_strong_alert'],
              '{"Worsening"|H,&}': est['p_trend_worse'], 'RUL p10/p50/p90': est['rul_10_50_90'],
              'decision points': est['counts']}).round(3)"""),
md("""## 3. Bayesian update (Ch. 6, 7, 20)
Tree reversal gives the belief after the alert:

$$\\{H \\mid a,\\&\\} = \\frac{\\{a \\mid H,\\&\\}\\{H \\mid \\&\\}}{\\sum_h \\{a \\mid h,\\&\\}\\{h \\mid \\&\\}}$$

The borescope (assumed independent of the alert given *H*) updates it again in the same way."""),
code("""p = Params.from_nasa()
rows = {}
for label, strong in (('after Strong alert', True), ('after Weak alert', False)):
    pre, post = _posterior(p.prior, p.p_strong_alert, strong)
    rows[label] = post
    print(f'{{{label.split()[1]}|&}} = {pre:.3f}')
pd.DataFrame(rows).T.round(3)"""),
md("""## 4. Discretize remaining life (Ch. 35)
The tree uses the equal-areas shortcut: the 10th, 50th and 90th percentiles weighted 0.25, 0.5, 0.25.
The probability of failing before the scheduled check (60 cycles) follows from those three branches."""),
code("""pd.DataFrame({h: {'P(fail < 20 cycles)': p_fail_within(p, h, 20), 'P(fail < 60 cycles)': p_fail_within(p, h, 60)}
              for h in STATES}).T"""),
md("""## 5. Value model (Ch. 10, 34)
Costs in $k: engine change 1,500 + lost revenue 150; borescope 15 + delay 40; monitoring 10; in-flight
shutdown 3,500. Safety cost of a shutdown = P(serious | shutdown) × 10⁶ micromorts × 180 passengers ×
$13.7 per micromort."""),
code("""print(f'Safety cost per in-flight shutdown: ${p.c_safety:,.0f}k')"""),
md("""## 6–7. Roll back with the exponential u-curve (Ch. 9–11)
$u(x) = -e^{-x/\\rho}$, so $\\tilde{x} = -\\rho \\ln \\sum_i \\{x_i|\\&\\} e^{-x_i/\\rho}$. Here x = −cost."""),
code("""out = []
for name, curve in (('risk neutral', RiskNeutral()), ('small airline ρ=$5M', Exponential(5000)),
                    ('large airline ρ=$50M', Exponential(50000))):
    for strong in (True, False):
        r = evaluate(p, curve, strong)
        out.append({'decision maker': name, 'alert': 'Strong' if strong else 'Weak', 'best action': r['best'],
                    **{f'CE cost {a} ($k)': round(-v) for a, v in r['ce_by_alt'].items()}})
pd.DataFrame(out)"""),
md("""**Reading.** A Strong alert means replace, for everyone. After a Weak alert, the answer depends on
risk attitude: a risk-neutral airline monitors, a large airline borescopes, and a small risk-averse airline
replaces."""),
md("""## 8. Value of information and of waiting (Ch. 10, 13, 18, 19)
For a deltaperson each value is a difference of certain equivalents. The value of a free borescope can
never exceed the value of clairvoyance on *H*."""),
code("""pd.DataFrame([{ 'ρ ($M)': r/1000, **{k: round(v, 1) for k, v in evaluate(p, Exponential(r), False).items()
                 if k in ('value_free_borescope', 'voc_health', 'value_monitor_option')}}
              for r in (5000, 20000, 50000, 200000)])"""),
code("""display(Image('figures/3_voi_vs_rho.png'))"""),
md("""## 9. Sensitivity (Ch. 12)"""),
code("""display(Image('figures/2_ce_vs_rho_weak.png')); display(Image('figures/4_tornado.png'))"""),
md("""**Reading.** The best action after a Weak alert switches from *replace* to *borescope or monitor*
at about ρ ≈ $30M. The time to the next check and the engine change cost move the result most, and
several inputs flip the best action within their range."""),
md("""## 10. Monte Carlo and dominance (Ch. 25, 36)
The simulation samples the actual NASA remaining-life values instead of three branches."""),
code("""sims, ce = analysis.fig_monte_carlo()
tree = evaluate(p, Exponential(50000), False)['ce_by_alt']
display(pd.DataFrame({'tree CE cost ($k)': {a: round(-v) for a, v in tree.items()},
                      'simulated CE cost ($k)': {a: round(v) for a, v in ce.items()}}))
for a in sims:
    for b in sims:
        if a != b:
            f, s = analysis.dominance(sims[a], sims[b])
            if f or s: print(f'{a} dominates {b}: first-order={f}, second-order={s}')
display(Image('figures/5_monte_carlo_cdf.png'))"""),
md("""**Reading.** Replacing second-order dominates flying to the check, so every risk-averse airline
prefers replacing to flying on. No strategy dominates *replace now* outright, because borescope and
monitoring carry a small chance of a very expensive in-flight shutdown. The three-branch tree overstates
the risk of flying on compared with the empirical data, which is a known limit of coarse discretization
for threshold events (Ch. 35).

## Appraisal and next steps (Ch. 37)
- Replace the assumed borescope detection rates with published probability-of-detection data.
- Source the cost and safety inputs. They are the largest bars on the tornado diagram.
- Add the ethics guardrail (a micromort cap per flight, Ch. 40) as a hard constraint in the dashboard.
- Model the monitoring decision over several periods, not one."""),
]
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(HERE)}})
nbf.write(nb, HERE / "aircraft_pm_advisor.ipynb")
print("written")
