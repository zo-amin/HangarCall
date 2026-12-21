# HangarCall: Aircraft Engine Maintenance Decision Advisor

**When an engine health alert fires, should the aircraft go to the hangar or keep flying?** HangarCall answers that with decision analysis on NASA turbofan run-to-failure data, weighing cost, downtime, and passenger safety.

[Interactive dashboard](https://claude.ai/artifact/Gd5vrFWyDjbrNcjrsgLish) · [One-page decision memo](https://claude.ai/artifact/HvCtU9buRTWM7wSeQCizwD) · [Full analysis notebook](aircraft_pm_advisor.ipynb)

## The problem
Engine monitoring flags engines that are wearing out, but an alert doesn't say how close the engine is to failure. Replacing too early wastes about $1.5M per engine. Flying too long risks an in-flight shutdown, costing about $3.5M plus a small chance of harm to passengers. Maintenance teams have four options:

| Option | What happens |
|---|---|
| Replace now | Swap the engine at the next stop |
| Borescope first | Inspect inside the engine ($55K with delay), then decide |
| Monitor 20 cycles | Keep flying while watching the trend, then decide |
| Fly to next check | Continue as normal for about 60 cycles |

## The recommendation
- **Strong alert: replace now.** About half of these engines (49%) are within 30 cycles of failure.
- **Weak alert: borescope first** for operators with a risk tolerance above about $30M. Smaller, more cautious operators should replace.
- **Never fly to the next check after an alert.** The risk per passenger is 400 to 830 micromorts, far above a 1-micromort safety cap.

![Risk-adjusted cost of each option after a weak alert, across risk tolerance](figures/2_ce_vs_rho_weak.png)

![Tornado diagram: time to the next check and engine change cost drive the decision](figures/4_tornado.png)

## How it works
1. **Learn from real engines.** Built a health index from 10 sensors across 156 NASA turbofan engines (2,945 alert points) to estimate how often alerts are right and how much life is left.
2. **Update beliefs after an alert.** Bayesian updating turns "strong" or "weak" alert into probabilities of healthy, degraded, or near failure.
3. **Price risk.** An exponential utility curve converts uncertain costs into a certain equivalent, so a cautious airline and a risk-neutral one can each see their best choice.
4. **Value information.** Computes whether a borescope inspection or waiting 20 cycles is worth paying for.
5. **Stress-test.** Sensitivity (tornado) analysis, Monte Carlo simulation on the real failure times, and stochastic dominance checks.
6. **Guard safety.** An ethics cap on passenger risk rules out options no matter how cheap they are.
7. **Validate.** 13 automated tests reproduce textbook and homework answers before trusting the model.

## Built with
Python (pandas, NumPy, SciPy, matplotlib, pytest, Streamlit), JavaScript (browser dashboard), Jupyter.

## Sources
- **Data:** A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation," PHM 2008. NASA C-MAPSS turbofan dataset, subsets FD001 and FD003, NASA Ames Prognostics Data Repository.
- **Method:** Ronald A. Howard and Ali E. Abbas, *Foundations of Decision Analysis*, Global Edition (Pearson, 2016), the textbook for USC ISE 562 Decision Analysis.

Cost and safety inputs are illustrative assumptions. Every one of them is a slider in the dashboard and appears in the tornado diagram.

## Textbook chapters used
Chapter numbers in the code, notebook and dashboard refer to Howard & Abbas.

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
| 40 | Decisions and Ethics |

## Files
| File | What it is |
|---|---|
| `aircraft_pm_advisor.ipynb` | The full analysis, executed, with every step and chart |
| `app.py` | Interactive dashboard (engineering view, pilot view, method) |
| `da_core.py` | Decision-analysis engine: u-curves, certain equivalents, rollback, tree reversal, VoI |
| `pm_model.py` | The maintenance decision tree |
| `estimate_from_nasa.py` | Estimates alert/trend accuracy and remaining life from the NASA data |
| `analysis.py` | Charts (tornado, breakeven, VoI, Monte Carlo, dominance) into `figures/` |
| `test_validation.py` | 13 checks: a course homework problem (World Series bet), the textbook's party problem (Ch. 9-11), and the case |
| `data/` | NASA training files and the derived `estimates.json` |

## Run
```
pip install -r requirements.txt
python -m pytest -q test_validation.py   # validate
python estimate_from_nasa.py             # rebuild estimates from NASA data
python analysis.py                       # charts
python build_notebook.py                 # rebuild the notebook
streamlit run app.py                     # dashboard
```

Cost and safety inputs are illustrative assumptions and are exposed as sliders and in the tornado diagram.
