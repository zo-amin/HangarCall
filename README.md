# HangarCall: Aircraft Engine Maintenance Decision Advisor

A decision analysis of what to do when an engine health alert fires: **replace now**, **borescope first**,
**monitor for 20 cycles**, or **fly to the next scheduled check**. Methods follow Ronald A. Howard and Ali E. Abbas, *Foundations of Decision Analysis*, Global Edition (Pearson, 2016), the textbook for USC ISE 562 Decision Analysis. Data: NASA C-MAPSS turbofan run-to-failure simulations
(FD001 + FD003; Saxena et al., 2008, NASA Ames Prognostics Data Repository).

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
