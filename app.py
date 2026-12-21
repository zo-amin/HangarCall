"""Interactive dashboard for the aircraft predictive maintenance advisor.

Run:  streamlit run app.py
"""
import copy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from analysis import ALTS, COLOR, NAMES, _end_labels, _log_ticks
from da_core import Exponential
from pm_model import STATES, Params, _posterior, evaluate, micromorts_per_pax

st.set_page_config(page_title="Engine alert decision advisor", layout="wide")
st.title("Engine alert decision advisor")
st.caption("Decision analysis (Howard & Abbas, Foundations of Decision Analysis, Pearson 2016) on NASA C-MAPSS run-to-failure data. "
           "Money in $ thousands.")

# ---------------- inputs ----------------
with st.sidebar:
    st.header("Situation")
    strong = st.radio("Alert strength", ["Strong", "Weak"], index=1) == "Strong"
    rho = st.slider("Airline risk tolerance \u03c1 ($M)", 1, 300, 50) * 1000
    st.header("Costs ($k)")
    c_replace = st.slider("Engine change", 500, 3000, 1500, 50)
    c_aog = st.slider("Lost revenue while grounded", 0, 600, 150, 10)
    c_ifsd = st.slider("In-flight shutdown (diversion + damage)", 1000, 8000, 3500, 100)
    c_bore = st.slider("Borescope incl. delay", 10, 150, 55, 5)
    st.header("Safety and ethics (Ch. 34, 40)")
    p_serious = st.select_slider("P(serious event | shutdown)", [1e-5, 1e-4, 3e-4, 1e-3, 3e-3], value=1e-3)
    usd_mm = st.slider("Value per micromort ($)", 1, 50, 14)
    mm_limit = st.slider("Ethics cap: max micromorts per passenger", 1, 1000, 1000)
    st.header("Schedule")
    to_check = st.slider("Cycles to next scheduled check", 20, 100, 60, 5)
    bore_deg = st.slider("Borescope detection rate, Degraded engines", 0.3, 0.95, 0.60, 0.05)

p = Params.from_nasa(c_replace=c_replace, c_aog=c_aog, c_ifsd=c_ifsd, c_borescope=c_bore * 15 / 55,
                     c_borescope_delay=c_bore * 40 / 55, p_serious_given_ifsd=p_serious,
                     usd_per_micromort=usd_mm, cycles_to_check=to_check)
p.p_bore_distress = {**p.p_bore_distress, "Degraded": bore_deg}
curve = Exponential(rho)
res = evaluate(p, curve, strong)
_, belief = _posterior(p.prior, p.p_strong_alert, strong)
mm_fly = micromorts_per_pax(p, belief, to_check)
ce = {a: -v for a, v in res["ce_by_alt"].items()}
allowed = {a: v for a, v in ce.items() if not (a == "fly" and mm_fly > mm_limit)}
best = min(allowed, key=allowed.get)

eng_tab, pilot_tab, method_tab = st.tabs(["Engineering view", "Pilot view", "Method"])

with eng_tab:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Recommended action", NAMES[best])
    c2.metric("Certain-equivalent cost", f"${allowed[best]:,.0f}k")
    c3.metric("Value of a free borescope", f"${res['value_free_borescope']:,.0f}k")
    c4.metric("Value of clairvoyance on health", f"${res['voc_health']:,.0f}k")
    if best != min(ce, key=ce.get):
        st.warning(f"The ethics cap rules out flying to the check ({mm_fly:,.0f} micromorts per passenger).")

    left, right = st.columns(2)
    with left:
        st.subheader("Belief about engine health (Ch. 6, 20)")
        bel = pd.DataFrame({"before alert": p.prior, "after alert": belief}).T[list(STATES)]
        st.bar_chart(bel.T)
        st.caption("Tree reversal of the NASA-estimated alert accuracy.")
    with right:
        st.subheader("Certain-equivalent cost by first move")
        df = pd.DataFrame({"action": [NAMES[a] for a in ALTS], "CE cost ($k)": [round(ce[a]) for a in ALTS],
                           "allowed": ["yes" if a in allowed else "ruled out by ethics cap" for a in ALTS]})
        st.dataframe(df, hide_index=True, width="stretch")

    st.subheader("Where the answer flips: certain-equivalent cost vs. risk tolerance")
    rhos = np.geomspace(1000, 300000, 30)
    lines = {a: [-evaluate(p, Exponential(r), strong)["ce_by_alt"][a] for r in rhos] for a in ALTS}
    fig, ax = plt.subplots(figsize=(9, 3.6))
    shown = [a for a in ALTS if max(lines[a]) < 2 * min(lines["replace"])]
    for a in shown:
        ax.plot(rhos / 1000, lines[a], color=COLOR[a], lw=2)
    ax.axvline(rho / 1000, color="#666666", ls="--", lw=1)
    lo = min(min(lines[a]) for a in shown); hi = max(max(lines[a]) for a in shown)
    _end_labels(ax, rhos[-1] / 1000 * 1.06, [(NAMES[a], lines[a][-1]) for a in shown], (hi - lo) * 0.08 + 5)
    ax.set_xscale("log"); _log_ticks(ax); ax.set_xlim(1, 900)
    ax.set_xlabel("risk tolerance \u03c1 ($M)"); ax.set_ylabel("CE cost ($k), lower is better")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(color="#e6e6e6")
    st.pyplot(fig)

with pilot_tab:
    st.subheader("Why maintenance made this call")
    worst = max(belief, key=belief.get)
    st.markdown(f"""
- The engine health monitoring flagged a **{'strong' if strong else 'weak'} alert**.
- Based on {156} engines tracked to failure in NASA's data, an alert like this means the engine is
  **{belief['NearFailure']:.0%} likely to be near failure**, {belief['Degraded']:.0%} likely degraded,
  and {belief['Healthy']:.0%} likely healthy.
- If the aircraft kept flying to the next check, the added risk would be about
  **{mm_fly:,.0f} micromorts per passenger** (1 micromort = a one-in-a-million chance of death).
- Decision: **{NAMES[best]}.** {"The aircraft is held until the engine is changed." if best == "replace" else
  "A borescope inspection decides whether the engine stays on." if best == "borescope" else
  "The engine stays on with closer trend monitoring for the next 20 cycles; any worsening means removal." if best == "monitor"
  else "The engine stays on until the scheduled check."}
""")
    st.info("This view explains the maintenance decision in plain language for the flight crew. "
            "It does not replace the aircraft's approved maintenance program or the crew's authority.")

with method_tab:
    st.markdown("""
Chapters refer to Ronald A. Howard and Ali E. Abbas, *Foundations of Decision Analysis*, Global Edition (Pearson, 2016).

| Step | Method | Source in the textbook |
|---|---|---|
| Detector accuracy, prior, remaining life | Estimated from NASA C-MAPSS FD001+FD003 | Ch. 13 Basic Information Gathering; Ch. 15 Encoding a Probability Distribution; Ch. 20 Detectors with Multiple Indications |
| Belief update | Tree reversal | Ch. 6 Handling Uncertainty; Ch. 7 Relevance |
| Remaining life in the tree | 10-50-90 equal-areas shortcut | Ch. 35 Discretizing Continuous Probability Distributions |
| Choice | Certain equivalent with exponential u-curve | Ch. 9 The Party Problem; Ch. 10 Using a Value Measure; Ch. 11 Risk Attitude |
| Value of borescope / clairvoyance / waiting | Difference of certain equivalents | Ch. 13 Basic Information Gathering; Ch. 18 Valuing Information from Multiple Sources; Ch. 19 Options |
| Safety | Micromort value, ethics cap | Ch. 34 Decisions with a High Probability of Death; Ch. 40 Decisions and Ethics |
""")
