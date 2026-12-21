"""Estimate the evidence model from NASA's turbofan run-to-failure data (C-MAPSS, FD001 + FD003).

Source: A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for Aircraft
Engine Run-to-Failure Simulation", PHM 2008. NASA Ames Prognostics Data Repository.

Pipeline (each step is a stated modelling choice, not a fact from the data):
 1. Health index (HI): mean of the standardized degradation-sensitive sensors, each measured
    against that engine's own first 30 cycles (so every engine starts near 0), 10-cycle rolling mean.
 2. Alert: the monitoring system is "in alert" whenever HI >= ALERT_T. Decision points are
    sampled every 5 cycles while in alert (one engine contributes several, correlated, points).
 3. Alert strength: "Strong" if HI >= STRONG_T, else "Weak".
 4. True health state from the known remaining useful life (RUL) in this run-to-failure data:
    NearFailure if RUL <= 30, Degraded if 30 < RUL <= 80, Healthy otherwise.
 5. Monitoring trend: "Worsening" if HI rises by >= TREND_T over the next MONITOR cycles.
 6. Prior {H|alert,&}, likelihoods {"Strong"|H,&} and {"Worsening"|H,&} (Laplace-smoothed),
    and the RUL 10-50-90 percentiles per state.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
COLS = ["unit", "cycle", "set1", "set2", "set3"] + [f"s{i}" for i in range(1, 22)]
# sensors that trend with degradation in FD001/FD003; sign makes "up = worse"
SENSORS = {"s2": 1, "s3": 1, "s4": 1, "s7": -1, "s11": 1, "s12": -1, "s15": 1, "s17": 1,
           "s20": -1, "s21": -1}
BASELINE, ROLL, SLOPE_WIN = 30, 10, 15
ALERT_T, STRONG_T, SAMPLE_EVERY = 0.8, 1.5, 5
MONITOR, TREND_T = 20, 0.818
STATE_BOUNDS = (30, 80)   # RUL <= 30 NearFailure, <= 80 Degraded, else Healthy
STATES = ("Healthy", "Degraded", "NearFailure")


def load() -> pd.DataFrame:
    frames = []
    for i, name in enumerate(("train_FD001.txt", "train_FD003.txt")):
        df = pd.read_csv(HERE / "data" / name, sep=r"\s+", header=None, names=COLS)
        df["unit"] = df["unit"] + 1000 * i          # keep units distinct across files
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["rul"] = df.groupby("unit")["cycle"].transform("max") - df["cycle"]
    return df


def health_index(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for _, g in df.groupby("unit"):
        base = g.head(BASELINE)
        z = [(g[s] - base[s].mean()) / (base[s].std() + 1e-9) * sign for s, sign in SENSORS.items()]
        g = g.copy()
        g["hi"] = pd.concat(z, axis=1).mean(axis=1).rolling(ROLL, min_periods=1).mean()
        g["slope"] = g["hi"].diff(SLOPE_WIN) / SLOPE_WIN
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def state_of(rul: float) -> str:
    near, deg = STATE_BOUNDS
    return "NearFailure" if rul <= near else ("Degraded" if rul <= deg else "Healthy")


def decision_points(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hi_fwd"] = df.groupby("unit")["hi"].shift(-MONITOR) - df["hi"]
    pts = df[(df.cycle > BASELINE) & (df.hi >= ALERT_T) & (df.cycle % SAMPLE_EVERY == 0)].copy()
    pts["state"] = pts.rul.apply(state_of)
    pts["strong"] = pts.hi >= STRONG_T
    pts["worse"] = np.where(pts.hi_fwd.notna(), pts.hi_fwd >= TREND_T, np.nan)
    return pts[["unit", "cycle", "rul", "hi", "hi_fwd", "state", "strong", "worse"]]


def _smoothed(k, n):
    return (k + 1) / (n + 2)     # Laplace smoothing keeps probabilities off 0 and 1


def estimate(pts: pd.DataFrame) -> dict:
    n = len(pts)
    prior = {h: float((pts.state == h).sum() / n) for h in STATES}
    strong, worse, rul, counts = {}, {}, {}, {}
    for h in STATES:
        sub = pts[pts.state == h]
        counts[h] = int(len(sub))
        strong[h] = _smoothed(int(sub.strong.sum()), len(sub))
        w = sub.worse.dropna()
        worse[h] = _smoothed(int(w.sum()), len(w))
        rul[h] = [float(x) for x in np.percentile(sub.rul, [10, 50, 90])]
    return {"n_decision_points": n, "n_engines": int(pts.unit.nunique()), "counts": counts,
            "prior": prior, "p_strong_alert": strong, "p_trend_worse": worse, "rul_10_50_90": rul,
            "settings": {"ALERT_T": ALERT_T, "STRONG_T": STRONG_T, "STATE_BOUNDS": STATE_BOUNDS,
                         "MONITOR": MONITOR, "TREND_T": TREND_T},
            "source": "NASA C-MAPSS FD001+FD003 training data (Saxena et al., 2008)"}


if __name__ == "__main__":
    df = health_index(load())
    pts = decision_points(df)
    est = estimate(pts)
    print(json.dumps(est, indent=2))
    pts.to_csv(HERE / "data" / "decision_points.csv", index=False)
    df[["unit", "cycle", "rul", "hi"]].to_csv(HERE / "data" / "health_index.csv", index=False)
    (HERE / "data" / "estimates.json").write_text(json.dumps(est, indent=2))
