"""Forecast glucose 30 minutes ahead from CGM data, and judge forecasts the way clinicians do.

Models are trained on each patient's first 5 days and tested on the last 2.
Beyond RMSE, forecasts are scored with the Clarke Error Grid, the standard
clinical tool for whether a glucose error would lead to a wrong treatment
decision, and on how well they warn of hypoglycaemia (< 70 mg/dL) in advance.

Run:  python src/simulate.py   (once, to create data/cgm.csv)
      python src/forecast.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.dates

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

STEP_MIN = 3                       # CGM sample every 3 minutes
HORIZON = 30 // STEP_MIN           # predict 30 minutes ahead
LAGS = 12                          # use the last 36 minutes of CGM
HYPO = 70.0                        # mg/dL
TRAIN_DAYS = 5


# ---------------------------------------------------------------- features
def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-patient lagged CGM, rate of change, and recent carbs and insulin."""
    out = []
    for _, g in df.groupby("patient", sort=False):
        g = g.sort_values("Time").copy()
        for k in range(LAGS):
            g[f"cgm_lag{k}"] = g["CGM"].shift(k)
        g["slope_15m"] = (g["CGM"] - g["CGM"].shift(5)) / 15
        g["accel"] = g["CGM"].diff().diff()
        # carbs / insulin logged in the last 60 and 120 minutes (from pump / meal log)
        for w in (20, 40):
            g[f"cho_{w * STEP_MIN}m"] = g["CHO"].rolling(w, min_periods=1).sum()
            g[f"ins_{w * STEP_MIN}m"] = g["insulin"].rolling(w, min_periods=1).sum()
        g["hour_sin"] = np.sin(2 * np.pi * g["Time"].dt.hour / 24)
        g["hour_cos"] = np.cos(2 * np.pi * g["Time"].dt.hour / 24)
        g["target"] = g["CGM"].shift(-HORIZON)
        g["day"] = (g["Time"] - g["Time"].min()).dt.days
        out.append(g)
    return pd.concat(out).dropna()


FEATURES = None  # filled in main()


# ---------------------------------------------------------------- Clarke Error Grid
def clarke_zone(ref: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Clarke Error Grid zone (A-E) for each (reference, prediction) pair, mg/dL.

    A: clinically accurate.  B: benign error.  C: overcorrection.
    D: dangerous failure to detect.  E: erroneous treatment (hypo treated as hyper or vice versa).
    """
    zones = np.empty(len(ref), dtype="<U1")
    for i, (r, p) in enumerate(zip(ref, pred)):
        if (r <= 70 and p <= 70) or (0.8 * r <= p <= 1.2 * r):
            zones[i] = "A"
        elif (r >= 180 and p <= 70) or (r <= 70 and p >= 180):
            zones[i] = "E"
        elif (70 <= r <= 290 and p >= r + 110) or (130 <= r <= 180 and p <= (7 / 5) * r - 182):
            zones[i] = "C"
        elif (r >= 240 and 70 <= p <= 180) or (r <= 175 / 3 and 70 <= p <= 180) or \
             (175 / 3 <= r <= 70 and p >= (6 / 5) * r):
            zones[i] = "D"
        else:
            zones[i] = "B"
    return zones


# ---------------------------------------------------------------- evaluation
def evaluate(name, y_true, y_pred, current):
    err = y_pred - y_true
    zones = clarke_zone(y_true, y_pred)
    true_hypo = y_true < HYPO
    alarm = y_pred < HYPO
    onset = true_hypo & (current >= HYPO)   # glucose is fine now, but will be low in 30 min
    return {
        "model": name,
        "RMSE (mg/dL)": np.sqrt(np.mean(err ** 2)),
        "MAE (mg/dL)": np.mean(np.abs(err)),
        "Clarke A (%)": 100 * np.mean(zones == "A"),
        "Clarke A+B (%)": 100 * np.mean(np.isin(zones, ["A", "B"])),
        "Clarke D+E (%)": 100 * np.mean(np.isin(zones, ["D", "E"])),
        "hypo sensitivity (%)": 100 * (alarm & true_hypo).sum() / max(true_hypo.sum(), 1),
        "hypo precision (%)": 100 * (alarm & true_hypo).sum() / max(alarm.sum(), 1),
        "early warning of new lows (%)": 100 * (alarm & onset).sum() / max(onset.sum(), 1),
    }


def plot_clarke(ax, ref, pred, title):
    ax.scatter(ref, pred, s=3, alpha=0.25, color="tab:blue", edgecolor="none")
    lim = 400
    ax.plot([0, lim], [0, lim], "k:", lw=0.8)
    # zone boundaries
    ax.plot([0, 175 / 3], [70, 70], "k-", lw=0.8)
    ax.plot([175 / 3, 400 / 1.2], [70, 400], "k-", lw=0.8)
    ax.plot([70, 70], [84, lim], "k-", lw=0.8)
    ax.plot([0, 70], [180, 180], "k-", lw=0.8)
    ax.plot([70, 290], [180, lim], "k-", lw=0.8)
    ax.plot([70, 70], [0, 56], "k-", lw=0.8)
    ax.plot([70, 400], [56, 320], "k-", lw=0.8)
    ax.plot([180, 180], [0, 70], "k-", lw=0.8)
    ax.plot([180, lim], [70, 70], "k-", lw=0.8)
    ax.plot([240, 240], [70, 180], "k-", lw=0.8)
    ax.plot([240, lim], [180, 180], "k-", lw=0.8)
    ax.plot([130, 180], [0, 70], "k-", lw=0.8)
    for txt, xy in {"A": (30, 15), "B": (370, 260), "B ": (280, 370), "C": (160, 370),
                    "C ": (160, 15), "D": (30, 140), "D ": (370, 120), "E": (30, 370),
                    "E ": (370, 15)}.items():
        ax.text(*xy, txt.strip(), fontsize=12, fontweight="bold", color="gray")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("actual glucose in 30 min (mg/dL)")
    ax.set_ylabel("predicted (mg/dL)")
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal")


# ---------------------------------------------------------------- main
def main():
    df = pd.read_csv(ROOT / "data" / "cgm.csv", parse_dates=["Time"])
    data = make_features(df)
    feats = [c for c in data.columns
             if c.startswith(("cgm_lag", "slope", "accel", "cho_", "ins_", "hour_"))]
    train, test = data[data["day"] < TRAIN_DAYS], data[data["day"] >= TRAIN_DAYS]
    print(f"{df['patient'].nunique()} virtual patients, {len(df)} CGM readings")
    print(f"train: {len(train)} windows (days 1-{TRAIN_DAYS}), test: {len(test)} windows "
          f"(days {TRAIN_DAYS + 1}-{int(data['day'].max()) + 1})")
    print(f"hypoglycaemic readings (<{HYPO:.0f} mg/dL) in test targets: "
          f"{(test['target'] < HYPO).mean():.1%}\n")

    y_test = test["target"].values
    preds = {}
    preds["Persistence (glucose stays the same)"] = test["cgm_lag0"].values
    preds["Linear trend extrapolation"] = (test["cgm_lag0"] + test["slope_15m"] * 30).values

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(train[feats], train["target"])
    preds["Ridge regression"] = ridge.predict(test[feats])

    gbm = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                        l2_regularization=1.0, random_state=0)
    gbm.fit(train[feats], train["target"])
    preds["Gradient boosting"] = gbm.predict(test[feats])

    cur = test["cgm_lag0"].values
    res = pd.DataFrame([evaluate(n, y_test, p, cur) for n, p in preds.items()]).set_index("model")
    with pd.option_context("display.width", 200, "display.precision", 1):
        print(res.to_string())
    print()

    # Does knowing about meals and insulin help? (ablation)
    cgm_only = [f for f in feats if not f.startswith(("cho_", "ins_"))]
    gbm_c = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=0)
    gbm_c.fit(train[cgm_only], train["target"])
    r = evaluate("GBM, CGM only", y_test, gbm_c.predict(test[cgm_only]), cur)
    print(f"Ablation - gradient boosting without meal/insulin features: "
          f"RMSE {r['RMSE (mg/dL)']:.1f}, early warning of new lows {r['early warning of new lows (%)']:.1f}%")
    onset = (y_test < HYPO) & (cur >= HYPO)
    print(f"New-low events in test set (fine now, low in 30 min): {onset.sum()}\n")

    # Alarm threshold trade-off: alarm when forecast drops below a threshold
    print("Gradient boosting alarm threshold trade-off:")
    for thr in (70, 75, 80, 85, 90):
        alarm = preds["Gradient boosting"] < thr
        sens = 100 * (alarm & (y_test < HYPO)).sum() / (y_test < HYPO).sum()
        early = 100 * (alarm & onset).sum() / onset.sum()
        prec = 100 * (alarm & (y_test < HYPO)).sum() / max(alarm.sum(), 1)
        print(f"  alarm if forecast < {thr} mg/dL: catches {sens:5.1f}% of lows, "
              f"{early:5.1f}% of new lows early, {prec:5.1f}% of alarms are real")

    # Figure 1: Clarke grids
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5))
    plot_clarke(axes[0], y_test, preds["Linear trend extrapolation"], "Linear trend extrapolation")
    plot_clarke(axes[1], y_test, preds["Gradient boosting"], "Gradient boosting")
    fig.suptitle("Clarke Error Grid, 30-minute-ahead forecasts on held-out days")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "clarke_error_grid.png", dpi=150)

    # Figure 2: one day of forecasts for one patient
    # pick the patient and held-out day with the most low readings
    t = test.assign(low=(test["target"] < HYPO))
    p0, d0 = t.groupby(["patient", "day"])["low"].sum().idxmax()
    m = (test["patient"] == p0).values
    day = test.loc[m, "Time"] + pd.Timedelta(minutes=30)
    first_day = (test.loc[m, "day"] == d0).values
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.axhspan(0, HYPO, color="tab:red", alpha=0.08, label="hypoglycaemia")
    ax.axhspan(HYPO, 180, color="tab:green", alpha=0.06, label="target range 70-180")
    ax.plot(day[first_day], y_test[m][first_day], "k-", lw=1.5, label="actual CGM")
    ax.plot(day[first_day], preds["Gradient boosting"][m][first_day], "-", color="tab:blue",
            lw=1.2, label="gradient boosting forecast (made 30 min earlier)")
    ax.plot(day[first_day], preds["Persistence (glucose stays the same)"][m][first_day], "--",
            color="tab:gray", lw=1, label="persistence baseline")
    ax.axhline(80, color="tab:red", ls=":", lw=1, label="alarm threshold (80 mg/dL)")
    ax.set_ylabel("glucose (mg/dL)")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
    ax.set_title(f"30-minute-ahead forecasts, virtual patient {p0}, held-out day")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "forecast_example.png", dpi=150)


if __name__ == "__main__":
    main()
