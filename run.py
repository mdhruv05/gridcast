"""Download the data, make every forecast, score them and save to results/."""
from pathlib import Path

import pandas as pd

import models
from data import TZ, load_history

TEST_DAYS = pd.date_range("2025-12-01", "2026-11-30")
MODELS = ["Seasonal naive", "Smart naive", "LightGBM", "Chronos-2", "NESO"]


def score(actual, forecast):
    """MAPE in %, the rest in MW. Positive bias means the forecast was too high."""
    error = forecast - actual
    return {
        "MAPE": (error.abs() / actual).mean() * 100,
        "MAE": error.abs().mean(),
        "RMSE": (error ** 2).mean() ** 0.5,
        "bias": error.mean(),
    }


def main():
    df = load_history()
    demand = df["actual"]
    df["Seasonal naive"] = models.seasonal_naive(demand)
    df["Smart naive"] = models.smart_naive(demand)
    df["LightGBM"] = models.lightgbm(demand, df["filled"], df["temperature"], TEST_DAYS[0])
    df["Chronos-2"] = models.chronos(demand, TEST_DAYS)

    # Score every model on the same half-hours: the test year, minus filled demand.
    test = df[df.index >= TEST_DAYS[0].tz_localize(TZ)]
    assert test[MODELS].notna().all().all(), "a forecast is missing"
    scored = test[~test["filled"]]
    metrics = pd.DataFrame({m: score(scored["actual"], scored[m]) for m in MODELS}).T
    metrics["half_hours"] = len(scored)
    metrics = metrics.sort_values("MAE").rename_axis("model").round(2)

    # Save the test year, plus the 7 days before it for the graphs.
    saved = df[df.index >= (TEST_DAYS[0] - pd.Timedelta(days=7)).tz_localize(TZ)]
    Path("results").mkdir(exist_ok=True)
    metrics.to_csv("results/metrics.csv")
    saved[["actual", "filled"] + MODELS].round(0).to_csv("results/forecasts.csv")
    print(metrics)


if __name__ == "__main__":
    main()
