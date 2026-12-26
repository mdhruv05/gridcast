"""Read the saved results. Every function returns a plain dictionary."""
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).parent / "results"
MODELS = ["Seasonal naive", "Smart naive", "LightGBM", "Chronos-2", "NESO"]


def load_forecasts():
    """Saved half-hourly table in MW, indexed by UK time."""
    df = pd.read_csv(RESULTS / "forecasts.csv", index_col="time", parse_dates=True)
    return df.tz_convert("Europe/London")


def get_demand(date):
    """Actual GB electricity demand for one UK day.

    Args:
        date: the day as "YYYY-MM-DD", from 2025-11-24 to 2026-11-30.

    Returns:
        {"date", "unit", "demand": {half-hour start in UK time: MW},
         "estimated": [times where NESO's figure was wrong and has been filled in]}
        or {"error": message} if there is no data for that day.
    """
    df = load_forecasts()
    day = df[df.index.strftime("%Y-%m-%d") == date]
    if day.empty:
        return {"error": f"No demand saved for {date}. Use a date from 2025-11-24 to 2026-11-30."}
    times = day.index.map(lambda t: t.isoformat())
    return {
        "date": date,
        "unit": "MW",
        "demand": dict(zip(times, day["actual"].tolist())),
        "estimated": times[day["filled"]].tolist(),
    }


def get_forecast(model, date):
    """One model's day-ahead forecast of GB electricity demand for one UK day.

    Args:
        model: "Seasonal naive", "Smart naive", "LightGBM", "Chronos-2" or "NESO".
        date: the day as "YYYY-MM-DD", from 2025-12-01 to 2026-11-30.

    Returns:
        {"model", "date", "unit", "forecast": {half-hour start in UK time: MW}}
        or {"error": message} if the model or day is not available.
    """
    if model not in MODELS:
        return {"error": f"Unknown model {model}. Use one of: {', '.join(MODELS)}."}
    df = load_forecasts()
    day = df[df.index.strftime("%Y-%m-%d") == date]
    if day.empty or date < "2025-12-01":
        return {"error": f"No forecast saved for {date}. Use a date from 2025-12-01 to 2026-11-30."}
    times = day.index.map(lambda t: t.isoformat())
    return {"model": model, "date": date, "unit": "MW",
            "forecast": dict(zip(times, day[model].tolist()))}


def compare_models():
    """Compare all five forecasts over the full test year (1 Dec 2025 to 30 Nov 2026).

    Returns:
        {"half_hours_scored": number of half-hours every model was scored on,
         "ranking": {model: {"MAPE" in %, "MAE", "RMSE" and "bias" in MW}}}
        ordered from lowest (best) MAE to highest. Positive bias means forecasts were too high.
    """
    metrics = pd.read_csv(RESULTS / "metrics.csv", index_col="model")
    half_hours = int(metrics.pop("half_hours").iloc[0])
    return {"half_hours_scored": half_hours, "ranking": metrics.to_dict(orient="index")}


def get_champion():
    """The forecast with the lowest MAE, and the best one that isn't NESO's.

    Returns:
        {"champion", "champion_mae_mw", "best_own_model", "best_own_model_mae_mw"}
    """
    ranking = compare_models()["ranking"]
    champion = list(ranking)[0]
    best_own = [model for model in ranking if model != "NESO"][0]
    return {
        "champion": champion,
        "champion_mae_mw": ranking[champion]["MAE"],
        "best_own_model": best_own,
        "best_own_model_mae_mw": ranking[best_own]["MAE"],
    }
