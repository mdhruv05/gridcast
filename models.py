"""One function per forecast. Each only uses demand known at 08:45 the day before."""
import holidays
import lightgbm as lgb
import numpy as np
import pandas as pd

from data import TZ


def last_known(day):
    """Start of the last half-hour of demand known when forecasting `day`: 08:00 the day before."""
    return (pd.Timestamp(day) - pd.Timedelta(days=1) + pd.Timedelta(hours=8)).tz_localize(TZ)


def days_ago(demand, days):
    """Demand at the same UK clock time, `days` days earlier."""
    earlier = demand.index.tz_convert(TZ).tz_localize(None) - pd.Timedelta(days=days)
    # When the clocks change, a UK time can happen twice (use the first) or never (use the next).
    earlier = earlier.tz_localize(TZ, ambiguous=np.ones(len(earlier), dtype=bool),
                                  nonexistent="shift_forward")
    return pd.Series(demand.reindex(earlier.tz_convert("UTC")).to_numpy(), index=demand.index)


def seasonal_naive(demand):
    """Same time last week."""
    return days_ago(demand, 7)


def smart_naive(demand):
    """Wednesday to Friday: same time two days ago. Other days: same time last week."""
    wed_to_fri = demand.index.tz_convert(TZ).day_of_week.isin([2, 3, 4])
    return days_ago(demand, 2).where(wed_to_fri, days_ago(demand, 7))


def lightgbm(demand, filled, temperature, first_test_day):
    """Decision trees trained once, on everything known before the first test forecast."""
    local = demand.index.tz_convert(TZ)
    bank_holidays = holidays.UnitedKingdom(subdiv="ENG", years=range(2021, 2027))
    features = pd.DataFrame({
        "demand_2_days_ago": days_ago(demand, 2),
        "demand_7_days_ago": days_ago(demand, 7),
        "demand_14_days_ago": days_ago(demand, 14),
        "half_hour": local.hour * 2 + local.minute // 30,
        "weekday": local.day_of_week,
        "day_of_year": local.day_of_year,
        "bank_holiday": [int(day in bank_holidays) for day in local.date],
        "temperature": temperature,
    }, index=demand.index)
    train = (demand.index <= last_known(first_test_day)) & ~filled
    model = lgb.train({"objective": "regression", "verbosity": -1},
                      lgb.Dataset(features[train], demand[train]))
    return pd.Series(model.predict(features), index=demand.index)


def chronos(demand, days):
    """Chronos-2, a pretrained time series model, used as it comes (zero-shot)."""
    from chronos import Chronos2Pipeline  # slow to import, so only when needed

    histories = []
    for day in days:
        history = demand[:last_known(day)].tail(2048)
        histories.append(pd.DataFrame({"item_id": str(day.date()), "target": history.to_numpy(),
                                       "timestamp": history.index.tz_localize(None)}))
    pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    result = pipeline.predict_df(pd.concat(histories), prediction_length=82)

    # The 82 steps start at 08:30 the day before, so keep only the target day.
    times = pd.DatetimeIndex(result["timestamp"]).tz_localize("UTC")
    on_target_day = times.tz_convert(TZ).strftime("%Y-%m-%d") == result["item_id"]
    return pd.Series(result["predictions"].to_numpy(), index=times)[on_target_day.to_numpy()]
