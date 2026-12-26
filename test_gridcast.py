import numpy as np
import pandas as pd

import models
from data import TZ, clean_demand


def test_bad_midnights_are_blanked_filled_and_flagged():
    raw = pd.DataFrame({
        "Date": ["2026-06-01", "2026-06-01", "2026-06-02"],
        "Settlement_Period": [47, 48, 1],
        # The middle row should end at 00:00, but says 01:00.
        "Datetime": ["2026-06-01T23:30:00", "2026-06-02T01:00:00", "2026-06-02T00:30:00"],
        "TRIAD_Avoidance_Corrected_Demand_Outturn": [20000, 99999, 22000],
        "Demand_Forecast": [20000, 21000, 22000],
    })
    df = clean_demand(raw)
    assert df["filled"].tolist() == [False, True, False]
    assert df["actual"].tolist() == [20000, 21000, 22000]


def test_demand_after_the_cutoff_never_changes_a_forecast():
    day = pd.Timestamp("2025-12-03")  # a Wednesday, so smart naive looks back two days
    index = pd.date_range("2025-09-01", "2025-12-04", freq="30min", tz=TZ, inclusive="left").tz_convert("UTC")
    random = np.random.default_rng(0)
    demand = pd.Series(random.uniform(20000, 40000, len(index)), index=index)
    temperature = pd.Series(random.uniform(0, 15, len(index)), index=index)
    filled = pd.Series(False, index=index)

    def forecasts(demand):
        target = index[index.tz_convert(TZ).date == day.date()]
        return pd.DataFrame({
            "Seasonal naive": models.seasonal_naive(demand),
            "Smart naive": models.smart_naive(demand),
            "LightGBM": models.lightgbm(demand, filled, temperature, day),
            "Chronos-2": models.chronos(demand, [day]),
        }).loc[target]

    changed = demand.copy()
    changed[index >= pd.Timestamp("2025-12-02 08:30", tz=TZ)] = 1  # everything after the cut-off
    before = forecasts(demand)
    assert len(before) == 48 and before.notna().all().all()
    pd.testing.assert_frame_equal(before, forecasts(changed))
