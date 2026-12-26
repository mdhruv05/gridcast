"""Download and clean GB demand (NESO) and temperature forecasts (Open-Meteo)."""
import pandas as pd
import requests

RESOURCE_ID = "08e41551-80f8-4e28-a416-ea473a695db9"
NESO_URL = "https://api.neso.energy/api/3/action/datastore_search_sql"
WEATHER_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
TZ = "Europe/London"
HALF_HOUR = pd.Timedelta(minutes=30)
START, END = "2021-04-01", "2026-11-30"

CITIES = {  # latitude, longitude
    "London": (51.51, -0.13),
    "Birmingham": (52.48, -1.90),
    "Manchester": (53.48, -2.24),
    "Leeds": (53.80, -1.55),
    "Bristol": (51.45, -2.59),
    "Glasgow": (55.86, -4.25),
}


def get_neso():
    """Raw NESO table: one row per half-hour with actual demand and NESO's forecast."""
    sql = f"""SELECT * FROM "{RESOURCE_ID}"
              WHERE "Date" BETWEEN '{START}' AND '{END}' ORDER BY "_id" """
    r = requests.get(NESO_URL, params={"sql": sql}, timeout=300)
    r.raise_for_status()
    return pd.DataFrame(r.json()["result"]["records"])


def get_temperature():
    """Average temperature of six cities, as forecast two days ahead (hourly, UTC)."""
    r = requests.get(WEATHER_URL, timeout=300, params={
        "latitude": ",".join(str(lat) for lat, lon in CITIES.values()),
        "longitude": ",".join(str(lon) for lat, lon in CITIES.values()),
        "hourly": "temperature_2m_previous_day2",
        "models": "gfs_seamless",
        "start_date": START, "end_date": END, "timezone": "GMT",
    })
    r.raise_for_status()
    hourly = [city["hourly"] for city in r.json()]
    cities = pd.DataFrame([h["temperature_2m_previous_day2"] for h in hourly], dtype="float64")
    return pd.Series(cities.mean().to_numpy(), index=pd.to_datetime(hourly[0]["time"], utc=True))


def clean_demand(raw):
    """One row per half-hour in UTC, with wrong demand values blanked, filled and flagged."""
    # Start of each half-hour. Counting from UK midnight in UTC handles clock changes.
    midnight = pd.to_datetime(raw["Date"]).dt.tz_localize(TZ).dt.tz_convert("UTC")
    start = midnight + (raw["Settlement_Period"].astype(int) - 1) * HALF_HOUR
    df = pd.DataFrame({
        "time": start,
        "actual": raw["TRIAD_Avoidance_Corrected_Demand_Outturn"].astype(float),
        "NESO": raw["Demand_Forecast"].astype(float),
    })

    # Datetime should be the end of the half-hour in UK time. If not, the demand is wrong.
    expected_end = (start + HALF_HOUR).dt.tz_convert(TZ).dt.tz_localize(None)
    df.loc[pd.to_datetime(raw["Datetime"]) != expected_end, "actual"] = float("nan")

    # Put every half-hour in order. The few that NESO left out become blank rows.
    df = df.drop_duplicates("time").set_index("time").sort_index().asfreq("30min")

    # Flag the blanks (never scored), then fill them from the half-hours either side.
    df["filled"] = df["actual"].isna()
    df["actual"] = df["actual"].interpolate(limit=2)
    return df


def load_history():
    """Clean demand, NESO's forecast and temperature in one table."""
    df = clean_demand(get_neso())
    df["temperature"] = get_temperature().resample("30min").interpolate(limit=1).reindex(df.index)
    return df
