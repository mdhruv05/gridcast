# GridCast

How close can simple models get to NESO's day-ahead forecast of GB electricity demand?

NESO runs Great Britain's electricity system and publishes a demand forecast every day. I built four simple forecasts and compared them with NESO's over a full year.

NESO won, and it wasn't close: its average error was 3.03%. My best model, LightGBM, got to 5.65%.

Live page: https://gridcast-forecasting.streamlit.app/

![LightGBM forecast against NESO and actual demand](screenshot.png)

## Results

The test year is 1 December 2025 to 30 November 2026. Every forecast is scored on the same 17,310 half-hours.

| Forecast | MAPE (%) | MAE (MW) | RMSE (MW) | Bias (MW) |
|---|---|---|---|---|
| NESO | 3.03 | 756 | 1,028 | -29 |
| LightGBM | 5.65 | 1,382 | 1,865 | +84 |
| Chronos-2 | 6.24 | 1,572 | 2,136 | -67 |
| Smart naive | 7.73 | 1,935 | 2,654 | +39 |
| Seasonal naive | 8.36 | 2,127 | 2,903 | -43 |

A positive bias means the forecast was too high on average.

## The models

Seasonal naive copies the same time last week. Smart naive does the same, except on Wednesday to Friday, when it copies two days ago.

LightGBM uses demand from 2, 7 and 14 days ago, the calendar and a temperature forecast. It is trained once, on April 2021 to November 2025. Leaving temperature out made it worse (6.21%).

Chronos-2 is Amazon's pretrained time series model. I gave it past demand and nothing else, with no extra training.

All four only use what was known at 08:45 the day before.

## Running it

The page only reads the saved results, so it needs very little:

```
pip install -r requirements.txt
streamlit run app.py
```

To rebuild the results from scratch and run the tests (I used Python 3.14):

```
pip install -r requirements-build.txt
python run.py
pytest
```

## Limitations

- NESO usually published between about 09:30 and 11:00, so it had slightly more information than my 08:45 cut-off.
- 235 midnight demand values in NESO's data are wrong. I filled them in from the half-hours either side and left them out of the scoring.
- Temperature is a plain average of six cities, and about three weeks are missing around January 2024.
- I assume demand is known as soon as each half-hour ends. NESO may also have revised some figures since.
- It's only one test year.

## Credits

Supported by National Energy SO Open Data. Weather data by [Open-Meteo.com](https://open-meteo.com/).
