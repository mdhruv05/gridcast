"""The GridCast page. It only reads saved results."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from tools import MODELS, compare_models, get_champion, load_forecasts

SPLIT = pd.Timestamp("2025-12-01")
ABOUT = {
    "Seasonal naive": "The simplest guess: demand will be the same as this time last week.",
    "Smart naive": "Same idea, but Wednesday to Friday copy two days ago instead of last week.",
    "LightGBM": "Decision trees trained on past demand, the calendar and a temperature forecast.",
    "Chronos-2": "Amazon's pretrained time series model. It only sees past demand, and I didn't train it any further.",
    "NESO": "The official forecast, and the one to beat.",
}


def draw_graph(model, df):
    """7 days of history, then 7 days of test, in GW and UK time."""
    df = df.tz_localize(None)  # keep the UK clock time on the axis
    df = df[df.index < SPLIT + pd.Timedelta(days=7)] / 1000
    test = df[df.index >= SPLIT]

    fig = go.Figure()
    fig.add_scatter(x=df.index, y=df["actual"], name="Actual", line=dict(color="#257de0", width=4))
    fig.add_scatter(x=test.index, y=test["NESO"], name="NESO", line=dict(color="#00a888", width=2))
    if model != "NESO":
        fig.add_scatter(x=test.index, y=test[model], name=model, line=dict(color="#f47230", width=2))

    fig.add_vline(x=SPLIT, line_dash="dash", line_color="gray")
    fig.add_annotation(x=SPLIT, y=1.06, yref="paper", text="Training", showarrow=False, xanchor="right", xshift=-8)
    fig.add_annotation(x=SPLIT, y=1.06, yref="paper", text="Testing", showarrow=False, xanchor="left", xshift=8)
    fig.update_traces(hovertemplate="%{y:.1f} GW")
    fig.update_layout(title=f"{model}: forecast and actual demand", hovermode="x unified",
                      xaxis_title="UK time", yaxis_title="Demand (GW)", legend=dict(orientation="h", y=-0.25),
                      xaxis_tickformat="%d %b", xaxis_hoverformat="%a %d %b, %H:%M")
    return fig


st.set_page_config(page_title="GridCast")
forecasts = load_forecasts()
comparison = compare_models()
champion = get_champion()
metrics = pd.DataFrame(comparison["ranking"]).T
metrics = metrics.rename(columns={"MAPE": "MAPE (%)", "MAE": "MAE (MW)", "RMSE": "RMSE (MW)", "bias": "Bias (MW)"})
number_format = {"MAPE (%)": "{:.2f}", "MAE (MW)": "{:,.0f}", "RMSE (MW)": "{:,.0f}", "Bias (MW)": "{:+,.0f}"}

best_own = champion["best_own_model"]
st.title("GridCast")
st.write("How close can simple models get to NESO's day-ahead forecast of GB electricity demand? "
         f"My best model, {best_own}, was off by {metrics.loc[best_own, 'MAPE (%)']:.2f}% on average, "
         f"against {metrics.loc['NESO', 'MAPE (%)']:.2f}% for NESO.")
st.write(f"Champion: **{champion['champion']}**")

for model in MODELS:
    st.header(model)
    st.write(ABOUT[model])
    st.plotly_chart(draw_graph(model, forecasts), key=model)
    rows = [model] if model == "NESO" else [model, "NESO"]
    st.table(metrics.loc[rows].style.format(number_format))

st.header("Champion table")
st.table(metrics.style.format(number_format))
st.write(f"{champion['champion']} has the lowest MAE.")
if champion["champion"] == "NESO":
    st.write(f"My best model is {best_own}.")
st.caption(f"Test year: 1 December 2025 to 30 November 2026, {comparison['half_hours_scored']:,} half-hours. "
           "Lower is better, except for bias, where closer to zero is better.")
st.caption("Supported by National Energy SO Open Data. Weather data by [Open-Meteo.com](https://open-meteo.com/).")
