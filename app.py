import json, os
import mlflow, pandas as pd, plotly.graph_objects as go, streamlit as st, torch
from data import FEATURES, load_frame, split

st.set_page_config(page_title="Solar Power Forecaster", page_icon="☀️", layout="wide")
st.title("☀️ Solar Power Forecaster")
st.caption("Next-hour forecast for 10 Pakistani cities, served by the model logged in MLflow")
if not os.path.exists("outputs/summary.json"):
    st.error("No model yet. Run `python train.py` first.")
    st.stop()
summary = json.load(open("outputs/summary.json"))
mlflow.set_tracking_uri("sqlite:///mlflow.db")

@st.cache_resource
def get_model(uri):
    try:                                # on the training laptop: straight from MLflow
        return mlflow.pytorch.load_model(uri).eval()
    except Exception:                   # online: the exported copy of the same logged model
        return mlflow.pytorch.load_model("deploy/model").eval()

@st.cache_data
def get_runs():
    try:
        table = mlflow.search_runs(experiment_names=["solar_forecaster"])
    except Exception:
        table = pd.DataFrame()
    return table if len(table) else pd.read_csv("deploy/runs.csv")

@st.cache_data
def get_all():
    return load_frame()

@st.cache_data
def get_data():
    return split(get_all())[2]          # the newest 12 months, unseen in training

def forecast(rows):
    x = torch.tensor(rows[FEATURES].values, dtype=torch.float32)
    with torch.no_grad():
        return get_model(summary["model_uri"])(x).clamp(min=0).numpy().ravel()

def line(fig, x, y, name, color, dash=None):
    fig.add_trace(go.Scatter(x=x, y=y, name=name, line=dict(color=color, width=3, dash=dash)))

live, future, results, runs = st.tabs(["Forecast", "Future (typical day)", "Results", "Experiments"])

with live:
    df = get_data()
    a, b, c, d = st.columns(4)
    city = a.selectbox("City", sorted(df.city.unique()), index=sorted(df.city.unique()).index("Lahore"))
    first, last = df.target_time.dt.date.min(), df.target_time.dt.date.max()
    date = b.date_input(f"Date (unseen test period: {first} to {last})",
                        first + (last - first) / 2, first, last)
    kw = c.number_input("Solar system size (kW)", 1.0, 1000.0, 5.0)
    eff = d.slider("System efficiency (%)", 50, 100, 80,
                   help="100% minus losses from dust, wiring, inverter and heat. Typical: 75-85. Freshly cleaned, good system: 85-90. Dirty or old: 60-70.")
    day = df[(df.city == city) & (df.target_time.dt.date == date)]
    if day.empty:
        st.info("No daylight rows for this date. Pick another.")
    else:
        hours = list(day.target_time.dt.hour)
        hour = st.select_slider("Forecast for hour", hours, value=hours[len(hours) // 2])
        row = day[day.target_time.dt.hour == hour].copy()
        with st.expander("What if the weather right now were different?"):
            for col, label, top in [("irradiance_allsky", "Sunlight now (W/m²)", 1200.0),
                                    ("temperature_c", "Temperature (°C)", 55.0),
                                    ("humidity_pct", "Humidity (%)", 100.0)]:
                row[col] = st.slider(label, 0.0, top, float(row[col].iloc[0]), key=f"{col}{city}{date}{hour}")
        sun = float(forecast(row)[0])
        to_kw = lambda s: kw * s / 1000 * eff / 100
        m1, m2, m3 = st.columns(3)
        m1.metric("Forecast power", f"{to_kw(sun):.2f} kW")
        m2.metric("Forecast sunlight", f"{sun:.0f} W/m²")
        m3.metric("Actual sunlight", f"{row.target.iloc[0]:.0f} W/m²")
        fig = go.Figure()
        line(fig, hours, to_kw(forecast(day)), "forecast", "#ffb627")
        line(fig, hours, to_kw(day.target), "actual", "#7fb2ff", "dot")
        fig.add_vline(x=hour, line_color="#eef2fb", opacity=0.4)
        fig.update_layout(title="The day’s sun curve", xaxis_title="hour", yaxis_title="kW",
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig)
        st.caption("Power is an estimate: size × sunlight / 1000 × efficiency. The model predicts sunlight.")

with future:
    hist = get_all()
    a, b, c, d = st.columns(4)
    fcity = a.selectbox("City", sorted(hist.city.unique()), key="fc")
    fdate = b.date_input("Future date", pd.Timestamp("2027-06-15"), pd.Timestamp("2025-01-01"),
                         pd.Timestamp("2030-12-31"), key="fd")
    fkw = c.number_input("Solar system size (kW)", 1.0, 1000.0, 5.0, key="fk")
    feff = d.slider("System efficiency (%)", 50, 100, 80, key="fe")

    def typical_day(month):
        g = hist[(hist.city == fcity) & (hist.target_time.dt.month == month)]
        rows = g.groupby(g.target_time.dt.hour)[FEATURES].mean()   # typical inputs per hour
        return rows.index, fkw * forecast(rows) / 1000 * feff / 100

    hours_f, kw_f = typical_day(fdate.month)
    m1, m2 = st.columns(2)
    m1.metric("Expected energy that day", f"{kw_f.sum():.1f} kWh")
    m2.metric("Expected peak power", f"{kw_f.max():.2f} kW")
    fig = go.Figure()
    line(fig, list(hours_f), kw_f, "expected", "#ffb627")
    fig.update_layout(title=f"Typical day in {fdate:%B}", xaxis_title="hour", yaxis_title="kW",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig)
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    bars = go.Figure(go.Bar(x=names, y=[typical_day(m)[1].sum() for m in range(1, 13)],
                            marker_color=["#ffb627" if m == fdate.month else "#7fb2ff" for m in range(1, 13)]))
    bars.update_layout(title="Expected energy per day, by month (kWh)",
                       paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(bars)
    st.caption("Not a weather forecast: nobody knows the clouds of a future day. This is the typical day "
               "for this city and month, from 2020-2024 averages. Only the month matters, not the exact date.")

with results:
    for col, (name, value) in zip(st.columns(3), summary["test"].items()):
        col.metric(f"Test {name.upper()}", f"{value:.3f}" if name == "r2" else f"{value:.1f} W/m²")
    st.dataframe(pd.DataFrame({"neural network": summary["test"], **summary["baselines"]}).T)
    a, b = st.columns(2)
    a.image("outputs/loss_curve.png", caption="Final model: validation follows training")
    b.image("outputs/overfit_curve.png", caption="Demo: too big a network on 1,000 rows overfits")
    st.write("Best settings", summary["best_params"])

with runs:
    table = get_runs()
    keep = [c for c in table.columns if c == "tags.mlflow.runName" or c.startswith(("params.", "metrics."))]
    st.dataframe(table[keep])
    st.code("mlflow ui --backend-store-uri sqlite:///mlflow.db", language="bash")