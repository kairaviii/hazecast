"""Run with: streamlit run app.py"""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data
import model

st.set_page_config(page_title="Delhi AQI forecast", page_icon="🌫️", layout="wide")

BANDS = [(50, "😄 Good", "#2E8B57", "A good day to be outdoors."),
         (100, "🙂 Satisfactory", "#6B8E23", "Sensitive people may feel mild discomfort."),
         (200, "😐 Moderate", "#9A7209", "People with lung or heart trouble should limit hard exercise."),
         (300, "😷 Poor", "#C2560C", "Cut down long outdoor exercise. Consider a mask."),
         (400, "🤢 Very poor", "#B22222", "Avoid outdoor exercise. Wear an N95 and use a purifier if you can."),
         (501, "☠️ Severe", "#7A1F35", "Stay indoors as much as possible. Wear an N95 outside.")]
NAMES = {"pm2_5": "PM2.5", "pm10": "PM10", "nitrogen_dioxide": "Nitrogen dioxide",
         "sulphur_dioxide": "Sulphur dioxide", "carbon_monoxide": "Carbon monoxide", "ozone": "Ozone"}
PERIODS = {"30 days": 30, "90 days": 90, "1 year": 365, "All data": 100000}

# name: (gradient start, gradient end, page background, chart colour)
THEMES = {"🌊 Ocean blue": ("#0B3C8C", "#1E90FF", "#0B1622", "#5AA9E6"),
          "🌌 Midnight": ("#1B1F5E", "#3E6BE0", "#0C0E1A", "#8FA8FF"),
          "🧊 Arctic": ("#075985", "#22B8CF", "#0A191D", "#4DD4E8")}

def band(aqi):
    return next(b for b in BANDS if round(aqi) <= b[0])

@st.cache_data(ttl=3600, show_spinner="Downloading Delhi data…")
def get_data():
    return data.load()

@st.cache_data(show_spinner="Training models (about a minute the first time)…")
def get_forecast(hist, weather, choice, days):
    return model.forecast(hist, weather, choice, days)

header = st.empty()

# Filter bar
with st.container(border=True):
    c1, c2, c3, c4 = st.columns(4)
    days = c1.slider("📅 Days to forecast", 1, 7, 5)
    choice = c2.selectbox("🤖 Model", ["Auto"] + list(model.MODELS))
    period = c3.selectbox("🕒 History shown", list(PERIODS), index=1)
    picked = c4.multiselect("🧪 Pollutants", list(NAMES), ["pm2_5", "pm10"], format_func=NAMES.get)
    b1, b2, b3 = st.columns(3)
    with b1.popover("🎨 Theme and charts"):
        theme = st.selectbox("Theme", list(THEMES))
        top, end, page, accent = THEMES[theme]
        style = st.radio("📊 Chart style", ["Line", "Area", "Bar"], horizontal=True)
        colour = st.color_picker("Chart colour", accent)
        show_range = st.toggle("📏 Show likely range", True)
        show_advice = st.toggle("🩺 Show health advice", True)
    with b2.popover("🌦️ What if the weather changes?"):
        wind = st.slider("💨 Wind speed multiplier", 0.5, 2.0, 1.0, 0.1)
        rain = st.slider("🌧️ Extra rain per day (mm)", 0, 20, 0)
    if b3.button("🔄 Refresh data"):
        st.cache_data.clear()

st.markdown(f"""<style>
.stApp {{background: {page};}}
header[data-testid="stHeader"] {{background: linear-gradient(90deg, {top}, {end});}}
[data-testid="stDecoration"] {{display: none;}}
</style>""", unsafe_allow_html=True)
header.markdown(
    f"<div style='background:linear-gradient(120deg,{top},{end});color:white;padding:24px;"
    "border-radius:16px'><div style='font-size:2.2rem;font-weight:700'>🌫️ Delhi air quality forecast</div>"
    "🏙️ Plan your week with cleaner-air insights</div>", unsafe_allow_html=True)

try:
    hist, weather = get_data()
    scenario = weather.copy()
    scenario["wind_speed_10m"] *= wind
    scenario["precipitation"] += rain
    pred, scores, backtest = get_forecast(hist, scenario, choice, days)
except Exception as e:
    st.error(f"Could not build the forecast: {e}. Check your internet connection, then refresh.")
    st.stop()

if wind != 1.0 or rain:
    st.info("Showing a what-if scenario, not the real weather forecast.")

for col, row in zip(st.columns(len(pred)), pred.itertuples()):
    _, label, shade, _ = band(row.aqi)
    col.markdown(
        f"<div style='background:{shade};color:white;padding:14px;border-radius:10px'>"
        f"{row.date:%a %d %b}<div style='font-size:2.4rem;font-weight:700'>{row.aqi:.0f}</div>{label}</div>",
        unsafe_allow_html=True)
if show_advice:
    st.write(f"**{pred.date.iloc[0]:%d %b}:** {band(pred.aqi.iloc[0])[3]}")

recent = hist.tail(PERIODS[period])

def chart(frame, y):
    draw = {"Line": px.line, "Area": px.area, "Bar": px.bar}[style]
    fig = draw(frame, y=y)
    if isinstance(y, str):
        fig.update_traces(marker_color=colour) if style == "Bar" else fig.update_traces(line_color=colour)
    st.plotly_chart(fig, key=f"chart_{y}")

t1, t2, t3, t4 = st.tabs(["🔮 Forecast", "📈 History", "🧪 Pollutants", "🎯 Accuracy"])

with t1:
    fig = go.Figure()
    fig.add_scatter(x=recent.index, y=recent.aqi, name="Past", line=dict(color="#9AA8B6"))
    if show_range:
        fig.add_scatter(x=pred.date, y=pred.high, line=dict(width=0), showlegend=False)
        fig.add_scatter(x=pred.date, y=pred.low, fill="tonexty", line=dict(width=0),
                        fillcolor="rgba(150,180,210,0.25)", name="Likely range (80%)")
    fig.add_scatter(x=pred.date, y=pred.aqi, name="Forecast", mode="lines+markers",
                    line=dict(color=colour, width=3))
    fig.update_layout(yaxis_title="AQI", hovermode="x unified")
    st.plotly_chart(fig, key="forecast_chart")
    st.download_button("⬇️ Download forecast (CSV)", pred.round(1).to_csv(index=False), "forecast.csv")

with t2:
    chart(recent, "aqi")
    monthly = recent.aqi.groupby(recent.index.month).mean()
    st.plotly_chart(px.bar(x=monthly.index, y=monthly.values, title="Average AQI by month",
                           labels={"x": "Month", "y": "AQI"}, color_discrete_sequence=[colour]), key="monthly_chart")
    st.download_button("⬇️ Download history (CSV)", recent.to_csv(), "history.csv")

with t3:
    if not picked:
        st.info("Choose at least one pollutant in the filter bar.")
    for p in picked:
        st.subheader(f"{NAMES[p]} ({'mg/m³' if p == 'carbon_monoxide' else 'µg/m³'})")
        chart(recent, p)
    counts = recent.main_pollutant.value_counts()
    st.plotly_chart(px.pie(values=counts.values, names=[NAMES[i] for i in counts.index],
                           title="Which pollutant set the AQI", hole=0.5), key="pollutant_share_chart")

with t4:
    st.caption("MAE is the average miss in AQI points on the most recent year. "
               "A useful model beats Naive MAE (assuming the AQI stays the same).")
    st.dataframe(scores.round(2), hide_index=True)
    h = st.select_slider("Days ahead to compare", list(range(1, days + 1))) if days > 1 else 1
    st.plotly_chart(px.line(backtest[backtest.h == h], x="date", y=["actual", "predicted"]), key="accuracy_chart")

st.caption("Source: Open-Meteo (CAMS model estimates for central Delhi), "
           "not official CPCB station readings.")
