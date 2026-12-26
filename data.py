"""Download Delhi air and weather data (Open-Meteo, no API key) and compute Indian AQI."""
import numpy as np
import pandas as pd
import requests

LAT, LON = 28.6139, 77.2090
START = "2022-08-05"  # global air-quality archive begins around Aug 2022
POLLUTANTS = ["pm2_5", "pm10", "nitrogen_dioxide", "sulphur_dioxide", "carbon_monoxide", "ozone"]
WEATHER = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "precipitation", "surface_pressure"]

# CPCB breakpoints. CO is in mg/m3, everything else in ug/m3.
INDEX = [0, 50, 100, 200, 300, 400, 500]
BREAKS = {
    "pm2_5": [0, 30, 60, 90, 120, 250, 380],
    "pm10": [0, 50, 100, 250, 350, 430, 510],
    "nitrogen_dioxide": [0, 40, 80, 180, 280, 400, 520],
    "sulphur_dioxide": [0, 40, 80, 380, 800, 1600, 2100],
    "carbon_monoxide": [0, 1, 2, 10, 17, 34, 46],
    "ozone": [0, 50, 100, 168, 208, 748, 940],
}

def today():
    return pd.Timestamp.now(tz="Asia/Kolkata").normalize().tz_localize(None)

def _hourly(url, variables, **params):
    params.update(latitude=LAT, longitude=LON, timezone="Asia/Kolkata", hourly=",".join(variables))
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time").astype(float)

def _daily_weather(hourly):
    how = {c: "mean" for c in WEATHER}
    how["precipitation"] = "sum"
    return hourly.resample("D").agg(how)

def load():
    """Return (history of complete days, weather for today and the next 6 days)."""
    end = (today() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    air = _hourly("https://air-quality-api.open-meteo.com/v1/air-quality", POLLUTANTS,
                  start_date=START, end_date=end)
    air["carbon_monoxide"] /= 1000

    daily = air.resample("D").mean()
    for gas in ["carbon_monoxide", "ozone"]:  # CPCB uses the worst 8-hour average
        daily[gas] = air[gas].rolling(8, min_periods=6).mean().resample("D").max()
    daily = daily.where(air.resample("D").count() >= 18)

    sub = pd.DataFrame({p: np.where(daily[p].isna(), np.nan, np.interp(daily[p], BREAKS[p], INDEX))
                        for p in POLLUTANTS}, index=daily.index)
    valid = (sub.count(axis=1) >= 3) & sub[["pm2_5", "pm10"]].notna().any(axis=1)
    daily["aqi"] = sub.max(axis=1).where(valid)
    daily["main_pollutant"] = None
    daily.loc[valid, "main_pollutant"] = sub[valid].idxmax(axis=1)

    past = _daily_weather(_hourly("https://historical-forecast-api.open-meteo.com/v1/forecast",
                                  WEATHER, start_date=START, end_date=end))
    future = _daily_weather(_hourly("https://api.open-meteo.com/v1/forecast",
                                    WEATHER, forecast_days=7))
    return daily.join(past).asfreq("D"), future
