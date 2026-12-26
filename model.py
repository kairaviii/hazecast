"""One model per forecast day, tested on the most recent year."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import POLLUTANTS, WEATHER

MODELS = {
    "Gradient boosting": lambda: HistGradientBoostingRegressor(
        learning_rate=0.03, max_iter=300, max_leaf_nodes=15, l2_regularization=1.0, random_state=42),
    "Random forest": lambda: RandomForestRegressor(
        n_estimators=200, min_samples_leaf=4, max_features=0.5, random_state=42, n_jobs=-1),
    "Ridge regression": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
}

def features(hist, weather, horizon):
    """Row d = what we know at the end of day d, plus weather for day d + horizon."""
    x = hist[["aqi"] + POLLUTANTS + WEATHER].copy()
    for lag in (1, 2, 6):
        x[f"aqi_lag{lag}"] = hist["aqi"].shift(lag)
    for window in (3, 7):
        x[f"aqi_avg{window}"] = hist["aqi"].rolling(window, min_periods=2).mean()
    target_day = x.index + pd.Timedelta(days=horizon)
    w = weather.reindex(target_day)
    for col in WEATHER:
        x[f"next_{col}"] = w[col].to_numpy()
    angle = 2 * np.pi * target_day.dayofyear.to_numpy() / 365.25
    x["season_sin"], x["season_cos"] = np.sin(angle), np.cos(angle)
    x["stubble_season"] = target_day.month.isin([10, 11]).astype(int)
    return x

def _scores(actual, pred):
    return {"MAE": mean_absolute_error(actual, pred),
            "RMSE": mean_squared_error(actual, pred) ** 0.5,
            "R2": r2_score(actual, pred)}

def forecast(hist, future_weather, choice="Auto", days=7):
    """Return forecast table, test scores and test-year predictions."""
    last = hist.index[-1]
    all_weather = pd.concat([hist[WEATHER], future_weather])
    all_weather = all_weather[~all_weather.index.duplicated(keep="last")]
    test_start = last - pd.Timedelta(days=365)
    val_start = test_start - pd.Timedelta(days=365)
    rows, scores, backtest = [], [], []

    for h in range(1, days + 1):
        x = features(hist, all_weather, h)
        y = hist["aqi"].shift(-h)
        ok = x.notna().all(axis=1) & y.notna()
        target = x.index + pd.Timedelta(days=h)

        name = choice
        if choice == "Auto":  # pick on the validation year, never on the test year
            tr = ok & (target < val_start)
            va = ok & (target >= val_start) & (target < test_start)
            name = min(MODELS, key=lambda m: mean_absolute_error(
                y[va], MODELS[m]().fit(x[tr], y[tr]).predict(x[va])))

        tr, te = ok & (target < test_start), ok & (target >= test_start)
        pred = MODELS[name]().fit(x[tr], y[tr]).predict(x[te])
        errors = y[te].to_numpy() - pred
        scores.append({"Days ahead": h, "Model": name, **_scores(y[te], pred),
                       "Naive MAE": mean_absolute_error(y[te], x.loc[te, "aqi"])})
        backtest.append(pd.DataFrame({"date": target[te], "h": h, "actual": y[te].to_numpy(),
                                      "predicted": pred}))

        now = x.loc[[last]]
        if now.isna().any(axis=1).item():
            raise ValueError("Recent data has gaps. Try refreshing later.")
        value = float(MODELS[name]().fit(x[ok], y[ok]).predict(now)[0])
        low, high = np.quantile(errors, [0.1, 0.9])
        rows.append({"date": last + pd.Timedelta(days=h), "aqi": np.clip(value, 0, 500),
                     "low": np.clip(value + low, 0, 500), "high": np.clip(value + high, 0, 500)})

    return pd.DataFrame(rows), pd.DataFrame(scores), pd.concat(backtest)
