"""Build the feature table used by all experiments."""
import numpy as np
import pandas as pd

TIME_COLS = ["hour", "dayofweek", "month"]
WEATHER_COLS = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM", "wd_sin", "wd_cos"]
POLLUTANT_COLS = ["PM10", "SO2", "NO2", "CO", "O3"]

MAX_HISTORY = 48               # longest history window in E3
ROLLING_WINDOWS = [6, 12, 24, 48]
HORIZONS = [1, 6, 24]

WD_ORDER = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
            "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def build_feature_table(clean_df):
    """One row per hour t. Features only use data at t or earlier.
    Targets are the raw PM2.5 at t + h."""
    # Shifts only work if there is exactly one row per hour
    expected = pd.date_range(clean_df.index.min(), clean_df.index.max(), freq="h")
    assert clean_df.index.equals(expected), "index must be complete hourly"

    table = pd.DataFrame(index=clean_df.index)
    table["split"] = clean_df["split"]

    # Time features
    table["hour"] = clean_df.index.hour
    table["dayofweek"] = clean_df.index.dayofweek
    table["month"] = clean_df.index.month

    # Weather at time t. Wind direction becomes sin/cos of its angle.
    for col in ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]:
        table[col] = clean_df[col]
    wd_degrees = clean_df["wd"].map({d: i * 22.5 for i, d in enumerate(WD_ORDER)})
    table["wd_sin"] = np.sin(np.deg2rad(wd_degrees))
    table["wd_cos"] = np.cos(np.deg2rad(wd_degrees))

    # Other pollutants at time t
    for col in POLLUTANT_COLS:
        table[col] = clean_df[col]

    # PM2.5 history. lag_0 is the current hour t, lag_k is t - k.
    pm25 = clean_df["PM2.5_ffill"]
    for k in range(MAX_HISTORY):
        table[f"pm25_lag_{k}"] = pm25.shift(k)

    # Rolling mean over hours t-w+1 ... t (only past and current values)
    for w in ROLLING_WINDOWS:
        table[f"pm25_roll_{w}"] = pm25.rolling(w).mean()

    # Targets: the real (unfilled) PM2.5 h hours later
    for h in HORIZONS:
        table[f"target_{h}h"] = clean_df["PM2.5"].shift(-h)

    # Drop rows whose target lies in the next split (e.g. train row with a val target)
    future_split = clean_df["split"].shift(-max(HORIZONS))
    table = table[future_split == clean_df["split"]]

    # Keep only rows where every feature and every target exists,
    # so all experiments use the same timestamps
    return table.dropna()


def get_feature_cols(history=24, use_time=True, use_weather=True, use_pollutants=True):
    """history = number of PM2.5 values used (t, t-1, ..., t-history+1).
    history=0 means no PM2.5 information at all."""
    cols = []
    if use_time:
        cols += TIME_COLS
    if use_weather:
        cols += WEATHER_COLS
    if use_pollutants:
        cols += POLLUTANT_COLS
    cols += [f"pm25_lag_{k}" for k in range(history)]
    cols += [f"pm25_roll_{w}" for w in ROLLING_WINDOWS if w <= history]
    return cols
