"""Cleaning for any station, with the same steps as notebook 02."""
import io
from pathlib import Path

import pandas as pd

from src.features import build_feature_table

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "PRSA_Data_20130301-20170228"

STATIONS = ["Aotizhongxin", "Changping", "Dingling", "Dongsi", "Guanyuan", "Gucheng",
            "Huairou", "Nongzhanguan", "Shunyi", "Tiantan", "Wanliu", "Wanshouxigong"]

VALUE_COLS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
              "TEMP", "PRES", "DEWP", "RAIN", "wd", "WSPM"]
MAX_FFILL_HOURS = 6


def clean_station(station, raw_dir=RAW_DIR):
    """Same steps as notebook 02: timestamps, 70/15/15 split by time,
    forward fill of at most 6 hours, and a filled copy of PM2.5."""
    df = pd.read_csv(raw_dir / f"PRSA_Data_{station}_20130301-20170228.csv")
    df["timestamp"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df = df.drop(columns=["No"]).set_index("timestamp")

    n = len(df)
    val_start_time = df.index[int(n * 0.70)]
    test_start_time = df.index[int(n * 0.85)]
    df["split"] = "train"
    df.loc[val_start_time:, "split"] = "val"
    df.loc[test_start_time:, "split"] = "test"

    predictor_cols = [c for c in VALUE_COLS if c != "PM2.5"]
    df[predictor_cols] = df[predictor_cols].ffill(limit=MAX_FFILL_HOURS)
    df["PM2.5_ffill"] = df["PM2.5"].ffill(limit=MAX_FFILL_HOURS)

    return df[["station"] + VALUE_COLS + ["PM2.5_ffill", "split"]]


def _csv_round_trip(df):
    # Notebooks 02-06 save and re-read CSV files, which changes some dtypes.
    # Doing the same here keeps the results identical to that pipeline.
    return pd.read_csv(io.StringIO(df.to_csv()), index_col="timestamp", parse_dates=True)


def load_station(station, raw_dir=RAW_DIR):
    """Clean data and feature table for one station, like notebooks 02 and 03."""
    clean_df = _csv_round_trip(clean_station(station, raw_dir))
    table = _csv_round_trip(build_feature_table(clean_df))
    return clean_df, table
