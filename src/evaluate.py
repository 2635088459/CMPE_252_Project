"""Metrics and helpers to train / evaluate models the same way every time."""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }


def evaluate_persistence(table, horizon, splits=("val", "test")):
    # Prediction for t + h is simply the PM2.5 value at time t
    rows = []
    for split in splits:
        eval_df = table[table["split"] == split]
        row = {"model": "Persistence", "split": split, "train_time_s": 0.0}
        row.update(compute_metrics(eval_df[f"target_{horizon}h"], eval_df["pm25_lag_0"]))
        rows.append(row)
    return rows


def evaluate_model(name, model, table, feature_cols, horizon, splits=("val", "test")):
    """Fit once on the train split, then score on each split in `splits`."""
    target = f"target_{horizon}h"
    train_df = table[table["split"] == "train"]

    start = time.perf_counter()
    model.fit(train_df[feature_cols], train_df[target])
    train_time = time.perf_counter() - start

    rows = []
    for split in splits:
        eval_df = table[table["split"] == split]
        y_pred = model.predict(eval_df[feature_cols])
        row = {"model": name, "split": split, "train_time_s": train_time}
        row.update(compute_metrics(eval_df[target], y_pred))
        rows.append(row)
    return rows


def results_table(rows):
    return pd.DataFrame(rows).round({"MAE": 2, "RMSE": 2, "R2": 4, "train_time_s": 2})
