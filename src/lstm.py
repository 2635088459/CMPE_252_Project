# LSTM model + functions to prepare the hourly data for it
import copy
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.evaluate import compute_metrics
from src.features import POLLUTANT_COLS, TIME_COLS, WD_ORDER, WEATHER_COLS

SEED = 42


def build_hourly_inputs(clean_df):
    # one row per hour, no lag columns here because the LSTM gets the
    # past hours from the window
    hourly = pd.DataFrame(index=clean_df.index)
    hourly["split"] = clean_df["split"]
    hourly["pm25"] = clean_df["PM2.5_ffill"]

    hourly["hour"] = clean_df.index.hour
    hourly["dayofweek"] = clean_df.index.dayofweek
    hourly["month"] = clean_df.index.month

    for col in ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]:
        hourly[col] = clean_df[col]

    # wd is text (N, NNE, ...), 16 directions so 22.5 degrees each
    wd_deg = clean_df["wd"].map({d: i * 22.5 for i, d in enumerate(WD_ORDER)})
    hourly["wd_sin"] = np.sin(np.deg2rad(wd_deg))
    hourly["wd_cos"] = np.cos(np.deg2rad(wd_deg))

    for col in POLLUTANT_COLS:
        hourly[col] = clean_df[col]

    return hourly


def get_sequence_cols(use_time=True, use_weather=True, use_pollutants=True):
    # pm25 is always in, the rest can be switched off for the ablation
    cols = ["pm25"]
    if use_time:
        cols += TIME_COLS
    if use_weather:
        cols += WEATHER_COLS
    if use_pollutants:
        cols += POLLUTANT_COLS
    return cols


def make_windows(scaled_values, hourly_index, times, window):
    # for each time t take the rows t-window+1 ... t (so t itself is the last step)
    # output shape: (n, window, n_features)
    positions = hourly_index.get_indexer(times)
    if positions.min() < window - 1:
        raise ValueError("not enough hours before the first row")

    windows = []
    for pos in positions:
        windows.append(scaled_values[pos - window + 1:pos + 1])
    return np.array(windows)


class LSTMRegressor(nn.Module):

    def __init__(self, n_features, hidden_size=64, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_size, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        last = output[:, -1, :]  # only the last hour
        last = self.dropout(last)
        return self.out(last).squeeze(-1)


class LSTMForecaster:
    # wrapper with fit / predict so I can use it in the notebook

    def __init__(self, cols, window=24, hidden_size=64, dropout=0.0, lr=1e-3,
                 batch_size=64, max_epochs=50, patience=5, seed=SEED):
        self.cols = cols
        self.window = window
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.lr = lr
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.seed = seed

    def _windows(self, hourly, times):
        scaled = (hourly[self.cols] - self.x_mean) / self.x_std
        # there are still some NaN left after the 6h ffill (long gaps),
        # set them to 0 which is the mean after scaling
        scaled = scaled.fillna(0.0)
        x = make_windows(scaled.to_numpy(np.float32), hourly.index, times, self.window)
        return torch.from_numpy(x)

    def fit(self, hourly, train_df, val_df, target):
        torch.manual_seed(self.seed)

        # mean and std from the train rows only, val/test must not be used here
        train_hours = hourly[hourly["split"] == "train"]
        self.x_mean = train_hours[self.cols].mean()
        self.x_std = train_hours[self.cols].std().replace(0, 1)  # avoid dividing by 0
        self.y_mean = train_df[target].mean()
        self.y_std = train_df[target].std()

        x_train = self._windows(hourly, train_df.index)
        x_val = self._windows(hourly, val_df.index)
        y_train = (train_df[target] - self.y_mean) / self.y_std
        y_val = (val_df[target] - self.y_mean) / self.y_std
        y_train = torch.tensor(y_train.values, dtype=torch.float32)
        y_val = torch.tensor(y_val.values, dtype=torch.float32)

        self.model = LSTMRegressor(len(self.cols), self.hidden_size, self.dropout)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        # own generator so the shuffling is the same every run
        g = torch.Generator().manual_seed(self.seed)

        self.history = {"train_loss": [], "val_loss": []}
        best_loss = np.inf
        best_state = None
        bad_epochs = 0
        n = len(x_train)

        start = time.perf_counter()
        for epoch in range(self.max_epochs):
            self.model.train()
            # shuffle the windows (order inside each window stays the same)
            perm = torch.randperm(n, generator=g)
            epoch_loss = 0.0
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                xb = x_train[idx]
                yb = y_train[idx]

                optimizer.zero_grad()
                pred = self.model(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                optimizer.step()
                # times len(idx) because the last batch is smaller
                epoch_loss += loss.item() * len(idx)
            train_loss = epoch_loss / n

            self.model.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.model(x_val), y_val).item()

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)

            # stop if val loss did not improve for 'patience' epochs
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = copy.deepcopy(self.model.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break

        # go back to the best epoch
        self.model.load_state_dict(best_state)
        self.best_epoch = int(np.argmin(self.history["val_loss"])) + 1
        self.train_time = time.perf_counter() - start
        return self

    def predict(self, hourly, df):
        self.model.eval()
        x = self._windows(hourly, df.index)
        with torch.no_grad():
            pred = self.model(x).numpy()
        # undo the scaling of the target
        return pred * self.y_std + self.y_mean


def evaluate_lstm(name, forecaster, hourly, table, horizon, splits=("val", "test")):
    # returns rows in the same format as evaluate_model in src/evaluate.py
    target = f"target_{horizon}h"
    train_df = table[table["split"] == "train"]
    val_df = table[table["split"] == "val"]
    forecaster.fit(hourly, train_df, val_df, target)

    rows = []
    for split in splits:
        eval_df = table[table["split"] == split]
        pred = forecaster.predict(hourly, eval_df)
        metrics = compute_metrics(eval_df[target], pred)

        row = {"model": name, "split": split, "train_time_s": forecaster.train_time}
        row.update(metrics)
        rows.append(row)
    return rows
