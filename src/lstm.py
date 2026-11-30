"""LSTM for hourly PM2.5 forecasts."""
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
    """Build the hourly feature table without lag columns."""
    hourly = pd.DataFrame(index=clean_df.index)
    hourly["split"] = clean_df["split"]
    hourly["pm25"] = clean_df["PM2.5_ffill"]

    hourly["hour"] = clean_df.index.hour
    hourly["dayofweek"] = clean_df.index.dayofweek
    hourly["month"] = clean_df.index.month

    for col in ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]:
        hourly[col] = clean_df[col]
    wd_degrees = clean_df["wd"].map({d: i * 22.5 for i, d in enumerate(WD_ORDER)})
    hourly["wd_sin"] = np.sin(np.deg2rad(wd_degrees))
    hourly["wd_cos"] = np.cos(np.deg2rad(wd_degrees))

    for col in POLLUTANT_COLS:
        hourly[col] = clean_df[col]
    return hourly


def get_sequence_cols(use_time=True, use_weather=True, use_pollutants=True):
    """Select the inputs for each time step."""
    cols = ["pm25"]
    if use_time:
        cols += TIME_COLS
    if use_weather:
        cols += WEATHER_COLS
    if use_pollutants:
        cols += POLLUTANT_COLS
    return cols


def make_windows(scaled_values, hourly_index, times, window):
    """Return an array with shape (samples, window, features), ending at t."""
    positions = hourly_index.get_indexer(times)
    assert (positions >= window - 1).all(), "not enough hours before the first row"
    steps = np.arange(-window + 1, 1)
    return scaled_values[positions[:, None] + steps]


class LSTMRegressor(nn.Module):
    """Use the last LSTM output to predict PM2.5."""

    def __init__(self, n_features, hidden_size=64, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_size, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        last_hour = output[:, -1, :]
        return self.out(self.dropout(last_hour)).squeeze(-1)


class LSTMForecaster:
    """Train the LSTM and convert predictions back to the original scale."""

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
        # Missing values become the training mean after scaling.
        scaled = ((hourly[self.cols] - self.x_mean) / self.x_std).fillna(0.0)
        x = make_windows(scaled.to_numpy(np.float32), hourly.index, times, self.window)
        return torch.from_numpy(x)

    def fit(self, hourly, train_df, val_df, target):
        torch.manual_seed(self.seed)

        # Use only training data to fit the scaler.
        train_hours = hourly[hourly["split"] == "train"]
        self.x_mean = train_hours[self.cols].mean()
        self.x_std = train_hours[self.cols].std().replace(0, 1)
        self.y_mean = train_df[target].mean()
        self.y_std = train_df[target].std()

        x_train = self._windows(hourly, train_df.index)
        x_val = self._windows(hourly, val_df.index)
        y_train = torch.tensor(
            ((train_df[target] - self.y_mean) / self.y_std).values,
            dtype=torch.float32,
        )
        y_val = torch.tensor(
            ((val_df[target] - self.y_mean) / self.y_std).values,
            dtype=torch.float32,
        )

        self.model = LSTMRegressor(len(self.cols), self.hidden_size, self.dropout)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        generator = torch.Generator().manual_seed(self.seed)

        self.history = {"train_loss": [], "val_loss": []}
        best_loss, best_state, bad_epochs = np.inf, None, 0
        start = time.perf_counter()
        for epoch in range(self.max_epochs):
            # Shuffle samples, not the hours inside each sample.
            self.model.train()
            order = torch.randperm(len(x_train), generator=generator)
            total = 0.0
            for i in range(0, len(order), self.batch_size):
                batch = order[i:i + self.batch_size]
                optimizer.zero_grad()
                loss = loss_fn(self.model(x_train[batch]), y_train[batch])
                loss.backward()
                optimizer.step()
                total += loss.item() * len(batch)

            self.model.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.model(x_val), y_val).item()
            self.history["train_loss"].append(total / len(order))
            self.history["val_loss"].append(val_loss)

            # Save the weights with the lowest validation loss.
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = copy.deepcopy(self.model.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break

        self.model.load_state_dict(best_state)
        self.best_epoch = int(np.argmin(self.history["val_loss"])) + 1
        self.train_time = time.perf_counter() - start
        return self

    def predict(self, hourly, df):
        self.model.eval()
        with torch.no_grad():
            y_scaled = self.model(self._windows(hourly, df.index)).numpy()
        return y_scaled * self.y_std + self.y_mean


def evaluate_lstm(name, forecaster, hourly, table, horizon, splits=("val", "test")):
    """Train and evaluate using the shared metrics function."""
    target = f"target_{horizon}h"
    train_df = table[table["split"] == "train"]
    val_df = table[table["split"] == "val"]
    forecaster.fit(hourly, train_df, val_df, target)

    rows = []
    for split in splits:
        eval_df = table[table["split"] == split]
        row = {"model": name, "split": split, "train_time_s": forecaster.train_time}
        row.update(compute_metrics(eval_df[target], forecaster.predict(hourly, eval_df)))
        rows.append(row)
    return rows
