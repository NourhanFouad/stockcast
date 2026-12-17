"""Forecasters, all recursive: one day at a time, feeding their own output back."""

import numpy as np


class Ridge:
    """Closed-form ridge regression on lag and calendar features."""

    name = "ridge"

    def __init__(self, lags=(1, 7, 14, 28), windows=(7, 28), penalty=3.0):
        self.lags = lags
        self.windows = windows
        self.penalty = penalty
        self.weights = None
        self.mean = None

    def features(self, history, dow, promo):
        row = [history[-lag] if len(history) >= lag else np.mean(history) for lag in self.lags]
        for window in self.windows:
            row.append(float(np.mean(history[-window:])) if len(history) else 0.0)
        row.append(float(promo))
        for day in range(6):
            row.append(1.0 if dow == day else 0.0)
        row.append(np.sin(2 * np.pi * dow / 7))
        row.append(np.cos(2 * np.pi * dow / 7))
        return row

    def fit(self, series, dows, promos):
        rows, targets = [], []
        for index in range(max(self.lags) + max(self.windows), len(series)):
            rows.append(self.features(series[:index], dows[index], promos[index]))
            targets.append(series[index])
        matrix = np.array(rows, dtype=float)
        target = np.array(targets, dtype=float)
        self.mean = matrix.mean(axis=0)
        matrix = matrix - self.mean
        gram = matrix.T @ matrix + self.penalty * np.eye(matrix.shape[1])
        self.weights = np.linalg.solve(gram, matrix.T @ (target - target.mean()))
        self.bias = float(target.mean())
        return self

    def forecast(self, series, dows, promos):
        history = list(map(float, series))
        out = []
        for dow, promo in zip(dows, promos):
            row = np.array(self.features(history, dow, promo)) - self.mean
            value = max(0.0, float(row @ self.weights + self.bias))
            out.append(value)
            history.append(value)
        return np.array(out)


class SeasonalNaive:
    """Same weekday last week. The baseline a forecaster has to beat."""

    name = "seasonal_naive"

    def fit(self, series, dows, promos):
        self.last_week = list(map(float, series[-7:])) if len(series) >= 7 else list(map(float, series))
        self.mean = float(np.mean(series)) if len(series) else 0.0
        return self

    def forecast(self, series, dows, promos):
        history = list(map(float, series))
        out = []
        for index in range(len(dows)):
            value = history[-7] if len(history) >= 7 else self.mean
            out.append(value)
            history.append(value)
        return np.array(out)


class MovingAverage:
    name = "moving_average"

    def __init__(self, window=28):
        self.window = window

    def fit(self, series, dows, promos):
        self.mean = float(np.mean(series)) if len(series) else 0.0
        return self

    def forecast(self, series, dows, promos):
        history = list(map(float, series))
        out = []
        for _ in dows:
            value = float(np.mean(history[-self.window:])) if history else self.mean
            out.append(value)
            history.append(value)
        return np.array(out)
