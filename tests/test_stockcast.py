import numpy as np
import pandas as pd
import pytest

from stockcast.backtest import metrics, repair_stockouts, run, seasonal_scale
from stockcast.data import make, split_skus
from stockcast.models import MovingAverage, Ridge, SeasonalNaive


def test_generator_is_reproducible():
    first = make(seed=11, skus=3, days=90)
    second = make(seed=11, skus=3, days=90)
    other = make(seed=12, skus=3, days=90)
    assert first.equals(second)
    assert not first.equals(other)
    assert (first["units"] >= 0).all()


def test_stockouts_are_censored_zeros():
    frame = make(seed=3, skus=4, days=120)
    stockout = frame[frame["stockout"] == 1]
    assert len(stockout) > 0
    assert (stockout["units"] == 0).all()


def test_repair_replaces_censored_days_only():
    frame = make(seed=5, skus=2, days=200)
    repaired = repair_stockouts(frame)
    mask = frame["stockout"] == 1
    assert (repaired.loc[mask, "units"] > 0).any()
    assert np.allclose(repaired.loc[~mask, "units"], frame.loc[~mask, "units"])


def test_metrics_on_hand_numbers():
    score = metrics([10.0, 20.0], [12.0, 18.0], scale=4.0)
    assert score["mae"] == pytest.approx(2.0)
    assert score["rmse"] == pytest.approx(2.0)
    assert score["wape"] == pytest.approx(4.0 / 30.0)
    assert score["mase"] == pytest.approx(0.5)


def test_seasonal_scale_is_mean_weekly_error():
    series = [1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 15, 16, 17]
    assert seasonal_scale(series) == pytest.approx(10.0)


def test_seasonal_naive_repeats_last_week():
    model = SeasonalNaive().fit([1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6], [0] * 7)
    forecast = model.forecast([1, 2, 3, 4, 5, 6, 7], [0, 1], [0, 0])
    assert forecast.tolist() == [1.0, 2.0]


def test_ridge_learns_a_pure_weekly_pattern():
    dows = np.arange(140) % 7
    series = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0] * 20)
    model = Ridge(penalty=1.0).fit(series, dows, np.zeros(140))
    forecast = model.forecast(series, dows[:7], np.zeros(7))
    assert np.mean(np.abs(forecast - series[:7])) < 5.0


def test_forecasts_are_never_negative():
    model = MovingAverage().fit([0, 0, 0, 1], [0, 1, 2, 3], [0] * 4)
    assert (model.forecast([0, 0, 0, 1], [4, 5], [0, 0]) >= 0).all()


def test_ridge_beats_seasonal_naive_on_held_out_skus():
    result = run(seed=7, skus=8, days=420)["results"]["held_out_skus"]
    assert result["ridge"]["wape"] < result["seasonal_naive"]["wape"]
    assert result["ridge"]["mase"] < 1.0


def test_split_keeps_skus_whole():
    frame = make(seed=9, skus=6, days=30)
    train, held = split_skus(frame, held_out=2)
    assert not set(train["sku"]) & set(held["sku"])
    assert len(set(held["sku"])) == 2
