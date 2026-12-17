"""Synthetic daily demand for a small retail chain.

Nothing here is real customer data. The generator is deliberately awkward in the
three ways real sales data is awkward: weekly seasonality, promotion spikes, and
stockout days where the till records zero because the shelf was empty, not
because nobody wanted the item. A forecaster that ignores censoring learns the
wrong lesson from those zeros.
"""

import numpy as np
import pandas as pd

HOLIDAY_WINDOWS = (("2023-04-21", "2023-04-23"), ("2024-04-10", "2024-04-12"),
                   ("2025-03-30", "2025-04-01"), ("2023-12-24", "2024-01-02"))


def _holiday_multiplier(dates):
    factor = np.ones(len(dates))
    for start, end in HOLIDAY_WINDOWS:
        mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
        factor[mask] *= 1.35
    return factor


def make(seed=7, skus=24, days=730, stockout_rate=0.02, promo_rate=0.03):
    """One row per SKU per day: units sold, promotion flag, stockout flag."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-06-01", periods=days, freq="D")
    holiday = _holiday_multiplier(dates)
    frames = []
    for sku in range(skus):
        base = float(rng.uniform(8, 140))
        growth = float(rng.normal(0.0002, 0.0004))       # slow trend per day
        weekly = float(rng.uniform(0.05, 0.35))
        weekend = float(rng.uniform(1.0, 1.5))
        phase = int(rng.integers(0, 7))
        dow = dates.dayofweek.to_numpy()
        seasonal = 1 + weekly * np.sin(2 * np.pi * (dow + phase) / 7) + (weekend - 1) * (dow >= 4)
        level = base * np.exp(growth * np.arange(days))
        promo_days = rng.random(days) < promo_rate
        promo_lift = np.where(promo_days, rng.uniform(1.3, 2.3, days), 1.0)
        mean = np.maximum(0.2, level * seasonal * holiday * promo_lift)
        units = rng.poisson(mean)
        # A stockout day sells nothing and hides the real demand.
        stockout = rng.random(days) < stockout_rate
        units = np.where(stockout, 0, units)
        frames.append(pd.DataFrame({
            "sku": "SKU-%03d" % sku, "date": dates, "units": units,
            "promo": promo_days.astype(int), "stockout": stockout.astype(int),
            "dow": dow,
        }))
    return pd.concat(frames, ignore_index=True)


def split_skus(frame, held_out=4):
    """Whole SKUs are held out, so a per-SKU model cannot memorise them."""
    names = sorted(frame["sku"].unique())
    return frame[~frame["sku"].isin(names[-held_out:])], frame[frame["sku"].isin(names[-held_out:])]
