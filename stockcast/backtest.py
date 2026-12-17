"""Rolling-origin backtest with an honest treatment of stockout days.

Stockout days are censored: the till says zero because the shelf was empty. They
are repaired before training (same weekday average of the surrounding weeks) and
dropped from the test window, so no model is scored on a day whose demand is
unknown. Four cutoffs, 28 days each, every model forecasting recursively.
"""

import json
import pathlib

import numpy as np
import pandas as pd

from stockcast.data import make, split_skus
from stockcast.models import MovingAverage, Ridge, SeasonalNaive

HORIZON = 28
CUTOFFS = 4
METHODS = {"ridge": Ridge, "seasonal_naive": SeasonalNaive, "moving_average": MovingAverage}


def repair_stockouts(frame):
    """Replace censored zeros with the same weekday average of nearby weeks."""
    out = frame.copy()
    out["units"] = out["units"].astype(float)
    for sku, rows in out.groupby("sku"):
        series = rows.sort_values("date")["units"].astype(float).to_numpy()
        mask = rows.sort_values("date")["stockout"].to_numpy().astype(bool)
        for index in np.flatnonzero(mask):
            neighbours = [series[j] for j in (index - 7, index + 7, index - 14, index + 14)
                          if 0 <= j < len(series) and not mask[j]]
            series[index] = float(np.mean(neighbours)) if neighbours else series[index]
        out.loc[rows.sort_values("date").index, "units"] = series
    return out


def metrics(actual, predicted, scale):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    error = actual - predicted
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error ** 2)))
    wape = float(np.sum(np.abs(error)) / np.sum(actual)) if np.sum(actual) else 0.0
    mase = mae / scale if scale else float("nan")
    return {"mae": mae, "rmse": rmse, "wape": wape, "mase": mase}


def seasonal_scale(series):
    """MASE denominator: in-sample error of the seasonal naive on training data."""
    series = np.asarray(series, float)
    if len(series) <= 7:
        return float(np.mean(np.abs(series))) or 1.0
    return float(np.mean(np.abs(series[7:] - series[:-7]))) or 1.0


def run(seed=7, skus=24, days=730):
    frame = repair_stockouts(make(seed=seed, skus=skus, days=days))
    train_skus, held_skus = split_skus(frame, held_out=4)
    results = {}
    for group_name, group in (("seen_skus", train_skus), ("held_out_skus", held_skus)):
        rows = []
        for sku, block in group.groupby("sku"):
            block = block.sort_values("date").reset_index(drop=True)
            for cutoff in range(CUTOFFS):
                end = len(block) - (CUTOFFS - cutoff - 1) * HORIZON
                start = end - HORIZON
                if start < 60:
                    continue
                train = block.iloc[:start]
                test = block.iloc[start:end]
                test = test[test["stockout"] == 0]      # unknown demand is not scored
                if test.empty:
                    continue
                scale = seasonal_scale(train["units"].to_numpy())
                dows = test["dow"].to_numpy()
                promos = test["promo"].to_numpy()
                for name, factory in METHODS.items():
                    model = factory().fit(train["units"].to_numpy(), train["dow"].to_numpy(),
                                          train["promo"].to_numpy())
                    predicted = model.forecast(train["units"].to_numpy(), dows, promos)
                    score = metrics(test["units"].to_numpy(), predicted, scale)
                    score.update({"sku": sku, "cutoff": cutoff, "method": name})
                    rows.append(score)
        detail = pd.DataFrame(rows)
        summary = {}
        for name in METHODS:
            part = detail[detail["method"] == name]
            summary[name] = {key: round(float(part[key].mean()), 3)
                             for key in ("mae", "rmse", "wape", "mase")}
            summary[name]["windows"] = int(len(part))
        results[group_name] = summary
    best = "ridge"
    for group_name, summary in results.items():
        base = summary["seasonal_naive"]
        summary["improvement_vs_seasonal_naive"] = {
            key: round(1 - summary[best][key] / base[key], 3) for key in ("mae", "rmse", "wape")}
    return {"seed": seed, "horizon": HORIZON, "cutoffs": CUTOFFS, "results": results}


def main():
    result = run()
    print("rolling-origin backtest · %d-day horizon · %d cutoffs · recursive forecasts"
          % (result["horizon"], result["cutoffs"]))
    for group_name, summary in result["results"].items():
        print("\n%s" % group_name)
        print("  %-16s %8s %8s %8s %8s" % ("method", "MAE", "RMSE", "WAPE", "MASE"))
        for name in METHODS:
            entry = summary[name]
            print("  %-16s %8.3f %8.3f %8.3f %8.3f" % (name, entry["mae"], entry["rmse"],
                                                       entry["wape"], entry["mase"]))
        gain = summary["improvement_vs_seasonal_naive"]
        print("  ridge vs seasonal naive: MAE %+.1f%%  RMSE %+.1f%%  WAPE %+.1f%%"
              % (-100 * gain["mae"], -100 * gain["rmse"], -100 * gain["wape"]))
    pathlib.Path("results.json").write_text(json.dumps(result, indent=2))
    print("\nwrote results.json")


if __name__ == "__main__":
    main()
