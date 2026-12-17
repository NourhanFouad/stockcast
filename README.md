# stockcast | مخزون — demand forecasting for stock planning

A forecaster that has to beat a real baseline before it is allowed to say
anything. Synthetic daily sales for a small retail chain, four rolling-origin
cutoffs, recursive forecasts, and stockout days handled as censored demand
instead of as zero demand.

## Why it is built this way

Retail sales data lies in two specific ways, and both are in the generator here:

- **Seasonality.** Weekends and promotions move the number, so a plain average is
  always a little wrong on purpose.
- **Censored zeros.** On a stockout day the till records zero because the shelf
  was empty, not because nobody wanted the item. Training on those zeros teaches
  a model to under-order, which is the expensive direction to be wrong in. The
  backtest repairs them before training (same weekday average of nearby weeks)
  and drops them from the test window, so no model is scored on a day whose true
  demand is unknown.

## Results

`python3 -m stockcast.backtest` · 24 SKUs, 730 days, 4 cutoffs × 28 days,
every model forecasting one day at a time and feeding its own output back:

| group | method | MAE | RMSE | WAPE | MASE |
|---|---|---|---|---|---|
| seen SKUs | ridge | 9.85 | 13.19 | 0.117 | 0.702 |
| seen SKUs | seasonal naive | 17.24 | 24.68 | 0.201 | 1.206 |
| seen SKUs | moving average (28) | 17.57 | 22.91 | 0.195 | 1.191 |
| held-out SKUs | ridge | 13.65 | 18.71 | 0.106 | 0.814 |
| held-out SKUs | seasonal naive | 24.89 | 35.96 | 0.188 | 1.456 |
| held-out SKUs | moving average (28) | 23.88 | 31.53 | 0.180 | 1.411 |

On the four SKUs the model never saw: MAE 45% lower, RMSE 48% lower, WAPE 44%
lower than seasonal naive, MASE 0.81 (below 1 means it beats the naive forecast
on its own training data).

## What it fails at

- **Promotions are handed to the model.** The future promotion flag is a feature,
  which assumes a promo calendar exists. Without it, accuracy on promo days drops
  and I have not measured how far.
- **Synthetic data.** The generator is realistic in structure, not in scale: no
  price elasticity, no cannibalisation between SKUs, no competitor effects. The
  numbers say the method works on this generator, not on a real chain.
- **One horizon length.** 28 days only. Nothing here says how it behaves at 90.
- **Recursive drift.** Errors compound over the horizon because each forecast
  becomes the next day's lag.

## Run it

```
pip install numpy pandas pytest
python3 -m stockcast.backtest     # prints the table above, writes results.json
python3 -m pytest -q              # 10 tests
```

## Layout

- `stockcast/data.py` — synthetic generator and the SKU split.
- `stockcast/models.py` — ridge on lag/calendar features, seasonal naive, moving average.
- `stockcast/backtest.py` — rolling origin, stockout repair, MAE/RMSE/WAPE/MASE.
- `tests/test_stockcast.py` — reproducibility, censoring, metric maths, baseline win.
