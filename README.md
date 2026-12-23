# Retail demand forecasting

How well can we forecast a week of net unit sales for Favorita item 115892 using only past sales and the calendar?

A pooled gradient boosting model reduced mean absolute error by **8.1%** against the strongest baseline, a trailing seven-day mean. It won in **7 of 8 weeks**, but only **32 of 53 stores**. These are rolling backtest results for one item, not an estimate for the entire catalog.

![Weekly and horizon errors for boosting and the trailing mean](reports/weekly.png)

## Out-of-time results

June 21 – August 15, 2017 · 2,703 scored store-days · lower is better

| Forecast | MAE (units) | RMSE (units) | WAPE |
| --- | ---: | ---: | ---: |
| Last observation | 6.57 | 13.64 | 64.26% |
| Same weekday last week | 6.73 | 16.35 | 65.83% |
| Trailing seven-day mean | 5.72 | 12.63 | 55.94% |
| Histogram gradient boosting | **5.26** | **11.88** | **51.40%** |

The seasonal rule was the weakest by MAE. Boosting reduced its MAE by 21.9%. The smaller gain over the moving average is a better measure of added value. At horizon four, the average still won (5.09 vs 5.40). Every cutoff is a Tuesday, so horizon four is always Saturday. A different cutoff schedule would help distinguish horizon effects from weekday effects.

Store 45 had the largest model MAE (18.37 units). Compare volumes and relative errors before prioritizing interventions. On July 14 the model missed by 12.12 units on average, the largest daily error. The data alone cannot establish why.

Explore [store](reports/by_store.csv), [date](reports/by_date.csv), [lead time](reports/by_horizon.csv) and [weekly](reports/by_origin.csv) errors. Bias is forecast minus actual. WAPE divides total absolute error by total absolute sales, including returns in magnitude. A zero denominator yields a blank. Metrics pool individual observed rows equally.

## Reproduce locally

From the repository root with Python 3.12, run these commands in a fresh environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-forecast.txt
python -m unittest discover -s tests -v
python -m src.train
# Optional plot refresh
python -m pip install matplotlib
python -m src.plot
```

The original [sales extract](https://github.com/aruzhan1919/retail-demand-forecasting/blob/main/item_115892_train%20%282%29.xls) is CSV text despite its extension. It contains 75,290 rows from January 2013 through August 15, 2017. No Excel conversion or external joins are required. Source dataset: [Corporación Favorita Grocery Sales Forecasting](https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting).

[Configuration](configs/weekly.json) sets the input, number of backtest weeks, boosting iterations, model and seed. The command writes [row-level forecasts](reports/backtest.csv), summary tables and a [forecast for August 16–22, 2017](reports/next_week.csv) after refitting on all available observations. That final week has no labels in this extract.

## What was known at prediction time?

1. Reindex each store on the daily calendar. A missing row is unknown. Recorded negative sales remain in the target.
2. From each Tuesday close, generate seven direct predictions per eligible store. All seven share the same information cutoff. Refit on expanding history using only training labels dated on or before the cutoff.
3. Use store as a categorical feature, date components, lead time, last observed sales, lags at 7/14/21/28 calendar days, recent means, 28-day dispersion, observation count and same-weekday history. No global target encoding, random validation or future promotions enter the model.
4. Require at least one observation in the prior 28 days. Seasonal and mean rules fall back to the last observation if needed. The model handles missing lags directly.
5. Score all methods on identical rows. Of 2,961 issued predictions, 258 had no recorded outcome. Two of 2,705 recorded outcomes lacked sufficient history. Results are conditional on observed sales and exclude cold starts. If missing days represent zero sales, this evaluation may be optimistic.

## Optional experiments

The default benchmark uses scikit-learn. To try LightGBM, install `lightgbm`, copy the JSON config to `configs/light.json`, change `model` to `lightgbm` and run `python -m src.train --config configs/light.json --out reports-light`. To log parameters and metrics locally, install `mlflow` and append `--mlflow` to the training command. Open the local database with `mlflow ui --backend-store-uri sqlite:///tracking.db`. These optional integrations were not run for the results above.

## Original exploration

The [original notebook](https://github.com/aruzhan1919/retail-demand-forecasting/blob/main/unit_sales_prediction_analysis%20%281%29.ipynb) compares random forests, gradient boosting and a neural network. Its random split and full-sample target encodings make its scores unsuitable for comparison with future forecasts. This independent batch pipeline leaves the notebook intact.

To rerun the original notebook, use a separate environment with the original dependencies and CSV filenames.

```bash
python -m pip install -r requirements.txt
cp 'item_115892_train (2).xls' item_115892_train.csv
cp stores.xls stores.csv
cp holidays_events.xls holidays_events.csv
cp oil.xls oil.csv
python -m jupyterlab 'unit_sales_prediction_analysis (1).ipynb'
```
