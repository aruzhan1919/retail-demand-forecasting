# Retail demand for Favorita stores

How much of the variation in daily unit sales for item 115892 can store characteristics and past demand explain?

## Data and approach

The [notebook](unit_sales_prediction_analysis%20%281%29.ipynb) joins Favorita sales with stores, holiday events and oil prices. It builds calendar and lag features, examines regression residuals and compares tree ensembles with a dense Keras network. The final plot overlays predictions and recorded sales.

## Results

The initial random forest recorded R² **0.551** and MSE **45.48** on a random 20% test split. After feature removal, its R² was 0.540. Gradient boosting and the neural network each reached about 0.545.

The notebook computes category means from sales before splitting, so test labels influence preprocessing. To measure future demand accuracy, reserve later dates and fit all encodings on earlier dates only.

## Run locally

The supplied `.xls` files have comma-separated headers. Create local CSV copies with the names used by the notebook, then run the cells in order. Training the neural network may produce slightly different scores.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp 'item_115892_train (2).xls' item_115892_train.csv
cp stores.xls stores.csv
cp holidays_events.xls holidays_events.csv
cp oil.xls oil.csv
python -m jupyterlab 'unit_sales_prediction_analysis (1).ipynb'
```
