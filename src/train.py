import argparse
import json
from pathlib import Path

import pandas as pd

from .data import load_sales
from .evaluate import scores
from .features import weekly_panel
from .predict import BASELINES, forecast


def run(config, out):
    sales = load_sales(config["data"])
    panel = weekly_panel(sales)
    dates = panel.origin.drop_duplicates().sort_values().tolist()
    folds = config["folds"]
    if not 1 <= folds <= len(dates) - 2:
        raise ValueError("Insufficient history for requested folds")
    predictions = pd.concat([forecast(panel, d, config) for d in dates[-folds-1:-1]])
    scored = predictions.dropna(subset=["actual"])
    if scored.origin.nunique() != folds:
        raise ValueError("Empty validation week")
    out.mkdir(parents=True, exist_ok=True)
    models = BASELINES + [config["model"]]
    for group in [None, "store", "date", "horizon", "origin"]:
        report = scores(scored, models, group)
        name = f"by_{group}" if group else "overall"
        report.to_csv(out / f"{name}.csv", index=False, float_format="%.6f")
    predictions.to_csv(out / "backtest.csv", index=False, float_format="%.6f")
    forecast(panel, dates[-1], config, out / "weekly.joblib").drop(columns="actual").to_csv(
        out / "next_week.csv", index=False, float_format="%.6f")
    from .batch import score
    score(sales, out / "weekly.joblib", out)
    coverage = {"observed": int(sales.tail(7*folds).count().sum()),
                "scored": len(scored), "issued": len(predictions)}
    (out / "run.json").write_text(json.dumps({**config, **coverage}, indent=2))
    print(coverage)
    print((out / "overall.csv").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/weekly.json"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()
    settings = json.loads(args.config.read_text())
    run(settings, args.out)
    if args.mlflow:
        import mlflow
        mlflow.set_tracking_uri("sqlite:///" + str((args.out.parent / "tracking.db").resolve()))
        with mlflow.start_run():
            mlflow.log_params(settings)
            for row in pd.read_csv(args.out / "overall.csv").itertuples():
                for metric in ("mae", "rmse", "wape_pct"):
                    mlflow.log_metric(f"{row.model}_{metric}", getattr(row, metric))
            mlflow.log_artifact(str(args.out / "overall.csv"))
            mlflow.log_artifact(str(args.out / "drift.csv"))
