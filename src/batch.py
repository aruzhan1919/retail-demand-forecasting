"""Score a complete calendar week from the latest sales history."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import load_sales
from .features import weekly_panel
from .predict import FEATURES


def score(sales, artifact, out):
    cutoff, model, mean, std = joblib.load(artifact)
    origin = sales.index[-1]
    if origin < cutoff or (origin - cutoff).days % 7:
        raise ValueError("Use the training cutoff or a later cutoff on the same weekday")
    batch = weekly_panel(sales.tail(28))
    features = batch[FEATURES]
    result = batch[["origin", "date", "store", "horizon"]].copy()
    with threadpool_limits(limits=2):
        result["prediction"] = model.predict(features)
    # Compare sales features only. Store numbers are categorical identifiers.
    numeric = features.loc[:, "last":]
    observed = numeric.mean()
    shift = (observed - mean[observed.index]) / std[observed.index].replace(0, float("nan"))
    report = pd.DataFrame({"training_mean": mean[observed.index], "batch_mean": observed,
                           "shift_in_training_sd": shift, "missing_share": numeric.isna().mean()})
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / "batch.csv", index=False, float_format="%.6f")
    report.to_csv(out / "drift.csv", index_label="feature", float_format="%.6f")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("history", type=Path)
    parser.add_argument("--artifact", type=Path, default=Path("reports/weekly.joblib"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args()
    score(load_sales(args.history), args.artifact, args.out)
