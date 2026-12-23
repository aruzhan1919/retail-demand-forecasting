import numpy as np
import pandas as pd


def scores(frame, models, group=None):
    rows = []
    groups = frame.groupby(group) if group else [(None, frame)]
    for key, part in groups:
        total = part.actual.abs().sum()
        for name in models:
            error = part[name] - part.actual
            if not np.isfinite(error).all():
                raise ValueError("Each model must predict every scored row")
            rows.append({
                **({group: key} if group else {}), "model": name, "n": len(part),
                "mae": error.abs().mean(), "rmse": np.sqrt((error**2).mean()),
                "wape_pct": 100 * error.abs().sum() / total if total else np.nan,
                "bias": error.mean()
            })
    return pd.DataFrame(rows)
