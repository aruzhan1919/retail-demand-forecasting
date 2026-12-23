import numpy as np
import pandas as pd


def load_sales(path):
    """Read the CSV export and retain gaps in the daily calendar."""
    rows = pd.read_csv(path, usecols=["date", "store_nbr", "item_nbr", "unit_sales"])
    rows["date"] = pd.to_datetime(rows.date, format="%Y-%m-%d")
    if rows.empty or rows.isna().any().any() or not rows.item_nbr.eq(115892).all():
        raise ValueError("Expected complete observations for item 115892")
    if not np.isfinite(rows.unit_sales).all():
        raise ValueError("Non-finite sales")
    # Pivot intentionally rejects duplicate store-days.
    return rows.pivot(index="date", columns="store_nbr", values="unit_sales").asfreq("D")
