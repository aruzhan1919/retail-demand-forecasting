import numpy as np
import pandas as pd


def weekly_panel(sales):
    """Each origin is the last observed calendar day before a forecast week."""
    blocks = []
    for stop in reversed(range(len(sales), 27, -7)):
        history = sales.iloc[stop-28:stop]
        origin = history.index[-1]
        values = history.to_numpy().T
        last = history.ffill().iloc[-1].to_numpy()
        mean7 = history.tail(7).mean().to_numpy()
        mean28 = history.mean().to_numpy()
        block = pd.DataFrame({
            "origin": origin,
            "store": np.repeat(history.columns.to_numpy(), 7),
            "horizon": np.tile(np.arange(1, 8), len(history.columns)),
            "last": np.repeat(last, 7),
            "mean7": np.repeat(mean7, 7),
            "mean28": np.repeat(mean28, 7),
            "std28": np.repeat(history.std().to_numpy(), 7),
            "count28": np.repeat(history.count().to_numpy(), 7),
            "weekday_mean": history.groupby(history.index.dayofweek).transform("mean")
                                   .tail(7).to_numpy().T.ravel(),
        })
        for lag in (7, 14, 21, 28):
            block[f"lag{lag}"] = values[:, 28-lag:35-lag].ravel()
        blocks.append(block.loc[block.count28 > 0])
    if not blocks:
        raise ValueError("Need at least 28 days of history")
    panel = pd.concat(blocks, ignore_index=True)
    panel["date"] = panel.origin + pd.to_timedelta(panel.horizon, unit="D")
    panel["weekday"] = panel.date.dt.dayofweek
    panel["month"] = panel.date.dt.month
    panel["day"] = panel.date.dt.day
    # Attach labels only after building every feature.
    labels = sales.stack(future_stack=True).rename("actual")
    return panel.join(labels, on=["date", "store"])
