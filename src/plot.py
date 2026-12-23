"""Run after the default backtest with python -m src.plot."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

reports = Path("reports")
fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
for ax, key, title in zip(axes, ["origin", "horizon"], ["By forecast origin", "By days ahead"]):
    data = pd.read_csv(reports / f"by_{key}.csv").pivot(index=key, columns="model", values="mae")
    if key == "origin":
        data.index = pd.to_datetime(data.index).strftime("%d %b")
    for name, label, color in [("moving7", "7-day mean", "#bf5524"), ("hist", "Boosting", "#00685f")]:
        ax.plot(data.index, data[name], "o-", label=label, color=color, lw=2, ms=5)
    ax.set_title(title, loc="left")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="y", alpha=.22)
    ax.set_ylim(3, 8)
    ax.tick_params(labelsize=9)
axes[0].set_ylabel("Mean absolute error (units)")
axes[1].legend(frameon=False, ncol=2)
fig.suptitle("Favorita  /  Item 115892     •     June–August 2017", weight="bold")
fig.savefig(reports / "weekly.png", dpi=160)
