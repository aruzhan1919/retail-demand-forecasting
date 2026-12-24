import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

FEATURES = ["store", "horizon", "weekday", "month", "day", "last", "mean7",
            "mean28", "std28", "count28", "weekday_mean", "lag7", "lag14",
            "lag21", "lag28"]
BASELINES = ["naive", "seasonal", "moving7"]


def forecast(panel, origin, config, artifact=None):
    train = panel.loc[(panel.date <= origin) & panel.actual.notna()]
    future = panel.loc[panel.origin == origin]
    if train.empty or future.empty:
        raise ValueError("No eligible training or prediction rows")
    options = dict(random_state=config["seed"], learning_rate=0.075)
    if config["model"] == "hist":
        model = HistGradientBoostingRegressor(
            **options, max_iter=config["iterations"], early_stopping=False,
            categorical_features=["store"], max_leaf_nodes=15)
    elif config["model"] == "lightgbm":
        from lightgbm import LGBMRegressor
        model = LGBMRegressor(**options, n_estimators=config["iterations"],
                              num_leaves=15, n_jobs=2, verbosity=-1)
    else:
        raise ValueError("Choose hist or lightgbm")
    with threadpool_limits(limits=2):
        kwargs = {"categorical_feature": ["store"]} if config["model"] == "lightgbm" else {}
        model.fit(train[FEATURES], train.actual, **kwargs)
        if artifact is not None:
            joblib.dump((origin, model, train[FEATURES].mean(), train[FEATURES].std()), artifact)
        result = future[["origin", "date", "store", "horizon", "actual"]].copy()
        result["naive"] = future["last"]
        result["seasonal"] = future.lag7.fillna(future["last"])
        result["moving7"] = future.mean7.fillna(future["last"])
        result[config["model"]] = model.predict(future[FEATURES])
    return result
