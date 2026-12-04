"""P3：历史基线 / Ridge / Lasso；--demo 是手工模拟预测，不会训练模型。"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge, Lasso, LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, log_loss

from p5_validation_evaluation import PRED_COLUMNS

ROOT = Path(__file__).resolve().parent
PREDICTION_COLUMNS = PRED_COLUMNS.copy()
KEY = ["asset", "timestamp", "horizon"]
HORIZONS = [5, 15, 30]
MODES = ["per_asset", "pooled", "pooled_id"]
EPS = 1e-8
RIDGE_ALPHAS = [0.1, 1, 10, 100, 1000]
LASSO_ALPHAS = [0.0001, 0.001, 0.01, 0.1]
#LOGISTIC_CS = [0.01, 0.1, 1, 10]
N_SPLITS = 3


def create_classifier(penalty, c):
    """Probability model paired with Ridge (L2) or Lasso (L1)."""
    return LogisticRegression(penalty=penalty, C=c, solver="liblinear",
                              max_iter=10000, random_state=42)

#1
def load_data(features_path, splits_path):

    features = pd.read_csv(features_path)
    splits = pd.read_csv(splits_path)

    for df in [features, splits]:
        df["asset"] = df["asset"].astype(str)
        df["timestamp"] = pd.to_datetime(
            df["timestamp"], utc=True)
        df["horizon"] = df["horizon"].astype(int)

    features["target_end"] = pd.to_datetime(
        features["target_end"], utc=True)

    feature_cols = [
        col for col in features.columns
        if col.startswith("x_")
        and pd.api.types.is_numeric_dtype(features[col])
    ]

    if not feature_cols:
        raise ValueError("No numeric x_ features found.")

    features[feature_cols] = features[feature_cols].replace(
        [np.inf, -np.inf], np.nan)

    if features.duplicated(KEY).any():
        raise ValueError("Duplicate keys in features.csv.")

    #fold_col = next(
        #(c for c in ["fold", "fold_id", "split_id"]
         #if c in splits.columns),
        #None)

    #split_col = next(
        #(c for c in ["split", "role", "subset", "partition"]
         #if c in splits.columns),
        #None)
    
    fold_col = "fold"
    split_col = "split"

    if fold_col is None or split_col is None:
        raise ValueError(
            "Cannot identify fold or split column in P5.")

    experiment_cols = [
        c for c in [
            "experiment",
            "scheme",
            "split_type",
            "heldout_asset",
            "held_out_asset",
            "test_asset"]

        if c in splits.columns]

    group_cols = experiment_cols + [fold_col]

    if splits.duplicated(KEY + group_cols).any():
        raise ValueError("Duplicate keys within a P5 fold.")

    data = splits.merge(
        features,
        on=KEY,
        how="left",
        validate="many_to_one",
        indicator=True)

    if (data["_merge"] != "both").any():
        raise ValueError(
            "Some P5 split keys do not match P2 features.")

    data = data.drop(columns="_merge")
    data["_role"] = (
        data[split_col]
        .astype(str)
        .str.lower()
        .replace({
            "training": "train",
            "validation": "val",
            "valid": "val",
            "testing": "test",
            "final_test": "test",
            "holdout": "test"
        }))

    if not data["_role"].isin(["train", "val", "test"]).all():
        raise ValueError("Unknown P5 split labels.")

    label_cols = ["rv", "y_log", "baseline_pred_log"]

    for col in label_cols:
        data[col] = pd.to_numeric(
            data[col], errors="coerce")

    valid = (
        np.isfinite(data[label_cols]).all(axis=1)
        & data["target_end"].notna()
        & (data["rv"] >= 0))

    if not valid.all():
        raise ValueError(
            "Invalid targets or baselines. "
            "Run P2 with --model-ready before generating splits.")

    expected_end = (
        data["timestamp"]
        + pd.to_timedelta(data["horizon"], unit="min"))

    if not data["target_end"].eq(expected_end).all():
        raise ValueError("Unexpected target_end values.")

    data = data.sort_values(
        ["timestamp", "asset", "horizon"]
    ).reset_index(drop=True)

    print(f"Loaded rows: {len(data):,}")
    print(f"Assets: {data['asset'].nunique()}")
    print(f"Features: {len(feature_cols)}")

    return data, feature_cols, group_cols

#2
class Preprocessor:
    def __init__(self, feature_cols, mode):
        self.feature_cols = feature_cols
        self.mode = mode

    def fit(self, train):
        # Fit time-of-day volume normalization on this training fold only.
        self.volume_tod_stats = None
        if "x_volume_tod_z" in self.feature_cols:
            self.volume_tod_stats = train.groupby(
                ["asset", "x_minute_of_day"])["x_trade_volume"].agg(["mean", "std", "count"])
        train = self._fold_features(train)
        self.columns = [
            c for c in self.feature_cols
            if train[c].notna().any()]

        if not self.columns:
            raise ValueError("No usable training features.")

        X = train[self.columns].copy()

        self.medians = X.median()

        X = X.fillna(self.medians)

        self.means = X.mean()

        self.stds = X.std(ddof=0).replace(0, 1)

        self.asset_stats = {}

        self.assets = sorted(train["asset"].unique())

        if self.mode == "pooled_id":
            for asset, group in train.groupby("asset"):
               
                A = group[self.columns].copy()
                median = A.median().fillna(self.medians)
                
                A = A.fillna(median)
                mean = A.mean()
                std = A.std(ddof=0).replace(0, 1)

                self.asset_stats[asset] = (
                    median, mean, std)
        return self

    def transform(self, data):
        data = self._fold_features(data)
        X = data[self.columns].copy()
        X = X.fillna(self.medians)
        X = (X - self.means) / self.stds

        if self.mode == "pooled_id":
            for asset, group in data.groupby("asset"):
                if asset not in self.asset_stats:
                    continue

                median, mean, std = self.asset_stats[asset]
                A = group[self.columns].fillna(median)
                X.loc[group.index, self.columns] = (
                    (A - mean) / std)
                
            for asset in self.assets:
                X[f"id_{asset}"] = (
                    data["asset"] == asset
                ).astype(float)

        return X.to_numpy(dtype=float)

    def _fold_features(self, data):
        if self.volume_tod_stats is None:
            return data
        data = data.copy()
        keys = pd.MultiIndex.from_frame(data[["asset", "x_minute_of_day"]])
        stats = self.volume_tod_stats.reindex(keys)
        std = stats["std"].where((stats["count"] >= 5) & (stats["std"] > 0))
        data["x_volume_tod_z"] = (
            data["x_trade_volume"].to_numpy() - stats["mean"].to_numpy()) / std.to_numpy()
        return data

#3
def temporal_cv(train):
    timestamps = pd.DatetimeIndex(
        train["timestamp"].unique()
    ).sort_values()

    if len(timestamps) < 4:
        raise ValueError(
            "Insufficient timestamps for time-series CV.")

    cv = TimeSeriesSplit(n_splits=N_SPLITS)
    
    for train_idx, val_idx in cv.split(timestamps):
        train_times = timestamps[train_idx]
        val_times = timestamps[val_idx]
        val_start = val_times[0]

        inner_train = train[
            train["timestamp"].isin(train_times)
            & (train["target_end"] < val_start)]

        inner_val = train[
            train["timestamp"].isin(val_times)]

        if len(inner_train) > 0 and len(inner_val) > 0:
            yield inner_train, inner_val

#4
def create_model(model_name, alpha):
    if model_name == "ridge":
        return Ridge(alpha=alpha)

    if model_name == "lasso":
        return Lasso(
            alpha=alpha,
            max_iter=20000,
            tol=1e-4)

    raise ValueError(f"Unknown model: {model_name}")

def tune_alpha(train, feature_cols, mode):
    grids = {
        "ridge": RIDGE_ALPHAS,
        "lasso": LASSO_ALPHAS}

    scores = {
        name: {alpha: [] for alpha in grid}
        for name, grid in grids.items()}

    for inner_train, inner_val in temporal_cv(train):
        prep = Preprocessor(feature_cols, mode)
        prep.fit(inner_train)
       
        X_train = prep.transform(inner_train)
        X_val = prep.transform(inner_val)

        y_train = inner_train["y_log"]
        y_val = inner_val["y_log"]

        for name, grid in grids.items():
            for alpha in grid:

                model = create_model(name, alpha)
                model.fit(X_train, y_train)
                prediction = model.predict(X_val)
                mse = mean_squared_error(
                    y_val, prediction)

                scores[name][alpha].append(mse)

    if not scores["ridge"][RIDGE_ALPHAS[0]]:
        raise ValueError("No usable inner CV folds.")

    best_alphas = {}
    
    for name, alpha_scores in scores.items():
        best_alphas[name] = min(
            alpha_scores,
            key=lambda a: np.mean(alpha_scores[a]))

    return best_alphas
    
#5
def prediction_frame(test, model_name, pred_log):

    pred_log = np.asarray(pred_log, dtype=float)

    if len(pred_log) != len(test):
        raise ValueError("Prediction length mismatch.")

    if not np.isfinite(pred_log).all():
        raise ValueError("Non-finite predictions detected.")

    pred_log = np.maximum(pred_log, np.log(EPS))
    pred_rv = np.maximum(np.exp(pred_log) - EPS, 0)

    if not np.isfinite(pred_rv).all():
        raise ValueError("Non-finite predicted volatility.")
        
    fields = {
        "model": model_name,

        "pred_log": pred_log,
        "y_pred_log": pred_log,
        "prediction_log": pred_log,
        "y_pred": pred_log,
        "prediction": pred_log,

        "pred_rv": pred_rv,
        "rv_pred": pred_rv,
        "prediction_rv": pred_rv,

        "y_true": test["y_log"],
        "y_true_log": test["y_log"],
        "actual_log": test["y_log"],
        "actual_rv": test["rv"]}

    result = pd.DataFrame(index=test.index)

    for col in PREDICTION_COLUMNS:
        if col in fields:
            result[col] = fields[col]

        elif col in test.columns:
            result[col] = test[col]

        else:
            raise ValueError(
                f"Unknown P5 prediction column: {col}")

    for col in ["timestamp", "target_end"]:
        if col in result.columns:

            result[col] = pd.to_datetime(
                result[col], utc=True
            ).dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")

    return result.reset_index(drop=True)

#6. Historical Volatility Baseline
def historical_baseline(test):
    prediction = test["baseline_pred_log"].to_numpy()

    return prediction_frame(
        test,
        "historical_baseline",
        prediction)


#7. Train Regression Models
def train_linear_models(
    train,
    test,
    feature_cols,
    mode
):

    import warnings
    from sklearn.exceptions import ConvergenceWarning


    best_alphas = tune_alpha(
        train, feature_cols, mode)

    prep = Preprocessor(feature_cols, mode)
    prep.fit(train)

    X_train = prep.transform(train)
    X_test = prep.transform(test)

    y_train = train["y_log"]

    feature_names = prep.columns.copy()

    if mode == "pooled_id":
        feature_names.extend([
            f"id_{asset}"
            for asset in prep.assets])

    if len(feature_names) != X_train.shape[1]:

        raise ValueError(
            "Feature names do not match training matrix.")

    predictions = []
    parameters = []
    coefficients = []

    for name in ["ridge", "lasso"]:
        alpha = best_alphas[name]
        model = create_model(name, alpha)

        with warnings.catch_warnings(record=True) as caught:

            warnings.simplefilter(
                "always", ConvergenceWarning)

            model.fit(X_train, y_train)

        converged = not any(
            issubclass(w.category, ConvergenceWarning)
            for w in caught)

        if not converged:

            print(
                f"Warning: {name}_{mode} "
                f"did not converge.")

        pred_log = model.predict(X_test)
        model_name = f"{name}_{mode}"

        predictions.append(
            prediction_frame(
                test,
                model_name,
                pred_log)
        )

        parameters.append({
            "model": model_name,
            "alpha": alpha,
            "n_train": len(train),
            "n_test": len(test),
            "n_features": X_train.shape[1],
            "n_nonzero": int(
                np.count_nonzero(model.coef_)
            ),

            "intercept": float(model.intercept_),
            "converged": converged
        })

        for feature, coefficient in zip(
            feature_names,
            model.coef_):

            coefficients.append({
                "model": model_name,
                "feature": feature,
                "coefficient": float(coefficient),
                "alpha": alpha
            })

    return predictions, parameters, coefficients

#9.
def check_split(train, test, horizon, is_loao):
    if train.empty or test.empty:
        raise ValueError("Empty training or evaluation set.")

    overlap = train[KEY].merge(
        test[KEY], on=KEY)

    if not overlap.empty:
        raise ValueError("Training/evaluation overlap.")

    if is_loao:
        train_assets = set(train["asset"])
        test_assets = set(test["asset"])

        if train_assets & test_assets:
            raise ValueError("Invalid leave-one-asset-out split.")

        if len(test_assets) != 1:
            raise ValueError("LOAO must omit exactly one asset.")
            
    train_end = train["timestamp"].max()
    test_start = test["timestamp"].min()
    if test_start - train_end < pd.Timedelta(minutes=horizon):
        raise ValueError(f"Insufficient temporal gap for H={horizon}.")
    if train["target_end"].max() >= test_start:
        raise ValueError("Training targets overlap evaluation period.")


#10
QUOTE_FEATURES = {
    "x_relative_spread",
    "x_spread_change_1m",
    "x_midpoint_ret_1m",
    "x_quote_volume_imbalance",
    "x_quote_ticks_imbalance"
}

QUOTE_PREFIXES = (
    "x_relative_spread_mean_",
    "x_relative_spread_std_")

def select_features(feature_cols, no_quotes=False):
    if not no_quotes:
        return feature_cols.copy()

    selected = [
        col for col in feature_cols
        if col not in QUOTE_FEATURES
        and not col.startswith(QUOTE_PREFIXES)]

    removed = [
        col for col in feature_cols
        if col not in selected]

    if not removed:
        raise ValueError(
            "No P2 quote features found for ablation.")

    if not selected:
        raise ValueError(
            "No features remain after ablation.")

    print(f"Original features: {len(feature_cols)}")
    print(f"Quote features removed: {len(removed)}")
    print(f"Remaining features: {len(selected)}")

    return selected

#11
def run(
    features_path=None,
    splits_path=None,
    out_path=None,
    #classification=False,
    no_quotes=False,
    loao_features_dir=None):

    features_path = Path(
        features_path or ROOT / "data/features.csv")

    splits_path = Path(
        splits_path or ROOT / "results/splits.csv")

    if out_path is None:
        output_dir = ROOT / "results"

        if no_quotes:
            output_dir = output_dir / "no_quotes"

        out_path = output_dir / "predictions_linear.csv"

    out_path = Path(out_path)

    data, feature_cols, group_cols = load_data(
        features_path,
        splits_path)

    feature_cols = select_features(
        feature_cols,
        no_quotes)

    n_assets = data["asset"].nunique()
    print(f"Number of assets: {n_assets}")

    if n_assets != 17:
        print(
            f"Warning: Expected 17 assets, "
            f"but found {n_assets}.")

    all_predictions = []
    all_parameters = []
    all_coefficients = []
    #all_classification = []

    for fold_key, fold_data in data.groupby(
        group_cols,
        dropna=False,
        sort=False):

        if not isinstance(fold_key, tuple):
            fold_key = (fold_key,)

        metadata = dict(
            zip(group_cols, fold_key))

        print(f"\nProcessing fold: {metadata}")

        for horizon in HORIZONS:
            subset = fold_data[
                fold_data["horizon"] == horizon
            ].copy()

            if subset.empty:
                continue

            train = subset[
                subset["_role"] == "train"]

            evaluation = subset[
                subset["_role"].isin(["val", "test"])]

            if train.empty or evaluation.empty:
                raise ValueError(
                    f"Missing training or evaluation rows: "
                    f"{metadata}, H={horizon}")

            train_assets = set(train["asset"])
            test_assets = set(evaluation["asset"])

            experiment_name = " ".join(
                str(value).lower()
                for value in metadata.values())

            is_loao = (
                train_assets.isdisjoint(test_assets)

                or any(
                    name in experiment_name

                    for name in [
                        "loao",
                        "leave_one",
                        "leave-one"
                    ]
                )
            )

            check_split(
                train,
                evaluation,
                horizon,
                is_loao)

            current_features = feature_cols.copy()

            if is_loao:
                heldout_asset = next(iter(test_assets))

                print(
                    f"Held-out asset: {heldout_asset}")

                if loao_features_dir is not None:
                    
                    peer_path = (
                        Path(loao_features_dir)
                        / f"features_exclude_{heldout_asset}.csv"
                    )

                    if not peer_path.exists():
                        raise FileNotFoundError(
                            f"Missing LOAO features: {peer_path}")

                    peer_data = pd.read_csv(
                        peer_path,
                        usecols=[
                            *KEY,
                            *current_features
                        ])

                    peer_data["asset"] = (
                        peer_data["asset"].astype(str))

                    peer_data["timestamp"] = pd.to_datetime(
                        peer_data["timestamp"],
                        utc=True)

                    peer_data["horizon"] = (
                        peer_data["horizon"].astype(int))

                    peer_data[current_features] = (
                        peer_data[current_features]

                        .replace(
                            [np.inf, -np.inf],
                            np.nan)
                    )

                    subset = subset.drop(
                        columns=current_features
                        
                    ).merge(
                        peer_data,
                        on=KEY,
                        how="left",
                        validate="one_to_one",
                        indicator=True
                    )

                    if (subset["_merge"] != "both").any():
                        raise ValueError(
                            "LOAO feature keys do not match.")

                    subset = subset.drop(columns="_merge")
                    train = subset[
                        subset["_role"] == "train"]

                    evaluation = subset[
                        subset["_role"].isin(["val", "test"])]

                    print(
                        f"Using P2 LOAO features: {peer_path}")

                else:
                    current_features = [
                        col for col in current_features

                        if not col.startswith(
                            "x_other_assets_")

                        and col != "x_volume_tod_z"
                    ]

                    print(
                        "Warning: Dedicated LOAO features "
                        "not supplied. Removing peer-dependent "
                        "features and volume TOD normalization.")

            all_predictions.append(
                historical_baseline(evaluation))

            #if classification:
                #threshold = train["rv"].quantile(0.9)

            for mode in MODES:
                if is_loao and mode == "per_asset":
                    continue

                if mode == "per_asset":
                    tasks = []

                    for asset, test_asset in evaluation.groupby(
                        "asset"):

                        train_asset = train[
                            train["asset"] == asset]

                        if train_asset.empty:

                            raise ValueError(
                                f"No training rows for {asset}")

                        tasks.append(
                            (asset, train_asset, test_asset))

                else:
                    tasks = [
                        ("ALL", train, evaluation)]

                for asset, tr, te in tasks:
                    print(
                        f"H={horizon} | "
                        f"Mode={mode} | "
                        f"Asset={asset}")                    

                    predictions, parameters, coefficients = (
                        train_linear_models(
                            tr,
                            te,
                            current_features,
                            mode
                        ))

                    all_predictions.extend(predictions)
                    model_metadata = {
                        **metadata,
                        "horizon": horizon,
                        "asset": asset,
                        "feature_set": (
                            "no_quotes"
                            
                            if no_quotes
                            
                            else "all"
                        ),

                        "loao": is_loao}

                    for row in parameters:
                        row.update(model_metadata)
                        all_parameters.append(row)

                    for row in coefficients:
                        row.update(model_metadata)
                        all_coefficients.append(row)

                    #if classification:
                        #cls = train_classifier(
                            #tr,
                            #te,
                            #current_features,
                            #mode,
                            #threshold)

                        #for key, value in metadata.items():
                            #cls[key] = value

                        #cls["role"] = te["_role"].to_numpy()
                        #all_classification.append(cls)

    if not all_predictions:
        raise ValueError(
            "No predictions generated.")

    predictions = pd.concat(
        all_predictions,
        ignore_index=True)

    if list(predictions.columns) != list(PREDICTION_COLUMNS):
        raise ValueError(
            "Prediction columns do not match P5.")

    if predictions.duplicated().any():
        raise ValueError(
            "Duplicate prediction rows detected. "
            "Check P5 experiment identifiers.")

    out_path.parent.mkdir(
        parents=True,
        exist_ok=True)

    predictions.to_csv(
        out_path,
        index=False)

    parameter_path = (
        out_path.parent
        / "linear_hyperparameters.csv")

    pd.DataFrame(all_parameters).to_csv(
        parameter_path,
        index=False)

    coefficient_path = (
        out_path.parent
        / "linear_coefficients.csv")

    pd.DataFrame(all_coefficients).to_csv(
        coefficient_path,
        index=False)

    #if classification and all_classification:
        #classification_path = (
            #out_path.parent
            #/ "linear_classification.csv")

        #pd.concat(
            #all_classification,
            #ignore_index=True
        #).to_csv(
            #classification_path,
            #index=False)

        #print(f"Classification: {classification_path}")

    print("\nP3 completed successfully.")
    print(f"Predictions: {out_path}")
    print(f"Hyperparameters: {parameter_path}")
    print(f"Coefficients: {coefficient_path}")
    print(f"Prediction rows: {len(predictions):,}")
    print(f"Trained models: {len(all_parameters):,}")

#12
def demo():
    from placeholder_predictions import demo as run_demo

    run_demo(
        "linear",
        ROOT,
        PREDICTION_COLUMNS)

#13
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__)

    parser.add_argument(
        "--demo",
        action="store_true")

    parser.add_argument(
        "--placeholder",
        action="store_true",
        help="Generate placeholder predictions")

    parser.add_argument(
        "--features",
        type=Path,
        default=ROOT / "data/features.csv")

    parser.add_argument(
        "--splits",
        type=Path,
        default=ROOT / "results/splits.csv")

    parser.add_argument(
        "--out",
        type=Path,
        default=None)

    #parser.add_argument(
        #"--classification",
        #action="store_true",
        #help="Run high-volatility classification")
    

    parser.add_argument(
        "--no-quotes",
        action="store_true",
        help="Run quote feature ablation")

    parser.add_argument(
        "--loao-features-dir",
        type=Path,
        default=None,
        help="Directory containing P2 LOAO feature files")

    args = parser.parse_args()

    if args.demo and args.placeholder:
        parser.error(
            "--demo and --placeholder cannot be used together")

    if ((args.demo or args.placeholder)
        and (args.no_quotes
            or args.loao_features_dir is not None)
    ):

        parser.error(
            "Experiment options require real model training.")

    if args.demo:
        demo()

    elif args.placeholder:
        from placeholder_predictions import run as placeholder
        output = args.out or (

            ROOT
            / "results/placeholder/predictions_linear.csv")

        placeholder(
            "linear",
            args.features,
            args.splits,
            output)

    else:
        run(
            features_path=args.features,
            splits_path=args.splits,
            out_path=args.out,
            #classification=args.classification,
            no_quotes=args.no_quotes,
            loao_features_dir=args.loao_features_dir)
