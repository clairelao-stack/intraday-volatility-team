"""P4：XGBoost；--demo 是手工模拟预测，不会训练模型。"""
import argparse
import os
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor, XGBClassifier

from p5_validation_evaluation import PRED_COLUMNS
from p3_linear import (
    load_data,
    Preprocessor,
    temporal_cv,
    prediction_frame,
    check_split,
    select_features)

from p1_data import HORIZONS

ROOT = Path(__file__).resolve().parent
PREDICTION_COLUMNS = PRED_COLUMNS.copy()
KEY = ["asset", "timestamp", "horizon"]
MODES = ["per_asset", "pooled", "pooled_id"]
RANDOM_STATE = 42
PARAM_GRID = {
    "n_estimators": [100, 300],
    "max_depth": [3, 6],
    "learning_rate": [0.03, 0.1]}

#2
def create_xgb_model(params):
    return XGBRegressor(

        objective="reg:squarederror",
        eval_metric="rmse",
        n_estimators=params["n_estimators"],
        
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        subsample=0.8,
        
        colsample_bytree=0.8,
        reg_alpha=0.0,
        reg_lambda=1.0,
        
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=int(os.environ.get("INTRADAY_N_JOBS", "2")))

#3
def create_classifier(params):
    return XGBClassifier(**params, objective="binary:logistic", eval_metric="logloss",
                         tree_method="hist", subsample=0.8, colsample_bytree=0.8,
                         random_state=42, n_jobs=int(os.environ.get("INTRADAY_N_JOBS", "2")))


def tune_xgb(train, feature_cols, mode):
    param_names = list(PARAM_GRID.keys())
    combinations = [
        dict(zip(param_names, values))

        for values in product(
            *PARAM_GRID.values())]

    scores = {i: [] for i in range(len(combinations))}

    for inner_train, inner_val in temporal_cv(train):

        prep = Preprocessor(feature_cols, mode)
        prep.fit(inner_train)

        X_train = prep.transform(inner_train)
        X_val = prep.transform(inner_val)

        y_train = inner_train["y_log"]
        y_val = inner_val["y_log"]

        for i, params in enumerate(combinations):

            model = create_xgb_model(params)
            model.fit(X_train, y_train)

            prediction = model.predict(X_val)
            mse = mean_squared_error(
                y_val, prediction)

            scores[i].append(mse)

    usable = {
        i: np.mean(values)
        for i, values in scores.items()
        if values}

    if not usable:
        raise ValueError(
            "No usable inner CV folds for XGBoost.")

    best_index = min(
        usable,
        key=usable.get)

    best_params = combinations[best_index]
    print(f"Best XGBoost parameters: {best_params}")

    return best_params

#4
def train_xgb_models(
    train,
    test,
    feature_cols,
    mode):

    best_params = tune_xgb(
        train,
        feature_cols,
        mode)

    prep = Preprocessor(feature_cols, mode)
    prep.fit(train)

    X_train = prep.transform(train)
    X_test = prep.transform(test)

    y_train = train["y_log"]

    feature_names = list(prep.columns)

    if mode == "pooled_id":
        feature_names.extend([
            f"id_{asset}"
            for asset in prep.assets])

    if len(feature_names) != X_train.shape[1]:
        raise ValueError(
            "Feature names do not match training matrix.")

    model = create_xgb_model(best_params)
    model.fit(X_train, y_train)

    pred_log = model.predict(X_test)
    model_name = f"xgboost_{mode}"

    predictions = prediction_frame(
        test,
        model_name,
        pred_log)

    parameters = {
        "model": model_name,
        **best_params,
        "n_train": len(train),
        "n_test": len(test),
        "n_features": X_train.shape[1]}

    importance = []

    for feature, value in zip(
        feature_names,
        model.feature_importances_):

        importance.append({
            "model": model_name,
            "feature": feature,
            "importance": float(value)})

    return predictions, parameters, importance

#5
def prepare_loao_features(
    subset,
    feature_cols,
    heldout_asset,
    loao_features_dir=None):

    current_features = feature_cols.copy()

    if loao_features_dir is None:
        current_features = [
            col for col in current_features

            if not col.startswith("x_other_assets_")
            and col != "x_volume_tod_z"]

        print(
            "Warning: Dedicated LOAO features not supplied. "
            "Removing peer-dependent features and "
            "volume TOD normalization.")

        return subset, current_features

    peer_path = (
        Path(loao_features_dir)
        / f"features_exclude_{heldout_asset}.csv")

    if not peer_path.exists():
        raise FileNotFoundError(
            f"Missing LOAO features: {peer_path}")

    peer_data = pd.read_csv(
        peer_path,
        usecols=[
            *KEY,
            *current_features])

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
        indicator=True)

    if (subset["_merge"] != "both").any():
        raise ValueError(
            "LOAO feature keys do not match.")

    subset = subset.drop(columns="_merge")
    print(f"Using P2 LOAO features: {peer_path}")

    return subset, current_features

#6
def run(
    features_path=None,
    splits_path=None,
    out_path=None,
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

        out_path = (
            output_dir / "predictions_tree.csv")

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
    all_importance = []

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
                        "leave-one"]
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

                subset, current_features = (
                    prepare_loao_features(
                        subset,
                        current_features,
                        heldout_asset,
                        loao_features_dir)
                )

                train = subset[
                    subset["_role"] == "train"]

                evaluation = subset[
                    subset["_role"].isin(["val", "test"])]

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

                    predictions, parameters, importance = (
                        train_xgb_models(
                            tr,
                            te,
                            current_features,
                            mode)
                    )

                    all_predictions.append(predictions)
                    
                    model_metadata = {
                        **metadata,
                        "horizon": horizon,
                        "asset": asset,
                        "feature_set": (
                            "no_quotes"
                            if no_quotes
                            else "all"),

                        "loao": is_loao}

                    parameters.update(model_metadata)
                    all_parameters.append(parameters)

                    for row in importance:
                        row.update(model_metadata)
                        all_importance.append(row)

    if not all_predictions:
        raise ValueError(
            "No XGBoost predictions generated.")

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
        / "tree_hyperparameters.csv")

    pd.DataFrame(all_parameters).to_csv(
        parameter_path,
        index=False)

    importance_path = (
        out_path.parent
        / "tree_feature_importance.csv")

    pd.DataFrame(all_importance).to_csv(
        importance_path,
        index=False)

    print("\nP4 completed successfully.")
    print(f"Predictions: {out_path}")
    print(f"Hyperparameters: {parameter_path}")
    print(f"Feature importance: {importance_path}")
    print(f"Prediction rows: {len(predictions):,}")
    print(f"Trained models: {len(all_parameters):,}")

#7
def demo():
    from placeholder_predictions import demo as run_demo

    run_demo(
        "tree",
        ROOT,
        PREDICTION_COLUMNS)
        
#8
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

    if (
        (args.demo or args.placeholder)

        and (
            args.no_quotes
            
            or args.loao_features_dir is not None)
    ):

        parser.error("Experiment options require real model training.")

    if args.demo:
        demo()
        
    elif args.placeholder:
        from placeholder_predictions import run as placeholder

        output = args.out or (
            ROOT
            / "results/placeholder/predictions_tree.csv")

        placeholder(
            "tree",
            args.features,
            args.splits,
            output)
    else:
        run(
            features_path=args.features,
            splits_path=args.splits,
            out_path=args.out,
            no_quotes=args.no_quotes,
            loao_features_dir=args.loao_features_dir)
