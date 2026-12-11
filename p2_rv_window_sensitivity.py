"""Compare 5-, 15-, and 30-minute historical RV windows for H=15."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from p3_linear import (
    Preprocessor,
    check_split,
    create_model,
    is_loao_split,
    load_data,
)

HORIZON = 15
LOOKBACKS = (5, 15, 30)
RIDGE_ALPHA = 10


def compare_windows(features_path, splits_path):
    data, feature_columns, group_columns = load_data(features_path, splits_path)
    rv_columns = {window: f"x_rv_{window}m" for window in LOOKBACKS}
    missing = sorted(set(rv_columns.values()) - set(feature_columns))
    if missing:
        raise ValueError(f"Missing numeric RV columns: {', '.join(missing)}")

    # Hold other predictors fixed. Exclude own-asset RV ratios and score the
    # historical baseline separately.
    common_columns = [
        column for column in feature_columns
        if not column.startswith("x_rv_") and column != "x_past_log_rv"
    ]

    data = data.loc[
        data["horizon"].eq(HORIZON) & data["_role"].isin(["train", "val"])
    ]
    results = []

    for group_key, fold_data in data.groupby(group_columns, dropna=False):
        metadata = dict(zip(group_columns, group_key))
        train = fold_data.loc[fold_data["_role"].eq("train")]
        validation = fold_data.loc[fold_data["_role"].eq("val")]

        if train.empty or validation.empty or is_loao_split(train, validation, metadata):
            continue
        check_split(train, validation, HORIZON, is_loao=False)

        # Select the shared scoring rows before any feature imputation.
        observed = validation[list(rv_columns.values())].notna()
        shared_validation = validation.loc[observed.all(axis=1)]

        if shared_validation.empty:
            print(f"Skipping {metadata}: no validation rows have all three RV values.")
            continue

        unavailable = [column for column in rv_columns.values() if train[column].isna().all()]
        if unavailable:
            print(f"Skipping {metadata}: no observed training values for {', '.join(unavailable)}.")
            continue

        actual = shared_validation["y_log"].to_numpy()
        baseline = shared_validation["baseline_pred_log"].to_numpy()
        baseline_rmse = float(np.sqrt(np.mean((actual - baseline) ** 2)))

        fold_results = {}
        for window, column in rv_columns.items():
            prep = Preprocessor([*common_columns, column], "pooled").fit(train)
            model = create_model("ridge", RIDGE_ALPHA)
            model.fit(prep.transform(train), train["y_log"])

            prediction = model.predict(prep.transform(shared_validation))
            fold_results[window] = {
                **metadata,
                "forecast_horizon": HORIZON,
                "lookback_minutes": window,
                "ridge_alpha": RIDGE_ALPHA,
                "n_train": len(train),
                "n_validation_total": len(validation),
                "n_validation_scored": len(shared_validation),
                "validation_window_coverage": float(observed[column].mean()),
                "rmse_log": float(np.sqrt(np.mean((actual - prediction) ** 2))),
                "baseline_rmse_log": baseline_rmse,
            }

        reference_rmse = fold_results[15]["rmse_log"]
        for result in fold_results.values():
            result["delta_rmse_vs_15m"] = result["rmse_log"] - reference_rmse
            results.append(result)

    if not results:
        raise ValueError("No H=15 time-validation fold could score all three windows.")

    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("data/features.csv"))
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/p2_rv_sensitivity/shared_validation_metrics.csv"),
    )
    args = parser.parse_args()

    try:
        results = compare_windows(args.features, args.splits)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8", newline="") as output:
            results.to_csv(output, index=False)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")

    print(results.round(6).to_string(index=False))
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
