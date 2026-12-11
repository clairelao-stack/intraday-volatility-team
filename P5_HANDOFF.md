# P5 Evaluation Handoff

P5 evaluates prediction files supplied by P3/P4. For environment and data preparation, see [LOCAL_SETUP.md](LOCAL_SETUP.md).

## Classification in the 17-asset study

Expanding-window validation uses L2 logistic classification alongside Ridge regression, L1 logistic classification alongside Lasso regression, and XGBoost classification alongside XGBoost regression. Leave-one-asset-out (LOAO) validation and the July test retain all regressions and evaluate classification for XGBoost and the historical baseline. The baseline uses the training-event prevalence. The `model` column identifies the regression model and `classifier` identifies the source of `p_high`.

High-volatility labels use each training asset’s 90th-percentile RV for the current horizon. Unseen assets use the pooled training threshold, matching P5. Each inner CV fold refits its thresholds, imputation, scaling, and normalization before selecting hyperparameters by mean log loss. Logistic C values are 0.01, 0.1, 1, and 10; XGBoost uses the existing eight-combination grid. Single-class training sets use their empirical constant probability; parameter records identify this case for the final fit. No class balancing or post-hoc calibration is applied. P5 evaluates raw probability calibration using reliability bins, Brier score, and ECE, alongside PR-AUC and recall at 0.5.

P5 joins classification probabilities to regression predictions by observation key. Each batch writes its metrics and comparison audit to `evaluation/`.

## Experiments required by the project

1. **Nonlinear versus baseline and linear models.** Compare XGBoost, Ridge, Lasso, and the historical-volatility baseline on identical observations using the regression metrics below.
2. **Incremental value of quote information.** P3/P4 must train matched models with and without quote features, holding the training mode, folds, evaluation samples, and other features fixed. Use distinct names, such as `ridge_pooled_trade_only` and `ridge_pooled_trade_quotes`. The expanding-window batches use the `__no_quotes` suffix for the runs that exclude quote features.
3. **Pooled versus asset-specific training.** Compare separate models for each asset, a pooled model, and a pooled model with asset IDs and asset-specific normalization. Model names must reflect the actual training procedure.
4. **Variation across assets, horizons, and times of day.** Report asset, horizon, and time-of-day results alongside aggregate metrics. P5 also reports results by market-volatility regime.

## Prediction contract

Give P3/P4 the same **feature file, split file, and training thresholds** for each comparison. Each output row represents one model's prediction for one observation in one fold.

```text
model,fold,split,asset,timestamp,horizon,target_end,y_log,y_pred_log,baseline_pred_log,p_high,high_vol_threshold
```

| Field | Requirement |
| --- | --- |
| `model` | A descriptive name, consistent across folds and horizons. Give each training mode or ablation a distinct name. |
| `fold`, `split` | Match the supplied splits. Submit `validation` predictions initially; keep final `test` predictions in separate files. Never submit `train` predictions for evaluation. |
| `asset`, `timestamp`, `horizon` | Match the observation key. Timestamps must include a timezone; H is 5, 15, or 30 minutes. |
| `target_end`, `y_log`, `baseline_pred_log` | Copy from the feature file by key, preserving precision. Do not recompute or round these values. |
| `y_pred_log` | A finite prediction of `log(RV + 1e-8)`. Convert predictions on the RV scale using the same definition. |
| `p_high` | A probability in [0,1] that RV strictly exceeds the fold/asset/H training-period 90th percentile. Do not pass log-RV predictions or raw regression scores as probabilities. |
| `high_vol_threshold` | Optional, recommended for consistency checking. For unseen assets in LOAO, use the fold/H pooled training threshold labeled `__UNSEEN_ASSET_FALLBACK__`. |

The first 10 columns are required for regression. `p_high` is required for classification metrics; it may be omitted for regression-only models, which P5 lists in its metadata. Within each evaluated model/fold/horizon group, supply probabilities for every observation or none. Additional model names do not require changes to P5.

Use only numeric `x_` columns as model inputs. Fit imputation, scaling, asset-specific normalization, feature selection, and hyperparameter tuning within the training fold. P5 checks file consistency, time boundaries, and label overlap; prediction files alone cannot establish that model training was free of leakage.

For LOAO validation, regenerate features with P2's `--exclude-peer` option and compare pooled models capable of predicting unseen assets.

## Evaluate saved predictions

To evaluate the full-feature models from the May H5 expanding-window batch, run the following after `python p5_full.py run`.

```bash
study=results/p5_full/gap5
batch="$study/expanding/may/h5"
python p5_workflow.py evaluate \
  --features "$study/features.csv" --panel "$study/panel.csv" \
  --splits "$batch/splits.csv" \
  --predictions "$batch/all_features/predictions_linear_classified.csv" \
                "$batch/all_features/predictions_tree_classified.csv" \
  --output results/may_h5_full_features_evaluation
```

For other folds or horizons, use the matching split and prediction files. If you supplied external features or a panel to the full-study runner, use those same files in the evaluation.

After modeling decisions are frozen, configure the final-test splits and evaluate separate test predictions with `--include-test`. Test predictions are rejected by default.

## Evaluation outputs

| File | Contents |
| --- | --- |
| `metrics.csv` | MAE and RMSE on log RV, out-of-sample R² relative to the historical baseline, variance-scale QLIKE, and Spearman correlation of realized and predicted RV. |
| `classification_metrics.csv` | PR-AUC using non-interpolated average precision, recall, precision, Brier score, and expected calibration error (ECE). |
| `calibration.csv`, `precision_recall.csv` | Calibration bins and precision-recall curve points. |
| `comparison_audit.csv` | Eligible, submitted, common, and dropped prediction counts. Comparisons use the intersection of model coverage; inspect this audit before interpreting results. |
| `metadata.json` | Test-set status, metric definitions, hashes, missing-probability notices, and limitations. CLI evaluation records input hashes. |
| `figures/` | Model comparisons, grouped errors, and PR/calibration plots when probabilities are available. |

Metrics are indexed by model, fold, split, and horizon, with overall, asset, time-of-day, and market-regime groups. Grouped-error plots pool horizons; use the per-horizon metrics or filtered CLI runs for horizon-specific analysis. Undefined metrics remain blank rather than being replaced with zero.

Tests cover metric calculations, duplicate or mismatched predictions, train/test misuse, missing models within comparison groups, invalid probabilities and thresholds, insufficient gaps, label leakage across splits, LOAO threshold fallback, common-sample auditing, and prediction invariance to changes in validation labels.
