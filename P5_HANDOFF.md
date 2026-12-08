# P5 Evaluation Handoff

P5 evaluates prediction files supplied by P3/P4. The placeholder workflow exercises the same interface without fitting models. For environment and data preparation, see [LOCAL_SETUP.md](LOCAL_SETUP.md).

## Current real-model run

`python p5_real.py all` trains Ridge, Lasso, and XGBoost on the development fixture described below, using the repository's full hyperparameter grids and three time-series inner CV splits. It evaluates the historical baseline and all three training modes; real LOAO compares pooled modes only. Expanding-window evaluation also includes matched models trained without quote features, named with the `__no_quotes` suffix.

Results are saved in `results/p5_real/{expanding,inner,loao}/evaluation/`, with predictions, training logs, selected hyperparameters, coefficients or feature importances in adjacent directories. `real_summary.json` records the experiment scope and model-source hashes. This is a genuine fit-and-predict development run over three assets, not a completed 17-asset final study.

`python p5_real.py classify` adds classification to an existing regression run. `all` and `run` also run this step automatically. It writes `predictions_*_classified.csv`, `classification_*_parameters.csv`, and `evaluation_classified/` for each scenario. `classification_summary.json` records scope, checks, and classification source hashes.

The `p_high` column contains fitted probabilities: L2 logistic regression accompanies Ridge, L1 logistic regression accompanies Lasso, and an XGBoost classifier accompanies the XGBoost regressor. The `model` column retains the regression bundle name; `classifier` identifies the probability model. The historical baseline uses training-event prevalence, not a fitted classifier or a transformation of predicted RV.

High-volatility labels use each training asset’s 90th-percentile RV for the current horizon. Unseen assets use the pooled training threshold, matching P5. Each inner CV fold refits its thresholds, imputation, scaling, and normalization before selecting hyperparameters by mean log loss. Logistic C values are 0.01, 0.1, 1, and 10; XGBoost uses the existing eight-combination grid. Single-class training sets use their empirical constant probability; parameter records identify this case for the final fit. No class balancing or post-hoc calibration is applied. P5 evaluates raw probability calibration using reliability bins, Brier score, and ECE, alongside PR-AUC and recall at 0.5.

Classification covers the same expanding, inner, LOAO, and quote-ablation comparisons as regression. Original regression values are preserved by a one-to-one key join, with missing or extra probability keys rejected. The old placeholder classification plots remain synthetic fixtures.

Some Lasso candidates in inner hyperparameter searches emit convergence warnings. Training logs retain these warnings; `linear_hyperparameters.csv` records convergence of the selected models after refitting. Candidate convergence should be addressed before treating this development run as a final model-selection study.

## Experiments required by the project

1. **Nonlinear versus baseline and linear models.** Compare XGBoost, Ridge, Lasso, and the historical-volatility baseline on identical observations using the regression metrics below.
2. **Incremental value of quote information.** P3/P4 must train matched models with and without quote features, holding the training mode, folds, evaluation samples, and other features fixed. Use distinct names, such as `ridge_pooled_trade_only` and `ridge_pooled_trade_quotes`. The real development run supplies these matched comparisons with the `__no_quotes` suffix.
3. **Pooled versus asset-specific training.** Compare separate models for each asset, a pooled model, and a pooled model with asset IDs and asset-specific normalization. Model names must reflect the actual training procedure.
4. **Variation across assets, horizons, and times of day.** Report asset, horizon, and time-of-day results alongside aggregate metrics. P5 also reports results by market-volatility regime.

These contributions require real model predictions and a finalized validation/test design. Placeholder metrics establish interface compatibility only.

## Run the integration workflow

With the environment activated, run:

```bash
python p5_workflow.py placeholder
python -m unittest discover -s tests -v
```

The workflow extracts TSLA, NVDA, and AMZN observations from May 17 through June 2, 2021, inclusive, for H=5/15/30. It creates two expanding-window validation folds covering May 24 and June 1, one inner fold per development fold, and LOAO splits for each asset. June 2 is reserved as a locked test partition in this integration fixture; no test predictions are generated or evaluated. These dates are not the project's final research schedule.

The fixture requires `data/panel.csv` for market regimes (`--panel` can select another P1 panel). Preparation saves only the needed historical rows in `panel_history.csv`; later fixture evaluations reuse that pinned file and check its hash. Rebuild the fixture if the saved history changes.

There are 10 placeholder model names: one historical baseline and three training-mode labels for each of Ridge, Lasso, and XGBoost (`per_asset`, `pooled`, `pooled_id_normalized`). Predictions use historical log RV plus fixed offsets; probabilities use a logistic transformation relative to a training-period threshold. No models or normalization procedures are fitted, and validation labels do not determine predictions. All names begin with `DEMO_`, and evaluation metadata records `synthetic_only=true`.

Outputs under `results/p5_integration/` include:

- `features.csv`, `splits.csv`, `inner_splits.csv`, and `loao_splits.csv`: fixture inputs and partitions.
- `panel_history.csv`: the pinned P1 market history used by fixture evaluations.
- `training_thresholds.csv` and `market_regime_cutoffs.csv`: values estimated from each fold's training observations.
- `expanding/`, `inner/`, and `loao/`: placeholder prediction files and their `evaluation/` directories.
- `fixture.json` and `integration_summary.json`: configuration and completed checks.

## Prediction contract

Give P3/P4 the same **feature file, split file, and training thresholds** for each comparison. Use `data/features.csv` for full-data training, or the fixture above for integration work. Each output row represents one model's prediction for one observation in one fold:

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

For real LOAO experiments, regenerate features with P2's `--exclude-peer` option and compare pooled models capable of predicting unseen assets. The placeholder LOAO run retains all mode labels to test P5's interfaces and threshold fallback; it does not demonstrate transfer by an asset-specific model.

## Replace placeholders with real predictions

If the real models used the integration fixture's features and splits:

```bash
python p5_workflow.py evaluate \
  --features results/p5_integration/features.csv \
  --splits results/p5_integration/splits.csv \
  --predictions results/real_predictions_linear.csv results/real_predictions_tree.csv \
  --output results/p5_real_evaluation
```

Change the paths to match the actual experiment. No evaluator changes or prescribed model names are needed. This command reads the supplied predictions; it does not generate or overwrite them. For inner or LOAO evaluation, supply the corresponding split file and predictions trained for those folds. For full-data batches, see [LOCAL_SETUP.md](LOCAL_SETUP.md).

After modeling decisions are frozen, configure the final-test splits and evaluate separate test predictions with `--include-test`. Test predictions are rejected by default.

## Evaluation outputs

| File | Contents |
| --- | --- |
| `metrics.csv` | MAE and RMSE on log RV, out-of-sample R² relative to the historical baseline, variance-scale QLIKE, and Spearman correlation of realized and predicted RV. |
| `classification_metrics.csv` | PR-AUC using non-interpolated average precision, recall, precision, Brier score, and expected calibration error (ECE). |
| `calibration.csv`, `precision_recall.csv` | Calibration bins and precision-recall curve points. |
| `comparison_audit.csv` | Eligible, submitted, common, and dropped prediction counts. Comparisons use the intersection of model coverage; inspect this audit before interpreting results. |
| `metadata.json` | Placeholder/test flags, metric definitions, hashes, missing-probability notices, and limitations. CLI evaluation records input hashes. |
| `figures/` | Model comparisons, grouped errors, and PR/calibration plots when probabilities are available. |

Metrics are indexed by model, fold, split, and horizon, with overall, asset, time-of-day, and market-regime groups. Grouped-error plots pool horizons; use the per-horizon metrics or filtered CLI runs for horizon-specific analysis. Undefined metrics remain blank rather than being replaced with zero.

Tests cover metric calculations, duplicate or mismatched predictions, train/test misuse, missing models within comparison groups, invalid probabilities and thresholds, insufficient gaps, label leakage across splits, LOAO threshold fallback, common-sample auditing, and prediction invariance to changes in validation labels.
