# July holdout results

## Table 6 · Fixed pooled + ID XGBoost

Section 6.6 of the report describes a model trained on January–June 2021 and evaluated in July, using 100 trees, maximum depth 3 and a learning rate of 0.10. The values below are transcribed from Table 6 at its published precision.

| Horizon (min) | July windows | Baseline log RMSE | XGBoost log RMSE | RMSE reduction | Baseline AP | XGBoost AP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 96,480 | 1.4957 | 1.0806 | 27.8% | 0.058 | 0.460 |
| 15 | 89,785 | 0.4064 | 0.3183 | 21.7% | 0.047 | 0.520 |
| 30 | 80,863 | 0.2946 | 0.2485 | 15.6% | 0.050 | 0.513 |

An earlier experiment summary records the same three RMSE reductions and XGBoost average precision (AP) values. The original fixed-run metrics export and configuration file have not been located.

## Tables 6A and 6B · Tuned models

Section 6.7 evaluates the tuned models on the same July windows. Each CSV linked below is a byte-for-byte copy of an output in the [frozen July archive](../data/final-stage-data-run/july_final_no_logistic.zip). The archive also contains the run configuration in `freeze_plan.json` and the recorded hashes in `frozen.json`.

| Report table | H5 | H15 | H30 | Fields used |
| --- | --- | --- | --- | --- |
| 6A · Regression | [H5 metrics](Metrics-H5.csv) | [H15 metrics](Metrics-H15.csv) | [H30 metrics](Metrics-H30.csv) | `rmse_log` for each model |
| 6B · Classification | [H5 metrics](Classification-H5.csv) | [H15 metrics](Classification-H15.csv) | [H30 metrics](Classification-H30.csv) | `pr_auc_ap` for each model and `precision`, `recall`, `ece` for `xgboost_pooled_id` |

For both tables, select rows with `split=test` and `group_by=overall`. Table 6B expresses precision and recall as percentages at a probability threshold of 0.50. The archive stores these files under `h{5,15,30}/evaluation/` as `metrics.csv` and `classification_metrics.csv`. Its top-level [summary.csv](summary.csv) collects overall results for all three horizons.
