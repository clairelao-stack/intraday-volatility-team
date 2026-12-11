# Intraday Volatility Forecasting

This project uses minute-level trade and quote data for 17 assets to forecast realized volatility over the next 5, 15, and 30 minutes. The regression target is `y_log = log(RV + 1e-8)`. A separate classification task estimates the probability that future RV exceeds a threshold fitted from the training fold.

## Project workflow

| Part | Responsibility | Main code |
| --- | --- | --- |
| P1 | Clean minute bars and construct forward RV labels. | [p1_data.py](p1_data.py) |
| P2 | Build model features without changing labels. | [p2_features.py](p2_features.py) |
| P3 | Provide the historical-volatility baseline and fit Ridge and Lasso regressors. | [p3_linear.py](p3_linear.py) |
| P4 | Fit XGBoost regressors. | [p4_tree.py](p4_tree.py) |
| P5 | Create time splits, fit high-volatility classifiers, audit predictions, and report metrics. | [p5_validation_evaluation.py](p5_validation_evaluation.py), [p5_classification.py](p5_classification.py), [p5_full.py](p5_full.py) |

Data flow: `data/intraday.zip` → P1 `data/panel.csv` → P2 `data/features.csv` → P3/P4 predictions → P5 metrics and figures. P5 supplies the split files used by the models. The full-study runner keeps splits, predictions, and evaluations in separate fold and horizon directories.

## Current scope

- P1/P2 preparation, P3/P4 regression, and P5 regression and classification evaluation are implemented.
- `python p5_real.py all` fits real models and evaluates a three-asset development fixture (TSLA, NVDA, AMZN), including expanding windows, inner folds, leave-one-asset-out (LOAO) validation, and matched models with and without quote features. These results are development evidence, not a completed 17-asset study.
- `p5_full.py` runs the 17-asset study on one machine. It validates March through June 2021 and reserves July for a separate frozen test. Expanding validation includes logistic classifiers. Leave-one-asset-out (LOAO) validation and July retain all regressions and use historical prevalence and XGBoost for classification.
- `--demo` commands and `p5_workflow.py placeholder` check interfaces only. Their outputs are not model-performance evidence.

## Data and prediction contracts

| File | Contract |
| --- | --- |
| `panel.csv` | One asset, minute, and horizon per row; includes trade/bid/ask bars and P1 labels. |
| `features.csv` | Preserves `(asset, timestamp, horizon)`, `target_end`, and labels; numeric model inputs use the `x_` prefix. |
| `splits.csv` | Adds `fold` and a `split` value of `train`, `validation`, or `test` for each observation. |
| `predictions*.csv` | Contains a model's validation or test predictions on the supplied keys; classification models also provide `p_high`. |

Use timezone-aware UTC timestamps. P1 defines `RV` from the next H one-minute log returns; `target_end` is the last minute in that window. Models must not use `rv`, `y_log`, or `target_end` as features. Fit imputation, scaling, normalization, and hyperparameter selection within each training fold.

The full study defaults to `gap5`. A label is excluded if its forward window touches a run of six or more consecutive minutes without a trade. Separate short gaps do not add up toward this limit. P1 and P5 must use the same policy. For development, `relaxed` applies the same gap limit and `strict` requires a fully observed window.

See [P5_HANDOFF.md](P5_HANDOFF.md) for the exact prediction columns, classification thresholds, LOAO requirements, metrics, and evaluation checks.

## Run locally

Use Python 3.11. From a fresh clone:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-local.lock.txt
python main.py demo
python -m unittest discover -s tests -v
```

The demo uses synthetic examples. Raw data, generated outputs, and `.venv` are excluded from Git. Place the 17-asset archive at `data/intraday.zip` before running real-data commands.

To prepare strict data and run the three-asset development experiment:

```bash
python main.py data --max-missing 0
python main.py features --model-ready
python p5_real.py all
```

To run the full study from `data/intraday.zip` on one machine, use a fresh output directory and run:

```bash
python p5_full.py run
```

This prepares development data, runs expanding and LOAO validation, and writes `results/p5_full/gap5/summary.csv`. After freezing the protocol, run `python p5_full.py final --frozen` for July. See [LOCAL_SETUP.md](LOCAL_SETUP.md#full-17-asset-development-study) for coverage checks, model counts and outputs.

## Comparisons to report

Compare XGBoost with the historical baseline, Ridge, and Lasso on matched observations; test the incremental value of quote features; compare asset-specific and pooled training; and report variation by asset, horizon, time of day, and market-volatility regime. P5 also reports regression error, ranking, and high-volatility classification and calibration metrics. Review `comparison_audit.csv` before interpreting model differences.

Keep real CSVs, trained artifacts, and large result directories in local `data/` and `results/`. Use [LOCAL_SETUP.md](LOCAL_SETUP.md) for execution details and [P5_HANDOFF.md](P5_HANDOFF.md) when exchanging predictions across parts.
