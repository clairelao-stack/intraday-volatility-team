# Local Development Setup

Run all commands from the repository root. For prediction formats and evaluation handoff, see [P5_HANDOFF.md](P5_HANDOFF.md).

## Environment

The local environment uses Python 3.11 and `.venv`. To recreate it:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-local.lock.txt
```

For an existing environment, run `source .venv/bin/activate`. The pinned versions were verified on macOS with Python 3.11. XGBoost also requires an OpenMP runtime on macOS; verify dependencies when moving to another machine.

## Prepare the data

Place the original 17-asset archive at `data/intraday.zip`. Raw data, generated files, and `.venv` are excluded from Git and are not included in a fresh clone.

```bash
python main.py data
python main.py features --model-ready
```

Reuse existing outputs only if they match the intended inputs and label policy. P1 defaults to a maximum run of five consecutive no-trade minutes. To reproduce data prepared with the earlier strict policy, pass `--max-missing 0` to P1. Rebuild matching P2 features and P5 outputs if the policy changes.

| Output | Purpose |
| --- | --- |
| `data/panel.csv` | P1 minute panel; rows with invalid forward labels remain so P2 can compute historical features before filtering. |
| `data/features.csv` | P2 model input: 72 features with the default windows, restricted to rows with valid labels and a historical baseline. |

Model features may still contain missing values. Fit imputers and other preprocessing steps on each training fold only.

The workflows below create their own matching split files. Standalone P3/P4 commands require explicit `--features` and `--splits` paths unless `results/splits.csv` was prepared separately.

## Check the setup

To train P3/P4 and evaluate real regression and classification predictions on the same three-asset development fixture used for integration:

```bash
python p5_real.py all
```

This writes to `results/p5_real/` and runs expanding-window, inner-fold, and LOAO evaluations, plus a quote-feature ablation for the expanding windows. `prepare` and `run` can be invoked separately. LOAO features are rebuilt excluding the held-out asset from the peer pool. Volume time-of-day normalization is fitted within each training fold and frozen for evaluation. The final-test partition is excluded from all training jobs.

The workflow adds probabilities from fitted L1/L2 logistic and XGBoost classifiers. To add classification to an existing regression run without retraining the regressors, use `python p5_real.py classify`. Combined results are saved under each scenario’s `evaluation_classified/`; regression-only results remain under `evaluation/`. This run covers TSLA, NVDA, and AMZN with H=5/15/30, not the full 17-asset final study. Existing `results/p5_integration/` files remain explicitly labeled placeholder fixtures.

```bash
# Small synthetic interface demos, including plots
MPLCONFIGDIR=results/.matplotlib MPLBACKEND=Agg python main.py demo --plots

# Real-data integration fixture with placeholder predictions
python p5_workflow.py placeholder

# Prediction-contract and metric tests
python -m unittest discover -s tests -v
```

The synthetic demo writes to `results/p5_demo/`; the placeholder workflow writes to `results/p5_integration/`. Neither provides model-performance evidence. P3/P4's default entry points now train regressors; use `p5_real.py` for the reproducible development experiment above.

## Full 17-asset development study

Start with `data/intraday.zip` and a fresh output directory. The default `gap5` policy excludes any window touching a run of more than five consecutive no-trade minutes. There is no cap on the total number of missing minutes across separate short runs.

```bash
# Optional coverage check without training
python p5_full.py coverage

# All development folds and horizons on one machine
python p5_full.py run
```

The runner uses January onward for training, a 30-minute purge and monthly expanding validation from March through June 2021. It rebuilds peer features for each eligible held-out asset. Hyperparameter selection uses purged inner folds within each training set. For the study archive, the full profile gives the following counts.

| Stage | Batches | Regression rows per batch | Rows with classification metrics per batch |
| --- | ---: | ---: | ---: |
| Expanding validation, including quote ablations | 12 | 19 | 19 |
| Leave-one-asset-out validation | 105 | 7 | 3 |
| July test | 3 | 10 | 4 |

The first stage includes L1 and L2 logistic classifiers. LOAO and July skip those fits, keep Ridge and Lasso regression, and report probabilities for the historical baseline and XGBoost. The summary marks skipped classification as `not_run_logistic` and leaves those metrics empty. Missing baseline or XGBoost probabilities fail the audit.

The development summary is `results/p5_full/gap5/summary.csv` (963 rows). After all choices are frozen, run `python p5_full.py final --frozen` to train on January–June and evaluate July at H=5, 15 and 30. The test summary is `results/p5_full/gap5/final_test/summary.csv` (30 rows). July requires the full `gap5` protocol.

Use `--windows`, `--horizons` or `--scenarios` to select development batches. The runner records inputs in `results/p5_full/<policy>/inputs.json`. Reuse only matching `--panel` and `--features` files. Start a separate `--output` directory if your earlier results used another code version or policy. For development, `--policy relaxed` uses the same gap limit as `gap5`, while `--policy strict` disallows gaps.

Per-asset, pooled, and pooled-with-ID comparisons share validation samples.
An asset must have validation rows and at least one usable purged training CV
fold to enter that comparison. Its valid training rows can still contribute
to pooled fits. Batch coverage files record exclusions, including TGP at
H=30 under the strict policy. Each successful batch writes
`evaluation/` and `complete.json` with the audited results.

For a lower-cost all-asset comparison, add `--profile fixed-pooled --scenarios expanding`
and use a separate `--output` directory. This profile uses all eligible rows,
pooled fits, and prespecified parameters. It skips hyperparameter selection
and still runs the quote ablation, classification, and P5 audits.
Add `--train-stride 10` to that profile to retain training observations on
UTC minutes divisible by 10. All eligible validation rows remain in the
comparison. Thresholds and preprocessing are fitted on the selected
training rows, and coverage records the selected rows per asset.

To run only selected held-out assets, use `--scenarios loao --held-assets ABR NVDA`.
A full LOAO sweep omits `--held-assets`.
