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
python p5_local.py all
```

Reuse existing outputs only if they match the intended inputs and label policy. P1 currently defaults to allowing missing minutes in label windows. To reproduce data prepared with the earlier strict policy, pass `--max-missing 0` to P1. Rebuild P2 features and P5 splits together if the policy changes.

| Output | Purpose |
| --- | --- |
| `data/panel.csv` | P1 minute panel; rows with invalid forward labels remain so P2 can compute historical features before filtering. |
| `data/features.csv` | P2 model input: 72 features with the default windows, restricted to rows with valid labels and a historical baseline. |
| `data/p5/features_h{5,15,30}.csv` | Separate P5 input files containing keys, labels, and baseline values for each horizon. Models still use the full feature file. |
| `results/splits.csv` | Development splits combined across all three horizons. |
| `results/p5_local/h{5,15,30}/` | Per-horizon splits, sample counts, training thresholds, market-regime cutoffs, and split specifications. |
| `results/p5_smoke/` | Evaluation and plots for a real-data TSLA H=5 historical-baseline check. |

Model features may still contain missing values. Fit imputers and other preprocessing steps on each training fold only.

## Development splits

`p5_local.py` uses May 1 through June 1, 2021, in New York time, with an exclusive end date. Earlier observations form the training set. All assets share the same boundaries and a 30-minute gap. This is a development configuration, not the final study design; it does not configure or evaluate a final test set.

Run individual steps with:

```bash
python p5_local.py prepare
python p5_local.py splits
python p5_local.py smoke
```

Use `--start` and `--end` with timezone-aware timestamps to change the window for `splits`, `smoke`, or `all`. Rerunning `splits` overwrites the development split files.

For multiple expanding windows, inner folds, or leave-one-asset-out (LOAO) splits, use `python main.py p5 splits --help`. Review per-asset/per-horizon sample counts before freezing dates: COIN starts on April 14, 2021, and TGP/USX have limited continuous trading. P1 assumes a fixed regular session; verify exchange holidays and early closes when extending the dataset.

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

## Evaluate a full-data handoff in smaller batches

After receiving predictions trained against the matching feature and split files, evaluate one horizon and fold at a time to reduce memory use:

```bash
MPLCONFIGDIR=results/.matplotlib MPLBACKEND=Agg python main.py p5 evaluate \
  --features data/p5/features_h5.csv \
  --splits results/p5_local/h5/splits.csv \
  --predictions results/predictions_linear.csv results/predictions_tree.csv \
  --horizon 5 --fold fold_1 --plots --output results/p5_evaluation/h5
```

See [P5_HANDOFF.md](P5_HANDOFF.md) for classification probabilities, LOAO requirements, and final-test handling.

## Full 17-asset development study

Use the strict label policy for the main study. The May and June validation
windows use a global 30-minute purge. The July final test remains locked.
The all-asset command writes separate fold and horizon batches and runs
regression, classification, and P5 evaluation. Expanding batches compare
matched quote ablations. LOAO batches regenerate features excluding the
held-out asset from the peer inputs. Hyperparameter selection uses purged
inner CV within each batch's training data.

Reuse the verified strict data preparation outputs:

```bash
python p5_full.py coverage --policy strict --panel data/panel.csv --features data/features.csv
python p5_full.py run --policy strict --panel data/panel.csv --features data/features.csv
```

Reuse the rebuilt relaxed P1 panel and build its matching P2 features:

```bash
python p5_full.py run --policy relaxed --panel results/label_policy/panel_relaxed.csv
```

Omit both input flags to run P1 and P2 from the raw ZIP. If a run stops after preparation, supply the generated pair
with `--panel` and `--features` on the next invocation. A reused pair must come
from the same label policy. Input paths and hashes are recorded in
`results/p5_full/<policy>/inputs.json`. Use `--windows`, `--horizons`, or
`--scenarios` to select batches.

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
A full LOAO sweep omits `--held-assets`. For label sensitivity, run the same
window, horizon, and model profile under both policies. Use
`python p5_sensitivity.py --strict STRICT_BATCH --relaxed RELAXED_BATCH --out matched.csv`
to compare predictions on matched validation rows. Its average precision
uses a common event definition based on the strict training thresholds.
The individual P5 evaluations use each policy's own training thresholds.
