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

Skip data reconstruction if the outputs already exist and the inputs and processing code have not changed.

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

```bash
# Small synthetic interface demos, including plots
MPLCONFIGDIR=results/.matplotlib MPLBACKEND=Agg python main.py demo --plots

# Real-data integration fixture with placeholder predictions
python p5_workflow.py placeholder

# Prediction-contract and metric tests
python -m unittest discover -s tests -v
```

The synthetic demo writes to `results/p5_demo/`; the placeholder workflow writes to `results/p5_integration/`. Neither provides model-performance evidence. P3/P4's production training entry points still raise `NotImplementedError`.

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
