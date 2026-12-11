"""Evaluate supplied forecasts through the P5 command-line interface."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'results/.matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(ROOT / 'results/.cache'))
os.environ.setdefault('MPLBACKEND', 'Agg')


def command(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT)


def evaluate(features, splits, predictions, output, plots=True, include_test=False, panel=None):
    args = [ROOT / 'p5_validation_evaluation.py', 'evaluate', '--features', features,
            '--splits', splits, '--predictions', *predictions, '--output', output]
    if panel is not None:
        args.extend(['--panel', panel])
    if plots:
        args.append('--plots')
    if include_test:
        args.append('--include-test')
    command(*args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='step', required=True)
    real = sub.add_parser('evaluate', help='evaluate provided files without generating or replacing predictions')
    real.add_argument('--features', type=Path, required=True)
    real.add_argument('--panel', type=Path, help='Full P1 panel for market regimes')
    real.add_argument('--splits', type=Path, required=True)
    real.add_argument('--predictions', type=Path, nargs='+', required=True)
    real.add_argument('--output', type=Path, required=True)
    real.add_argument('--no-plots', action='store_true')
    real.add_argument('--include-test', action='store_true')
    args = parser.parse_args()
    evaluate(args.features.resolve(), args.splits.resolve(), [p.resolve() for p in args.predictions],
             args.output.resolve(), not args.no_plots, args.include_test,
             panel=args.panel.resolve() if args.panel else None)
