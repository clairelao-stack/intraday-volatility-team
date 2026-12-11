"""Launch P3 and P4 regressions for a P5 experiment batch."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'INTRADAY_N_JOBS'):
    os.environ.setdefault(variable, '2')
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'results/.matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(ROOT / 'results/.cache'))


def train_one(output, scenario, split_name, family, no_quotes=False):
    directory = output / scenario / ('no_quotes' if no_quotes else 'all_features')
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f'predictions_{family}.csv'
    script = 'p3_linear.py' if family == 'linear' else 'p4_tree.py'
    args = [sys.executable, '-u', str(ROOT / script), '--features', str(output / 'features.csv'),
            '--splits', str(output / split_name), '--out', str(destination)]
    if no_quotes:
        args.append('--no-quotes')
    if scenario == 'loao':
        args.extend(['--loao-features-dir', str(output / 'loao_features')])
    print(f'Training {scenario}/{directory.name}/{family}', flush=True)
    with (directory / f'train_{family}.log').open('w') as log:
        subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    return destination
