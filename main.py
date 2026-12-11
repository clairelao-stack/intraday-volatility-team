"""Run a project step and forward its command-line arguments."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = {"data": "p1_data.py", "features": "p2_features.py",
         "linear": "p3_linear.py", "tree": "p4_tree.py",
         "p5": "p5_validation_evaluation.py"}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, epilog="Any arguments following the step name are forwarded to the corresponding file as-is. Try python main.py p5 --help.")
    parser.add_argument("step", choices=list(STEPS))
    if not argv or argv[0] in ("-h", "--help"):
        parser.print_help()
        return 0
    step = parser.parse_args(argv[:1]).step
    print(f"\n→ {step}: {STEPS[step]}", flush=True)
    completed = subprocess.run([sys.executable, str(ROOT / STEPS[step]), *argv[1:]], cwd=ROOT)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
