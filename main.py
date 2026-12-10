"""Unified Entry Point：python main.py demo；or python main.py p5 --demo。"""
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
    parser = argparse.ArgumentParser(description=__doc__, epilog="Any arguments following the step name are forwarded to the corresponding file as-is. For example；python main.py p5 --help")
    parser.add_argument("step", choices=["demo", *STEPS], help="demo=Run the five independent simulations in sequence; all others are standalone steps.")
    if not argv or argv[0] in ("-h", "--help"):
        parser.print_help()
        return 0
    step = parser.parse_args(argv[:1]).step
    arguments = argv[1:]
    if step == "demo":
        if any(argument != "--plots" for argument in arguments):
            parser.error("The demo only accepts the --plots parameter.")
        print("Runs five independent synthetic API demonstrations. It does not represent a completed real-world research workflow.", flush=True)
        commands = [(name, ["--demo", *(arguments if name == "p5" else [])]) for name in STEPS]
    else:
        commands = [(step, arguments)]
    for name, options in commands:
        print(f"\n→ {name}: {STEPS[name]}", flush=True)
        completed = subprocess.run([sys.executable, str(ROOT / STEPS[name]), *options], cwd=ROOT)
        if completed.returncode:
            return completed.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
