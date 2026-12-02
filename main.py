"""统一入口：python main.py demo；或 python main.py p5 --demo。"""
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
    parser = argparse.ArgumentParser(description=__doc__, epilog="步骤后面的参数会原样交给对应文件；如 python main.py p5 --help")
    parser.add_argument("step", choices=["demo", *STEPS], help="demo=依次运行五个独立模拟演示；其他为单独步骤")
    if not argv or argv[0] in ("-h", "--help"):
        parser.print_help()
        return 0
    step = parser.parse_args(argv[:1]).step
    arguments = argv[1:]
    if step == "demo":
        if any(argument != "--plots" for argument in arguments):
            parser.error("demo 仅接受可选的 --plots 参数")
        print("运行五个独立的合成接口演示；这不是已完成的真实研究流程。", flush=True)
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
