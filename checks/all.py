"""Run numerical checks on CPU and regenerate paper tables without network access."""

from pathlib import Path
import sys, subprocess

root = Path(__file__).resolve().parents[1]


def main():
    for cmd in [
        ["-m", "unittest", "discover", "-s", "tests"],
        ["examples/three_tokens.py"],
        ["checks/strict_gain.py"],
        ["checks/common_minimizer.py"],
        ["checks/fractions_check.py"],
        ["checks/two_layers.py"],
        ["checks/linear_program.py"],
        ["checks/baselines.py"],
        ["reproduce.py"],
    ]:
        print("Running", " ".join(cmd), flush=True)
        subprocess.run([sys.executable, "-B", *cmd], check=True, cwd=root)


if __name__ == "__main__":
    main()
