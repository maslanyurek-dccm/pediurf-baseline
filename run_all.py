"""Reproduce all results, tables and figures from the PediURF files in data/.

Usage: python run_all.py   (about 30 minutes on a laptop; tuning of the flexible classifiers
and the bootstrap take most of the time)
"""
import os
import subprocess
import sys

STEPS = [
    [sys.executable, "-m", "pediurf.audit"],             # data audit (descriptive)
    [sys.executable, "-m", "pediurf.select"],            # model selection on the training set
    [sys.executable, "-m", "pediurf.select", "--ml"],    # flexible classifiers (slow)
    [sys.executable, "-m", "pediurf.evaluate"],          # single evaluation on the test set, robustness
    [sys.executable, "-m", "pediurf.tables"],
    [sys.executable, "-m", "pediurf.figures"],
    [sys.executable, "-m", "pytest", "-q", "tests"],
]

if __name__ == "__main__":
    env = dict(os.environ, PYTHONPATH="src", PYTHONIOENCODING="utf-8")
    for cmd in STEPS:
        print(">>", " ".join(cmd[1:]), flush=True)
        subprocess.run(cmd, check=True, env=env)
