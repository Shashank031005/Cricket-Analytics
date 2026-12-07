"""Run the reproducible analysis workflow in dependency order.

The main mining stage is Spark-native (FPGrowth and Spark ML classification).
The custom algorithm implementations remain available as independent scripts
for course-algorithm comparisons; they are not substituted for Spark in the
primary pipeline.
"""
import argparse
import subprocess
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    ("phase1 ingestion and raw integrity", "scripts/run_phase1.py"),
    ("phase2 cleaning and integration", "scripts/run_phase2.py"),
    ("analytics tables and entity features", "-c:from src.analytics import tables; tables.build_all()"),
    ("phase3 exploratory analysis", "scripts/run_phase3.py"),
    ("chase state generation", "-c:from src.chase_success import state_generator as G; print(G.build_all())"),
    ("transaction feature generation", "-c:from src.feature_engineering import transaction_features as T; print(T.build_all())"),
    ("PySpark data mining (FPGrowth + Spark ML classification)", "scripts/run_spark_mining.py"),
    ("classification experiments", "scripts/run_classification.py"),
    ("regression experiments", "scripts/run_regression.py"),
    ("clustering experiments", "scripts/run_clustering.py"),
]
EXTENDED_STEPS = [
    ("chase statistical analysis", "scripts/run_chase_stats.py"),
    ("chase model comparisons and production models", "scripts/run_chase_models.py ipl t20i t20_wc odi odi_wc"),
    ("learning classifier system experiments", "scripts/run_lcs.py"),
    ("prediction studio registry", "scripts/run_prediction_studio.py"),
    ("evolutionary experiments", "scripts/run_evolutionary.py"),
]


def _command(target):
    if target.startswith("-c:"):
        return [sys.executable, "-c", target[3:]]
    parts = target.split()
    return [sys.executable, *parts]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("only", nargs="*", help="Run steps whose names contain one of these strings")
    parser.add_argument("--extended", action="store_true", help="Also run chase/LCS/prediction/evolutionary studies")
    parser.add_argument("--python-fim", action="store_true", help="Run the custom Python FIM benchmarking script separately")
    args = parser.parse_args(argv)
    steps = STEPS + (EXTENDED_STEPS if args.extended else [])
    if args.python_fim:
        steps.append(("optional custom Python FIM comparison", "scripts/run_fim.py"))
    selected = [(name, target) for name, target in steps
                if not args.only or any(token.lower() in name.lower() for token in args.only)]
    if not selected:
        parser.error("No pipeline steps matched the requested filter.")
    pipeline_start = perf_counter()
    for index, (name, target) in enumerate(selected, 1):
        print(f"[{index}/{len(selected)}] START {name}", flush=True)
        start = perf_counter()
        try:
            proc = subprocess.run(_command(target), cwd=ROOT, text=True, check=False)
        except OSError as exc:
            print(f"{name}: failed to start: {exc}", flush=True)
            return 2
        elapsed = perf_counter() - start
        print(f"[{index}/{len(selected)}] {name}: exit {proc.returncode} in {elapsed:.1f}s", flush=True)
        if proc.returncode:
            print(f"Pipeline stopped at failed step: {name}. Later dependent steps were not run.", flush=True)
            return proc.returncode
    print(f"Pipeline completed: {len(selected)} steps in {perf_counter()-pipeline_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
