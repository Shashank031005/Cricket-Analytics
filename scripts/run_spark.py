import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from config.settings import get_settings


def main():
    try:
        import pyspark
    except ImportError:
        print("BLOCKED: pyspark is not installed. See documentation/PYSPARK_SETUP.md")
        return 2
    from src.big_data.spark_analysis import run
    ex = pd.read_csv(get_settings().project_root / "data" / "mappings" / "excluded_women_matches.csv")
    ids = [int(u.split("_")[1]) for u in ex[ex.dataset == "odi"].uid]
    result = run(ids)
    print(result["benchmark"], result["rows_after_cleaning"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
