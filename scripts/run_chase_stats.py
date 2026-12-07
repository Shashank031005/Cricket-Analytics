import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from config.settings import get_settings
from src.chase_success import snapshot_builder as SB
from src.chase_success import statistical_analysis as SA

S = get_settings()


def main():
    matches = pd.read_pickle(S.processed_dir / "matches.pkl.gz")
    out_dir = S.outputs_dir / "statistics" / "chase"
    out_dir.mkdir(parents=True, exist_ok=True)
    for ds in SB.FORMAT_LABEL:
        res = SA.analyse(ds, SB.load_states(ds), matches)
        (out_dir / f"{ds}.json").write_text(json.dumps(res, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
        print(ds, res["chases"], res["success_rate"], res["over_end_states"], list(res["checkpoint_summary"])[:3], res["by_venue"]["venues"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
