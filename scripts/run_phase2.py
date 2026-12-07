import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from config.dataset_registry import iter_file_specs
from config.settings import get_settings
from src.ingestion import registry_loader as R
from src.preprocessing import entity_resolution as E
from src.preprocessing import standardization as S
from src.utils.logging import get_logger
from src.validation import checks as V

log = get_logger("phase2")
S_ = get_settings()
MAP_DIR = S_.project_root / "data" / "mappings"


def test_matches():
    tm = R.load("test", "matches").df
    return pd.DataFrame({
        "dataset": "test", "uid": "test_" + tm["Match ID"].astype(str),
        "date": pd.to_datetime(tm["Match Start Date"], errors="coerce"),
        "season": pd.to_datetime(tm["Match Start Date"], errors="coerce").dt.year.astype(str),
        "team1": tm["Team1 Name"], "team2": tm["Team2 Name"],
        "venue_raw": tm["Match Venue (Stadium)"] + "|" + tm["Match Venue (City)"].fillna(""),
        "toss_winner": tm["Toss Winner"], "toss_decision": tm["Toss Winner Choice"],
        "winner": tm["Match Winner"], "source": "matches table", "chase_valid": False})


def write_men_only():
    out = S_.processed_dir / "men_only"
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for dataset, spec in iter_file_specs():
        if dataset.dataset_id in ("ipl", "t20_wc") and spec.row_filter is not None and spec.key != "deliveries":
            df = R.load(dataset.dataset_id, spec.key, men_only=True).df
            df.to_csv(out / f"{dataset.dataset_id}_{spec.key}.csv.gz", index=False)
            counts[f"{dataset.dataset_id}.{spec.key}"] = len(df)
    return counts


def main():
    S_.processed_dir.mkdir(parents=True, exist_ok=True)
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    team_map = S.build_team_map()
    team_map.to_csv(MAP_DIR / "team_map.csv", index=False)
    lookup = S._team_lookup(team_map)
    deliveries, checks = {}, []
    for ds, build in S.BUILDERS.items():
        d = build(lookup)
        deliveries[ds] = d
        d.to_pickle(S_.processed_dir / f"deliveries_{ds}.pkl.gz")
        V.delivery_checks(ds, d, checks)
        log.info("deliveries %s %s", ds, d.shape)
    women = pd.concat([f.rename("women_only_names_in_match").reset_index().assign(dataset=ds)
                       for ds, f in S.EXCLUDED.items()], ignore_index=True)
    women.to_csv(MAP_DIR / "excluded_women_matches.csv", index=False)
    for ds, f in S.EXCLUDED.items():
        checks.append({"dataset": ds, "check": "women's matches detected and excluded (>=5 women-only names)",
                       "status": "warn" if len(f) else "pass", "failing": int(len(f)), "total": int(len(f) + deliveries[ds].uid.nunique()),
                       "note": "heuristic from WPL/women's T20 WC player lists; raw file unchanged"})
    innings = pd.concat([S.innings_table(d) for d in deliveries.values()], ignore_index=True)
    innings.to_pickle(S_.processed_dir / "innings.pkl.gz")
    V.anomaly_innings(innings).to_csv(MAP_DIR / "quarantined_innings.csv", index=False)
    matches = S.build_matches(deliveries, innings)
    matches = pd.concat([matches, test_matches()], ignore_index=True)
    matches["date"] = pd.to_datetime(matches["date"], errors="coerce")
    for col in ("team1", "team2", "winner", "toss_winner", "inn1_team", "inn2_team"):
        matches[col] = matches[col].map(lambda x: lookup.get(x, x) if isinstance(x, str) else x)
    matches = S.chase_labels(matches)
    ds_key = {"ipl": "ipl", "t20_wc": "t20_wc", "odi": "odi", "odi_wc": "odi_wc", "t20i": "t20i"}
    V.match_checks(matches, deliveries, checks)
    V.source_consistency(checks)
    V.test_checks(checks)

    odi = matches[matches.dataset == "odi"]
    t20i = matches[matches.dataset == "t20i"]
    tags = pd.concat([
        E.tag_overlaps(matches[matches.dataset == "odi_wc"], odi, "odi_wc in odi"),
        E.tag_overlaps(matches[matches.dataset == "t20_wc"], t20i, "t20_wc in t20i")], ignore_index=True)
    tags.to_csv(MAP_DIR / "overlap_tags.csv", index=False)
    parent_uid = tags[tags.found].parent_uid
    matches["wc_overlap"] = matches.uid.isin(parent_uid)
    matches["exclusive_of_wc"] = ~matches.wc_overlap

    master = R.load("venues", "master").df
    attrs = E.venue_attributes(master)
    attrs.to_csv(MAP_DIR / "venue_attributes.csv", index=False)
    rv = matches.groupby(["dataset", "venue_raw"]).size().reset_index(name="n")
    vmap = E.resolve_venues(list(rv.itertuples(index=False, name=None)), master)
    vmap.to_csv(MAP_DIR / "venue_map.csv", index=False)
    key = vmap.set_index(["dataset", "raw_venue"])
    matches["venue_id"] = [key.venue_id.get((a, b)) if key.status.get((a, b)) == "matched" else None
                           for a, b in zip(matches.dataset, matches.venue_raw)]
    matches["venue_map_status"] = [key.status.get((a, b)) for a, b in zip(matches.dataset, matches.venue_raw)]
    matches.to_pickle(S_.processed_dir / "matches.pkl.gz")

    names = []
    for ds, d in deliveries.items():
        if ds in ("odi", "odi_wc", "t20i"):
            for col in ("batter", "bowler"):
                names += [(ds, n) for n in d[col].dropna().unique()]
    pmap, universe = E.resolve_players(sorted(set(names)), R.load("test", "players").df)
    pmap.to_csv(MAP_DIR / "player_map.csv", index=False)
    universe.to_csv(MAP_DIR / "cricsheet_player_universe.csv", index=False)
    men_counts = write_men_only()

    summary = {
        "checks": checks,
        "men_only_rows_written": men_counts,
        "overlap": tags.groupby("relation").agg(children=("found", "size"), found=("found", "sum")).to_dict("index"),
        "venue_mapping": vmap.groupby(["dataset", "status"]).size().unstack(fill_value=0).to_dict("index"),
        "venue_attribute_validation": attrs[["geo_validated", "boundary_validated", "pitch_validated"]].sum().to_dict(),
        "player_mapping": pmap.groupby(["dataset", "status"]).size().unstack(fill_value=0).to_dict("index"),
        "matches_by_dataset": matches.groupby("dataset").size().to_dict(),
        "chase_labels": matches.groupby("dataset").agg(valid=("chase_valid", "sum"), rate=("chase_success", "mean"))
                               .round(4).to_dict("index"),
    }
    out = S_.outputs_dir / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_quality_report.json").write_text(json.dumps(summary, indent=2, default=int), encoding="utf-8")
    fails = [c for c in checks if c["status"] == "fail"]
    print(f"checks: {len(checks)}  pass: {sum(c['status']=='pass' for c in checks)}  warn: "
          f"{sum(c['status']=='warn' for c in checks)}  fail: {len(fails)}")
    for c in checks:
        if c["status"] != "pass":
            print(f"{c['status']:4s} {c['dataset']:7s} {c['check'][:70]:70s} {c['failing']:>8,}/{c['total']:,}")
    for k in ("overlap", "venue_mapping", "venue_attribute_validation", "player_mapping", "chase_labels"):
        print(k, json.dumps(summary[k], default=int))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
