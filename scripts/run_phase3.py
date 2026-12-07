import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from config.settings import get_settings
from src.analytics import cross_format, eda
from src.analytics.tables import DS_FORMAT, add_phase, load_deliveries
from src.analytics.test_eda import test_eda
from src.utils.logging import get_logger
from src.visualization import eda_plots as P

log = get_logger("phase3")
S = get_settings()
STATS = S.outputs_dir / "statistics"
VIZ = S.outputs_dir / "visualizations"
LABEL = {"ipl": "IPL", "t20i": "T20I", "t20_wc": "T20 World Cup", "odi": "ODI", "odi_wc": "ODI World Cup"}


def dump(obj, *parts):
    path = STATS.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")


def dataset_eda(ds, matches, innings, bi_all, bo_all, attrs):
    d = load_deliveries(ds)
    reg = d[~d.is_super_over.astype(bool)]
    m = matches[matches.dataset == ds]
    inn = innings[innings.dataset == ds]
    bi, bo = bi_all[bi_all.dataset == ds], bo_all[bo_all.dataset == ds]
    nulls = d.isna().mean().round(4)
    out = {
        "overview": {"label": LABEL[ds], "matches": int(len(m)), "deliveries": int(len(d)), "super_over_deliveries": int(d.is_super_over.astype(bool).sum()),
                     "columns": int(d.shape[1]), "teams": int(pd.concat([m.team1, m.team2]).nunique()),
                     "batters": int(d.batter.nunique()), "bowlers": int(d.bowler.nunique()),
                     "venues_raw": int(m.venue_raw.nunique()), "date_min": str(d.date.min().date()), "date_max": str(d.date.max().date()),
                     "missing_share": {k: float(v) for k, v in nulls.items() if v > 0},
                     "duplicate_rows": int(d.duplicated().sum()), "format": DS_FORMAT[ds]},
        "matches": eda.match_stats(m), "innings": eda.innings_stats(inn, ds),
        "over_progression": eda.over_progression(d, ds), "phases": eda.phase_stats(d, ds),
        "trends": eda.season_trends(d, m), "batting": eda.batting_stats(bi, d, ds),
        "bowling": eda.bowling_stats(bo, d, ds), "match_relative": eda.match_relative(bi, ds),
        "venues": eda.venue_stats(m, attrs), "chase": eda.chase_stats(m, ds)}
    for name, val in out.items():
        dump(val, ds, f"{name}.json")
    v = VIZ / ds
    t = LABEL[ds]
    P.bar(out["matches"]["matches_per_season"], "season", "matches", f"{t}: matches per season", "Season", "Matches", v / "matches_per_season.png", rot=60)
    P.score_hist(out["innings"]["score_hist"], f"{t}: innings total distribution", v / "score_distribution.png")
    P.over_plot(out["over_progression"], f"{t}: scoring by over", v / "runs_per_over.png")
    P.phase_plot(out["phases"], f"{t}: run rate by phase", v / "phase_run_rate.png")
    P.lines(pd.DataFrame(out["trends"]), "season", ["run_rate"], ["Run rate"], f"{t}: run rate by season", "Season", "Runs per over", v / "run_rate_trend.png")
    P.lines(pd.DataFrame(out["trends"]), "season", ["boundary_pct", "dot_pct"], ["Boundary %", "Dot %"], f"{t}: boundary and dot-ball share", "Season", "% of legal balls", v / "boundary_dot_trend.png")
    if out["chase"]:
        P.chase_plot(out["chase"]["by_target_bin"], f"{t}: chase success by target", v / "chase_by_target.png")
    return out["overview"]


def main():
    matches = pd.read_pickle(S.processed_dir / "matches.pkl.gz")
    innings = pd.read_pickle(S.processed_dir / "innings.pkl.gz")
    bi = pd.read_pickle(S.features_dir / "batter_innings.pkl.gz")
    bo = pd.read_pickle(S.features_dir / "bowler_innings.pkl.gz")
    attrs = pd.read_csv(S.project_root / "data" / "mappings" / "venue_attributes.csv")
    overview = {}
    for ds in DS_FORMAT:
        overview[ds] = dataset_eda(ds, matches, innings, bi, bo, attrs)
        log.info("EDA done %s", ds)
    test = test_eda()
    dump(test, "test", "eda.json")
    v = VIZ / "test"
    P.bar(test["matches_per_decade"], "decade", "matches", "Test: matches per decade", "Decade", "Matches", v / "matches_per_decade.png")
    P.lines(pd.DataFrame(test["innings_scores"]["mean_by_decade"]), "decade", ["runs"], ["Mean"], "Test: mean innings total by decade", "Decade", "Runs", v / "score_by_decade.png")
    P.bar(test["partnerships"]["by_wicket"], "for wicket", "mean_runs", "Test: mean partnership by wicket", "Wicket", "Mean runs", v / "partnership_by_wicket.png", color=P.C["inn2"])
    P.lines(pd.DataFrame(test["draw_rate_by_decade"]), "decade", ["draw"], ["Draw rate"], "Test: draw rate by decade", "Decade", "Share of matches", v / "draw_rate.png")
    deliveries = {ds: load_deliveries(ds) for ds in DS_FORMAT}
    cross = cross_format.compare(deliveries, innings, matches)
    dump(cross, "cross_format", "comparison.json")
    fig_df = pd.DataFrame(cross["summary"])
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, col, lab in zip(axes, ["run_rate", "boundary_pct", "dot_pct"], ["Run rate", "Boundary %", "Dot-ball %"]):
        ax.barh(fig_df.variant, fig_df[col], color=P.C["inn1"])
        ax.set(title=lab)
    P._save(fig, VIZ / "cross_format" / "format_metrics.png")
    overview["test"] = {"label": "Test", "matches": test["matches"], "year_range": test["year_range"]}
    dump(overview, "overview.json")
    print(json.dumps(cross["summary"], indent=0)[:1800])
    print(json.dumps(cross["tests"], indent=0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
