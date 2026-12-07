import numpy as np
import pandas as pd

from src.analytics.eda import describe, records
from src.chase_success import snapshot_builder as SB
from src.mining.lcs.environment import RRR_CUTS


def rate_table(df, col, bins=None, labels=None, min_n=30):
    x = pd.cut(df[col], bins, labels=labels) if bins is not None else df[col]
    g = df.groupby(x, observed=True).chase_success.agg(["size", "mean"]).reset_index()
    g.columns = [col, "n", "rate"]
    g = g[g.n >= min_n]
    g[col] = g[col].astype(str)
    g["rate"] = g.rate.round(4)
    return records(g)


def analyse(ds, states, matches):
    fmt = states.format.iloc[0]
    oe = SB.over_end(states)
    chases = states.groupby("uid").agg(success=("chase_success", "first"), target=("target", "first"), team=("chasing_team", "first"),
                                      venue_id=("venue_id", "first")).reset_index()
    m = matches.set_index("uid")
    w = 25 if fmt == "ODI" else 20
    chases["tbin"] = (chases.target // w * w).astype(int)
    out = {"format": SB.FORMAT_LABEL[ds], "chases": int(len(chases)), "success_rate": round(float(chases.success.mean()), 4),
           "successful": int(chases.success.sum()), "failed": int((1 - chases.success).sum()), "states_total": int(len(states)),
           "over_end_states": int(len(oe)), "target_summary": describe(chases.target)}
    out["target_hist"] = {"edges": list(range(0, int(chases.target.max()) + w, w)),
                          "success": np.histogram(chases[chases.success == 1].target, bins=range(0, int(chases.target.max()) + 2 * w, w))[0].tolist(),
                          "failure": np.histogram(chases[chases.success == 0].target, bins=range(0, int(chases.target.max()) + 2 * w, w))[0].tolist()}
    out["by_target"] = rate_table(chases.rename(columns={"success": "chase_success"}), "tbin", min_n=8)
    rrr_cuts = [-np.inf] + (list(RRR_CUTS) if fmt == "T20" else [4.5, 6.5, 8.5]) + [np.inf]
    rrr_labels = ["low", "moderate", "high", "very_high"]
    out["by_rrr"] = rate_table(oe, "rrr", rrr_cuts, rrr_labels)
    out["by_wickets_remaining"] = rate_table(oe, "wickets_remaining")
    balls_bins = [0, 12, 30, 60, 90, 120] if fmt == "T20" else [0, 30, 60, 120, 180, 240, 300]
    out["by_balls_remaining"] = rate_table(oe, "balls_remaining", balls_bins)
    out["by_crr"] = rate_table(oe, "crr", [0, 4, 6, 8, 10, 12, 100] if fmt == "T20" else [0, 3, 4, 5, 6, 7, 8, 100])
    out["by_phase"] = rate_table(oe, "phase")
    out["by_progress"] = rate_table(oe, "innings_progress", [0, .2, .4, .6, .8, 1.0])
    heat = oe.assign(rb=pd.cut(oe.rrr, rrr_cuts, labels=rrr_labels), wb=pd.cut(oe.wickets_remaining, [0, 3, 6, 10], labels=["1-3", "4-6", "7-10"]))
    h = heat.groupby(["rb", "wb"], observed=True).chase_success.agg(["size", "mean"]).reset_index()
    out["heatmap_rrr_wickets"] = records(h.rename(columns={"rb": "rrr", "wb": "wickets_remaining", "size": "n", "mean": "rate"}).round(4))
    heat2 = oe.assign(tb=pd.cut(oe.target, [0, 140, 160, 180, 200, 1000] if fmt == "T20" else [0, 220, 260, 300, 340, 1000]),
                      pb=pd.cut(oe.innings_progress, [0, .25, .5, .75, 1.0]))
    h2 = heat2.groupby(["tb", "pb"], observed=True).chase_success.agg(["size", "mean"]).reset_index()
    h2["tb"], h2["pb"] = h2.tb.astype(str), h2.pb.astype(str)
    out["heatmap_target_progress"] = records(h2.rename(columns={"tb": "target_band", "pb": "progress_band", "size": "n", "mean": "rate"}).round(4))
    cps = {}
    for name, balls in SB.checkpoints(fmt).items():
        snap = SB.snapshot(states, balls)
        if len(snap) >= 30:
            cps[name] = {"balls": balls, "n": int(len(snap)), "success_rate": round(float(snap.chase_success.mean()), 4),
                         "alive_share": round(len(snap) / len(chases), 4),
                         "rrr_by_outcome": {int(k): describe(g.rrr.clip(upper=40)) for k, g in snap.groupby("chase_success")},
                         "wickets_remaining_by_outcome": {int(k): describe(g.wickets_remaining) for k, g in snap.groupby("chase_success")}}
    out["checkpoint_summary"] = cps
    out["rrr_curve_by_checkpoint"] = {}
    for name, balls in SB.checkpoints(fmt).items():
        snap = SB.snapshot(states, balls)
        if len(snap) >= 60:
            out["rrr_curve_by_checkpoint"][name] = rate_table(snap, "rrr", rrr_cuts, rrr_labels, min_n=8)
    feature_stats = {}
    for f in ("rrr", "crr", "wickets_remaining", "runs_remaining", "score_progress"):
        feature_stats[f] = {int(k): describe(g[f].clip(upper=40) if f == "rrr" else g[f]) for k, g in oe.groupby("chase_success")}
    out["feature_distribution_by_outcome"] = feature_stats
    ven = chases.dropna(subset=["venue_id"]).groupby("venue_id").success.agg(["size", "mean"]).reset_index()
    ven = ven[ven["size"] >= 10]
    names = pd.read_csv("data/mappings/venue_attributes.csv").set_index("venue_id").canonical_name
    ven["venue"] = ven.venue_id.map(names)
    out["by_venue"] = {"note": "only venues mapped with 'matched' status and >=10 chases", "venues": int(len(ven)),
                       "mapped_chase_share": round(float(chases.venue_id.notna().mean()), 3),
                       "rows": records(ven.rename(columns={"size": "n", "mean": "rate"}).round(4).sort_values("n", ascending=False).head(15))}
    team = chases.groupby("team").success.agg(["size", "mean"]).reset_index()
    team = team[team["size"] >= (25 if len(chases) > 300 else 12)]
    out["by_team"] = records(team.rename(columns={"size": "n", "mean": "rate"}).round(4).sort_values("rate", ascending=False))
    chases["season"] = pd.to_datetime(m.date.reindex(chases.uid).values).year
    out["by_season"] = rate_table(chases.rename(columns={"success": "chase_success"}), "season", min_n=8)
    corr = oe[["rrr", "crr", "rr_diff", "wickets_remaining", "runs_remaining", "balls_remaining", "target", "score_progress", "chase_success"]].corr().round(3)
    out["correlation"] = {"columns": corr.columns.tolist(), "matrix": corr.values.tolist()}
    return out
