import numpy as np
import pandas as pd

from src.analytics.eda import describe, hist, records
from src.ingestion import registry_loader as R


def _team_innings(tm):
    rows = []
    for team in ("Team1", "Team2"):
        for k in (1, 2):
            r = tm[["Match ID", "Match Start Date", f"{team} Name", f"Innings{k} {team} Runs Scored",
                    f"Innings{k} {team} Wickets Fell"]].copy()
            r.columns = ["match", "date", "team", "runs", "wickets"]
            r["team_innings"] = k
            rows.append(r)
    out = pd.concat(rows).dropna(subset=["runs"])
    out["decade"] = (pd.to_datetime(out.date, errors="coerce").dt.year // 10 * 10).astype("Int64")
    return out


def test_eda():
    tm = R.load("test", "matches").df
    bat = R.load("test", "batting_card").df
    bowl = R.load("test", "bowling_card").df
    par = R.load("test", "partnership_card").df
    fow = R.load("test", "fow_card").df
    pl = R.load("test", "players").df.set_index("player_id").player_name
    tm["year"] = pd.to_datetime(tm["Match Start Date"], errors="coerce").dt.year
    tm["decade"] = tm.year // 10 * 10
    ti = _team_innings(tm)
    result = np.where(tm["Match Winner"].notna(), "win", np.where(tm["Match Result Text"].str.contains("tied", na=False),
                                                                  "tie", "draw"))
    tm["result"] = result
    decisive = tm[tm.result == "win"]
    out = {"matches": int(len(tm)), "year_range": [int(tm.year.min()), int(tm.year.max())]}
    out["matches_per_decade"] = records(tm.groupby("decade").size().reset_index(name="matches"))
    out["result_distribution"] = tm.result.value_counts().to_dict()
    out["draw_rate_by_decade"] = records(tm.assign(draw=tm.result == "draw").groupby("decade").draw.mean().round(3).reset_index())
    out["toss_decision"] = tm["Toss Winner Choice"].value_counts().to_dict()
    tw = decisive.dropna(subset=["Toss Winner"])
    out["toss_winner_wins_match"] = {"matches": int(len(tw)), "rate": round(float((tw["Toss Winner"] == tw["Match Winner"]).mean()), 4)}
    out["matches_by_country"] = records(tm["Match Venue (Country)"].value_counts().head(12).rename_axis("country").reset_index(name="matches"))
    wins = tm["Match Winner"].value_counts()
    played = pd.concat([tm["Team1 Name"], tm["Team2 Name"]]).value_counts()
    out["team_win_rate"] = records(pd.DataFrame({"wins": wins, "played": played}).dropna()
                                   .assign(win_rate=lambda x: (x.wins / x.played).round(3)).sort_values("played", ascending=False)
                                   .head(10).rename_axis("team").reset_index())
    out["innings_scores"] = {"summary": describe(ti.runs), "hist": hist(ti.runs, 25),
                             "mean_by_decade": records(ti.groupby("decade").runs.mean().round(1).reset_index()),
                             "by_team_innings": {int(k): describe(g.runs) for k, g in ti.groupby("team_innings")},
                             "boxplot_by_decade": {str(int(k)): g.runs.tolist() for k, g in ti.groupby("decade")}}
    bat = bat.merge(tm[["Match ID", "decade"]], on="Match ID")
    bat["name"] = bat.batsman.map(pl).fillna(bat.batsman.astype(str))
    p = bat.groupby("name").agg(innings=("runs", "size"), runs=("runs", "sum"), outs=("isOut", "sum"),
                                balls=("balls", "sum"), fifties=("runs", lambda s: int(((s >= 50) & (s < 100)).sum())),
                                hundreds=("runs", lambda s: int((s >= 100).sum())), sd=("runs", "std")).reset_index()
    p["average"] = (p.runs / p.outs.replace(0, np.nan)).round(2)
    q = p[p.innings >= 50]
    out["batting"] = {"min_innings": 50, "qualified": int(len(q)), "top_runs": records(q.nlargest(15, "runs")),
                      "top_average": records(q[q.innings >= 80].nlargest(15, "average")),
                      "innings_runs_hist": hist(bat.runs, 10), "innings_runs_summary": describe(bat.runs),
                      "dismissals": bat.wicketType.value_counts().head(10).to_dict(),
                      "mean_runs_by_decade": records(bat.groupby("decade").runs.mean().round(2).reset_index()),
                      "balls_available_share": round(float(bat.balls.notna().mean()), 3)}
    bowl["name"] = bowl["bowler id"].map(pl).fillna(bowl["bowler id"].astype(str))
    b = bowl.groupby("name").agg(innings=("wickets", "size"), wickets=("wickets", "sum"), runs=("conceded", "sum"),
                                 balls=("balls", "sum")).reset_index()
    b["average"] = (b.runs / b.wickets.replace(0, np.nan)).round(2)
    b["strike_rate"] = (b.balls / b.wickets.replace(0, np.nan)).round(2)
    qb = b[b.innings >= 50]
    out["bowling"] = {"min_innings": 50, "qualified": int(len(qb)), "top_wickets": records(qb.nlargest(15, "wickets")),
                      "best_average": records(qb[qb.wickets >= 150].nsmallest(15, "average")),
                      "wickets_per_innings": bowl.wickets.value_counts().sort_index().to_dict(),
                      "id_mapped_share": round(float(bowl["bowler id"].isin(pl.index).mean()), 3)}
    par = par.merge(tm[["Match ID", "decade"]], on="Match ID")
    out["partnerships"] = {"summary": describe(par["partnership runs"]), "hist": hist(par["partnership runs"], 10),
                           "by_wicket": records(par.groupby("for wicket").agg(n=("partnership runs", "size"),
                                                mean_runs=("partnership runs", "mean"), median=("partnership runs", "median"),
                                                max=("partnership runs", "max")).round(1).reset_index()),
                           "top": records(par.nlargest(10, "partnership runs")[["Match ID", "for wicket", "team", "player1", "player2", "partnership runs"]]),
                           "mean_by_decade": records(par.groupby("decade")["partnership runs"].mean().round(1).reset_index())}
    out["fall_of_wickets"] = {"mean_runs_at_wicket": records(fow.groupby("wicket").runs.mean().round(1).reset_index()),
                              "over_available_share": round(float(fow.over.notna().mean()), 3)}
    b2 = bat[bat.balls.notna()].copy()
    b2["uid"] = b2["Match ID"]
    g = b2.groupby(["uid", "innings"])
    b2["z"] = (b2.runs - g.runs.transform("mean")) / g.runs.transform("std").replace(0, np.nan)
    pr = b2.groupby("name").agg(innings=("z", "size"), mean_z=("z", "mean")).reset_index()
    out["match_relative"] = {"basis": "same team innings (Test), innings with balls recorded", "min_innings": 50,
                             "top": records(pr[pr.innings >= 50].nlargest(15, "mean_z").round(3))}
    return out
