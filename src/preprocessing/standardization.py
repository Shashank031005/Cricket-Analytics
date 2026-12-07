import numpy as np
import pandas as pd

from src.ingestion import registry_loader as R
from src.preprocessing import entity_resolution as ER

UNIFIED = ["dataset", "uid", "date", "season", "innings", "is_super_over", "over", "legal",
           "legal_balls_cum", "batting_team", "bowling_team", "batter", "bowler", "batter_id",
           "bowler_id", "runs_batter", "runs_extras", "runs_total", "is_wicket", "wicket_kind",
           "player_out", "venue_raw"]
TEAM_FIX = {"Swaziland": "Eswatini"}


def build_team_map():
    names = R.load("ipl", "team_names", men_only=True).df
    rows = [{"raw_name": r.team_name_as_recorded, "team": r.current_name, "scope": "ipl",
             "source": "ipl/team_names.csv"} for r in names.itertuples()]
    rows += [{"raw_name": k, "team": v, "scope": "national", "source": "manual alias"}
             for k, v in TEAM_FIX.items()]
    return pd.DataFrame(rows)


def _team_lookup(team_map):
    return dict(zip(team_map.raw_name, team_map.team))


def _finish(df, dataset, team_lookup):
    for col in ("batting_team", "bowling_team"):
        df[col] = df[col].map(lambda x: team_lookup.get(x, x)).astype("category")
    df["dataset"] = dataset
    for col in UNIFIED:
        if col not in df:
            df[col] = pd.NA
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["season"] = df["season"].astype(str)
    return df[UNIFIED].reset_index(drop=True)


def _cricsheet(dataset_id, tag, team_lookup):
    d = R.load(dataset_id, "deliveries", men_only=True).df
    m = R.load(dataset_id, "matches", men_only=True).df[["match_id", "venue", "ground", "ground_city"]]
    d = d.merge(m, on="match_id", how="left")
    d["uid"] = tag + "_" + d["match_id"].astype(str)
    d["over"] = d["over_number"]
    d["legal"] = d["is_legal_ball"].astype(bool)
    d["legal_balls_cum"] = d["innings_legal_balls"]
    d["wicket_kind"] = d["wicket_kind"]
    d["is_wicket"] = d["is_wicket"].astype(bool)
    d["is_super_over"] = d["is_super_over"].astype(bool)
    d["runs_batter"], d["runs_extras"] = d["runs_batter"], d["runs_extras"]
    d["venue_raw"] = d["ground"].fillna(d["venue"]) + "|" + d["ground_city"].fillna("")
    return _finish(d, dataset_id, team_lookup)


def build_ipl(team_lookup):
    return _cricsheet("ipl", "ipl", team_lookup)


def build_t20wc(team_lookup):
    return _cricsheet("t20_wc", "t20wc", team_lookup)


def build_odi(team_lookup):
    d = R.load("odi", "deliveries").df
    d["uid"] = "odi_" + d["match_id"].astype(str)
    d["date"] = d["start_date"]
    d["over"] = np.floor(d["ball"] + 1e-6).astype(int) + 1
    d["legal"] = d["wides"].isna() & d["noballs"].isna()
    d["is_super_over"] = d["innings"] > 2
    d["legal_balls_cum"] = d.groupby(["uid", "innings"])["legal"].cumsum()
    d["runs_batter"], d["runs_extras"] = d["runs_off_bat"], d["extras"]
    d["runs_total"] = d["runs_off_bat"] + d["extras"]
    d["is_wicket"] = d["wicket_type"].notna()
    d["wicket_kind"], d["player_out"] = d["wicket_type"], d["player_dismissed"]
    d["batter"], d["batter_id"], d["bowler_id"] = d["striker"], pd.NA, pd.NA
    d["venue_raw"] = d["venue"] + "|"
    return _finish(d, "odi", team_lookup)


def build_odi_wc(team_lookup):
    d = R.load("odi_wc", "deliveries").df
    m = R.load("odi_wc", "matches").df[["match_id", "date", "venue", "city"]]
    d = d.merge(m, on="match_id", how="left")
    d["uid"] = "odiwc_" + d["match_id"].astype(str)
    d["season"] = pd.to_datetime(d["date"]).dt.year
    d["innings"], d["over"] = d["inning"], d["over"] + 1
    d["is_super_over"] = False
    d["legal"], d["legal_balls_cum"] = pd.NA, pd.NA
    d["runs_batter"], d["runs_extras"], d["runs_total"] = d["runs_off_bat"], d["extras"], d["total_runs"]
    d["is_wicket"] = d["is_wicket"].astype(bool)
    d["wicket_kind"] = d["wicket_type"]
    d["venue_raw"] = d["venue"] + "|" + d["city"].fillna("")
    return _finish(d, "odi_wc", team_lookup)


def build_t20i(team_lookup):
    d = R.load("t20i", "deliveries").df
    d["uid"] = "t20i_" + d["Match ID"].astype(str)
    d["date"] = d["Date"]
    d["season"] = pd.to_datetime(d["Date"], errors="coerce").dt.year
    d["innings"], d["over"] = d["Innings"], d["Over"]
    d["is_super_over"] = False
    d["legal"] = d["Valid Ball"].astype(bool)
    d["legal_balls_cum"] = d.groupby(["uid", "innings"])["legal"].cumsum()
    d["batting_team"] = np.where(d["Innings"] == 1, d["Bat First"], d["Bat Second"])
    d["bowling_team"] = np.where(d["Innings"] == 1, d["Bat Second"], d["Bat First"])
    d["batter"], d["bowler"] = d["Batter"], d["Bowler"]
    d["runs_batter"], d["runs_extras"], d["runs_total"] = d["Batter Runs"], d["Extra Runs"], d["Runs From Ball"]
    d["is_wicket"] = d["Wicket"].astype(bool)
    d["wicket_kind"], d["player_out"] = d["Method"], d["Player Out"]
    d["batter_id"] = d["bowler_id"] = pd.NA
    d["venue_raw"] = d["Venue"] + "|"
    return _finish(d, "t20i", team_lookup)


WOMEN_NAMES = None
EXCLUDED = {}


def drop_women(d, dataset):
    global WOMEN_NAMES
    if WOMEN_NAMES is None:
        WOMEN_NAMES = ER.women_only_names()
    flagged = ER.detect_women_matches(d, WOMEN_NAMES)
    EXCLUDED[dataset] = flagged
    return d[~d.uid.isin(flagged.index)].reset_index(drop=True)


def _guard(fn, dataset):
    def wrapped(lookup):
        return drop_women(fn(lookup), dataset)
    return wrapped


BUILDERS = {"ipl": build_ipl, "t20_wc": build_t20wc, "odi": _guard(build_odi, "odi"),
            "odi_wc": _guard(build_odi_wc, "odi_wc"), "t20i": _guard(build_t20i, "t20i")}


def innings_table(deliveries):
    g = deliveries[~deliveries.is_super_over].groupby(["uid", "innings"], observed=True)
    out = g.agg(dataset=("dataset", "first"), date=("date", "first"), batting_team=("batting_team", "first"),
                bowling_team=("bowling_team", "first"), runs=("runs_total", "sum"),
                wickets=("is_wicket", "sum"), deliveries=("runs_total", "size"),
                legal_balls=("legal_balls_cum", "max"), venue_raw=("venue_raw", "first"),
                fours=("runs_batter", lambda s: int((s == 4).sum())),
                sixes=("runs_batter", lambda s: int((s == 6).sum())),
                dots=("runs_total", lambda s: int((s == 0).sum()))).reset_index()
    out["batting_team"] = out["batting_team"].astype(str)
    out["bowling_team"] = out["bowling_team"].astype(str)
    return out


def build_matches(deliveries_by_ds, innings):
    rows = []
    for ds, tag in (("ipl", "ipl"), ("t20_wc", "t20wc")):
        m = R.load(ds, "matches", men_only=True).df
        for r in m.itertuples():
            rows.append(dict(
                dataset=ds, uid=f"{tag}_{r.match_id}", date=r.date, season=str(r.season), team1=r.team1,
                team2=r.team2, venue_raw=f"{r.ground if isinstance(r.ground, str) else r.venue}|"
                                           f"{r.ground_city if isinstance(r.ground_city, str) else ''}",
                toss_winner=r.toss_winner, toss_decision=r.toss_decision, winner=r.winner, result=r.result,
                method=r.method, inn1_team=r.innings1_team, inn2_team=r.innings2_team,
                target=r.target_runs, source="matches table"))
    wc = R.load("odi_wc", "matches").df
    for r in wc.itertuples():
        win = r.team1 if r.winner == 0 else r.team2
        toss = r.team1 if r.toss_winner == 0 else r.team2
        rows.append(dict(dataset="odi_wc", uid=f"odiwc_{r.match_id}", date=r.date, season=str(r.date)[:4],
                         team1=r.team1, team2=r.team2, venue_raw=f"{r.venue}|{r.city if isinstance(r.city, str) else ''}",
                         toss_winner=toss, toss_decision=r.toss_decision, winner=win, result="win",
                         source="matches table"))
    base = pd.DataFrame(rows)
    inn = innings.pivot(index="uid", columns="innings", values=["batting_team", "runs", "wickets"])
    derived = []
    for ds in ("odi", "t20i"):
        sub = innings[(innings.dataset == ds) & (innings.innings <= 2)]
        for uid, g in sub.groupby("uid"):
            g = g.set_index("innings")
            derived.append(dict(dataset=ds, uid=uid, date=g.date.iloc[0], season=str(g.date.iloc[0])[:4],
                                team1=g.batting_team.get(1), team2=g.bowling_team.get(1),
                                venue_raw=g.venue_raw.iloc[0], source="derived from deliveries"))
    out = pd.concat([base, pd.DataFrame(derived)], ignore_index=True)
    for k in (1, 2):
        col = {kk: innings[innings.innings == k].set_index("uid")[kk] for kk in ("batting_team", "runs", "wickets")}
        out[f"inn{k}_team"] = out["uid"].map(col["batting_team"])
        out[f"inn{k}_runs"] = out["uid"].map(col["runs"])
        out[f"inn{k}_wkts"] = out["uid"].map(col["wickets"])
    t20i_win = deliveries_by_ds["t20i"].groupby("uid", observed=True).size().index
    raw = R.load("t20i", "deliveries", usecols=["Match ID", "Winner", "Chased Successfully", "Target Score"]).df
    raw["uid"] = "t20i_" + raw["Match ID"].astype(str)
    first = raw.groupby("uid").first()
    is_t = out.dataset == "t20i"
    out.loc[is_t, "winner"] = out.loc[is_t, "uid"].map(first["Winner"])
    out.loc[is_t, "result"] = "win"
    out.loc[is_t, "target"] = out.loc[is_t, "uid"].map(first["Target Score"])
    is_o = out.dataset.isin(["odi", "odi_wc"])
    out.loc[is_o, "target"] = out.loc[is_o, "inn1_runs"] + 1
    return out


def chase_labels(matches):
    m = matches.copy()
    m["chasing_team"] = m["inn2_team"]
    has2 = m["inn2_runs"].notna() & m["inn1_runs"].notna()
    m["dls_or_revised"] = m["method"].notna() if "method" in m else False
    won = m["winner"] == m["chasing_team"]
    derived = m["dataset"] == "odi"
    m["chase_success"] = np.where(derived, (m["inn2_runs"] > m["inn1_runs"]).astype(float), won.astype(float))
    valid = has2 & (m["result"].fillna("win").isin(["win"]) | derived)
    m["chase_valid"] = valid
    m["chase_label_source"] = np.where(derived, "derived: innings totals (no D/L info)", "recorded winner")
    m.loc[~valid, "chase_success"] = np.nan
    return m
