import pandas as pd

from backend.services.common import BALL_FORMATS, STATS, BadRequest, S, check_format, read_json

_CACHE = {}
MIN_BALLS = {"ipl": 300, "t20i": 150, "t20_wc": 100, "odi": 600, "odi_wc": 200}


def _tables():
    if not _CACHE:
        _CACHE["bi"] = pd.read_pickle(S.features_dir / "batter_innings.pkl.gz")
        _CACHE["bo"] = pd.read_pickle(S.features_dir / "bowler_innings.pkl.gz")
        _CACHE["inn"] = pd.read_pickle(S.processed_dir / "innings.pkl.gz")
        _CACHE["m"] = pd.read_pickle(S.processed_dir / "matches.pkl.gz")
        _CACHE["attrs"] = pd.read_csv(S.project_root / "data" / "mappings" / "venue_attributes.csv")
    return _CACHE


def search_players(fmt, query, limit=15):
    check_format(fmt, BALL_FORMATS)
    bi = _tables()["bi"]
    names = bi[(bi.dataset == fmt) & bi.batter.str.contains(query, case=False, regex=False)].groupby("batter").balls.sum().nlargest(limit)
    return [{"player": n, "balls_faced": int(b)} for n, b in names.items()]


def _player_row(fmt, name):
    t = _tables()
    b = t["bi"][(t["bi"].dataset == fmt) & (t["bi"].batter == name)]
    o = t["bo"][(t["bo"].dataset == fmt) & (t["bo"].bowler == name)]
    row = {"player": name, "format": fmt}
    if len(b):
        row |= {"innings": int(len(b)), "runs": int(b.runs.sum()), "balls": int(b.balls.sum()), "average": round(b.runs.sum() / max(b.out.sum(), 1), 2),
                "strike_rate": round(b.runs.sum() / max(b.balls.sum(), 1) * 100, 2), "boundary_pct": round((b.fours.sum() + b.sixes.sum()) / max(b.balls.sum(), 1) * 100, 2),
                "dot_pct": round(b.dots.sum() / max(b.balls.sum(), 1) * 100, 2), "consistency_cv": round(float(b.runs.std() / max(b.runs.mean(), 1e-9)), 3) if len(b) > 1 else None}
    if len(o):
        row |= {"bowl_innings": int(len(o)), "wickets": int(o.wickets.sum()), "economy": round(o.runs.sum() / max(o.balls.sum(), 1) * 6, 2),
                "bowling_strike_rate": round(o.balls.sum() / o.wickets.sum(), 2) if o.wickets.sum() else None,
                "bowling_dot_pct": round(o.dots.sum() / max(o.balls.sum(), 1) * 100, 2), "balls_bowled": int(o.balls.sum())}
    row["sample_ok"] = bool(row.get("balls", 0) >= MIN_BALLS[fmt] or row.get("balls_bowled", 0) >= MIN_BALLS[fmt])
    return row


def _percentiles(fmt, row):
    t = _tables()
    b = t["bi"][t["bi"].dataset == fmt].groupby("batter").agg(runs=("runs", "sum"), balls=("balls", "sum"), fours=("fours", "sum"), sixes=("sixes", "sum"), dots=("dots", "sum"))
    b = b[b.balls >= MIN_BALLS[fmt]]
    out = {}
    if "strike_rate" in row and len(b):
        out["strike_rate_pct"] = round(float((b.runs / b.balls * 100 <= row["strike_rate"]).mean() * 100), 1)
        out["boundary_pct_pct"] = round(float(((b.fours + b.sixes) / b.balls * 100 <= row["boundary_pct"]).mean() * 100), 1)
        out["dot_pct_pct_lower_is_better"] = round(float((b.dots / b.balls * 100 >= row["dot_pct"]).mean() * 100), 1)
    return out


def compare_players(names, fmt):
    check_format(fmt, BALL_FORMATS)
    if not 1 <= len(names) <= 6:
        raise BadRequest("choose between 1 and 6 players")
    rows = [_player_row(fmt, n) for n in names]
    for r in rows:
        r["percentiles"] = _percentiles(fmt, r)
    return {"format": fmt, "min_balls_for_ranking": MIN_BALLS[fmt], "players": rows,
            "note": "Compare within one format only; percentiles are against players with the minimum sample."}


def player_trend(name, fmt):
    t = _tables()
    b = t["bi"][(t["bi"].dataset == fmt) & (t["bi"].batter == name)].copy()
    b["season"] = pd.to_datetime(b.date).dt.year
    g = b.groupby("season").agg(innings=("runs", "size"), runs=("runs", "sum"), balls=("balls", "sum"))
    g["strike_rate"] = (g.runs / g.balls * 100).round(2)
    return g.reset_index().to_dict("records")


def compare_teams(teams, fmt):
    check_format(fmt, BALL_FORMATS)
    t = _tables()
    inn, m = t["inn"], t["m"]
    out = []
    for team in teams:
        i = inn[(inn.dataset == fmt) & (inn.batting_team == team) & (inn.innings <= 2)]
        if i.empty:
            out.append({"team": team, "error": "no data"})
            continue
        bowl = inn[(inn.dataset == fmt) & (inn.bowling_team == team) & (inn.innings <= 2)]
        chases = m[(m.dataset == fmt) & (m.inn2_team == team) & m.chase_valid]
        balls = i.legal_balls.fillna(i.deliveries)
        out.append({"team": team, "innings": int(len(i)), "mean_score": round(float(i.runs.mean()), 1), "run_rate": round(float(i.runs.sum() / (balls.sum() / 6)), 2),
                    "wickets_lost_per_innings": round(float(i.wickets.mean()), 2), "boundary_pct": round(float((i.fours + i.sixes).sum() / i.deliveries.sum() * 100), 2),
                    "dot_pct": round(float(i.dots.sum() / i.deliveries.sum() * 100), 2), "consistency_cv": round(float(i.runs.std() / i.runs.mean()), 3),
                    "runs_conceded_per_innings": round(float(bowl.runs.mean()), 1) if len(bowl) else None,
                    "chases": int(len(chases)), "chase_success": round(float(chases.chase_success.mean()), 3) if len(chases) >= 10 else None})
    return {"format": fmt, "teams": out}


def team_list(fmt):
    check_format(fmt, BALL_FORMATS)
    inn = _tables()["inn"]
    s = inn[(inn.dataset == fmt) & (inn.innings == 1)].batting_team.value_counts()
    return [{"team": k, "innings": int(v)} for k, v in s.head(40).items()]


def format_comparison():
    return read_json(STATS / "cross_format" / "comparison.json")


def venue_compare(venue_ids, fmt=None):
    t = _tables()
    m, attrs = t["m"], t["attrs"].set_index("venue_id")
    rows = []
    for vid in venue_ids:
        if vid not in attrs.index:
            rows.append({"venue_id": vid, "error": "unknown venue"})
            continue
        a = attrs.loc[vid]
        sub = m[(m.venue_id == vid) & m.inn1_runs.notna()]
        if fmt:
            sub = sub[sub.dataset == fmt]
        row = {"venue_id": vid, "venue": a.canonical_name, "city": a.city, "matches": int(len(sub)),
               "mean_first_innings": round(float(sub.inn1_runs.mean()), 1) if len(sub) else None,
               "chase_success": round(float(sub[sub.chase_valid].chase_success.mean()), 3) if sub.chase_valid.sum() >= 5 else None,
               "validated": {"geography": bool(a.geo_validated), "boundaries": bool(a.boundary_validated), "pitch": bool(a.pitch_validated)}}
        if a.boundary_validated:
            row["boundary_avg_m"] = float(a.boundary_avg_m)
        if a.geo_validated:
            row |= {"latitude": float(a.latitude), "longitude": float(a.longitude), "elevation_m": float(a.elevation_m), "country": a.country}
        if a.pitch_validated:
            row |= {"pitch_soil_type": a.pitch_soil_type, "pitch_behavior": a.pitch_behavior, "grass_coverage": a.grass_coverage}
        rows.append(row)
    return {"venues": rows, "note": "Attributes shown only where validated (placeholder coordinates and templated values are withheld)."}


def venue_list(fmt=None, min_matches=8):
    t = _tables()
    m = t["m"][t["m"].venue_id.notna()]
    if fmt:
        m = m[m.dataset == fmt]
    g = m.groupby("venue_id").size()
    g = g[g >= min_matches].sort_values(ascending=False)
    names = t["attrs"].set_index("venue_id").canonical_name
    return [{"venue_id": k, "venue": names.get(k), "matches": int(v)} for k, v in g.head(80).items()]
