import numpy as np
import pandas as pd
from scipy import stats

from src.analytics.tables import regular
from src.analytics.eda import records


def _agg(d, inn, m, label):
    d = regular(d)
    legal = d["legal"].astype("boolean").fillna(d.runs_extras == 0).astype(bool)
    d = d.assign(_l=legal, _b=d.runs_batter.isin([4, 6]), _six=d.runs_batter == 6, _d=legal & (d.runs_total == 0))
    n = d.uid.nunique()
    first = inn[(inn.innings == 1) & inn.uid.isin(d.uid.unique())]
    v = m[m.uid.isin(d.uid.unique()) & m.chase_valid]
    return {"variant": label, "matches": int(n), "run_rate": round(d.runs_total.sum() / d._l.sum() * 6, 3),
            "boundary_pct": round(d._b.sum() / d._l.sum() * 100, 2), "dot_pct": round(d._d.sum() / d._l.sum() * 100, 2),
            "sixes_per_match": round(d._six.sum() / n, 2), "wickets_per_match": round(d.is_wicket.sum() / n, 2),
            "mean_first_innings": round(float(first.runs.mean()), 1),
            "chase_success_rate": round(float(v.chase_success.mean()), 4) if len(v) else None}, first.runs.values


def compare(deliveries, innings, matches):
    ex = set(matches[matches.exclusive_of_wc].uid)
    variants = {"ipl": deliveries["ipl"], "t20i_all": deliveries["t20i"],
                "t20i_excl_wc": deliveries["t20i"][deliveries["t20i"].uid.isin(ex)],
                "t20_wc": deliveries["t20_wc"], "odi_all": deliveries["odi"],
                "odi_excl_wc": deliveries["odi"][deliveries["odi"].uid.isin(ex)], "odi_wc": deliveries["odi_wc"]}
    rows, scores = [], {}
    for label, d in variants.items():
        row, s = _agg(d, innings, matches, label)
        rows.append(row)
        scores[label] = s
    tests = []
    for a, b, name in (("odi_excl_wc", "odi_wc", "ODI (excl. WC) vs ODI World Cup"),
                       ("t20i_excl_wc", "t20_wc", "T20I (excl. WC) vs T20 World Cup"),
                       ("ipl", "t20i_excl_wc", "IPL vs T20I (excl. WC)")):
        x, y = scores[a], scores[b]
        t = stats.ttest_ind(x, y, equal_var=False)
        u = stats.mannwhitneyu(x, y)
        pooled = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
        tests.append({"comparison": name, "n_a": int(len(x)), "n_b": int(len(y)), "mean_a": round(float(x.mean()), 1),
                      "mean_b": round(float(y.mean()), 1), "welch_t_p": float(t.pvalue), "mann_whitney_p": float(u.pvalue),
                      "cohens_d": round(float((x.mean() - y.mean()) / pooled), 3)})
    season = {}
    for label in ("ipl", "t20i_excl_wc", "t20_wc", "odi_excl_wc", "odi_wc"):
        d = regular(variants[label])
        d = d.assign(season=pd.to_datetime(d.date).dt.year)
        g = d.groupby("season").agg(runs=("runs_total", "sum"), n=("runs_total", "size"), m=("uid", "nunique"))
        g = g[g.m >= 5]
        season[label] = records(((g.runs / g.n) * 6).round(3).rename("run_rate").reset_index())
    return {"summary": rows, "tests": tests, "run_rate_by_season": season,
            "notes": ["World Cup matches found inside the ODI/T20I files are excluded in *_excl_wc variants.",
                      "T20I file ends 2023-08-22; ODI file ends 2023-06-09.",
                      "ODI World Cup balls are approximated by deliveries without extras (no wides flag)."]}
