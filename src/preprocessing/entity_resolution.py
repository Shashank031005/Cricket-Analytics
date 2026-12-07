import re
import unicodedata
from difflib import SequenceMatcher

import pandas as pd

from src.ingestion import registry_loader as R

STOP = {"ground", "stadium", "cricket", "the", "international", "sports", "club", "complex", "association"}
CITY_ALIAS = {"bangalore": "bengaluru", "bombay": "mumbai", "madras": "chennai", "calcutta": "kolkata",
              "poona": "pune", "baroda": "vadodara", "dacca": "dhaka", "mohali": "chandigarh",
              "new delhi": "delhi", "chattogram": "chittagong"}
VENUE_ALIAS = {"feroz shah kotla": "arun jaitley stadium", "sardar patel stadium motera": "narendra modi stadium",
               "mohali stadium": "punjab cricket association is bindra stadium"}
PLACEHOLDER = (20.0, 75.0)


def norm(text):
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    text = text.replace("&", " and ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text)).strip()


def norm_city(text):
    c = norm(text) if isinstance(text, str) else ""
    return CITY_ALIAS.get(c, c)


def tokens(name):
    return {t for t in norm(name).split() if t not in STOP}


def split_raw(raw):
    name, _, city = raw.partition("|")
    if not city and "," in name:
        name, _, city = name.partition(",")
    return name.strip(), city.strip()


def venue_attributes(master):
    m = master.copy()
    coords = list(zip(m.latitude, m.longitude))
    placeholder = pd.Series([c == PLACEHOLDER for c in coords], index=m.index)
    m["geo_validated"] = ~placeholder & (m.country != "International")
    bcols = [c for c in m.columns if c.startswith("boundary_")]
    m["boundary_key"] = m[bcols].astype(str).agg("|".join, axis=1)
    m["boundary_validated"] = m.groupby("boundary_key")["venue_id"].transform("size") <= 2
    m["pitch_key"] = m[["pitch_soil_type", "pitch_behavior", "grass_coverage"]].astype(str).agg("|".join, axis=1)
    m["pitch_validated"] = m.groupby("pitch_key")["venue_id"].transform("size") <= 10
    m["elevation_validated"] = m["geo_validated"]
    return m.drop(columns=["boundary_key", "pitch_key"])


def resolve_venues(raw_venues, master):
    cands = []
    for r in master.itertuples():
        base = r.canonical_name.split(",")[0]
        cands.append((r.venue_id, {norm(r.canonical_name), norm(base)}, tokens(base), norm_city(r.city)))
    rows = []
    for dataset, raw, n_matches in raw_venues:
        name, city = split_raw(raw)
        n, c = norm(name), norm_city(city)
        n = VENUE_ALIAS.get(n, n)
        toks = tokens(n)
        best = []
        for vid, variants, ctoks, ccity in cands:
            city_ok = bool(c) and c == ccity
            overlap = bool(toks and ctoks and (toks <= ctoks or ctoks <= toks))
            if n in variants:
                score, how = (1.0 if city_ok or not c else 0.95), "exact name"
            elif overlap and (city_ok or min(len(toks), len(ctoks)) >= 2):
                score, how = (0.92 if city_ok else 0.8), "token containment"
            else:
                ratio = max(SequenceMatcher(None, n, v).ratio() for v in variants)
                score, how = ratio * (1.0 if city_ok else (0.92 if not c else 0.8)), "fuzzy"
            if score >= 0.6:
                best.append((round(score, 3), vid, how, city_ok))
        best.sort(reverse=True)
        top = best[0] if best else (0.0, None, "none", False)
        ambiguous = len(best) > 1 and best[0][0] - best[1][0] < 0.03 and best[0][1] != best[1][1]
        if top[0] >= 0.9 and not ambiguous:
            status = "matched"
        elif top[0] >= 0.8 and not ambiguous:
            status = "probable"
        elif best:
            status = "review"
        else:
            status = "unmatched"
        rows.append(dict(dataset=dataset, raw_venue=raw, matches_or_rows=n_matches, venue_id=top[1],
                         confidence=top[0], method=top[2], city_agrees=top[3], status=status,
                         ambiguous=ambiguous, n_candidates=len(best),
                         alt_venue_ids=";".join(str(b[1]) for b in best[1:3])))
    return pd.DataFrame(rows)


def initials_key(full):
    parts = norm(full).split()
    return " ".join(["".join(p[0] for p in parts[:-1]), parts[-1]]).strip() if len(parts) > 1 else norm(full)


def compact_key(name):
    return re.sub(r"[^a-z]", "", norm(name))


def player_universe():
    ipl = R.load("ipl", "players", men_only=True).df[["player", "cricsheet_id"]].assign(source="ipl")
    wc = R.load("t20_wc", "players", men_only=True).df[["player", "cricsheet_id"]].assign(source="t20wc")
    cs = pd.concat([ipl, wc]).groupby("cricsheet_id").agg(
        name=("player", "first"), sources=("source", lambda s: ",".join(sorted(set(s))))).reset_index()
    cs["key"] = cs["name"].map(compact_key)
    return cs


def resolve_players(name_contexts, test_players):
    cs = player_universe()
    by_key = cs.groupby("key")["cricsheet_id"].apply(list).to_dict()
    by_init = {}
    for r in cs.itertuples():
        by_init.setdefault(initials_key(r.name), []).append(r.cricsheet_id)
    rows = []
    for dataset, name in name_contexts:
        ids = by_key.get(compact_key(name), [])
        rows.append(dict(dataset=dataset, raw_name=name, canonical_id=ids[0] if len(ids) == 1 else None,
                         method="name match to cricsheet id", confidence=0.8 if len(ids) == 1 else 0.0,
                         n_candidates=len(ids),
                         status="linked_name_only" if len(ids) == 1 else ("ambiguous" if ids else "unlinked")))
    for r in test_players.itertuples():
        ids = by_init.get(initials_key(r.player_name), [])
        rows.append(dict(dataset="test", raw_name=r.player_name, canonical_id=ids[0] if len(ids) == 1 else None,
                         method="initials+surname to cricsheet id", confidence=0.7 if len(ids) == 1 else 0.0,
                         n_candidates=len(ids),
                         status="linked_name_only" if len(ids) == 1 else ("ambiguous" if ids else "unlinked")))
    return pd.DataFrame(rows), cs


def tag_overlaps(children, parents, label):
    key = lambda df: {(r.date, frozenset((r.team1, r.team2))): r.uid for r in df.itertuples()}
    pk = key(parents)
    rows = []
    for r in children.itertuples():
        k = (r.date, frozenset((r.team1, r.team2)))
        method, uid = "date+team pair", pk.get(k)
        if uid is None:
            for delta in (-1, 1):
                alt = (r.date + pd.Timedelta(days=delta), frozenset((r.team1, r.team2)))
                if alt in pk:
                    uid, method = pk[alt], f"team pair, date {delta:+d} day"
        rows.append(dict(relation=label, child_uid=r.uid, parent_uid=uid, method=method if uid else "none",
                         confidence=1.0 if uid and method == "date+team pair" else (0.9 if uid else 0.0),
                         found=uid is not None, child_date=r.date))
    return pd.DataFrame(rows)


def women_only_names():
    ip = R.load("ipl", "players").df
    tp = R.load("t20_wc", "players").df
    women = set(ip[ip.leagues == "WPL"].player) | set(tp[tp.competitions != "Men's T20 World Cup"].player)
    men = set(ip[ip.leagues == "IPL"].player) | set(tp[tp.competitions == "Men's T20 World Cup"].player)
    return women - men


def detect_women_matches(d, names, min_names=5):
    pairs = pd.concat([d[["uid", "batter"]].rename(columns={"batter": "n"}),
                       d[["uid", "bowler"]].rename(columns={"bowler": "n"})]).drop_duplicates()
    counts = pairs[pairs.n.isin(names)].groupby("uid").n.nunique()
    return counts[counts >= min_names]
