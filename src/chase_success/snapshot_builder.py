import pandas as pd

from config.settings import get_settings

S = get_settings()
FEATURES = ["target", "runs_scored", "wickets_lost", "wickets_remaining", "balls_elapsed", "balls_remaining",
            "runs_remaining", "crr", "rrr", "rr_diff", "score_progress", "wicket_pressure", "last18"]
CHECKPOINT_OVERS = {"T20": [1, 3, 5, 10, 15], "ODI": [5, 10, 15, 25, 35, 40]}
FRACTIONS = [0.25, 0.5, 0.75]
LIMIT = {"T20": 120, "ODI": 300}
FORMAT_LABEL = {"ipl": "IPL", "t20i": "T20I", "t20_wc": "T20 World Cup", "odi": "ODI", "odi_wc": "ODI World Cup"}


def load_states(ds):
    return pd.read_pickle(S.features_dir / f"chase_states_{ds}.pkl.gz")


def over_end(states):
    return states[states.balls_elapsed % 6 == 0].reset_index(drop=True)


def checkpoints(fmt):
    limit = LIMIT[fmt]
    out = {f"over_{o}": o * 6 for o in CHECKPOINT_OVERS[fmt]}
    taken = set(out.values())
    out |= {f"fraction_{int(f * 100)}": int(limit * f) for f in FRACTIONS if int(limit * f) not in taken}
    return out


def snapshot(states, balls):
    return states[states.balls_elapsed == balls].reset_index(drop=True)
