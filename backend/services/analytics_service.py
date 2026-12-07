from backend.services.common import BALL_FORMATS, STATS, BadRequest, check_format, read_json

SECTIONS = ["overview", "matches", "innings", "over_progression", "phases", "trends", "batting", "bowling", "match_relative", "venues", "chase"]


def section(fmt, name, season_from=None, season_to=None):
    check_format(fmt)
    if fmt == "test":
        if name not in ("eda", "overview"):
            raise BadRequest("Test cricket has a single 'eda' payload (no delivery-level sections)")
        data = read_json(STATS / "test" / "eda.json")
        return data
    if name not in SECTIONS:
        raise BadRequest(f"unknown section '{name}'; choose from {SECTIONS}")
    data = read_json(STATS / fmt / f"{name}.json")
    if season_from is not None or season_to is not None:
        data = _filter(data, season_from, season_to)
    return data


def _filter(obj, lo, hi):
    if isinstance(obj, list):
        keep = []
        for row in obj:
            if isinstance(row, dict) and "season" in row:
                try:
                    year = int(str(row["season"])[:4])
                except ValueError:
                    keep.append(row)
                    continue
                if (lo is None or year >= lo) and (hi is None or year <= hi):
                    keep.append(row)
            else:
                keep.append(row)
        return keep
    if isinstance(obj, dict):
        return {k: _filter(v, lo, hi) for k, v in obj.items()}
    return obj


def formats():
    return {"formats": FORMATS_META, "sections": SECTIONS}


FORMATS_META = [{"id": "test", "label": "Test", "ball_by_ball": False}, {"id": "odi", "label": "ODI", "ball_by_ball": True},
                {"id": "odi_wc", "label": "ODI World Cup", "ball_by_ball": True}, {"id": "t20i", "label": "T20I", "ball_by_ball": True},
                {"id": "t20_wc", "label": "T20 World Cup", "ball_by_ball": True}, {"id": "ipl", "label": "IPL", "ball_by_ball": True}]
