import json
import math

from config.settings import get_settings

S = get_settings()
STATS = S.outputs_dir / "statistics"
FORMATS = ["test", "odi", "odi_wc", "t20i", "t20_wc", "ipl"]
BALL_FORMATS = ["odi", "odi_wc", "t20i", "t20_wc", "ipl"]


class NotFound(Exception):
    pass


class BadRequest(Exception):
    pass


def _clean_nonfinite(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, list):
        return [_clean_nonfinite(v) for v in value]
    if isinstance(value, dict):
        return {k: _clean_nonfinite(v) for k, v in value.items()}
    return value


def read_json(path):
    if not path.is_file():
        raise NotFound(f"{path.relative_to(S.project_root).as_posix()} has not been generated yet")
    return _clean_nonfinite(json.loads(path.read_text(encoding="utf-8")))


def check_format(fmt, allowed=FORMATS):
    if fmt not in allowed:
        raise BadRequest(f"unknown format '{fmt}'; choose from {allowed}")
    return fmt
