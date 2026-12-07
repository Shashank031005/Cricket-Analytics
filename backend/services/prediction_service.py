from backend.services.common import BadRequest
from src.prediction import match_prediction as MP
from src.prediction.prediction_pipeline import FIELDS


def catalogue():
    reg = MP.registry()
    tasks = {}
    for m in reg["models"]:
        t = tasks.setdefault(m["task"], {"datasets": {}, "fields": FIELDS[m["task"]]})
        key = m["dataset"]
        t["datasets"].setdefault(key, []).append({"model": m["model"], "metrics": m["metrics"], "checkpoint_over": m.get("checkpoint_over")})
    return tasks


def predict(task, dataset, model, inputs):
    try:
        return MP.predict(task, dataset, model, inputs)
    except MP.InvalidInput as exc:
        raise BadRequest(str(exc))
