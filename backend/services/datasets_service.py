import json

from backend.services.common import STATS, S, read_json
from config.dataset_registry import REGISTRY


def inventory():
    meta = read_json(S.metadata_dir / "dataset_metadata.json")
    files = {}
    for f in meta["files"]:
        files.setdefault(f["dataset_id"], []).append({k: f[k] for k in ("file_key", "source_file", "rows", "columns", "granularity", "loaded_status", "schema_ok", "rows_after_filter", "row_filter") if k in f})
    out = []
    for d in REGISTRY.values():
        out.append({"dataset_id": d.dataset_id, "name": d.name, "category": d.category, "cricket_format": d.cricket_format, "competition": d.competition,
                    "granularity": d.granularity, "ball_by_ball": d.has_ball_by_ball, "date_coverage": d.date_coverage, "gender_scope": d.gender_scope,
                    "relationships": list(d.relationships), "analytical_uses": list(d.analytical_uses), "notes": d.notes, "files": files.get(d.dataset_id, [])})
    return out


def quality():
    return read_json(S.outputs_dir / "reports" / "data_quality_report.json")


def overview():
    ov = read_json(STATS / "overview.json")
    q = quality()
    checks = q["checks"]
    health = {"checks": len(checks), "pass": sum(c["status"] == "pass" for c in checks), "warn": sum(c["status"] == "warn" for c in checks),
              "fail": sum(c["status"] == "fail" for c in checks)}
    cross = read_json(STATS / "cross_format" / "comparison.json")
    return {"datasets": ov, "health": health, "overlap": q["overlap"], "chase_labels": q["chase_labels"], "cross_format_summary": cross["summary"]}


def mappings():
    q = quality()
    return {"venue_mapping": q["venue_mapping"], "player_mapping": q["player_mapping"], "venue_attribute_validation": q["venue_attribute_validation"],
            "men_only_rows_written": q["men_only_rows_written"]}


def methodology():
    rules = json.loads((S.transactions_dir / "bin_rules.json").read_text())
    return {"binning_rules": rules, "limitations": LIMITATIONS, "evaluation": EVALUATION}


EVALUATION = ["Chronological, match-grouped train/validation/test splits; no match appears on both sides.",
              "Baselines (prior probability, train mean, heuristics) reported beside every model.",
              "Classification: accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Brier, log loss, calibration, confusion matrix.",
              "Regression: MAE, MSE, RMSE, R2 with residual and score-range analysis.",
              "Clustering: silhouette, Davies-Bouldin, Calinski-Harabasz, size, noise, bootstrap stability (ARI).",
              "Fixed seed 42; parameters stored with every experiment."]
LIMITATIONS = ["ODI file contained 365 women's matches; detected by a name-based heuristic and excluded (raw file unchanged).",
               "ODI chase labels are derived from innings totals and cannot represent D/L or no-result matches.",
               "ODI World Cup CSV holds 241 of 265 matches; legal-ball counts are unavailable, so only over-end chase states are used.",
               "Venue master has placeholder coordinates for most venues; only validated attributes are used.",
               "SHAP, XGBoost, and LightGBM were not available in the build environment; PySpark 3.5.3 is integrated for FP-Growth and Spark ML classification.",
               "Small samples (T20 World Cup 289 chases, ODI World Cup 219) give wide uncertainty."]
