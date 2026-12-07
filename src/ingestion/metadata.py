import json

import pandas as pd

from config.dataset_registry import REGISTRY
from config.settings import get_settings
from src.ingestion import loaders


def _date_coverage(series):
    parsed = pd.to_datetime(series, errors="coerce")
    valid = parsed.dropna()
    return {"date_min": valid.min().date().isoformat() if len(valid) else None,
            "date_max": valid.max().date().isoformat() if len(valid) else None,
            "date_unparseable": int(parsed.isna().sum() - series.isna().sum())}


def file_metadata(dataset, spec):
    result = loaders.load_file(dataset, spec, use_cache=False)
    path = dataset.folder / spec.filename
    meta = {
        "dataset_id": dataset.dataset_id, "dataset_name": dataset.name, "file_key": spec.key,
        "source_file": path.relative_to(get_settings().project_root).as_posix(),
        "file_bytes": path.stat().st_size if path.is_file() else None,
        "granularity": spec.granularity, "loaded_status": result.status, "error": result.error,
        "load_seconds": result.seconds, "encoding": result.encoding,
        "rows": result.rows, "columns": result.columns,
        "schema_ok": result.schema.ok,
        "missing_required": list(result.schema.missing_required),
        "missing_optional": list(result.schema.missing_optional),
        "unexpected_columns": list(result.schema.unexpected),
        "schema": {}, "date_column": spec.date_column,
    }
    if result.status != "loaded":
        return meta
    df = result.df
    meta["schema"] = {c: str(t) for c, t in df.dtypes.items()}
    view = loaders.apply_row_filter(df, spec)
    if spec.row_filter is not None:
        meta["row_filter"] = spec.row_filter.label
        meta["rows_raw"] = len(df)
        meta["rows_after_filter"] = len(view)
        meta["rows_removed_by_filter"] = len(df) - len(view)
    if spec.date_column:
        meta["date_coverage_filtered_view"] = _date_coverage(view[spec.date_column])
    del result, df, view
    return meta


def build_metadata():
    files = []
    for dataset in REGISTRY.values():
        for spec in dataset.files:
            files.append(file_metadata(dataset, spec))
    datasets = [{
        "dataset_id": d.dataset_id, "name": d.name, "format": d.file_format, "category": d.category,
        "cricket_format": d.cricket_format, "competition": d.competition, "granularity": d.granularity,
        "has_ball_by_ball": d.has_ball_by_ball, "date_coverage_registry": d.date_coverage,
        "files_registered": len(d.files),
        "files_loaded": sum(1 for f in files if f["dataset_id"] == d.dataset_id and f["loaded_status"] == "loaded"),
    } for d in REGISTRY.values()]
    return {"datasets": datasets, "files": files}


def write_metadata(payload):
    out = get_settings().metadata_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_metadata.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    summary = pd.DataFrame([{k: v for k, v in f.items() if k not in ("schema", "date_coverage_filtered_view")}
                            for f in payload["files"]])
    summary.to_csv(out / "file_inventory.csv", index=False)
    return out
