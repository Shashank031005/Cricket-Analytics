from dataclasses import replace

from config.dataset_registry import REGISTRY, get_dataset, iter_file_specs
from src.ingestion import loaders


def load(dataset_id, file_key, *, men_only=False, **kw):
    dataset = get_dataset(dataset_id)
    spec = dataset.file(file_key)
    usecols = kw.get("usecols")
    if men_only and usecols and spec.row_filter and spec.row_filter.column not in usecols:
        kw["usecols"] = tuple(usecols) + (spec.row_filter.column,)
    result = loaders.load_file(dataset, spec, **kw)
    if men_only and result.status == "loaded" and spec.row_filter is not None:
        filtered = loaders.apply_row_filter(result.df, spec)
        result = replace(result, df=filtered, rows=len(filtered))
    return result


def load_all(*, men_only=False, nrows=None, use_cache=False):
    results = []
    for dataset, spec in iter_file_specs():
        results.append(load(dataset.dataset_id, spec.key, men_only=men_only, nrows=nrows,
                            use_cache=use_cache))
    return results


def schema_of(dataset_id, file_key):
    spec = get_dataset(dataset_id).file(file_key)
    return {"expected": spec.expected_columns, "required": spec.required_columns,
            "optional": spec.optional_columns}


def registered_ids():
    return sorted(REGISTRY)
