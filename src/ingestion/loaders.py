from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter
from typing import Optional

import pandas as pd

from config.settings import get_settings
from src.utils.logging import get_logger

log = get_logger(__name__)
ENCODINGS = ("utf-8", "utf-8-sig", "latin-1")
_CACHE = {}


class LoaderError(Exception):
    pass


@dataclass
class SchemaReport:
    ok: bool
    missing_required: tuple = ()
    missing_optional: tuple = ()
    unexpected: tuple = ()


@dataclass
class LoadResult:
    dataset_id: str
    file_key: str
    path: Path
    status: str
    df: Optional[pd.DataFrame] = None
    rows: int = 0
    columns: int = 0
    schema: SchemaReport = field(default_factory=lambda: SchemaReport(ok=False))
    encoding: str = ""
    seconds: float = 0.0
    error: str = ""


def check_schema(file_spec, columns):
    cols = set(columns)
    missing_req = tuple(c for c in file_spec.required_columns if c not in cols)
    missing_opt = tuple(c for c in file_spec.optional_columns if c not in cols)
    unexpected = tuple(c for c in columns if c not in set(file_spec.expected_columns))
    return SchemaReport(not missing_req, missing_req, missing_opt, unexpected)


def apply_row_filter(df, file_spec):
    rule = file_spec.row_filter
    if rule is None:
        return df
    if rule.column not in df.columns:
        raise LoaderError(f"{file_spec.key}: filter column '{rule.column}' missing")
    return df[df[rule.column].isin(rule.keep)].reset_index(drop=True)


def _read(path, file_spec, encoding, **kw):
    return pd.read_csv(path, encoding=encoding, dtype=file_spec.dtypes or None, low_memory=False, **kw)


def _read_with_fallback(path, file_spec, **kw):
    encodings = (file_spec.encoding,) + tuple(e for e in ENCODINGS if e != file_spec.encoding)
    last_error = None
    for enc in encodings:
        try:
            return _read(path, file_spec, enc, **kw), enc
        except UnicodeDecodeError as exc:
            last_error = exc
    raise LoaderError(f"cannot decode {path.name}: {last_error}")


def read_header(dataset, file_spec):
    path = dataset.folder / file_spec.filename
    if not path.is_file():
        raise LoaderError(f"file not found: {path}")
    frame, _ = _read_with_fallback(path, file_spec, nrows=0)
    return list(frame.columns)


def load_file(dataset, file_spec, *, usecols=None, nrows=None, use_cache=True, strict=False):
    settings = get_settings()
    path = dataset.folder / file_spec.filename
    result = LoadResult(dataset.dataset_id, file_spec.key, path, "failed")
    cache_key = (str(path), tuple(usecols) if usecols else None)
    start = perf_counter()
    try:
        if not path.is_file():
            raise LoaderError(f"file not found: {path}")
        if use_cache and nrows is None and cache_key in _CACHE:
            return replace(_CACHE[cache_key], seconds=0.0)
        header = read_header(dataset, file_spec)
        result.schema = check_schema(file_spec, header)
        if not result.schema.ok:
            raise LoaderError(f"missing required columns: {list(result.schema.missing_required)}")
        kw = {"usecols": list(usecols)} if usecols else {}
        if nrows is not None:
            kw["nrows"] = nrows
        df, encoding = _read_with_fallback(path, file_spec, **kw)
        result.df, result.encoding = df, encoding
        result.rows, result.columns = len(df), df.shape[1]
        result.status = "loaded"
        small = path.stat().st_size < settings.large_file_mb * 1024 * 1024
        if use_cache and nrows is None and small:
            _CACHE[cache_key] = result
    except Exception as exc:
        result.error = f"{type(exc).__name__}: {exc}"
        log.error("load failed %s.%s: %s", dataset.dataset_id, file_spec.key, result.error)
        if strict:
            raise
    result.seconds = round(perf_counter() - start, 3)
    return result


def iter_chunks(dataset, file_spec, chunksize=200_000, usecols=None):
    path = dataset.folder / file_spec.filename
    if not path.is_file():
        raise LoaderError(f"file not found: {path}")
    kw = {"usecols": list(usecols)} if usecols else {}
    reader = pd.read_csv(path, encoding=file_spec.encoding, dtype=file_spec.dtypes or None,
                         chunksize=chunksize, low_memory=False, **kw)
    yield from reader


def clear_cache():
    _CACHE.clear()
