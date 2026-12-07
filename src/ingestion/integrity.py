import hashlib
import json
from datetime import datetime, timezone

from config.dataset_registry import iter_file_specs
from config.settings import get_settings


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compute_manifest():
    root = get_settings().project_root
    files = {}
    for dataset, spec in iter_file_specs():
        path = dataset.folder / spec.filename
        files[path.relative_to(root).as_posix()] = {
            "bytes": path.stat().st_size, "sha256": _sha256(path)}
    return files


def write_manifest():
    settings = get_settings()
    payload = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "files": compute_manifest()}
    settings.raw_manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def verify_manifest():
    settings = get_settings()
    saved = json.loads(settings.raw_manifest_path.read_text(encoding="utf-8"))["files"]
    current = compute_manifest()
    changed = [k for k in saved if k in current and saved[k] != current[k]]
    missing = [k for k in saved if k not in current]
    return {"checked": len(saved), "changed": changed, "missing": missing,
            "intact": not changed and not missing}
