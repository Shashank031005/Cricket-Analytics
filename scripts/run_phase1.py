import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import get_settings
from src.ingestion import integrity
from src.ingestion.metadata import build_metadata, write_metadata
from src.utils.logging import get_logger

log = get_logger("phase1")


def main():
    settings = get_settings()
    if settings.raw_manifest_path.is_file():
        before = integrity.verify_manifest()
        log.info("raw integrity before load: %s", before)
    else:
        integrity.write_manifest()
        log.info("raw manifest created: %s", settings.raw_manifest_path)
    payload = build_metadata()
    out = write_metadata(payload)
    after = integrity.verify_manifest()
    log.info("raw integrity after load: %s", after)
    failed = [f for f in payload["files"] if f["loaded_status"] != "loaded" or not f["schema_ok"]]
    for f in payload["files"]:
        extra = f" -> {f['rows_after_filter']:,} after filter" if "rows_after_filter" in f else ""
        print(f"{f['loaded_status']:7s} {f['dataset_id']:7s} {f['file_key']:18s} "
              f"{f['rows']:>10,} rows {f['columns']:>3} cols {f['load_seconds']:>6.1f}s{extra}")
    print(f"\nfiles: {len(payload['files'])}  failed: {len(failed)}  raw intact: {after['intact']}")
    print(f"metadata written to {out}")
    return 1 if failed or not after["intact"] else 0


if __name__ == "__main__":
    sys.exit(main())
