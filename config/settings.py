from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RANDOM_SEED = 42


def _read_env_file(path):
    values = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


@dataclass(frozen=True)
class Settings:
    project_root: Path
    datasets_dir: Path
    processed_dir: Path
    integrated_dir: Path
    features_dir: Path
    transactions_dir: Path
    outputs_dir: Path
    metadata_dir: Path
    models_dir: Path
    logs_dir: Path
    experiments_dir: Path
    raw_manifest_path: Path
    log_level: str
    large_file_mb: int
    random_seed: int


@lru_cache(maxsize=1)
def get_settings():
    env = {**_read_env_file(PROJECT_ROOT / ".env"), **os.environ}
    root = PROJECT_ROOT
    data = root / "data"
    outputs = root / "outputs"
    return Settings(
        project_root=root,
        datasets_dir=root / env.get("DATASETS_ROOT", "datasets"),
        processed_dir=data / "processed",
        integrated_dir=data / "integrated",
        features_dir=data / "features",
        transactions_dir=data / "transactions",
        outputs_dir=outputs,
        metadata_dir=outputs / "metadata",
        models_dir=root / "models",
        logs_dir=outputs / "logs",
        experiments_dir=root / "experiments",
        raw_manifest_path=data / "raw_manifest.json",
        log_level=env.get("LOG_LEVEL", "INFO").upper(),
        large_file_mb=int(env.get("LARGE_FILE_MB", "50")),
        random_seed=RANDOM_SEED,
    )
