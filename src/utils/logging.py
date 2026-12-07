import logging as _logging
from config.settings import get_settings

_configured = False


def get_logger(name):
    global _configured
    settings = get_settings()
    if not _configured:
        settings.logs_dir.mkdir(parents=True, exist_ok=True)
        _logging.basicConfig(
            level=settings.log_level,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
            handlers=[
                _logging.StreamHandler(),
                _logging.FileHandler(settings.logs_dir / "pipeline.log", encoding="utf-8"),
            ],
        )
        _configured = True
    return _logging.getLogger(name)
