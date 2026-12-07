"""Explicit API control for the full analysis pipeline.

The server does not launch expensive analysis during import/startup. A client
must explicitly request a run; status is queried separately.
"""
import subprocess
import sys
from pathlib import Path
from threading import Lock
from time import time

from config.settings import get_settings

S = get_settings()
ROOT = S.project_root
_LOCK = Lock()
_PROCESS = None
_LOG_HANDLE = None
_STARTED_AT = None
_LOG_PATH = None


def status():
    global _LOG_HANDLE
    with _LOCK:
        running = _PROCESS is not None and _PROCESS.poll() is None
        code = None if _PROCESS is None or running else _PROCESS.returncode
        if _LOG_HANDLE is not None and not running:
            _LOG_HANDLE.close()
            _LOG_HANDLE = None
        return {"running": running, "started_at": _STARTED_AT, "return_code": code,
                "log_path": str(_LOG_PATH) if _LOG_PATH else None}


def start(extended=False, python_fim=False):
    global _PROCESS, _LOG_HANDLE, _STARTED_AT, _LOG_PATH
    with _LOCK:
        if _PROCESS is not None and _PROCESS.poll() is None:
            return {"accepted": False, "reason": "Pipeline is already running.", "status": status_unlocked()}
        if _LOG_HANDLE is not None:
            _LOG_HANDLE.close()
        S.logs_dir.mkdir(parents=True, exist_ok=True)
        _LOG_PATH = S.logs_dir / "pipeline_api.log"
        _LOG_HANDLE = _LOG_PATH.open("w", encoding="utf-8")
        cmd = [sys.executable, "scripts/run_pipeline.py"]
        if extended:
            cmd.append("--extended")
        if python_fim:
            cmd.append("--python-fim")
        _STARTED_AT = time()
        _PROCESS = subprocess.Popen(cmd, cwd=ROOT, stdout=_LOG_HANDLE, stderr=subprocess.STDOUT, text=True)
        return {"accepted": True, "pid": _PROCESS.pid, "started_at": _STARTED_AT, "log_path": str(_LOG_PATH)}


def status_unlocked():
    running = _PROCESS is not None and _PROCESS.poll() is None
    return {"running": running, "started_at": _STARTED_AT,
            "return_code": None if _PROCESS is None or running else _PROCESS.returncode,
            "log_path": str(_LOG_PATH) if _LOG_PATH else None}
