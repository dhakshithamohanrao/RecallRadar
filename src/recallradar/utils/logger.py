"""One logging setup for every stage.

Each message goes to the console and logs/recallradar.log in plain text, and to logs/recallradar.jsonl as one JSON object
per line (time, level, stage, run, message and any extra fields), which is what the refresh report and any monitoring
tool read. All stages of one run share the run id in RECALLRADAR_RUN_ID. Anything that looks like a key or token is
replaced by [hidden] before it is written anywhere.
"""
import json
import logging
import os
import re
import uuid
from datetime import UTC, datetime

from recallradar.utils.config import load_config
from recallradar.utils.paths import resolve

RUN_ID = "RECALLRADAR_RUN_ID"
_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_SECRET = re.compile(r"\b(?:sk-[\w-]{16,}|gh[pousr]_\w{20,}|github_pat_\w{20,}|hf_\w{20,}|xox[abp]-[\w-]{10,}|AKIA[0-9A-Z]{16})\b"
                     r"|(?i:(?:api[_-]?key|token|password|secret)\s*[=:]\s*)\S+")
_PLAIN = set(vars(logging.makeLogRecord({}))) | {"asctime", "message"}


def hide_secrets(text: str) -> str:
    return _SECRET.sub("[hidden]", text)


def run_id() -> str:
    """The id shared by all stages of one run (set by the flow), or a new one for a single script."""
    return os.environ.setdefault(RUN_ID, datetime.now(UTC).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6])


class _Hide(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg, record.args = hide_secrets(record.getMessage()), None
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {"time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="seconds"), "level": record.levelname,
               "stage": record.name, "run": run_id(), "message": record.getMessage()}
        out.update({k: v for k, v in vars(record).items() if k not in _PLAIN and k not in out})
        if record.exc_info:
            out["error"] = hide_secrets(self.formatException(record.exc_info))
        return json.dumps(out, default=str, ensure_ascii=False)


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    log_dir = resolve(load_config()["paths"]["logs"])
    log_dir.mkdir(parents=True, exist_ok=True)
    plain = logging.Formatter(_FORMAT, "%Y-%m-%d %H:%M:%S")
    for handler, fmt in ((logging.StreamHandler(), plain), (logging.FileHandler(log_dir / "recallradar.log", encoding="utf-8"), plain),
                         (logging.FileHandler(log_dir / "recallradar.jsonl", encoding="utf-8"), JsonFormatter())):
        handler.setFormatter(fmt)
        handler.addFilter(_Hide())
        logger.addHandler(handler)
    logger.propagate = False
    return logger
