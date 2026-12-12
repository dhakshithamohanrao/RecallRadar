"""One logging format for the console and logs/recallradar.log. Never log secrets."""
import logging

from recallradar.utils.config import load_config
from recallradar.utils.paths import resolve

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    log_dir = resolve(load_config()["paths"]["logs"])
    log_dir.mkdir(exist_ok=True)
    for handler in (logging.StreamHandler(),
                    logging.FileHandler(log_dir / "recallradar.log", encoding="utf-8")):
        handler.setFormatter(logging.Formatter(_FORMAT, "%Y-%m-%d %H:%M:%S"))
        logger.addHandler(handler)
    logger.propagate = False
    return logger
