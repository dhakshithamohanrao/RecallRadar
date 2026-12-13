"""Tests write their log lines to .cache/test_logs, not to the project's own log."""
import os

os.environ.setdefault("RECALLRADAR_OVERRIDES", "paths.logs=.cache/test_logs")
