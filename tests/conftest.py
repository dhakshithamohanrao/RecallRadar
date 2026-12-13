"""Tests write their log lines to .cache/test_logs and their feedback clicks to a throwaway file, never to the real ones."""
import os
import tempfile

os.environ.setdefault("RECALLRADAR_OVERRIDES", "paths.logs=.cache/test_logs")
os.environ["RECALLRADAR_FEEDBACK_DB"] = os.path.join(tempfile.mkdtemp(prefix="recallradar-"), "feedback.db")
