"""Make a new API key. Give the key to the caller; put only the hash into RECALLRADAR_API_KEYS on the server.

    python tools/make_api_key.py
"""
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.security import key_hash

key = "rr_" + secrets.token_urlsafe(32)
print(f"Key for the caller (shown once, not saved):  {key}")
print(f"Hash for RECALLRADAR_API_KEYS on the server: {key_hash(key)}")
