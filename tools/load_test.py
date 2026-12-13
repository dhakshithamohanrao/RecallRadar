"""A small load test of a running API: many requests from several threads, then the speed and the error count.

    python -m uvicorn api.main:app --port 8000          (in another terminal)
    python tools/load_test.py --requests 2000 --threads 16
"""
import argparse
import random
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

PATHS = ["/alerts", "/alerts?make=ford&limit=50", "/alerts?status=open&only_new=true", "/alerts?offset=200&limit=100"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--requests", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--key", default=None, help="an API key, if the server asks for one")
    a = ap.parse_args()
    headers = {"X-API-Key": a.key} if a.key else {}
    with httpx.Client(base_url=a.url, headers=headers, timeout=30) as client:
        ids = [x["alert_id"] for x in client.get("/alerts", params={"limit": 200}).json()["items"]]
        paths = PATHS + [f"/alerts/{i}" for i in ids[:50]]

        def one(_):
            start = time.perf_counter()
            r = client.get(random.choice(paths))  # nosec B311
            return r.status_code, time.perf_counter() - start

        start = time.perf_counter()
        with ThreadPoolExecutor(a.threads) as pool:
            got = list(pool.map(one, range(a.requests)))
        took = time.perf_counter() - start
    ms = sorted(1000 * t for _, t in got)
    codes = {}
    for c, _ in got:
        codes[c] = codes.get(c, 0) + 1
    print(f"{a.requests} requests, {a.threads} threads, {took:.1f} s: {a.requests / took:.0f} per second")
    print(f"time per request: median {ms[len(ms) // 2]:.0f} ms, 95% under {ms[int(.95 * len(ms))]:.0f} ms, slowest {ms[-1]:.0f} ms")
    print(f"answers: {codes}")


if __name__ == "__main__":
    main()
