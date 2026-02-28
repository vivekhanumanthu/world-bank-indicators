#!/usr/bin/env python3
import argparse
import csv
import json
import os
import ssl
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

BASE = "https://api.worldbank.org/v2/en"


def get_json(url: str, retries: int = 5, sleep_sec: float = 1.0):
    ssl_ctx = ssl.create_default_context()
    if os.getenv("WDI_SSL_NO_VERIFY", "1") == "1":
        ssl_ctx = ssl._create_unverified_context()

    attempt = 0
    while True:
        try:
            with urlopen(url, timeout=60, context=ssl_ctx) as resp:
                return json.loads(resp.read().decode("utf-8-sig"))
        except (HTTPError, URLError, TimeoutError) as e:
            attempt += 1
            if attempt > retries:
                raise RuntimeError(f"Failed after {retries} retries: {url}") from e
            time.sleep(sleep_sec * attempt)


def fetch_indicators(source_id: int = 2) -> List[Dict]:
    indicators = []
    page = 1
    per_page = 200
    while True:
        qs = urlencode({"format": "json", "source": source_id, "per_page": per_page, "page": page})
        url = f"{BASE}/indicator?{qs}"
        data = get_json(url)
        meta, rows = data[0], data[1]
        indicators.extend(rows)
        if page >= int(meta["pages"]):
            break
        page += 1
    return indicators


def fetch_indicator_rows(indicator_id: str) -> List[Dict]:
    qs = urlencode({"format": "json", "per_page": 20000, "page": 1})
    url = f"{BASE}/country/all/indicator/{indicator_id}?{qs}"
    data = get_json(url)
    if not isinstance(data, list) or len(data) < 2:
        return []
    return data[1] or []


def main():
    parser = argparse.ArgumentParser(description="Download WDI source data (big CSV) directly from World Bank API")
    parser.add_argument("--output", default="data/raw/wdi.csv")
    parser.add_argument("--source-id", type=int, default=2)
    parser.add_argument("--max-indicators", type=int, default=0, help="0 means all indicators")
    parser.add_argument("--sleep-ms", type=int, default=80)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    indicators = fetch_indicators(args.source_id)
    if args.max_indicators > 0:
        indicators = indicators[: args.max_indicators]

    total_ind = len(indicators)
    print(f"Indicators to download: {total_ind}")

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "country_name",
            "country_code",
            "indicator_name",
            "indicator_code",
            "year",
            "value",
        ])

        def fetch_one(ind: Dict):
            ind_id = ind.get("id")
            ind_name = ind.get("name", "")
            if not ind_id:
                return "", "", []
            rows = fetch_indicator_rows(ind_id)
            return ind_id, ind_name, rows

        written = 0
        completed = 0
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futures = [ex.submit(fetch_one, ind) for ind in indicators]
            for fut in as_completed(futures):
                completed += 1
                try:
                    ind_id, ind_name, rows = fut.result()
                except Exception as e:
                    print(f"[WARN] fetch failed: {e}", file=sys.stderr)
                    continue

                for r in rows:
                    writer.writerow([
                        (r.get("country") or {}).get("value"),
                        r.get("countryiso3code"),
                        (r.get("indicator") or {}).get("value") or ind_name,
                        (r.get("indicator") or {}).get("id") or ind_id,
                        r.get("date"),
                        r.get("value"),
                    ])
                    written += 1

                if completed % 25 == 0 or completed == total_ind:
                    print(f"Progress: {completed}/{total_ind} indicators, rows written: {written}")

                if args.sleep_ms > 0:
                    time.sleep(args.sleep_ms / 1000.0)

    print(f"Completed. Output: {args.output}")


if __name__ == "__main__":
    main()
