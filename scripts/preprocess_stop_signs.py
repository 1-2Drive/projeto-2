#!/usr/bin/env python3
"""Builds data/processed/stop_sign_samples.csv from the original TFRecords (read only).

Usage:
    python scripts/preprocess_stop_signs.py [--max-scenarios 1000]
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data.tfrecord_reader import iter_scenarios, select_shards
from src.preprocessing.stop_sign_extractor import StopSignExtractor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-scenarios", type=int, default=1000)
    ap.add_argument("--out", default=str(ROOT / "data/processed/stop_sign_samples.csv"))
    args = ap.parse_args()
    try:
        shards = select_shards(["training*"])
    except FileNotFoundError as exc:
        sys.exit(str(exc))
    ex, rows, t0 = StopSignExtractor(), [], time.time()
    for n, scenario in enumerate(iter_scenarios(shards, max_scenarios=args.max_scenarios), 1):
        rows.extend(ex.extract_from_scenario(scenario))
        if n % 100 == 0:
            print(f"{n} cenários | {len(rows)} amostras | {time.time() - t0:.0f}s")
    df = ex.to_dataframe(rows)
    df.to_csv(args.out, index=False)
    print(f"{len(df)} amostras de {df.scenario_id.nunique()} cenários -> {args.out}; para em 5 s: {df.stops_5s.mean() * 100:.1f}%")


if __name__ == "__main__":
    main()
