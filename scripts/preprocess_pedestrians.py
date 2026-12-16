#!/usr/bin/env python3
"""Builds data/processed/pedestrian_samples.csv from the original TFRecords (read only).

A new file: the vehicle tables are not touched. Same shards and scenario limit as the vehicle
extraction, so the scenario ids can be compared.

Usage:
    python scripts/preprocess_pedestrians.py [--max-scenarios 500]
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data.tfrecord_reader import iter_scenarios, select_shards
from src.preprocessing.pedestrian_extractor import PedestrianExtractor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-scenarios", type=int, default=500)
    ap.add_argument("--agent", choices=["pedestrian", "cyclist"], default="pedestrian")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    try:
        shards = select_shards(["training*"])
    except FileNotFoundError as exc:
        sys.exit(str(exc))
    out = args.out or str(ROOT / f"data/processed/{args.agent}_samples.csv")
    extractor = PedestrianExtractor(object_type=3 if args.agent == "cyclist" else 2)
    rows, n, t0 = [], 0, time.time()
    for scenario in iter_scenarios(shards, max_scenarios=args.max_scenarios):
        rows.extend(extractor.extract_from_scenario(scenario))
        n += 1
        if n % 50 == 0:
            print(f"{n} cenários | {len(rows)} amostras | {time.time() - t0:.0f}s")
    df = extractor.to_dataframe(rows)
    df.to_csv(out, index=False)
    print(f"{len(df)} amostras de {df.scenario_id.nunique()} cenários -> {out}")
    print(f"cross_3s: {df.cross_3s.mean() * 100:.1f}% positivos; em passadeira agora: {df.in_crosswalk.mean() * 100:.1f}%")


if __name__ == "__main__":
    main()
