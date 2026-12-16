#!/usr/bin/env python3
"""
Adds the traffic-signal features (signal_dist, signal_stop, signal_caution, signal_go) to existing
sample tables, from the Waymo shards, without re-extracting them: every row keeps its other columns
unchanged. Each row is looked up by (scenario_id, track_id, current_time_step), and its position is
checked against the recorded state. See SequenceExtractor.signal_features.

Usage:
    python scripts/add_signal_features.py                      # data/processed/predict_to_plan_samples.csv
    python scripts/add_signal_features.py --files train.csv val.csv test.csv
    python scripts/add_signal_features.py --dry-run            # only prints the statistics
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))  # the waymo_open_dataset package lives inside src/

from src.data.tfrecord_reader import iter_scenarios, select_shards
from src.preprocessing.sequence_extractor import SequenceExtractor

SIGNAL_COLS = ["signal_dist", "signal_stop", "signal_caution", "signal_go"]
KEYS = ["scenario_id", "track_id", "current_time_step"]


def signal_columns(df: pd.DataFrame, shards) -> pd.DataFrame:
    """The four signal columns for every row of df (same index), from the scenarios in the shards."""
    extractor = SequenceExtractor()
    out = pd.DataFrame(np.nan, index=df.index, columns=SIGNAL_COLS)
    wanted = set(df["scenario_id"].astype(str))
    rows_by_scenario = {sid: g for sid, g in df.groupby(df["scenario_id"].astype(str))}
    found = set()
    for scenario in iter_scenarios(shards):
        sid = scenario.scenario_id
        if sid not in wanted:
            continue
        found.add(sid)
        tracks = {tr.id: tr for tr in scenario.tracks}
        rows = rows_by_scenario[sid]
        for t, group in rows.groupby("current_time_step"):
            signals = extractor.signals_at(scenario, int(t))
            for i, row in group.iterrows():
                st = tracks[int(row["track_id"])].states[int(t)]
                if not st.valid or not np.isclose(st.center_x, row["agent_x"], atol=1e-3) or not np.isclose(st.center_y, row["agent_y"], atol=1e-3):
                    raise ValueError(f"{sid}: track {row['track_id']} at step {t} does not match the table")
                out.loc[i] = extractor.signal_features(signals, st.center_x, st.center_y, st.heading)
        if found == wanted:
            break
    missing = wanted - found
    if missing:
        raise ValueError(f"{len(missing)} scenarios are not in the shards (e.g. {min(missing)})")
    return out.astype({"signal_dist": float, "signal_stop": int, "signal_caution": int, "signal_go": int})


def describe(df: pd.DataFrame) -> str:
    has = df["signal_dist"] < SequenceExtractor.SIGNAL_NONE_DIST
    state = np.select([df["signal_stop"] == 1, df["signal_caution"] == 1, df["signal_go"] == 1], ["stop", "caution", "go"], "unknown")
    counts = pd.Series(state[has]).value_counts().to_dict()
    return f"{len(df)} rows, {int(has.sum())} with a signal ahead ({has.mean():.1%}): {counts}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--files", nargs="+", default=["predict_to_plan_samples.csv"], help="tables in data/processed")
    parser.add_argument("--dry-run", action="store_true", help="compute and print, without writing")
    args = parser.parse_args()
    shards = select_shards(["training*"])
    for name in args.files:
        path = ROOT / "data" / "processed" / name
        df = pd.read_csv(path, dtype={"scenario_id": str})
        cols = signal_columns(df, shards)
        print(f"{name}: {describe(cols)}")
        if args.dry_run:
            continue
        df = df.drop(columns=[c for c in SIGNAL_COLS if c in df.columns])
        # After the lead-vehicle columns when they exist, so the table reads in the extractor's order.
        at = list(df.columns).index("lead_closing_speed") + 1 if "lead_closing_speed" in df.columns else len(df.columns)
        for k, c in enumerate(SIGNAL_COLS):
            df.insert(at + k, c, cols[c])
        df.to_csv(path, index=False)
        print(f"  written: {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
