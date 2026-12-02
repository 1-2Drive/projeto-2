"""Rebuild the 5 s targets of existing partitions from observed Waymo states."""

import argparse
import json
import sys
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.data.tfrecord_reader import discover_tfrecords, iter_scenarios

FILES = ("train.csv", "val.csv", "test.csv", "predict_to_plan_samples.csv")
KEYS = ["scenario_id", "track_id", "current_time_step"]
TARGETS = ["future_dx_5s", "future_dy_5s", "future_agent_dx_5s", "future_agent_dy_5s"]


def observed_targets(scenario, requests):
    """Return labels, with NaN when the matched agent has no observation at 5 s."""
    timestamps = np.asarray(scenario.timestamps_seconds, dtype=float)
    if len(timestamps) < 2 or not (np.diff(timestamps) > 0).all():
        raise ValueError(f"{scenario.scenario_id}: invalid timestamps")
    tolerance = float(np.median(np.diff(timestamps)) / 2)
    tracks = {track.id: track.states for track in scenario.tracks}
    for (track_id, step), position in requests.items():
        states = tracks.get(track_id)
        if states is None or not 0 <= step < min(len(states), len(timestamps)) or not states[step].valid:
            raise ValueError(f"{scenario.scenario_id}: missing current state for track {track_id}, step {step}")
        state = states[step]
        if not np.allclose(position, (state.center_x, state.center_y), rtol=0, atol=1e-4):
            raise ValueError(f"{scenario.scenario_id}: position mismatch for track {track_id}, step {step}")
        time = timestamps[step] + 5.0
        right = int(np.searchsorted(timestamps, time))
        candidates = [i for i in (right - 1, right) if step < i < len(timestamps)]
        if not candidates or time > timestamps[-1] + 1e-9:
            yield (track_id, step), (np.nan,) * len(TARGETS)
            continue
        target = min(candidates, key=lambda i: abs(timestamps[i] - time))
        if abs(timestamps[target] - time) > tolerance or target >= len(states) or not states[target].valid:
            yield (track_id, step), (np.nan,) * len(TARGETS)
            continue
        dx = states[target].center_x - state.center_x
        dy = states[target].center_y - state.center_y
        cos_h, sin_h = np.cos(state.heading), np.sin(state.heading)
        yield (track_id, step), (dx, dy, cos_h * dx + sin_h * dy, -sin_h * dx + cos_h * dy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", nargs="+", required=True, help="names or glob patterns of the source shards")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.resolve() == args.input_dir.resolve():
        parser.error("--out-dir must differ from --input-dir")
    if any((args.out_dir / name).exists() for name in (*FILES, "manifesto_5s.json")):
        parser.error("the output directory already contains refreshed files")
    try:
        shards = [path for path in discover_tfrecords(args.data_dir)
                  if any(fnmatch(path.name, pattern) for pattern in args.files)]
    except FileNotFoundError as exc:
        parser.error(str(exc))
    if not shards:
        parser.error("no TFRecords match --files")

    tables = {name: pd.read_csv(args.input_dir / name, dtype={"scenario_id": "string"}) for name in FILES}
    samples = tables["predict_to_plan_samples.csv"].set_index(KEYS, verify_integrity=True)
    missing_keys = {name: len(pd.MultiIndex.from_frame(frame[KEYS]).difference(samples.index))
                    for name, frame in tables.items()}
    if any(missing_keys.values()):
        parser.error(f"partition rows missing from the consolidated CSV: {missing_keys}")

    requests = {
        scenario_id: dict(zip(group.index.droplevel(0), group[["agent_x", "agent_y"]].to_numpy()))
        for scenario_id, group in samples.groupby(level=0)
    }
    if not requests:
        parser.error("the consolidated CSV has no samples")

    updates = {}
    for scenario in iter_scenarios(shards):
        requested = requests.pop(scenario.scenario_id, None)
        if requested is not None:
            updates.update({(scenario.scenario_id, *key): values
                            for key, values in observed_targets(scenario, requested)})
        if not requests:
            break
    if requests:
        parser.error(f"{len(requests)} scenario IDs are missing in the selected shards, e.g. {sorted(requests)[:3]}")

    labels = pd.DataFrame.from_dict(updates, orient="index", columns=TARGETS)
    labels.index = pd.MultiIndex.from_tuples(labels.index, names=KEYS)
    manifest = {"shards": [path.name for path in shards], "partitions": {}}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame[TARGETS] = labels.reindex(pd.MultiIndex.from_frame(frame[KEYS])).to_numpy()
        frame.to_csv(args.out_dir / name, index=False)
        manifest["partitions"][name] = {
            "rows": len(frame),
            "observed_5s": int(frame["future_dx_5s"].notna().sum()),
        }
    (args.out_dir / "manifesto_5s.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Refreshed targets: {args.out_dir}")


if __name__ == "__main__":
    main()
