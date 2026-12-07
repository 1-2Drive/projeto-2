#!/usr/bin/env python3
"""
Exports Waymo scenarios for the 3D web UI (README_UI_3D.md, sections 3 and 4).

For every exported scenario it writes a folder with the replay (tracks, map, traffic
lights) and the Predict-to-Plan overlay of each planning scene (reference path, the four
obstacle predictions, the ML uncertainty cone, the plan of each of the 5 A* modes and its
evaluation), plus one index.csv for all of them.

The models are trained exactly as in scripts/run_predict_to_plan.py (same samples, same
scenario split, same tuning), and the planning scenes of a scenario are taken from the
same samples table, so a test scenario shows the plans counted in the benchmark table.

The output is derived from the Waymo Open Dataset and must not be redistributed: the
default output folder, web/public/data/, is ignored by git.

Usage:
    python scripts/export_web_scenarios.py                    # 20 test scenarios
    python scripts/export_web_scenarios.py --max-scenarios 5
    python scripts/export_web_scenarios.py --split all --out web/public/data
    python scripts/export_web_scenarios.py --ids b4c14da3c46d04e8 f0359ef2549c6b75
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))  # the Waymo protos import themselves as `waymo_open_dataset`

from src.data.tfrecord_reader import discover_tfrecords, iter_scenarios  # noqa: E402
from src.features.pandas_feature_pipeline import PandasFeaturePipeline  # noqa: E402
from src.models.benchmark_models import train_benchmark_models  # noqa: E402
from src.models.trajectory_predictor import interval_coverage  # noqa: E402
from src.planning.benchmark_planning import (  # noqa: E402
    UI_PLAN_MODES,
    make_planners,
    prepare_scene,
    run_modes,
    select_critical_scenes,
)
from src.preprocessing.sequence_extractor import SequenceExtractor  # noqa: E402
from src.visualization.web_export import (  # noqa: E402
    PlannedScene,
    map_frame,
    planning_frames,
    scenario_origin,
    tracks_frame,
    traffic_lights_frame,
)

SAMPLES_CSV = ROOT / "data" / "processed" / "predict_to_plan_samples.csv"
INDEX_COLUMNS = [
    "scenario_id", "num_tracks", "num_steps", "num_scenes", "in_train", "origin_x", "origin_y", "origin_z",
] + [f"collisions_{m.mode_id}" for m in UI_PLAN_MODES]


def extract_samples(scenario) -> pd.DataFrame:
    """Obstacle samples of one scenario, as scripts/run_predict_to_plan.py extracts them."""
    extractor = SequenceExtractor(
        history_steps=10, future_steps=30, max_distance_to_ego=50.0, min_agent_speed=1.0, step_stride=10
    )
    df = extractor.samples_to_dataframe(extractor.extract_from_scenario(scenario))
    if df.empty:
        return df
    df = PandasFeaturePipeline.clean_and_filter_outliers(df)
    df = PandasFeaturePipeline.add_vectorized_kinematic_features(df)
    return PandasFeaturePipeline.assign_maneuver_labels(df)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["test", "train", "all"], default="test",
                        help="which scenarios of the benchmark split to export (default: test)")
    parser.add_argument("--max-scenarios", type=int, default=20, help="stop after this many scenarios (default: 20)")
    parser.add_argument("--out", default=str(ROOT / "web" / "public" / "data"), help="output folder")
    parser.add_argument("--include-empty", action="store_true",
                        help="also export scenarios without any planning scene (replay only)")
    parser.add_argument("--ids", nargs="+", metavar="SCENARIO_ID",
                        help="export only these scenarios, whatever their split")
    args = parser.parse_args()
    wanted = set(args.ids) if args.ids else None

    t0 = time.perf_counter()
    print(f"[1/3] Training the models on {SAMPLES_CSV.relative_to(ROOT)}...")
    df_samples = pd.read_csv(SAMPLES_CSV, dtype={"scenario_id": str})
    models = train_benchmark_models(df_samples)
    ml_model, quantile_model, train_ids, df_test = models.ml, models.quantile, models.train_ids, models.df_test
    samples_by_scenario = dict(tuple(df_samples.groupby("scenario_id")))

    out = Path(args.out)
    scenarios_dir = out / "scenarios"
    scenarios_dir.mkdir(parents=True, exist_ok=True)
    planners = make_planners()
    shards = [s for s in discover_tfrecords() if not s.name.startswith("testing")]

    print(f"\n[2/3] Exporting up to {args.max_scenarios} '{args.split}' scenarios from {len(shards)} shard(s) to {out}...")
    index_rows = []
    for scenario in iter_scenarios(shards):
        sid = scenario.scenario_id
        in_train = sid in train_ids
        if wanted is not None:
            if sid not in wanted:
                continue
        elif (args.split == "test" and in_train) or (args.split == "train" and not in_train):
            continue
        # Same samples as the benchmark; scenarios missing from the table are extracted here.
        samples = samples_by_scenario.get(sid)
        if samples is None:
            samples = extract_samples(scenario)
        scenes = select_critical_scenes(samples) if not samples.empty else []
        if not scenes and not args.include_empty:
            continue

        origin = scenario_origin(scenario)
        planned = []
        for scene_df in scenes:
            inputs = prepare_scene(scene_df, ml_model)
            planned.append(PlannedScene(
                scene_step=int(scene_df["current_time_step"].iloc[0]),
                track_ids=[int(t) for t in scene_df["track_id"]],
                inputs=inputs,
                results=run_modes(planners, inputs, UI_PLAN_MODES),
                intervals=quantile_model.predict_intervals(scene_df),
            ))

        frames = {
            "tracks": tracks_frame(scenario, origin),
            "map": map_frame(scenario, origin),
            "traffic_lights": traffic_lights_frame(scenario, origin),
            **planning_frames(planned, origin),
        }
        folder = scenarios_dir / sid
        folder.mkdir(exist_ok=True)
        for name, df in frames.items():
            df.to_csv(folder / f"{name}.csv", index=False)

        summary = frames["plan_summary"]
        row = {
            "scenario_id": sid,
            "num_tracks": len(scenario.tracks),
            "num_steps": len(scenario.timestamps_seconds),
            "num_scenes": len(planned),
            "in_train": int(in_train),
            "origin_x": round(origin.x, 2),
            "origin_y": round(origin.y, 2),
            "origin_z": round(origin.z, 2),
        }
        for mode in UI_PLAN_MODES:
            row[f"collisions_{mode.mode_id}"] = int(summary.loc[summary["mode"] == mode.mode_id, "obb_collision"].sum())
        index_rows.append(row)
        collisions = " ".join(f"{m.mode_id}={row[f'collisions_{m.mode_id}']}" for m in UI_PLAN_MODES)
        print(f"  {len(index_rows):3d}. {sid}: {row['num_tracks']} tracks, {len(planned)} scenes, OBB collisions {collisions}")
        if len(index_rows) >= args.max_scenarios or (wanted is not None and len(index_rows) == len(wanted)):
            break

    if wanted is not None:
        missing = wanted - {row["scenario_id"] for row in index_rows}
        if missing:
            print(f"  Not found in the shards (or without planning scenes): {sorted(missing)}")
    pd.DataFrame(index_rows, columns=INDEX_COLUMNS).to_csv(out / "index.csv", index=False)
    print(f"✓ Wrote {out / 'index.csv'} and {len(index_rows)} scenario folders")

    print("\n[3/3] Coverage of the 80% interval of the ML model on the test set (target: about 0.8 per axis):")
    coverage = interval_coverage(quantile_model, df_test)
    print(coverage.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nDone in {time.perf_counter() - t0:.0f} s.")


if __name__ == "__main__":
    main()
