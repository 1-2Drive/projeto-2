"""Derive train/val/test.csv from predict_to_plan_samples.csv, disjoint by scene.

The test split is the same one the benchmark and the planner use
(PandasFeaturePipeline.create_scenario_based_split, 25 %, seed 42); val is 20 % of the rest.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features.pandas_feature_pipeline import PandasFeaturePipeline

PROCESSED = ROOT / "data" / "processed"


def main():
    df = pd.read_csv(PROCESSED / "predict_to_plan_samples.csv", dtype={"scenario_id": "string"})
    rest, test = PandasFeaturePipeline.create_scenario_based_split(df, test_size=0.25, random_state=42)
    train, val = PandasFeaturePipeline.create_scenario_based_split(rest, test_size=0.2, random_state=42)
    for name, frame in (("train", train), ("val", val), ("test", test)):
        frame.to_csv(PROCESSED / f"{name}.csv", index=False)
        print(f"{name}: {len(frame)} samples, {frame['scenario_id'].nunique()} scenes")
    assert len(train) + len(val) + len(test) == len(df)


if __name__ == "__main__":
    main()
