"""Tests for TFRecord discovery, metadata, and scenario streaming."""

import pytest
from pathlib import Path
from src.data.tfrecord_reader import (
    discover_tfrecords,
    get_dataset_metadata,
    decode_scenario,
    iter_scenarios,
)


def test_discover_tfrecords(tmp_path):
    shard = tmp_path / "training.tfrecord"
    shard.touch()
    (tmp_path / "training.tfrecord.part").touch()
    assert discover_tfrecords(tmp_path) == [shard]


def test_discover_tfrecords_invalid_dir():
    with pytest.raises(FileNotFoundError):
        discover_tfrecords(data_dir="/nonexistent/directory/path/for/testing")


def test_get_dataset_metadata(tmp_path):
    with (tmp_path / "training.tfrecord").open("wb") as file:
        file.truncate(1024 * 1024)
    metadata = get_dataset_metadata(tmp_path)
    assert metadata["file_count"] == 1
    assert metadata["total_bytes"] == 1024 * 1024
    assert metadata["total_mb"] == 1.0
    assert len(metadata["files"]) == metadata["file_count"]


def test_iter_scenarios_limit(waymo_shards):
    scenarios = list(iter_scenarios(waymo_shards, max_scenarios=2))
    assert len(scenarios) == 2
    for sc in scenarios:
        assert hasattr(sc, "scenario_id")
        assert len(sc.scenario_id) > 0
        assert len(sc.timestamps_seconds) > 0
        assert len(sc.tracks) > 0
