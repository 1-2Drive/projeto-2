"""Pytest fixtures and configuration."""

import os
import sys
from pathlib import Path

import pytest

# Ensure project root and src are on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))


@pytest.fixture(scope="session")
def requires_tensorflow():
    """Skip the test when TensorFlow cannot be imported: reading the scenario files is the one thing that needs it."""
    try:
        import tensorflow  # noqa: F401
    except ImportError as error:
        pytest.skip(f"TensorFlow cannot be imported ({error}): it is needed to read the Waymo scenarios")


@pytest.fixture(scope="session")
def waymo_shards(requires_tensorflow):
    from src.data.tfrecord_reader import FinalTestShardError, select_shards

    try:
        shards = select_shards(["training*"])  # never the validation file: it is the final test set
    except FileNotFoundError as error:
        pytest.skip(str(error))
    except FinalTestShardError as error:  # e.g. the data folder is named "validation"
        pytest.skip(f"the data folder holds the final test set, not development files: {error}")
    if not shards:
        pytest.skip("no training TFRecords in the data folder")
    return shards


@pytest.fixture(scope="session")
def sample_scenarios(waymo_shards):
    """Load a small batch of real scenarios for integration tests."""
    # Imported here, and not at the top of this file, so that the tests that do not read
    # scenarios can be collected and run without the reader and what it depends on.
    from src.data.tfrecord_reader import iter_scenarios

    return list(iter_scenarios(waymo_shards, max_scenarios=3))
