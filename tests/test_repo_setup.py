"""Tests for the repository setup: the ignore rules for Waymo-derived files, scripts that
start from a clean clone, and tests that can be collected without TensorFlow.

Nothing here reads data. The scripts and the nested pytest runs are started in a
subprocess, so that this session's import path and loaded modules do not hide a problem.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# What the documented commands and the script defaults write under data/processed/:
# complete scenes, sample tables, per-episode results and their run records.
WAYMO_DERIVED_OUTPUTS = [
    "data/processed/planning_scenes.pkl",
    "data/processed/planning_samples.csv",
    "data/processed/closed_loop_results.csv",
    "data/processed/closed_loop_results.json",
    "data/processed/test_scenes.pkl",
    "data/processed/test_samples.csv",
    "data/processed/final_test_results.csv",
    "data/processed/final_test_results.json",
    "data/processed/planner_cv_results.csv",
]

SOURCE_AND_DOC_PATHS = [
    "src/planning/speed_planner.py",
    "scripts/extract_planning_scenes.py",
    "tests/test_speed_planner.py",
    "docs/planeador_ciclo_fechado.md",
]


def is_ignored(path):
    """Whether the ignore rules match the path.

    --no-index judges the rules alone: without it git never reports a tracked file as
    ignored, and a rule that is too broad would go unnoticed.
    """
    if shutil.which("git") is None:
        pytest.skip("git is not available")
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout: there are no ignore rules to check")
    result = subprocess.run(
        ["git", "check-ignore", "--quiet", "--no-index", path],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode in (0, 1), result.stderr  # 0: ignored, 1: not ignored, anything else: git failed
    return result.returncode == 0


@pytest.mark.parametrize("path", WAYMO_DERIVED_OUTPUTS)
def test_waymo_derived_outputs_are_ignored(path):
    assert is_ignored(path), f"{path} holds Waymo data and could be committed"


@pytest.mark.parametrize("path", SOURCE_AND_DOC_PATHS)
def test_source_and_docs_are_not_ignored(path):
    assert not is_ignored(path), f"an ignore rule is too broad: it hides {path}"


def subprocess_env(pythonpath=None):
    """The current environment without PYTHONPATH, or with only the given folder in it."""
    env = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if pythonpath is not None:
        env["PYTHONPATH"] = str(pythonpath)
    return env


# The tensorflow module given to the scripts is empty: enough for `import tensorflow`,
# and with nothing in it that could open a TFRecord.
RUN_SCRIPT = """
import runpy, sys, types
sys.modules["tensorflow"] = types.ModuleType("tensorflow")
script, run_name = sys.argv[1], sys.argv[2]
sys.argv = [script] + sys.argv[3:]
runpy.run_path(script, run_name=run_name)
"""


def run_script(name, run_name, *args, cwd):
    return subprocess.run(
        [sys.executable, "-c", RUN_SCRIPT, str(ROOT / "scripts" / name), run_name, *args],
        cwd=cwd, env=subprocess_env(), capture_output=True, encoding="utf-8", errors="replace",
    )


def test_extract_planning_scenes_shows_its_help_from_a_clean_interpreter(tmp_path):
    result = run_script("extract_planning_scenes.py", "__main__", "--help", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "--out-scenes" in result.stdout


def test_preprocess_at_scale_resolves_its_imports_from_a_clean_interpreter(tmp_path):
    # The script has no --help. Loaded under another name, it runs its imports and not main().
    result = run_script("preprocess_at_scale.py", "imports_only", cwd=tmp_path)
    assert result.returncode == 0, result.stderr


@pytest.fixture
def without_tensorflow(tmp_path):
    """Environment of a subprocess where `import tensorflow` fails, installed or not."""
    folder = tmp_path / "no_tensorflow"
    folder.mkdir()
    (folder / "tensorflow.py").write_text(
        "raise ModuleNotFoundError(\"No module named 'tensorflow'\", name='tensorflow')\n"
    )
    return subprocess_env(pythonpath=folder)


def run_pytest(*args, env):
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *args],
        cwd=ROOT, env=env, capture_output=True, encoding="utf-8", errors="replace",
    )


def test_planner_tests_are_collected_without_tensorflow(without_tensorflow):
    result = run_pytest("--collect-only", "-q", "tests/test_speed_planner.py", env=without_tensorflow)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "tests/test_speed_planner.py::" in result.stdout


def test_tests_that_read_real_scenarios_are_skipped_without_tensorflow(without_tensorflow):
    # The first asks for the sample_scenarios fixture; the second calls the reader itself.
    result = run_pytest(
        "-rs", "tests/test_schemas_and_quality.py::test_data_quality_clean", "tests/test_tfrecord_reader.py::test_iter_scenarios_limit",
        env=without_tensorflow,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 skipped" in result.stdout
    skip_lines = [line for line in result.stdout.splitlines() if line.startswith("SKIPPED")]
    assert skip_lines and all("TensorFlow" in line for line in skip_lines), result.stdout


def test_every_test_module_is_collected_without_tensorflow(without_tensorflow):
    # Only reading scenarios needs TensorFlow: importing the data package must not.
    result = run_pytest("--collect-only", "-q", "tests", env=without_tensorflow)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-1000:]
