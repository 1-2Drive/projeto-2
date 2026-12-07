#!/usr/bin/env python3
"""
Complete Predict-to-Plan (Prever para Planear) Evaluation Pipeline.
Combines:
1. Load the fixed, scenario-disjoint Waymo train/validation/test splits
2. ML Trajectory Prediction (Physics Baselines vs Decision Tree vs Random Forest)
3. Spatiotemporal A* Speed and Trajectory Planning
4. Closed-loop safety and collision evaluation
5. Generation of metrics tables and scientific figures
"""

import argparse
from itertools import combinations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Ensure project root is in python path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.trajectory_predictor import (
    ConstantAccelerationPredictor,
    ConstantVelocityPredictor,
    ManeuverClassifier,
    MLTrajectoryPredictor,
    QuantileTrajectoryPredictor,
    cross_validate_predictors,
    interval_coverage,
    evaluate_maneuver_classifier,
    evaluate_trajectory_predictor,
    tune_trajectory_predictor,
)
from src.planning.astar_planner import compute_wilson_score_interval
from src.planning.benchmark_planning import PLAN_MODES, make_planners, plan_scene, select_critical_scenes


def load_benchmark_splits(directory: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    splits = {}
    scenario_ids = {}
    for name in ("train", "val", "test"):
        path = directory / f"{name}.csv"
        frame = pd.read_csv(path, dtype={"scenario_id": "string"})
        if frame.empty or "scenario_id" not in frame or frame["scenario_id"].isna().any():
            raise ValueError(f"{path} must contain samples with non-missing scenario IDs.")
        splits[name] = frame
        scenario_ids[name] = set(frame["scenario_id"])

    for left, right in combinations(scenario_ids, 2):
        overlap = scenario_ids[left] & scenario_ids[right]
        if overlap:
            raise ValueError(f"{left}.csv and {right}.csv share {len(overlap)} scenario IDs (e.g. {min(overlap)}).")

    return splits["train"], splits["val"], splits["test"]


def main():
    parser = argparse.ArgumentParser(description="Evaluate Predict-to-Plan on fixed Waymo dataset splits.")
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "data" / "processed",
                        help="Directory containing train.csv, val.csv and test.csv")
    args = parser.parse_args()
    try:
        df_train, df_val, df_test = load_benchmark_splits(args.splits_dir)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    print("\n[1/4] Loaded fixed Waymo splits:")
    for name, frame in (("Train", df_train), ("Validation", df_val), ("Held-out test", df_test)):
        print(f"  {name}: {len(frame)} samples across {frame['scenario_id'].nunique()} scenarios")
    df_development = pd.concat([df_train, df_val], ignore_index=True)

    print("\n[2/4] Benchmarking Trajectory Predictors & Maneuver Classifiers (Physics vs ML)...")

    # "[global frame]" = first version of the ML predictor (map coordinates, predicts the displacement itself).
    # The others work in the vehicle's own frame and predict the correction to constant velocity.
    predictors = [
        ConstantVelocityPredictor(),
        ConstantAccelerationPredictor(),
        MLTrajectoryPredictor(model_type="random_forest", frame="global", residual=False, n_estimators=60, max_depth=8),
        MLTrajectoryPredictor(model_type="decision_tree", max_depth=6),
        MLTrajectoryPredictor(model_type="random_forest", n_estimators=60, max_depth=8),
        MLTrajectoryPredictor(model_type="gradient_boosting", max_iter=80, max_depth=5),
    ]

    print("\n  🔍 Tuning HistGradientBoosting Regressor via RandomizedSearchCV...")
    tuned_gb, best_params_gb = tune_trajectory_predictor(
        df_train, model_type="gradient_boosting", n_iter=10, cv=3, random_state=42, df_refit=df_development
    )
    print(f"    ✓ Best Hyperparameters: {best_params_gb}")
    predictors.append(tuned_gb)

    metrics_list = []
    trained_models = {}

    for p in predictors:
        if isinstance(p, MLTrajectoryPredictor) and p != tuned_gb:
            print(f"  Training {p.name}...")
            p.fit(df_development)
            if getattr(p, "frame", "agent") == "agent":
                trained_models[p.model_type] = p
        elif p == tuned_gb:
            trained_models["tuned_gradient_boosting"] = tuned_gb

        metrics, preds = evaluate_trajectory_predictor(p, df_test)
        metrics_list.append(metrics)
        print(
            f"    -> {metrics.model_name}: "
            f"ADE@3s = {metrics.ade_3s:.3f}m | FDE@3s = {metrics.fde_3s:.3f}m | "
            f"MAE = {metrics.mae:.3f}m | RMSE = {metrics.rmse:.3f}m | R² = {metrics.r2:.3f} | "
            f"Latency = {metrics.mean_inference_time_ms:.3f}ms"
        )

    df_metrics = pd.DataFrame([m.__dict__ for m in metrics_list])
    print("\n--- ML Trajectory Prediction Benchmark Results (Standard & Regression Metrics) ---")
    cols_to_show = ["model_name", "ade_1s", "fde_1s", "ade_3s", "fde_3s", "mae", "rmse", "r2", "mean_inference_time_ms"]
    print(df_metrics[cols_to_show].to_string(index=False))

    print("\n--- 5-fold cross-validation on train + validation, grouped by scenario (final error in metres, mean ± std) ---")
    df_cv = cross_validate_predictors(
        {
            "Constant Velocity (CV)": lambda: ConstantVelocityPredictor(),
            "Constant Acceleration (CA)": lambda: ConstantAccelerationPredictor(),
            "Random Forest [global frame]": lambda: MLTrajectoryPredictor(
                model_type="random_forest", frame="global", residual=False, n_estimators=60, max_depth=8
            ),
            "Decision Tree": lambda: MLTrajectoryPredictor(model_type="decision_tree", max_depth=6),
            "Random Forest": lambda: MLTrajectoryPredictor(model_type="random_forest", n_estimators=60, max_depth=8),
            "Gradient Boosting": lambda: MLTrajectoryPredictor(model_type="gradient_boosting", max_iter=80, max_depth=5),
        },
        df_development,
        n_splits=5,
    )
    print(df_cv.to_string(index=False))

    # Uncertainty cone of the 3D UI: 10th-90th percentile interval of the tuned HistGB
    # Quantile models are fitted on the training split and calibrated on the validation split.
    print("\n--- 80% prediction interval of the tuned HistGB (quantile models, test set) ---")
    df_q_cal = df_val
    quantile_model = QuantileTrajectoryPredictor(**best_params_gb).fit(df_train)
    fmt = lambda v: f"{v:.3f}"  # noqa: E731
    print("  Before calibration:")
    print(interval_coverage(quantile_model, df_test, calibrated=False).to_string(index=False, float_format=fmt))
    quantile_model.calibrate(df_q_cal)
    margins = {f"{h}s {QuantileTrajectoryPredictor.AXES[a]}": round(m, 2) for (h, a), m in quantile_model.margins.items()}
    print(f"  After conformal calibration (margins in m: {margins}):")
    print(interval_coverage(quantile_model, df_test).to_string(index=False, float_format=fmt))

    # Feature Importance analysis
    rf_model = trained_models.get("random_forest")
    importances = None
    if rf_model:
        importances = rf_model.get_feature_importances()
        print("\n--- Top Predictive Features (Random Forest) ---")
        print(importances.head(8).to_string())

    # Maneuver Intent Classification Benchmark
    print("\n--- Maneuver Intent Classification Benchmark ---")
    classifiers = [
        ManeuverClassifier(model_type="random_forest", frame="global", n_estimators=60, max_depth=8),
        ManeuverClassifier(model_type="random_forest", n_estimators=60, max_depth=8),
        ManeuverClassifier(model_type="gradient_boosting", max_iter=80, max_depth=5),
    ]
    clf_metrics = []
    for clf in classifiers:
        print(f"  Training {clf.name}...")
        clf.fit(df_development)
        res = evaluate_maneuver_classifier(clf, df_test)
        clf_metrics.append({
            "Classifier": clf.name,
            "Accuracy": res["accuracy"],
            "F1-Macro": res["f1_macro"],
            "F1-Weighted": res["f1_weighted"],
        })
        print(f"    -> {clf.name}: Accuracy = {res['accuracy']:.4f} | F1-Macro = {res['f1_macro']:.4f} | F1-Weighted = {res['f1_weighted']:.4f}")

    df_clf_metrics = pd.DataFrame(clf_metrics)

    # 4. Multi-Obstacle Closed-Loop Planning Evaluation
    print("\n[3/4] Running Spatiotemporal A* Speed & Collision Planner (Multi-Obstacle)...")
    planners = make_planners()
    plan_modes = [mode.name for mode in PLAN_MODES]
    planning_results = {mode: [] for mode in plan_modes}

    # Scenes = (scenario_id, current_time_step) groups with at least one obstacle ahead of the ego
    eval_scenes = select_critical_scenes(df_test)  # all valid test scenes
    print(f"  Found {len(eval_scenes)} multi-obstacle safety-critical interactive test scenes.")
    total_obstacles_evaluated = sum(len(g) for g in eval_scenes)
    print(f"  Evaluating {len(eval_scenes)} distinct scenes with a total of {total_obstacles_evaluated} simultaneous dynamic obstacles...")

    active_ml = trained_models.get("tuned_gradient_boosting") or rf_model
    for scene_df in eval_scenes:
        for mode_name, res in plan_scene(planners, scene_df, active_ml).items():
            planning_results[mode_name].append(res)

    # Summarize planning results
    plan_summary_rows = []
    for mode_name, results in planning_results.items():
        if not results:
            continue
        total_runs = len(results)
        obb_col_count = sum(1 for r in results if r.obb_collision_occurred)
        obb_rate, obb_lower, obb_upper = compute_wilson_score_interval(obb_col_count, total_runs)

        circle_col_count = sum(1 for r in results if r.collision_occurred)
        circle_rate, circ_lower, circ_upper = compute_wilson_score_interval(circle_col_count, total_runs)

        avg_min_dist = float(np.mean([r.min_distance_to_obstacle for r in results]))
        avg_emergency = float(np.mean([r.emergency_braking_events for r in results]))
        avg_speed = float(np.mean([r.average_speed for r in results]))
        avg_lat = float(np.mean([r.max_lateral_displacement for r in results]))
        avg_exp = float(np.mean([r.expansions for r in results]))
        avg_lat_ms = float(np.mean([r.planning_time_ms for r in results]))

        plan_summary_rows.append({
            "Planning Modality": mode_name,
            "Scenarios Tested": total_runs,
            "OBB Collision Rate (%)": f"{obb_rate:.1f}% [{obb_lower:.1f}, {obb_upper:.1f}]",
            "Clearance < 3.5m (%)": f"{circle_rate:.1f}% [{circ_lower:.1f}, {circ_upper:.1f}]",
            "Emergency Decels / Run": round(avg_emergency, 2),
            "Avg Speed (m/s)": round(avg_speed, 2),
            "Max Lateral (m)": round(avg_lat, 2),
            "Expansions": round(avg_exp, 1),
            "Latency (ms)": round(avg_lat_ms, 2),
        })

    df_plan_summary = pd.DataFrame(plan_summary_rows)
    print("\n--- Spatiotemporal Planning & Collision Benchmark (Full Test Set) ---")
    print(df_plan_summary.to_string(index=False))

    # 5. Generate Figures and Artifacts
    print("\n[4/4] Generating Evaluation Figures and Final Report...")
    figures_dir = ROOT / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: ML Model ADE/FDE comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x_indices = np.arange(len(df_metrics))
    width = 0.35

    axes[0].bar(x_indices - width/2, df_metrics["ade_1s"], width, label="ADE @ 1.0s", color="#3b82f6")
    axes[0].bar(x_indices + width/2, df_metrics["ade_3s"], width, label="ADE @ 3.0s", color="#1d4ed8")
    axes[0].set_ylabel("Displacement Error (meters)")
    axes[0].set_title("Average Displacement Error (ADE)")
    axes[0].set_xticks(x_indices)
    axes[0].set_xticklabels([m.split("(")[0].strip() for m in df_metrics["model_name"]], rotation=15)
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    # Collision rate comparison bar chart (OBB vs 3.5m Clearance)
    x_plan = np.arange(len(df_plan_summary))
    obb_vals = [float(row["OBB Collision Rate (%)"].split("%")[0]) for _, row in df_plan_summary.iterrows()]
    circ_vals = [float(row["Clearance < 3.5m (%)"].split("%")[0]) for _, row in df_plan_summary.iterrows()]
    axes[1].bar(x_plan - width/2, obb_vals, width, label="OBB Collision Rate (%)", color="#ef4444")
    axes[1].bar(x_plan + width/2, circ_vals, width, label="Clearance < 3.5m (%)", color="#f97316")
    axes[1].set_ylabel("Rate (%)")
    axes[1].set_title("Planner Safety: Real Bounding Box (OBB) vs 3.5m Buffer")
    axes[1].set_xticks(x_plan)
    axes[1].set_xticklabels([m.split("(")[0].strip() for m in df_plan_summary["Planning Modality"]], rotation=15)
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    chart_path = figures_dir / "predict_to_plan_benchmark.png"
    plt.savefig(chart_path, dpi=300)
    plt.close()
    print(f"✓ Saved benchmark figures to {chart_path}")

    # Save summary tables to markdown
    docs_dir = ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    results_md_path = docs_dir / "predict_to_plan_results.md"
    with open(results_md_path, "w") as f:
        f.write("# Resultados Experimentais: Prever para Planear (Predict to Plan)\n\n")
        f.write("## 1. Benchmark de Modelos de Predição de Trajetória (Regressão Contínua)\n\n")
        f.write(df_metrics.to_markdown(index=False) + "\n\n")
        f.write("### Validação cruzada por cenário em treino e validação (5 partes, erro final em metros)\n\n")
        f.write(df_cv.to_markdown(index=False) + "\n\n")
        f.write("## 2. Benchmark de Classificação de Intenção / Manobra (Classificação Multiclasse)\n\n")
        f.write(df_clf_metrics.to_markdown(index=False) + "\n\n")
        if rf_model and importances is not None:
            f.write("## 3. Importância das Features (Random Forest)\n\n")
            f.write(importances.head(10).to_markdown() + "\n\n")
        f.write("## 4. Avaliação em Malha Fechada do Planeador A* com Evasão de Múltiplos Obstáculos\n\n")
        f.write(df_plan_summary.to_markdown(index=False) + "\n\n")
        f.write(f"![Resultados do Benchmark](../reports/figures/predict_to_plan_benchmark.png)\n")

    print(f"✓ Saved markdown results to {results_md_path}")
    print("\n✅ PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
