# Resultados Experimentais: Prever para Planear (Predict to Plan)

## 1. Benchmark de Modelos de Predição de Trajetória (Regressão Contínua)

| model_name                                 |   ade_1s |   fde_1s |   ade_3s |   fde_3s |   ade_5s |   fde_5s |   mean_inference_time_ms |   mae |   rmse |    r2 |   mae_3s |   rmse_3s |   r2_3s |
|:-------------------------------------------|---------:|---------:|---------:|---------:|---------:|---------:|-------------------------:|------:|-------:|------:|---------:|----------:|--------:|
| Constant Velocity (CV)                     |    0.596 |    0.596 |    2.445 |    4.295 |    4.971 |   10.277 |                   0.0001 | 2.949 |  5.993 | 0.965 |    2.557 |     3.908 |   0.969 |
| Constant Acceleration (CA)                 |    0.424 |    0.424 |    1.806 |    3.188 |    4.169 |    9.001 |                   0.0001 | 2.607 |  5.201 | 0.974 |    1.987 |     3.037 |   0.981 |
| Random Forest [global frame] (trees=60)    |    0.807 |    0.807 |    2.416 |    4.026 |    4.736 |    9.398 |                   0.0518 | 2.866 |  5.067 | 0.972 |    2.447 |     3.455 |   0.975 |
| Decision Tree (depth=6)                    |    0.413 |    0.413 |    1.579 |    2.744 |    3.596 |    7.692 |                   0.0016 | 2.215 |  4.28  | 0.983 |    1.676 |     2.518 |   0.987 |
| Random Forest (trees=60)                   |    0.364 |    0.364 |    1.421 |    2.477 |    3.206 |    6.801 |                   0.0521 | 1.986 |  3.784 | 0.986 |    1.523 |     2.283 |   0.989 |
| Gradient Boosting (HistGB, iter=80)        |    0.35  |    0.35  |    1.368 |    2.387 |    3.188 |    6.855 |                   0.0485 | 1.978 |  3.804 | 0.986 |    1.47  |     2.2   |   0.99  |
| Tuned Gradient Boosting (HistGB, iter=100) |    0.342 |    0.342 |    1.346 |    2.35  |    3.116 |    6.681 |                   0.0766 | 1.928 |  3.775 | 0.986 |    1.449 |     2.163 |   0.99  |

### Validação cruzada por cenário em treino e validação (5 partes, erro final em metros)

| model                        | fde_1s      | fde_3s      | fde_5s       |
|:-----------------------------|:------------|:------------|:-------------|
| Constant Velocity (CV)       | 0.64 ± 0.04 | 4.74 ± 0.22 | 11.91 ± 0.80 |
| Constant Acceleration (CA)   | 0.42 ± 0.03 | 3.30 ± 0.21 | 9.49 ± 0.75  |
| Random Forest [global frame] | 0.84 ± 0.12 | 4.22 ± 0.27 | 10.17 ± 1.09 |
| Decision Tree                | 0.42 ± 0.01 | 2.88 ± 0.08 | 7.70 ± 0.24  |
| Random Forest                | 0.37 ± 0.02 | 2.52 ± 0.08 | 6.64 ± 0.24  |
| Gradient Boosting            | 0.35 ± 0.02 | 2.43 ± 0.10 | 6.59 ± 0.32  |

## 2. Benchmark de Classificação de Intenção / Manobra (Classificação Multiclasse)

| Classifier                                         |   Accuracy |   F1-Macro |   F1-Weighted |
|:---------------------------------------------------|-----------:|-----------:|--------------:|
| Random Forest Classifier [global frame] (trees=60) |     0.7817 |     0.673  |        0.794  |
| Random Forest Classifier (trees=60)                |     0.8    |     0.6949 |        0.8107 |
| HistGradientBoosting Classifier (iter=80)          |     0.8402 |     0.7359 |        0.8416 |

## 3. Importância das Features (Random Forest)

|                    |         0 |
|:-------------------|----------:|
| agent_accel_est    | 0.503788  |
| yaw_rate_1s        | 0.16244   |
| lead_closing_speed | 0.0830248 |
| past_lat_1s        | 0.0686932 |
| past_lon_1s        | 0.0235247 |
| past_speed_mean    | 0.0176758 |
| v_lat              | 0.0176508 |
| rel_vx             | 0.0155138 |
| lead_speed         | 0.0118313 |
| rel_x              | 0.0106191 |

## 4. Avaliação em Malha Fechada do Planeador A* com Evasão de Múltiplos Obstáculos

| Planning Modality           |   Scenarios Tested | OBB Collision Rate (%)   | Clearance < 3.5m (%)   |   Emergency Decels / Run |   Avg Speed (m/s) |   Max Lateral (m) |   Expansions |   Latency (ms) |
|:----------------------------|-------------------:|:-------------------------|:-----------------------|-------------------------:|------------------:|------------------:|-------------:|---------------:|
| Uninformed (1D Reactive)    |                 48 | 0.0% [0.0, 7.4]          | 10.4% [4.5, 22.2]      |                     0.23 |              9.05 |                 0 |        920   |          24.43 |
| Constant Velocity (1D)      |                 48 | 0.0% [0.0, 7.4]          | 10.4% [4.5, 22.2]      |                     0    |              8.74 |                 0 |        885.9 |          25.41 |
| ML Predicted (A* Planner)   |                 48 | 0.0% [0.0, 7.4]          | 10.4% [4.5, 22.2]      |                     0    |              8.75 |                 0 |        887.4 |          25.29 |
| Dijkstra Baseline (1D, h=0) |                 48 | 0.0% [0.0, 7.4]          | 10.4% [4.5, 22.2]      |                     0    |              8.74 |                 0 |         98.1 |           2.79 |
| Greedy Baseline (1D, f=h)   |                 48 | 4.2% [1.2, 14.0]         | 12.5% [5.9, 24.7]      |                     0    |             10.84 |                 0 |         31   |           0.87 |
| Oracle (1D Ground Truth)    |                 48 | 0.0% [0.0, 7.4]          | 10.4% [4.5, 22.2]      |                     0    |              8.87 |                 0 |        882.9 |          24.97 |

![Resultados do Benchmark](../reports/figures/predict_to_plan_benchmark.png)
