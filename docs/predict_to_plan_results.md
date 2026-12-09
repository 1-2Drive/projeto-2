# Resultados Experimentais: Prever para Planear (Predict to Plan)

## 1. Benchmark de Modelos de Predição de Trajetória (Regressão Contínua)

| model_name                                 |   ade_1s |   fde_1s |   ade_3s |   fde_3s |   ade_5s |   fde_5s |   mean_inference_time_ms |   mae |   rmse |    r2 |   mae_3s |   rmse_3s |   r2_3s |
|:-------------------------------------------|---------:|---------:|---------:|---------:|---------:|---------:|-------------------------:|------:|-------:|------:|---------:|----------:|--------:|
| Constant Velocity (CV)                     |    0.625 |    0.625 |    2.618 |    4.611 |    5.408 |   11.205 |                   0      | 3.284 |  6.153 | 0.945 |    2.818 |     4.075 |   0.954 |
| Constant Acceleration (CA)                 |    0.42  |    0.42  |    1.875 |    3.33  |    4.314 |    9.374 |                   0      | 2.702 |  5.532 | 0.958 |    2.089 |     3.339 |   0.969 |
| Random Forest [global frame] (trees=60)    |    0.799 |    0.799 |    2.416 |    4.033 |    4.67  |    9.316 |                   0.011  | 2.887 |  5.024 | 0.961 |    2.499 |     3.496 |   0.966 |
| Decision Tree (depth=6)                    |    0.428 |    0.428 |    1.646 |    2.863 |    3.55  |    7.534 |                   0.0003 | 2.207 |  4.34  | 0.974 |    1.778 |     2.665 |   0.98  |
| Random Forest (trees=60)                   |    0.375 |    0.375 |    1.486 |    2.596 |    3.199 |    6.764 |                   0.0113 | 1.99  |  3.858 | 0.979 |    1.612 |     2.417 |   0.984 |
| Gradient Boosting (HistGB, iter=80)        |    0.358 |    0.358 |    1.421 |    2.485 |    3.108 |    6.617 |                   0.021  | 1.94  |  3.726 | 0.98  |    1.547 |     2.324 |   0.985 |
| Tuned Gradient Boosting (HistGB, iter=100) |    0.347 |    0.347 |    1.394 |    2.441 |    3.055 |    6.508 |                   0.0203 | 1.905 |  3.681 | 0.981 |    1.52  |     2.285 |   0.986 |

### Validação cruzada por cenário (5 partes; erro final em metros, média ± desvio-padrão)

| model                        | fde_1s      | fde_3s      | fde_5s       |
|:-----------------------------|:------------|:------------|:-------------|
| Constant Velocity (CV)       | 0.66 ± 0.03 | 4.86 ± 0.28 | 11.92 ± 0.77 |
| Constant Acceleration (CA)   | 0.43 ± 0.01 | 3.32 ± 0.11 | 9.47 ± 0.28  |
| Random Forest [global frame] | 0.80 ± 0.04 | 4.01 ± 0.15 | 9.49 ± 0.49  |
| Decision Tree                | 0.43 ± 0.01 | 2.82 ± 0.06 | 7.39 ± 0.27  |
| Random Forest                | 0.37 ± 0.01 | 2.53 ± 0.07 | 6.62 ± 0.24  |
| Gradient Boosting            | 0.35 ± 0.01 | 2.39 ± 0.07 | 6.43 ± 0.20  |

## 2. Benchmark de Classificação de Intenção / Manobra (Classificação Multiclasse)

| Classifier                                         |   Accuracy |   F1-Macro |   F1-Weighted |
|:---------------------------------------------------|-----------:|-----------:|--------------:|
| Random Forest Classifier [global frame] (trees=60) |     0.7211 |     0.6625 |        0.7419 |
| Random Forest Classifier (trees=60)                |     0.7609 |     0.7038 |        0.7764 |
| HistGradientBoosting Classifier (iter=80)          |     0.8089 |     0.746  |        0.8153 |

## 3. Importância das Features (Random Forest)

|                    |         0 |
|:-------------------|----------:|
| agent_accel_est    | 0.495061  |
| yaw_rate_1s        | 0.193101  |
| lead_closing_speed | 0.061791  |
| past_lat_1s        | 0.0567848 |
| rel_vx             | 0.0247583 |
| rel_vy             | 0.0245052 |
| lead_speed         | 0.0230864 |
| v_lat              | 0.0184686 |
| agent_speed        | 0.0169277 |
| past_lon_1s        | 0.015877  |

## 4. Avaliação em Malha Fechada do Planeador A* com Evasão de Múltiplos Obstáculos

| Planning Modality           |   Scenarios Tested | OBB Collision Rate (%)   | Clearance < 3.5m (%)   |   Emergency Decels / Run |   Avg Speed (m/s) |   Max Lateral (m) |   Expansions |   Latency (ms) |
|:----------------------------|-------------------:|:-------------------------|:-----------------------|-------------------------:|------------------:|------------------:|-------------:|---------------:|
| Uninformed (1D Reactive)    |                269 | 4.1% [2.3, 7.2]          | 27.5% [22.5, 33.1]     |                     0.11 |              6.28 |              0    |        935.6 |          22.93 |
| Constant Velocity (1D)      |                269 | 1.1% [0.4, 3.2]          | 24.5% [19.8, 30.0]     |                     0.03 |              5.94 |              0    |        901.3 |          23.12 |
| ML Predicted (1D A*)        |                269 | 1.5% [0.6, 3.8]          | 24.5% [19.8, 30.0]     |                     0.05 |              5.92 |              0    |        907.4 |          23.21 |
| ML Predicted (2D Frenet A*) |                269 | 0.7% [0.2, 2.7]          | 24.2% [19.4, 29.6]     |                     0    |              5.82 |              0.02 |       1255.3 |         186.42 |
| Dijkstra Baseline (1D, h=0) |                269 | 1.1% [0.4, 3.2]          | 24.9% [20.1, 30.4]     |                     0.07 |              5.78 |              0    |         90.1 |           2.36 |
| Greedy Baseline (1D, f=h)   |                269 | 7.8% [5.2, 11.6]         | 31.2% [26.0, 37.0]     |                     0    |              8.02 |              0    |         31   |           0.8  |
| Oracle (1D Ground Truth)    |                269 | 1.1% [0.4, 3.2]          | 20.4% [16.1, 25.7]     |                     0.02 |              5.99 |              0    |        909.3 |          23.14 |

![Resultados do Benchmark](../reports/figures/predict_to_plan_benchmark.png)

## Validação dos modelos e comparação alargada

Validação cruzada (5 folds) por cenário sobre `predict_to_plan_samples.csv` (14 844 amostras, 487 cenas), erro final (FDE, m):

| Modelo | 1 s | 3 s | 5 s |
|:--|:--|:--|:--|
| Velocidade constante (CV) | 0.66 ± 0.03 | 4.86 ± 0.28 | 11.92 ± 0.77 |
| Aceleração constante (CA) | 0.43 ± 0.01 | 3.32 ± 0.11 | 9.47 ± 0.28 |
| Ridge | 0.47 ± 0.02 | 3.10 ± 0.11 | 7.98 ± 0.36 |
| KNN k=7 | 0.57 ± 0.02 | 3.99 ± 0.17 | 10.01 ± 0.46 |
| KNN k=15 normalizado | 0.40 ± 0.01 | 2.77 ± 0.09 | 7.34 ± 0.31 |
| Árvore de decisão | 0.41 ± 0.00 | 2.73 ± 0.08 | 7.37 ± 0.34 |
| Floresta aleatória | 0.37 ± 0.01 | 2.51 ± 0.07 | 6.56 ± 0.25 |
| **Gradient boosting (HistGB)** | **0.34 ± 0.01** | **2.32 ± 0.06** | **6.20 ± 0.20** |

Conclusões: todos os modelos de ML (exceto KNN sem normalização) batem a velocidade constante; o HistGB reduz o erro a 3 s em ~52 % face à CV. O servidor usa estes modelos (`ml_agents` > 0 em cada decisão do ciclo fechado).

## Peões nas passadeiras

Nos cantos dos quarteirões os peões esperam um tempo aleatório (0–6 s) e atravessam a passadeira, **sem considerar o tráfego**. Os veículos do tráfego e o ego só cedem quando o modelo de intenção prevê a travessia; nada no código decide a travagem.

## Peões: modelos de intenção de travessia e de trajetória

Nada de "parar se há peão" está no código: o ego e os NPCs param porque **modelos treinados** prevêem o peão.

- **Dataset novo** (`scripts/preprocess_pedestrians.py` → `data/processed/pedestrian_samples.csv`, ficheiro novo, gerado dos TFRecords originais, que não são tocados): 17 751 amostras de 1 313 cenários. Features: posição relativa ao ego, movimento passado, distância/velocidade de aproximação/alinhamento com a passadeira, distância à faixa. Alvos: deslocamento a 1/3/5 s e `cross_3s` (estar numa passadeira nos próximos 3 s; 27,8 % positivos).
- **Modelos** (`src/models/pedestrian_models.py`): classificador HistGB de travessia + trajetória HistGB sobre o resíduo da velocidade constante. O limiar (0,45) e a velocidade de marcha vêm dos dados (melhor F1 fora-da-dobra).
- **Métricas honestas** (5 folds agrupados por cenário), só em peões *ainda não* na passadeira (o caso difícil; em todos os peões o AUC é trivial 0,999): AUC 0,988, AP 0,82, F1 ≈ 0,73 vs 0,656 de uma regra fixa. FDE 1/3/5 s: CV 0,21/0,80/1,51 m → HistGB 0,16/0,64/1,32 m.
- **Uso**: `POST /pedestrians` (NPCs) e `decide()` (ego). A trajetória do modelo substitui a do peão; se p ≥ limiar, uma trajetória de "intenção" até e através da passadeira é mais um obstáculo para o planeador A*. O ego trava pelo planeador; os NPCs cedem a peões na passadeira (perceção) ou com intenção do modelo.
- **Malha fechada** (300 s, ML, sementes 1/5/6/7): 0 colisões, 0 contactos com peões; 0–1 passagens em vermelho por semente (o ego a rastejar <0,2 m/s sobre a linha; mitigado com zona morta de paragem no controlador). Limite: o sim em si ainda decide quando os peões atravessam (regra do mundo), o que é correto — o mundo não é o modelo.

## Ciclo fechado final (cidade sintética, 8 sementes × 300 s)

Dados em `data/processed/sandbox_eval/`; `none` = só posições (reativo), `cv` = velocidade constante, `ml` = modelos aprendidos.

| Fonte | Colisões | Contactos peões | Vermelhos passados | Travagens bruscas (<-3 m/s²) | Travagem máx. | Jerk RMS |
|---|---|---|---|---|---|---|
| none | 0 | 0 | 4 | 41 | 4,7 | 6,9 |
| cv | 0 | 1 | 0 | 80 | 5,8 | 7,8 |
| ml | 0 | 0 | 0 | 58 | 6,0 | 8,0 |

Honestidade: o reativo tem menos travagens bruscas que ML, e a travagem máxima/jerk não melhoram com ML; ML vs CV não é estatisticamente separável nas colisões offline. Latência ≈380 ms/decisão (3 execuções em paralelo, inclui HTTP e planeador); os modelos respondem em <0,1 ms.
