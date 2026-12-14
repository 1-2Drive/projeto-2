# Resultados Experimentais: Prever para Planear (Predict to Plan)

## 1. Benchmark de Modelos de Predição de Trajetória (Regressão Contínua)

| model_name                                 |   ade_1s |   fde_1s |   ade_3s |   fde_3s |   ade_5s |   fde_5s |   mean_inference_time_ms |   mae |   rmse |    r2 |   mae_3s |   rmse_3s |   r2_3s |
|:-------------------------------------------|---------:|---------:|---------:|---------:|---------:|---------:|-------------------------:|------:|-------:|------:|---------:|----------:|--------:|
| Constant Velocity (CV)                     |    0.625 |    0.625 |    2.618 |    4.611 |    5.408 |   11.205 |                   0      | 3.284 |  6.153 | 0.945 |    2.818 |     4.075 |   0.954 |
| Constant Acceleration (CA)                 |    0.42  |    0.42  |    1.875 |    3.33  |    4.314 |    9.374 |                   0      | 2.702 |  5.532 | 0.958 |    2.089 |     3.339 |   0.969 |
| Random Forest [global frame] (trees=60)    |    0.791 |    0.791 |    2.412 |    4.034 |    4.716 |    9.471 |                   0.0078 | 2.917 |  5.121 | 0.96  |    2.505 |     3.502 |   0.966 |
| Decision Tree (depth=6)                    |    0.424 |    0.424 |    1.647 |    2.869 |    3.545 |    7.521 |                   0.0005 | 2.203 |  4.324 | 0.974 |    1.782 |     2.674 |   0.98  |
| Random Forest (trees=60)                   |    0.375 |    0.375 |    1.48  |    2.584 |    3.161 |    6.668 |                   0.0076 | 1.967 |  3.795 | 0.98  |    1.606 |     2.406 |   0.984 |
| Gradient Boosting (HistGB, iter=80)        |    0.354 |    0.354 |    1.386 |    2.418 |    2.992 |    6.357 |                   0.0121 | 1.873 |  3.598 | 0.982 |    1.507 |     2.268 |   0.986 |
| Tuned Gradient Boosting (HistGB, iter=100) |    0.345 |    0.345 |    1.359 |    2.372 |    2.943 |    6.258 |                   0.0114 | 1.838 |  3.551 | 0.982 |    1.478 |     2.227 |   0.986 |

### Validação cruzada por cenário em treino e validação (5 partes, erro final em metros)

| model                        | fde_1s      | fde_3s      | fde_5s       |
|:-----------------------------|:------------|:------------|:-------------|
| Constant Velocity (CV)       | 0.68 ± 0.03 | 4.94 ± 0.23 | 12.16 ± 0.62 |
| Constant Acceleration (CA)   | 0.43 ± 0.01 | 3.32 ± 0.11 | 9.50 ± 0.31  |
| Random Forest [global frame] | 0.81 ± 0.08 | 3.97 ± 0.29 | 9.61 ± 0.83  |
| Decision Tree                | 0.43 ± 0.02 | 2.85 ± 0.16 | 7.45 ± 0.49  |
| Random Forest                | 0.37 ± 0.01 | 2.49 ± 0.11 | 6.52 ± 0.41  |
| Gradient Boosting            | 0.35 ± 0.01 | 2.38 ± 0.09 | 6.28 ± 0.36  |

## 2. Benchmark de Classificação de Intenção / Manobra (Classificação Multiclasse)

| Classifier                                         |   Accuracy |   F1-Macro |   F1-Weighted |
|:---------------------------------------------------|-----------:|-----------:|--------------:|
| Random Forest Classifier [global frame] (trees=60) |     0.7202 |     0.6631 |        0.7412 |
| Random Forest Classifier (trees=60)                |     0.7604 |     0.7061 |        0.7758 |
| HistGradientBoosting Classifier (iter=80)          |     0.8108 |     0.748  |        0.8174 |

## 3. Importância das Features (Random Forest)

|                    |         0 |
|:-------------------|----------:|
| agent_accel_est    | 0.493767  |
| yaw_rate_1s        | 0.189858  |
| lead_closing_speed | 0.0604787 |
| past_lat_1s        | 0.0575105 |
| lead_speed         | 0.0326355 |
| rel_vy             | 0.0245129 |
| rel_vx             | 0.0230493 |
| v_lat              | 0.0185013 |
| past_lon_1s        | 0.0150404 |
| v_lon              | 0.0126774 |

## 4. Avaliação em Malha Fechada do Planeador A* com Evasão de Múltiplos Obstáculos

| Planning Modality           |   Scenarios Tested | OBB Collision Rate (%)   | Clearance < 3.5m (%)   |   Emergency Decels / Run |   Avg Speed (m/s) |   Max Lateral (m) |   Expansions |   Latency (ms) |
|:----------------------------|-------------------:|:-------------------------|:-----------------------|-------------------------:|------------------:|------------------:|-------------:|---------------:|
| Uninformed (1D Reactive)    |                269 | 4.1% [2.3, 7.2]          | 27.5% [22.5, 33.1]     |                     0.11 |              6.28 |              0    |        935.6 |          27.24 |
| Constant Velocity (1D)      |                269 | 1.1% [0.4, 3.2]          | 24.5% [19.8, 30.0]     |                     0.03 |              5.94 |              0    |        901.3 |          27.55 |
| ML Predicted (1D A*)        |                269 | 1.5% [0.6, 3.8]          | 24.2% [19.4, 29.6]     |                     0.04 |              5.92 |              0    |        908.9 |          27.76 |
| ML Predicted (2D Frenet A*) |                269 | 1.1% [0.4, 3.2]          | 24.5% [19.8, 30.0]     |                     0    |              5.82 |              0.02 |       1253.6 |         221.3  |
| Dijkstra Baseline (1D, h=0) |                269 | 1.1% [0.4, 3.2]          | 24.5% [19.8, 30.0]     |                     0.08 |              5.78 |              0    |         90.2 |           2.84 |
| Greedy Baseline (1D, f=h)   |                269 | 7.8% [5.2, 11.6]         | 31.2% [26.0, 37.0]     |                     0    |              8.02 |              0    |         31   |           0.96 |
| Oracle (1D Ground Truth)    |                269 | 1.1% [0.4, 3.2]          | 20.4% [16.1, 25.7]     |                     0.02 |              5.99 |              0    |        909.3 |          27.76 |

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

## Ciclo fechado final (cidade sintética, 16 sementes × 300 s)

Dados em `data/processed/sandbox_eval/`; `none` = só posições (reativo), `cv` = velocidade constante, `ml` = modelos aprendidos.

| Fonte | Colisões | Contactos peões | Vermelhos passados | Travagens bruscas (<-3 m/s²) | Travagem máx. | Jerk RMS |
|---|---|---|---|---|---|---|
| none | 0 | 1 | 4 | 75 | 4,8 | 7,0 |
| cv | 0 | 1 | 0 | 148 | 5,8 | 7,8 |
| ml | 0 | 1 | 1 | 121 | 5,9 | 8,4 |

Estatística emparelhada por semente (Wilcoxon): ML vs CV em travagens bruscas, p=0,17; jerk, p=0,10 (não significativo). Reativo vs ML: menos travagens (p=0,007) e menor jerk (p=0,001), mas 4 semáforos vermelhos passados. ML vs CV não é separável nas colisões offline. Conclusão honesta: o ML é tão seguro como CV, sem vantagem demonstrada em conforto.

Latência (execuções sequenciais, máquina não dedicada, `OMP_NUM_THREADS=2`, 120 s, semente 2): decisão total ≈116 ms (none), 117 ms (cv), 135 ms (ml). Em ML: features 1,5 ms + previsão 12,7 ms (modelos pontuais 2,5 ms + cone de incerteza 3,5 ms, 6,1 agentes) + planeamento 15 ms; o resto é HTTP. O valor anterior de ≈380 ms foi medido com 3 execuções em paralelo. Por modelo e agente: <0,1 ms.
