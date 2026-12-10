# Inspeção do Dataset: Waymo Open Motion (Predict-to-Plan)

Este painel apresenta a estrutura, contratos de dados, estatísticas e amostras reais do dataset processado utilizado no projeto.

## 1. Visão Geral dos Ficheiros Gerados

| Ficheiro | Amostras | Cenários Únicos | Dimensão | Finalidade |
| :--- | :---: | :---: | :---: | :--- |
| `data/processed/train.csv` | **8,767** | 292 | 7.3 MB | Afinação por cenário e treino dos modelos |
| `data/processed/val.csv` | **2,467** | 73 | 2.0 MB | Treino final e validação cruzada, em conjunto com o treino |
| `data/processed/test.csv` | **3,610** | 122 | 3.0 MB | Avaliação cega e métricas finais |
| `data/processed/predict_to_plan_samples.csv` | **14,844** | 487 | 4.5 MB | Dataset total consolidado |

O comando `python scripts/run_predict_to_plan.py` usa as três partições fixas e verifica que os IDs de cenário são exclusivos de cada uma. A afinação corre em `train.csv`, o treino final usa `train.csv` e `val.csv`, e a avaliação final usa `test.csv`. As partições derivam de `predict_to_plan_samples.csv` (14 844 amostras, 487 cenas) com `python scripts/make_splits.py` (teste 25 % das cenas, semente 42; validação 20 % do resto), pelo que somam exatamente o ficheiro de amostras. Para avaliar outras partições já preparadas, usar `--splits-dir CAMINHO`.

Os CSV versionados contêm alvos históricos a 5 s. Para reconstruir esses alvos com os TFRecords de origem, preservando as linhas e as partições, indicar os ficheiros que cobrem todos os cenários:

```bash
python scripts/refresh_5s_targets.py --files 'training*' 'validation*' --out-dir /tmp/predict-to-plan-refreshed
python scripts/run_predict_to_plan.py --splits-dir /tmp/predict-to-plan-refreshed
```

Uma observação em falta aos 5 s produz um alvo vazio. O manifesto regista os ficheiros de origem e o número de alvos observados de cada partição.

## 2. Dicionário de Colunas e Contratos Formais

O dataset contém **44 colunas** divididas em 4 grupos funcionais rigorosos:

### A. Metadados e Rastreabilidade (Excluídos de X)
- `scenario_id`: Identificador único do episódio (20 segundos a 10 Hz)
- `track_id`: Identificador do veículo/obstáculo dentro do cenário
- `object_type`: Tipo de agente (1 = Veículo, 2 = Peão, 3 = Ciclista)
- `current_time_step`: Passo temporal de referência no cenário

### B. Coordenadas Globais (Excluídas de X para garantir invariância espacial)
- `ego_x`, `ego_y`, `ego_heading`, `ego_speed`: Estado cinemático absoluto do veículo ego
- `agent_x`, `agent_y`, `agent_vx`, `agent_vy`, `agent_speed`, `agent_heading`: Estado do obstáculo

### C. Vetor de Características Relativas (X in R^21)
- `rel_x`, `rel_y`: Posição relativa do obstáculo no referencial do ego
- `rel_vx`, `rel_vy`: Velocidades relativas
- `distance_to_ego`: Distância euclidiana instantânea
- `closing_speed`: Taxa de aproximação ao longo da linha de visão
- `ttc`: Time-To-Collision vetorial (em segundos; 99.0 se a divergir)
- `azimuth_angle`: Ângulo azimutal no referencial frontal do ego
- `longitudinal_gap`, `lateral_gap`: Separação nos eixos de Frenet
- `past_dx_1s`, `past_dy_1s`, `past_speed_mean`, `past_heading_change`, `yaw_rate_1s`, `agent_accel_est`: Histórico inercial recente

### D. Targets de Predição (Y)
- `future_dx_1s`, `future_dy_1s`: Deslocamento a 1.0 segundo
- `future_dx_3s`, `future_dy_3s`: Deslocamento a 3.0 segundos (horizonte principal)
- `future_dx_5s`, `future_dy_5s`: Deslocamento a 5.0 segundos
- `maneuver_class`: Classe de manobra tática (STRAIGHT, TURN_LEFT, TURN_RIGHT, DECELERATING, ACCELERATING)

## 3. Distribuição das Classes de Manobra (Treino)
| Classe de Manobra | Contagem de Amostras | Percentagem |
| :--- | :---: | :---: |
| `STRAIGHT` | 2,283 | 53.5% |
| `DECELERATING` | 650 | 15.2% |
| `ACCELERATING` | 608 | 14.2% |
| `TURN_LEFT` | 400 | 9.4% |
| `TURN_RIGHT` | 326 | 7.6% |

## 4. Amostra Real dos Dados (Primeiras 5 Linhas de `train.csv`)

| scenario_id | track_id | agent_speed | distance_to_ego | closing_speed | ttc | future_dx_3s | future_dy_3s | maneuver_class |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 28fe360951cf98d6 | 0 | 1.45 | 13.08 | 0.48 | 26.99 | 6.79 | 6.51 | TURN_RIGHT |
| 28fe360951cf98d6 | 1 | 4.44 | 40.49 | -0.80 | 99.00 | -18.38 | 1.64 | TURN_LEFT |
| 28fe360951cf98d6 | 0 | 2.84 | 13.64 | -1.17 | 99.00 | 10.26 | 5.74 | TURN_RIGHT |
| 28fe360951cf98d6 | 1 | 5.23 | 41.52 | -1.62 | 99.00 | -22.09 | 1.27 | ACCELERATING |
| 28fe360951cf98d6 | 0 | 3.55 | 15.26 | -2.03 | 99.00 | 13.84 | 3.50 | TURN_RIGHT |
