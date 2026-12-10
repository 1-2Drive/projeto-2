# Modelos de previsão de trajetória

Os modelos que preveem para onde vão os outros veículos, usados pelo planeador A\*: como se extraem as amostras dos dados da Waymo, que variáveis entram no modelo, que modelos existem, como se afinam e avaliam, e o intervalo de incerteza (o "cone" da UI 3D). Os resultados estão em [predict_to_plan_results.md](predict_to_plan_results.md). O planeador em ciclo fechado está em [planeador_ciclo_fechado.md](planeador_ciclo_fechado.md).

## Como correr

```bash
python scripts/preprocess_at_scale.py          # TFRecords -> data/processed/predict_to_plan_samples.csv
python scripts/add_signal_features.py          # acrescenta as variáveis de semáforo a uma tabela existente
python scripts/evaluate_signal_features.py     # o HistGB com e sem semáforos, no mesmo teste
python scripts/run_predict_to_plan.py          # benchmark completo nas partições fixas train/val/test
python scripts/compare_alternative_models.py   # ridge, k-vizinhos e SVR com a mesma representação; curva de aprendizagem
pytest tests/test_predict_to_plan.py tests/test_prediction_threads.py
```

O `run_predict_to_plan.py`:
- lê `train.csv`, `val.csv` e `test.csv` de `data/processed/` (ou de `--splits-dir`) e confirma que nenhum cenário aparece em duas partições;
- afina o HistGB em `train.csv` e treina os modelos finais em `train.csv` + `val.csv`;
- avalia em `test.csv` e reescreve o [predict_to_plan_results.md](predict_to_plan_results.md) e a figura `reports/figures/predict_to_plan_benchmark.png`.

Os alvos a 5 s dos CSV versionados podem ser reconstruídos a partir dos TFRecords com o `scripts/refresh_5s_targets.py`. As instruções estão no [dataset_inspection.md](dataset_inspection.md).

## Módulos

| Ficheiro | O que faz |
|---|---|
| `src/preprocessing/sequence_extractor.py` | `SequenceExtractor`: transforma um cenário Waymo em amostras, uma por veículo e por instante |
| `src/features/pandas_feature_pipeline.py` | `PandasFeaturePipeline`: limpeza, variáveis derivadas, mudança para o referencial do veículo, etiquetas de manobra e divisão por cenário |
| `src/models/trajectory_predictor.py` | Os preditores (físicos e aprendidos), o intervalo de incerteza, a afinação, a validação cruzada, as métricas e o classificador de manobras |
| `src/models/benchmark_models.py` | `train_benchmark_models`: treina o HistGB afinado e o intervalo calibrado de uma só vez, para o servidor do sandbox e para o exportador da UI |
| `src/planning/predictions.py` | Usa um modelo treinado no ciclo fechado (`LearnedPrediction`) e calcula as variáveis no momento (`scene_features`) |
| `src/planning/benchmark_planning.py` | Transforma as previsões a 1 e 3 s numa trajetória de 31 pontos para o A\* do benchmark (`build_obstacle_predictions`) |

## Amostras

Cada amostra é **um veículo num instante**. Para cada instante amostrado de um cenário (de 10 em 10 passos, ou seja, 1 s), o `SequenceExtractor` percorre todos os veículos à volta do carro autónomo (o ego, "SDC" na Waymo). Fica com os que cumprem estas condições:

- são veículos (`object_type == 1`); peões e ciclistas ficam de fora;
- estão a mais de 1 m e a menos da distância máxima do ego;
- andam pelo menos à velocidade mínima (os parados ficam de fora);
- foram observados em todos os 10 passos anteriores (1 s de histórico a 10 Hz);
- foram observados 1 s e 3 s depois (para haver alvo). O alvo a 5 s fica vazio (NaN) quando o veículo já não é observado: nunca é extrapolado.

Com `samples_at(..., require_future=False)` também ficam os veículos sem futuro gravado, com os alvos a NaN. É assim que o servidor do sandbox calcula as variáveis ao vivo, com o mesmo código do treino.

As definições usadas não são todas iguais:

| Onde | Distância máxima | Velocidade mínima |
|---|---|---|
| `preprocess_at_scale.py` | 55 m | 0,5 m/s |
| `live_extractor()` do sandbox (`src/sandbox/live_decision.py`) | 50 m | 1,0 m/s |
| `FeatureSettings` do ciclo fechado (`src/planning/predictions.py`) | 55 m | 0,5 m/s |

### Ficheiros de dados

| Ficheiro | Amostras | Cenários | Usado por |
|---|---|---|---|
| `data/processed/train.csv`, `val.csv`, `test.csv` | 4 267 / 1 075 / 800 | 124 / 27 / 27 | `run_predict_to_plan.py` (benchmark e artigo) |
| `data/processed/predict_to_plan_samples.csv` | 14 844 | 487 (do shard `training.tfrecord-00000-of-01000`) | `benchmark_models.py`: servidor do sandbox e exportador da UI |

As três partições fixas **não têm** as colunas do veículo da frente (`lead_gap`, `lead_speed`, `lead_closing_speed`) nem as do semáforo (`signal_*`). O `add_agent_frame_features` avisa e preenche-as: sem ninguém à frente e sem semáforo.
- **Veículo da frente:** as colunas preenchidas entram no modelo, mas são constantes, por isso o modelo não pode usar o veículo da frente nessas partições.
- **Semáforo:** os modelos só usam as variáveis de semáforo quando a tabela de treino as tem (`PandasFeaturePipeline.agent_frame_feature_cols`). Nas partições fixas, as variáveis ficam exatamente as de antes e os resultados do benchmark não mudam. Mesmo constantes, quatro colunas a mais mudariam as escolhas aleatórias da floresta aleatória e da árvore de decisão.

O `predict_to_plan_samples.csv` tem as colunas de semáforo, acrescentadas pelo `add_signal_features.py` sem extrair as amostras outra vez. O script procura cada linha no shard por `(scenario_id, track_id, current_time_step)` e confirma a posição. As outras colunas ficaram iguais.

## Variáveis do modelo

As posições e direções absolutas (`ego_x`, `agent_x`, `agent_heading`, ...) **nunca** entram no modelo. Servem só para mudar de referencial. Assim, o modelo não aprende "onde" no mapa as coisas acontecem.

Os modelos atuais usam as 25 variáveis de `AGENT_FRAME_FEATURE_COLS` (21 quando a tabela de treino não tem as de semáforo):

| Grupo | Variáveis | Significado |
|---|---|---|
| Movimento próprio, no referencial do veículo | `agent_speed`, `v_lon`, `v_lat`, `agent_accel_est`, `yaw_rate_1s`, `past_lon_1s`, `past_lat_1s`, `past_speed_mean` | Velocidade para a frente e para o lado, deslocamento no último segundo, variação da direção, e `agent_accel_est` = velocidade atual − velocidade média do último segundo |
| Veículo da frente | `lead_gap`, `lead_speed`, `lead_closing_speed` | O utilizador da estrada mais próximo num corredor de 60 m à frente e ±1,8 m para o lado: distância entre para-choques, velocidade e velocidade de aproximação. Sem ninguém: 100 m, a própria velocidade e 0 |
| Semáforo da faixa | `signal_dist`, `signal_stop`, `signal_caution`, `signal_go` | A linha de paragem do semáforo da própria faixa, à frente: distância ao longo da faixa (m) e o estado (vermelho, amarelo ou verde, incluindo setas e intermitentes). Sem semáforo: 100 m e os três a 0. Com estado desconhecido: a distância e os três a 0 (ver "Semáforos") |
| Relação com o ego | `rel_x`, `rel_y`, `rel_vx`, `rel_vy`, `rel_heading`, `distance_to_ego`, `closing_speed`, `ttc`, `azimuth_angle`, `ego_speed` | Posição e velocidade relativas no referencial do ego, velocidade de aproximação, tempo até à colisão (limitado a 99 s) e ângulo |

`FEATURE_COLS` é a primeira versão (velocidades e deslocamentos nos eixos do mapa). Fica para comparar, com `frame="global"`.

### Semáforos

**Como se calculam.** Os dados da Waymo guardam, para cada passo, o estado dos semáforos (`dynamic_map_states`). Cada estado está ligado a uma faixa controlada e a uma linha de paragem (`stop_point`). Para cada veículo, o `SequenceExtractor.signal_features`:
1. mede a direção de cada faixa controlada junto da sua linha de paragem;
2. fica com as linhas que estão na faixa do veículo e à frente dele: mesmo sentido (até 45°), a menos de 1,8 m da linha da faixa (medido no referencial da faixa, para que um pequeno erro de direção do veículo não a tire da faixa), e entre −1 m e 80 m à frente (−1 m porque a frente pode já ter passado a linha);
3. escolhe a mais próxima e devolve a distância e o estado.

Os estados Waymo ficam em três indicadores: `signal_stop` (STOP, ARROW_STOP e FLASHING_STOP), `signal_caution` (CAUTION, ARROW_CAUTION e FLASHING_CAUTION) e `signal_go` (GO e ARROW_GO).

**Nos dados.** No `predict_to_plan_samples.csv`, 31 % das amostras têm um semáforo à frente:

| Estado | Amostras |
| :--- | ---: |
| Vermelho | 2 121 |
| Verde | 1 976 |
| Desconhecido | 308 |
| Amarelo | 190 |

Os carros comportam-se de forma diferente:
- com um vermelho a menos de 30 m, percorrem em 3 s só **54 %** do que a velocidade constante prevê;
- com um verde a menos de 30 m, percorrem **123 %**, porque aceleram;
- sem semáforo, percorrem 102 %.

**O que ganha o modelo** (`evaluate_signal_features.py`: o HistGB afinado como no servidor, com e sem as variáveis, na mesma divisão por cenário de 75 / 25 %; erro final a 3 s, FDE):

| Situação | Amostras de teste | Sem semáforos | Com semáforos | Diferença |
| :--- | ---: | ---: | ---: | ---: |
| Todas | 3 610 | 2,441 m | 2,381 m | −2,5 % |
| Vermelho a menos de 30 m | 202 | 1,799 m | 1,467 m | −18,5 % |
| Vermelho a 30–80 m | 251 | 2,095 m | 1,907 m | −9,0 % |
| Verde a menos de 30 m | 302 | 2,612 m | 2,582 m | −1,1 % |
| Verde a 30–80 m | 196 | 2,203 m | 2,168 m | −1,6 % |
| Sem semáforo | 2 487 | 2,470 m | 2,466 m | −0,2 % |

As duas versões escolhem os mesmos hiperparâmetros. Com mais 5 divisões (sementes 1 a 5, com esses hiperparâmetros):
- perto de vermelhos, o erro desce sempre, entre 10 % e 16 %;
- no total, varia entre +0,2 % e −1,9 %;
- sem semáforo, as diferenças ficam entre −0,4 % e +1,0 %, ou seja, ruído.

## Modelos

Todos os preditores têm o mesmo método: `predict_displacements(df)` devolve, para cada amostra, o deslocamento a 1, 3 e 5 s **nos eixos do mapa** (`{"1s": (N, 2), "3s": ..., "5s": ...}`). O planeador e a avaliação não precisam de saber qual é o modelo.

| Classe | O que faz |
|---|---|
| `ConstantVelocityPredictor` | Mantém a velocidade atual: `v · t` |
| `ConstantAccelerationPredictor` | Estima a aceleração com o último segundo (limitada a ±6 m/s²) e aplica `v · t + ½ a t²` |
| `MLTrajectoryPredictor` | Árvore de decisão, floresta aleatória, k-vizinhos ou HistGradientBoosting (`model_type`) |
| `QuantileTrajectoryPredictor` | Intervalo de 80 % à volta da previsão (ver abaixo) |
| `ManeuverClassifier` | Classifica a manobra a 3 s (ver abaixo) |

### Como o `MLTrajectoryPredictor` aprende

Há duas escolhas de representação, ambas ligadas por omissão:

1. **Referencial do veículo (`frame="agent"`).** As variáveis e os alvos são rodados para os eixos do próprio veículo (para a frente e para a esquerda). Um carro a seguir para norte e outro a seguir para leste passam a ser o mesmo caso.
2. **Correção à velocidade constante (`residual=True`).** O modelo não aprende o deslocamento, aprende a diferença entre o deslocamento real e `v · t`. A física faz a parte fácil e o modelo aprende só os desvios (travar, acelerar, virar). Uma correção de zero dá exatamente a velocidade constante.

É treinado **um modelo por horizonte** (1, 3 e 5 s). Cada um usa só as amostras em que esse alvo existe. Na previsão, soma-se de volta `v · t` e roda-se para os eixos do mapa.

Para lotes pequenos (as decisões ao vivo têm algumas linhas), a previsão corre na thread que a pede, sem o paralelismo do joblib e do OpenMP. Para poucas linhas, esse paralelismo custava mais do que poupava, e às vezes demorava centenas de milissegundos. Os limites e as medições estão nos comentários de `SEQUENTIAL_PREDICTION_UP_TO` e `SINGLE_OPENMP_THREAD_UP_TO`. As previsões são as mesmas.

### Afinação

`tune_trajectory_predictor` faz uma procura aleatória (`RandomizedSearchCV`, 10 combinações no benchmark) dos hiperparâmetros do HistGB ou da floresta. Minimiza o erro absoluto médio da correção a 3 s, com validação cruzada **agrupada por cenário** (`GroupKFold`, 3 partes): as amostras do mesmo cenário nunca ficam dos dois lados. Depois treina a configuração escolhida nos três horizontes.

O modelo do servidor do sandbox, treinado com o `predict_to_plan_samples.csv`, escolheu `learning_rate` 0,05, `max_iter` 100, `max_depth` 8, `min_samples_leaf` 20 e `l2_regularization` 0 (o `GET /health` do servidor mostra-os).

### Intervalo de incerteza (cone)

`QuantileTrajectoryPredictor` dá, para cada veículo, um intervalo do deslocamento a 1 e 3 s, separado para a frente e para o lado, no referencial do veículo. Por omissão vai do percentil 10 ao 90 (80 %).

- **Porque não usar a dispersão das árvores:** no boosting, cada árvore corrige as anteriores, por isso a dispersão entre elas não mede a incerteza.
- **Como funciona:** treina um HistGB com perda quantílica por quantil (inferior e superior), por eixo (frente e lado) e por horizonte (1 e 3 s): 8 modelos, com os hiperparâmetros da afinação. As variáveis e os alvos são os do `MLTrajectoryPredictor`. O intervalo pode ser assimétrico: um carro que pode travar tem mais margem para trás do que para a frente.
- **Calibração conformal (`calibrate`):** os modelos quantílicos ajustam-se demasiado aos dados de treino, por isso os intervalos saem estreitos em cenas novas. Em cenas que o treino não viu, mede-se quanto os intervalos falham. Depois, alarga-se cada um dessa margem (*conformalized quantile regression*, Romano, Patterson e Candès, 2019), para que cerca de 80 % das posições reais caiam dentro em cada eixo. Uma margem negativa estreita o intervalo.
- **Onde é calibrado:**
  - no benchmark: treino em `train.csv`, calibração em `val.csv`, verificação em `test.csv`;
  - no servidor: em 80 % das cenas de treino, com calibração nos outros 20 %.
- **Verificação:** `interval_coverage` dá a percentagem de posições reais dentro do intervalo, por eixo e nos dois ao mesmo tempo. O `run_predict_to_plan.py` imprime-a antes e depois da calibração.

### Classificador de manobras

O `ManeuverClassifier` (floresta aleatória ou HistGB, com classes equilibradas) prevê a manobra a 3 s. As etiquetas vêm do deslocamento real no referencial do veículo (`assign_maneuver_labels`). A primeira condição que se cumprir decide:

| Classe | Condição |
|---|---|
| `TURN_LEFT` | mais de 2 m para a esquerda |
| `TURN_RIGHT` | mais de 2 m para a direita |
| `DECELERATING` | avançou menos de 65 % do que avançaria a velocidade constante |
| `ACCELERATING` | avançou mais de 135 % |
| `STRAIGHT` | nenhuma das anteriores |

O planeador não usa o classificador. Fica no benchmark como comparação.

## Como é avaliado

| Métrica | Definição |
|---|---|
| FDE a 1, 3 e 5 s | Distância média entre a posição prevista e a real nesse horizonte |
| ADE a 3 s | Média dos erros a 1 e 3 s (só nos horizontes previstos, não em cada passo) |
| ADE a 5 s | Média dos erros a 1, 3 e 5 s, nas amostras com alvo a 5 s |
| MAE, RMSE, R² | Sobre todas as componentes de deslocamento; as variantes `_3s` só a 3 s |
| Latência | Tempo de previsão por amostra, com o lote de teste inteiro |
| Validação cruzada | `cross_validate_predictors`: 5 partes agrupadas por cenário em treino + validação; média ± desvio-padrão do FDE |

As métricas a 5 s usam só as amostras em que o veículo foi observado 5 s depois.

### Como o planeador usa as previsões

- **Benchmark e sandbox (`build_obstacle_predictions`):** trajetória de 31 pontos (0 a 3 s, a 10 Hz), com dois segmentos retos que passam pelas previsões a 1 e 3 s. O alvo a 5 s não é usado. Os veículos que o extrator não aceita (parados, peões, ciclistas) usam velocidade constante.
- **Ciclo fechado (`LearnedPrediction`):** interpolação linear entre 0, 1, 3 e 5 s. Depois dos 5 s, o objeto mantém a velocidade do último segmento. As variáveis são calculadas no momento (`scene_features`), a partir da posição do veículo simulado e não da do veículo real. O modelo por omissão é a floresta aleatória.

## O que garante que treino e teste não se misturam

- **Divisão por cenário:** todas as amostras de um cenário ficam do mesmo lado. Isto vale para as partições fixas (o `run_predict_to_plan.py` verifica-o), para a divisão de 75 / 25 % do `benchmark_models.py` (`create_scenario_based_split`), para a afinação e para a validação cruzada (`GroupKFold`).
- **Calibração fora do treino:** o intervalo é calibrado em cenas que os modelos quantílicos não viram.
- **Só o passado nas variáveis:** os alvos (`future_*`) e as colunas de manobra nunca entram no modelo.
- **No ciclo fechado:** a divisão é por local, com uma guarda que para o programa se o mesmo local aparecer dos dois lados (ver [planeador_ciclo_fechado.md](planeador_ciclo_fechado.md)).

## Testes

| Ficheiro | O que verifica |
|---|---|
| `tests/test_predict_to_plan.py` | Extrator, variáveis, preditores, afinação, intervalo e calibração, métricas, partições |
| `tests/test_prediction_threads.py` | As previsões em lotes pequenos (numa só thread) são iguais às com paralelismo |
| `tests/test_signal_features.py` | As regras do semáforo (faixa, sentido, distância, estado), e que os modelos só usam as variáveis de semáforo quando a tabela de treino as tem |
| `tests/test_sandbox.py` | As variáveis calculadas ao vivo são iguais às do extrator no mesmo histórico, com um semáforo |

## Limitações

- Só os veículos em movimento, com 1 s de histórico e perto do ego, têm previsão do modelo. Peões, ciclistas e veículos parados usam velocidade constante.
- Cada veículo é previsto sozinho: o modelo vê o veículo da frente e o ego, mas não prevê as interações entre todos.
- Prevê um único futuro por veículo (com um intervalo à volta), não várias hipóteses ("vira ou segue em frente").
- Do mapa, só usa o semáforo da própria faixa. A geometria das faixas, os limites de velocidade, as passadeiras e os sinais de STOP não entram nas variáveis.
- O semáforo é procurado em linha reta ao longo da direção da faixa controlada. Um veículo a mais de 80 m da linha, ou numa curva antes dela, pode não o encontrar. Quando várias faixas partilham a mesma linha de paragem (em frente e a virar), conta a mais próxima da linha do veículo, que pode não ser a da manobra que ele vai fazer.
- As partições fixas não têm as colunas do veículo da frente nem as do semáforo, por isso o benchmark do `run_predict_to_plan.py` treina sem elas. Para usar os semáforos no benchmark, o `add_signal_features.py --files train.csv val.csv test.csv` acrescenta-as, mas isso muda os resultados do artigo. A tabela de importâncias em [predict_to_plan_results.md](predict_to_plan_results.md) inclui essas colunas, por isso não saiu das partições atuais. Para comparar com o `predict_to_plan_samples.csv`, é preciso extrair as partições outra vez e voltar a correr o benchmark.
- O servidor do sandbox e o benchmark treinam em dados diferentes (`predict_to_plan_samples.csv` contra as partições fixas) e com definições de amostra diferentes (ver a tabela em "Amostras").
- O modo City usa o modelo numa cidade sintética, diferente dos dados da Waymo em que foi treinado. O modo Trip não usa dados sintéticos: repete o METR-LA real (ver `docs/real_traffic_dataset.md`).
