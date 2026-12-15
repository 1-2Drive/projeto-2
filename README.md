# Predict-to-Plan

Prever com Machine Learning torna a condução autónoma mais segura, suave e confortável: o veículo
antecipa trajetórias e manobras de outros carros, peões e semáforos a 3–5 s e alimenta com isso um
planeador de velocidade (A* espaço-tempo) que trava e acelera de forma proativa.
Dataset: [Waymo Open Motion Dataset](https://waymo.com/open/) (uso não comercial).

## Componentes

| Parte | Onde | O que faz |
|---|---|---|
| Pré-processamento | `src/preprocessing`, `src/features`, `scripts/preprocess_at_scale.py` | TFRecords → CSV limpo (filtro físico, features cinemáticas, sinais) |
| Modelos ML | `src/models` | HistGB/RF de trajetória (ultraleves, CPU), classificador de manobra, intervalos conformais |
| Planeador | `src/planning` | `SpeedPlanner` (A* espaço-tempo), A* 2D Frenet, avaliação em malha fechada |
| Servidor | `scripts/serve_sandbox.py`, `src/sandbox` | FastAPI: treina os modelos no arranque e responde a `POST /decide` |
| Trip (Waze) | `src/routing`, `web/src/app/trip` | Condução numa autoestrada contínua de LA com o mapa real (OSM/MapLibre): repete o METR-LA (207 sensores, 2012), HistGB prevê a velocidade a +15 min, A* com penalização dá rotas alternativas e propõe desvios; o ego 3D é conduzido pelos modelos Waymo (mudanças de faixa, rampas com fluxo PeMS). Modo **ao vivo** ("Now"): velocidades PeMS atuais + incidentes CHP, previsão pelo modelo retreinado em 2026. Sem dados sintéticos (`docs/real_traffic_dataset.md`) |
| UI 3D | `web/` | Angular + Three.js; o ego conduz com as decisões do servidor |
| Artigo | `artigo_final/`, `docs/` | Relatório e documentação |

Os modelos são treinados a partir de `data/processed/predict_to_plan_samples.csv` (divisão por
cenário, afinação por validação cruzada, calibração dos intervalos). Nada é fixo no código.
Os TFRecords originais nunca são alterados (só lidos).

## Dados

- **Tráfego real de LA (modo Trip)**, versionado em `data/raw/traffic/`: METR-LA 2012
  (`metr-la.h5`, `adj_mx.pkl`, `sensor_locations.csv`, 207 sensores) e PeMS D7 de 2026
  (`pems_d7_2026/`, ficheiros diários públicos da Caltrans).
- **Waymo Open Motion Dataset (modo City e modelos)**: os 14 TFRecords usados (`training.tfrecord-00000..00009`,
  `training_20s.tfrecord-00000..00001`, `testing.tfrecord-00000`, `validation.tfrecord-00000`, ~4,9 GB) não estão
  no repositório, porque a licença da Waymo não permite redistribuí-los e cada ficheiro excede o limite do GitHub.
  Descarregar em <https://waymo.com/open/download/> (conta Google + aceitar a licença) e apontar `WAYMO_DATA_DIR`
  para a pasta. As amostras já extraídas para treino (`data/processed/*_samples.csv`, `train/val/test.csv`) estão versionadas.

## Como correr

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
export WAYMO_DATA_DIR=/caminho/para/tfrecords

.venv/bin/python scripts/run_e2e.py                     # pré-processa, extrai cenas, avalia em malha fechada
.venv/bin/python scripts/run_e2e.py --skip-preprocess   # reutiliza os dados já processados

.venv/bin/python scripts/serve_sandbox.py               # servidor em :8770
cd web && npm install && npm start                      # UI em http://localhost:4200
```

Validação do modelo de tráfego em dados PeMS de 2026 (descarrega ficheiros públicos, cria o modelo do modo ao vivo):
`PYTHONPATH=. .venv/bin/python scripts/validate_pems_2026.py`. `PTP_NO_LIVE=1` desliga o modo ao vivo no servidor.

Testes: `.venv/bin/pytest` e `cd web && npm test`. Verificação headless da simulação
(com o servidor a correr): `cd web && node --no-warnings scripts/sandbox-loop.mjs --seconds 300 --source ml --seed 1`.
Para guardar os tempos, as manobras e as infrações da City, acrescentar
`--output ../reports/city/minha-execucao.json --strict`. O modo `--strict` devolve um código de erro
se detetar um contacto, uma infração de vermelho ou STOP, falhas nos pedidos de decisão ou nenhuma passagem concluída.
Os casos `--case stop-left` e `--case red-right` reproduzem manobras em cruzamentos sem outros agentes.
Os resultados da comparação estão em [reports/city/README.md](reports/city/README.md).

## Resultados validados

Avaliação em malha fechada (191 episódios):

| Fonte de previsão | Colisões | Travagens fortes | Jerk (m/s³) |
|---|---|---|---|
| Sem previsão | 3,66 % | 4,55 | 0,92 |
| Velocidade constante (CV) | 1,57 % | 0,99 | 0,81 |
| ML (HistGB) | 1,05 % | 1,15 | 0,78 |
| Oráculo | 0 % | 0,47 | 0,62 |

Prever é claramente melhor do que não prever. ML vs CV é uma melhoria pequena e **não
estatisticamente significativa** com esta amostra.

Simulação 3D headless (300 s, seeds 1, 5, 6, 7): depois de verificar o plano nas posições exatas
(ver `docs/servidor_sandbox.md`), 0 colisões com ML e com CV; antes eram 3 em 4 seeds (ML) e 4 em
4 (CV), todas por avanço lento contra uma fila parada. Uma seed de CV passou um semáforo vermelho.

## Limitações conhecidas

- Trip: só 23 dos 207 sensores METR-LA têm leituras reais no PeMS atual (os restantes são imputados pelo PeMS); os incidentes CHP só existem ao vivo e não penalizam o planeador; as poupanças dos desvios são de poucos minutos.

- `data/processed/train|val|test.csv` não são derivados do `predict_to_plan_samples.csv` atual
  (versões diferentes do pré-processamento): o servidor usa o segundo e `run_predict_to_plan.py` os primeiros.
- Amostras pequenas: as diferenças ML vs CV estão dentro dos intervalos de confiança.
