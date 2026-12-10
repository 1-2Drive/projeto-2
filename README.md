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
| Trip (Waze) | `src/routing`, `web/src/app/trip` | Repete o METR-LA real (207 sensores de Los Angeles): HistGB prevê a velocidade a +15 min, A* com penalização gera rotas alternativas e propõe desvios; cartão "Model & planner" na UI. Sem dados sintéticos (`docs/real_traffic_dataset.md`). Limites: LA 2012, arestas em linha reta, ofertas de desvio raras |
| UI 3D | `web/` | Angular + Three.js; o ego conduz com as decisões do servidor |
| Artigo | `artigo_final/`, `docs/` | Relatório e documentação |

Os modelos são treinados a partir de `data/processed/predict_to_plan_samples.csv` (divisão por
cenário, afinação por validação cruzada, calibração dos intervalos). Nada é fixo no código.
Os TFRecords originais nunca são alterados (só lidos).

## Como correr

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
export WAYMO_DATA_DIR=/caminho/para/tfrecords

.venv/bin/python scripts/run_e2e.py                     # pré-processa, extrai cenas, avalia em malha fechada
.venv/bin/python scripts/run_e2e.py --skip-preprocess   # reutiliza os dados já processados

.venv/bin/python scripts/serve_sandbox.py               # servidor em :8770
cd web && npm install && npm start                      # UI em http://localhost:4200
```

Testes: `.venv/bin/pytest` e `cd web && npm test`. Verificação headless da simulação
(com o servidor a correr): `cd web && node --no-warnings scripts/sandbox-loop.mjs --seconds 300 --source ml --seed 1`.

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

- `data/processed/train|val|test.csv` não são derivados do `predict_to_plan_samples.csv` atual
  (versões diferentes do pré-processamento): o servidor usa o segundo e `run_predict_to_plan.py` os primeiros.
- Amostras pequenas: as diferenças ML vs CV estão dentro dos intervalos de confiança.
