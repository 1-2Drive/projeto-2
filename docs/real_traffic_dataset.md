# Dataset real de tráfego: METR-LA

## Fonte
- Velocidades: `metr-la.h5` do espelho HuggingFace `jimmygao3218/METRLA`
  (https://huggingface.co/datasets/jimmygao3218/METRLA/resolve/main/metr-la.h5), 57 MB, sem login.
  Ficheiro original do DCRNN (Li et al., ICLR 2018); o link original do Google Drive requer passos manuais, e o GitHub raw do DCRNN não tem o .h5 (404).
- Coordenadas dos sensores: https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/graph_sensor_locations.csv
- Outros espelhos acessíveis: `witgaw/METR-LA` (parquet em janelas, MIT, inclui `distances.csv`, `adj_mx.npy`), `THULab/METR-LA`. PEMS-BAY não foi descarregado (não necessário).
- Licença: dados originais do LA County (Caltrans/PeMS-like, via DCRNN, MIT no código do DCRNN); o espelho `witgaw` declara MIT. Uso académico/investigação; confirmar condições da fonte original antes de redistribuir. `data/raw/` está no `.gitignore` (nada é commitado).
- Guardado em `data/raw/traffic/` (`metr-la.h5`, `sensor_locations.csv`).

## Conteúdo
- 207 sensores de loops em autoestradas de Los Angeles; 34 272 passos de 5 min (2012-03-01 → 2012-06-27, ~4 meses), sem lacunas nem duplicados no índice.
- Matriz (34272 × 207), float64, **velocidade em mph** (máx 70; ×1.609 → km/h). Ler com `h5py` (`df/axis1` = ns epoch, `df/axis0` = ids, `df/block0_values`); `pd.read_hdf` falha com pandas 3 neste ficheiro.
- Sensores: `index, sensor_id, latitude, longitude` (207 linhas).

## Qualidade
- **0 = leitura em falta** (8,1 % dos valores; todos os sensores têm algum zero, máx. 20 % num sensor; mais frequente de madrugada, ~10 % vs ~4 % ao fim da tarde). Sem NaN.
- Velocidade capada a 70 mph (limite do sensor/pré-processamento); percentil 99,9 = 70.
- 4 sensores com valor constante ≥ 2 h (possíveis sensores presos).
- Só autoestrada: não representa tráfego urbano; serve para validar a metodologia "prever velocidade da aresta".
- Sem informação de eventos/meteorologia; 2012.

## Pré-processamento proposto (implementado no script)
1. 0 → NaN; interpolar lacunas ≤ 1 h; restantes preenchidas com média global (só nas entradas).
2. Features: 12 lags (1 h), média dos lags, tendência 15 min, sin/cos hora do dia, dia da semana, média histórica (sensor, fim-de-semana, hora) calculada só no treino, média do sensor.
3. Alvo = velocidade real em t+15/t+30 min; avaliação só onde alvo e último valor são leituras reais.
4. Split cronológico 70/10/20 (treino mar–mai, teste ~jun); treino subamostrado a cada 3 passos.

## Reprodução
```
.venv/bin/pip install h5py
OMP_NUM_THREADS=2 .venv/bin/python scripts/real_traffic_baseline.py   # ~80 s
```
Resultados: `docs/real_traffic_results.json`.

## Resultados (teste, km/h)
| Horizonte | Modelo | MAE | RMSE | R² |
|---|---|---|---|---|
| +15 min | Persistência | 5.57 | 10.15 | 0.786 |
| | Média histórica | 7.09 | 12.95 | 0.651 |
| | HistGB | 4.79 | 8.70 | 0.843 |
| +30 min | Persistência | 6.67 | 12.74 | 0.663 |
| | Média histórica | 7.08 | 12.93 | 0.652 |
| | HistGB | 5.51 | 10.20 | 0.784 |

HistGB vs persistência: MAE −14,0 % (+15) e −17,4 % (+30). Um modelo global (todos os sensores juntos), sem informação espacial dos vizinhos (adjacência) — margem para melhoria com features de sensores vizinhos.

## Validação em 2026 (PeMS) e modo ao vivo
`scripts/validate_pems_2026.py` descarrega os ficheiros públicos `station_5min` do PeMS D7 (1/11–9/12/2026) para os mesmos 207 detetores,
pré-processa como o METR-LA e avalia só nas leituras reais (24 sensores bem medidos, teste 25/11–9/12). Resultados em
`data/processed/pems2026_validation.json`:

| +15 min | MAE (km/h) | Congestionado |
|---|---|---|
| HistGB de 2012 | 5.50 | 14.3 |
| HistGB retreinado em 2026 | 3.32 | 6.3 |
| Persistência | 3.27 | 6.2 |
| Média histórica 2012 / 2026 | 12.90 / 6.81 | |

O modelo de 2012 degrada-se em 2026; retreinado, iguala a persistência. Esse modelo (`data/processed/pems2026_models.joblib`, não versionado)
prevê no modo ao vivo da Trip, que usa o feed PeMS de 5 min e os incidentes CHP (QuickMap) em tempo real.

