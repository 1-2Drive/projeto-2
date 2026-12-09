# Servidor de decisão do sandbox

Servidor HTTP local que decide como o ego do sandbox conduz. Recebe uma observação (o último segundo de todos os utilizadores da estrada à volta do ego e a rota à frente) e devolve um plano de velocidade para os próximos 3 s, com as previsões que usou. Usa o código do benchmark sem o reescrever:
- as variáveis do `SequenceExtractor` e do `PandasFeaturePipeline`;
- o HistGB afinado e o intervalo calibrado ([modelos_previsao.md](modelos_previsao.md));
- o `AStarTrajectoryPlanner`.

Quem o chama é a UI Angular ([ui_angular.md](ui_angular.md)) ou o `web/scripts/sandbox-loop.mjs`.

## Como correr

```bash
.venv/bin/python scripts/serve_sandbox.py              # http://127.0.0.1:8770
.venv/bin/python scripts/serve_sandbox.py --port 8771  # outra porta (a UI escolhe-a com ?server=)
pytest tests/test_sandbox.py
```

Ao arrancar, o servidor treina os modelos com o `data/processed/predict_to_plan_samples.csv` (~20 s, `train_benchmark_models` em `src/models/benchmark_models.py`):
- divide as amostras por cenário, 75 % para treino e 25 % para teste;
- afina o HistGB no treino;
- treina o intervalo de 80 % em 80 % das cenas de treino e calibra-o nos outros 20 %.

Os modelos ficam em memória e não são guardados em disco: cada arranque volta a treiná-los, com o mesmo resultado (sementes fixas).

Usa FastAPI e uvicorn (no `requirements.txt`). Só escuta em `127.0.0.1`, com CORS aberto para a app Angular, que corre noutra porta. O terminal só mostra os erros, não uma linha por pedido.

## Rotas

| Rota | Resposta |
|---|---|
| `GET /health` | `{"ok": true, "model": "Tuned Gradient Boosting (…)", "samples": 14844, "params": {…}}`: o modelo, o número de amostras de treino e os hiperparâmetros escolhidos |
| `POST /decide` | A decisão para uma observação (formatos abaixo) |
| `GET /docs`, `GET /redoc` | Documentação interativa gerada pelo FastAPI |
| `GET /openapi.json` | A especificação OpenAPI |

| Código | Quando |
|---|---|
| 200 | Decisão calculada |
| 400 | O corpo não é um objeto JSON, ou a observação é inválida (falta um campo, o histórico não tem 11 entradas, o ego não tem estado presente, o caminho tem menos de 2 pontos, um agente usa o id 0). Corpo: `{"error": "…"}` |
| 500 | Erro inesperado. O traceback aparece no terminal do servidor |

O servidor calcula **uma decisão de cada vez** (um `threading.Lock`), porque os modelos são partilhados entre pedidos. A UI também só tem um pedido pendente de cada vez.

## Observação (`POST /decide`)

Coordenadas em metros, no referencial do mapa (x para leste, y para norte). Direções em radianos, no sentido contrário ao dos ponteiros do relógio a partir de +x.

```json
{
  "ego": {"length": 4.9, "width": 2.0, "history": [[x, y, vx, vy, heading], …]},
  "agents": [
    {"id": 7, "type": "VEHICLE", "length": 4.06, "width": 1.73, "history": [[x, y, vx, vy, heading], null, …]}
  ],
  "path": [[x, y], …],
  "max_speed": 13.9,
  "stop_s": 24.0,
  "stop_reason": "red",
  "source": "ml",
  "signals": [{"x": 31.8, "y": -8.5, "heading": 1.57, "state": "STOP"}, …]
}
```

| Campo | Significado |
|---|---|
| `ego.history`, `agents[].history` | 11 entradas a 10 Hz (1 s de histórico e o presente), da mais antiga para a mais recente. `null` quando o objeto não foi observado nesse passo |
| `agents[].type` | `VEHICLE`, `PEDESTRIAN`, `CYCLIST` ou `OTHER` |
| `agents[].id` | Inteiro diferente de 0 (o 0 é o ego) |
| `length`, `width` | Dimensões da caixa (por omissão: ego 5,1 × 2,0 m, agentes 4,5 × 1,9 m) |
| `path` | Caminho de referência do A\* a partir do ego (a UI manda 61 pontos, 1 por metro) |
| `max_speed` | Limite de velocidade (m/s; por omissão 12,5) |
| `stop_s` | Distância ao longo do caminho, a partir do centro do ego, da linha onde a frente do ego tem de parar. `null` se não houver |
| `stop_reason` | Só informativo, para a UI (o servidor ignora-o) |
| `source` | `ml`: o modelo para os veículos que aceita. `cv`: velocidade constante para todos |
| `signals` | Opcional. Os semáforos à volta: a linha de paragem de cada faixa controlada (`x`, `y`), a direção da faixa nesse ponto (`heading`) e o estado (`STOP`, `CAUTION`, `GO` ou `UNKNOWN`). Servem para as variáveis de semáforo dos veículos (ver [modelos_previsao.md](modelos_previsao.md)). A UI manda os que estão a menos de 140 m do ego. Sem este campo, nenhum veículo tem semáforo à frente |

## Decisão

```json
{
  "plan": [{"k": 0, "s": 0.0, "v": 10.0, "a": 0.0, "x": …, "y": …}, …],
  "predictions": {"7": {"source": "ml", "points": [[x, y], …]}},
  "uncertainty": {"7": {"heading": 1.57, "1s": {"fwd": [lo, hi], "lat": [lo, hi]}, "3s": {…}}},
  "min_distance": 6.42,
  "clearance_violation": false,
  "ml_agents": 3,
  "expansions": 4210,
  "timing_ms": {"features": 1.9, "predict": 41.8, "plan": 210.3}
}
```

| Campo | Significado |
|---|---|
| `plan` | 31 pontos (0 a 3 s, a cada 0,1 s): passo `k`, distância ao longo do caminho `s`, velocidade `v`, aceleração `a` e posição `x`, `y` |
| `predictions` | Por agente com estado presente: a fonte usada (`ml` ou `cv`) e 31 pontos previstos |
| `uncertainty` | Só para os agentes com ML: o intervalo de 80 % a 1 e 3 s, para a frente (`fwd`) e para o lado (`lat`), no referencial do agente (deslocamento a partir da posição atual) |
| `min_distance` | A menor distância prevista entre o centro do ego e o de um agente ao longo do plano (sem a linha de paragem). `null` sem agentes |
| `clearance_violation` | `min_distance` abaixo de 3,5 m |
| `ml_agents` | Quantos agentes usaram o modelo |
| `expansions` | Nós expandidos pelo A\* |
| `timing_ms` | Tempo de cada fase no servidor |

## Como decide (`src/sandbox/live_decision.py`)

1. **Observação → cenário Waymo (`observation_to_scenario`).** Monta um `scenario_pb2.Scenario` com 11 passos. O ego é o track 0 e o presente é o passo 10. Cada semáforo vira o que a Waymo grava: uma faixa curta no mapa (10 m, em linha reta na direção da faixa, pela linha de paragem) e o seu estado em cada passo (o presente, repetido no segundo de histórico).
2. **Variáveis (`live_samples`).** Corre o `SequenceExtractor.samples_at(..., require_future=False)` e o `add_vectorized_kinematic_features`, o mesmo código do treino. Com `live_extractor()`, só os veículos a ≥ 1 m/s e a menos de 50 m, com o histórico completo, dão uma linha.
3. **Previsões (`predict_obstacles`).** Todos os agentes começam com velocidade constante (31 pontos). Com `source: "ml"`, os veículos do passo 2 passam a ter a trajetória do HistGB (dois segmentos retos pelas previsões a 1 e 3 s, `build_obstacle_predictions`) e o intervalo do `QuantileTrajectoryPredictor`.
4. **Plano (`plan_route`).** O A\* procura o perfil de velocidade ao longo do `path`. Só entram os obstáculos cuja trajetória prevista passa a menos de 6,5 m do caminho (`obstacles_near_path`); os outros nunca podem tocar no ego e o plano é o mesmo. A linha de paragem entra como um obstáculo parado, fino (0,2 m) e mais largo do que a estrada (9 m).

### Diferenças para o A\* do benchmark

O planeador é a mesma classe, `AStarTrajectoryPlanner`. Os valores por omissão reproduzem o benchmark publicado; o sandbox liga estas opções:

| Opção | Benchmark | Sandbox | Porquê |
|---|---|---|---|
| `state_resolution` (s, v) | (0,5 m; 0,5 m/s) | (0,5 m; 0,1 m/s) | Com 0,5 m/s, um passo de travagem (−0,15 ou −0,3 m/s) cai na mesma célula do estado sem travagem e perde-se: o plano não consegue parar |
| `max_expansions` | 3 000 | 20 000 | A grelha mais fina tem mais estados |
| `w_speed` | 0 | 0,3 | Sem um custo por andar abaixo do limite, o plano mais barato mantém a velocidade inicial (um ego parado nunca arranca) |
| `terminal_braking` | desligado | ligado | O último estado do plano tem de conseguir parar antes dos obstáculos, a travar a fundo |
| Colisão | círculo de 3,5 m entre centros | caixas orientadas, com 0,5 m de margem de cada lado | O círculo deixa dois carros da mesma faixa sobreporem-se e trata um carro na faixa ao lado como livre por 0,1 m |

As restantes definições são as do benchmark: horizonte de 3 s a 10 Hz, acelerações de −3, −1,5, 0 e +1,5 m/s², e colisão como custo (1000), não como proibição.

## Desempenho

O tempo de cada decisão é quase todo do A\*:
- variáveis: ~2 ms;
- previsão: 25 a 65 ms;
- plano: de ~100 ms a mais de 1 s, conforme o número de obstáculos perto do caminho e a linha de paragem.

A UI mostra o tempo de cada decisão no painel "Planning". Um plano deixa de ser seguido 1,5 s (de tempo simulado) depois de ter sido pedido. Se a decisão seguinte demorar mais do que isso, o ego conduz com o IDM até ela chegar.

## Testes (`tests/test_sandbox.py`)

- As variáveis ao vivo são iguais às do extrator no mesmo histórico, incluindo o veículo da frente e um vermelho à frente de dois veículos (gravado como a Waymo o grava, de um lado, e enviado em `signals`, do outro).
- Um buraco no histórico, os veículos parados e os peões ficam com velocidade constante.
- Os veículos em movimento têm a trajetória ML e o intervalo, e o modo `cv` desliga-os.
- O plano para antes da linha e respeita o limite de velocidade.
- A decisão é JSON válido e a observação é validada (o ego é o track 0, os históricos têm 11 entradas).
- O filtro dos obstáculos longe do caminho não muda o plano.
- Um carro na faixa ao lado não bloqueia, e um carro à frente é seguido com distância.
- O servidor HTTP responde a `/health` e a `/decide`, com CORS, e dá 400 para observações inválidas e para corpos que não são JSON.

## Verificação do plano nas posições exatas

A pesquisa do `SpeedPlanner` usa uma grelha de 0,5 m. Um ego a avançar menos de uma célula contra um carro cuja caixa real já está a centímetros não vê o toque, e o plano "rastejava" até colidir. Depois da pesquisa, `plan_route` verifica o plano nas posições exatas contra as caixas reais dos obstáculos à frente e, se houver sobreposição, substitui-o por uma travagem máxima (`emergency_deceleration`). Teste: `test_a_creeping_ego_with_a_centimetre_to_the_car_ahead_brakes_to_a_stop`.

Efeito no loop headless de 300 s (seeds 1, 5, 6, 7): colisões ML 3→0 e CV 4→0.

## Limitações

- O `/docs` não descreve a observação nem a decisão campo a campo: o `/decide` aceita um objeto JSON genérico e a validação é feita no `live_decision.py`. Os formatos estão só neste documento e no topo de `live_decision.py`.
- O modelo treina a cada arranque. Mudar o CSV muda o modelo sem aviso, para além do `/health`. Por exemplo, as variáveis de semáforo só entram no modelo depois de reiniciar o servidor com o CSV que as tem.
- Os semáforos do sandbox são os da cidade sintética: a linha de paragem é o fim de cada faixa que chega a um cruzamento, e os estados mudam por ciclos fixos.
- Uma só decisão de cada vez: não serve vários clientes em simultâneo sem esperas.
- A previsão ML só cobre veículos em movimento. Peões, ciclistas e carros parados usam velocidade constante.
- O plano é só de velocidade ao longo da rota: o ego não muda de faixa nem se desvia.
- O defeito da grelha de estados (a travagem perde-se) continua no benchmark do artigo. O sandbox evita-o com a grelha mais fina, mas aplicar a correção ao benchmark muda a tabela 4 e o artigo.

## POST /pedestrians

Recebe a observação (agentes, `crosswalks`, `lanes`) e devolve `{id: {p_cross, uses_crosswalk, target}}` dos modelos de peões (`src/sandbox/pedestrians.py`). Os modelos são treinados no arranque a partir de `data/processed/pedestrian_samples.csv` (`scripts/preprocess_pedestrians.py`). Dica: em macOS com muitos cores, arrancar com `OMP_NUM_THREADS=2` (a inferência de lotes pequenos fica ~5x mais rápida).
