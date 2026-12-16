# Planeador e avaliação em ciclo fechado

Implementa as fases F2 a F7 do antigo `README_BACKEND_PLANEADOR.md`, corrige o algoritmo de pesquisa e traz para o mesmo planeador o que estava no planeador 2D: desvio lateral, comparação de estratégias de pesquisa e afinação de hiperparâmetros. O planeador antigo (`src/planning/astar_planner.py`) e o `run_predict_to_plan.py` não foram alterados.

## Como correr

```bash
python scripts/extract_planning_scenes.py --files 'training*'                 # desenvolvimento a partir de TFRecords de treino
python scripts/evaluate_closed_loop.py --workers 4                            # desenvolvimento: validação cruzada por local
python scripts/evaluate_closed_loop.py --workers 4 --max-lateral-offset 1.5   # com desvio lateral
python scripts/compare_search_strategies.py --max-problems 40                 # as oito estratégias nos mesmos problemas (o idastar e o dfbnb chegam a 15 s por plano)
python scripts/check_planner_evaluation.py                                    # o teste antigo e o novo aplicados ao condutor real
python scripts/rank_prediction_sources.py                                     # ordena as fontes de previsão com AHP + TOPSIS, a partir dos resultados
python scripts/compare_planner_weights.py --workers 4                         # o mesmo teste com vários perfis de pesos (conforto, pressa)
pytest tests/test_speed_planner.py
pytest tests/test_topsis_planner.py -m ""                                     # inclui os testes marcados slow, que o pytest.ini deixa de fora por omissão
```

Teste final, uma só vez, em cenas postas de lado (por exemplo o ficheiro `validation` da Waymo):

```bash
python scripts/extract_planning_scenes.py --files "validation*" --final-test --out-scenes data/processed/test_scenes.pkl --out-samples data/processed/test_samples.csv
python scripts/evaluate_closed_loop.py --test-scenes data/processed/test_scenes.pkl --out data/processed/final_test_results.csv
```

Todos os parâmetros do planeador e da simulação podem ser mudados na linha de comandos (`--horizon`, `--duration`, `--longitudinal-margin`, `--search uniform`, ...). `--help` lista-os.

O horizonte deve ser um múltiplo do passo de decisão na resolução temporal da cena. O intervalo de replaneamento deve caber no horizonte. No fim do episódio, só se executam os passos restantes.

Os ficheiros gerados em `data/processed/` (`planning_scenes.pkl`, `planning_samples.csv`, `closed_loop_results*.csv`) são dados da Waymo e estão no `.gitignore`.

## O que mudou em relação ao planeador antigo

| Antes | Agora |
|---|---|
| Caminho: uma reta de 60 m na direção do carro | O caminho que o veículo real fez na cena |
| "Futuro real": reta entre a posição atual e a de +3 s | Posições reais a cada 0,1 s |
| Colisão: círculo de 3,5 m entre centros, ou caixas de tamanho fixo | Caixas com o comprimento e a largura de cada objeto |
| Só veículos em movimento | Todos os objetos: veículos (parados incluídos), peões, ciclistas |
| Semáforos ignorados | Linha de paragem com vermelho é uma restrição |
| Colisão é um custo (1000) | Colisão é proibida: o estado nem é gerado |
| Heurística não admissível; progresso só na heurística | Custos não negativos e heurística que é um limite inferior: o A* devolve o plano ótimo do problema discretizado |
| Um plano de 3 s executado às cegas | Plano de 5 s, refeito a cada segundo (ciclo fechado) |
| Previsão do modelo: só o ponto a 3 s | Pontos a 1, 3 e 5 s, interpolados |
| Limite de velocidade fixo | Limite da faixa (do mapa), reduzido nas curvas |
| 30 cenas | Todas as cenas, com validação cruzada e intervalos de confiança por local |
| Desvio lateral num planeador à parte, sem limites da estrada | Opção do mesmo planeador (`--max-lateral-offset`), limitada pelas bermas do mapa |
| Dijkstra e gulosa em classes separadas | Opção do mesmo planeador (`--search astar/uniform/greedy/bfs/dfs/weighted_astar/idastar/dfbnb`): só muda a ordem de expansão |
| Afinação de hiperparâmetros com validação cruzada simples | Validação cruzada agrupada por cena (amostras da mesma cena nunca ficam em treino e teste) |

## Módulos

| Ficheiro | O que faz |
|---|---|
| `src/planning/scene_log.py` | `SceneLog`: a cena completa em arrays (posições, dimensões, validade, faixas, semáforos) |
| `src/planning/geometry.py` | Sobreposição de caixas orientadas (teorema do eixo separador) e `ReferencePath` (caminho endereçado pela distância percorrida) |
| `src/planning/speed_planner.py` | `SpeedPlanner`: pesquisa sobre (tempo, distância, velocidade, desvio lateral) com grelha distância-tempo (S-T) |
| `src/planning/topsis_planner.py` | `TopsisPlanner`: gera perfis de velocidade, põe de parte os que violam as restrições do `SpeedPlanner` e escolhe um com TOPSIS |
| `src/planning/predictions.py` | As quatro fontes de previsão (nenhuma, velocidade constante, modelo aprendido, futuro real) e o cálculo das variáveis do modelo no momento |
| `src/planning/locations.py` | Cenas no mesmo local (pela forma das faixas) e a guarda que impede treino e teste de partilharem cenas |
| `src/planning/scene_planning.py` | Episódio em ciclo fechado e regras de avaliação |

## Como funciona o planeador

1. **Grelha S-T.** Para cada instante do horizonte e cada posição ao longo do caminho (de 0,5 em 0,5 m), verifica-se se a caixa do veículo se sobrepõe à caixa prevista de algum objeto, com margem de segurança. O resultado é uma tabela de células bloqueadas. As linhas de paragem com vermelho não entram na grelha: verificam-se diretamente na posição do para-choques da frente, em cada instante, porque uma célula de 0,5 m não chega para saber de que lado da linha o veículo está.
2. **Pesquisa.** Um estado é (instante, distância, velocidade). A cada 0,5 s escolhe-se uma de seis acelerações (−4 a +2 m/s²). Uma transição que passe por uma célula bloqueada não é gerada.
3. **Restrições rígidas:** não sobrepor nenhum objeto previsto; não passar o vermelho; não acelerar acima do limite; acabar o plano num estado de onde ainda dá para parar a tempo.
4. **Restrições suaves (custos):** tempo perdido face à velocidade desejada, aceleração, variação da aceleração, excesso de velocidade em curva.
5. **Heurística:** o tempo que se perde, no mínimo, mesmo a acelerar sempre ao máximo. Nunca sobrestima, por isso o A* é ótimo. Com `--search uniform` desliga-se a heurística (custo uniforme): dá o mesmo plano com cerca de 3 vezes mais estados expandidos.
6. **Sem solução:** se nenhum plano cumpre as restrições, trava-se a fundo e o caso é contado.
7. **Desvio lateral (opcional).** Com `--max-lateral-offset 1.5` o veículo pode afastar-se até 1,5 m para cada lado do caminho, em passos de 0,5 m e a 1 m/s no máximo. A grelha passa a ter uma camada por desvio e as bermas da estrada (do mapa) bloqueiam os desvios que saem da via. Desviar tem custo, por isso só acontece quando compensa. Se a pesquisa com desvio esgotar o limite de estados, repete-se só com velocidade antes de travar a fundo.
8. **Estratégias (`--search`).** Todas usam a mesma função de sucessores: as mesmas ações, custos, heurística e restrições rígidas. Só muda a ordem por que os estados são expandidos e o que se guarda em memória.

   | Estratégia | Ordem de expansão | Plano mais barato? | Memória |
   |---|---|---|---|
   | `astar` | menor g + h (fila de prioridade) | sim | todos os estados alcançados |
   | `uniform` | menor g, sem heurística (Dijkstra). É o "branch and bound" do Winston: estender sempre o caminho parcial mais barato | sim | todos os estados alcançados |
   | `greedy` | menor h | não | todos os estados alcançados |
   | `bfs`, `dfs` | ordem de geração (fila ou pilha), sem custos | não | todos os estados alcançados |
   | `weighted_astar` | menor g + w·h, com w = `--search-weight` ≥ 1 | custa no máximo w vezes o ótimo | todos os estados alcançados |
   | `idastar` | em profundidade, por passagens: cada uma corta os caminhos com g + h acima de um limiar, e o limiar seguinte é o menor g + h cortado | sim | só o caminho atual |
   | `dfbnb` | em profundidade, filhos por ordem de g + h; corta quando g + h ≥ custo do melhor plano já encontrado | sim, se acabar | só o caminho atual e o melhor plano |

   - **Fundir estados.** As pesquisas com fila de prioridade fundem os estados a menos de 0,5 m e 0,25 m/s uns dos outros e guardam o caminho mais barato até cada um. Como o A* guarda um só caminho por estado fundido, pode perder uma sequência de ações um pouco mais barata. O `idastar` e o `dfbnb` não guardam tabela de estados: percorrem a árvore das sequências de ações e, raramente, encontram um plano um pouco mais barato. Medido em 40 problemas aleatórios com 3 s de horizonte (38 com solução): uma vez, 0,2% mais barato. Com 2 s de horizonte, em 57 problemas com solução: nunca.
   - **O que custa não guardar estados.** Sem tabela, o mesmo estado é expandido muitas vezes: uma vez por cada caminho que lá chega e, no `idastar`, outra vez em cada passagem. Os custos são números reais, por isso cada passagem do `idastar` só deixa entrar uns poucos caminhos novos. No horizonte de 5 s, o `idastar` e o `dfbnb` esgotam muitas vezes o limite de estados (`--max-expansions`): em 59% e 28% de 40 problemas reais (ver "Estratégias de pesquisa" nos resultados). O `idastar` fica então sem plano. O `dfbnb` devolve o melhor plano que já tinha, marcado com `limit_reached` e sem prova de que é o mais barato.
   - **Memória.** O plano devolvido traz `stored_states`, os estados em memória no pico: o tamanho da tabela de custos nas pesquisas com fila, e o número de estados do caminho mais fundo no `idastar` e no `dfbnb`, que é o horizonte em passos de decisão mais um. Em cada nível do caminho, as duas pesquisas em profundidade guardam também os irmãos que faltam tentar: 6 sem desvio lateral, 18 com ele.

Os objetos que vêm de trás ao longo do caminho que percorremos não bloqueiam: manter a distância é responsabilidade deles. A posição e a direção medem-se ao longo do caminho, para que um seguidor numa curva seja reconhecido.

## Planeador TOPSIS (para comparar com o A*)

`src/planning/topsis_planner.py`, `TopsisPlanner`. Tem a mesma interface e devolve o mesmo `MotionPlan` que o `SpeedPlanner`, por isso a avaliação em ciclo fechado usa um ou outro. Só planeia a velocidade (sem desvio lateral: recusa `--max-lateral-offset` maior que 0).

1. **Candidatos.** Perfis em duas fases: aceleração a1 durante os primeiros k passos de 0,5 s e a2 até ao fim dos 5 s, para todos os a1 e a2 das seis acelerações do A* e todos os k (`--topsis-switch-every` diz de quantos em quantos passos pode trocar; 1 = em qualquer passo). O movimento é o do A* (`_advance`: velocidade nunca negativa nem acima do limite, posições a cada 0,1 s). Perfis que dão a mesma trajetória contam uma vez: cerca de 110 a 250 por plano.
2. **Restrições rígidas: as mesmas do A*, com o mesmo código.** Põem-se de parte os candidatos que entram numa célula bloqueada da grelha S-T (mesmas margens, mesmos seguidores), que passam uma linha de paragem com vermelho ou que acabam num estado de onde já não dá para parar a tempo. Para isso, a preparação da grelha e as três verificações saíram de dentro de `SpeedPlanner.plan` para funções próprias (`_search_space`, `_hits_blocked_cell`, `_crosses_red_line`, `_can_stop_in_time`), que o A* e o TOPSIS chamam. O A* não mudou: na altura da alteração, a versão anterior e a nova deram planos idênticos em 168 problemas aleatórios (cinco estratégias, com e sem desvio lateral), e os testes do `SpeedPlanner` passam sem mudanças.
3. **Escolha com TOPSIS** (`src/decision/multicriteria.py`) sobre os candidatos que restam, com quatro critérios:

| Critério | Medida | Sentido |
|---|---|---|
| Segurança | Menor folga ao longo do horizonte (m). Em cada instante, a folga é a distância, ao longo do caminho e na grelha S-T, entre o veículo e a posição mais próxima (à frente ou atrás) onde tocaria num objeto previsto com as margens. A grelha começa onde o veículo está ao planear, por isso "atrás" só cobre o troço percorrido durante o plano: um objeto que venha de mais atrás não reduz a folga, e os seguidores não entram na grelha. Limitada a `--topsis-clearance-cap` (22,4 m, a distância de paragem a 13,4 m/s travando a 4 m/s²): mais folga do que a precisa para parar não torna o plano mais seguro, e sem limite uma estrada livre teria folga infinita | Maior é melhor |
| Progresso | Por omissão (`--topsis-progress distance`): distância percorrida em 5 s (m). Alternativa (`shortfall`): o défice de velocidade, o mesmo custo de progresso do A*: em cada passo de 0,5 s, (velocidade desejada onde o passo acaba − velocidade média no passo, se for positivo) × 0,5 s, somado nos 10 passos (metros perdidos face à velocidade desejada) | Distância: maior é melhor. Défice: menor é melhor |
| Conforto | Aceleração absoluta média (m/s²), a cada 0,1 s | Menor é melhor |
| Suavidade | Jerk absoluto médio (m/s³), a cada 0,1 s, contando a mudança desde a aceleração com que o veículo vinha | Menor é melhor |

   Um objeto ao lado do caminho que não bloqueia a grelha não conta para a folga: só conta o que o veículo tocaria seguindo o caminho.

4. **Pesos por AHP**, fixados antes de ver resultados: a segurança é 3 vezes mais importante do que o progresso e 5 vezes mais do que o conforto ou a suavidade; o progresso é 2 vezes mais importante do que cada um destes; conforto e suavidade valem o mesmo. Dá os pesos 0,572 / 0,209 / 0,109 / 0,109, com razão de consistência 0,002. Mudam-se com `--topsis-judgments` (matriz JSON) ou `--topsis-weights` (quatro pesos, em vez dos do AHP).
5. **Normalização da matriz de decisão** (`--topsis-normalisation`): as três da aula de multicritério (PLNTDIA, slides 54 a 56). Por omissão **min-max**, (x − mín) / (máx − mín) sobre os candidatos do problema; as outras são a vetorial, x / √(Σx²), e o z-score, (x − média) / desvio-padrão. Critérios de custo e de benefício normalizam-se da mesma maneira: é o passo seguinte do TOPSIS que toma o mínimo de um custo como ideal. Uma coluna em que todos os candidatos são iguais (por exemplo, a segurança numa estrada livre, todos no limite de 22,4 m) não conta: com a min-max e o z-score passa a zeros, com a vetorial fica constante.
6. **Sem candidato possível:** a mesma travagem de emergência do A*, com `feasible=False`.

No `MotionPlan` devolvido, `cost` é 1 menos a proximidade TOPSIS do candidato escolhido e `expanded` é o número de candidatos gerados (na tabela da avaliação aparece em "estados expandidos").

**Diferença para o A*.** O A* minimiza uma soma pesada de custos sobre todas as sequências de ações alcançáveis e devolve a melhor. O TOPSIS só escolhe entre os candidatos de duas fases gerados, e as suas notas são relativas aos outros candidatos do mesmo problema (normalização, ideal e anti-ideal). Por isso pode, em teoria, não haver candidato possível onde o A* encontra plano. Em 200 problemas aleatórios (os do teste) não aconteceu: os dois tiveram plano exatamente nos mesmos 133. O contrário também não apareceu; um teste verifica-o em 12 problemas.

**Escolha da normalização e da medida de progresso (casos sintéticos, não são resultados do projeto).** Com a normalização vetorial e a distância percorrida (o desenho inicial), numa estrada livre com limite de 12 m/s e em ciclo fechado, o TOPSIS ficava abaixo do limite: 11 m/s partindo de 0, 11,5 partindo de 5 e 10 partindo de 10. Manter a velocidade é o ideal em conforto e suavidade, e a normalização vetorial divide cada coluna pela sua norma: a distância percorrida tem uma parte que todos os candidatos fazem (a velocidade inicial × 5 s), que aumenta a norma sem distinguir ninguém. Com os pesos do AHP, a diferença ponderada entre o melhor e o pior candidato no progresso é 0,037 partindo de 0 m/s, mas só 0,015 partindo de 10 m/s, já igual à da suavidade (0,015) e à do conforto (0,015): a partir daí não compensa acelerar. Com a min-max, a diferença entre o melhor e o pior candidato em cada critério é sempre o seu peso (0,209 no progresso, 0,109 no conforto e na suavidade), seja qual for a velocidade.

Uma primeira tentativa media o progresso como "distância que falta" (um custo) e o veículo ficava parado a 0 m/s. Numa estrada livre, a distância que falta e o défice de velocidade são a mesma coisa: 60 m (12 m/s × 5 s) menos a distância percorrida. Partindo de 0, os candidatos ficam entre 35 e 60 m, e a norma vetorial destes números grandes esmaga a diferença: 0,010 ponderado, menos do que o conforto (0,022) e a suavidade (0,023). Ficar parado é o ideal nesses dois critérios e só perde no progresso, que quase não conta, por isso ganha (proximidade 0,760, a maior). A min-max e o z-score só olham para as diferenças dentro da coluna: com eles, "distância percorrida" e "défice" dão os mesmos planos numa estrada livre (um teste verifica esta propriedade).

As seis combinações foram comparadas com critérios fixados antes de medir, só em problemas sintéticos, em ciclo fechado (planear, executar 1 s, voltar a planear, 15 s), com previsão perfeita, numa reta, limite 12 m/s. C1: partindo de 0, 5 e 10 m/s, acaba a pelo menos 11,75 m/s e nunca passa de 12 (+1e-6, a tolerância dos testes do A*). C2: partindo de 0, sai do sítio. C3: carro parado a 30 e a 60 m, partindo de 8 m/s: nunca toca e está parado aos 15 s. C4: carro a 8 m/s 30 m à frente, partindo de 8 m/s: não toca (a distância é só mostrada). C5: os outros testes do planeador passam.

| Normalização | Progresso | Velocidade aos 15 s, partindo de 0 / 5 / 10 m/s | C1 | C2 | Parado a 30 m: distância final, velocidade | Parado a 60 m: distância final, velocidade | C3 | C4: toca? distância aos 15 s |
|---|---|---|---|---|---|---|---|---|
| vetorial | distância | 11,0 / 11,5 / 10,0 | não | sim | 17,2 m, 0 | 19,6 m, 0,5 m/s | não (ainda a andar) | não, 25,2 m |
| min-max | distância | 12,0 / 12,0 / 12,0 | sim | sim | 17,2 m, 0 | 23,0 m, 0 | sim | não, 25,2 m |
| z-score | distância | 12,0 / 12,0 / 12,0 | sim | sim | 17,2 m, 0 | 23,0 m, 0 | sim | não, 25,2 m |
| vetorial | défice | 0,0 / 12,0 / 12,0 | não | **não** (parado) | 17,2 m, 0 | 23,5 m, 0 | sim | não, 25,2 m |
| min-max | défice | 12,0 / 12,0 / 12,0 | sim | sim | 17,2 m, 0 | 23,0 m, 0 | sim | não, 25,2 m |
| z-score | défice | 12,0 / 12,0 / 12,0 | sim | sim | 17,2 m, 0 | 23,0 m, 0 | sim | não, 25,2 m |

A distância final é entre o para-choques da frente e a traseira do carro. Nenhuma combinação teve planos sem solução nestes casos.

Regra de escolha, fixada antes de medir: entre as que passam C1 a C3 e C5, a que menos muda o desenho aprovado. Manter a distância percorrida e mudar só a normalização passa, com a min-max e com o z-score; o desempate é a ordem da aula (min-max primeiro). Por omissão fica **min-max com distância percorrida**, e passou C5. As outras continuam disponíveis (`--topsis-normalisation`, `--topsis-progress`) para uma análise de sensibilidade.

O que não mudou e convém saber:

- **Atrás de um carro a 8 m/s fica a cerca de 25 m em todas as combinações** (o A* cerca de 2 m). A segurança é o critério mais pesado e só deixa de distinguir a partir do limite de 22,4 m, por isso o TOPSIS procura manter essa folga.
- **Um só plano de 5 s, partindo de 5 m/s, acaba nos 10 m/s, não nos 12.** O TOPSIS reparte a aceleração pelo horizonte (com +2 m/s² chegaria aos 12 em 3,5 s). Em ciclo fechado chega ao limite. O teste deste caso de aceitação continua marcado como falha esperada, com este motivo; o caso em ciclo fechado tem o seu próprio teste, que passa.
- **A min-max amplia diferenças pequenas.** Se só um candidato tiver uma folga de 22,3 m e os outros 22,4 m, essa diferença de 10 cm vale o peso todo da segurança. Não foi medido em cenas reais.

```bash
python scripts/evaluate_closed_loop.py --workers 4                    # A*: closed_loop_results.csv
python scripts/evaluate_closed_loop.py --workers 4 --planner topsis   # TOPSIS: closed_loop_results_topsis.csv
python scripts/compare_planners.py                                    # diferenças emparelhadas por fonte de previsão
```

Com o TOPSIS, a verificação "futuro real abaixo de 2%" não termina o programa: a taxa é mostrada como resultado sobre o planeador. A do condutor real continua a terminar com erro. O `.json` da execução diz qual planeador correu (`planeador_usado`), com os julgamentos, os pesos e a razão de consistência, e o CSV tem a coluna `planner`. O `compare_planners.py` recusa resultados que não cubram os mesmos episódios, que ponham um episódio noutro local, sem a coluna `planner`, ou cujos `.json` mostrem opções diferentes (do lado do A* exige `--search astar`), e mostra a distância percorrida e o tempo simulado ao lado das colisões: um planeador que anda menos colide menos.

## Como é avaliado

- Cada episódio dura 8 s e começa com o veículo em movimento. O veículo percorre o caminho real e volta a planear a cada segundo; os outros objetos repetem o que fizeram na realidade.
- **Colisão por culpa do planeador:** qualquer sobreposição com a posição real de um objeto, exceto o caso seguinte.
- **Embate de um seguidor (não imputável):** um objeto que vem atrás de nós pelo mesmo caminho bate-nos quando não estamos mais à frente do que o veículo real estava. Na realidade teria travado; na repetição do registo não reage.
- **Vermelho:** proibido passar a linha de paragem. Exceção: onde o caminho vira à direita logo a seguir à linha (pelo menos 0,6 rad em 30 m), o veículo pode avançar depois de abrandar até 2 m/s junto à linha. É a regra de virar à direita com vermelho, legal nos locais onde os dados foram gravados; o condutor real fá-lo em 2 das 149 cenas.
- O episódio termina se o veículo chegar ao fim do caminho gravado, porque daí para a frente não se sabe por onde iria.

### O que garante que treino e teste não se misturam

- **Divisão por local.** O agrupamento compara sequências de pontos de várias faixas sob a mesma translação. Pode reconhecer faixas parcialmente cortadas. Continua a ser uma estimativa do local, dependente dos pontos disponíveis no mapa. Os grupos separam as partições e são a unidade dos intervalos de confiança.
- **Guarda.** Antes de treinar, o programa confirma que nenhuma cena (nem local) está dos dois lados e pára com erro se estiver.
- **Previsão só com o passado.** As variáveis do modelo calculam-se no momento, a partir do que aconteceu até ali e da posição do veículo simulado. Qualquer veículo em movimento com 1 s de passado recebe previsão do modelo; já não é preciso que continue visível depois.
- **Dois modos.** Desenvolvimento (validação cruzada) e teste final (`--test-scenes`), em que o modelo treina em todo o desenvolvimento e conduz cenas postas de lado.
- **O ficheiro do teste final está selado.** Todos os scripts que leem TFRecords recusam ficheiros `validation` (pelo nome, ou numa pasta chamada `validation`) sem `--final-test`. Com `--final-test`, `extract_planning_scenes.py` só lê `validation`, só grava em `test_scenes.pkl` e `test_samples.csv`, recusa `--max-scenarios` e grava `data/processed/final_test_done.json`: com esse marcador, não volta a ler o ficheiro. Antes de carregar qualquer ficheiro, `evaluate_closed_loop.py`, `compare_planner_weights.py` e `compare_search_strategies.py` recusam `test_scenes.pkl` e `test_samples.csv` em `--scenes` e `--samples`; `evaluate_closed_loop.py` recusa também `planning_scenes.pkl` e `planning_samples.csv` em `--test-scenes`.
- **Parâmetros da deteção de locais na linha de comandos:** `--location-min-shared-lanes` (5), `--location-min-lane-points` (12), `--location-shape-precision` (2) e `--location-shift-tolerance` (0,05), com os valores por omissão de `location_groups`. Ficam no `.json` na chave `locais`, e `compare_planners.py` exige que sejam iguais nas duas execuções. Valores inválidos, nestes ou noutros parâmetros (por exemplo `--search-weight 0.5`), são erros da linha de comandos.
- **Configuração guardada.** Cada execução grava ao lado dos resultados um `.json` com todos os parâmetros e o commit.

### Verificações automáticas

Os contactos já presentes no início ficam excluídos até se observar a separação. Um novo contacto do mesmo agente é contabilizado. A comparação principal usa o estado atual dos sinais em todas as fontes de previsão. O relatório mede à parte o efeito de dar ao oráculo acesso aos sinais futuros, mantendo fixas as trajetórias previstas.

No fim de cada execução, o programa aplica o próprio teste a dois casos de resposta conhecida e termina com erro se falharem:

| Verificação | Tem de dar | Dá |
|---|---|---|
| O condutor real, avaliado com as mesmas regras | 0 colisões | 0 em 291 episódios |
| O planeador com o futuro real | abaixo de 2% | 0,0% |

O condutor real passa uma linha com vermelho segundo o teste (2 episódios da mesma cena): vira à direita a 2,7 m/s junto à linha, acima dos 2 m/s que a regra exige. A regra ficou mais exigente do que ele, de propósito: não foi ajustada para o deixar passar.

## Resultados

Dois ficheiros `training_20s`: 149 cenas em 118 locais, 291 episódios em 116 cenas (33 cenas não dão episódio: veículo parado ou cena curta). Floresta aleatória treinada por validação cruzada em 5 partes agrupada por local. Intervalos de confiança a 95% por reamostragem dos locais.

**São resultados históricos de desenvolvimento.** As tabelas antecedem as correções aos contactos, aos semáforos e ao agrupamento de locais. É preciso repetir a avaliação com as regras atuais. O teste final em cenas postas de lado também ficou por correr.

### Só velocidade

| Previsão | Colisões por culpa do planeador | Embates de um seguidor | Travagens fortes por episódio | Planos sem solução por episódio | Progresso face ao real |
|---|---|---|---|---|---|
| Nenhuma | 4,8% [2,5; 7,5] | 23,0% | 5,2 | 0,29 | 0,98 |
| Velocidade constante | 5,8% [3,1; 9,3] | 1,4% | 2,5 | 0,20 | 1,12 |
| Floresta aleatória | 2,7% [0,9; 5,1] | 1,4% | 1,7 | 0,10 | 1,13 |
| Futuro real | 0,0% [0,0; 0,0] | 0,3% | 0,8 | 0,02 | 1,14 |

- **Com o futuro real não há nenhuma colisão** em 291 episódios. Na versão anterior havia 2, na mesma cena: o veículo ficava parado num vermelho onde o condutor real virou à direita, e os carros que vinham atrás na curva não eram reconhecidos como seguidores.
- **A floresta aleatória tem menos colisões do que a velocidade constante:** 3,1 pontos percentuais, intervalo de 0,7 a 6,0, que exclui o zero (8 episódios contra 17).
- **Planear sem previsão** trava muito mais e é atingido por trás em 23% dos episódios, porque trata os carros em movimento como parados.
- **Os planos sem solução que restam com o futuro real** (0,02 por episódio) não são colisões: são casos em que o veículo já começa dentro da margem de segurança de outro objeto, ou em que pára num sítio onde, mais tarde do que o horizonte de 5 s, alguém passa a menos da margem.
- Passagens com vermelho: 1 ou 2 episódios por fonte.

### Com desvio lateral até 1,5 m

Esta tabela é da versão anterior das regras (antes da viragem à direita com vermelho, dos seguidores em curva e da divisão por local) e ainda não foi repetida.

| Previsão | Colisões por culpa do planeador | Travagens fortes por episódio | Planos sem solução por episódio | Progresso face ao real | Desvio máximo médio |
|---|---|---|---|---|---|
| Nenhuma | 6,2% [3,2; 9,6] | 5,2 | 0,31 | 1,00 | 0,04 m |
| Velocidade constante | 6,2% [3,3; 9,3] | 2,3 | 0,19 | 1,15 | 0,03 m |
| Floresta aleatória | 2,7% [1,0; 5,1] | 1,8 | 0,11 | 1,14 | 0,04 m |
| Futuro real | 0,7% [0,0; 2,1] | 0,8 | 0,04 | 1,15 | 0,08 m |

- **O desvio lateral quase não muda os resultados.** As diferenças para a tabela anterior são de 1 ou 2 episódios, dentro dos intervalos. O veículo raramente se desvia: as situações destas cenas resolvem-se quase sempre a travar ou a acelerar.
- **A conclusão sobre a previsão mantém-se e fica um pouco mais nítida:** floresta aleatória contra velocidade constante, 3,4 pontos percentuais, intervalo de 1,1 a 6,0.
- **Custa cerca de 5 vezes mais cálculo** (cerca de 7000 estados expandidos por plano contra 1400). Em média, em 0,03 a 0,17 planos por episódio (de cerca de 8) a pesquisa com desvio esgota o limite de estados e resolve-se só com velocidade.

### Estratégias de pesquisa

Problemas de planeamento reais, previsão de velocidade constante (`compare_search_strategies.py`).

| Estratégia | Encontra plano | Custo face ao ótimo | Planos ótimos | Estados expandidos (mediana) |
|---|---|---|---|---|
| A*, só velocidade | 100% | 1,00 | 100% | 798 |
| Custo uniforme, só velocidade | 100% | 1,00 | 100% | 2319 |
| Gulosa, só velocidade | 100% | 5,68 | 0% | 85 |
| A*, com desvio lateral | 100% | 1,00 | 100% | 1105 |
| Custo uniforme, com desvio lateral | 100% | 1,00 | 100% | 8190 |
| Gulosa, com desvio lateral | 100% | 2,98 | 0% | 459 |

O A* e o custo uniforme devolvem sempre o mesmo custo (ambos são ótimos); o A* expande 3 a 7 vezes menos estados. A gulosa é a mais rápida, mas o plano custa 3 a 6 vezes mais. Só velocidade: 200 problemas, 198 com solução; com desvio: 100 problemas, 99 com solução.

**As oito estratégias (medição rápida, 9 de dezembro de 2026).** Os primeiros 40 problemas reais, só velocidade, 5 s de horizonte e limite de 50 000 estados expandidos; 39 têm solução para o A*. Comando: `compare_search_strategies.py --max-problems 40`. Não é a comparação completa: são poucos problemas, e os tempos foram medidos com outros processos a correr na mesma máquina. Por isso o que conta são os estados expandidos.

| Estratégia | Encontra plano | Custo face ao A* (média) | Planos ótimos | Estados expandidos (mediana) | Estados guardados (mediana) | Limite atingido | Tempo (ms, mediana) |
|---|---|---|---|---|---|---|---|
| A* | 100% | 1,00 | 100% | 477 | 1025 | 0% | 281 |
| Custo uniforme (branch and bound) | 100% | 1,00 | 100% | 1216 | 3088 | 0% | 604 |
| Gulosa | 100% | 2,11 | 0% | 103 | 210 | 0% | 154 |
| Em largura | 100% | 7,12 | 0% | 10 519 | 14 828 | 0% | 3952 |
| Em profundidade | 100% | 1,98 | 0% | 10 | 61 | 0% | 90 |
| A* com peso, w = 1,5 | 100% | 1,00 | 74% | 306 | 590 | 0% | 210 |
| A* com peso, w = 2 | 100% | 1,01 | 62% | 193 | 439 | 0% | 169 |
| IDA* | 41% | 1,00 | 100% | 50 000 | 10 | 59% | 13 402 |
| Branch and bound em profundidade | 100% | 1,00 | 87% | 2894 | 11 | 28% | 712 |

- **O A* com peso** expande 1,6 a 2,5 vezes menos estados do que o A*. Os planos ficam muito longe do limite teórico de w vezes o ótimo: em média custam 1% mais, no máximo.
- **O IDA\*** guarda só o caminho (11 estados no máximo, contra cerca de 1000 do A*). Paga isso a repetir expansões: em 59% dos problemas esgota as 50 000 expansões e fica sem plano. Quando acaba, dá o custo do A*.
- **O branch and bound em profundidade** também guarda só o caminho. Encontra sempre um plano, mas em 28% dos problemas esgota o limite antes de provar que é o mais barato. Nesses casos devolve o melhor que tem, e em 13% dos problemas esse plano não é o ótimo.
- Nenhuma estratégia encontrou nestes 40 problemas um plano mais barato do que o do A* (a fusão de estados explicada no ponto 8 de "Como funciona o planeador" não apareceu aqui).
- **Conclusão para o planeador:** o A* é o melhor compromisso. É ótimo, expande 2,5 vezes menos do que o custo uniforme e cabe sempre no limite. O A* com peso poupa estados com uma perda de custo muito pequena. As pesquisas que não guardam estados não servem com este espaço de estados.

Uma medição anterior da pesquisa em largura e em profundidade (40 problemas de um ficheiro `training` de 9 s, com a gulosa a 33,2 e a BFS a 305 vezes o ótimo, em média) foi feita antes da correção de 9 de dezembro: o custo reportado pela gulosa e pela BFS não era o do plano devolvido. A tabela acima substitui-a.

### Latência

Tempo de cada ciclo de replaneamento: pedir a previsão e planear (grelha S-T e pesquisa). Cada episódio guarda o tempo médio de cada parte e o ciclo mais lento; `evaluate_closed_loop.py` mostra a tabela e guarda-a em `closed_loop_results_latencia.csv`, ao lado dos resultados.

**Medição preliminar.** 25 cenas de um ficheiro `training` de 9 s (não os `training_20s` dos resultados acima), 12 episódios por fonte, `--workers 1`. Portátil com Intel Core i7-8550U (1,8 GHz) e 20 GB de RAM, Python 3.11, scikit-learn 1.9. Os tempos dependem do computador e da carga: com `--workers 4` no mesmo portátil o planeador demorou 1,3 a 2 vezes mais. É preciso repetir com as 149 cenas.

| Previsão | Previsão (mediana) | Planeador (mediana) | Ciclo (mediana) | Ciclo (percentil 95) | Pior ciclo |
|---|---|---|---|---|---|
| Nenhuma | 0,05 ms | 425 ms | 425 ms | 1239 ms | 2267 ms |
| Velocidade constante | 0,43 ms | 421 ms | 422 ms | 1418 ms | 2309 ms |
| Floresta aleatória | 24 ms | 406 ms | 433 ms | 1270 ms | 2175 ms |
| Futuro real | 0,05 ms | 430 ms | 430 ms | 801 ms | 2178 ms |

O intervalo entre planos é de 1000 ms.

- **A previsão aprendida é leve:** cerca de 24 ms por ciclo, pouco mais de 2% do intervalo.
- **O planeador ocupa quase todo o ciclo:** cerca de 0,4 s em mediana, mas em cerca de 5% dos episódios passa de 1 s e o pior ciclo chega a 2,3 s. Assim, ainda não garante tempo real.
- **O tempo do planeador vai sobretudo para a pesquisa.** Medido com `cProfile`: cerca de 90% na pesquisa e cerca de 9% na construção da grelha S-T. A pesquisa expande cerca de 2000 estados por plano, cada um tratado em Python.

### Pesos do planeador

`compare_planner_weights.py` repete a avaliação em ciclo fechado com vários perfis de pesos. Cada perfil multiplica alguns pesos por omissão só nessa corrida: os valores de `PlannerConfig` não mudam. O modelo é treinado uma vez por parte e usado por todos os perfis, e os episódios são os mesmos, por isso as diferenças vêm só dos pesos.

| Perfil | Progresso | Aceleração | Jerk |
|---|---|---|---|
| Base (atual) | 1,0 | 0,3 | 0,1 |
| Conforto ×3 | 1,0 | 0,9 | 0,3 |
| Conforto ×10 | 1,0 | 3,0 | 1,0 |
| Pressa ×3 | 3,0 | 0,3 | 0,1 |
| Sem conforto | 1,0 | 0 | 0 |

**Medição preliminar.** 80 cenas de um ficheiro `training` de 9 s (não os `training_20s`), 46 episódios por perfil, previsão por floresta aleatória com validação cruzada por local. O tempo foi medido com `--workers 4` no mesmo portátil das secções anteriores, por isso só serve para comparar os perfis entre si.

| Perfil | Colisões | Embates de um seguidor | Travagens fortes por episódio | Aceleração média (m/s²) | Jerk médio (m/s³) | Progresso face ao real | Estados expandidos | Tempo por ciclo (mediana) |
|---|---|---|---|---|---|---|---|---|
| Base | 0% | 2,2% | 0,80 | 1,01 | 0,81 | 1,15 | 1940 | 697 ms |
| Conforto ×3 | 0% | 6,5% | 0,57 | 0,83 | 0,76 | 1,08 | 1265 | 489 ms |
| Conforto ×10 | 0% | 15,2% | 0,41 | 0,35 | 0,35 | 1,00 | 511 | 239 ms |
| Pressa ×3 | 0% | 2,2% | 2,11 | 1,21 | 1,02 | 1,21 | 2060 | 853 ms |
| Sem conforto | 0% | 2,2% | 7,93 | 1,59 | 2,05 | 1,19 | 1899 | 814 ms |

- **Os pesos de conforto fazem muita diferença.** Sem eles o veículo trava forte quase 8 vezes por episódio, 10 vezes mais do que com os pesos atuais, e o jerk sobe para mais do dobro.
- **Mais conforto é mais suave, mas mais lento.** Com conforto ×10 a aceleração média e o jerk caem para cerca de um terço e o veículo anda o mesmo que o condutor real (1,00). Mas os seguidores batem-lhe por trás em 15% dos episódios contra 2% na base: na simulação os outros não reagem, mas na estrada um veículo tão lento seria um obstáculo para quem vem atrás.
- **Mais pressa é mais brusco:** o veículo anda 21% mais do que o real, mas as travagens fortes passam de 0,80 para 2,11 por episódio.
- **Nenhum perfil colide por culpa do planeador** nestes 46 episódios. A amostra é pequena; com as 149 cenas pode haver diferenças.
- **Com mais conforto, o planeamento é mais rápido:** conforto ×10 expande 4 vezes menos estados. As ações bruscas ficam tão caras que o A* as põe de parte cedo e a pesquisa segue quase só os planos suaves.
- **Os pesos atuais são um compromisso razoável** entre suavidade, progresso e não incomodar quem vem atrás. Escolher outros valores é uma decisão do grupo; falta repetir com as 149 cenas.

### O teste antigo e o novo aplicados ao condutor real

O condutor real nunca colidiu, por isso um teste correto tem de lhe dar 0% (`check_planner_evaluation.py`, 877 situações em 121 cenas).

| Teste | Colisões atribuídas ao condutor real |
|---|---|
| Antigo, círculo de 3,5 m | 15,3% |
| Antigo, caixas de tamanho fixo | 3,3% |
| Novo | 0,0% |

Causas medidas no teste antigo: a reta afasta-se mais de 1 m da posição real aos 3 s em 9,0% das situações; o "futuro real" interpolado erra mais de 0,5 m em 49% dos obstáculos; só 46% dos objetos a menos de 30 m são considerados (46% são veículos parados ou lentos, 7% peões, 1% ciclistas).

## Limitações

- Os outros objetos não reagem ao nosso veículo. A regra do seguidor atenua isto, mas não o resolve.
- O amarelo não é tratado: só os estados de paragem bloqueiam. Os sinais STOP também não.
- O modelo aprendido só tem previsão para veículos em movimento, a menos de 55 m e com 1 s de histórico. Peões, ciclistas e os restantes veículos usam velocidade constante.
- Falta um conjunto de teste intocado: ver a nota no início dos resultados.
- A viragem à direita com vermelho não verifica se há sinalização que a proíba nesse cruzamento (o mapa não o diz).
- O limite de velocidade é o da faixa mais próxima; dentro de cruzamentos mantém-se o último conhecido.
- Planear demora algumas décimas de segundo por plano em Python (cerca de 1 s com desvio lateral): não é tempo real.
- O desvio lateral é um deslocamento em relação ao caminho real, não uma mudança de faixa: não escolhe outra faixa nem outro percurso.
- 291 episódios em 116 cenas é uma amostra pequena: os intervalos são largos.
- Uma revisão independente do código confirmou a geometria, a pesquisa (800 problemas aleatórios, custo do A* igual ao do custo uniforme) e a ausência de fuga de informação entre treino e teste; os defeitos que encontrou na avaliação foram corrigidos antes destes resultados.
