# Planeador e avaliação em ciclo fechado

Implementa as fases F2 a F7 do antigo `README_BACKEND_PLANEADOR.md`, corrige o algoritmo de pesquisa e traz para o mesmo planeador o que estava no planeador 2D: desvio lateral, comparação de estratégias de pesquisa e afinação de hiperparâmetros. O planeador antigo (`src/planning/astar_planner.py`) e o `run_predict_to_plan.py` não foram alterados.

## Como correr

```bash
python scripts/extract_planning_scenes.py --files 'training*'                 # desenvolvimento a partir de TFRecords de treino
python scripts/evaluate_closed_loop.py --workers 4                            # desenvolvimento: validação cruzada por local
python scripts/evaluate_closed_loop.py --workers 4 --max-lateral-offset 1.5   # com desvio lateral
python scripts/compare_search_strategies.py                                   # A*, custo uniforme, gulosa
python scripts/check_planner_evaluation.py                                    # o teste antigo e o novo aplicados ao condutor real
python scripts/rank_prediction_sources.py                                     # ordena as fontes de previsão com AHP + TOPSIS, a partir dos resultados
python scripts/compare_planner_weights.py --workers 4                         # o mesmo teste com vários perfis de pesos (conforto, pressa)
pytest tests/test_speed_planner.py
```

Teste final, uma só vez, em cenas postas de lado (por exemplo o ficheiro `validation` da Waymo):

```bash
python scripts/extract_planning_scenes.py --files "validation*" --out-scenes data/processed/test_scenes.pkl --out-samples data/processed/test_samples.csv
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
| Dijkstra e gulosa em classes separadas | Opção do mesmo planeador (`--search astar/uniform/greedy`): só muda a ordem de expansão |
| Afinação de hiperparâmetros com validação cruzada simples | Validação cruzada agrupada por cena (amostras da mesma cena nunca ficam em treino e teste) |

## Módulos

| Ficheiro | O que faz |
|---|---|
| `src/planning/scene_log.py` | `SceneLog`: a cena completa em arrays (posições, dimensões, validade, faixas, semáforos) |
| `src/planning/geometry.py` | Sobreposição de caixas orientadas (teorema do eixo separador) e `ReferencePath` (caminho endereçado pela distância percorrida) |
| `src/planning/speed_planner.py` | `SpeedPlanner`: pesquisa sobre (tempo, distância, velocidade, desvio lateral) com grelha distância-tempo (S-T) |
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
8. **Estratégias.** `astar` (custo + heurística), `uniform` (só custo, equivalente ao Dijkstra) e `greedy` (só heurística). As restrições rígidas são as mesmas nas três.

Os objetos que vêm de trás ao longo do caminho que percorremos não bloqueiam: manter a distância é responsabilidade deles. A posição e a direção medem-se ao longo do caminho, para que um seguidor numa curva seja reconhecido.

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

#### Pesquisa em largura e em profundidade

O planeador tem também `--search bfs` (em largura: uma fila, camada a camada) e `--search dfs` (em profundidade: uma pilha, desce até ao horizonte e só recua em becos sem saída). As duas ignoram os custos na ordem da pesquisa. Os estados, as ações, as restrições rígidas e os custos são os mesmos das outras estratégias: os planos das cinco respeitam as mesmas regras e só diferem no custo.

**Medição preliminar.** 40 problemas de 25 cenas de um ficheiro `training` de 9 s (não os `training_20s` da tabela acima), só velocidade, horizonte de 5 s. Portátil com Intel Core i7-8550U (1,8 GHz). O tempo inclui a grelha S-T, igual para todas, e varia cerca de 20% entre corridas.

| Estratégia | Encontra plano | Custo face ao ótimo (média) | Custo face ao ótimo (mediana) | Planos ótimos | Estados expandidos (mediana) | Tempo (mediana) | Tempo (percentil 95) |
|---|---|---|---|---|---|---|---|
| A* | 100% | 1,00 | 1,00 | 100% | 1349 | 380 ms | 1516 ms |
| Custo uniforme | 100% | 1,00 | 1,00 | 100% | 3326 | 793 ms | 1888 ms |
| Gulosa | 100% | 33,2 | 1,38 | 0% | 183 | 123 ms | 711 ms |
| Em largura (BFS) | 100% | 305 | 2,98 | 0% | 16153 | 4671 ms | 7159 ms |
| Em profundidade (DFS) | 100% | 1,38 | 1,23 | 7,5% | 31 | 83 ms | 198 ms |

- **A pesquisa em largura é inviável aqui.** Todos os planos têm o mesmo número de passos, por isso visita quase todo o espaço antes de chegar ao horizonte: 12 vezes mais estados do que o A*, cerca de 4,7 s por plano. E como ignora os custos, o primeiro plano que encontra é em mediana 3 vezes mais caro do que o ótimo, e em alguns casos centenas de vezes.
- **A pesquisa em profundidade é a mais rápida:** desce logo até ao horizonte (cerca de 31 estados, quase só os 10 passos de decisão). Quase todo o seu tempo é a grelha S-T. O plano custa em mediana 23% mais do que o ótimo. Corre bem nestas cenas porque a primeira ação que experimenta é acelerar, e o custo principal é o progresso; não há garantia de que assim seja noutras cenas.
- **A gulosa** é boa em metade dos casos (38% acima do ótimo, em mediana), mas em alguns problemas devolve planos dezenas de vezes mais caros, o que puxa a média para 33.
- **O A* continua a ser a escolha certa** quando o plano tem de ser o melhor: dá sempre o ótimo, com 2,5 vezes menos estados do que o custo uniforme. Se o tempo for o mais importante, a pesquisa em profundidade é a alternativa mais barata, mas abdica do ótimo.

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
