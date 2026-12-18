> Documento gerado por `scripts/make_comparisons_doc.py` a partir dos resultados em `data/processed/comparacoes/`. Não editar à mão: para o atualizar, corre-se o script outra vez.

# Comparações: algoritmos de pesquisa, planeadores e modelos de previsão

As comparações que sustentam as escolhas do projeto, cada uma feita nos mesmos problemas ou nos mesmos episódios para todas as alternativas. O planeador e a forma de o avaliar estão descritos em `docs/planeador_ciclo_fechado.md`.

1. Algoritmos de pesquisa, ordenados por um juiz TOPSIS.
2. Planeadores em ciclo fechado: A* contra TOPSIS.
3. Modelo de previsão em ciclo fechado: floresta aleatória contra gradient boosting.
4. Sensibilidade aos pesos do A* e do planeador TOPSIS.
5. Configuração de cada execução e comandos para a reproduzir.

## 1. Algoritmos de pesquisa

Os mesmos problemas de planeamento, tirados das cenas de desenvolvimento (o script recusa os ficheiros do teste final), resolvidos por cada estratégia de pesquisa do planeador (`scripts/compare_search_strategies.py`, previsão de velocidade constante). Todas usam a mesma função de sucessores: as mesmas ações, custos, heurística e restrições rígidas. Só muda a ordem por que os estados são expandidos e o que se guarda em memória (ver `docs/planeador_ciclo_fechado.md`).

| Estratégia | Encontra plano | Custo face ao A* (média) | Custo face ao A* (mediana) | Planos ótimos | Mais baratos que o A* | Estados expandidos (mediana) | Estados guardados (mediana) | Limite atingido | Tempo (ms, mediana) | Tempo (ms, percentil 95) |
|---|---|---|---|---|---|---|---|---|---|---|
| A* | 100,0% | 1,00 | 1,00 | 100,0% | 0,0% | 809 | 1642 | 0,0% | 404 | 2215 |
| Custo uniforme (branch and bound) | 100,0% | 1,00 | 1,00 | 100,0% | 0,0% | 2351 | 4608 | 0,0% | 921 | 3875 |
| Gulosa | 100,0% | 5,74 | 1,31 | 0,0% | 0,0% | 91 | 196 | 0,0% | 154 | 1260 |
| Em largura | 100,0% | 41,98 | 2,59 | 0,0% | 0,0% | 13 777 | 19 770 | 0,0% | 5183 | 11 048 |
| Em profundidade | 100,0% | 1,73 | 1,23 | 4,6% | 0,0% | 14 | 61 | 0,0% | 84 | 289 |
| A* com peso, w = 1,5 | 100,0% | 1,01 | 1,00 | 60,4% | 0,0% | 312 | 636 | 0,0% | 234 | 1767 |
| A* com peso, w = 2 | 100,0% | 1,02 | 1,00 | 49,2% | 0,0% | 182 | 439 | 0,0% | 204 | 1680 |
| IDA* | 33,0% | 1,00 | 1,00 | 100,0% | 0,0% | 50 000 | 10 | 67,0% | 15 196 | 25 322 |
| Branch and bound em profundidade | 99,5% | 1,01 | 1,00 | 81,1% | 4,1% | 14 288 | 11 | 31,5% | 4923 | 24 705 |

- «Encontra plano», «Limite atingido» e as medianas são sobre os problemas em que o A* encontra plano. O custo face ao A*, «Planos ótimos» e «Mais baratos que o A*» só contam os problemas em que a própria estratégia encontra plano.
- Só com velocidade (sem desvio lateral), uma pesquisa que esgote o limite de estados expandidos conta como sem plano, exceto o branch and bound em profundidade, que devolve o melhor plano que já tinha (sem prova de que é o mais barato).
- Estados guardados: a tabela de custos nas pesquisas com fila de prioridade; o caminho mais fundo no IDA* e no branch and bound em profundidade.
- O tempo inclui a construção da grelha distância-tempo, igual para todas as estratégias, e depende do computador e do que mais estiver a correr nele.
- O ficheiro não guarda o número de problemas, o horizonte nem o limite de estados expandidos, e `compare_search_strategies.py` não grava `.json`: são os da linha de comandos com que foi corrido.

### O juiz: ordenar as estratégias com TOPSIS

Nenhuma medida diz, sozinha, qual é a melhor estratégia: uma pode ser a mais rápida e dar planos piores, outra guardar poucos estados e esgotar o limite. O TOPSIS junta os critérios: a melhor alternativa é a que fica mais perto da solução ideal (o melhor valor de cada critério) e mais longe da anti-ideal (o pior valor de cada um). O resultado é a proximidade ao ideal, entre 0 (a pior possível) e 1 (a melhor possível).

**Os critérios, o sentido de cada um e os pesos foram fixados antes de haver resultados.**

| Critério | Como se mede | Sentido | Peso (AHP) |
|---|---|---|---|
| Qualidade do plano | Custo do plano a dividir pelo do A*, em média, só nos problemas em que a estratégia encontra plano | Menor é melhor | 0,482 |
| Fiabilidade | % dos problemas com plano encontrado sem atingir o limite de estados expandidos | Maior é melhor | 0,272 |
| Tempo por plano | Tempo por plano, mediana (ms) | Menor é melhor | 0,158 |
| Memória | Estados guardados em memória no pico, mediana | Menor é melhor | 0,088 |

Os pesos saem do AHP (`ahp_weights` de `src/decision/multicriteria.py`): comparam-se os critérios dois a dois e cada valor da tabela seguinte diz quantas vezes o critério da linha é mais importante do que o da coluna.

|  | Qualidade do plano | Fiabilidade | Tempo por plano | Memória |
|---|---|---|---|---|
| Qualidade do plano | 1 | 2 | 3 | 5 |
| Fiabilidade | 1/2 | 1 | 2 | 3 |
| Tempo por plano | 1/3 | 1/2 | 1 | 2 |
| Memória | 1/5 | 1/3 | 1/2 | 1 |

Dá os pesos 0,482 / 0,272 / 0,158 / 0,088, com razão de consistência 0,005 (abaixo de 0,1: as comparações são coerentes).

- **Normalização:** a vetorial, x / √(Σx²), a do TOPSIS clássico (`topsis` do mesmo módulo).
- **Alternativas:** cada estratégia do ficheiro. Cada peso do A* com peso é uma alternativa.
- **Qualidade do plano:** a média do custo face ao A* só conta os problemas em que a estratégia encontra plano. Os problemas em que falha pesam na fiabilidade, não aqui.
- **Fiabilidade:** o ficheiro traz em separado a percentagem de problemas com plano e a percentagem em que o limite foi atingido, as duas sobre os problemas em que o A* encontra plano (por isso o A* tem 100% por construção). A percentagem com plano e sem atingir o limite calcula-se como o menor de «encontra plano (%)» e 100 − «limite atingido (%)». É exata quando um dos acontecimentos implica o outro, que é o caso das pesquisas só de velocidade: uma pesquisa que esgota o limite fica sem plano, ou (no branch and bound em profundidade, que devolve o melhor plano que já tinha) só fica sem plano quando o esgota. Com desvio lateral (`--max-lateral-offset` acima de 0) uma pesquisa que esgota o limite é repetida sem desvio e pode acabar com plano: aí o valor é um limite superior. O ficheiro não diz com que opções foi corrido.

**Matriz de decisão** (uma linha por alternativa):

| Estratégia | Qualidade do plano (custo face ao A*) | Fiabilidade | Tempo por plano (ms) | Memória (estados guardados) |
|---|---|---|---|---|
| A* | 1,00 | 100,0% | 404 | 1642 |
| Custo uniforme (branch and bound) | 1,00 | 100,0% | 921 | 4608 |
| Gulosa | 5,74 | 100,0% | 154 | 196 |
| Em largura | 41,98 | 100,0% | 5183 | 19 770 |
| Em profundidade | 1,73 | 100,0% | 84 | 61 |
| A* com peso, w = 1,5 | 1,01 | 100,0% | 234 | 636 |
| A* com peso, w = 2 | 1,02 | 100,0% | 204 | 439 |
| IDA* | 1,00 | 33,0% | 15 196 | 10 |
| Branch and bound em profundidade | 1,01 | 68,5% | 4923 | 11 |

**Ordenação do juiz (resultado oficial desta comparação):**

| Posição | Estratégia | Proximidade ao ideal |
|---|---|---|
| 1 | A* com peso, w = 2 | 0,996 |
| 2 | A* com peso, w = 1,5 | 0,994 |
| 3 | A* | 0,985 |
| 4 | Em profundidade | 0,983 |
| 5 | Custo uniforme (branch and bound) | 0,958 |
| 6 | Branch and bound em profundidade | 0,898 |
| 7 | Gulosa | 0,893 |
| 8 | IDA* | 0,752 |
| 9 | Em largura | 0,194 |

«Oficial» refere-se ao juiz: os critérios, os pesos e a normalização fixados antes dos resultados. Não diz que estratégia o planeador usa: por omissão é `astar` (`PlannerConfig.search`), seja qual for a primeira desta tabela.

#### Análise de sensibilidade (não é o resultado oficial)

A mesma matriz de decisão com pesos iguais nos 4 critérios e, mantendo os pesos do AHP, com as outras normalizações do módulo (min-max e z-score). Serve para ver se a ordem depende destas escolhas; o resultado oficial é o da primeira coluna. Em cada célula: posição (proximidade ao ideal).

| Estratégia | Juiz oficial (pesos do AHP, vetorial) | Pesos iguais, vetorial | Pesos do AHP, min-max | Pesos do AHP, z-score |
|---|---|---|---|---|
| A* com peso, w = 2 | 1 (0,996) | 2 (0,987) | 1 (0,996) | 1 (0,996) |
| A* com peso, w = 1,5 | 2 (0,994) | 3 (0,981) | 2 (0,995) | 2 (0,994) |
| A* | 3 (0,985) | 4 (0,951) | 3 (0,986) | 3 (0,986) |
| Em profundidade | 4 (0,983) | 1 (0,990) | 4 (0,985) | 4 (0,985) |
| Custo uniforme (branch and bound) | 5 (0,958) | 6 (0,867) | 5 (0,963) | 5 (0,962) |
| Branch and bound em profundidade | 6 (0,898) | 7 (0,829) | 7 (0,792) | 7 (0,800) |
| Gulosa | 7 (0,893) | 5 (0,934) | 6 (0,906) | 6 (0,905) |
| IDA* | 8 (0,752) | 8 (0,595) | 8 (0,610) | 8 (0,620) |
| Em largura | 9 (0,194) | 9 (0,315) | 9 (0,371) | 9 (0,359) |

O primeiro lugar muda com estas escolhas: A* com peso, w = 2 (juiz oficial (pesos do AHP, vetorial)); Em profundidade (pesos iguais, vetorial); A* com peso, w = 2 (pesos do AHP, min-max); A* com peso, w = 2 (pesos do AHP, z-score).

## 2. Planeadores em ciclo fechado: A* contra TOPSIS

O planeador TOPSIS gera perfis de velocidade, põe de parte os que violam as restrições rígidas do A* e escolhe um com TOPSIS; o A* procura o plano mais barato no grafo de estados fundidos (estados muito próximos contam como um só). Os dois conduzem os mesmos episódios em ciclo fechado (`scripts/evaluate_closed_loop.py`), com o mesmo modelo de previsão.

As duas execuções têm as mesmas cenas, partições e opções e cobrem os mesmos episódios: só muda o planeador. O script recusa-se a escrever este documento se não for assim (verificações de `scripts/compare_planners.py`).

**Números de desenvolvimento** (modo gravado no `.json`: desenvolvimento (validação cruzada por local)): não são o resultado do teste final.

Para cada fonte de previsão: a média de cada medida com cada planeador, a diferença emparelhada (TOPSIS − A*, nos mesmos episódios) e o intervalo de confiança a 95% por reamostragem dos 90 locais (2000 reamostragens). A negrito, as diferenças cujo intervalo exclui o zero. Nas linhas com «pp», as médias são percentagens dos episódios e a diferença vem em pontos percentuais.

**Atenção: um planeador que anda menos colide menos.** As diferenças nas colisões leem-se ao lado das da distância percorrida e do tempo simulado, que estão nas linhas logo a seguir.

O tempo de planeamento por ciclo depende do computador e do que mais estiver a correr nele; o `.json` não guarda o número de processos da execução (`--workers`).

**Previsão: nenhuma** (291 episódios)

| Medida | A* | TOPSIS | Diferença (TOPSIS − A*) | IC 95% por local |
|---|---|---|---|---|
| Colisões por culpa do planeador | 4,81 | 4,47 | −0,34 pp | [−3,23; +2,52] |
| Embates de um seguidor (não imputáveis) | 23,02 | 37,80 | **+14,78 pp** | [+10,11; +19,81] |
| Passagens com vermelho | 0,00 | 0,00 | 0,00 pp | [0,00; 0,00] |
| Distância percorrida | 54,69 | 46,03 | **−8,66 m** | [−11,30; −5,77] |
| Tempo simulado | 7,43 | 7,59 | +0,16 s | [−0,03; +0,35] |
| Chegou ao fim do caminho gravado | 16,49 | 11,34 | −5,15 pp | [−10,53; +0,69] |
| Passos de travagem forte | 5,18 | 11,30 | **+6,12 passos** | [+4,89; +7,30] |
| Aceleração média | 1,24 | 1,43 | **+0,20 m/s²** | [+0,13; +0,27] |
| Jerk médio | 0,92 | 1,03 | **+0,11 m/s³** | [+0,01; +0,20] |
| Planos sem solução | 0,29 | 0,25 | −0,04 planos | [−0,09; +0,01] |
| Tempo de planeamento por ciclo | 776,50 | 151,21 | **−625,29 ms** | [−718,34; −532,89] |

**Previsão: velocidade constante** (291 episódios)

| Medida | A* | TOPSIS | Diferença (TOPSIS − A*) | IC 95% por local |
|---|---|---|---|---|
| Colisões por culpa do planeador | 5,84 | 2,75 | **−3,09 pp** | [−5,76; −0,67] |
| Embates de um seguidor (não imputáveis) | 1,37 | 14,09 | **+12,71 pp** | [+8,05; +17,57] |
| Passagens com vermelho | 0,00 | 0,00 | 0,00 pp | [0,00; 0,00] |
| Distância percorrida | 73,43 | 66,50 | **−6,93 m** | [−9,55; −3,82] |
| Tempo simulado | 7,31 | 7,73 | **+0,42 s** | [+0,22; +0,63] |
| Chegou ao fim do caminho gravado | 21,31 | 10,31 | **−11,00 pp** | [−17,38; −4,50] |
| Passos de travagem forte | 2,51 | 4,90 | **+2,39 passos** | [+1,54; +3,23] |
| Aceleração média | 1,06 | 1,08 | +0,02 m/s² | [−0,05; +0,09] |
| Jerk médio | 0,80 | 0,85 | +0,05 m/s³ | [−0,03; +0,14] |
| Planos sem solução | 0,20 | 0,12 | **−0,09 planos** | [−0,14; −0,03] |
| Tempo de planeamento por ciclo | 810,08 | 156,84 | **−653,24 ms** | [−815,53; −502,29] |

**Previsão: floresta aleatória** (291 episódios)

| Medida | A* | TOPSIS | Diferença (TOPSIS − A*) | IC 95% por local |
|---|---|---|---|---|
| Colisões por culpa do planeador | 2,41 | 4,12 | +1,72 pp | [−0,65; +4,35] |
| Embates de um seguidor (não imputáveis) | 1,03 | 16,15 | **+15,12 pp** | [+10,40; +19,92] |
| Passagens com vermelho | 0,00 | 0,00 | 0,00 pp | [0,00; 0,00] |
| Distância percorrida | 74,59 | 65,14 | **−9,45 m** | [−12,10; −6,45] |
| Tempo simulado | 7,42 | 7,73 | **+0,31 s** | [+0,12; +0,50] |
| Chegou ao fim do caminho gravado | 21,65 | 10,65 | **−11,00 pp** | [−17,08; −4,59] |
| Passos de travagem forte | 1,90 | 5,65 | **+3,75 passos** | [+2,79; +4,80] |
| Aceleração média | 1,04 | 1,17 | **+0,13 m/s²** | [+0,06; +0,20] |
| Jerk médio | 0,80 | 0,98 | **+0,18 m/s³** | [+0,09; +0,27] |
| Planos sem solução | 0,11 | 0,10 | −0,01 planos | [−0,06; +0,04] |
| Tempo de planeamento por ciclo | 7110,54 | 154,87 | **−6955,68 ms** | [−20465,61; −549,24] |

**Previsão: futuro real** (291 episódios)

| Medida | A* | TOPSIS | Diferença (TOPSIS − A*) | IC 95% por local |
|---|---|---|---|---|
| Colisões por culpa do planeador | 0,00 | 1,03 | +1,03 pp | [0,00; +2,68] |
| Embates de um seguidor (não imputáveis) | 0,34 | 13,06 | **+12,71 pp** | [+8,33; +17,55] |
| Passagens com vermelho | 0,00 | 0,00 | 0,00 pp | [0,00; 0,00] |
| Distância percorrida | 76,15 | 69,30 | **−6,85 m** | [−9,86; −3,41] |
| Tempo simulado | 7,45 | 7,73 | **+0,28 s** | [+0,08; +0,47] |
| Chegou ao fim do caminho gravado | 22,34 | 11,68 | **−10,65 pp** | [−16,84; −4,21] |
| Passos de travagem forte | 0,81 | 3,76 | **+2,94 passos** | [+2,04; +3,83] |
| Aceleração média | 0,95 | 1,04 | **+0,10 m/s²** | [+0,03; +0,16] |
| Jerk médio | 0,55 | 0,61 | +0,06 m/s³ | [−0,01; +0,13] |
| Planos sem solução | 0,02 | 0,01 | −0,01 planos | [−0,05; +0,01] |
| Tempo de planeamento por ciclo | 3162,15 | 144,56 | **−3017,59 ms** | [−7837,81; −536,82] |

**Previsão: futuro real + sinais** (291 episódios)

Fora da comparação principal: mede à parte o efeito de dar ao planeador também os sinais futuros, com as mesmas trajetórias do futuro real.

| Medida | A* | TOPSIS | Diferença (TOPSIS − A*) | IC 95% por local |
|---|---|---|---|---|
| Colisões por culpa do planeador | 0,00 | 1,03 | +1,03 pp | [0,00; +2,68] |
| Embates de um seguidor (não imputáveis) | 0,34 | 13,06 | **+12,71 pp** | [+8,33; +17,55] |
| Passagens com vermelho | 0,00 | 0,00 | 0,00 pp | [0,00; 0,00] |
| Distância percorrida | 76,19 | 69,33 | **−6,86 m** | [−9,90; −3,41] |
| Tempo simulado | 7,47 | 7,74 | **+0,27 s** | [+0,07; +0,47] |
| Chegou ao fim do caminho gravado | 21,65 | 11,34 | **−10,31 pp** | [−16,39; −3,91] |
| Passos de travagem forte | 0,79 | 3,73 | **+2,95 passos** | [+2,04; +3,83] |
| Aceleração média | 0,95 | 1,05 | **+0,10 m/s²** | [+0,03; +0,16] |
| Jerk médio | 0,54 | 0,61 | **+0,07 m/s³** | [0,00; +0,14] |
| Planos sem solução | 0,02 | 0,00 | −0,01 planos | [−0,04; 0,00] |
| Tempo de planeamento por ciclo | 817,36 | 146,57 | **−670,79 ms** | [−835,18; −514,29] |

## 3. Modelo de previsão em ciclo fechado: floresta aleatória contra gradient boosting

O mesmo planeador (A*) conduz os mesmos episódios com as previsões de dois modelos. O que se compara é o efeito do modelo na condução, não o erro da previsão em metros.

As duas execuções são do A* e só diferem no modelo de previsão: floresta aleatória em `astar_rf` e gradient boosting (HistGB) em `astar_histgb`. As outras opções gravadas nos `.json` coincidem e os episódios são os mesmos; o script recusa-se a escrever este documento se não for assim.

Hiperparâmetros de cada modelo, os que a execução recebeu em `--model-params` e gravou no `.json`. Floresta aleatória: os do modelo, por omissão. Gradient boosting (HistGB): `learning_rate=0.05, max_iter=100, max_depth=8, min_samples_leaf=20, l2_regularization=0.0`.

**Números de desenvolvimento** (modo gravado no `.json`: desenvolvimento (validação cruzada por local)): não são o resultado do teste final.

As duas execuções não são do mesmo commit: `astar_rf` é de `4a88416` e `astar_histgb` de `8135223`. As opções gravadas são iguais, mas o código pode não ser.

Nos dois ficheiros de resultados a fonte aprendida chama-se «floresta aleatória», porque esse nome está fixo no código (`LearnedPrediction.name`). Aqui cada modelo leva o nome que está no `.json` da sua execução (`modelo`).

Média de cada medida com cada modelo, nos 291 episódios, diferença emparelhada (2.ª coluna − 1.ª) e intervalo de confiança a 95% por reamostragem dos 90 locais (2000 reamostragens). A negrito, as diferenças cujo intervalo exclui o zero. Nas linhas com «pp», as médias são percentagens dos episódios.

O tempo de planeamento por ciclo depende do computador e do que mais estiver a correr nele; o `.json` não guarda o número de processos da execução (`--workers`).

| Medida | Floresta aleatória | Gradient boosting (HistGB) | Diferença (2.ª − 1.ª) | IC 95% por local |
|---|---|---|---|---|
| Colisões por culpa do planeador | 2,41 | 2,41 | 0,00 pp | [−2,10; +1,72] |
| Embates de um seguidor (não imputáveis) | 1,03 | 1,37 | +0,34 pp | [−0,76; +1,47] |
| Passagens com vermelho | 0,00 | 0,00 | 0,00 pp | [0,00; 0,00] |
| Distância percorrida | 74,59 | 73,96 | −0,63 m | [−1,53; +0,23] |
| Tempo simulado | 7,42 | 7,43 | 0,00 s | [−0,07; +0,08] |
| Chegou ao fim do caminho gravado | 21,65 | 20,96 | −0,69 pp | [−2,01; +0,67] |
| Passos de travagem forte | 1,90 | 1,88 | −0,02 passos | [−0,33; +0,28] |
| Aceleração média | 1,04 | 1,04 | 0,00 m/s² | [−0,03; +0,04] |
| Jerk médio | 0,80 | 0,79 | −0,01 m/s³ | [−0,06; +0,05] |
| Planos sem solução | 0,11 | 0,11 | 0,00 planos | [−0,04; +0,04] |
| Tempo de planeamento por ciclo | 7110,54 | 694,69 | **−6415,86 ms** | [−19956,21; −41,96] |

**Verificação: as fontes que não dependem do modelo.** As outras fontes de previsão não usam o modelo, por isso, com o mesmo planeador e as mesmas opções, têm de dar o mesmo resultado nas duas execuções. Comparam-se todas as colunas dos resultados por episódio, menos os tempos medidos (`mean_prediction_ms`, `mean_planning_ms` e `max_cycle_ms`), que mudam de uma execução para a outra.

| Fonte de previsão | Episódios | Episódios com resultados diferentes | Colunas que diferem |
|---|---|---|---|
| nenhuma | 291 | 0 | — |
| velocidade constante | 291 | 0 | — |
| futuro real | 291 | 0 | — |
| futuro real + sinais | 291 | 0 | — |

A verificação passou: as 4 fontes que não usam o modelo têm resultados iguais nas duas execuções, em todos os episódios.

## 4. Sensibilidade aos pesos

A mesma avaliação em ciclo fechado repetida com vários perfis (`scripts/compare_planner_weights.py`), nas cenas de desenvolvimento (o script recusa os ficheiros do teste final). Cada perfil muda os pesos do planeador (no planeador TOPSIS há também perfis que mudam a normalização ou a medida de progresso) só nessa corrida: a configuração por omissão do planeador não muda. O que cada perfil muda está descrito no próprio script; quando a execução gravou o `.json`, a primeira tabela diz o que cada perfil é. Os resultados são médias por episódio; o progresso é a mediana da distância percorrida face ao condutor real e o tempo por ciclo é a mediana.

### Pesos do A* (`pesos_astar.csv`)

Os pesos do custo de cada perfil, gravados em `pesos_astar.json`:

| Perfil | `weight_progress` | `weight_acceleration` | `weight_jerk` | `weight_overspeed` | `weight_lateral_offset` | `weight_lateral_speed` |
|---|---|---|---|---|---|---|
| base | 1 | 0,3 | 0,1 | 2 | 0,3 | 0,3 |
| conforto x3 | 1 | 0,9 | 0,3 | 2 | 0,3 | 0,3 |
| conforto x10 | 1 | 3 | 1 | 2 | 0,3 | 0,3 |
| pressa x3 | 3 | 0,3 | 0,1 | 2 | 0,3 | 0,3 |
| sem conforto | 1 | 0 | 0 | 2 | 0,3 | 0,3 |

Os resultados de cada perfil:

| Perfil | Episódios | Colisões por culpa do planeador | Embates de um seguidor | Passos de travagem forte | Aceleração média (m/s²) | Jerk médio (m/s³) | Progresso face ao real | Planos sem solução | Estados expandidos | Tempo por ciclo (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 291 | 2,4% | 1,0% | 1,90 | 1,04 | 0,80 | 1,13 | 0,11 | 1460 | 444 |
| conforto x3 | 291 | 2,1% | 2,1% | 1,34 | 0,88 | 0,70 | 1,08 | 0,11 | 913 | 315 |
| conforto x10 | 291 | 2,7% | 16,8% | 0,94 | 0,37 | 0,32 | 0,95 | 0,09 | 361 | 172 |
| pressa x3 | 291 | 1,7% | 0,3% | 2,81 | 1,16 | 0,93 | 1,17 | 0,11 | 1535 | 471 |
| sem conforto | 291 | 1,4% | 2,7% | 9,29 | 1,53 | 2,01 | 1,13 | 0,14 | 1433 | 410 |

- Fonte de previsão: floresta aleatória. Os mesmos 291 episódios em todos os perfis: as diferenças entre linhas vêm só do perfil.
- O ficheiro não traz o local de cada cena, por isso não há intervalos de confiança por local.

### Pesos do planeador TOPSIS (`pesos_topsis.csv`)

Os pesos dos critérios, a normalização e a medida de progresso de cada perfil, gravados em `pesos_topsis.json`:

| Perfil | Segurança | Progresso | Conforto | Suavidade | Normalização | Medida de progresso |
|---|---|---|---|---|---|---|
| base | 0,572 | 0,209 | 0,109 | 0,109 | `min-max` | `distance` |
| conforto x3 | 0,398 | 0,146 | 0,228 | 0,228 | `min-max` | `distance` |
| conforto x10 | 0,193 | 0,070 | 0,368 | 0,368 | `min-max` | `distance` |
| pressa x3 | 0,403 | 0,442 | 0,077 | 0,077 | `min-max` | `distance` |
| sem conforto | 0,732 | 0,268 | 0,000 | 0,000 | `min-max` | `distance` |
| normalização vetorial | 0,572 | 0,209 | 0,109 | 0,109 | `vector` | `distance` |
| normalização z-score | 0,572 | 0,209 | 0,109 | 0,109 | `z-score` | `distance` |
| progresso por défice | 0,572 | 0,209 | 0,109 | 0,109 | `min-max` | `shortfall` |

Os resultados de cada perfil:

| Perfil | Episódios | Colisões por culpa do planeador | Embates de um seguidor | Passos de travagem forte | Aceleração média (m/s²) | Jerk médio (m/s³) | Progresso face ao real | Planos sem solução | Estados expandidos | Tempo por ciclo (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 291 | 4,1% | 16,2% | 5,65 | 1,17 | 0,98 | 0,96 | 0,10 | 218 | 177 |
| conforto x3 | 291 | 2,4% | 23,4% | 3,66 | 0,74 | 0,67 | 0,86 | 0,11 | 227 | 174 |
| conforto x10 | 291 | 2,7% | 25,1% | 1,15 | 0,34 | 0,32 | 0,85 | 0,11 | 226 | 175 |
| pressa x3 | 291 | 1,7% | 7,6% | 3,70 | 1,16 | 1,06 | 1,04 | 0,09 | 221 | 173 |
| sem conforto | 291 | 4,1% | 18,2% | 8,43 | 1,37 | 1,41 | 0,98 | 0,13 | 209 | 172 |
| normalização vetorial | 291 | 3,4% | 12,7% | 4,58 | 1,04 | 0,80 | 0,97 | 0,08 | 228 | 168 |
| normalização z-score | 291 | 3,1% | 16,5% | 5,62 | 1,15 | 1,00 | 0,94 | 0,10 | 220 | 170 |
| progresso por défice | 291 | 3,8% | 16,2% | 5,66 | 1,13 | 1,00 | 0,94 | 0,10 | 218 | 169 |

- Fonte de previsão: floresta aleatória. Os mesmos 291 episódios em todos os perfis: as diferenças entre linhas vêm só do perfil.
- O ficheiro não traz o local de cada cena, por isso não há intervalos de confiança por local.
- No planeador TOPSIS, «estados expandidos» é o número de perfis de velocidade gerados por plano.

## 5. Configuração de cada execução

Lida do `.json` que cada execução grava ao lado dos resultados; as contagens de cenas, locais e episódios vêm dos próprios resultados.

|  | `astar_rf` | `topsis_rf` | `astar_histgb` | `pesos_astar` | `pesos_topsis` |
|---|---|---|---|---|---|
| Planeador | A* | TOPSIS | A* | A* | TOPSIS |
| Opções do planeador | pesquisa `astar` | normalização `min-max`, progresso `distance`; pesos segurança 0,572, progresso 0,209, conforto 0,109, suavidade 0,109 (AHP (judgments); razão de consistência 0,002) | pesquisa `astar` | pesquisa `astar`; 5 perfis de pesos (secção 4) | 8 perfis de pesos (secção 4) |
| Modelo de previsão | floresta aleatória | floresta aleatória | gradient boosting (HistGB) | floresta aleatória | floresta aleatória |
| Hiperparâmetros do modelo | os do modelo, por omissão | os do modelo, por omissão | `learning_rate=0.05, max_iter=100, max_depth=8, min_samples_leaf=20, l2_regularization=0.0` | os do modelo, por omissão | os do modelo, por omissão |
| Modo | desenvolvimento (validação cruzada por local) | desenvolvimento (validação cruzada por local) | desenvolvimento (validação cruzada por local) | não gravado | não gravado |
| Partes da validação cruzada | 5 | 5 | 5 | 5 | 5 |
| Ficheiro de cenas | `planning_scenes.pkl` | `planning_scenes.pkl` | `planning_scenes.pkl` | `planning_scenes.pkl` | `planning_scenes.pkl` |
| Ficheiro de amostras de treino | `planning_samples.csv` | `planning_samples.csv` | `planning_samples.csv` | `planning_samples.csv` | `planning_samples.csv` |
| Cenas com episódios | 116 | 116 | 116 | 116 | 116 |
| Locais dessas cenas | 90 | 90 | 90 | — | — |
| Episódios por fonte | 291 | 291 | 291 | 291 | 291 |
| Colisões com o futuro real e os sinais | 0,0% | 1,0% | 0,0% | — | — |
| Duração do episódio | 8 s | 8 s | 8 s | 8 s | 8 s |
| Intervalo entre planos | 1 s | 1 s | 1 s | 1 s | 1 s |
| Horizonte do plano | 5 s | 5 s | 5 s | 5 s | 5 s |
| Commit | `4a88416` | `4a88416` | `8135223` | `8135223` | `8135223` |

`estrategias` não tem configuração gravada: `compare_search_strategies.py` não grava `.json`, por isso o número de problemas, o horizonte e o limite de estados expandidos são os da linha de comandos com que foi corrido.

### Comandos para reproduzir

```bash
python scripts/evaluate_closed_loop.py --splits 5 --out data/processed/comparacoes/astar_rf.csv
python scripts/evaluate_closed_loop.py --planner topsis --splits 5 --out data/processed/comparacoes/topsis_rf.csv
python scripts/evaluate_closed_loop.py --model gradient_boosting --model-params '{"learning_rate": 0.05, "max_iter": 100, "max_depth": 8, "min_samples_leaf": 20, "l2_regularization": 0.0}' --splits 5 --out data/processed/comparacoes/astar_histgb.csv
python scripts/compare_planner_weights.py --splits 5 --profiles base 'conforto x3' 'conforto x10' 'pressa x3' 'sem conforto' --out data/processed/comparacoes/pesos_astar.csv
python scripts/compare_planner_weights.py --planner topsis --splits 5 --profiles base 'conforto x3' 'conforto x10' 'pressa x3' 'sem conforto' 'normalização vetorial' 'normalização z-score' 'progresso por défice' --out data/processed/comparacoes/pesos_topsis.csv
python scripts/compare_search_strategies.py --out data/processed/comparacoes/estrategias.csv
python scripts/make_comparisons_doc.py
```

- Os comandos de `evaluate_closed_loop.py` e de `compare_planner_weights.py` são reconstruídos de cada `.json`: levam sempre as partes (`--splits`) e, das outras opções, as que têm gravado um valor diferente do valor por omissão atual (para o modelo e para os ficheiros de cenas e de amostras: `random_forest`, `planning_scenes.pkl` e `planning_samples.csv`). Para uma execução sem `.json`, é o comando com que ela se pede.
- `--max-scenes`, `--workers`, `--bootstrap` e `--max-oracle-rate` não ficam gravados no `.json`. O número de cenas com episódios está na tabela acima.
- O `.json` não regista se as verificações automáticas de `evaluate_closed_loop.py` passaram, e os ficheiros de uma execução que as falhou ficam gravados na mesma. Este script repete a do futuro real: recusa uma execução do A* que, conhecendo o futuro real e os sinais, colida em mais de 2,0% dos episódios (`--max-oracle-rate`; no planeador TOPSIS essa taxa é um resultado, não uma verificação). A do condutor real (0 colisões) não está nos resultados: só se confirma no registo de cada execução.
- Para obter os mesmos números é preciso o código do commit indicado e os mesmos ficheiros de cenas e de amostras. Quando não são os ficheiros por omissão, aparecem nos comandos só pelo nome: o caminho gravado é o do computador onde a execução correu.
- O commit é lido no fim da execução, quando os resultados são gravados. Se o repositório mudou enquanto ela corria, ou tinha alterações por commitar, o código que correu não é exatamente o desse commit: o `.json` não o distingue.
