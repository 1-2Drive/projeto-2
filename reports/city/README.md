# Validação da City

[Tempos e ocorrências por execução](runs.csv) · [Scores e tempos por manobra](instances.csv)

**Validação atual: [ciclo 18](#ciclo-18-o-planeador-passa-sem-proteções).** Só os JSON do ciclo 18 estão versionados. Os JSON e logs referidos nas secções dos ciclos anteriores saíram do repositório: os resumos ficam nos CSV e os ficheiros brutos no histórico deste PR.

No quinto ciclo, as três execuções somaram 270 s simulados e 15 manobras concluídas com 100/100. Não houve colisões, contactos com peões ou infrações de vermelho e STOP. A seed 5 percorreu 737 m em 180 s simulados e concluiu 11 manobras, incluindo a primeira viragem à esquerda em 19,317 s com 3,367 s de paragem contínua. Na versão inicial, a mesma seed percorreu 788 m com duas infrações de STOP.

Os ciclos 1 e 2 usam o mapa City completo, trânsito, peões e ciclistas, com as mesmas seeds, frequência de planeamento e duração simulada. O primeiro usa a versão inicial e o segundo usa o classificador e a regra de STOP revistos. O ciclo 3 testa situações isoladas sem outros agentes, para garantir que a viragem à esquerda e a paragem antes do vermelho são exercitadas. O ciclo 4 repete a seed 5 por inteiro, os primeiros 45 s das outras seeds e os casos isolados com o limite de velocidade aplicado na aproximação de um STOP. O ciclo 5 repete a seed 5 por inteiro e os primeiros 45 s das outras seeds com a correção de cedência de passagem nos cruzamentos de prioridade. A aplicação Angular foi testada localmente no browser, incluindo câmara, pausa, velocidade, reinício e painel de planeamento.

Na seed 5, a auditoria do ciclo 1 detetou duas paragens em STOP demasiado curtas. No ciclo 2, o veículo ultrapassou a linha com a frente e ficou bloqueado no STOP. A travagem antes da linha resolveu esse bloqueio no ciclo 4. A mudança no percurso expôs uma colisão num cruzamento de prioridade aos 94,1 s. O veículo principal ficou imobilizado e houve dois contactos com peões. No ciclo 5, o trânsito da via secundária mantém o STOP enquanto se aproxima trânsito na via prioritária.

O classificador prevê se outro veículo vai parar perto de um STOP. A versão revista usa tempo estimado até à linha, margem de travagem, mudança relativa de velocidade e os valores absolutos do desvio lateral e da rotação. Os parâmetros foram escolhidos na validação, com separação por cenário. O teste reservado usou 1 151 observações de 91 cenários Waymo, com uma divisão de 25% por `scenario_id` e seed 42. A validação interna usou 25% dos cenários restantes e seed 61.

| Métrica no teste reservado | Anterior | Revisto |
| --- | ---: | ---: |
| Precisão média (AP) ↑ | 0,9773 | 0,9800 |
| ROC AUC ↑ | 0,9900 | 0,9910 |
| Brier ↓ | 0,0377 | 0,0351 |

A diferença de AP **não é uma melhoria demonstrada**: num bootstrap por cenário (2 000 reamostragens dos 91 cenários) repetido agora, o AP foi 0,9783 → 0,9801 e o intervalo de 95% da diferença foi [−0,0009; +0,0059], que inclui zero. A linha «Anterior» acima (0,9773) não se reproduziu exatamente.

Cada instância vai dos 25 m finais de aproximação até à saída do cruzamento. O score é **100** se concluir a passagem sem falhas, **0** se ocorrer um contacto ou infração e fica em branco se o teste acabar durante a aproximação ou travessia sem falhas detetadas. São registados o tempo simulado da manobra, a paragem contínua, o estado do semáforo à passagem da frente do veículo e os contactos do ego a 60 Hz. A regra de STOP do simulador exige 2 s consecutivos até 0,3 m/s, nos 6 m anteriores à linha. As infrações deste relatório abrangem vermelho e STOP. O tempo real depende da carga da máquina durante o teste.

Para repetir um teste completo, com a API já a correr:

```sh
cd web
node --no-warnings scripts/sandbox-loop.mjs --source ml --seconds 180 --seed 11 --strict --output ../reports/city/minha-execucao.json
node --no-warnings scripts/sandbox-loop.mjs --source ml --seconds 24 --case stop-left --strict
node --no-warnings scripts/sandbox-loop.mjs --source ml --seconds 24 --case red-right --strict
```

Para arrancar apenas a API da City, executar `python scripts/serve_sandbox.py --city-only`. Os testes no terminal esperam cada decisão para que a carga da máquina não altere o resultado simulado. No browser, a 1×, a City aguarda a decisão pendente quando o plano anterior deixa de estar válido.

## Avaliação prolongada da versão final

O ciclo 6 executou as seeds 1, 2, 3, 5, 6, 7, 11 e 42 durante 600 s simulados cada, totalizando 80 minutos simulados. A versão foi mantida durante esta avaliação. Os tempos e scores foram acrescentados aos CSV acima e os ficheiros JSON e logs de cada execução foram preservados.

Foram concluídas 214 manobras, das quais 210 obtiveram 100/100. Cinco das oito corridas terminaram sem ocorrências. Houve dois contactos com peões e três passagens da frente do veículo com o semáforo vermelho. Não foram detetadas infrações de STOP. Assim, os testes mais longos revelam falhas que ficaram fora das corridas anteriores.

| Seed | Tempo simulado (s) | Tempo real (s) | Manobras concluídas | Contactos | Vermelhos à frente do veículo | STOP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 600 | 576.390 | 26 | 0 | 0 | 0 |
| 2 | 600 | 2653.352 | 32 | 0 | 0 | 0 |
| 3 | 600 | 744.199 | 25 | 0 | 2 | 0 |
| 5 | 600 | 764.373 | 30 | 1 | 1 | 0 |
| 6 | 600 | 773.481 | 26 | 0 | 0 | 0 |
| 7 | 600 | 747.866 | 22 | 0 | 0 | 0 |
| 11 | 600 | 2869.205 | 27 | 1 | 0 | 0 |
| 42 | 600 | 502.586 | 26 | 0 | 0 | 0 |

Na seed 5, um peão contactou o ego parado aos 287,1 s. Na seed 11, um peão em travessia fora da passadeira contactou o ego parado aos 289,7 s. As passagens com vermelho ocorreram nas seeds 3 (duas) e 5 (uma). Os respetivos instantes, aproximações e scores estão em instances.csv. A contagem à frente do veículo usa a linha de paragem, enquanto os contadores originais do simulador verificam a saída da faixa pelo centro do veículo.

O tempo real total foi 9 631,452 s. Inclui variações de carga e possíveis pausas da máquina, pelo que deve ser interpretado como duração observada da execução. Estes resultados cobrem apenas as seeds, durações e infrações verificadas nesta avaliação.

## Correção das ocorrências da avaliação prolongada

A proteção de seguimento do plano abrangia apenas os STOP. Agora também limita a velocidade na aproximação de um vermelho e de um amarelo quando existe distância para parar, mantendo uma margem de 0,5 m para a frente do veículo. A auditoria continua a usar a mesma linha e a mesma regra de pontuação; as infrações anteriores permanecem no ciclo 6.

A proteção dos peões só atuava nos primeiros 1,5 m de travessia. Agora verifica a caixa orientada dos veículos durante toda a travessia, incluindo carros imobilizados. Se um carro parado bloquear o percurso, o peão contorna a extremidade mais próxima e regressa ao percurso original, verificando espaço livre a cada passo. A posição é integrada à velocidade de marcha, sem saltar sobre o obstáculo.

No ciclo 7 intermédio, impedir apenas a aproximação do peão ao carro evitou contactos, mas criou uma fila bloqueada na seed 3: o ego terminou 600 s com apenas 544 m percorridos e oito manobras concluídas. O JSON e log `cycle-7-ml-seed-3` preservam esta regressão. Essa versão não foi considerada a correção final. A reprodução com desvio do peão já percorreu 660 m aos 180 s, passando o ponto de bloqueio.

Os novos testes de regressão falham no simulador anterior e passam na versão corrigida: o plano que continua a acelerar não passa a frente no vermelho, e os peões a meio de uma passadeira ou travessia fora dela completam o percurso à volta de um carro parado sem sobreposição. Os quatro testes Node anteriores continuam a passar. O modo `--strict` agora interrompe imediatamente o teste se uma decisão falhar, impedindo uma avaliação longa involuntariamente feita pelo IDM.

A avaliação seguinte (ciclo 8) expôs outro caso de STOP na seed 2: aos 20,717 s, um carro entrou no cruzamento e atingiu o ego parado durante a viragem à esquerda. A autorização de entrada tinha sido obtida antes de o ego iniciar a travessia e nunca era revalidada. A versão seguinte revoga essa autorização se o cruzamento ficar ocupado ou se se aproximar trânsito prioritário, até a frente do veículo se comprometer com a entrada. O novo teste de regressão reproduz a autorização desatualizada; também falha na versão anterior. A reprodução dos primeiros 30 s da seed 2 passou sem contactos, com 60 decisões ML e zero falhas.

A cedência a um veículo parado dentro do cruzamento usava um raio fixo de 2,6 m, que não cobria a caixa do ego quando estava na diagonal. A verificação passou a usar a caixa orientada do veículo parado, alargada pela meia largura do veículo que se aproxima e uma margem de 0,3 m. Um teste reproduz a disposição dos dois carros no contacto da seed 2 e exige seis segundos sem sobreposição, com paragem do carro que se aproxima. A versão completa passa os oito testes Node.

O ciclo 8 completo somou 80 minutos simulados e 218 manobras concluídas, 216 com score 100. Não houve contactos com peões nem infrações de vermelho ou STOP. Houve dois contactos com outros veículos, nas seeds 1 e 2, ambos com o ego parado, que motivaram as correções adicionais acima. A seed 7 terminou com uma travessia incompleta e paragem prolongada aos 1 273 m; os tempos e o score em branco dessa instância foram preservados. Os oito JSON e logs `cycle-8-seed-*` registam esta versão intermédia, que não é apresentada como a validação final.

Para apoiar a depuração sem repetir uma corrida inteira, `sandbox-loop.mjs --snapshot caminho.json` guarda a cada 30 s o estado dos veículos, peões e plano. Estes diagnósticos opcionais não alteram a simulação nem a auditoria.

No ciclo 10, as quatro corridas completas (seeds 2, 3, 6 e 7) terminaram sem contactos ou infrações, mas as seeds 3 e 6 ficaram bloqueadas. Os JSON e logs dessas quatro corridas estão preservados. Os ensaios interrompidos dos ciclos 9 e 10 não são apresentados como corridas completas nos CSV.

A revogação de uma autorização STOP passou a respeitar a distância de travagem a 3 m/s² e a margem de 0,5 m: quando já não consegue parar antes da linha, o veículo termina a entrada. O teste de regressão também verifica este caso de compromisso tardio. Na previsão de ciclistas, um ciclista observado parado durante o último segundo, até 6 m antes de um STOP e alinhado com a linha, mantém a trajetória aprendida, mas deixa de receber uma segunda trajetória sintética que o fazia avançar a velocidade de marcha. Essa intenção adicional bloqueava indefinidamente o ego ao qual o ciclista estava a ceder passagem. Os quatro novos casos Python cobrem o ciclista parado no STOP, o ciclista em movimento, a linha já passada e o peão parado, preservando a previsão aprendida em todos.

Uma reprodução do estado bloqueado da seed 6, com históricos inicializados a partir dos estados correntes e eventos aleatórios desativados, retomou a marcha e percorreu 98 m em 15 s, com 30 decisões ML e sem contactos ou infrações (`cycle-11-recovery-seed-6.json`). É um diagnóstico de recuperação e não entra nos scores das corridas longas.

A interface foi executada no Chrome com a API online e condução `A* plan, ML predictions`. Foram verificadas mudança de câmara, pausa, retoma, reinício e atualização das métricas. Passaram 99 testes Angular, a compilação web e 141 testes Python de sandbox, planeamento de velocidade e regras de avaliação. Com Node 26 foi usado `NODE_OPTIONS=--no-experimental-webstorage` nos testes Angular para disponibilizar o `localStorage` do jsdom. O ambiente Python usa Python 3.11.18, NumPy 2.4.6, pandas 2.3.3 e scikit-learn 1.7.2.

## Ciclos 11 a 13: dois contactos, uma passagem com vermelho e dois bloqueios

Os ciclos 11 e 12 repetiram as oito seeds (1, 2, 3, 5, 6, 7, 11 e 42) durante 600 s simulados, com quatro APIs locais em paralelo e 1 200 decisões ML por corrida, sem decisões falhadas nem uso do IDM de recurso. Nenhum dos dois passou na totalidade, e as causas foram reproduzidas com a mesma seed (a simulação é determinística) usando `sandbox-loop.mjs --trace`, que regista o ego, os peões e veículos escolhidos.

- **Ciclo 11** (231 manobras concluídas, 230 com score 100): um contacto com um peão na seed 1 (aos 548 s) e a seed 5 bloqueada aos 1 560 m durante cerca de 120 s.
- **Ciclo 12** (212 concluídas, 211 com score 100): uma passagem da frente com o vermelho na seed 6 (aos 246 s, a 0,47 m/s) e a seed 5 bloqueada aos 1 042 m desde cerca dos 390 s. Estas duas versões intermédias ficam preservadas em `cycle-11-*` e `cycle-12-*`, mas não são a validação final.

Causas e correções:

1. **Contacto com o peão (seed 1).** O ego, parado à saída do STOP, arrancou com um peão parado 0,8 m à frente do para-choques. O peão tinha parado por causa do ego (um peão não anda contra a lateral de um carro), e o modelo de peões não o previu como travessia. O simulador só travava por peões segundo essa previsão. Agora o ego tem uma última proteção física: o plano não pode acelerar nem avançar para uma pessoa na faixa que vai varrer, e trava com a margem de 0,5 m. Os peões esperam ou contornam o carro parado, portanto não há bloqueio mútuo.
2. **Bloqueio por cruzamento (seed 5, ciclo 11).** Dois carros, um vindo de cada STOP do mesmo cruzamento, foram libertados no mesmo instante, com trajetórias que se cruzam. Chocaram dentro do cruzamento, ficaram sobrepostos e pararam para sempre, bloqueando todas as aproximações. A regra dava prioridade a quem esperou mais tempo, mas dois carros com o mesmo tempo de espera, ou um já libertado e a rolar para a linha, não se viam. Agora um carro libertado conta como ocupação para os outros STOP do cruzamento e o empate é decidido pelo identificador.
3. **Amarelo que passou a vermelho (seed 6, ciclo 12).** O ego decidiu travar num amarelo ainda exequível, mas à medida que a distância diminuía o teste passava a "não consigo parar" e deixava de travar; o semáforo mudou para vermelho com a frente a 0,2 m da linha, e o ego atravessou-a a 0,47 m/s. Um amarelo em que o ego decidiu parar passou a ser mantido como paragem até à linha.
4. **Peão imobilizado a contornar um carro (seed 5, ciclo 12).** O desvio do peão tinha sido planeado quando o carro estava parado, mas o carro moveu-se a rodar à direita; o desvio passou a bater no novo retângulo do carro, o peão parou, e o carro parou à espera do peão. Um desvio bloqueado durante mais de 1,5 s é replaneado com mais folga. **Limitação:** o teste de regressão que escrevi para este caso passa também sem a correção (não consegui reproduzir a geometria exata num teste unitário); a validação desta correção é a seed 5 do ciclo 13, que passou de 1 042 m para 1 831 m sem bloqueio.

Os novos testes Node para os pontos 1 a 3 falham sem a correção e passam com ela (13 testes Node passam em conjunto).

### Ciclo 13: avaliação final desta versão

| Seed | Simulado (s) | Real (s) | Distância (m) | Velocidade média (km/h) | Manobras concluídas | Score 100 | Contactos | Vermelhos à frente | STOP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 600 | 267.448 | 1756 | 10.5 | 26 | 26 | 0 | 0 | 0 |
| 2 | 600 | 289.170 | 1962 | 11.8 | 28 | 28 | 0 | 0 | 0 |
| 3 | 600 | 290.578 | 1936 | 11.6 | 29 | 29 | 0 | 0 | 0 |
| 5 | 600 | 269.908 | 1831 | 11.0 | 27 | 27 | 0 | 0 | 0 |
| 6 | 600 | 287.806 | 1520 | 9.1 | 22 | 22 | 0 | 0 | 0 |
| 7 | 600 | 288.003 | 1661 | 10.0 | 25 | 25 | 0 | 0 | 0 |
| 11 | 600 | 268.123 | 1943 | 11.7 | 28 | 28 | 0 | 0 | 0 |
| 42 | 600 | 270.387 | 1619 | 9.7 | 24 | 24 | 0 | 0 | 0 |

Foram verificados os oito JSON: 600 s simulados, 1 200 decisões, zero decisões falhadas, fallback 0, zero contactos a 60 Hz, zero vermelhos à frente do veículo, zero infrações de STOP e zero contadores do simulador. Concluíram-se 209 manobras, todas com 100/100. Quatro corridas terminaram com uma aproximação ainda em curso (seeds 2, 6, 11 e 42), que fica sem score; os tempos e scores por manobra estão em `instances.csv` (ciclos 12 e 13 incluídos) e os totais em `runs.csv`. Os casos isolados `cycle-13-stop-left` e `cycle-13-red-right` (24 s) passaram, com a primeira manobra a 100/100 em ambos.

O tempo real somado foi 2 231,423 s com quatro corridas em paralelo; não é o tempo decorrido nem uma comparação com outro PC. A distância média por corrida (1 779 m) é inferior à do ciclo 11 (1 968 m): as correções tornam o ego mais cauteloso (mais paragens à espera de outros veículos e peões), e a velocidade média por corrida fica entre 9 e 12 km/h. Score 100 não prova fluidez, e a mesma seed não executa exatamente as mesmas manobras quando o comportamento muda. Estes resultados cobrem apenas as seeds, a duração e as regras verificadas (contactos do ego, vermelho e STOP).

No Chrome, a City correu com a API online, `A* plan, ML predictions`, o ego a parar num STOP com peões na passadeira, e métricas sem falhas. Observação feita com a versão corrigida do simulador. Passaram 13 testes Node, 99 Angular, a compilação web e 141 testes Python. Um 404 de `renault_clio_moschino.glb` na consola é um modelo 3D opcional ausente, sem efeito na simulação.

### Ciclo 15: primeira medição sem proteções

Este ciclo responde à revisão do PR. A auditoria passou a contar quantas vezes cada proteção do ego (travagem antes da linha e peão na trajetória) baixa a aceleração pedida pelo planeador, e `sandbox-loop.mjs --no-guards` corre o planeador sem elas. Passou também a medir o maior tempo sem progresso fora de vermelho ou amarelo (`maxBlockedS`); acima de 90 s a corrida chumba.

Alterações do simulador e da City desde o ciclo 13:

- a proteção dos peões segue a trajetória planeada (também nas curvas);
- uma autorização STOP revogada já não exige uma segunda paragem de 2 s;
- o desvio de um peão é replaneado no máximo quatro vezes e tenta o outro lado se houver um carro parado;
- o ciclista parado no STOP deixa de contar como travessia também para o trânsito;
- um plano que em todo o horizonte não passa de 0,3 m/s mantém o ego parado. No ciclo 14, um rastejar constante de 0,27 m/s levou o ego contra um ciclista parado (seed 3, aos 186 s);
- a 1×, a City deixa de esperar por uma decisão ao fim de 2 s.

Oito seeds × 600 s, 1 200 decisões por corrida, zero falhadas.

| Seed | Com proteções: manobras / score 100 | Distância (m) | Maior tempo sem progresso (s) | Intervenções STOP/vermelho · peão | Sem proteções: manobras | Distância (m) | Sem progresso (s) | Passou sem proteções |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 28 / 28 | 1915 | 11,617 | 2 · 1 | 23 | 1610 | 12,6 | sim |
| 2 | 24 / 24 | 1637 | 27,683 | 3 · 3 | 1 | 104 | 486,317 | não |
| 3 | 28 / 28 | 1895 | 21,083 | 4 · 1 | 13 | 898 | 299,367 | não |
| 5 | 24 / 24 | 1678 | 12,45 | 5 · 0 | 0 | 35 | 581,217 | não |
| 6 | 23 / 23 | 1563 | 16,35 | 4 · 1 | 11 | 769 | 301,783 | não |
| 7 | 24 / 24 | 1588 | 21,183 | 5 · 1 | 0 | 35 | 579,2 | não |
| 11 | 27 / 27 | 1842 | 13,583 | 7 · 0 | 27 | 1859 | 13,583 | não |
| 42 | 24 / 24 | 1658 | 19,083 | 3 · 0 | 19 | 1316 | 128,583 | não |

**Com proteções:** as 8 corridas passam, 202 manobras concluídas, todas com 100/100, sem contactos, vermelhos, STOP ou bloqueios. Os casos `stop-left` e `red-right` também passam. Mas nenhuma corrida é `unassisted`: em todas o planeador precisou de pelo menos uma intervenção.

**Sem proteções:** só a seed 1 passa. As seeds 3, 5, 6 e 7 ultrapassam um STOP sem autorização e ficam paradas (nas seeds 5 e 7 aos 35 m). A seed 2 fica bloqueada aos 104 m, a 11 tem uma passagem com vermelho e um STOP, e a 42 passa 129 s sem progresso. **Portanto os 100/100 dependem das proteções do simulador e não demonstram que o planeador A*/ML, sozinho, conduz com segurança.** Corrigir o planeador nas paragens fica para trabalho seguinte.

A regra de prioridade do STOP só olha para a faixa de aproximação. Neste mapa isso chega: as vias prioritárias têm 53 m e a janela (8 m + 3 s de marcha) vai no máximo a 45,5 m, o que um teste Node passa a garantir.

Limitações: a métrica de bloqueio ignora o tempo em vermelho ou amarelo; são 8 seeds de uma cidade sintética. O tempo parado por manobra está em `instances.csv` (`stopped_s`).

### Ciclo 18: o planeador passa sem proteções

O ciclo 15 mostrou que só 1 das 8 seeds passava sem proteções. Causas encontradas nos traços e corrigidas (os ciclos 16 e 17 foram passos intermédios):

1. **Planeador, linha de paragem:** um ego parado que passasse por milímetros o ponto de espera (0,5 m antes da linha) deixava de ter essa restrição e avançava até o centro chegar à linha, onde o STOP já não o autorizava.
2. **Regra do STOP, autorização revogada no arranque:** o ego podia parar pouco depois da linha e nunca mais ser autorizado. Quem já cumpriu a paragem pode voltar a ser autorizado enquanto o centro não passar a linha.
3. **Amarelo:** o ego arrancava num amarelo quase parado e desistia a meio. A observação enviada ao planeador passa a marcar como paragem um amarelo para o qual ainda se consegue travar a 2,5 m/s².
4. **Fila no STOP:** um carro autorizado atrás bloqueava o da frente, e ficavam à espera um do outro. Só o primeiro da fila é autorizado.

Oito seeds × 600 s, 1 200 decisões por corrida, zero falhadas.

| Seed | Com proteções: manobras / score 100 | Distância (m) | Sem progresso (s) | Intervenções STOP/vermelho · peão | Sem proteções: manobras / score 100 | Distância (m) | Sem progresso (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 23 / 23 | 1611 | 12,45 | 0 · 1 | 24 / 24 | 1648 | 12,45 |
| 2 | 23 / 23 | 1601 | 17,867 | 1 · 2 | 24 / 24 | 1635 | 17,867 |
| 3 | 28 / 28 | 1895 | 21,083 | 4 · 1 | 26 / 26 | 1768 | 21,083 |
| 5 | 29 / 29 | 1983 | 19,25 | 4 · 2 | 29 / 29 | 1944 | 14,267 |
| 6 | 29 / 29 | 1986 | 16,35 | 2 · 2 | 24 / 24 | 1633 | 21,717 |
| 7 | 21 / 21 | 1449 | 12,683 | 2 · 1 | 24 / 24 | 1670 | 15,383 |
| 11 | 22 / 22 | 1542 | 13,583 | 1 · 0 | 22 / 22 | 1542 | 13,583 |
| 42 | 24 / 24 | 1664 | 19,083 | 3 · 0 | 24 / 24 | 1664 | 19,083 |

As 16 corridas passam: 199 manobras concluídas com proteções e 197 sem, sem contactos, vermelhos, STOP falhados ou bloqueios. Os casos `stop-left` e `red-right` passam. Os CSV incluem os ciclos 14, 15 e 18.

Com proteções, elas ainda intervêm pontualmente, por isso essas corridas não são `unassisted`. As limitações mantêm-se: são 8 seeds de uma cidade sintética, as correções foram feitas sobre essas mesmas seeds (não há seeds reservadas) e a métrica de bloqueio ignora o tempo em vermelho ou amarelo.
