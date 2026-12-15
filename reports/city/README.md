# Validação da City

[Tempos e ocorrências por execução](runs.csv) · [Scores e tempos por manobra](instances.csv)

No quinto ciclo, as três execuções somaram 270 s simulados e 15 manobras concluídas com 100/100. Não houve colisões, contactos com peões ou infrações de vermelho e STOP. A seed 5 percorreu 737 m em 180 s simulados e concluiu 11 manobras, incluindo a primeira viragem à esquerda em 19,317 s com 3,367 s de paragem contínua. Na versão inicial, a mesma seed percorreu 788 m com duas infrações de STOP.

Os ciclos 1 e 2 usam o mapa City completo, trânsito, peões e ciclistas, com as mesmas seeds, frequência de planeamento e duração simulada. O primeiro usa a versão inicial e o segundo usa o classificador e a regra de STOP revistos. O ciclo 3 testa situações isoladas sem outros agentes, para garantir que a viragem à esquerda e a paragem antes do vermelho são exercitadas. O ciclo 4 repete a seed 5 por inteiro, os primeiros 45 s das outras seeds e os casos isolados com o limite de velocidade aplicado na aproximação de um STOP. O ciclo 5 repete a seed 5 por inteiro e os primeiros 45 s das outras seeds com a correção de cedência de passagem nos cruzamentos de prioridade. A aplicação Angular foi testada localmente no browser, incluindo câmara, pausa, velocidade, reinício e painel de planeamento.

Na seed 5, a auditoria do ciclo 1 detetou duas paragens em STOP demasiado curtas. No ciclo 2, o veículo ultrapassou a linha com a frente e ficou bloqueado no STOP. A travagem antes da linha resolveu esse bloqueio no ciclo 4. A mudança no percurso expôs uma colisão num cruzamento de prioridade aos 94,1 s. O veículo principal ficou imobilizado e houve dois contactos com peões. No ciclo 5, o trânsito da via secundária mantém o STOP enquanto se aproxima trânsito na via prioritária.

O classificador prevê se outro veículo vai parar perto de um STOP. A versão revista usa tempo estimado até à linha, margem de travagem, mudança relativa de velocidade e os valores absolutos do desvio lateral e da rotação. Os parâmetros foram escolhidos na validação, com separação por cenário. O teste reservado usou 1 151 observações de 91 cenários Waymo, com uma divisão de 25% por `scenario_id` e seed 42. A validação interna usou 25% dos cenários restantes e seed 61.

| Métrica no teste reservado | Anterior | Revisto |
| --- | ---: | ---: |
| Precisão média (AP) ↑ | 0,9773 | 0,9800 |
| ROC AUC ↑ | 0,9900 | 0,9910 |
| Brier ↓ | 0,0377 | 0,0351 |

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
