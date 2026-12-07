# UI 3D (Angular): sandbox ao vivo

Aplicação web em `web/` que mostra em 3D um carro autónomo (o ego) a conduzir sozinho numa cidade sintética, com trânsito e peões que reagem. A cidade é simulada no browser. As decisões do ego vêm do servidor Python ([servidor_sandbox.md](servidor_sandbox.md)), com o modelo de previsão ([modelos_previsao.md](modelos_previsao.md)) e o A\* do benchmark. Por cima da cena, a UI mostra o que o planeador calculou: o plano, as trajetórias previstas e o cone de incerteza.

O histórico das decisões e dos passos de construção está no [README_UI_3D.md](../README_UI_3D.md). A UI começou como um *replay* de cenários Waymo, removido a 7 de dezembro de 2026. Hoje só mostra o sandbox.

## Como correr

Precisa de Node 22 e do servidor Python a correr.

```bash
# 1. Servidor de decisão, na raiz do projeto (treina os modelos em ~20 s)
.venv/bin/python scripts/serve_sandbox.py

# 2. UI, noutro terminal
cd web
npm install                              # o web/.npmrc já tem legacy-peer-deps=true
npm start                                # http://localhost:4200
npm test                                 # testes (Vitest)
npm run build                            # build de produção em web/dist/
npm run sandbox-loop -- --seconds 600    # a mesma condução sem browser (precisa do servidor)
```

A página arranca logo o sandbox. Se o servidor não responder, o ego conduz com o modelo de condução da demo (IDM) e aparece um aviso.

| Atalho | Efeito |
|---|---|
| Espaço | Play / pausa |
| 1 / 2 | Previsão que o planeador usa: ML ou velocidade constante (CV) |
| C | Câmara seguinte (orbital, perseguição, topo) |

| Parâmetro do URL | Efeito |
|---|---|
| `?cam=orbit\|chase\|top` | Câmara inicial (por omissão `chase`) |
| `?mode=ml\|cv` | Previsão inicial (por omissão `ml`) |
| `?server=http://…` | Outro servidor de decisão (por omissão `http://127.0.0.1:8770`) |

Na consola do browser, o `window.p2pUi` dá acesso ao renderer, às camadas e à fábrica de modelos, para depurar.

## Como funciona

```text
Browser                                                      Servidor Python
SandboxService.frame()  (a cada frame do browser)
  ├─ world.step(1/60 s)      sim.js: trânsito, peões, semáforos
  ├─ pilot.tick(1/60 s)      autopilot.js: guarda 1 s de histórico a 10 Hz
  └─ a cada 0,5 s simulados: pilot.replan() ── observação ──►  POST /decide
                                             ◄── decisão ────  plano A*, previsões, cone
     aceleração do ego = acompanhar a velocidade do plano
     (sem plano recente: IDM da demo)

A cada 10 Hz: recordStep() acrescenta um passo ao Scenario ─► camadas 3D e painéis
```

1. **Simulação.** O `SandboxService` cria um `World` do `sim.js` (cidade de 5 × 5 ruas, 32 veículos, peões e semáforos; semente 11). Integra-o a 60 Hz, até 30 passos por frame, à velocidade escolhida no botão (0,25× a 4×).
2. **Piloto.** O `Autopilot` (`autopilot.js`) guarda, para cada veículo e peão, as últimas 11 posições (1 s de histórico mais o presente) a 10 Hz. A cada 0,5 s de tempo simulado, se não houver um pedido pendente, monta uma **observação** e pede uma decisão ao servidor:
   - os utilizadores da estrada a menos de 60 m;
   - os 60 m da rota à frente do ego (o caminho do A\*);
   - o limite de velocidade;
   - a linha de paragem (vermelho, saída do cruzamento bloqueada ou destino), nunca mais perto do que a distância a que o ego ainda consegue parar;
   - a fonte de previsão (`ml` ou `cv`).

   O formato está em [servidor_sandbox.md](servidor_sandbox.md).
3. **Seguir o plano.** O ego continua nas faixas da sua rota. Só a aceleração vem do plano: tenta ter, 0,1 s depois, a velocidade que o plano pede, entre −6 e +3 m/s². Um plano com mais de 1,5 s deixa de ser seguido e o IDM da demo toma conta.
4. **Registo.** A cada 10 Hz, o `recordStep()` acrescenta um passo a um `Scenario` que cresce no próprio objeto: as posições de todos e o estado dos semáforos. Cada decisão recebida vira uma `PlanningScene` (o caminho, as previsões, o cone e o plano). Ficam só as últimas 40.
5. **Desenho.** A cena mostra o passo anterior ao último registado, para interpolar as posições entre registos. As camadas leem o `Scenario` e a decisão ativa em cada frame.

## Estrutura

| Pasta / ficheiro | O que tem |
|---|---|
| `src/app/app.ts` | Componente raiz: monta o canvas e os painéis, arranca o sandbox e trata os atalhos de teclado |
| `src/app/sandbox/` | A simulação e a condução: `sandbox.service.ts`, `autopilot.js`, `sim.js`, `city-map.js` |
| `src/app/sandbox/city3d/` | A cidade em 3D como na demo: estradas, passeios, parques, mobiliário, árvores e prédios |
| `src/app/scene/` | A cena Three.js (classes TypeScript sem Angular): renderer, câmaras e camadas |
| `src/app/scene/look/` | Céu, luzes, texturas, rig dos carros (rodas que viram e rodam) e o andar dos peões |
| `src/app/components/` | Os painéis da interface |
| `src/app/services/` | O estado partilhado, em signals |
| `src/app/models/` | Os tipos (`Scenario`, `PlanningScene`, modos, câmaras, camadas) |
| `scripts/sandbox-loop.mjs` | A condução em malha fechada em Node, sem browser |
| `public/models/` | Os modelos glTF, com as licenças em `CREDITS.md` |
| `public/demo/` | O protótipo original em three.js puro, sem Angular (referência visual) |

### Código JavaScript partilhado com o Node

O `sim.js`, o `autopilot.js`, o `city-map.js` e os ficheiros de `city3d/` são JavaScript simples, com os tipos em ficheiros `.d.ts` ao lado. Assim, a app Angular e o `sandbox-loop.mjs` correm exatamente o mesmo código.

O `sim.js` e os ficheiros de `city3d/` são **cópias** dos da demo (`public/demo/`). As alterações estão descritas no topo de cada ficheiro: o gancho `world.egoControl` para o piloto controlar a aceleração do ego, `desiredSpeed`, `egoStopTarget` e a contagem de vermelhos do ego. A demo fica intacta. Uma correção na demo **não** passa sozinha para a app.

## Serviços (estado)

Todos são `providedIn: 'root'` e expõem signals.

| Serviço | Estado |
|---|---|
| `SandboxService` | A simulação, o piloto e o ciclo de frames. Expõe o estado do servidor (`online` / `offline`), se o ego segue um plano, a última decisão e o resumo da condução. `start()` reinicia a cidade |
| `ScenarioDataService` | O `Scenario` em curso, a `PlanningScene` ativa e um contador de revisões (o cenário muda no próprio objeto, por isso os painéis precisam deste sinal para se atualizarem) |
| `PlaybackService` | O tempo (em passos de 10 Hz), play / pausa e velocidade. É o sandbox que faz avançar o tempo |
| `ViewStateService` | A previsão escolhida (ML / CV), a câmara e as camadas visíveis. Lê `?cam=` e `?mode=` |
| `FeedbackService` | O ecrã de carregamento (com progresso) e os avisos (*toasts*) |

## Cena 3D (`src/app/scene/`)

O `Viewer` cria o `SceneRenderer` depois do primeiro render e liga-o aos signals. Cada camada é uma classe TypeScript com `update(...)`, chamada em cada frame, e `dispose()`.

| Classe | O que desenha |
|---|---|
| `SceneRenderer` | Renderer, céu, nevoeiro, luzes e sombras (o sol acompanha o ego) e as três câmaras. A câmara orbital aproxima-se quando um prédio ficaria entre ela e o ego (`camera-occlusion.ts`) |
| `MapLayer` | A cidade da demo (`city3d/city-map-3d.ts`) e as luzes dos semáforos ao longo do tempo |
| `AgentsLayer` | O ego (Lamborghini Urus), os outros carros (Renault Clio; a mais de 50 m, um carro simplificado) e os peões a andar |
| `PlanningLayer` | O plano como fita ciano, o caminho de referência, as trajetórias previstas (cor da fonte usada para cada obstáculo), um ego "fantasma" a percorrer o plano com a sua caixa e o círculo de 3,5 m, e anéis debaixo dos obstáculos |
| `UncertaintyLayer` | O cone de incerteza do ML (só no modo ML): elipses de 0 a 3 s a partir do intervalo de 80 % a 1 e 3 s, com contornos a 1 e 3 s |
| `VehicleFactory` | Carrega os modelos glTF. Enquanto não chegam, ou se falharem, usa caixas no lugar deles |

As coordenadas seguem a convenção da Waymo (x para leste, y para norte, z para cima, em metros). O `toV3` de `coords.ts` converte-as para os eixos do Three.js (y para cima).

## Componentes

Todos são *standalone* e `OnPush`, com a interface em inglês e o aspeto da demo (cartões translúcidos, botões em pílula).

| Componente | Posição | O que mostra |
|---|---|---|
| `viewer` | Ecrã inteiro | O canvas 3D |
| `title-panel` | Em cima à esquerda | Título, o que está no ecrã e os créditos dos modelos |
| `hud` | Coluna da direita | Câmara, tempo (com a marca LIVE), velocidade do ego, previsão, última decisão e agentes a menos de 50 m |
| `planning-panel` | Coluna da direita (dobrável) | Estado do servidor; se conduz com o plano ou com o IDM; a razão para parar; obstáculos (e quantos com ML); distância mínima prevista; tempo de decisão; distância, velocidade média, colisões, vermelhos e decisões falhadas. Tem o botão "Restart the city" e os botões das camadas (Plans, Predictions, ML cone, Footprint) |
| `sync-charts` | Coluna da direita (dobrável) | Gráficos SVG dos últimos 60 s: velocidade do ego, velocidade planeada e distância ao obstáculo mais próximo (com a linha dos 3,5 m) |
| `help` | Em baixo à esquerda | Os atalhos de teclado |
| `toolbar` | Em baixo ao centro | Câmaras, ML / CV, play / pausa e velocidade |

Abaixo de 860 px de largura, a ajuda e os painéis secundários escondem-se.

## Testes

- **`npm test`:** testes unitários com Vitest e jsdom, nos ficheiros `*.spec.ts` ao lado do código. Cobrem os serviços, as camadas (geometria do plano, cone, poses interpoladas, oclusão da câmara), o piloto e o `SandboxService` (com um servidor simulado: online, offline e aviso).
- **`npm run sandbox-loop`:** corre a cidade em Node com o ego conduzido pelo servidor. Espera por cada decisão, por isso a corrida é reproduzível. No fim, mostra a distância, a velocidade média, as colisões, os vermelhos passados pelo ego, a folga mínima e a fração do tempo com o IDM. Opções: `--seconds`, `--source ml|cv`, `--seed`, `--url` e `--idm` (só o IDM, para referência).

## Modelos 3D

| Uso | Ficheiro | Licença |
|---|---|---|
| Ego | `2019_lamborghini_urus.glb` | CC BY 4.0 |
| Outros veículos | `renault_clio_moschino.glb` | Sketchfab Free Standard (não pode ser distribuído isolado) |
| Peões | `man_in_suit.glb` | CC BY 4.0 |

As atribuições estão em `web/public/models/CREDITS.md`. Na mesma pasta há modelos que a app não usa (`modern_bench_1.glb`, `new_york_buildings.glb`, `private_jet.glb`, `realistic_trees_collection.glb`).

## Limitações e trabalho em aberto

- **Corridas longas:** em 600 s simulados ainda há colisões e vermelhos passados pelo ego, a partir dos ~6 minutos. O servidor não falhou nenhuma decisão, por isso a causa está no plano ou na forma como o ego o segue. Os números estão no [README_UI_3D.md](../README_UI_3D.md), secção S2.
- **Só o ego é planeado:** os outros carros conduzem com o IDM da demo. Reagem ao ego, mas não usam previsões.
- **Só local:** o servidor está em `127.0.0.1`. Não há configuração para publicar a app noutro sítio.
- **Cidade sintética:** o modelo foi treinado com dados da Waymo, mas aqui conduz numa grelha regular com trânsito simulado.
- **Cópias da demo:** o `sim.js` e os ficheiros de `city3d/` têm de ser atualizados à mão se a demo mudar.
- **Restos do replay:** o lado Python do replay (`scripts/export_web_scenarios.py`, `src/visualization/web_export.py`) e os dados em `web/public/data/` continuam no repositório, mas a UI já não os lê.
