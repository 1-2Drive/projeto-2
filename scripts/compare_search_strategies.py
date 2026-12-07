"""
Compara as estratégias de pesquisa do planeador nos mesmos problemas reais.

Os problemas são os que o planeador encontra nas cenas: em cada instante de planeamento
de um episódio, os obstáculos previstos (velocidade constante), o caminho, o limite de
velocidade e os semáforos. As cinco estratégias partilham estados, ações e custos:

  astar    f = g + h   (heurística admissível: devolve o plano mais barato)
  uniform  f = g       (custo uniforme, o mesmo que Dijkstra: mesmo plano, mais estados)
  greedy   f = h       (primeiro o melhor, guloso: rápido, sem garantia de qualidade)
  bfs      em largura  (fila: camada a camada, sem olhar aos custos)
  dfs      em profundidade (pilha: desce até ao horizonte, sem olhar aos custos)

Para cada uma mede-se o custo do plano face ao ótimo, os estados expandidos e o tempo.
A pesquisa em largura pode esgotar o limite de estados (--max-expansions): nesse caso
conta como sem plano.

Uso:
    python scripts/compare_search_strategies.py
    python scripts/compare_search_strategies.py --max-problems 300 --max-lateral-offset 1.5
    python scripts/compare_search_strategies.py --strategies astar uniform greedy
"""

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.planning.predictions import ConstantVelocityPrediction  # noqa: E402
from src.planning.scene_log import load_scene_logs  # noqa: E402
from src.planning.scene_planning import (  # noqa: E402
    SimulationConfig,
    episode_start_steps,
    lateral_corridor,
    logged_path,
    speed_limit_at,
    stop_lines_on_path,
)
from src.planning.speed_planner import SEARCH_STRATEGIES, PlannerConfig, SpeedPlanner, StopConstraint  # noqa: E402


def planning_problems(scenes, planner_config, simulation_config, max_problems):
    """Argumentos de `SpeedPlanner.plan` para o primeiro instante de cada episódio possível."""
    source = ConstantVelocityPrediction()
    for scene in scenes:
        ego = scene.ego_index
        _, horizon_steps = planner_config.time_grid(scene.dt)
        every = simulation_config.replan_steps(scene, planner_config)
        lattice = range(every, scene.num_steps, every)
        for step in episode_start_steps(scene, simulation_config, lattice):
            path = logged_path(scene, step)
            position, heading = scene.positions[ego, step], scene.headings[ego, step]
            others = np.array([i for i in range(len(scene.track_ids)) if i != ego], dtype=int)
            near = scene.valid[others, step] & (np.hypot(*(scene.positions[others, step] - position).T) < simulation_config.perception_radius)
            stops = [
                StopConstraint(station, np.full(horizon_steps + 1, line.must_stop[step]))
                for station, line in stop_lines_on_path(scene, path, simulation_config)
            ]
            limit = planner_config.max_lateral_offset
            yield {
                "path": path,
                "start_station": 0.0,
                "start_speed": float(np.hypot(*scene.velocities[ego, step])),
                "ego_size": scene.sizes[ego],
                "obstacles": source.predict(scene, step, others[near], horizon_steps),
                "dt": scene.dt,
                "speed_limit": speed_limit_at(scene, position, heading, simulation_config),
                "stops": stops,
                "corridor": lateral_corridor(scene, path, scene.sizes[ego, 1], limit, simulation_config) if limit > 0 else None,
            }
            max_problems -= 1
            if max_problems <= 0:
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", default=str(ROOT / "data" / "processed" / "planning_scenes.pkl"))
    parser.add_argument("--max-problems", type=int, default=200)
    parser.add_argument("--max-lateral-offset", type=float, default=PlannerConfig().max_lateral_offset)
    parser.add_argument("--horizon", type=float, default=PlannerConfig().horizon)
    parser.add_argument("--max-expansions", type=int, default=PlannerConfig().max_expansions)
    parser.add_argument("--strategies", nargs="+", choices=SEARCH_STRATEGIES, default=list(SEARCH_STRATEGIES),
                        help="estratégias a comparar (o A* é sempre incluído: é a referência do ótimo)")
    parser.add_argument("--out", default=None, help="CSV onde guardar a tabela (opcional)")
    args = parser.parse_args()

    base = PlannerConfig(max_lateral_offset=args.max_lateral_offset, horizon=args.horizon, max_expansions=args.max_expansions)
    strategies = ["astar"] + [s for s in args.strategies if s != "astar"]
    planners = {name: SpeedPlanner(replace(base, search=name)) for name in strategies}
    rows = []
    for problem in planning_problems(load_scene_logs(args.scenes), base, SimulationConfig(), args.max_problems):
        row = {}
        for name, planner in planners.items():
            t0 = time.perf_counter()
            plan = planner.plan(**problem)
            row.update({
                f"{name}_ms": (time.perf_counter() - t0) * 1000.0,
                f"{name}_cost": plan.cost,
                f"{name}_expanded": plan.expanded,
                f"{name}_feasible": plan.feasible,
            })
        rows.append(row)
    results = pd.DataFrame(rows)

    solved = results[results.astar_feasible]
    print(f"Problemas: {len(results)} | com solução (A*): {len(solved)}"
          f" | desvio lateral máximo: {base.max_lateral_offset:g} m | horizonte: {base.horizon:g} s\n")
    table = []
    for name in strategies:
        both = solved[solved[f"{name}_feasible"]]
        ratio = both[f"{name}_cost"] / both.astar_cost.clip(lower=1e-9)
        table.append({
            "estratégia": name,
            "encontra plano (%)": solved[f"{name}_feasible"].mean() * 100,
            "custo / ótimo (média)": ratio.mean(),
            "custo / ótimo (mediana)": ratio.median(),
            "planos ótimos (%)": (ratio <= 1 + 1e-9).mean() * 100,
            "estados expandidos (mediana)": solved[f"{name}_expanded"].median(),
            "tempo (ms, mediana)": solved[f"{name}_ms"].median(),
            "tempo (ms, p95)": solved[f"{name}_ms"].quantile(0.95),
        })
    table = pd.DataFrame(table).round(2)
    print(table.to_string(index=False))
    print("\nO tempo inclui a construção da grelha distância-tempo, que é igual para todas as estratégias.")
    print(f"Limite de estados expandidos por plano: {base.max_expansions}.")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False)
        print(f"Tabela guardada em {args.out}")


if __name__ == "__main__":
    main()
