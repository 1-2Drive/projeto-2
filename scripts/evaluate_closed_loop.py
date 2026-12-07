"""
Avaliação do planeador em ciclo fechado, com as quatro fontes de previsão.

Para cada cena, o veículo percorre o caminho que o veículo real fez e volta a planear a
velocidade a intervalos regulares. Os outros objetos repetem o que fizeram na realidade.
Compara-se o que acontece quando o planeador recebe: nenhuma previsão, velocidade
constante, o modelo aprendido, ou o futuro real.

Há dois modos:

  desenvolvimento (por omissão)  validação cruzada sobre as cenas dadas. As cenas dividem-se
                                 por local: nenhum local é conduzido com um modelo que o viu.
  teste final (--test-scenes)    o modelo treina em todas as cenas de desenvolvimento e conduz
                                 um conjunto de cenas posto de lado. Corre-se uma vez, no fim,
                                 com a configuração já fechada. Cenas de desenvolvimento no
                                 mesmo local de uma cena de teste ficam fora do treino.

No fim correm verificações do próprio teste: aplicado ao condutor real tem de dar zero
colisões, e com o futuro real o planeador tem de ficar abaixo de um limite. Se falharem, o
programa termina com erro. A configuração usada fica guardada ao lado dos resultados.

Requer os ficheiros criados por scripts/extract_planning_scenes.py.

Uso:
    python scripts/evaluate_closed_loop.py
    python scripts/evaluate_closed_loop.py --duration 8 --horizon 5 --workers 4
    python scripts/evaluate_closed_loop.py --test-scenes data/processed/test_scenes.pkl --out data/processed/final_test_results.csv
"""

import argparse
import json
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.trajectory_predictor import MLTrajectoryPredictor
from src.planning.predictions import (
    ConstantVelocityPrediction,
    FeatureSettings,
    LearnedPrediction,
    OraclePrediction,
    StaticPrediction,
)
from src.planning.locations import assert_disjoint, location_groups
from src.planning.scene_log import load_scene_logs
from src.planning.scene_planning import (
    SimulationConfig,
    episode_start_steps,
    replay_logged_driver,
    run_episode,
)
from src.planning.speed_planner import PlannerConfig, SpeedPlanner

OUTCOMES = {
    "at_fault_collision": "colisões por culpa do planeador",
    "other_collision": "embates de um seguidor (não imputáveis)",
    "red_light_crossed": "passagens com vermelho",
}
ORACLE_WITH_SIGNALS = "futuro real + sinais"
# Medidas contínuas por episódio que também levam intervalo de confiança: coluna -> (nome, unidade).
MEASURES = {
    "mean_abs_jerk": ("jerk médio: variação da aceleração por segundo conduzido", "m/s³"),
}


def run_fold(job):
    """Treina o modelo nas cenas de treino e conduz todas as cenas de teste com cada fonte de previsão."""
    scenes, train, planner_config, simulation_config, feature_settings, model_kwargs = job
    warnings.filterwarnings("ignore")
    assert_disjoint(train.scenario_id, [scene.scenario_id for scene in scenes])
    model = MLTrajectoryPredictor(**model_kwargs).fit(train)
    sources = [StaticPrediction(), ConstantVelocityPrediction(), LearnedPrediction(model, feature_settings), OraclePrediction()]
    planner = SpeedPlanner(planner_config)
    rows, checks = [], []
    for scene in scenes:
        first = scene.steps(feature_settings.history)
        every = simulation_config.replan_steps(scene, planner_config)
        for start in episode_start_steps(scene, simulation_config, range(first, scene.num_steps, every)):
            checks.append(replay_logged_driver(scene, start, simulation_config))
            for source in sources:
                rows.append(run_episode(scene, start, source, planner, simulation_config, future_signals=False).as_dict())
            with_signals = run_episode(scene, start, sources[-1], planner, simulation_config, future_signals=True)
            rows.append({**with_signals.as_dict(), "source": ORACLE_WITH_SIGNALS})
    return rows, checks


def bootstrap(results: pd.DataFrame, column: str, sources, n_boot: int, seed: int = 0):
    """IC a 95% por reamostragem dos locais: os episódios da mesma cena, ou de cenas do mesmo local, não são independentes."""
    wide = results.pivot_table(index=["location", "scenario_id", "start_step"], columns="source", values=column, aggfunc="first").astype(float)
    groups = [g.to_numpy() for _, g in wide.groupby(level="location")]
    rng = np.random.default_rng(seed)
    means = np.array([np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean(axis=0) for _ in range(n_boot)])
    order = list(wide.columns)
    rate = {s: np.percentile(means[:, order.index(s)], [2.5, 97.5]) for s in sources}
    diff = {(a, b): np.percentile(means[:, order.index(a)] - means[:, order.index(b)], [2.5, 97.5]) for a, b in combinations(sources, 2)}
    return wide, rate, diff


def measure_lines(results: pd.DataFrame, column: str, unit: str, sources, n_boot: int) -> list[str]:
    """
    Linhas da tabela de uma medida contínua: a média por fonte com IC a 95% por local e, por baixo,
    as diferenças emparelhadas entre fontes (os mesmos episódios conduzidos com cada uma).
    """
    wide, rate, diff = bootstrap(results, column, sources, n_boot)
    width = max(len(s) for s in sources) + 2
    lines = [f"  {s:<{width}}{wide[s].mean():6.2f}  [{rate[s][0]:.2f}; {rate[s][1]:.2f}]" for s in sources]
    lines.append(f"  diferenças emparelhadas ({unit}; IC 95% por local):")
    for a, b in combinations(sources, 2):
        lo, hi = diff[(a, b)]
        flag = "" if lo <= 0 <= hi else "  <- o intervalo exclui o zero"
        lines.append(f"    {a} - {b}: {wide[a].mean() - wide[b].mean():+.2f} [{lo:+.2f}; {hi:+.2f}]{flag}")
    return lines


def main():
    planner_defaults, simulation_defaults = PlannerConfig(), SimulationConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", default=str(ROOT / "data" / "processed" / "planning_scenes.pkl"))
    parser.add_argument("--samples", default=str(ROOT / "data" / "processed" / "planning_samples.csv"))
    parser.add_argument("--out", default=str(ROOT / "data" / "processed" / "closed_loop_results.csv"))
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-scenes", type=int, default=None)
    # Qualquer parâmetro do planeador ou da simulação pode ser mudado na linha de comandos.
    for config in (planner_defaults, simulation_defaults):
        for f in fields(config):
            value = getattr(config, f.name)
            if isinstance(value, (int, float, str)) and not isinstance(value, bool):
                parser.add_argument(f"--{f.name.replace('_', '-')}", type=type(value), default=value)
    feature_defaults = FeatureSettings()
    for f in fields(feature_defaults):
        parser.add_argument(f"--feature-{f.name.replace('_', '-')}", type=float, default=getattr(feature_defaults, f.name))
    parser.add_argument("--model", default="random_forest")
    parser.add_argument("--test-scenes", default=None, help="cenas postas de lado para o teste final (ficheiro de extract_planning_scenes.py)")
    parser.add_argument("--max-oracle-rate", type=float, default=0.02,
                        help="verificação: fração máxima de episódios com colisão quando o planeador conhece o futuro real")
    args = parser.parse_args()

    def from_args(config):
        names = [f.name for f in fields(config) if hasattr(args, f.name)]
        return type(config)(**{**{f.name: getattr(config, f.name) for f in fields(config)}, **{n: getattr(args, n) for n in names}})

    planner_config, simulation_config = from_args(planner_defaults), from_args(simulation_defaults)
    feature_settings = FeatureSettings(**{f.name: getattr(args, f"feature_{f.name}") for f in fields(feature_defaults)})
    scenes = load_scene_logs(args.scenes)[: args.max_scenes]
    test_scenes = load_scene_logs(args.test_scenes) if args.test_scenes else []
    for scene in {scene.dt: scene for scene in scenes + test_scenes}.values():
        try:
            simulation_config.episode_steps(scene)
            simulation_config.replan_steps(scene, planner_config)
        except ValueError as exc:
            parser.error(str(exc))
    assert_disjoint([s.scenario_id for s in scenes], [s.scenario_id for s in test_scenes])
    samples = pd.read_csv(args.samples, dtype={"scenario_id": "string"})
    samples = samples[samples.scenario_id.isin({s.scenario_id for s in scenes})]
    location = location_groups(list(scenes) + list(test_scenes))
    samples = samples.assign(location=samples.scenario_id.map(location))
    model_kwargs = {"model_type": args.model}
    common = (planner_config, simulation_config, feature_settings, model_kwargs)
    print(f"Cenas de desenvolvimento: {len(scenes)} em {len({location[s.scenario_id] for s in scenes})} locais | amostras de treino: {len(samples)}")

    jobs = []
    if test_scenes:
        test_locations = {location[s.scenario_id] for s in test_scenes}
        train = samples[~samples.location.isin(test_locations)]
        print(f"Teste final: {len(test_scenes)} cenas em {len(test_locations)} locais | "
              f"amostras de treino fora desses locais: {len(train)} de {len(samples)}")
        assert_disjoint(train.location, test_locations, "locais")
        jobs.append((test_scenes, train, *common))
    else:
        places = np.array([location[s.scenario_id] for s in scenes])
        for idx_train, idx_test in GroupKFold(n_splits=args.splits).split(scenes, groups=places):
            assert_disjoint(places[idx_train], places[idx_test], "locais")
            train = samples[samples.location.isin(set(places[idx_train]))]
            jobs.append(([scenes[i] for i in idx_test], train, *common))

    t0 = time.time()
    rows, checks = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (fold_rows, fold_checks) in enumerate(pool.map(run_fold, jobs)):
            rows.extend(fold_rows)
            checks.extend(fold_checks)
            print(f"  parte {i + 1}/{len(jobs)}: {len(rows)} episódios ({time.time() - t0:.0f} s)", flush=True)
    if not rows:
        parser.error("nenhuma cena tem um episódio com a duração e os critérios selecionados")
    results = pd.DataFrame(rows)
    results["location"] = results.scenario_id.map(location)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)
    evaluated = test_scenes or scenes

    # A configuração com que estes resultados foram obtidos fica ao lado deles.
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    record = {
        "modo": "teste final" if test_scenes else "desenvolvimento (validação cruzada por local)",
        "commit": commit,
        "cenas": args.scenes, "amostras": args.samples, "cenas_de_teste": args.test_scenes,
        "planeador": asdict(planner_config), "simulacao": asdict(simulation_config),
        "previsao": asdict(feature_settings), "modelo": model_kwargs, "partes": len(jobs),
        "sinais_futuros": {"comparacao_principal": False, "analise_isolada": ORACLE_WITH_SIGNALS},
    }
    Path(args.out).with_suffix(".json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    sources = list(dict.fromkeys(results.source))
    primary = [s for s in sources if s != ORACLE_WITH_SIGNALS]
    primary_results = results[results.source.isin(primary)]
    episodes = results.groupby(["scenario_id", "start_step"]).ngroups
    print(f"\nCenas sem nenhum episódio (veículo parado ou cena curta): {len(evaluated) - results.scenario_id.nunique()}")
    print(f"Episódios: {episodes} por fonte, em {results.scenario_id.nunique()} cenas "
          f"({simulation_config.duration:g} s cada, novo plano a cada {simulation_config.replan_interval:g} s, "
          f"horizonte de {planner_config.horizon:g} s)")

    for column, label in OUTCOMES.items():
        wide, rate, diff = bootstrap(primary_results, column, primary, args.bootstrap)
        print(f"\n== {label} (% dos episódios; IC 95% por local)")
        for s in primary:
            print(f"  {s:<22}{wide[s].mean() * 100:6.1f}  [{rate[s][0] * 100:.1f}; {rate[s][1] * 100:.1f}]  ({int(wide[s].sum())} episódios)")
        if column != "at_fault_collision":
            continue
        # Os episódios da mesma cena sobrepõem-se no tempo, por isso um teste que os trate como
        # independentes (McNemar, por exemplo) seria otimista. A reamostragem por local não tem esse problema.
        print("  diferenças emparelhadas (pontos percentuais; IC 95% por local):")
        for a, b in combinations(primary, 2):
            lo, hi = diff[(a, b)] * 100
            flag = "" if lo <= 0 <= hi else "  <- o intervalo exclui o zero"
            print(f"    {a} - {b}: {(wide[a].mean() - wide[b].mean()) * 100:+.1f} [{lo:+.1f}; {hi:+.1f}]{flag}")

    for column, (label, unit) in MEASURES.items():
        print(f"\n== {label} ({unit}, média por episódio; IC 95% por local)")
        print("\n".join(measure_lines(primary_results, column, unit, primary, args.bootstrap)))

    oracle_pair = [OraclePrediction.name, ORACLE_WITH_SIGNALS]
    print("\n== efeito isolado de conhecer os sinais futuros")
    for column, label in OUTCOMES.items():
        wide, _, diff = bootstrap(results[results.source.isin(oracle_pair)], column, oracle_pair, args.bootstrap)
        lo, hi = -diff[tuple(oracle_pair)][::-1] * 100
        change = (wide[ORACLE_WITH_SIGNALS].mean() - wide[OraclePrediction.name].mean()) * 100
        print(f"  {label}: {change:+.1f} pp [{lo:+.1f}; {hi:+.1f}]")

    summary = results.assign(progress_ratio=results.progress / results.logged_progress.clip(lower=1e-6)).groupby("source", sort=False).agg(
        progresso_vs_real=("progress_ratio", "median"),
        travagens_fortes=("hard_brake_steps", "mean"),
        aceleracao_media=("mean_abs_acceleration", "mean"),
        jerk_medio=("mean_abs_jerk", "mean"),
        planos_sem_solucao=("infeasible_plans", "mean"),
        limite_da_pesquisa=("search_limits", "mean"),
        fim_do_caminho=("left_logged_path", "mean"),
        segundos_simulados=("simulated_time", "mean"),
        estados_expandidos=("mean_expanded", "mean"),
        desvio_lateral_max=("max_lateral_offset", "mean"),
    )
    print("\n== condução (médias por episódio; progresso = mediana da distância percorrida face ao veículo real)")
    print(summary.round(2).to_string())

    # Latência: quanto tempo cada ciclo de replaneamento demora neste computador. Os valores são
    # médias por episódio; a mediana e o percentil 95 descrevem os episódios, o máximo é o pior ciclo.
    cycle_ms = results.mean_prediction_ms + results.mean_planning_ms
    latency = results.assign(ciclo_ms=cycle_ms).groupby("source", sort=False).agg(
        previsao_mediana=("mean_prediction_ms", "median"),
        planeamento_mediana=("mean_planning_ms", "median"),
        ciclo_mediana=("ciclo_ms", "median"),
        ciclo_p95=("ciclo_ms", lambda x: x.quantile(0.95)),
        pior_ciclo=("max_cycle_ms", "max"),
    )
    budget_ms = simulation_config.replan_interval * 1000.0
    print(f"\n== latência por ciclo de replaneamento (ms; orçamento: {budget_ms:g} ms entre planos)")
    print(latency.round(2).to_string())
    print(f"  pior ciclo de todos: {results.max_cycle_ms.max():.1f} ms "
          f"({results.max_cycle_ms.max() / budget_ms * 100:.1f}% do orçamento)")
    latency_path = Path(args.out).with_name(Path(args.out).stem + "_latencia.csv")
    latency.round(3).to_csv(latency_path)
    print(f"  tabela guardada em {latency_path}")
    print(f"\nContactos iniciais excluídos (média por fonte): {results.initial_overlaps.sum() / len(sources):.1f}")
    print(f"Resultados por episódio em {args.out} (configuração em {Path(args.out).with_suffix('.json').name})")

    # Verificações do próprio teste. Se falharem, os números acima não são de confiança.
    driver = pd.DataFrame(checks)
    oracle = results[results.source == ORACLE_WITH_SIGNALS]
    failures = []
    print("\n== verificações do teste")
    hits = int(driver.at_fault_collision.sum())
    print(f"  condutor real: {hits} colisões em {len(driver)} episódios (tem de ser 0); "
          f"{int(driver.red_light_crossed.sum())} passagens com vermelho; {int(driver.other_collision.sum())} embates por trás")
    if hits:
        failures.append(f"o teste atribui {hits} colisões ao condutor real: {sorted(driver[driver.at_fault_collision].scenario_id.unique())[:5]}")
    oracle_rate = float(oracle.at_fault_collision.mean())
    print(f"  futuro real e sinais: {oracle_rate * 100:.1f}% de episódios com colisão (limite {args.max_oracle_rate * 100:.1f}%)")
    if oracle_rate > args.max_oracle_rate:
        failures.append(f"com o futuro real o planeador colide em {oracle_rate * 100:.1f}% dos episódios")
    if failures:
        sys.exit("VERIFICAÇÃO FALHADA: " + "; ".join(failures))
    print("  todas passaram")


if __name__ == "__main__":
    main()
