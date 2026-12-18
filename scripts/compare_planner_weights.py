"""
Compara pesos do planeador em ciclo fechado: o que muda quando o conforto ou o progresso
pesam mais ou menos.

Usa a mesma avaliação de evaluate_closed_loop.py (episódios de 8 s, novo plano a cada 1 s,
validação cruzada agrupada por local) e não altera os valores por omissão do planeador:
cada perfil só muda os pesos nessa corrida. O modelo de previsão é treinado uma vez por
parte e usado por todos os perfis, por isso as diferenças entre perfis vêm só dos pesos.

Perfis (fatores aplicados aos pesos por omissão de PlannerConfig):

  base           os valores atuais
  conforto x3    aceleração e jerk 3 vezes mais caros
  conforto x10   aceleração e jerk 10 vezes mais caros
  pressa x3      progresso perdido 3 vezes mais caro
  sem conforto   aceleração e jerk sem custo (só progresso e velocidade)

Com --planner topsis a mesma análise faz-se ao planeador TOPSIS (src/planning/topsis_planner.py).
Os mesmos cinco nomes aplicam a mesma ideia aos pesos dos quatro critérios (segurança, progresso,
conforto, suavidade), que na configuração oficial vêm do AHP: os fatores multiplicam esses pesos,
que voltam a somar 1 e são dados ao planeador como pesos explícitos. Entre parênteses, os pesos
de segurança / progresso / conforto / suavidade que resultam:

  base           a configuração oficial: pesos do AHP, normalização min-max, progresso = distância
                 percorrida (0,572 / 0,209 / 0,109 / 0,109)
  conforto x3    conforto e suavidade 3 vezes mais pesados (0,398 / 0,146 / 0,228 / 0,228)
  conforto x10   conforto e suavidade 10 vezes mais pesados (0,193 / 0,070 / 0,368 / 0,368)
  pressa x3      progresso 3 vezes mais pesado (0,403 / 0,442 / 0,077 / 0,077)
  sem conforto   conforto e suavidade com peso 0: só segurança e progresso (0,732 / 0,268 / 0 / 0)

Perfis só do TOPSIS: as outras opções de TopsisPlannerConfig, acordadas como análise de
sensibilidade. Cada um muda uma só coisa na configuração oficial e mantém os pesos do AHP:

  normalização vetorial   normalização vetorial da matriz de decisão, em vez da min-max
  normalização z-score    normalização z-score, em vez da min-max
  progresso por défice    progresso medido pelo défice de velocidade (o custo de progresso do A*),
                          em vez da distância percorrida

A configuração oficial do TOPSIS não muda: é o perfil base. Os resultados por episódio dizem o
planeador (coluna planner) e o perfil (coluna profile). Com --planner topsis vão por omissão para
planner_weights_results_topsis.csv, para não apagar os do A*. Ao lado dos resultados fica um .json
com a configuração da execução: o planeador, os pesos de cada perfil, o modelo de previsão e os
seus hiperparâmetros (--model e --model-params, como em evaluate_closed_loop.py) e os locais.

Requer os ficheiros criados por scripts/extract_planning_scenes.py.

Uso:
    python scripts/compare_planner_weights.py
    python scripts/compare_planner_weights.py --workers 4 --sources "floresta aleatória" "velocidade constante"
    python scripts/compare_planner_weights.py --profiles base "conforto x3"
    python scripts/compare_planner_weights.py --planner topsis --workers 4
    python scripts/compare_planner_weights.py --model gradient_boosting --model-params '{"max_iter": 100, "max_depth": 8}'
"""

import argparse
import json
import math
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.trajectory_predictor import MLTrajectoryPredictor  # noqa: E402
from src.planning.locations import assert_disjoint, location_groups  # noqa: E402
from src.planning.predictions import (  # noqa: E402
    ConstantVelocityPrediction,
    FeatureSettings,
    LearnedPrediction,
    OraclePrediction,
    StaticPrediction,
)
from src.planning.scene_log import load_scene_logs  # noqa: E402
from src.planning.scene_planning import SimulationConfig, episode_start_steps, run_episode  # noqa: E402
from src.planning.speed_planner import PlannerConfig, SpeedPlanner  # noqa: E402
from src.planning.topsis_planner import CRITERIA, TopsisPlanner, TopsisPlannerConfig  # noqa: E402
from scripts.evaluate_closed_loop import (  # noqa: E402
    PLANNERS,
    add_location_options,
    add_model_params_option,
    location_error,
    location_settings,
    model_settings,
    planner_record,
    refuse_final_test_mixups,
    refuse_invalid_location_settings,
)

COMFORT = ("weight_acceleration", "weight_jerk")
# perfil -> {peso: fator sobre o valor por omissão}
PROFILES = {
    "base": {},
    "conforto x3": {name: 3.0 for name in COMFORT},
    "conforto x10": {name: 10.0 for name in COMFORT},
    "pressa x3": {"weight_progress": 3.0},
    "sem conforto": {name: 0.0 for name in COMFORT},
}
# Planeador TOPSIS: perfil -> (fatores sobre os pesos dos critérios, campos de TopsisPlannerConfig que mudam).
# Os cinco primeiros têm os nomes dos perfis do A*; os outros são as variantes da análise de sensibilidade.
TOPSIS_COMFORT = ("comfort", "smoothness")
TOPSIS_PROFILES = {
    "base": ({}, {}),
    "conforto x3": ({name: 3.0 for name in TOPSIS_COMFORT}, {}),
    "conforto x10": ({name: 10.0 for name in TOPSIS_COMFORT}, {}),
    "pressa x3": ({"progress": 3.0}, {}),
    "sem conforto": ({name: 0.0 for name in TOPSIS_COMFORT}, {}),
    "normalização vetorial": ({}, {"normalisation": "vector"}),
    "normalização z-score": ({}, {"normalisation": "z-score"}),
    "progresso por défice": ({}, {"progress": "shortfall"}),
}
PLANNER_PROFILES = {"astar": PROFILES, "topsis": TOPSIS_PROFILES}
SOURCES = (StaticPrediction.name, ConstantVelocityPrediction.name, LearnedPrediction.name, OraclePrediction.name)


def profile_config(base: PlannerConfig, factors: dict) -> PlannerConfig:
    """A copy of `base` with each named weight multiplied by its factor."""
    return replace(base, **{name: getattr(base, name) * factor for name, factor in factors.items()})


def topsis_profile_config(base: TopsisPlannerConfig, profile: tuple) -> TopsisPlannerConfig:
    """
    A copy of `base` for one TOPSIS profile. The fields the profile names are replaced. If it has
    weight factors, the weights of the criteria (those of the AHP judgments, unless `base` gives
    its own) are multiplied by them, rescaled to sum to one, and given as explicit weights.
    """
    factors, settings = profile
    config = replace(base, **settings)
    if factors:
        weights = TopsisPlanner(topsis=base).weights * [factors.get(name, 1.0) for name in CRITERIA]
        config = replace(config, weights=tuple(float(weight) for weight in weights / weights.sum()))
    return config


def profile_planner(kind: str, base: PlannerConfig, name: str) -> SpeedPlanner:
    """O planeador de um perfil: o A* com os pesos do perfil, ou o TOPSIS com os pesos e as opções do perfil."""
    if kind == "topsis":
        return TopsisPlanner(base, topsis_profile_config(TopsisPlannerConfig(), TOPSIS_PROFILES[name]))
    return SpeedPlanner(profile_config(base, PROFILES[name]))


def profile_record(kind: str, base: PlannerConfig, name: str) -> dict:
    """O que o .json da execução guarda de um perfil: os pesos do custo do A*, ou a configuração e os pesos do TOPSIS."""
    if kind == "topsis":
        record = planner_record(kind, topsis_profile_config(TopsisPlannerConfig(), TOPSIS_PROFILES[name]))
        return {key: value for key, value in record.items() if key != "tipo"}
    config = profile_config(base, PROFILES[name])
    return {f.name: getattr(config, f.name) for f in fields(config) if f.name.startswith("weight_")}


def make_sources(names, model, feature_settings):
    sources = {
        StaticPrediction.name: StaticPrediction,
        ConstantVelocityPrediction.name: ConstantVelocityPrediction,
        OraclePrediction.name: OraclePrediction,
    }
    made = []
    for name in names:
        made.append(LearnedPrediction(model, feature_settings) if name == LearnedPrediction.name else sources[name]())
    return made


def run_fold(job):
    """Treina o modelo nas cenas de treino e conduz as cenas de teste com cada perfil e cada fonte."""
    scenes, train, base, profiles, source_names, simulation_config, feature_settings, model_kwargs, planner_kind = job
    warnings.filterwarnings("ignore")
    assert_disjoint(train.scenario_id, [scene.scenario_id for scene in scenes])
    model = MLTrajectoryPredictor(**model_kwargs).fit(train) if LearnedPrediction.name in source_names else None
    sources = make_sources(source_names, model, feature_settings)
    planners = {name: profile_planner(planner_kind, base, name) for name in profiles}
    rows = []
    for scene in scenes:
        first = scene.steps(feature_settings.history)
        every = simulation_config.replan_steps(scene, base)
        for start in episode_start_steps(scene, simulation_config, range(first, scene.num_steps, every)):
            for profile, planner in planners.items():
                for source in sources:
                    t0 = time.perf_counter()
                    result = run_episode(scene, start, source, planner, simulation_config, future_signals=False)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    plans = max(1, math.ceil(result.simulated_time / simulation_config.replan_interval - 1e-9))
                    rows.append({**result.as_dict(), "profile": profile, "ms_per_cycle": elapsed_ms / plans, "planner": planner_kind})
    return rows


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por perfil e fonte: as medidas de evaluate_closed_loop.py, em médias por episódio."""
    results = results.assign(progress_ratio=results.progress / results.logged_progress.clip(lower=1e-6))
    return results.groupby(["profile", "source"], sort=False).agg(
        episodios=("at_fault_collision", "size"),
        colisoes_pct=("at_fault_collision", lambda x: 100.0 * x.mean()),
        embates_seguidor_pct=("other_collision", lambda x: 100.0 * x.mean()),
        travagens_fortes=("hard_brake_steps", "mean"),
        aceleracao_media=("mean_abs_acceleration", "mean"),
        jerk_medio=("mean_abs_jerk", "mean"),
        progresso_vs_real=("progress_ratio", "median"),
        planos_sem_solucao=("infeasible_plans", "mean"),
        estados_expandidos=("mean_expanded", "mean"),
        ms_por_ciclo=("ms_per_cycle", "median"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", default=str(ROOT / "data" / "processed" / "planning_scenes.pkl"))
    parser.add_argument("--samples", default=str(ROOT / "data" / "processed" / "planning_samples.csv"))
    parser.add_argument("--out", default=None, help="resultados por episódio (por omissão data/processed/planner_weights_results.csv, "
                        "ou planner_weights_results_topsis.csv com --planner topsis)")
    parser.add_argument("--planner", choices=PLANNERS, default="astar",
                        help="astar: perfis de pesos do custo da pesquisa A*; topsis: perfis de pesos dos critérios e variantes do planeador TOPSIS")
    parser.add_argument("--profiles", nargs="+", choices=list(dict.fromkeys([*PROFILES, *TOPSIS_PROFILES])), default=None,
                        help="por omissão, todos os do planeador escolhido; os que não são do A* só existem com --planner topsis")
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=[LearnedPrediction.name])
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-scenes", type=int, default=None)
    parser.add_argument("--model", default="random_forest")
    add_model_params_option(parser)
    add_location_options(parser)
    args = parser.parse_args()
    refuse_final_test_mixups(parser, args)
    model_kwargs = model_settings(parser, args)
    if args.profiles is None:
        args.profiles = list(PLANNER_PROFILES[args.planner])
    only_topsis = [name for name in args.profiles if name not in PLANNER_PROFILES[args.planner]]
    if only_topsis:
        parser.error(f"--profiles {', '.join(only_topsis)}: só com --planner topsis")
    if args.out is None:
        args.out = str(ROOT / "data" / "processed" / ("planner_weights_results_topsis.csv" if args.planner == "topsis" else "planner_weights_results.csv"))
    locations = location_settings(args)
    refuse_invalid_location_settings(parser, locations)

    base, simulation_config, feature_settings = PlannerConfig(), SimulationConfig(), FeatureSettings()
    scenes = load_scene_logs(args.scenes)[: args.max_scenes]
    samples = pd.read_csv(args.samples, dtype={"scenario_id": "string"})
    samples = samples[samples.scenario_id.isin({s.scenario_id for s in scenes})]
    try:
        location = location_groups(scenes, **locations)
    except ValueError as exc:
        parser.error(location_error(locations, exc))
    samples = samples.assign(location=samples.scenario_id.map(location))
    places = np.array([location[s.scenario_id] for s in scenes])
    print(f"Cenas: {len(scenes)} em {len(set(places))} locais | perfis: {', '.join(args.profiles)} | fontes: {', '.join(args.sources)}")
    if args.planner == "topsis":
        print("Planeador TOPSIS: pesos dos critérios, normalização e medida de progresso de cada perfil")
        width = max(map(len, args.profiles)) + 2
        for name in args.profiles:
            planner = profile_planner(args.planner, base, name)
            weights = ", ".join(f"{criterion} {weight:.3f}" for criterion, weight in zip(CRITERIA, planner.weights))
            print(f"  {name:<{width}}{weights} | {planner.topsis.normalisation} | {planner.topsis.progress}")
    else:
        for name in args.profiles:
            config = profile_config(base, PROFILES[name])
            weights = ", ".join(f"{w.removeprefix('weight_')} {getattr(config, w):g}" for w in
                                ("weight_progress", "weight_acceleration", "weight_jerk", "weight_overspeed"))
            print(f"  {name:<14}{weights}")

    common = (base, args.profiles, args.sources, simulation_config, feature_settings, model_kwargs, args.planner)
    jobs = []
    for idx_train, idx_test in GroupKFold(n_splits=args.splits).split(scenes, groups=places):
        assert_disjoint(places[idx_train], places[idx_test], "locais")
        train = samples[samples.location.isin(set(places[idx_train]))]
        jobs.append(([scenes[i] for i in idx_test], train, *common))

    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, fold_rows in enumerate(pool.map(run_fold, jobs)):
            rows.extend(fold_rows)
            print(f"  parte {i + 1}/{len(jobs)}: {len(rows)} episódios ({time.time() - t0:.0f} s)", flush=True)
    if not rows:
        parser.error("nenhuma cena tem um episódio com a duração e os critérios selecionados")
    results = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)
    # A configuração com que estes resultados foram obtidos fica ao lado deles, como em evaluate_closed_loop.py.
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    record = {
        "commit": commit,
        "cenas": args.scenes, "amostras": args.samples,
        "planeador": asdict(base), "planeador_usado": {"tipo": args.planner},
        "perfis": {name: profile_record(args.planner, base, name) for name in args.profiles},
        "simulacao": asdict(simulation_config), "previsao": asdict(feature_settings), "locais": locations,
        "modelo": model_kwargs, "fontes": args.sources, "partes": len(jobs),
    }
    record_path = Path(args.out).with_suffix(".json")
    record_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = summarise(results)
    summary_path = Path(args.out).with_name(Path(args.out).stem + "_resumo.csv")
    summary.round(3).to_csv(summary_path)
    print("\n== perfis de pesos (médias por episódio; progresso = mediana face ao veículo real; ms por ciclo = mediana)")
    print(summary.round(2).to_string())
    cause = "dos pesos" if args.planner == "astar" else "do perfil (pesos, normalização ou medida de progresso)"
    print(f"\nOs mesmos {results.groupby(['scenario_id', 'start_step']).ngroups} episódios em todos os perfis: "
          f"as diferenças entre linhas vêm só {cause}.")
    print(f"Resultados por episódio em {args.out}; resumo em {summary_path.name}; configuração em {record_path.name}")


if __name__ == "__main__":
    main()
