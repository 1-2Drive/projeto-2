"""
Avaliação do planeador em ciclo fechado, com as quatro fontes de previsão.

Para cada cena, o veículo percorre o caminho que o veículo real fez e volta a planear a
velocidade a intervalos regulares. Os outros objetos repetem o que fizeram na realidade.
Compara-se o que acontece quando o planeador recebe: nenhuma previsão, velocidade
constante, o modelo aprendido, ou o futuro real.

Há dois planeadores (--planner): a pesquisa A* (por omissão; --search escolhe a estratégia) e o
planeador TOPSIS, que gera perfis de velocidade, põe de parte os que violam as restrições do A* e
escolhe um com TOPSIS (opções --topsis-*). Com --planner topsis, os resultados vão por omissão
para closed_loop_results_topsis.csv, e scripts/compare_planners.py compara-os com os do A*.

Há dois modos:

  desenvolvimento (por omissão)  validação cruzada sobre as cenas dadas. As cenas dividem-se
                                 por local: nenhum local é conduzido com um modelo que o viu.
  teste final (--test-scenes)    o modelo treina em todas as cenas de desenvolvimento e conduz
                                 um conjunto de cenas posto de lado. Corre-se uma vez, no fim,
                                 com a configuração já fechada. Cenas de desenvolvimento no
                                 mesmo local de uma cena de teste ficam fora do treino.

No fim correm verificações do próprio teste: aplicado ao condutor real tem de dar zero
colisões, e com o futuro real o planeador tem de ficar abaixo de um limite. Se falharem, o
programa termina com erro. Com o planeador TOPSIS, a taxa com o futuro real é mostrada mas não
termina o programa: aí é um resultado sobre o planeador, não um defeito do teste. A
configuração usada fica guardada ao lado dos resultados.

O modelo de previsão escolhe-se com --model e os seus hiperparâmetros com --model-params, um
objeto JSON {nome: número} só com nomes que esse modelo lê. Sem --model-params, o modelo usa os
seus valores por omissão. O .json da execução guarda o modelo e os hiperparâmetros dados ("modelo").

Requer os ficheiros criados por scripts/extract_planning_scenes.py.

Uso:
    python scripts/evaluate_closed_loop.py
    python scripts/evaluate_closed_loop.py --duration 8 --horizon 5 --workers 4
    python scripts/evaluate_closed_loop.py --planner topsis --workers 4
    python scripts/evaluate_closed_loop.py --model gradient_boosting --model-params '{"max_iter": 100, "max_depth": 8}'
    python scripts/evaluate_closed_loop.py --test-scenes data/processed/test_scenes.pkl --out data/processed/final_test_results.csv
"""

import argparse
import inspect
import json
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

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
from src.decision.multicriteria import NORMALISATIONS
from src.planning.topsis_planner import CRITERIA, PROGRESS, TopsisPlanner, TopsisPlannerConfig
from scripts.rank_prediction_sources import parse_judgments
from scripts.extract_planning_scenes import DEVELOPMENT_OUTPUTS, FINAL_TEST_OUTPUTS

PLANNERS = ("astar", "topsis")

OUTCOMES = {
    "at_fault_collision": "colisões por culpa do planeador",
    "other_collision": "embates de um seguidor (não imputáveis)",
    "red_light_crossed": "passagens com vermelho",
}
ORACLE_WITH_SIGNALS = "futuro real + sinais"
# Parâmetros da deteção de locais, com os valores por omissão da própria função: decidem as partições.
LOCATION_DEFAULTS = {name: p.default for name, p in inspect.signature(location_groups).parameters.items()
                     if p.default is not inspect.Parameter.empty}
# Medidas contínuas por episódio que também levam intervalo de confiança: coluna -> (nome, unidade).
MEASURES = {
    "mean_abs_jerk": ("jerk médio: variação da aceleração por segundo conduzido", "m/s³"),
}


def make_planner(kind: str, planner_config: PlannerConfig, topsis_config: TopsisPlannerConfig) -> SpeedPlanner:
    """O planeador escolhido em --planner: os dois têm a mesma interface e as mesmas restrições rígidas."""
    return TopsisPlanner(planner_config, topsis_config) if kind == "topsis" else SpeedPlanner(planner_config)


def planner_record(kind: str, topsis_config: TopsisPlannerConfig) -> dict:
    """O que o .json da execução guarda sobre o planeador usado (os parâmetros comuns estão em "planeador")."""
    if kind != "topsis":
        return {"tipo": kind}
    planner = TopsisPlanner(topsis=topsis_config)
    return {
        "tipo": kind,
        "topsis": asdict(topsis_config),
        "pesos": dict(zip(CRITERIA, map(float, planner.weights))),
        "origem_dos_pesos": "AHP (judgments)" if topsis_config.weights is None else "dados diretamente (weights)",
        "razao_de_consistencia": float(planner.ahp.consistency_ratio),
    }


def add_location_options(parser: argparse.ArgumentParser) -> None:
    """Uma opção --location-* por parâmetro de location_groups, com o valor por omissão da função."""
    for name, value in LOCATION_DEFAULTS.items():
        parser.add_argument(f"--location-{name.replace('_', '-')}", type=type(value), default=value,
                            help=f"deteção de locais (src/planning/locations.py; por omissão: {value})")


def location_settings(args: argparse.Namespace) -> dict:
    """Os parâmetros de location_groups dados na linha de comandos."""
    return {name: getattr(args, f"location_{name}") for name in LOCATION_DEFAULTS}


def location_error(settings: dict, exc: ValueError) -> str:
    """Mensagem de erro da linha de comandos para valores --location-* que location_groups não aceita."""
    options = " ".join(f"--location-{name.replace('_', '-')} {value}" for name, value in settings.items())
    return f"deteção de locais: valores inválidos ({options}): {exc}"


def refuse_invalid_location_settings(parser: argparse.ArgumentParser, settings: dict) -> None:
    """
    Antes de ler qualquer ficheiro: corre location_groups com estes valores num mapa inventado de
    duas cenas iguais (uma faixa reta com pontos suficientes para uma janela), para que um valor
    que a função não aceita seja um erro da linha de comandos e não um erro depois de carregar as
    cenas. As regras ficam em locations.py; aqui só se usa a própria função. Valores que só falham
    com as coordenadas do mapa real são apanhados na chamada verdadeira (location_error).
    """
    points = max(settings["min_lane_points"], 1)
    lane = SimpleNamespace(polyline=np.column_stack([np.arange(points, dtype=float), np.zeros(points)]))
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            location_groups([SimpleNamespace(scenario_id=name, lanes=[lane]) for name in ("a", "b")], **settings)
    except ValueError as exc:
        parser.error(location_error(settings, exc))


def refuse_final_test_mixups(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """
    Antes de ler qualquer ficheiro (regra 3): os ficheiros do teste final, gravados por
    extract_planning_scenes.py --final-test, não entram como dados de desenvolvimento (seriam usados
    na validação cruzada, ou no treino), e os de desenvolvimento não entram como cenas de teste.
    Compara-se o nome do ficheiro, como faz o extrator. Serve também para os scripts que só têm
    --scenes e --samples (ou só um deles): as opções que o script não tem não se verificam.
    """
    final_test = {name.lower() for name in FINAL_TEST_OUTPUTS}
    development = {name.lower() for name in DEVELOPMENT_OUTPUTS}
    for option in ("scenes", "samples"):
        path = getattr(args, option, None)
        if path and Path(path).name.lower() in final_test:
            parser.error(f"--{option} {path} é um ficheiro do teste final: só entra como --test-scenes, no teste final")
    if getattr(args, "test_scenes", None) and Path(args.test_scenes).name.lower() in development:
        parser.error(f"--test-scenes {args.test_scenes} é um ficheiro de desenvolvimento: o teste final usa as cenas "
                     f"gravadas por extract_planning_scenes.py --final-test ({FINAL_TEST_OUTPUTS[0]})")


def parse_model_params(text: str) -> dict:
    """
    Hiperparâmetros do modelo a partir de JSON: um objeto {nome: número}. Cada número fica como
    foi escrito, inteiro ou decimal: o scikit-learn distingue-os (max_features 1.0 é uma fração).

    Levanta argparse.ArgumentTypeError se o texto não for JSON, se não for um objeto, ou se um
    valor não for um número finito (verdadeiro/falso, null, texto, listas e NaN não servem).
    """
    try:
        params = json.loads(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"não é JSON ({error})") from error
    if not isinstance(params, dict):
        raise argparse.ArgumentTypeError("tem de ser um objeto JSON {nome: número}")
    for name, value in params.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or abs(value) == float("inf"):
            raise argparse.ArgumentTypeError(f"{name} tem de ser um número finito, e é {json.dumps(value)}")
    return params


def add_model_params_option(parser: argparse.ArgumentParser) -> None:
    """A opção --model-params: os hiperparâmetros do modelo escolhido em --model."""
    parser.add_argument("--model-params", type=parse_model_params, default=None, metavar="JSON",
                        help="hiperparâmetros do modelo de --model, num objeto JSON {nome: número}, por exemplo "
                        "'{\"n_estimators\": 60, \"max_depth\": 8}'. Só os nomes que esse modelo lê "
                        "(MLTrajectoryPredictor.hyperparameters). Por omissão: os valores do próprio modelo")


def model_settings(parser: argparse.ArgumentParser, args: argparse.Namespace) -> dict:
    """
    Os argumentos de MLTrajectoryPredictor: o modelo de --model e os hiperparâmetros de
    --model-params. Sem hiperparâmetros é só o modelo, que usa os seus valores por omissão.

    Antes de ler qualquer ficheiro: um nome que o modelo escolhido não lê é um erro da linha de
    comandos. Seria ignorado sem aviso (learning_rate numa floresta) ou mudaria o próprio previsor
    (model_type, frame, residual). Os nomes aceites são os que o modelo lê
    (MLTrajectoryPredictor.hyperparameters), não uma lista escrita aqui.
    """
    params = args.model_params or {}
    if params:
        try:
            accepted = MLTrajectoryPredictor.hyperparameters(args.model)
        except ValueError as exc:
            parser.error(f"--model {args.model}: {exc}")
        unknown = [name for name in params if name not in accepted]
        if unknown:
            parser.error(f"--model-params: o modelo {args.model} não lê {', '.join(unknown)} (lê: {', '.join(accepted)})")
    return {"model_type": args.model, **params}


def run_fold(job):
    """Treina o modelo nas cenas de treino e conduz todas as cenas de teste com cada fonte de previsão."""
    scenes, train, planner_config, simulation_config, feature_settings, model_kwargs, planner_kind, topsis_config = job
    warnings.filterwarnings("ignore")
    assert_disjoint(train.scenario_id, [scene.scenario_id for scene in scenes])
    model = MLTrajectoryPredictor(**model_kwargs).fit(train)
    sources = [StaticPrediction(), ConstantVelocityPrediction(), LearnedPrediction(model, feature_settings), OraclePrediction()]
    planner = make_planner(planner_kind, planner_config, topsis_config)
    rows, checks = [], []
    for scene in scenes:
        first = scene.steps(feature_settings.history)
        every = simulation_config.replan_steps(scene, planner_config)
        for start in episode_start_steps(scene, simulation_config, range(first, scene.num_steps, every)):
            checks.append(replay_logged_driver(scene, start, simulation_config))
            for source in sources:
                rows.append({**run_episode(scene, start, source, planner, simulation_config, future_signals=False).as_dict(), "planner": planner_kind})
            with_signals = run_episode(scene, start, sources[-1], planner, simulation_config, future_signals=True)
            rows.append({**with_signals.as_dict(), "source": ORACLE_WITH_SIGNALS, "planner": planner_kind})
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
    parser.add_argument("--out", default=None, help="resultados por episódio (por omissão data/processed/closed_loop_results.csv, "
                        "ou closed_loop_results_topsis.csv com --planner topsis)")
    parser.add_argument("--planner", choices=PLANNERS, default="astar",
                        help="astar: pesquisa A* (--search escolhe a estratégia); topsis: escolhe entre perfis gerados com TOPSIS")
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
    add_location_options(parser)
    feature_defaults = FeatureSettings()
    for f in fields(feature_defaults):
        parser.add_argument(f"--feature-{f.name.replace('_', '-')}", type=float, default=getattr(feature_defaults, f.name))
    # Planeador TOPSIS (só com --planner topsis): prefixo próprio, como as opções da previsão.
    topsis_defaults = TopsisPlannerConfig()
    default_weights = TopsisPlanner(topsis=topsis_defaults).weights
    topsis_choices = {"normalisation": NORMALISATIONS, "progress": PROGRESS}
    for f in fields(topsis_defaults):
        value = getattr(topsis_defaults, f.name)
        if isinstance(value, (int, float, str)) and not isinstance(value, bool):
            parser.add_argument(f"--topsis-{f.name.replace('_', '-')}", type=type(value), default=value,
                                choices=topsis_choices.get(f.name), help=f"planeador TOPSIS (por omissão: {value})")
    parser.add_argument("--topsis-judgments", type=parse_judgments, default=topsis_defaults.judgments,
                        help="planeador TOPSIS: comparações AHP dos critérios " + "/".join(CRITERIA) + ", em JSON, "
                        "frações em texto (\"1/3\"). Por omissão [[1,3,5,5],[\"1/3\",1,2,2],[\"1/5\",\"1/2\",1,1],[\"1/5\",\"1/2\",1,1]], "
                        "que dão os pesos " + ", ".join(f"{c} {w:.3f}" for c, w in zip(CRITERIA, default_weights)))
    parser.add_argument("--topsis-weights", type=float, nargs=len(CRITERIA), default=None, metavar="W",
                        help="planeador TOPSIS: pesos de " + "/".join(CRITERIA) + " usados em vez dos do AHP (por omissão: os do AHP)")
    parser.add_argument("--model", default="random_forest")
    add_model_params_option(parser)
    parser.add_argument("--test-scenes", default=None, help="cenas postas de lado para o teste final (ficheiro de extract_planning_scenes.py)")
    parser.add_argument("--max-oracle-rate", type=float, default=0.02,
                        help="verificação: fração máxima de episódios com colisão quando o planeador conhece o futuro real")
    args = parser.parse_args()
    refuse_final_test_mixups(parser, args)
    model_kwargs = model_settings(parser, args)

    def from_args(config):
        names = [f.name for f in fields(config) if hasattr(args, f.name)]
        return type(config)(**{**{f.name: getattr(config, f.name) for f in fields(config)}, **{n: getattr(args, n) for n in names}})

    try:  # valores que as configurações não aceitam são um erro da linha de comandos, antes de ler qualquer ficheiro
        planner_config, simulation_config = from_args(planner_defaults), from_args(simulation_defaults)
        feature_settings = FeatureSettings(**{f.name: getattr(args, f"feature_{f.name}") for f in fields(feature_defaults)})
        topsis_config = TopsisPlannerConfig(**{
            f.name: (tuple(map(tuple, value)) if f.name == "judgments" else tuple(value) if f.name == "weights" and value is not None else value)
            for f in fields(topsis_defaults) for value in [getattr(args, f"topsis_{f.name}")]
        })
        make_planner(args.planner, planner_config, topsis_config)  # recusa já aqui o que o planeador não aceita
    except ValueError as exc:
        parser.error(str(exc))
    locations = location_settings(args)
    refuse_invalid_location_settings(parser, locations)
    if args.out is None:
        args.out = str(ROOT / "data" / "processed" / ("closed_loop_results_topsis.csv" if args.planner == "topsis" else "closed_loop_results.csv"))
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
    try:
        location = location_groups(list(scenes) + list(test_scenes), **locations)
    except ValueError as exc:
        parser.error(location_error(locations, exc))
    samples = samples.assign(location=samples.scenario_id.map(location))
    common = (planner_config, simulation_config, feature_settings, model_kwargs, args.planner, topsis_config)
    print(f"Planeador: {args.planner}" + ("" if args.planner != "topsis" else
          " (pesos " + ", ".join(f"{c} {w:.3f}" for c, w in zip(CRITERIA, make_planner('topsis', planner_config, topsis_config).weights)) + ")"))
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
        "planeador": asdict(planner_config), "planeador_usado": planner_record(args.planner, topsis_config),
        "simulacao": asdict(simulation_config),
        "previsao": asdict(feature_settings), "locais": locations, "modelo": model_kwargs, "partes": len(jobs),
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
    if args.planner == "topsis":
        # O limite foi pensado para o A*, que escolhe o melhor plano de todos os alcançáveis. O TOPSIS só
        # escolhe entre os candidatos gerados: aqui a taxa é um resultado sobre ele, não um defeito do teste.
        print(f"  futuro real e sinais: {oracle_rate * 100:.1f}% de episódios com colisão "
              f"({int(oracle.at_fault_collision.sum())} em {len(oracle)}). Planeador TOPSIS: é um resultado, não uma verificação")
    else:
        print(f"  futuro real e sinais: {oracle_rate * 100:.1f}% de episódios com colisão (limite {args.max_oracle_rate * 100:.1f}%)")
        if oracle_rate > args.max_oracle_rate:
            failures.append(f"com o futuro real o planeador colide em {oracle_rate * 100:.1f}% dos episódios")
    if failures:
        sys.exit("VERIFICAÇÃO FALHADA: " + "; ".join(failures))
    print("  todas passaram")


if __name__ == "__main__":
    main()
