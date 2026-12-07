"""
Extrai dos TFRecords tudo o que o planeador precisa, numa só passagem:

  * as cenas completas (posições reais de todos os objetos a cada instante, dimensões,
    faixas com limite de velocidade e semáforos) -> data/processed/planning_scenes.pkl
  * a tabela de amostras para treinar o preditor, nos mesmos instantes em que o
    planeador volta a planear -> data/processed/planning_samples.csv

As cenas completas são dados da Waymo em bruto: o ficheiro .pkl não pode ir para o
repositório (está no .gitignore).

Uso:
    python scripts/extract_planning_scenes.py --files 'training*'
    python scripts/extract_planning_scenes.py --files 'training*' --max-scenarios 50 --replan-interval 1.0
"""

import argparse
from fnmatch import fnmatch
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))  # o pacote waymo_open_dataset está dentro de src/

from src.data.tfrecord_reader import discover_tfrecords, iter_scenarios
from src.features.pandas_feature_pipeline import PandasFeaturePipeline
from src.planning.predictions import FeatureSettings
from src.planning.scene_log import SceneLog, save_scene_logs
from src.preprocessing.sequence_extractor import SequenceExtractor


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-scenarios", type=int, default=None)
    parser.add_argument("--replan-interval", type=float, default=1.0, help="segundos entre amostras (e entre planos)")
    selection = FeatureSettings()  # os mesmos valores escolhem quem recebe previsão do modelo durante a condução
    parser.add_argument("--history", type=float, default=selection.history, help="segundos de passado que o preditor usa")
    parser.add_argument("--future", type=float, default=3.0, help="segundos de futuro exigidos para uma amostra de treino")
    parser.add_argument("--radius", type=float, default=selection.max_distance, help="distância máxima ao ego dos veículos amostrados (m)")
    parser.add_argument("--min-speed", type=float, default=selection.min_speed, help="velocidade mínima dos veículos amostrados (m/s)")
    parser.add_argument("--files", nargs="+", required=True,
                        help="padrões de ficheiros, por exemplo 'training*' ou 'validation*'")
    parser.add_argument("--out-scenes", default=str(ROOT / "data" / "processed" / "planning_scenes.pkl"))
    parser.add_argument("--out-samples", default=str(ROOT / "data" / "processed" / "planning_samples.csv"))
    args = parser.parse_args()

    if not 3.0 <= args.future < float("inf"):
        parser.error("--future deve ser pelo menos 3 s para gerar o alvo obrigatório a 3 s")
    try:
        shards = [s for s in discover_tfrecords() if not s.name.startswith("testing")
                  and any(fnmatch(s.name, pattern) for pattern in args.files)]
    except FileNotFoundError as exc:
        parser.error(str(exc))
    if not shards:
        sys.exit("Não há ficheiros TFRecord: definir WAYMO_DATA_DIR ou colocá-los na pasta de dados.")
    print(f"{len(shards)} ficheiros TFRecord")

    scenes, samples = [], []
    for scenario in iter_scenarios(shards, max_scenarios=args.max_scenarios):
        scene = SceneLog.from_proto(scenario)
        try:
            extractor = SequenceExtractor(
                history_steps=scene.steps(args.history),
                future_steps=scene.steps(args.future),
                max_distance_to_ego=args.radius,
                min_agent_speed=args.min_speed,
                step_stride=scene.steps(args.replan_interval),
                sample_period=scene.dt,
            )
        except ValueError as exc:
            parser.error(f"cena {scene.scenario_id}: {exc}")
        scenes.append(scene)
        samples.extend(extractor.extract_from_scenario(scenario))
        if len(scenes) % 25 == 0:
            print(f"  {len(scenes)} cenas, {len(samples)} amostras", flush=True)

    if not samples:
        parser.error("os ficheiros selecionados não contêm amostras compatíveis com esta configuração")
    table = extractor.samples_to_dataframe(samples)
    table = PandasFeaturePipeline.clean_and_filter_outliers(table)
    if table.empty:
        parser.error("a filtragem removeu todas as amostras")
    table = PandasFeaturePipeline.add_vectorized_kinematic_features(table)
    table = PandasFeaturePipeline.assign_maneuver_labels(table)
    save_scene_logs(scenes, Path(args.out_scenes))
    Path(args.out_samples).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_samples, index=False)
    print(f"{len(scenes)} cenas -> {args.out_scenes}")
    print(f"{len(table)} amostras -> {args.out_samples}")


if __name__ == "__main__":
    main()
