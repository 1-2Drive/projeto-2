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

O ficheiro validation é o teste final: só é lido com --final-test, e nesse modo só ele.
O teste final grava em data/processed/test_scenes.pkl e test_samples.csv (noutra pasta, só com
estes nomes: é por eles que evaluate_closed_loop.py o recusa como dados de desenvolvimento), e
recusa correr se esses ficheiros já existirem (corre uma vez).
Lê o ficheiro inteiro (recusa --max-scenarios) e, se acabar bem, deixa o marcador
data/processed/final_test_done.json: com ele, --final-test é recusado, seja qual for a pasta
de saída.
    python scripts/extract_planning_scenes.py --files 'validation*' --final-test
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))  # o pacote waymo_open_dataset está dentro de src/

from src.data.tfrecord_reader import FinalTestShardError, iter_scenarios, select_shards
from src.features.pandas_feature_pipeline import PandasFeaturePipeline
from src.planning.predictions import FeatureSettings
from src.planning.scene_log import SceneLog, save_scene_logs
from src.preprocessing.sequence_extractor import SequenceExtractor

OUTPUT_DIR = Path("data") / "processed"  # relativa à raiz do repositório
DEVELOPMENT_OUTPUTS = ("planning_scenes.pkl", "planning_samples.csv")  # cenas, amostras
FINAL_TEST_OUTPUTS = ("test_scenes.pkl", "test_samples.csv")  # cenas, amostras do teste final
# Fixo de propósito (não há opção para o mudar): com outro caminho, o ficheiro validation lia-se duas vezes.
FINAL_TEST_MARKER = OUTPUT_DIR / "final_test_done.json"  # relativo à raiz do repositório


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
                        help="padrões de ficheiros, por exemplo 'training*' ('validation*' só com --final-test)")
    parser.add_argument("--final-test", action="store_true",
                        help="teste final: lê o ficheiro validation, e só ele, inteiro (sem --max-scenarios); "
                             f"corre uma única vez e deixa o marcador {FINAL_TEST_MARKER.as_posix()}")
    parser.add_argument("--out-scenes", default=None,
                        help=f"cenas (por omissão {OUTPUT_DIR.as_posix()}/{DEVELOPMENT_OUTPUTS[0]}; "
                             f"com --final-test, {OUTPUT_DIR.as_posix()}/{FINAL_TEST_OUTPUTS[0]}, e noutra pasta só com esse nome)")
    parser.add_argument("--out-samples", default=None,
                        help=f"amostras (por omissão {OUTPUT_DIR.as_posix()}/{DEVELOPMENT_OUTPUTS[1]}; "
                             f"com --final-test, {OUTPUT_DIR.as_posix()}/{FINAL_TEST_OUTPUTS[1]}, e noutra pasta só com esse nome)")
    args = parser.parse_args()

    # Antes de abrir qualquer TFRecord: o teste final não vai por cima dos ficheiros de
    # desenvolvimento (a avaliação lê-os por omissão), o desenvolvimento não vai por cima dos
    # do teste final, e o teste final não corre duas vezes.
    marker = ROOT / FINAL_TEST_MARKER
    if args.final_test:
        if args.max_scenarios is not None:
            parser.error("o teste final lê o ficheiro validation inteiro: --max-scenarios não é aceite com --final-test")
        if marker.exists():
            try:
                when = json.loads(marker.read_text(encoding="utf-8"))["date"]
            except (OSError, ValueError, KeyError, TypeError):
                when = "data ilegível"
            parser.error(f"o teste final já correu ({when}, marcador {marker}): o ficheiro validation lê-se uma única vez")
    scenes_name, samples_name = FINAL_TEST_OUTPUTS if args.final_test else DEVELOPMENT_OUTPUTS
    args.out_scenes = args.out_scenes or str(ROOT / OUTPUT_DIR / scenes_name)
    args.out_samples = args.out_samples or str(ROOT / OUTPUT_DIR / samples_name)
    if args.final_test:
        # Só com estes nomes (a pasta é livre): evaluate_closed_loop.py reconhece o teste final pelo nome e
        # recusa-o como dados de desenvolvimento. Com outro nome, passava por cenas de desenvolvimento.
        for option, out, name in (("--out-scenes", args.out_scenes, scenes_name), ("--out-samples", args.out_samples, samples_name)):
            if Path(out).name.lower() != name.lower():
                parser.error(f"o teste final não pode gravar em {out}: {option} tem de se chamar {name} (a pasta é livre)")
    else:
        forbidden = {name.lower() for name in FINAL_TEST_OUTPUTS}
        for out in (args.out_scenes, args.out_samples):
            if Path(out).name.lower() in forbidden:
                parser.error(f"{out} é um ficheiro do teste final: só se grava com --final-test")
    if args.final_test:
        existing = [out for out in (args.out_scenes, args.out_samples) if Path(out).exists()]
        if existing:
            parser.error(f"o teste final já foi extraído ({', '.join(existing)} já existe): corre uma única vez")

    if not 3.0 <= args.future < float("inf"):
        parser.error("--future deve ser pelo menos 3 s para gerar o alvo obrigatório a 3 s")
    try:
        shards = select_shards(args.files, final_test=args.final_test)
    except (FileNotFoundError, FinalTestShardError) as exc:
        parser.error(str(exc))
    if not shards:
        sys.exit("Não há ficheiros TFRecord: definir WAYMO_DATA_DIR ou colocá-los na pasta de dados.")
    print(f"{len(shards)} ficheiros TFRecord")

    scenes, samples = [], []
    for scenario in iter_scenarios(shards, max_scenarios=args.max_scenarios, final_test=args.final_test):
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
    if args.final_test:  # só depois de as duas saídas estarem gravadas
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({
            "date": datetime.now().isoformat(timespec="seconds"),
            "shards": [shard.name for shard in shards],
            "outputs": [args.out_scenes, args.out_samples],
        }, indent=2), encoding="utf-8")
        print(f"teste final registado -> {marker}")


if __name__ == "__main__":
    main()
