"""
Compara o planeador A* com o planeador TOPSIS nos mesmos episódios em ciclo fechado.

Lê os resultados por episódio de duas execuções de evaluate_closed_loop.py, uma com cada
planeador e com as mesmas cenas, partições e opções, e mostra, para cada fonte de previsão, a
média de cada medida com cada planeador e a diferença emparelhada (TOPSIS menos A*) com o
intervalo de confiança a 95% por reamostragem dos locais, o mesmo de evaluate_closed_loop.py.

Recusa a comparação se os dois ficheiros não tiverem exatamente os mesmos episódios (cena,
instante de início e fonte de previsão), se o mesmo episódio estiver num local diferente, se a
coluna `planner` não disser o planeador esperado, ou se o .json gravado ao lado de cada ficheiro
mostrar opções diferentes (do planeador, da simulação, da previsão, do modelo, das partições ou
das cenas). Do lado do A*, a estratégia de pesquisa tem de ser a A* (--search astar).
Só escreve no ecrã.

Atenção: um planeador mais lento colide menos por andar menos. As diferenças nas colisões
leem-se ao lado das da distância percorrida e do tempo simulado.

Uso:
    python scripts/evaluate_closed_loop.py --workers 4
    python scripts/evaluate_closed_loop.py --workers 4 --planner topsis
    python scripts/compare_planners.py
    python scripts/compare_planners.py --astar a.csv --topsis b.csv --bootstrap 5000
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_closed_loop import bootstrap  # noqa: E402

KEY = ["scenario_id", "start_step", "source"]
# coluna -> (nome, unidade, fator): as colunas verdadeiro/falso passam a percentagem de episódios.
MEASURES = {
    "at_fault_collision": ("colisões por culpa do planeador", "pp", 100.0),
    "other_collision": ("embates de um seguidor (não imputáveis)", "pp", 100.0),
    "red_light_crossed": ("passagens com vermelho", "pp", 100.0),
    "progress": ("distância percorrida", "m", 1.0),
    "simulated_time": ("tempo simulado", "s", 1.0),
    "left_logged_path": ("chegou ao fim do caminho gravado", "pp", 100.0),
    "hard_brake_steps": ("passos de travagem forte", "passos", 1.0),
    "mean_abs_acceleration": ("aceleração média", "m/s²", 1.0),
    "mean_abs_jerk": ("jerk médio", "m/s³", 1.0),
    "infeasible_plans": ("planos sem solução", "planos", 1.0),
    "mean_planning_ms": ("tempo de planeamento por ciclo", "ms", 1.0),
}
PLANNERS = ("astar", "topsis")
# Partes do .json de evaluate_closed_loop.py que têm de ser iguais nas duas execuções. Ficam de fora
# o commit e o planeador usado (é o que se compara); a estratégia de pesquisa também, verificada à parte.
SAME_IN_BOTH_RUNS = ("modo", "cenas", "amostras", "cenas_de_teste", "planeador", "simulacao", "previsao", "locais", "modelo", "partes",
                     "sinais_futuros")


def check_runs(astar_record: dict, topsis_record: dict) -> None:
    """Levanta ValueError se as duas execuções não tiverem corrido com as mesmas opções."""
    search = astar_record.get("planeador", {}).get("search")
    if search != "astar":
        raise ValueError(f"a execução dada como A* usou search={search!r}: tem de ser search='astar'")
    # Os parâmetros da deteção de locais decidem as partições. Uma execução que não os guardou é de uma
    # versão anterior de evaluate_closed_loop.py: não se sabe se foram os mesmos.
    if ("locais" in astar_record) != ("locais" in topsis_record):
        older = "A*" if "locais" not in astar_record else "TOPSIS"
        raise ValueError(f"a execução {older} é de uma versão anterior de evaluate_closed_loop.py (o .json não guarda os "
                         "parâmetros da deteção de locais): repita-a com a versão atual")
    different = []
    for part in SAME_IN_BOTH_RUNS:
        a, b = astar_record.get(part), topsis_record.get(part)
        if part == "planeador" and isinstance(a, dict) and isinstance(b, dict):
            keys = (set(a) | set(b)) - {"search"}
            different += [f"planeador.{key}" for key in sorted(keys) if a.get(key) != b.get(key)]
        elif a != b:
            different.append(part)
    if different:
        raise ValueError(f"as duas execuções correram com opções diferentes ({', '.join(different)}): "
                         "repita-as com as mesmas cenas, partições e opções")


def check_pair(astar: pd.DataFrame, topsis: pd.DataFrame) -> None:
    """Levanta ValueError se os dois resultados não forem comparáveis episódio a episódio."""
    for name, results in zip(PLANNERS, (astar, topsis)):
        missing = [c for c in KEY + ["location"] + list(MEASURES) if c not in results.columns]
        if missing:
            raise ValueError(f"os resultados do {name} não têm as colunas {missing}")
        if results.duplicated(KEY).any():
            raise ValueError(f"os resultados do {name} têm episódios repetidos")
        if "planner" not in results.columns:
            raise ValueError(f"os resultados dados para o {name} não têm a coluna planner: não se sabe que planeador correu")
        if set(results.planner.dropna()) != {name}:
            raise ValueError(f"o ficheiro dado para o {name} tem resultados do planeador {sorted(set(results.planner.dropna()))}")
    a, b = astar.set_index(KEY), topsis.set_index(KEY)
    if set(a.index) != set(b.index):
        only_a, only_b = len(set(a.index) - set(b.index)), len(set(b.index) - set(a.index))
        raise ValueError(f"os dois resultados não cobrem os mesmos episódios ({only_a} só no A*, {only_b} só no TOPSIS): "
                         "corra os dois com as mesmas cenas, partições e opções")
    moved = (a.location != b.location.reindex(a.index)).sum()
    if moved:
        raise ValueError(f"{moved} episódios estão num local diferente nos dois resultados: os intervalos por local não seriam os mesmos")


def paired_differences(astar: pd.DataFrame, topsis: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """
    Uma linha por fonte de previsão e medida: média com cada planeador, diferença TOPSIS menos A* nos
    mesmos episódios e o seu IC a 95% por reamostragem dos locais.
    """
    check_pair(astar, topsis)
    rows = []
    for source in dict.fromkeys(astar.source):
        both = pd.concat([
            astar[astar.source == source].assign(source="astar"),
            topsis[topsis.source == source].assign(source="topsis"),
        ])
        for column, (_, unit, factor) in MEASURES.items():
            scaled = both.assign(**{column: both[column].astype(float) * factor})
            wide, _, diff = bootstrap(scaled, column, ["topsis", "astar"], n_boot, seed)
            low, high = diff[("topsis", "astar")]
            rows.append({
                "source": source, "measure": column, "unit": unit, "episodes": len(wide),
                "astar": wide["astar"].mean(), "topsis": wide["topsis"].mean(),
                "difference": wide["topsis"].mean() - wide["astar"].mean(), "low": low, "high": high,
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--astar", default=str(ROOT / "data" / "processed" / "closed_loop_results.csv"))
    parser.add_argument("--topsis", default=str(ROOT / "data" / "processed" / "closed_loop_results_topsis.csv"))
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()

    read = lambda path: pd.read_csv(path, dtype={"scenario_id": "string"})  # noqa: E731
    try:
        records = []
        for path in (args.astar, args.topsis):
            record = Path(path).with_suffix(".json")
            if not record.exists():
                raise ValueError(f"falta {record}, gravado por evaluate_closed_loop.py ao lado dos resultados")
            records.append(json.loads(record.read_text(encoding="utf-8")))
        check_runs(*records)
        table = paired_differences(read(args.astar), read(args.topsis), args.bootstrap)
    except ValueError as exc:
        parser.error(str(exc))

    for source, rows in table.groupby("source", sort=False):
        print(f"\n== {source} ({rows.episodes.iloc[0]} episódios; diferença = TOPSIS - A*, IC 95% por local)")
        for row in rows.itertuples():
            name = MEASURES[row.measure][0]
            flag = "" if row.low <= 0 <= row.high else "  <- o intervalo exclui o zero"
            print(f"  {name:<42}{row.astar:9.2f} {row.topsis:9.2f}   {row.difference:+8.2f} [{row.low:+.2f}; {row.high:+.2f}] {row.unit}{flag}")
    print("\nColunas: A*, TOPSIS, diferença. 'pp': pontos percentuais de episódios. Um planeador que anda menos "
          "colide menos: ler as colisões ao lado da distância percorrida e do tempo simulado.")


if __name__ == "__main__":
    main()
