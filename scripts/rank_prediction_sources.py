#!/usr/bin/env python3
"""
Ordena as fontes de previsão com AHP + TOPSIS, a partir dos resultados em ciclo fechado.

A avaliação em ciclo fechado dá vários critérios por fonte de previsão (colisões, passagens
com vermelho, embates de um seguidor, planos sem solução, travagens fortes, progresso) e
nenhum deles, sozinho, diz qual é a melhor. Este script junta-os da forma ensinada em PLNTDIA
(src/decision/multicriteria.py):

  AHP     os pesos dos critérios saem de comparações dois a dois (escala de Saaty), com a
          verificação de consistência;
  TOPSIS  cada fonte é comparada com a solução ideal e com a anti-ideal.

As comparações por omissão (JUDGMENTS) são uma proposta, não um dado: são a escolha de quem
decide. Podem ser trocadas com --judgments, e o script mostra sempre também a ordenação com
pesos iguais e avisa quando as duas não coincidem.

A ordenação usa o valor médio de cada critério e não a sua incerteza. Os intervalos de
confiança e as diferenças entre fontes estão em scripts/evaluate_closed_loop.py; duas fontes
cuja diferença não é significativa podem aparecer aqui em posições diferentes.

Uso:
    python scripts/rank_prediction_sources.py
    python scripts/rank_prediction_sources.py --results data/processed/final_test_results.csv
    python scripts/rank_prediction_sources.py --include-oracle --judgments comparacoes.json

Formato de --judgments: uma matriz JSON com uma linha por critério, pela ordem de CRITERIA.
Cada valor é um número ou uma fração escrita como texto, na escala de Saaty (de 1/9 a 9):
    [[1, 3, 5, 5, 7, 9], ["1/3", 1, 3, 3, 5, 7], ...]
"""

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Callable, NamedTuple, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.decision.multicriteria import ahp_weights, topsis  # noqa: E402
from src.planning.predictions import OraclePrediction  # noqa: E402


class Criterion(NamedTuple):
    name: str
    benefit: bool  # True: maior é melhor; False: menor é melhor
    compute: Callable[[pd.DataFrame], float]  # dos episódios de uma fonte para o valor do critério


# O progresso é calculado como em evaluate_closed_loop.py: mediana da distância percorrida face ao veículo real.
CRITERIA = (
    Criterion("colisões por culpa do planeador (%)", False, lambda r: r.at_fault_collision.mean() * 100),
    Criterion("passagens com vermelho (%)", False, lambda r: r.red_light_crossed.mean() * 100),
    Criterion("embates de um seguidor (%)", False, lambda r: r.other_collision.mean() * 100),
    Criterion("planos sem solução por episódio", False, lambda r: r.infeasible_plans.mean()),
    Criterion("travagens fortes por episódio", False, lambda r: r.hard_brake_steps.mean()),
    Criterion("progresso face ao veículo real (mediana)", True, lambda r: (r.progress / r.logged_progress.clip(lower=1e-6)).median()),
)
REQUIRED_COLUMNS = (
    "scenario_id", "start_step", "source", "at_fault_collision", "red_light_crossed", "other_collision",
    "infeasible_plans", "hard_brake_steps", "progress", "logged_progress",
)

# JUDGMENTS[i][j]: quantas vezes o critério i é mais importante do que o critério j, pela ordem de CRITERIA.
# Regra seguida: os critérios estão por ordem de importância (segurança, depois conforto, depois
# progresso); um critério vale 2 face ao seguinte (entre "igual" e "moderada" na escala de Saaty) e
# mais 1 por cada lugar de distância; o progresso fica ainda um degrau abaixo de todos os outros,
# para que andar mais nunca compense um risco.
JUDGMENTS = (
    (1, 2, 3, 4, 5, 7),
    (1 / 2, 1, 2, 3, 4, 6),
    (1 / 3, 1 / 2, 1, 2, 3, 5),
    (1 / 4, 1 / 3, 1 / 2, 1, 2, 4),
    (1 / 5, 1 / 4, 1 / 3, 1 / 2, 1, 3),
    (1 / 7, 1 / 6, 1 / 5, 1 / 4, 1 / 3, 1),
)
SAATY_MIN, SAATY_MAX = 1 / 9, 9.0

# As fontes que conhecem o futuro real não são opções reais: "futuro real" e "futuro real + sinais".
ORACLE_PREFIX = OraclePrediction.name


def parse_judgments(text: str) -> list[list[float]]:
    """
    Matriz de comparações a partir de JSON. Cada valor é um número ou uma fração em texto ("1/3").

    Levanta ValueError se o texto não for uma matriz de valores ou se algum valor sair da escala de Saaty.
    """
    try:
        raw = json.loads(text)
        matrix = [[float(Fraction(value)) if isinstance(value, str) else float(value) for value in row] for row in raw]
    except (TypeError, ValueError, ZeroDivisionError) as error:
        raise ValueError(f"não é uma matriz de números ou frações: {error}") from error
    for row in matrix:
        for value in row:
            if not SAATY_MIN - 1e-9 <= value <= SAATY_MAX + 1e-9:
                raise ValueError(f"{value:g} está fora da escala de Saaty (de 1/9 a 9)")
    return matrix


def check_results(results: pd.DataFrame) -> None:
    """Levanta ValueError se faltar uma coluna ou se as fontes não tiverem sido avaliadas nos mesmos episódios."""
    missing = [column for column in REQUIRED_COLUMNS if column not in results.columns]
    if missing:
        raise ValueError(f"faltam colunas nos resultados: {', '.join(missing)}")
    episodes = {
        source: set(zip(group.scenario_id, group.start_step)) for source, group in results.groupby("source", sort=False)
    }
    reference = next(iter(episodes.values()))
    different = [source for source, seen in episodes.items() if seen != reference]
    if different:
        raise ValueError(f"as fontes não foram avaliadas nos mesmos episódios: {', '.join(different)}")


def decision_matrix(results: pd.DataFrame, include_oracle: bool = False) -> pd.DataFrame:
    """Uma linha por fonte de previsão, uma coluna por critério."""
    sources = [s for s in dict.fromkeys(results.source) if include_oracle or not s.startswith(ORACLE_PREFIX)]
    rows = {source: [criterion.compute(results[results.source == source]) for criterion in CRITERIA] for source in sources}
    return pd.DataFrame.from_dict(rows, orient="index", columns=[criterion.name for criterion in CRITERIA])


def rank(matrix: pd.DataFrame, weights: Sequence[float]) -> pd.DataFrame:
    """Proximidade relativa à solução ideal e posição de cada fonte (1 = melhor)."""
    result = topsis(matrix.to_numpy(), weights, [criterion.benefit for criterion in CRITERIA])
    return pd.DataFrame({"proximidade ao ideal": result.closeness, "posição": result.ranking}, index=matrix.index)


def main() -> None:
    # Accented text: UTF-8 also when the output goes to a pipe or file (Windows would use cp1252 there)
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=str(ROOT / "data" / "processed" / "closed_loop_results.csv"),
                        help="resultados por episódio de scripts/evaluate_closed_loop.py")
    parser.add_argument("--include-oracle", action="store_true",
                        help="inclui as fontes que conhecem o futuro real (não são opções reais, servem de referência)")
    parser.add_argument("--judgments", default=None,
                        help=f"ficheiro JSON com outra matriz {len(CRITERIA)}x{len(CRITERIA)} de comparações dois a dois (formato acima)")
    args = parser.parse_args()

    try:
        results = pd.read_csv(args.results, dtype={"scenario_id": "string"})
        check_results(results)
    except (OSError, ValueError) as error:
        parser.error(f"resultados inválidos ({args.results}): {error}")
    try:
        judgments = parse_judgments(Path(args.judgments).read_text(encoding="utf-8")) if args.judgments else JUDGMENTS
        ahp = ahp_weights(judgments)
    except (OSError, ValueError) as error:
        parser.error(f"comparações inválidas: {error}")
    if len(ahp.weights) != len(CRITERIA):
        parser.error(f"são precisas comparações entre os {len(CRITERIA)} critérios")

    matrix = decision_matrix(results, args.include_oracle)
    if len(matrix) < 2:
        parser.error("são precisas pelo menos duas fontes de previsão para ordenar")
    episodes = results.groupby(["scenario_id", "start_step"]).ngroups
    print(f"{episodes} episódios por fonte, de {Path(args.results).name}\n")
    print("Matriz de decisão (uma coluna por fonte de previsão):")
    print(matrix.round(2).T.to_string())

    origin = f"de {Path(args.judgments).name}" if args.judgments else "comparações por omissão, uma proposta"
    print(f"\nPesos dos critérios (AHP; {origin}):")
    for criterion, weight in zip(CRITERIA, ahp.weights):
        print(f"  {weight:6.3f}  {criterion.name}  ({'maior é melhor' if criterion.benefit else 'menor é melhor'})")
    verdict = "aceitável" if ahp.consistent else "ACIMA DE 0,1: comparações demasiado inconsistentes"
    print(f"  razão de consistência: {ahp.consistency_ratio:.3f} ({verdict})")

    weighted, equal = rank(matrix, ahp.weights), rank(matrix, np.ones(len(CRITERIA)))
    table = pd.DataFrame({
        "proximidade (AHP)": weighted["proximidade ao ideal"].round(3), "posição (AHP)": weighted["posição"],
        "proximidade (pesos iguais)": equal["proximidade ao ideal"].round(3), "posição (pesos iguais)": equal["posição"],
    })
    print("\nOrdenação TOPSIS (proximidade relativa à solução ideal: 1 é o melhor possível, 0 o pior):")
    print(table.sort_values("posição (AHP)").to_string())
    if list(weighted["posição"]) != list(equal["posição"]):
        print("\nA ordem muda com os pesos: a conclusão depende da importância dada a cada critério.")


if __name__ == "__main__":
    main()
