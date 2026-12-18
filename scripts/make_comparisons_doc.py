"""
Gera docs/comparacoes.md a partir dos resultados das comparações.

Lê, de uma pasta (por omissão data/processed/comparacoes), os ficheiros que os outros scripts gravam:

  astar_rf.csv + .json        evaluate_closed_loop.py --out ...                      (A*, floresta aleatória)
  topsis_rf.csv + .json       evaluate_closed_loop.py --planner topsis --out ...
  astar_histgb.csv + .json    evaluate_closed_loop.py --model gradient_boosting --model-params ... --out ...
  pesos_astar.csv [+ .json]   compare_planner_weights.py --out ...
  pesos_topsis.csv [+ .json]  compare_planner_weights.py --planner topsis --out ...
  estrategias.csv             compare_search_strategies.py --out ...

e escreve um documento com cinco secções: algoritmos de pesquisa (com um juiz TOPSIS que os
ordena), planeadores em ciclo fechado (A* contra TOPSIS), modelo de previsão em ciclo fechado
(floresta aleatória contra gradient boosting), sensibilidade aos pesos e configuração de cada
execução. O documento não leva datas, e dos caminhos gravados nos .json só mostra o nome do
ficheiro: os mesmos ficheiros dão sempre o mesmo documento. A pasta dos resultados aparece
relativa à raiz do repositório; uma pasta de fora (--dir) aparece como foi dada.

Um ficheiro em falta não é um erro: a secção diz que a comparação ainda não foi corrida e com
que comando se corre. Recusa-se a escrever (erro, sem tocar no documento que já existir) quando
dois resultados não são comparáveis: os .json mostram opções diferentes para além do fator que
se compara, os episódios não são os mesmos, ou um ficheiro não tem as colunas esperadas. Recusa
também um ficheiro que não é o que o nome diz (o planeador ou o modelo do .json ou do .csv não
são os desse nome), um .json de pesos que não é o registo dos seus resultados, resultados com
células vazias numa medida, uma execução do A* que falhou a verificação do futuro real de
evaluate_closed_loop.py (--max-oracle-rate; os ficheiros de uma execução falhada ficam gravados)
e uma pasta dada em --dir que não existe.

O juiz das estratégias de pesquisa (JUDGE_CRITERIA, JUDGE_JUDGMENTS) foi fixado antes de haver
resultados: não se muda depois de os ver.

Uso:
    python scripts/make_comparisons_doc.py
    python scripts/make_comparisons_doc.py --dir outra/pasta --out docs/comparacoes.md --bootstrap 5000
"""

import argparse
import json
import shlex
import sys
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path, PureWindowsPath
from typing import Callable, NamedTuple, Optional, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.compare_planner_weights import summarise  # noqa: E402
from scripts.compare_planners import KEY, MEASURES, SAME_IN_BOTH_RUNS, check_runs, paired_differences  # noqa: E402
from scripts.evaluate_closed_loop import LOCATION_DEFAULTS, bootstrap  # noqa: E402
from src.decision.multicriteria import NORMALISATIONS, AhpResult, ahp_weights, topsis  # noqa: E402
from src.planning.predictions import FeatureSettings, LearnedPrediction  # noqa: E402
from src.planning.scene_planning import SimulationConfig  # noqa: E402
from src.planning.speed_planner import PlannerConfig  # noqa: E402
from src.planning.topsis_planner import TopsisPlannerConfig  # noqa: E402

DEFAULT_DIR = "data/processed/comparacoes"
DEFAULT_BOOTSTRAP = 2000
# O limite da verificação do futuro real em evaluate_closed_loop.py (--max-oracle-rate), que o .json da execução não guarda.
DEFAULT_MAX_ORACLE_RATE = 0.02
# Valores por omissão das opções --model, --scenes e --samples de evaluate_closed_loop.py e de compare_planner_weights.py.
# Estão escritos dentro do main() desses scripts e não se conseguem importar: um comando reconstruído só leva estas
# opções quando o valor gravado é outro.
DEFAULT_MODEL = "random_forest"
DEFAULT_FILES = {"cenas": "planning_scenes.pkl", "amostras": "planning_samples.csv"}
STRATEGIES_FILE = "estrategias.csv"
# Execuções de evaluate_closed_loop.py: nome do ficheiro -> (planeador, modelo, opções que a distinguem das outras).
EVALUATION_RUNS = {
    "astar_rf": ("astar", "random_forest", []),
    "topsis_rf": ("topsis", "random_forest", ["--planner", "topsis"]),
    "astar_histgb": ("astar", "gradient_boosting", ["--model", "gradient_boosting", "--model-params", "'{...}'"]),
}
# No comando com que se pede a execução do gradient boosting, {...} fica no lugar dos hiperparâmetros: colado tal como
# está, o comando pára (não é JSON) em vez de correr o modelo com os valores por omissão.
PARAMETERS_NOTE = ("Os hiperparâmetros do gradient boosting dão-se em `--model-params`, um objeto JSON no lugar de `{...}`: sem essa "
                   "opção o modelo corre com os valores por omissão.")
# Ficheiros de compare_planner_weights.py: nome -> (planeador, como se chama no texto, opções).
WEIGHT_RUNS = {
    "pesos_astar": ("astar", "A*", []),
    "pesos_topsis": ("topsis", "planeador TOPSIS", ["--planner", "topsis"]),
}
PLANNER_LABELS = {"astar": "A*", "topsis": "TOPSIS"}
MODEL_LABELS = {
    "random_forest": "floresta aleatória",
    "gradient_boosting": "gradient boosting (HistGB)",
    "decision_tree": "árvore de decisão",
    "knn": "k-vizinhos",
}
STRATEGY_LABELS = {
    "astar": "A*",
    "uniform": "Custo uniforme (branch and bound)",
    "custo uniforme (branch and bound)": "Custo uniforme (branch and bound)",
    "greedy": "Gulosa",
    "bfs": "Em largura",
    "dfs": "Em profundidade",
    "idastar": "IDA*",
    "dfbnb": "Branch and bound em profundidade",
}
NORMALISATION_LABELS = {"vector": "vetorial", "min-max": "min-max", "z-score": "z-score"}
# Critérios do planeador TOPSIS (CRITERIA de src/planning/topsis_planner.py), como aparecem no documento.
CRITERION_LABELS = {"safety": "segurança", "progress": "progresso", "comfort": "conforto", "smoothness": "suavidade"}
# Tempos medidos em cada execução: mudam de uma para a outra mesmo quando o resto é igual.
TIMES = ("mean_prediction_ms", "mean_planning_ms", "max_cycle_ms")

# ----------------------------------------------------------------------------- o juiz das estratégias de pesquisa
FOUND, LIMIT = "encontra plano (%)", "limite atingido (%)"
COST, TIME, STORED = "custo / ótimo (média)", "tempo (ms, mediana)", "estados guardados (mediana)"
# colunas de estrategias.csv -> (título na tabela do documento, como se escreve o valor)
STRATEGY_COLUMNS = {
    FOUND: ("Encontra plano", "percent"),
    COST: ("Custo face ao A* (média)", "ratio"),
    "custo / ótimo (mediana)": ("Custo face ao A* (mediana)", "ratio"),
    "planos ótimos (%)": ("Planos ótimos", "percent"),
    "mais barato que o A* (%)": ("Mais baratos que o A*", "percent"),
    "estados expandidos (mediana)": ("Estados expandidos (mediana)", "count"),
    STORED: ("Estados guardados (mediana)", "count"),
    LIMIT: ("Limite atingido", "percent"),
    TIME: ("Tempo (ms, mediana)", "ms"),
    "tempo (ms, p95)": ("Tempo (ms, percentil 95)", "ms"),
}


class JudgeCriterion(NamedTuple):
    name: str
    benefit: bool  # True: maior é melhor; False: menor é melhor
    measure: str  # como se mede, para o documento
    column: str  # título da coluna na matriz de decisão do documento
    kind: str  # como se escreve o valor
    compute: Callable[[pd.DataFrame], pd.Series]  # da tabela de estrategias.csv para o valor de cada estratégia


# Critérios e comparações fixados antes de haver resultados. Não mudar depois de os ver: outras
# escolhas só entram como análise de sensibilidade.
JUDGE_CRITERIA = (
    JudgeCriterion("qualidade do plano", False,
                   "custo do plano a dividir pelo do A*, em média, só nos problemas em que a estratégia encontra plano",
                   "Qualidade do plano (custo face ao A*)", "ratio", lambda table: table[COST]),
    # O ficheiro só traz as duas percentagens em separado. A dos problemas com plano e sem atingir o
    # limite é o menor de "encontra plano" e "100 - limite atingido" quando um dos acontecimentos
    # implica o outro; se não, esse valor é um limite superior (ver o texto do documento).
    JudgeCriterion("fiabilidade", True,
                   "% dos problemas com plano encontrado sem atingir o limite de estados expandidos",
                   "Fiabilidade", "percent", lambda table: np.minimum(table[FOUND], 100.0 - table[LIMIT])),
    JudgeCriterion("tempo por plano", False, "tempo por plano, mediana (ms)", "Tempo por plano (ms)", "ms", lambda table: table[TIME]),
    JudgeCriterion("memória", False, "estados guardados em memória no pico, mediana", "Memória (estados guardados)", "count",
                   lambda table: table[STORED]),
)
# JUDGE_JUDGMENTS[i][j]: quantas vezes o critério i é mais importante do que o critério j, pela ordem de JUDGE_CRITERIA.
JUDGE_JUDGMENTS = (
    (1, 2, 3, 5),
    (1 / 2, 1, 2, 3),
    (1 / 3, 1 / 2, 1, 2),
    (1 / 5, 1 / 3, 1 / 2, 1),
)
JUDGE_NORMALISATION = "vector"  # a do TOPSIS clássico


def judge_weights() -> AhpResult:
    """Os pesos dos critérios do juiz (AHP sobre JUDGE_JUDGMENTS) e a análise de consistência."""
    return ahp_weights(JUDGE_JUDGMENTS)


def judge_matrix(strategies: pd.DataFrame) -> pd.DataFrame:
    """
    A matriz de decisão do juiz: uma linha por estratégia de estrategias.csv (cada peso do A* com
    peso é uma linha), uma coluna por critério, pela ordem de JUDGE_CRITERIA.

    Levanta ValueError se faltar uma coluna.
    """
    missing = [column for column in ("estratégia", *STRATEGY_COLUMNS) if column not in strategies.columns]
    if missing:
        raise ValueError(f"faltam as colunas {', '.join(missing)}")
    repeated = sorted(set(strategies["estratégia"][strategies["estratégia"].duplicated()]))
    if repeated:
        raise ValueError(f"tem estratégias repetidas ({', '.join(map(str, repeated))}): cada alternativa do juiz é uma linha")
    values = {criterion.name: np.asarray(criterion.compute(strategies), dtype=float) for criterion in JUDGE_CRITERIA}
    return pd.DataFrame(values, index=list(strategies["estratégia"]))


def judge_ranking(matrix: pd.DataFrame, weights: Optional[Sequence[float]] = None, normalisation: str = JUDGE_NORMALISATION) -> pd.DataFrame:
    """
    Proximidade TOPSIS à solução ideal e posição (1 = melhor) de cada estratégia, pela ordem da matriz.

    Uma estratégia sem valor num critério (sem plano em nenhum problema não tem custo para comparar)
    fica de fora: não aparece no resultado nem conta para a normalização, o ideal e o anti-ideal.
    Por omissão usa os pesos do AHP e a normalização do juiz oficial.
    """
    complete = matrix.dropna()
    weights = judge_weights().weights if weights is None else weights
    result = topsis(complete.to_numpy(dtype=float), weights, [criterion.benefit for criterion in JUDGE_CRITERIA], normalisation)
    return pd.DataFrame({"proximidade": result.closeness, "posição": result.ranking}, index=complete.index)


# ----------------------------------------------------------------------------- cada execução é a que o nome do ficheiro diz
def empty_cells(results: pd.DataFrame, columns: Sequence[str]) -> list[str]:
    """Das colunas pedidas, as que têm células vazias: uma média tirada delas seria sobre menos episódios do que se diz."""
    return [column for column in columns if column in results.columns and results[column].isna().any()]


def oracle_rate(results: pd.DataFrame, record: dict) -> Optional[float]:
    """
    A fração de episódios com colisão por culpa do planeador quando ele conhece o futuro real e os
    sinais (a fonte que o .json nomeia em sinais_futuros.analise_isolada). None se a execução não a tiver.
    """
    source = (record.get("sinais_futuros") or {}).get("analise_isolada")
    if source is None or "at_fault_collision" not in results.columns or "source" not in results.columns:
        return None
    hits = results.loc[results.source == source, "at_fault_collision"]
    return None if hits.empty else float(hits.astype(float).mean())


def check_run(name: str, results: pd.DataFrame, record: dict, max_oracle_rate: float = DEFAULT_MAX_ORACLE_RATE) -> None:
    """
    Levanta ValueError se os dois ficheiros de uma execução de evaluate_closed_loop.py não forem
    os que o nome diz (EVALUATION_RUNS): o .json não tem as partes de um registo dessa avaliação,
    os resultados não têm as colunas dela, ou o planeador e o modelo não são os de `name`. Sem
    isto, um ficheiro gravado com o nome de outro seria descrito como o que não é.

    Também se os resultados tiverem células vazias numa medida, e se a execução for do A* e tiver
    falhado a verificação do futuro real: evaluate_closed_loop.py grava os resultados antes de
    terminar com "VERIFICAÇÃO FALHADA", por isso os ficheiros de uma execução falhada existem.
    """
    planner, model, _ = EVALUATION_RUNS[name]
    absent = [part for part in ("planeador", "planeador_usado", "simulacao", "modelo") if not isinstance(record.get(part), dict)]
    if absent:
        raise ValueError(f"`{name}.json` não tem {listed([f'«{part}»' for part in absent])}: "
                         "não é o registo de uma execução de evaluate_closed_loop.py")
    missing = [column for column in (*KEY, "planner") if column not in results.columns]
    if missing:
        raise ValueError(f"`{name}.csv` não tem as colunas {', '.join(missing)}: não são os resultados por episódio de evaluate_closed_loop.py")
    recorded, driven = record["planeador_usado"].get("tipo"), sorted(set(results.planner.dropna()))
    if recorded != planner:
        raise ValueError(f"`{name}.json` é de uma execução do planeador {recorded!r} e devia ser do {planner!r}")
    if driven != [planner]:
        raise ValueError(f"`{name}.csv` tem resultados do planeador {driven} (coluna planner) e devia ser só do {planner!r}")
    if record["modelo"].get("model_type") != model:
        raise ValueError(f"`{name}.json` é de uma execução com o modelo {record['modelo'].get('model_type')!r} e devia ser {model!r}")
    empty = empty_cells(results, list(MEASURES))
    if empty:
        raise ValueError(f"`{name}.csv` tem células vazias em {', '.join(empty)}: as médias não seriam sobre todos os episódios")
    rate = oracle_rate(results, record)
    if planner == "astar" and rate is not None and rate > max_oracle_rate:
        source = record["sinais_futuros"]["analise_isolada"]
        raise ValueError(f"`{name}.csv`: com «{source}» o A* colide em {percent(100 * rate)} dos episódios, acima do limite de "
                         f"{percent(100 * max_oracle_rate)} (`--max-oracle-rate`). A execução falhou a verificação de "
                         "evaluate_closed_loop.py e os seus números não são de confiança")


# ----------------------------------------------------------------------------- modelo de previsão: as duas execuções
def different_options(first: dict, second: dict, parts: Sequence[str]) -> list[str]:
    """Os nomes das opções gravadas nos .json que não são iguais nas duas execuções, chave a chave dentro de cada parte."""
    different = []
    for part in parts:
        a, b = first.get(part), second.get(part)
        if isinstance(a, dict) and isinstance(b, dict):
            different += [f"{part}.{key}" for key in sorted(set(a) | set(b)) if a.get(key) != b.get(key)]
        elif a != b:
            different.append(part)
    return different


def check_model_runs(first: dict, second: dict) -> None:
    """
    Levanta ValueError se as duas execuções de evaluate_closed_loop.py não servirem para comparar
    modelos de previsão: têm de ter as mesmas opções em tudo menos no modelo (as mesmas partes do
    .json que compare_planners.py exige iguais, mais o planeador usado e a estratégia de pesquisa),
    a pesquisa tem de ser a A*, e o modelo tem de ser diferente.
    """
    same = [part for part in (*SAME_IN_BOTH_RUNS, "planeador_usado") if part != "modelo"]
    different = different_options(first, second, same)
    if different:
        raise ValueError(f"as duas execuções correram com opções diferentes ({', '.join(different)}): "
                         "só o modelo de previsão pode mudar. Repita-as com as mesmas cenas, partições e opções")
    search = (first.get("planeador") or {}).get("search")
    if search != "astar":
        raise ValueError(f"as duas execuções usaram search={search!r}: os modelos comparam-se com o A* (search='astar')")
    if first.get("modelo") == second.get("modelo"):
        raise ValueError(f"as duas execuções usam o mesmo modelo de previsão ({first.get('modelo')}): não há o que comparar")


def check_model_pair(first: pd.DataFrame, second: pd.DataFrame) -> None:
    """
    Levanta ValueError se os dois resultados, ambos do A*, não forem comparáveis episódio a episódio.
    São as verificações de compare_planners.check_pair, que só serve para um resultado do A* e
    outro do TOPSIS: aqui a coluna planner tem de dizer astar nos dois.
    """
    for name, results in zip(("primeiro", "segundo"), (first, second)):
        missing = [c for c in KEY + ["location", "planner"] + list(MEASURES) if c not in results.columns]
        if missing:
            raise ValueError(f"o {name} resultado não tem as colunas {missing}")
        if results.duplicated(KEY).any():
            raise ValueError(f"o {name} resultado tem episódios repetidos")
        if set(results.planner.dropna()) != {"astar"}:
            raise ValueError(f"o {name} resultado é do planeador {sorted(set(results.planner.dropna()))} (coluna planner): "
                             "os modelos comparam-se com o A* nos dois")
    a, b = first.set_index(KEY), second.set_index(KEY)
    if set(a.index) != set(b.index):
        only_a, only_b = len(set(a.index) - set(b.index)), len(set(b.index) - set(a.index))
        raise ValueError(f"os dois resultados não cobrem os mesmos episódios ({only_a} só no primeiro, {only_b} só no segundo): "
                         "corra os dois com as mesmas cenas, partições e opções")
    moved = (a.location != b.location.reindex(a.index)).sum()
    if moved:
        raise ValueError(f"{moved} episódios estão num local diferente nos dois resultados: os intervalos por local não seriam os mesmos")


def model_differences(first: pd.DataFrame, second: pd.DataFrame, n_boot: int = DEFAULT_BOOTSTRAP, seed: int = 0) -> pd.DataFrame:
    """
    Uma linha por medida, só para a fonte de previsão aprendida: média com o modelo de cada
    execução, diferença (segunda menos primeira) nos mesmos episódios e o seu IC a 95% por
    reamostragem dos locais, o mesmo de evaluate_closed_loop.py.
    """
    check_model_pair(first, second)
    learned = LearnedPrediction.name
    both = pd.concat([
        first[first.source == learned].assign(source="first"),
        second[second.source == learned].assign(source="second"),
    ])
    if both.empty:
        raise ValueError(f"os resultados não têm a fonte de previsão aprendida ({learned!r})")
    rows = []
    for column, (_, unit, factor) in MEASURES.items():
        scaled = both.assign(**{column: both[column].astype(float) * factor})
        wide, _, diff = bootstrap(scaled, column, ["second", "first"], n_boot, seed)
        low, high = diff[("second", "first")]
        rows.append({
            "measure": column, "unit": unit, "episodes": len(wide),
            "first": wide["first"].mean(), "second": wide["second"].mean(),
            "difference": wide["second"].mean() - wide["first"].mean(), "low": low, "high": high,
        })
    return pd.DataFrame(rows)


def unchanged_sources(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    """
    Verificação das fontes de previsão que não usam o modelo (todas menos a aprendida): com o mesmo
    planeador e as mesmas opções têm de dar o mesmo nas duas execuções. Uma linha por fonte: os
    episódios, quantos têm algum valor diferente e em que colunas. Comparam-se todas as colunas
    comuns aos dois resultados, menos os tempos medidos (TIMES).
    """
    columns = [c for c in first.columns if c in second.columns and c not in (*KEY, *TIMES)]
    rows = []
    for source in dict.fromkeys(first.source):
        if source == LearnedPrediction.name:
            continue
        a = first[first.source == source].set_index(KEY)[columns]
        b = second[second.source == source].set_index(KEY)[columns].reindex(a.index)
        differs = ~((a == b) | (a.isna() & b.isna()))
        rows.append({
            "source": source, "episodes": len(a), "different": int(differs.any(axis=1).sum()),
            "columns": ", ".join(column for column in columns if differs[column].any()),
        })
    return pd.DataFrame(rows, columns=["source", "episodes", "different", "columns"])


# ----------------------------------------------------------------------------- pesos: os perfis de um ficheiro
def check_weight_results(results: pd.DataFrame, planner: str) -> None:
    """Levanta ValueError se o ficheiro de compare_planner_weights.py não der uma tabela de perfis comparáveis."""
    needed = ["profile", *KEY, "at_fault_collision", "other_collision", "hard_brake_steps", "mean_abs_acceleration",
              "mean_abs_jerk", "progress", "logged_progress", "infeasible_plans", "mean_expanded", "ms_per_cycle"]
    missing = [column for column in needed if column not in results.columns]
    if missing:
        raise ValueError(f"faltam as colunas {', '.join(missing)}")
    empty = empty_cells(results, needed)
    if empty:
        raise ValueError(f"tem células vazias em {', '.join(empty)}: as médias não seriam sobre todos os episódios")
    if "planner" not in results.columns:
        if planner != "astar":  # a versão de compare_planner_weights.py que não grava a coluna só corre o A*
            raise ValueError(f"não tem a coluna planner: vem de uma versão de compare_planner_weights.py que só corre o A*, "
                             f"por isso não são resultados do planeador {planner}")
    elif set(results.planner.dropna()) != {planner}:
        raise ValueError(f"tem resultados do planeador {sorted(set(results.planner.dropna()))} (coluna planner) e devia ser só do {planner}")
    if results.duplicated(["profile", *KEY]).any():
        raise ValueError("tem episódios repetidos no mesmo perfil")
    covered = {profile: set(zip(rows.scenario_id, rows.start_step, rows.source)) for profile, rows in results.groupby("profile", sort=False)}
    reference = next(iter(covered.values()))
    different = [profile for profile, seen in covered.items() if seen != reference]
    if different:
        raise ValueError(f"os perfis não cobrem os mesmos episódios ({', '.join(different)} contra {next(iter(covered))}): "
                         "as diferenças entre perfis não viriam só do perfil")


def check_weight_record(record: dict, results: pd.DataFrame, planner: str) -> None:
    """
    Levanta ValueError se o .json não for o registo destes resultados de compare_planner_weights.py:
    é de outro planeador, ou os perfis ou as fontes de previsão que guarda não são os dos resultados.
    Só se compara o que o .json tiver.
    """
    recorded = (record.get("planeador_usado") or {}).get("tipo")
    if recorded is not None and recorded != planner:
        raise ValueError(f"é o registo de uma execução do planeador {recorded!r} e devia ser do {planner!r}")
    for part, column, what in (("perfis", "profile", "perfis"), ("fontes", "source", "fontes de previsão")):
        if record.get(part) is not None and set(record[part]) != set(results[column]):
            raise ValueError(f"guarda os {what} {sorted(record[part])} («{part}») e os resultados têm {sorted(set(results[column]))}: "
                             "não é o registo destes resultados")


# ----------------------------------------------------------------------------- escrita
MINUS = "\u2212"


def number(value, decimals: int = 2, sign: bool = False) -> str:
    """Um número com vírgula decimal; "—" se não houver valor. Um valor que arredonda a zero escreve-se sem sinal."""
    if value is None or pd.isna(value):
        return "—"
    text = f"{float(value):+.{decimals}f}" if sign else f"{float(value):.{decimals}f}"
    if float(text) == 0.0:
        text = f"{0.0:.{decimals}f}"
    return text.replace("-", MINUS).replace(".", ",")


def count(value) -> str:
    """Uma contagem: sem casas decimais se for inteira (uma mediana pode não ser), com espaço nos milhares a partir de 10 000."""
    if value is None or pd.isna(value):
        return "—"
    value = float(value)
    whole, _, fraction = f"{value:,.{0 if value == round(value) else 1}f}".partition(".")
    whole = whole.replace(",", " " if abs(value) >= 10_000 else "")
    return (whole + ("," + fraction if fraction else "")).replace("-", MINUS)


def percent(value) -> str:
    return "—" if value is None or pd.isna(value) else number(value, 1) + "%"


def plain(value) -> str:
    """Um valor de configuração como foi dado (0,3 e não 0,30), com vírgula decimal."""
    if value is None:
        return "—"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    return f"{value:g}".replace("-", MINUS).replace(".", ",")


FORMATS = {
    "percent": percent,
    "ratio": number,
    "count": count,
    "ms": lambda value: "—" if pd.isna(value) else count(round(float(value))),
}


def table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """As linhas de uma tabela em Markdown."""
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers), *("| " + " | ".join(row) + " |" for row in rows)]


def capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]


def listed(items: Sequence[str]) -> str:
    """"a", "a e b", "a, b e c"."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " e " + items[-1]


def strategy_label(name: str) -> str:
    """O nome de uma estratégia de estrategias.csv como aparece no documento."""
    if name.startswith("weighted_astar w="):
        return "A* com peso, w = " + name.split("=", 1)[1].replace(".", ",")
    return STRATEGY_LABELS.get(name, name)


def model_label(record: dict) -> str:
    """O nome do modelo de previsão de uma execução, a partir do seu .json."""
    model = (record.get("modelo") or {}).get("model_type")
    return "não gravado" if model is None else MODEL_LABELS.get(model, str(model))


def model_parameters(record: dict) -> dict:
    """Os hiperparâmetros do modelo que o .json guarda (vazio: os valores por omissão)."""
    return {name: value for name, value in (record.get("modelo") or {}).items() if name != "model_type"}


def parameters_text(parameters: dict) -> str:
    return ", ".join(f"{name}={json.dumps(value, ensure_ascii=False)}" for name, value in parameters.items())


def shown_parameters(record: dict) -> str:
    """Os hiperparâmetros com que o modelo de uma execução correu, como aparecem no documento."""
    parameters = model_parameters(record)
    return f"`{parameters_text(parameters)}`" if parameters else "os do modelo, por omissão"


def source_label(source: str, record: dict) -> str:
    """O nome de uma fonte de previsão: a aprendida chama-se sempre o mesmo nos resultados, por isso leva o nome do modelo."""
    return model_label(record) if source == LearnedPrediction.name else source


def file_name(recorded) -> str:
    """Só o nome de um ficheiro gravado no .json: o caminho é o do computador onde a execução correu."""
    return "—" if not recorded else PureWindowsPath(str(recorded)).name


def shown_path(path: Path) -> str:
    """Como uma pasta aparece no documento: relativa à raiz do repositório quando está dentro dele."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def short_commit(record: dict) -> str:
    return f"`{str(record['commit'])[:7]}`" if record.get("commit") else "não gravado"


class Run(NamedTuple):
    """Uma execução de evaluate_closed_loop.py: os resultados por episódio e o .json gravado ao lado."""

    name: str
    results: pd.DataFrame
    record: dict


class Inputs(NamedTuple):
    folder: Path
    shown: str  # como a pasta aparece no documento
    n_boot: int
    max_oracle_rate: float = DEFAULT_MAX_ORACLE_RATE

    def missing(self, *names: str) -> list[str]:
        """Dos ficheiros pedidos, os que não existem na pasta."""
        return [name for name in names if not (self.folder / name).is_file()]

    def results(self, name: str) -> pd.DataFrame:
        try:
            return pd.read_csv(self.folder / name, dtype={"scenario_id": "string"})
        except ValueError as exc:  # ficheiro vazio ou que não é uma tabela
            raise ValueError(f"`{name}`: não se consegue ler ({exc})") from exc

    def record(self, name: str) -> dict:
        try:
            record = json.loads((self.folder / name).read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ValueError(f"`{name}`: não é JSON ({exc})") from exc
        if not isinstance(record, dict):
            raise ValueError(f"`{name}`: não é o registo de uma execução")
        return record

    def run(self, name: str) -> Optional[Run]:
        """A execução `name`, ou None se faltar o .csv ou o .json."""
        if self.missing(f"{name}.csv", f"{name}.json"):
            return None
        return Run(name, self.results(f"{name}.csv"), self.record(f"{name}.json"))


def exact(value: float) -> str:
    """Um número gravado como se escreve numa linha de comandos: todos os algarismos (o `:g` cortava aos seis), e 6 em vez de 6.0."""
    return repr(float(value)).removesuffix(".0")


def changed_options(recorded: dict, defaults: dict, prefix: str) -> list[str]:
    """As opções da linha de comandos para os valores gravados que não são os por omissão (números e texto: os que têm opção)."""
    options = []
    for key, value in recorded.items():
        if key in defaults and value != defaults[key] and isinstance(value, (int, float, str)) and not isinstance(value, bool):
            options += [f"{prefix}{key.replace('_', '-')}", exact(value) if isinstance(value, float) else str(value)]
    return options


def as_recorded(config) -> dict:
    """Os valores por omissão de uma configuração, como ficam depois de gravados num .json (listas em vez de tuplos)."""
    return json.loads(json.dumps(asdict(config)))


def model_options(record: dict) -> list[str]:
    """--model e --model-params de uma execução, a partir do seu .json: o modelo se não for o por omissão, e os hiperparâmetros dados."""
    if not record.get("modelo"):
        return []
    model, parameters = record["modelo"].get("model_type"), model_parameters(record)
    options = ["--model", str(model)] if model != DEFAULT_MODEL else []
    return options + (["--model-params", shlex.quote(json.dumps(parameters))] if parameters else [])


def data_options(record: dict) -> list[str]:
    """--scenes e --samples de uma execução (se não forem os ficheiros por omissão) e --splits, ou --test-scenes no teste final."""
    options = []
    for option, key in (("--scenes", "cenas"), ("--samples", "amostras")):
        if record.get(key) and file_name(record[key]) != DEFAULT_FILES[key]:
            options += [option, shlex.quote(file_name(record[key]))]
    if record.get("cenas_de_teste"):
        return options + ["--test-scenes", shlex.quote(file_name(record["cenas_de_teste"]))]
    return options + (["--splits", str(record["partes"])] if record.get("partes") is not None else [])


def evaluation_command(name: str, record: Optional[dict], shown: str) -> str:
    """
    O comando de evaluate_closed_loop.py que repete uma execução, reconstruído do seu .json: só
    aparecem as opções cujo valor gravado não é o valor por omissão atual. Sem .json, o comando
    com que a execução é pedida.
    """
    out = ["--out", f"{shown}/{name}.csv"]
    if record is None:
        return " ".join(["python scripts/evaluate_closed_loop.py", *EVALUATION_RUNS[name][2], *out])
    used = record.get("planeador_usado") or {}
    options = ["--planner", used["tipo"]] if used.get("tipo", "astar") != "astar" else []
    options += model_options(record) + data_options(record)
    options += changed_options(record.get("planeador") or {}, as_recorded(PlannerConfig()), "--")
    options += changed_options(record.get("simulacao") or {}, as_recorded(SimulationConfig()), "--")
    options += changed_options(record.get("previsao") or {}, as_recorded(FeatureSettings()), "--feature-")
    options += changed_options(record.get("locais") or {}, LOCATION_DEFAULTS, "--location-")
    if used.get("tipo") == "topsis":
        recorded, defaults = used.get("topsis") or {}, as_recorded(TopsisPlannerConfig())
        options += changed_options(recorded, defaults, "--topsis-")
        if recorded.get("weights") is not None:
            options += ["--topsis-weights", *map(exact, recorded["weights"])]
        elif "judgments" in recorded and recorded["judgments"] != defaults["judgments"]:
            options += ["--topsis-judgments", shlex.quote(json.dumps(recorded["judgments"]))]
    return " ".join(["python scripts/evaluate_closed_loop.py", *options, *out])


def weights_command(name: str, record: Optional[dict], shown: str) -> str:
    """
    O comando de compare_planner_weights.py que repete uma execução: com o seu .json, leva o modelo,
    os ficheiros, as partes, os locais, os perfis e as fontes que lá ficaram. Sem .json, o comando
    com que a execução é pedida.
    """
    options = list(WEIGHT_RUNS[name][2])
    if record is not None:
        options += model_options(record) + data_options(record)
        options += changed_options(record.get("locais") or {}, LOCATION_DEFAULTS, "--location-")
        if record.get("perfis"):
            options += ["--profiles", *map(shlex.quote, record["perfis"])]
        if record.get("fontes") and list(record["fontes"]) != [LearnedPrediction.name]:
            options += ["--sources", *map(shlex.quote, record["fontes"])]
    return " ".join(["python scripts/compare_planner_weights.py", *options, "--out", f"{shown}/{name}.csv"])


def strategies_command(shown: str) -> str:
    return f"python scripts/compare_search_strategies.py --out {shown}/{STRATEGIES_FILE}"


def not_run(inputs: Inputs, missing: Sequence[str], commands: Sequence[str]) -> list[str]:
    """O que uma secção diz quando lhe faltam ficheiros."""
    files = listed([f"`{name}`" for name in missing])
    return [f"Esta comparação ainda não foi corrida: falta{'m' if len(missing) > 1 else ''} {files} em `{inputs.shown}/`. Para a correr:",
            "", "```bash", *commands, "```", ""]


def refusing(what: str, check: Callable, *arguments):
    """Corre uma verificação e, se ela recusar, diz de que ficheiros se trata."""
    try:
        return check(*arguments)
    except ValueError as exc:
        raise ValueError(f"{what}: {exc}") from exc


def difference_table(rows: pd.DataFrame, headers: Sequence[str]) -> list[str]:
    """
    A tabela de uma comparação emparelhada: uma linha por medida, com a média de cada lado, a
    diferença (a negrito se o intervalo excluir o zero) e o intervalo. `rows` tem as colunas
    measure, unit, first, second, difference, low e high.
    """
    lines = []
    for row in rows.itertuples():
        difference = f"{number(row.difference, sign=True)} {row.unit}"
        if row.low > 0 or row.high < 0:  # sem intervalo (NaN) não há negrito
            difference = f"**{difference}**"
        lines.append([capitalised(MEASURES[row.measure][0]), number(row.first), number(row.second), difference,
                      f"[{number(row.low, sign=True)}; {number(row.high, sign=True)}]"])
    return table(headers, lines)


TIME_WARNING = ("O tempo de planeamento por ciclo depende do computador e do que mais estiver a correr nele; o `.json` não "
                "guarda o número de processos da execução (`--workers`).")


def mode_note(record: dict) -> str:
    """O modo que a execução gravou no .json: é o que diz se os números são de desenvolvimento ou do teste final."""
    mode = str(record.get("modo") or "")
    if mode.startswith("desenvolvimento"):
        return f"**Números de desenvolvimento** (modo gravado no `.json`: {mode}): não são o resultado do teste final."
    if mode.startswith("teste final"):
        return "**Números do teste final** (modo gravado no `.json`)."
    return f"Modo gravado no `.json`: {mode or 'nenhum'}."


def commits_note(first: Run, second: Run) -> list[str]:
    """Um aviso quando duas execuções que se comparam não são do mesmo commit (o .json de cada uma diz qual)."""
    if first.record.get("commit") == second.record.get("commit"):
        return []
    return [f"As duas execuções não são do mesmo commit: `{first.name}` é de {short_commit(first.record)} e `{second.name}` "
            f"de {short_commit(second.record)}. As opções gravadas são iguais, mas o código pode não ser.", ""]


# ----------------------------------------------------------------------------- 1. algoritmos de pesquisa
def judge_definition() -> list[str]:
    """O juiz, como foi fixado: critérios, sentido, pesos e de onde vêm. Não depende dos resultados."""
    ahp = judge_weights()
    names = [criterion.name for criterion in JUDGE_CRITERIA]
    fraction = lambda value: str(Fraction(value).limit_denominator(9))  # noqa: E731
    verdict = "abaixo de 0,1: as comparações são coerentes" if ahp.consistent else "ACIMA DE 0,1: comparações demasiado inconsistentes"
    return [
        "### O juiz: ordenar as estratégias com TOPSIS",
        "",
        "Nenhuma medida diz, sozinha, qual é a melhor estratégia: uma pode ser a mais rápida e dar planos piores, outra "
        "guardar poucos estados e esgotar o limite. O TOPSIS junta os critérios: a melhor alternativa é a que fica mais perto "
        "da solução ideal (o melhor valor de cada critério) e mais longe da anti-ideal (o pior valor de cada um). O resultado "
        "é a proximidade ao ideal, entre 0 (a pior possível) e 1 (a melhor possível).",
        "",
        "**Os critérios, o sentido de cada um e os pesos foram fixados antes de haver resultados.**",
        "",
        *table(["Critério", "Como se mede", "Sentido", "Peso (AHP)"], [
            [capitalised(criterion.name), capitalised(criterion.measure), "Maior é melhor" if criterion.benefit else "Menor é melhor",
             number(weight, 3)]
            for criterion, weight in zip(JUDGE_CRITERIA, ahp.weights)
        ]),
        "",
        "Os pesos saem do AHP (`ahp_weights` de `src/decision/multicriteria.py`): comparam-se os critérios dois a dois e cada "
        "valor da tabela seguinte diz quantas vezes o critério da linha é mais importante do que o da coluna.",
        "",
        *table(["", *map(capitalised, names)], [
            [capitalised(name), *map(fraction, row)] for name, row in zip(names, JUDGE_JUDGMENTS)
        ]),
        "",
        f"Dá os pesos {' / '.join(number(weight, 3) for weight in ahp.weights)}, com razão de consistência "
        f"{number(ahp.consistency_ratio, 3)} ({verdict}).",
        "",
        f"- **Normalização:** a {NORMALISATION_LABELS[JUDGE_NORMALISATION]}, x / √(Σx²), a do TOPSIS clássico "
        "(`topsis` do mesmo módulo).",
        "- **Alternativas:** cada estratégia do ficheiro. Cada peso do A* com peso é uma alternativa.",
        "- **Qualidade do plano:** a média do custo face ao A* só conta os problemas em que a estratégia encontra plano. "
        "Os problemas em que falha pesam na fiabilidade, não aqui.",
        f"- **Fiabilidade:** o ficheiro traz em separado a percentagem de problemas com plano e a percentagem em que o limite "
        f"foi atingido, as duas sobre os problemas em que o A* encontra plano (por isso o A* tem 100% por construção). A "
        f"percentagem com plano e sem atingir o limite calcula-se como o menor de «{FOUND}» e 100 − «{LIMIT}». É exata quando "
        "um dos acontecimentos implica o outro, que é o caso das pesquisas só de velocidade: uma pesquisa que esgota o limite "
        "fica sem plano, ou (no branch and bound em profundidade, que devolve o melhor plano que já tinha) só fica sem plano "
        "quando o esgota. Com desvio lateral (`--max-lateral-offset` acima de 0) uma pesquisa que esgota o limite é repetida "
        "sem desvio e pode acabar com plano: aí o valor é um limite superior. O ficheiro não diz com que opções foi corrido.",
        "",
    ]


def judge_results(matrix: pd.DataFrame) -> list[str]:
    """A matriz de decisão, a ordenação oficial e a análise de sensibilidade."""
    labels = {name: strategy_label(name) for name in matrix.index}
    ahp = judge_weights()
    lines = [
        "**Matriz de decisão** (uma linha por alternativa):",
        "",
        *table(["Estratégia", *(criterion.column for criterion in JUDGE_CRITERIA)], [
            [labels[name], *(FORMATS[criterion.kind](row[criterion.name]) for criterion in JUDGE_CRITERIA)]
            for name, row in matrix.iterrows()
        ]),
        "",
    ]
    for name, row in matrix[matrix.isna().any(axis=1)].iterrows():
        reason = ("não encontrou plano em nenhum problema: não tem custo para comparar" if pd.isna(row[JUDGE_CRITERIA[0].name])
                  else "não tem valor em todos os critérios")
        lines += [f"{labels[name]} {reason} e fica fora da ordenação (não entra na normalização nem no ideal).", ""]
    if len(matrix.dropna()) < 2:
        return lines + ["São precisas pelo menos duas estratégias com valor em todos os critérios para as ordenar.", ""]
    official = judge_ranking(matrix)
    ranked = official.sort_values("posição")
    lines += [
        "**Ordenação do juiz (resultado oficial desta comparação):**",
        "",
        *table(["Posição", "Estratégia", "Proximidade ao ideal"], [
            [str(row.posição), labels[row.Index], number(row.proximidade, 3)] for row in ranked.itertuples()
        ]),
        "",
    ]
    # Posições seguidas com a mesma proximidade às casas mostradas: a tabela ordena-as, mas não as distingue.
    shown = [number(closeness, 3) for closeness in ranked["proximidade"]]
    ties, start = [], 0
    for end in range(1, len(shown) + 1):
        if end == len(shown) or shown[end] != shown[start]:
            if end - start > 1:
                ties.append(listed([str(position) for position in ranked["posição"].iloc[start:end]]))
            start = end
    if ties:
        lines += [f"As posições {'; '.join(ties)} diferem em menos de 0,001 na proximidade: à precisão mostrada são um empate.", ""]
    lines += [
        "«Oficial» refere-se ao juiz: os critérios, os pesos e a normalização fixados antes dos resultados. Não diz que "
        f"estratégia o planeador usa: por omissão é `{PlannerConfig().search}` (`PlannerConfig.search`), seja qual for a "
        "primeira desta tabela.",
        "",
    ]

    # Sensibilidade: a mesma matriz com outras escolhas de quem decide. A ordenação oficial não muda com isto.
    others = [normalisation for normalisation in NORMALISATIONS if normalisation != JUDGE_NORMALISATION]
    variants = {
        f"Juiz oficial (pesos do AHP, {NORMALISATION_LABELS[JUDGE_NORMALISATION]})": official,
        f"Pesos iguais, {NORMALISATION_LABELS[JUDGE_NORMALISATION]}": judge_ranking(matrix, np.ones(len(JUDGE_CRITERIA))),
        **{f"Pesos do AHP, {NORMALISATION_LABELS[other]}": judge_ranking(matrix, ahp.weights, other) for other in others},
    }
    cell = lambda ranking, name: f"{ranking.loc[name, 'posição']} ({number(ranking.loc[name, 'proximidade'], 3)})"  # noqa: E731
    lines += [
        "#### Análise de sensibilidade (não é o resultado oficial)",
        "",
        f"A mesma matriz de decisão com pesos iguais nos {len(JUDGE_CRITERIA)} critérios e, mantendo os pesos do AHP, com as "
        f"outras normalizações do módulo ({listed([NORMALISATION_LABELS[other] for other in others])}). Serve para ver se a "
        "ordem depende destas escolhas; o resultado oficial é o da primeira coluna. Em cada célula: posição (proximidade ao ideal).",
        "",
        *table(["Estratégia", *variants], [
            [labels[name], *(cell(ranking, name) for ranking in variants.values())] for name in official.sort_values("posição").index
        ]),
        "",
    ]
    first = {title: labels[ranking["posição"].idxmin()] for title, ranking in variants.items()}
    if len(set(first.values())) == 1:
        lines += [f"O primeiro lugar é o mesmo nas {len(variants)} ordenações: {next(iter(first.values()))}.", ""]
    else:
        lines += ["O primeiro lugar muda com estas escolhas: " + "; ".join(f"{winner} ({title[:1].lower() + title[1:]})"
                                                                        for title, winner in first.items()) + ".", ""]
    return lines


def strategies_section(inputs: Inputs) -> list[str]:
    lines = [
        "## 1. Algoritmos de pesquisa",
        "",
        "Os mesmos problemas de planeamento, tirados das cenas de desenvolvimento (o script recusa os ficheiros do teste "
        "final), resolvidos por cada estratégia de pesquisa do planeador (`scripts/compare_search_strategies.py`, previsão de "
        "velocidade constante). Todas usam a mesma função de sucessores: as mesmas ações, custos, heurística e restrições "
        "rígidas. Só muda a ordem por que os estados são expandidos e o que se guarda em memória (ver "
        "`docs/planeador_ciclo_fechado.md`).",
        "",
    ]
    if inputs.missing(STRATEGIES_FILE):
        return lines + not_run(inputs, [STRATEGIES_FILE], [strategies_command(inputs.shown)]) + judge_definition() + [
            "Sem resultados, ainda não há matriz de decisão nem ordenação.", ""]
    strategies = inputs.results(STRATEGIES_FILE)
    matrix = refusing(f"`{STRATEGIES_FILE}`", judge_matrix, strategies)
    lines += [
        *table(["Estratégia", *(title for title, _ in STRATEGY_COLUMNS.values())], [
            [strategy_label(row["estratégia"]), *(FORMATS[kind](row[column]) for column, (_, kind) in STRATEGY_COLUMNS.items())]
            for _, row in strategies.iterrows()
        ]),
        "",
        "- «Encontra plano», «Limite atingido» e as medianas são sobre os problemas em que o A* encontra plano. O custo face "
        "ao A*, «Planos ótimos» e «Mais baratos que o A*» só contam os problemas em que a própria estratégia encontra plano.",
        "- Só com velocidade (sem desvio lateral), uma pesquisa que esgote o limite de estados expandidos conta como sem "
        "plano, exceto o branch and bound em profundidade, que devolve o melhor plano que já tinha (sem prova de que é o "
        "mais barato).",
        "- Estados guardados: a tabela de custos nas pesquisas com fila de prioridade; o caminho mais fundo no IDA* e no "
        "branch and bound em profundidade.",
        "- O tempo inclui a construção da grelha distância-tempo, igual para todas as estratégias, e depende do computador "
        "e do que mais estiver a correr nele.",
        "- O ficheiro não guarda o número de problemas, o horizonte nem o limite de estados expandidos, e "
        "`compare_search_strategies.py` não grava `.json`: são os da linha de comandos com que foi corrido.",
        "",
    ]
    return lines + judge_definition() + judge_results(matrix)


# ----------------------------------------------------------------------------- 2. planeadores em ciclo fechado
def planners_section(inputs: Inputs, runs: dict) -> list[str]:
    lines = [
        "## 2. Planeadores em ciclo fechado: A* contra TOPSIS",
        "",
        "O planeador TOPSIS gera perfis de velocidade, põe de parte os que violam as restrições rígidas do A* e escolhe um com "
        "TOPSIS; o A* procura o plano mais barato no grafo de estados fundidos (estados muito próximos contam como um só). Os "
        "dois conduzem os mesmos episódios em ciclo fechado (`scripts/evaluate_closed_loop.py`), com o mesmo modelo de previsão.",
        "",
    ]
    missing = inputs.missing("astar_rf.csv", "astar_rf.json", "topsis_rf.csv", "topsis_rf.json")
    if missing:
        commands = [evaluation_command(name, None, inputs.shown) for name in ("astar_rf", "topsis_rf") if any(m.startswith(name) for m in missing)]
        return lines + not_run(inputs, missing, commands)
    astar, topsis_run = runs["astar_rf"], runs["topsis_rf"]
    pair = "`astar_rf` e `topsis_rf`"
    refusing(pair, check_runs, astar.record, topsis_run.record)
    differences = refusing(pair, paired_differences, astar.results, topsis_run.results, inputs.n_boot)
    differences = differences.rename(columns={"astar": "first", "topsis": "second"})
    lines += [
        "As duas execuções têm as mesmas cenas, partições e opções e cobrem os mesmos episódios: só muda o planeador. "
        "O script recusa-se a escrever este documento se não for assim (verificações de `scripts/compare_planners.py`).",
        "",
        mode_note(astar.record),
        "",
        *commits_note(astar, topsis_run),
        "Para cada fonte de previsão: a média de cada medida com cada planeador, a diferença emparelhada (TOPSIS − A*, nos "
        f"mesmos episódios) e o intervalo de confiança a 95% por reamostragem dos {count(astar.results.location.nunique())} "
        f"locais ({count(inputs.n_boot)} reamostragens). A negrito, as diferenças cujo intervalo exclui o zero. Nas linhas "
        "com «pp», as médias são percentagens dos episódios e a diferença vem em pontos percentuais.",
        "",
        "**Atenção: um planeador que anda menos colide menos.** As diferenças nas colisões leem-se ao lado das da distância "
        "percorrida e do tempo simulado, que estão nas linhas logo a seguir.",
        "",
        TIME_WARNING,
        "",
    ]
    headers = ["Medida", "A*", "TOPSIS", "Diferença (TOPSIS − A*)", "IC 95% por local"]
    apart = (astar.record.get("sinais_futuros") or {}).get("analise_isolada")
    for source, rows in differences.groupby("source", sort=False):
        lines += [f"**Previsão: {source_label(source, astar.record)}** ({rows.episodes.iloc[0]} episódios)", ""]
        if source == apart:  # evaluate_closed_loop.py mede-a à parte: o .json diz que não entra na comparação principal
            lines += ["Fora da comparação principal: mede à parte o efeito de dar ao planeador também os sinais futuros, com as "
                      "mesmas trajetórias do futuro real.", ""]
        lines += [*difference_table(rows, headers), ""]
    return lines


# ----------------------------------------------------------------------------- 3. modelo de previsão em ciclo fechado
def models_section(inputs: Inputs, runs: dict) -> list[str]:
    lines = [
        "## 3. Modelo de previsão em ciclo fechado: floresta aleatória contra gradient boosting",
        "",
        "O mesmo planeador (A*) conduz os mesmos episódios com as previsões de dois modelos. O que se compara é o efeito do "
        "modelo na condução, não o erro da previsão em metros.",
        "",
    ]
    missing = inputs.missing("astar_rf.csv", "astar_rf.json", "astar_histgb.csv", "astar_histgb.json")
    if missing:
        asked = [name for name in ("astar_rf", "astar_histgb") if any(m.startswith(name) for m in missing)]
        commands = [evaluation_command(name, None, inputs.shown) for name in asked]
        return lines + not_run(inputs, missing, commands) + ([PARAMETERS_NOTE, ""] if "astar_histgb" in asked else [])
    first, second = runs["astar_rf"], runs["astar_histgb"]
    pair = "`astar_rf` e `astar_histgb`"
    refusing(pair, check_model_runs, first.record, second.record)
    differences = refusing(pair, model_differences, first.results, second.results, inputs.n_boot)
    checked = unchanged_sources(first.results, second.results)

    names = [model_label(first.record), model_label(second.record)]
    lines += [
        f"As duas execuções são do A* e só diferem no modelo de previsão: {names[0]} em `{first.name}` e {names[1]} em "
        f"`{second.name}`. As outras opções gravadas nos `.json` coincidem e os episódios são os mesmos; o script recusa-se a "
        "escrever este documento se não for assim.",
        "",
        "Hiperparâmetros de cada modelo, os que a execução recebeu em `--model-params` e gravou no `.json`. "
        f"{capitalised(names[0])}: {shown_parameters(first.record)}. {capitalised(names[1])}: {shown_parameters(second.record)}.",
        "",
        mode_note(first.record),
        "",
        *commits_note(first, second),
        f"Nos dois ficheiros de resultados a fonte aprendida chama-se «{LearnedPrediction.name}», porque esse nome está fixo no "
        "código (`LearnedPrediction.name`). Aqui cada modelo leva o nome que está no `.json` da sua execução (`modelo`).",
        "",
        f"Média de cada medida com cada modelo, nos {differences.episodes.iloc[0]} episódios, diferença emparelhada (2.ª coluna "
        f"− 1.ª) e intervalo de confiança a 95% por reamostragem dos {count(first.results.location.nunique())} locais "
        f"({count(inputs.n_boot)} reamostragens). A negrito, as diferenças cujo intervalo exclui o zero. Nas linhas com «pp», "
        "as médias são percentagens dos episódios.",
        "",
        TIME_WARNING,
        "",
        *difference_table(differences, ["Medida", capitalised(names[0]), capitalised(names[1]), "Diferença (2.ª − 1.ª)", "IC 95% por local"]),
        "",
        "**Verificação: as fontes que não dependem do modelo.** As outras fontes de previsão não usam o modelo, por isso, com "
        "o mesmo planeador e as mesmas opções, têm de dar o mesmo resultado nas duas execuções. Comparam-se todas as colunas "
        f"dos resultados por episódio, menos os tempos medidos ({listed([f'`{column}`' for column in TIMES])}), que mudam de "
        "uma execução para a outra.",
        "",
        *table(["Fonte de previsão", "Episódios", "Episódios com resultados diferentes", "Colunas que diferem"], [
            [row.source, count(row.episodes), count(row.different), f"`{row.columns}`" if row.columns else "—"] for row in checked.itertuples()
        ]),
        "",
    ]
    if checked.different.sum() == 0:
        lines += [f"A verificação passou: as {len(checked)} fontes que não usam o modelo têm resultados iguais nas duas execuções, "
                  "em todos os episódios.", ""]
    else:
        lines += ["**ATENÇÃO: a verificação falhou.** Há episódios destas fontes com resultados diferentes de uma execução para a "
                  "outra, o que o modelo não explica: mudou mais alguma coisa (o código, os dados ou uma opção que o `.json` não "
                  "guarda). A diferença entre modelos da tabela acima não é de confiança enquanto isto não estiver esclarecido.", ""]
    return lines


# ----------------------------------------------------------------------------- 4. sensibilidade aos pesos
def profiles_table(record: dict) -> list[str]:
    """
    O que cada perfil é, a partir do .json de compare_planner_weights.py ("perfis"): os pesos do
    custo do A*, ou os pesos dos critérios, a normalização e a medida de progresso do planeador
    TOPSIS. Vazio se o .json não os tiver.
    """
    profiles = {name: settings for name, settings in (record.get("perfis") or {}).items() if isinstance(settings, dict) and settings}
    if not profiles:
        return []
    first = next(iter(profiles.values()))
    if isinstance(first.get("pesos"), dict):  # planeador TOPSIS
        criteria = list(first["pesos"])
        option = lambda settings, key: f"`{(settings.get('topsis') or {}).get(key)}`"  # noqa: E731
        headers = ["Perfil", *(capitalised(CRITERION_LABELS.get(criterion, criterion)) for criterion in criteria),
                   "Normalização", "Medida de progresso"]
        rows = [[name, *(number((settings.get("pesos") or {}).get(criterion), 3) for criterion in criteria),
                 option(settings, "normalisation"), option(settings, "progress")] for name, settings in profiles.items()]
    else:
        weights = list(first)
        headers = ["Perfil", *(f"`{weight}`" for weight in weights)]
        rows = [[name, *(plain(settings.get(weight)) for weight in weights)] for name, settings in profiles.items()]
    return table(headers, rows)


def weights_section(inputs: Inputs) -> list[str]:
    lines = [
        "## 4. Sensibilidade aos pesos",
        "",
        "A mesma avaliação em ciclo fechado repetida com vários perfis (`scripts/compare_planner_weights.py`), nas cenas de "
        "desenvolvimento (o script recusa os ficheiros do teste final). Cada perfil muda os pesos do planeador (no planeador "
        "TOPSIS há também perfis que mudam a normalização ou a medida de progresso) só nessa corrida: a configuração por "
        "omissão do planeador não muda. O que cada perfil muda está descrito no próprio script; quando a execução gravou o "
        "`.json`, a primeira tabela diz o que cada perfil é. Os resultados são médias por episódio; o progresso é a mediana "
        "da distância percorrida face ao condutor real e o tempo por ciclo é a mediana.",
        "",
    ]
    for name, (planner, title, _) in WEIGHT_RUNS.items():
        lines += [f"### Pesos do {title} (`{name}.csv`)", ""]
        if inputs.missing(f"{name}.csv"):
            lines += not_run(inputs, [f"{name}.csv"], [weights_command(name, None, inputs.shown)])
            continue
        record = inputs.record(f"{name}.json") if not inputs.missing(f"{name}.json") else None
        results = inputs.results(f"{name}.csv")
        refusing(f"`{name}.csv`", check_weight_results, results, planner)
        if record is not None:
            refusing(f"`{name}.json`", check_weight_record, record, results, planner)
        summary = summarise(results)
        sources = list(dict.fromkeys(results.source))
        # Com o .json da execução, a fonte aprendida leva o nome do modelo, como nas outras secções.
        labels = {source: source_label(source, record) if record else source for source in sources}
        described = profiles_table(record) if record else []
        if described:
            what = "Os pesos dos critérios, a normalização e a medida de progresso" if planner == "topsis" else "Os pesos do custo"
            lines += [f"{what} de cada perfil, gravados em `{name}.json`:", "", *described, "", "Os resultados de cada perfil:", ""]
        headers = ["Perfil", "Episódios", "Colisões por culpa do planeador", "Embates de um seguidor", "Passos de travagem forte",
                   "Aceleração média (m/s²)", "Jerk médio (m/s³)", "Progresso face ao real", "Planos sem solução", "Estados expandidos",
                   "Tempo por ciclo (ms)"]
        for source in sources:
            if len(sources) > 1:
                lines += [f"**Previsão: {labels[source]}**", ""]
            rows = summary.xs(source, level="source")
            lines += [*table(headers, [
                [str(profile), count(row.episodios), percent(row.colisoes_pct), percent(row.embates_seguidor_pct), number(row.travagens_fortes),
                 number(row.aceleracao_media), number(row.jerk_medio), number(row.progresso_vs_real), number(row.planos_sem_solucao),
                 count(round(row.estados_expandidos)), count(round(row.ms_por_ciclo))]
                for profile, row in rows.iterrows()
            ]), ""]
        episodes = results.groupby(["scenario_id", "start_step"]).ngroups
        lines += [
            f"- Fonte de previsão: {listed(list(labels.values()))}. Os mesmos {count(episodes)} episódios em todos os perfis: as "
            "diferenças entre linhas vêm só do perfil.",
            "- O ficheiro não traz o local de cada cena, por isso não há intervalos de confiança por local.",
        ]
        if record is None and LearnedPrediction.name in sources:
            lines += [f"- Sem `{name}.json`, não se sabe que modelo de previsão conduziu: «{LearnedPrediction.name}» é o nome fixo "
                      "da fonte aprendida nos resultados."]
        if planner == "topsis":
            lines += ["- No planeador TOPSIS, «estados expandidos» é o número de perfis de velocidade gerados por plano."]
        lines += [""]
    return lines


# ----------------------------------------------------------------------------- 5. configuração
def planner_details(record: dict) -> str:
    """
    As opções do planeador usado: a estratégia de pesquisa do A*, ou as opções e os pesos do TOPSIS.
    Numa execução de compare_planner_weights.py os pesos mudam de perfil para perfil e estão na secção 4.
    """
    used = record.get("planeador_usado") or {}
    profiles = f"{len(record['perfis'])} perfis de pesos (secção 4)" if record.get("perfis") else ""
    if used.get("tipo") != "topsis":
        return f"pesquisa `{(record.get('planeador') or {}).get('search')}`" + (f"; {profiles}" if profiles else "")
    if "topsis" not in used:
        return profiles or "não gravadas"
    settings = used.get("topsis") or {}
    weights = ", ".join(f"{CRITERION_LABELS.get(name, name)} {number(weight, 3)}" for name, weight in (used.get("pesos") or {}).items())
    return (f"normalização `{settings.get('normalisation')}`, progresso `{settings.get('progress')}`; pesos {weights} "
            f"({used.get('origem_dos_pesos')}; razão de consistência {number(used.get('razao_de_consistencia'), 3)})")


def configuration_section(inputs: Inputs, runs: dict) -> list[str]:
    lines = [
        "## 5. Configuração de cada execução",
        "",
        "Lida do `.json` que cada execução grava ao lado dos resultados; as contagens de cenas, locais e episódios vêm dos "
        "próprios resultados.",
        "",
    ]
    # As execuções de compare_planner_weights.py entram na tabela quando têm o .json ao lado dos resultados.
    every = {**runs, **{name: inputs.run(name) for name in WEIGHT_RUNS}}
    present = [run for run in every.values() if run is not None]
    if present:
        def seconds(record, part, key):
            value = (record.get(part) or {}).get(key)
            return "não gravado" if value is None else plain(value) + " s"

        rows = {
            "Planeador": lambda run: PLANNER_LABELS.get((run.record.get("planeador_usado") or {}).get("tipo"), "não gravado"),
            "Opções do planeador": lambda run: planner_details(run.record),
            "Modelo de previsão": lambda run: model_label(run.record),
            "Hiperparâmetros do modelo": lambda run: shown_parameters(run.record),
            "Modo": lambda run: str(run.record.get("modo", "não gravado")),
            "Partes da validação cruzada": lambda run: str(run.record.get("partes", "não gravado")),
            "Ficheiro de cenas": lambda run: f"`{file_name(run.record.get('cenas'))}`",
            "Ficheiro de amostras de treino": lambda run: f"`{file_name(run.record.get('amostras'))}`",
            "Cenas com episódios": lambda run: count(run.results.scenario_id.nunique()),
            "Locais dessas cenas": lambda run: count(run.results.location.nunique()) if "location" in run.results.columns else "—",
            "Episódios por fonte": lambda run: count(run.results.groupby(["scenario_id", "start_step"]).ngroups),
            "Colisões com o futuro real e os sinais": lambda run: "—" if oracle_rate(run.results, run.record) is None
            else percent(100 * oracle_rate(run.results, run.record)),
            "Duração do episódio": lambda run: seconds(run.record, "simulacao", "duration"),
            "Intervalo entre planos": lambda run: seconds(run.record, "simulacao", "replan_interval"),
            "Horizonte do plano": lambda run: seconds(run.record, "planeador", "horizon"),
            "Commit": lambda run: short_commit(run.record),
        }
        lines += [*table(["", *(f"`{run.name}`" for run in present)], [[title, *(cell(run) for run in present)] for title, cell in rows.items()]), ""]
    absent = [f"`{name}`" for name, run in every.items() if run is None]
    if absent:
        lines += [f"Fora da tabela, por faltar o `.csv` ou o `.json` que fica ao lado dele: {listed(absent)}.", ""]
    if not inputs.missing(STRATEGIES_FILE):
        lines += [f"`{Path(STRATEGIES_FILE).stem}` não tem configuração gravada: `compare_search_strategies.py` não grava `.json`, "
                  "por isso o número de problemas, o horizonte e o limite de estados expandidos são os da linha de comandos "
                  "com que foi corrido.", ""]
    lines += [
        "### Comandos para reproduzir",
        "",
        "```bash",
        *(evaluation_command(name, run.record if run else None, inputs.shown) for name, run in runs.items()),
        *(weights_command(name, every[name].record if every[name] else None, inputs.shown) for name in WEIGHT_RUNS),
        strategies_command(inputs.shown),
        "python scripts/make_comparisons_doc.py" + ("" if inputs.shown == DEFAULT_DIR else f" --dir {inputs.shown}")
        + ("" if inputs.n_boot == DEFAULT_BOOTSTRAP else f" --bootstrap {inputs.n_boot}")
        + ("" if inputs.max_oracle_rate == DEFAULT_MAX_ORACLE_RATE else f" --max-oracle-rate {exact(inputs.max_oracle_rate)}"),
        "```",
        "",
        "- Os comandos de `evaluate_closed_loop.py` e de `compare_planner_weights.py` são reconstruídos de cada `.json`: levam "
        "sempre as partes (`--splits`) e, das outras opções, as que têm gravado um valor diferente do valor por omissão atual "
        f"(para o modelo e para os ficheiros de cenas e de amostras: `{DEFAULT_MODEL}`, "
        f"{listed([f'`{name}`' for name in DEFAULT_FILES.values()])}). Para uma execução sem `.json`, é o comando com que ela se pede."
        + ("" if runs["astar_histgb"] is not None else f" {PARAMETERS_NOTE}"),
        "- `--max-scenes`, `--workers`, `--bootstrap` e `--max-oracle-rate` não ficam gravados no `.json`. O número de cenas com "
        "episódios está na tabela acima.",
        "- O `.json` não regista se as verificações automáticas de `evaluate_closed_loop.py` passaram, e os ficheiros de uma "
        "execução que as falhou ficam gravados na mesma. Este script repete a do futuro real: recusa uma execução do A* que, "
        f"conhecendo o futuro real e os sinais, colida em mais de {percent(100 * inputs.max_oracle_rate)} dos episódios "
        "(`--max-oracle-rate`; no planeador TOPSIS essa taxa é um resultado, não uma verificação). A do condutor real (0 "
        "colisões) não está nos resultados: só se confirma no registo de cada execução.",
        "- Para obter os mesmos números é preciso o código do commit indicado e os mesmos ficheiros de cenas e de amostras. "
        "Quando não são os ficheiros por omissão, aparecem nos comandos só pelo nome: o caminho gravado é o do computador onde "
        "a execução correu.",
        "- O commit é lido no fim da execução, quando os resultados são gravados. Se o repositório mudou enquanto ela corria, ou "
        "tinha alterações por commitar, o código que correu não é exatamente o desse commit: o `.json` não o distingue.",
        "",
    ]
    return lines


# ----------------------------------------------------------------------------- o documento
def build_document(folder: Path, n_boot: int = DEFAULT_BOOTSTRAP, shown: Optional[str] = None,
                   max_oracle_rate: float = DEFAULT_MAX_ORACLE_RATE) -> str:
    """
    O texto de docs/comparacoes.md para os resultados que estiverem em `folder`. `shown` é como a
    pasta aparece no texto (por omissão, relativa à raiz do repositório).

    Levanta ValueError, sem escrever nada, se dois resultados que se comparam não forem
    comparáveis ou se um ficheiro não tiver o formato esperado.
    """
    folder = Path(folder)
    inputs = Inputs(folder, shown or shown_path(folder), n_boot, max_oracle_rate)
    runs = {name: inputs.run(name) for name in EVALUATION_RUNS}
    for name, run in runs.items():
        if run is not None:
            check_run(name, run.results, run.record, max_oracle_rate)
    lines = [
        f"> Documento gerado por `scripts/make_comparisons_doc.py` a partir dos resultados em `{inputs.shown}/`. "
        "Não editar à mão: para o atualizar, corre-se o script outra vez.",
        "",
        "# Comparações: algoritmos de pesquisa, planeadores e modelos de previsão",
        "",
        "As comparações que sustentam as escolhas do projeto, cada uma feita nos mesmos problemas ou nos mesmos episódios para "
        "todas as alternativas. O planeador e a forma de o avaliar estão descritos em `docs/planeador_ciclo_fechado.md`.",
        "",
        "1. Algoritmos de pesquisa, ordenados por um juiz TOPSIS.",
        "2. Planeadores em ciclo fechado: A* contra TOPSIS.",
        "3. Modelo de previsão em ciclo fechado: floresta aleatória contra gradient boosting.",
        "4. Sensibilidade aos pesos do A* e do planeador TOPSIS.",
        "5. Configuração de cada execução e comandos para a reproduzir.",
        "",
        *strategies_section(inputs),
        *planners_section(inputs, runs),
        *models_section(inputs, runs),
        *weights_section(inputs),
        *configuration_section(inputs, runs),
    ]
    return "\n".join(lines).rstrip("\n") + "\n"


def main():
    # Texto com acentos: UTF-8 também quando a saída vai para um ficheiro ou outro programa (o Windows usaria cp1252).
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default=None, help=f"pasta com os resultados (por omissão {DEFAULT_DIR})")
    parser.add_argument("--out", default=str(ROOT / "docs" / "comparacoes.md"), help="documento a escrever (por omissão docs/comparacoes.md)")
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP,
                        help=f"reamostragens dos locais para os intervalos de confiança (por omissão {DEFAULT_BOOTSTRAP})")
    parser.add_argument("--max-oracle-rate", type=float, default=DEFAULT_MAX_ORACLE_RATE,
                        help="verificação: fração máxima de episódios com colisão numa execução do A* que conhece o futuro real e os "
                        f"sinais, a de evaluate_closed_loop.py (por omissão {DEFAULT_MAX_ORACLE_RATE})")
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap tem de ser pelo menos 1")
    # Um --dir mal escrito não pode trocar o documento por um que diz que nada foi corrido. Já a pasta por omissão pode
    # ainda não existir (nenhuma comparação corrida): é o caso de faltarem todos os ficheiros.
    if args.dir is not None and not Path(args.dir).is_dir():
        parser.error(f"--dir {args.dir}: a pasta não existe. Documento não escrito")
    folder = Path(args.dir) if args.dir is not None else ROOT / DEFAULT_DIR
    try:
        text = build_document(folder, args.bootstrap, max_oracle_rate=args.max_oracle_rate)
    except ValueError as exc:
        parser.error(f"comparação recusada, documento não escrito. {exc}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    waiting = text.count("Esta comparação ainda não foi corrida")
    print(f"Documento escrito em {args.out}" + (f" (comparações ainda por correr: {waiting})" if waiting else ""))


if __name__ == "__main__":
    main()
