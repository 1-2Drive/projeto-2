"""
Figura da análise exploratória dos dados para a secção 3.1 do artigo (dados.pdf).

Dois painéis:
  esquerda  uma cena real vista de cima, no referencial do veículo autónomo (virado para cima):
            limites da estrada, faixas, linhas de paragem com o estado do semáforo, peões e
            veículos; para os veículos em movimento, 1 s de passado (linha cheia) e os 3 s
            seguintes (tracejado), o que o modelo tem de prever;
  direita   matriz de correlação (Pearson) entre as principais variáveis de entrada e o
            deslocamento a 3 s no referencial de cada veículo.

Na matriz, as variáveis com um valor-limite quando não se aplicam (sem veículo à frente ou
sem semáforo: distância 100 m) entram como valor em falta, para o limite não criar
correlações artificiais; cada par usa as amostras em que as duas variáveis existem.

A cena vem do ficheiro de cenas de scripts/extract_planning_scenes.py, extraído do mesmo
ficheiro do WOMD que a tabela de amostras (o primeiro ficheiro de treino, versão de 9,1 s):
    python scripts/extract_planning_scenes.py --files "training.tfrecord-00000*" --max-scenarios 80
Imprime também os números citados no texto.

Uso:
    python scripts/make_data_figure.py
    python scripts/make_data_figure.py --scenes data/processed/planning_scenes.pkl --scene-id c9fb513861664c22 --step 30
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.planning.scene_log import load_scene_logs  # noqa: E402

INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#dddcd5"
BLUE, ORANGE, RED, GREEN = "#2a78d6", "#eb6834", "#c8352a", "#1baf7a"
NONE_DISTANCE = 100.0  # valor-limite usado na extração quando não há veículo à frente ou semáforo
VEHICLE, PEDESTRIAN, CYCLIST = 1, 2, 3

# coluna -> nome curto na figura; os dois últimos são os alvos
VARIABLES = {
    "agent_speed": "velocidade",
    "agent_accel_est": "aceleração",
    "yaw_rate_1s": "taxa de viragem",
    "lead_gap": "dist. ao da frente",
    "lead_speed": "vel. do da frente",
    "signal_dist": "dist. ao semáforo",
    "future_agent_dx_3s": "avanço a 3 s",
    "future_agent_dy_3s": "desvio a 3 s",
}
NUM_TARGETS = 2


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """As colunas da matriz, com os valores-limite trocados por valores em falta."""
    out = df[list(VARIABLES)].copy()
    out.loc[df.lead_gap >= NONE_DISTANCE, ["lead_gap", "lead_speed"]] = np.nan
    out.loc[df.signal_dist >= NONE_DISTANCE, "signal_dist"] = np.nan
    return out


def to_ego(points, origin, heading):
    """Pontos do mapa no referencial do veículo autónomo, virado para cima (eixo y)."""
    c, s = np.cos(heading), np.sin(heading)
    d = np.asarray(points, float) - origin
    forward = d @ np.array([c, s])
    left = d @ np.array([-s, c])
    return np.stack([-left, forward], axis=-1)


def box(center, heading, size, origin, ego_heading):
    length, width = size
    c, s = np.cos(heading), np.sin(heading)
    corners = np.array([[length, width], [length, -width], [-length, -width], [-length, width]]) / 2
    world = center + corners @ np.array([[c, s], [-s, c]])
    return to_ego(world, origin, ego_heading)


def draw_scene(ax, scene, step, radius=42.0, aspect=1.0):
    """`aspect` = altura / largura do painel: a vista cobre 2 x radius na horizontal."""
    ego = scene.ego_index
    origin, heading = scene.positions[ego, step], scene.headings[ego, step]
    near = lambda pts: np.any(np.abs(pts) < radius * 1.2)  # noqa: E731
    for edge in scene.road_edges:
        pts = to_ego(edge, origin, heading)
        if near(pts):
            ax.plot(*pts.T, color=MUTED, linewidth=0.7, zorder=1)
    for lane in scene.lanes:
        pts = to_ego(lane.polyline, origin, heading)
        if near(pts):
            ax.plot(*pts.T, color=GRID, linewidth=0.5, zorder=0)
    for line in scene.stop_lines:
        p = to_ego(line.position[None], origin, heading)[0]
        if np.all(np.abs(p) < radius):
            ax.plot(*p, marker="s", markersize=2.6, color=RED if line.must_stop[step] else GREEN, zorder=3)

    past, future = scene.steps(1.0), scene.steps(3.0)
    for i in range(len(scene.track_ids)):
        if not scene.valid[i, step]:
            continue
        p = to_ego(scene.positions[i, step][None], origin, heading)[0]
        if abs(p[0]) > radius or not -radius < p[1] < 2 * radius:
            continue
        if scene.object_types[i] == PEDESTRIAN:
            ax.plot(*p, marker="o", markersize=1.8, color=ORANGE, zorder=4)
            continue
        if scene.object_types[i] not in (VEHICLE, CYCLIST):
            continue
        is_ego = i == ego
        moving = np.hypot(*scene.velocities[i, step]) >= 0.5
        color = INK if is_ego else (BLUE if moving else "#9fb8d6")
        ax.add_patch(Polygon(box(scene.positions[i, step], scene.headings[i, step], scene.sizes[i], origin, heading),
                             closed=True, facecolor=color, edgecolor="none", zorder=5))
        if moving or is_ego:
            lo, hi = max(0, step - past), min(scene.num_steps - 1, step + future)
            seen = scene.valid[i, lo:step + 1]
            if seen.all():
                ax.plot(*to_ego(scene.positions[i, lo:step + 1], origin, heading).T, color=color, linewidth=0.8, zorder=4)
            ahead = scene.valid[i, step:hi + 1]
            if ahead.all():
                ax.plot(*to_ego(scene.positions[i, step:hi + 1], origin, heading).T, color=color, linewidth=0.8,
                        linestyle=(0, (2, 1.2)), zorder=4)
    span = 2 * radius * aspect
    bottom = -0.3 * span
    ax.set_xlim(-radius, radius)
    ax.set_ylim(bottom, bottom + span)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.plot([radius - 22, radius - 2], [bottom + 3] * 2, color=INK, linewidth=0.8)
    ax.text(radius - 12, bottom + 4.5, "20 m", ha="center", fontsize=6, color=INK)


def draw_correlation(ax, df):
    corr = clean(df).corr(method="pearson", min_periods=200)
    names = list(VARIABLES.values())
    n = len(names)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("d", ["#b4451f", "#ffffff", "#104281"])
    ax.imshow(corr.to_numpy(), cmap=cmap, vmin=-1, vmax=1)
    for i in range(n):
        for j in range(n):
            v = corr.iat[i, j]
            if i != j and abs(v) >= 0.3:
                ax.text(j, i, f"{v:.1f}".replace(".", ",").replace("-", "−"), ha="center", va="center",
                        fontsize=5.6, color="white" if abs(v) > 0.6 else INK)
    ax.set_xticks(range(n), names, rotation=50, ha="right", fontsize=6.3)
    ax.set_yticks(range(n), names, fontsize=6.3)
    ax.tick_params(length=0, colors=INK)
    k = n - NUM_TARGETS - 0.5
    ax.axhline(k, color=INK, linewidth=0.5)
    ax.axvline(k, color=INK, linewidth=0.5)
    for s in ax.spines.values():
        s.set_visible(False)
    return corr


def figure(df, scene, step, path):
    width, height = 4.75, 2.35
    fig = plt.figure(figsize=(width, height))
    # a cena ocupa a altura toda; a matriz deixa espaço em baixo para os nomes das colunas
    ax = fig.add_axes([0.005, 0.01, 0.45, 0.98])
    bx = fig.add_axes([0.655, 0.315, 0.34, 0.675])
    draw_scene(ax, scene, step, aspect=(0.98 * height) / (0.45 * width))
    corr = draw_correlation(bx, df)
    fig.savefig(path)
    plt.close(fig)
    return corr


MANEUVERS = ["STRAIGHT", "DECELERATING", "ACCELERATING", "TURN_LEFT", "TURN_RIGHT"]
MANEUVER_NAMES = ["em frente", "travar", "acelerar", "virar à esq.", "virar à dir."]
MANEUVER_COLORS = ["#9aa6b2", ORANGE, GREEN, BLUE, "#8a4fbf"]


def small_axes(ax, title):
    ax.set_title(title, fontsize=6.5, color=INK, pad=3)
    ax.tick_params(labelsize=5.5, colors=MUTED, length=2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def exploratory_figure(df, path):
    """Três vistas do conjunto: onde estão os veículos, para onde vão, que manobras fazem."""
    fig = plt.figure(figsize=(4.75, 1.85))
    ax = fig.add_axes([0.085, 0.17, 0.25, 0.71])
    bx = fig.add_axes([0.43, 0.17, 0.25, 0.71])
    cx = fig.add_axes([0.83, 0.17, 0.16, 0.71])

    # 1. onde estão, no referencial do veículo autónomo (à frente = para cima, esquerda = esquerda)
    blues = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#eef3fa", "#104281"])
    ax.hexbin(-df.rel_y, df.rel_x, gridsize=26, extent=(-50, 50, -50, 50), cmap=blues, mincnt=1,
              bins="log", linewidths=0)
    ax.add_patch(Polygon([[-1, -2.4], [1, -2.4], [1, 2.4], [-1, 2.4]], closed=True, facecolor=INK, zorder=3))
    ax.set_xlim(-50, 50)
    ax.set_ylim(-50, 50)
    ax.set_aspect("equal")
    ax.set_xticks([-40, 0, 40])
    ax.set_yticks([-40, 0, 40])
    ax.set_xlabel("lateral (m)", fontsize=5.5, color=MUTED, labelpad=1)
    ax.set_ylabel("à frente (m)", fontsize=5.5, color=MUTED, labelpad=1)
    small_axes(ax, "Onde estão os veículos")

    # 2. para onde vão em 3 s, no referencial de cada veículo
    order = np.argsort(df.maneuver_class.map({m: i for i, m in enumerate(MANEUVERS)}).to_numpy(), kind="stable")  # "em frente" por baixo
    sub = df.iloc[order]
    colors = sub.maneuver_class.map(dict(zip(MANEUVERS, MANEUVER_COLORS)))
    bx.scatter(-sub.future_agent_dy_3s, sub.future_agent_dx_3s, s=0.6, c=colors.to_numpy(), alpha=0.35,
               linewidths=0, rasterized=True)
    bx.add_patch(Polygon([[-1, -2.4], [1, -2.4], [1, 2.4], [-1, 2.4]], closed=True, facecolor=INK, zorder=3))
    bx.set_xlim(-30, 30)
    bx.set_ylim(-5, 55)
    bx.set_aspect("equal")
    bx.set_xticks([-20, 0, 20])
    bx.set_yticks([0, 20, 40])
    bx.set_xlabel("lateral (m)", fontsize=5.5, color=MUTED, labelpad=1)
    bx.set_ylabel("avanço (m)", fontsize=5.5, color=MUTED, labelpad=1)
    small_axes(bx, "Onde estão 3 s depois")

    # 3. que manobras fazem (serve também de legenda das cores)
    share = df.maneuver_class.value_counts(normalize=True).reindex(MANEUVERS).to_numpy() * 100
    bars = cx.barh(range(len(MANEUVERS)), share, color=MANEUVER_COLORS, height=0.65)
    for bar, value in zip(bars, share):
        cx.text(value + 2, bar.get_y() + bar.get_height() / 2, f"{value:.0f}%", va="center", fontsize=5.5, color=INK)
    cx.set_yticks(range(len(MANEUVERS)), MANEUVER_NAMES, fontsize=5.8)
    cx.invert_yaxis()
    cx.set_xlim(0, 80)
    cx.set_xticks([])
    small_axes(cx, "Manobra em 3 s")
    cx.spines["bottom"].set_visible(False)
    cx.tick_params(length=0)

    fig.savefig(path, dpi=400)
    plt.close(fig)


def facts(df, corr, scene, step):
    print(f"cenas: {df.scenario_id.nunique()} | veículos distintos (cena, id): "
          f"{df.groupby(['scenario_id', 'track_id']).ngroups} | amostras: {len(df)}")
    print(f"com veículo à frente: {(df.lead_gap < NONE_DISTANCE).mean() * 100:.0f}% | "
          f"com semáforo: {(df.signal_dist < NONE_DISTANCE).mean() * 100:.0f}% | "
          f"veículo autónomo parado: {(df.ego_speed < 0.5).mean() * 100:.0f}% | "
          f"manobra em frente: {(df.maneuver_class == 'STRAIGHT').mean() * 100:.0f}%")
    for a, b in [("agent_speed", "future_agent_dx_3s"), ("yaw_rate_1s", "future_agent_dy_3s"),
                 ("agent_accel_est", "future_agent_dx_3s"), ("lead_speed", "future_agent_dx_3s")]:
        print(f"  {VARIABLES[a]} ~ {VARIABLES[b]}: {corr.loc[a, b]:+.2f}")
    types = scene.object_types[scene.valid[:, step]]
    print(f"cena {scene.scenario_id}, t = {step * scene.dt:.1f} s: {int((types == VEHICLE).sum())} veículos, "
          f"{int((types == PEDESTRIAN).sum())} peões, {int((types == CYCLIST).sum())} ciclistas visíveis; "
          f"{len(scene.lanes)} faixas, {len(scene.stop_lines)} linhas de paragem")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", default=str(ROOT / "data" / "processed" / "predict_to_plan_samples.csv"))
    parser.add_argument("--scenes", default=str(ROOT / "data" / "processed" / "planning_scenes.pkl"))
    parser.add_argument("--scene-id", default="c9fb513861664c22")
    parser.add_argument("--step", type=int, default=30, help="instante desenhado, em passos de 0,1 s")
    parser.add_argument("--out", default=str(ROOT / "artigo_final" / "figuras"))
    args = parser.parse_args()
    df = pd.read_csv(args.csv, dtype={"scenario_id": "string"})
    scenes = {s.scenario_id: s for s in load_scene_logs(args.scenes)}
    if args.scene_id not in scenes:
        parser.error(f"a cena {args.scene_id} não está em {args.scenes}: extraia as cenas do primeiro "
                     "ficheiro de treino do WOMD (ver o início deste ficheiro)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    corr = figure(df, scenes[args.scene_id], args.step, out / "dados.pdf")
    exploratory_figure(df, out / "dados_exploratoria.pdf")
    facts(df, corr, scenes[args.scene_id], args.step)
    ahead = df.rel_x > 0
    same_lane = (df.rel_y.abs() < 2) & (df.rel_x.abs() < 50)
    print(f"veículos à frente do autónomo: {ahead.mean() * 100:.0f}% | na mesma faixa (|lateral| < 2 m): "
          f"{same_lane.mean() * 100:.0f}%")
    fwd = df.future_agent_dx_3s
    print(f"avanço a 3 s: mediana {fwd.median():.0f} m; |lateral| a 3 s > 3 m em "
          f"{(df.future_agent_dy_3s.abs() > 3).mean() * 100:.0f}% das amostras")
    print(f"figuras: {out / 'dados.pdf'}, {out / 'dados_exploratoria.pdf'}")


if __name__ == "__main__":
    main()
