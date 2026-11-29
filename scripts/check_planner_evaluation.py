"""
Verifica o teste antigo do planeador (o de scripts/run_predict_to_plan.py) com um caso de
resposta conhecida: o condutor real de cada cena, que não bateu em ninguém.

Põe-se o condutor real, com a velocidade que realmente fez, no cenário tal como o teste
antigo o constrói (caminho em linha reta, "futuro real" interpolado entre as posições a
1 s e a 3 s, só veículos em movimento, dimensões fixas) e contam-se as colisões que esse
teste lhe atribui. Qualquer valor acima de zero é erro do teste, não do condutor.

Depois faz-se o mesmo com o cenário completo (caminho real, posições reais a cada passo,
dimensões reais, todos os objetos), que é o que scripts/evaluate_closed_loop.py usa.

Mede também a dimensão de cada causa: quanto a reta se afasta do caminho real, quanto o
"futuro real" interpolado se afasta do verdadeiro e que parte dos objetos fica de fora.

Requer os ficheiros criados por scripts/extract_planning_scenes.py.

Uso:
    python scripts/check_planner_evaluation.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.planning.geometry import boxes_overlap  # noqa: E402
from src.planning.scene_log import load_scene_logs  # noqa: E402

scenes = {s.scenario_id: s for s in load_scene_logs(ROOT / "data" / "processed" / "planning_scenes.pkl")}
df = pd.read_csv(ROOT / "data" / "processed" / "planning_samples.csv")
df["scenario_id"] = df.scenario_id.astype(str)
# Os mesmos filtros e as mesmas dimensões fixas do teste antigo.
df = df[(df.agent_speed >= 1.0) & (df.distance_to_ego <= 50.0)]
EGO, OBS = np.array([4.88, 2.02]), np.array([4.7, 1.9])                     # dimensoes fixas do main
rows = []; interp_err = []; vis = {"visiveis": 0, "veiculos parados/lentos": 0, "peoes": 0, "ciclistas": 0}
for (sid, step), g in df.groupby(["scenario_id", "current_time_step"]):
    if not ((g.distance_to_ego < 25) & (g.rel_y.abs() < 4) & (g.rel_x > 1)).any(): continue   # criterio do main
    sc = scenes[sid]; e = sc.ego_index
    if step + 30 >= sc.num_steps or not sc.valid[e, step:step + 31].all(): continue
    real = sc.positions[e, step:step + 31]; h0 = sc.headings[e, step]
    s_real = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(real, axis=0).T))])
    line = real[0] + s_real[:, None] * np.array([np.cos(h0), np.sin(h0)])   # o condutor real posto na reta do teste
    lateral = float(np.hypot(*(real[-1] - line[-1])))
    turn = float(abs((sc.headings[e, step + 30] - h0 + np.pi) % (2 * np.pi) - np.pi))
    # obstaculos como o teste antigo os ve
    idx = {int(t): i for i, t in enumerate(sc.track_ids)}
    old_hit = old_circle = False
    for _, o in g.iterrows():
        p0 = np.array([o.agent_x, o.agent_y]); p1 = p0 + [o.future_dx_1s, o.future_dy_1s]; p3 = p0 + [o.future_dx_3s, o.future_dy_3s]
        k = np.arange(31)[:, None]
        gt = np.where(k <= 10, p0 + (p1 - p0) * k / 10, p1 + (p3 - p1) * (k - 10) / 20)
        a = idx[int(o.track_id)]
        ok = sc.valid[a, step:step + 31]
        interp_err.append(float(np.hypot(*(sc.positions[a, step:step + 31] - gt).T)[ok].max()))
        hit = boxes_overlap(line, h0, EGO, gt, o.agent_heading, OBS)
        if not hit[0]: old_hit |= bool(hit.any())
        d = np.hypot(*(line - gt).T)
        if d[0] >= 3.5: old_circle |= bool((d < 3.5).any())
    # o mesmo condutor real, no caminho real, contra tudo o que la estava, com dimensoes reais
    others = np.array([i for i in range(len(sc.track_ids)) if i != e])
    new_hit = False
    start = sc.valid[others, step] & boxes_overlap(real[0], sc.headings[e, step], sc.sizes[e], sc.positions[others, step], sc.headings[others, step], sc.sizes[others])
    for k in range(1, 31):
        v = sc.valid[others, step + k] & ~start
        new_hit |= bool((v & boxes_overlap(real[k], sc.headings[e, step + k], sc.sizes[e], sc.positions[others, step + k], sc.headings[others, step + k], sc.sizes[others])).any())
    # objetos a menos de 30 m que o teste antigo nao ve
    near = others[sc.valid[others, step] & (np.hypot(*(sc.positions[others, step] - real[0]).T) < 30)]
    seen = set(g.track_id.astype(int))
    for a in near:
        if int(sc.track_ids[a]) in seen: vis["visiveis"] += 1
        elif sc.object_types[a] == 2: vis["peoes"] += 1
        elif sc.object_types[a] == 3: vis["ciclistas"] += 1
        else: vis["veiculos parados/lentos"] += 1
    rows.append(dict(sid=sid, lateral=lateral, turn=np.degrees(turn), old_hit=old_hit, old_circle=old_circle, new_hit=new_hit))
R = pd.DataFrame(rows); E = np.array(interp_err)
print("situacoes:", len(R), "| cenas:", R.sid.nunique())
print("P1 desvio entre a reta e a posicao real do ego aos 3 s: mediana %.2f m; >1 m em %.1f%%; >1,75 m (meia faixa) em %.1f%%; >3,5 m em %.1f%%" % (R.lateral.median(), (R.lateral > 1).mean() * 100, (R.lateral > 1.75).mean() * 100, (R.lateral > 3.5).mean() * 100))
print("   viragem do ego em 3 s: >15 graus em %.1f%%; >45 graus em %.1f%%" % ((R.turn > 15).mean() * 100, (R.turn > 45).mean() * 100))
print("P2 erro maximo do 'futuro real' interpolado face as posicoes reais: mediana %.2f m; >0,5 m em %.1f%%; >1 m em %.1f%% dos obstaculos" % (np.median(E), (E > .5).mean() * 100, (E > 1).mean() * 100))
tot = sum(vis.values()); print("P4 objetos a menos de 30 m do ego:", {k: "%d (%.0f%%)" % (v, v / tot * 100) for k, v in vis.items()})
print("CONDUTOR REAL no teste antigo (reta + interpolacao + dimensoes fixas): colisao por caixas em %.1f%% das situacoes (%d); circulo de 3,5 m em %.1f%%" % (R.old_hit.mean() * 100, R.old_hit.sum(), R.old_circle.mean() * 100))
print("CONDUTOR REAL no teste novo (caminho real + posicoes reais + dimensoes reais + todos os objetos): %.1f%% (%d)" % (R.new_hit.mean() * 100, R.new_hit.sum()))
print("   das colisoes do teste antigo, com viragem >15 graus: %.0f%%" % ((R[R.old_hit].turn > 15).mean() * 100))
