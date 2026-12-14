#!/usr/bin/env python3
"""Pipeline completo Predict-to-Plan, de ponta a ponta.

1. pré-processa os TFRecords (inclui semáforos, peões e passadeiras);
2. extrai as cenas de planeamento;
3. treina os modelos e conduz em ciclo fechado com o A*, com previsão ML vs velocidade
   constante (CV) vs sem previsão;
4. imprime colisões, travagens fortes e jerk;
5. com --serve, arranca o servidor do sandbox para a UI (web/, npm start).

Uso:
    WAYMO_DATA_DIR=/caminho/para/tfrecords python scripts/run_e2e.py
    python scripts/run_e2e.py --skip-preprocess --skip-eval --serve
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
RESULTS = ROOT / "data" / "processed" / "closed_loop_results.csv"


def run(*args: str) -> None:
    print("\n$ " + " ".join(args), flush=True)
    subprocess.run([PY, *args], cwd=ROOT, check=True)


def summarise() -> None:
    df = pd.read_csv(RESULTS)
    names = {"nenhuma": "Sem previsão", "velocidade constante": "CV (velocidade constante)",
             "floresta aleatória": "ML (modelo treinado)", "futuro real": "Oráculo (futuro real)"}
    df = df[df["source"].isin(names)]
    g = df.groupby("source")
    table = pd.DataFrame({
        "episódios": g.size(),
        "colisões (%)": g["at_fault_collision"].mean() * 100,
        "vermelhos (%)": g["red_light_crossed"].mean() * 100,
        "travagens fortes": g["hard_brake_steps"].mean(),
        "jerk (m/s³)": g["mean_abs_jerk"].mean(),
    }).rename(index=names).round(2)
    print("\n=== ML vs CV em ciclo fechado (média por episódio) ===")
    print(table.to_string())
    ml, cv = table.loc["ML (modelo treinado)"], table.loc["CV (velocidade constante)"]
    print(f"\nML vs CV: travagens fortes {ml['travagens fortes'] - cv['travagens fortes']:+.2f}, "
          f"jerk {ml['jerk (m/s³)'] - cv['jerk (m/s³)']:+.2f} m/s³, "
          f"colisões {ml['colisões (%)'] - cv['colisões (%)']:+.2f} pp")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--skip-preprocess", action="store_true", help="reutiliza data/processed/*.csv e *.pkl")
    p.add_argument("--skip-eval", action="store_true", help="só mostra o último resultado")
    p.add_argument("--max-scenarios", type=int, default=300)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--serve", action="store_true", help="arranca o servidor para a UI no fim")
    args = p.parse_args()

    if not args.skip_preprocess:
        if not os.environ.get("WAYMO_DATA_DIR"):
            sys.exit("Define WAYMO_DATA_DIR com a pasta dos TFRecords (ou usa --skip-preprocess).")
        run("scripts/preprocess_at_scale.py")
        run("scripts/extract_planning_scenes.py", "--files", "training*",
            "--max-scenarios", str(args.max_scenarios))
    if not args.skip_eval:
        run("scripts/evaluate_closed_loop.py", "--workers", str(args.workers))
    summarise()

    if args.serve:
        print("\nServidor em http://127.0.0.1:8770. Noutro terminal: cd web && npm start (http://localhost:4200)")
        run("scripts/serve_sandbox.py")


if __name__ == "__main__":
    main()
