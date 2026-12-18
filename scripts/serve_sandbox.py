#!/usr/bin/env python3
"""
Decision server of the closed-loop sandbox, with FastAPI and uvicorn.

Trains the models of the benchmark once (same split and tuning as scripts/run_predict_to_plan.py),
then answers on http://127.0.0.1:8770:
    GET  /health  -> {"ok": true, "model": ..., "samples": ...}
    POST /decide  -> the decision for one observation (see src/sandbox/live_decision.py)
    POST /pedestrians -> crossing probability of each pedestrian (src/sandbox/pedestrians.py)
    GET  /route/network, POST /route/trip, /route/{id}/step ... -> trip mode (src/routing)
    GET  /docs    -> the interactive API documentation of FastAPI

Usage (from the project root):
    .venv/bin/python scripts/serve_sandbox.py            # then, in web/: npm start
    .venv/bin/python scripts/serve_sandbox.py --port 8770
"""

import argparse
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import uvicorn
from fastapi import Body, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))  # the Waymo protos import themselves as `waymo_open_dataset`

from src.models.benchmark_models import for_single_requests, train_benchmark_models  # noqa: E402
from src.models.pedestrian_models import train_pedestrian_models  # noqa: E402
from src.models.stop_sign_model import train_stop_sign_model
from src.sandbox.live_decision import decide  # noqa: E402
from src.routing.api import add_routes  # noqa: E402
from src.routing.real_traffic import load_real_traffic  # noqa: E402
from src.sandbox.pedestrians import predict_pedestrians  # noqa: E402

SAMPLES_CSV = ROOT / "data" / "processed" / "predict_to_plan_samples.csv"
PEDESTRIANS_CSV = ROOT / "data" / "processed" / "pedestrian_samples.csv"
STOP_SIGNS_CSV = ROOT / "data" / "processed" / "stop_sign_samples.csv"
CYCLISTS_CSV = ROOT / "data" / "processed" / "cyclist_samples.csv"
log = logging.getLogger("uvicorn.error")


def create_app(models, info: Dict[str, Any], ped_models=None, cyclist_models=None, stop_model=None, traffic=None) -> FastAPI:
    app = FastAPI(title="Predict-to-Plan sandbox", description="Live decisions for the closed-loop sandbox.")
    # Local only (bound to 127.0.0.1): the Angular dev server is on another port.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )
    # One decision at a time, as with the previous single-threaded server: FastAPI runs `def`
    # endpoints in a thread pool, and the models are shared.
    lock = threading.Lock()

    def bad_request(request: Request, err: Exception) -> JSONResponse:
        log.warning("400 on %s %s: %s", request.method, request.url.path, err)
        return JSONResponse({"error": str(err)}, status_code=400)

    # A body that is not a JSON object answers 400, as an invalid observation does (not FastAPI's 422).
    app.add_exception_handler(RequestValidationError, bad_request)

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return info

    @app.post("/decide")
    def decide_route(request: Request, obs: Dict[str, Any] = Body(...)) -> JSONResponse:
        try:
            with lock:
                decision = decide(obs, models, ped_models, cyclist_models, stop_model)
        except (ValueError, KeyError, TypeError) as err:
            return bad_request(request, err)
        # The decision is already plain JSON types: skip FastAPI's jsonable_encoder.
        return JSONResponse(decision)

    @app.post("/pedestrians")
    def pedestrians_route(request: Request, obs: Dict[str, Any] = Body(...)) -> JSONResponse:
        """Crossing probability of every pedestrian sent (for the traffic around, not only the ego)."""
        try:
            with lock:
                out = predict_pedestrians(obs, ped_models)
        except (ValueError, KeyError, TypeError, IndexError) as err:
            return bad_request(request, err)
        return JSONResponse({str(t): {"p_cross": round(p["p_cross"], 3), "uses_crosswalk": p["uses_crosswalk"], "target": p["target"]} for t, p in out.items()})

    if traffic is not None:
        # The trips have their own lock: they share no state with the decision models, so a 1-2 s Waymo decision
        # never holds back a trip step.
        add_routes(app, traffic, threading.Lock(), bad_request)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--city-only", action="store_true", help="Skip loading the unrelated Trip traffic models.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"Training the benchmark models on {SAMPLES_CSV.relative_to(ROOT)}...")
    df = pd.read_csv(SAMPLES_CSV, dtype={"scenario_id": str})
    models = for_single_requests(train_benchmark_models(df))
    info = {"ok": True, "model": models.ml.name, "samples": int(len(df)), "params": models.best_params}
    ped_models = train_pedestrian_models(pd.read_csv(PEDESTRIANS_CSV, dtype={"scenario_id": str}))
    cyclist_models = train_pedestrian_models(pd.read_csv(CYCLISTS_CSV, dtype={"scenario_id": str})) if CYCLISTS_CSV.exists() else None
    info["pedestrian_threshold"] = round(ped_models.threshold, 2)
    stop_model = train_stop_sign_model(pd.read_csv(STOP_SIGNS_CSV, dtype={"scenario_id": str})) if STOP_SIGNS_CSV.exists() else None
    traffic = None if args.city_only else load_real_traffic()
    if traffic is not None:
        info["traffic_mae_kmh"] = round(traffic.metrics["mae_kmh"], 2)
    print(f"Models ready in {time.perf_counter() - t0:.0f} s.")

    print(f"Sandbox decision server on http://{args.host}:{args.port} (docs at /docs; Ctrl+C to stop)")
    # Quiet: no line per request; 400s are logged above and 500s with their traceback.
    uvicorn.run(create_app(models, info, ped_models, cyclist_models, stop_model, traffic), host=args.host, port=args.port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
