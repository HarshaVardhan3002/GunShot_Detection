"""
Recruiter-friendly web demo for the gunshot localization system.

Starts a small Flask app on http://127.0.0.1:5000 with a single-page UI
where anyone can click on a map of the microphone array to "fire" a
simulated gunshot. The server then:

    1. Synthesises 8-channel audio with the correct per-mic delays.
    2. Runs the amplitude-based gunshot detector.
    3. Runs the cross-correlation TDoA localizer.
    4. Returns JSON with the predicted source, confidence, error,
       per-mic distances/delays, and end-to-end latency.

Everything runs locally; no hardware or external services required.

Run:

    python web_app.py
    # then open http://127.0.0.1:5000

Author: Sai Harshavardhan
"""
from __future__ import annotations

import argparse
import logging
import threading
import time
from collections import deque
from dataclasses import asdict
from typing import Any, Deque, Dict, List

from flask import Flask, jsonify, request, send_from_directory

from gunshot_detector import AmplitudeBasedDetector
from simulator import build_from_config
from tdoa_localizer import CrossCorrelationTDoALocalizer
from utils import calculate_distance_3d


APP_STATE_LOCK = threading.Lock()


def _build_app(config_path: str) -> Flask:
    """Construct the Flask app and wire up detector+localizer+simulator."""
    simulator, sys_cfg = build_from_config(config_path)
    sample_rate = sys_cfg.sample_rate

    detector = AmplitudeBasedDetector(
        sample_rate=sample_rate,
        channels=len(simulator.mic_positions),
        threshold_db=sys_cfg.detection_threshold_db,
    )
    localizer = CrossCorrelationTDoALocalizer(
        microphone_positions=simulator.mic_positions,
        sample_rate=sample_rate,
        sound_speed=sys_cfg.sound_speed,
    )

    # Small ring buffer of recent events so the UI can show a history.
    history: Deque[Dict[str, Any]] = deque(maxlen=25)

    app = Flask(__name__, static_folder="static", static_url_path="/static")
    app.logger.setLevel(logging.INFO)

    @app.route("/")
    def index():
        return send_from_directory("static", "index.html")

    @app.route("/api/config")
    def api_config():
        """Mic positions + system config, for the UI to draw the map."""
        return jsonify(
            {
                "microphones": [
                    {"id": m.id, "x": m.x, "y": m.y, "z": getattr(m, "z", 0.0)}
                    for m in simulator.mic_positions
                ],
                "system": {
                    "sample_rate": sys_cfg.sample_rate,
                    "sound_speed": sys_cfg.sound_speed,
                    "detection_threshold_db": sys_cfg.detection_threshold_db,
                    "min_confidence": sys_cfg.min_confidence,
                },
                "author": "Sai Harshavardhan",
            }
        )

    @app.route("/api/simulate", methods=["POST"])
    def api_simulate():
        body = request.get_json(silent=True) or {}
        try:
            x = float(body.get("x"))
            y = float(body.get("y"))
        except (TypeError, ValueError):
            return jsonify({"error": "x and y are required numbers"}), 400
        z = float(body.get("z", 0.0))
        snr_db = float(body.get("snr_db", 35.0))

        with APP_STATE_LOCK:
            shot = simulator.simulate((x, y, z), snr_db=snr_db)

            # Bypass the detector's real-time cooldown for on-demand demos.
            if hasattr(detector, "last_detection_time"):
                detector.last_detection_time = 0.0

            t0 = time.time()
            detected, confidence, meta = detector.detect_gunshot(shot.audio)
            t_detect_ms = (time.time() - t0) * 1000.0

            payload: Dict[str, Any] = {
                "source": {"x": x, "y": y, "z": z},
                "detected": bool(detected),
                "detector_confidence": float(confidence),
                "detector_latency_ms": round(t_detect_ms, 2),
                "simulated_snr_db": round(shot.snr_db, 2),
                "per_mic_distance_m": [
                    round(d, 3) for d in shot.per_mic_distance_m
                ],
                "per_mic_delay_ms": [
                    round(d * 1000.0, 3) for d in shot.per_mic_delay_seconds
                ],
                "detector_metadata": _jsonable(meta),
                "timestamp": time.time(),
            }

            if detected:
                t0 = time.time()
                tdoa_matrix = localizer.calculate_tdoa(shot.audio)
                location = localizer.triangulate_source(tdoa_matrix)
                t_loc_ms = (time.time() - t0) * 1000.0
                err = calculate_distance_3d((x, y, z),
                                            (location.x, location.y, location.z))

                payload.update(
                    {
                        "predicted": {
                            "x": float(location.x),
                            "y": float(location.y),
                            "z": float(location.z),
                        },
                        "localization_confidence": float(location.confidence),
                        "residual_error": float(location.residual_error),
                        "position_error_m": round(err, 3),
                        "localizer_latency_ms": round(t_loc_ms, 2),
                        "mics_used": location.microphones_used,
                        "end_to_end_ms": round(t_detect_ms + t_loc_ms, 2),
                    }
                )
            else:
                payload["reason"] = meta.get("reason", "below_threshold")

            history.appendleft(payload)

        return jsonify(payload)

    @app.route("/api/history")
    def api_history():
        with APP_STATE_LOCK:
            return jsonify(list(history))

    @app.route("/api/health")
    def api_health():
        return jsonify({"status": "ok"})

    return app


def _jsonable(value: Any) -> Any:
    """Recursively convert numpy / exotic types to JSON-friendly Python."""
    try:
        import numpy as np  # local import so the module is cheap to import
    except Exception:  # pragma: no cover
        np = None  # type: ignore[assignment]

    if np is not None:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch the recruiter demo UI.")
    parser.add_argument(
        "--mic_config",
        default="config/mic_positions.json",
        help="Path to the microphone configuration JSON.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    app = _build_app(args.mic_config)
    url = f"http://{args.host}:{args.port}"
    print("-" * 60)
    print(f"  Gunshot Localization Demo  (by Sai Harshavardhan)")
    print(f"  open {url} in your browser")
    print("-" * 60)
    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
