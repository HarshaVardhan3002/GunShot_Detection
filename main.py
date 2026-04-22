"""
Main entry point for the gunshot localization system.

Supported modes:

  1. --simulate (default in environments without audio hardware)
     Generate one or more synthetic gunshots and run the full
     detect -> TDoA -> triangulate pipeline. Useful for sanity-checking
     installs and for CI. Works on any laptop.

  2. live mode
     Attach to an 8-channel audio interface via AudioCaptureEngine and
     process incoming buffers continuously. Requires real hardware.

Usage examples:

    # One-shot simulation at a given source location
    python main.py --simulate --source 7.5 2.3

    # Run a few randomised simulated shots
    python main.py --simulate --runs 5

    # Live capture (requires sounddevice + 8-channel interface)
    python main.py --live --mic_config config/mic_positions.json

Author: Sai Harshavardhan
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from utils import setup_logging, format_coordinates, calculate_distance_3d


def _parse_source(value: Optional[List[str]]) -> Optional[Tuple[float, float, float]]:
    if not value:
        return None
    if len(value) not in (2, 3):
        raise argparse.ArgumentTypeError(
            "--source expects 2 (x y) or 3 (x y z) numbers"
        )
    parts = [float(v) for v in value]
    if len(parts) == 2:
        parts.append(0.0)
    return tuple(parts)  # type: ignore[return-value]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI-assisted gunshot localization system",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mic_config",
        type=str,
        default="config/mic_positions.json",
        help="Path to microphone configuration file",
    )
    parser.add_argument(
        "--sampling_rate",
        type=int,
        default=None,
        help="Override the sampling rate from the config (Hz).",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    parser.add_argument("--log_file", type=str, help="Optional log file path")

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--simulate",
        action="store_true",
        help="Run the pipeline on synthetic audio (no hardware needed).",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Run live capture via sounddevice (requires 8-channel interface).",
    )

    parser.add_argument(
        "--source",
        nargs="+",
        help="Source position for simulation: 'X Y' or 'X Y Z' (metres).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="How many simulated shots to run when --simulate is used.",
    )
    parser.add_argument(
        "--snr-db",
        type=float,
        default=30.0,
        help="Target SNR for simulated shots (higher = easier detection).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print per-shot results as JSON lines (useful for scripting).",
    )

    return parser.parse_args()


def run_simulation(args: argparse.Namespace, logger) -> int:
    """Run N simulated gunshots through the real detector + localizer."""
    from simulator import build_from_config
    from gunshot_detector import AmplitudeBasedDetector
    from tdoa_localizer import CrossCorrelationTDoALocalizer

    simulator, sys_cfg = build_from_config(args.mic_config)
    sample_rate = args.sampling_rate or sys_cfg.sample_rate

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

    override_source = _parse_source(args.source)
    rng = np.random.default_rng()

    # Pick a bounding box from the mic array so random sources stay plausible.
    xs = [m.x for m in simulator.mic_positions]
    ys = [m.y for m in simulator.mic_positions]
    x_min, x_max = min(xs) - 2, max(xs) + 2
    y_min, y_max = min(ys) - 2, max(ys) + 2

    any_detection = False
    for run_ix in range(max(args.runs, 1)):
        if override_source is not None:
            source = override_source
        else:
            source = (
                float(rng.uniform(x_min, x_max)),
                float(rng.uniform(y_min, y_max)),
                0.0,
            )
        logger.info(
            "Simulating shot %d/%d at source=%s",
            run_ix + 1,
            args.runs,
            format_coordinates(*source),
        )

        shot = simulator.simulate(source, snr_db=args.snr_db)

        # In simulation we fire shots back-to-back; bypass the detector's
        # real-time cooldown so every simulated shot is evaluated.
        if hasattr(detector, "last_detection_time"):
            detector.last_detection_time = 0.0

        t0 = time.time()
        detected, confidence, meta = detector.detect_gunshot(shot.audio)
        t_detect = (time.time() - t0) * 1000.0

        result_record = {
            "run": run_ix + 1,
            "source": source,
            "detected": bool(detected),
            "detector_confidence": float(confidence),
            "detector_latency_ms": round(t_detect, 2),
            "simulated_snr_db": round(shot.snr_db, 2),
        }

        if detected:
            any_detection = True
            t0 = time.time()
            tdoa_matrix = localizer.calculate_tdoa(shot.audio)
            location = localizer.triangulate_source(tdoa_matrix)
            t_localize = (time.time() - t0) * 1000.0

            err_m = calculate_distance_3d(
                source, (location.x, location.y, location.z)
            )
            result_record.update(
                {
                    "predicted": (location.x, location.y, location.z),
                    "localization_confidence": float(location.confidence),
                    "residual_error": float(location.residual_error),
                    "position_error_m": round(err_m, 3),
                    "localizer_latency_ms": round(t_localize, 2),
                    "mics_used": location.microphones_used,
                }
            )
            logger.info(
                "  detected: conf=%.2f  predicted=%s  err=%.2f m  "
                "latency=%.1f+%.1f ms",
                confidence,
                format_coordinates(location.x, location.y, location.z),
                err_m,
                t_detect,
                t_localize,
            )
        else:
            logger.warning(
                "  NOT detected (confidence=%.2f, reason=%s)",
                confidence,
                meta.get("reason", "threshold_not_met"),
            )

        if args.json:
            print(json.dumps(result_record, default=str))

    return 0 if any_detection else 2


def run_live(args: argparse.Namespace, logger) -> int:
    """Run the full pipeline against a real audio interface."""
    try:
        from main_pipeline import GunshotLocalizationPipeline
    except Exception as e:  # pragma: no cover
        logger.error("Live pipeline unavailable: %s", e)
        return 1

    pipeline = GunshotLocalizationPipeline(config_path=args.mic_config)
    try:
        if not pipeline.setup():
            logger.error("Pipeline setup failed")
            return 1
        if not pipeline.start():
            logger.error("Pipeline failed to start")
            return 1
        logger.info("Live pipeline running. Ctrl-C to stop.")
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        logger.info("Shutdown requested by user")
    finally:
        try:
            pipeline.stop()
            pipeline.shutdown()
        except Exception:
            pass
    return 0


def main() -> int:
    args = parse_arguments()
    logger = setup_logging(args.log_level, args.log_file)
    logger.info("Starting gunshot localization system")

    config_path = Path(args.mic_config)
    if not config_path.exists():
        logger.error("Configuration file not found: %s", config_path)
        return 1

    # Default to simulate mode when neither flag is given — it is the only
    # mode that is guaranteed to work without hardware.
    if not args.live and not args.simulate:
        args.simulate = True
        logger.info(
            "No mode given; defaulting to --simulate "
            "(use --live for real audio capture)."
        )

    try:
        if args.simulate:
            return run_simulation(args, logger)
        return run_live(args, logger)
    except Exception as e:
        logger.exception("Unexpected error: %s", e)
        return 1
    finally:
        logger.info("Gunshot localization system stopped")


if __name__ == "__main__":
    sys.exit(main())
