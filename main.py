"""
main.py
-------
Entry point for the Log Anomaly Detector.

Usage:
  # Watch a live log file (tail mode)
  python main.py --file /var/log/app.log

  # Replay / analyse an existing log file (batch mode)
  python main.py --file data/sample.log --batch

  # Start with the REST API enabled
  python main.py --file data/sample.log --api

  # Override config file
  python main.py --file data/sample.log --config config/config.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
from pathlib import Path

import yaml

from src.ingestion.parser import LogParser, LogTailer
from src.detection.detector import AnomalyDetector
from src.alerting.notifier import AlertNotifier


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def setup_logging(config: dict) -> None:
    log_cfg = config.get("logging", {})
    logging.basicConfig(
        level=getattr(logging, log_cfg.get("level", "INFO").upper(), logging.INFO),
        format=log_cfg.get("format", "%(asctime)s [%(levelname)s] %(name)s: %(message)s"),
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def run_pipeline(file_path: str, config: dict, batch: bool = False) -> None:
    """Main processing loop: ingest → detect → alert."""
    parser   = LogParser()
    detector = AnomalyDetector(config)
    notifier = AlertNotifier(config)

    tailer = LogTailer(
        path=file_path,
        poll_interval=config.get("ingestion", {}).get("poll_interval_seconds", 0.5),
    )

    logger = logging.getLogger("pipeline")
    logger.info("Starting pipeline on '%s' (%s mode)", file_path, "batch" if batch else "live")

    line_source = tailer.read_all() if batch else tailer.tail()

    processed = anomalies = 0
    for raw_line in line_source:
        entry = parser.parse(raw_line)
        if entry is None:
            continue

        result = detector.evaluate(entry)
        processed += 1

        # Update API metrics store if API is running
        try:
            from src.api.app import metrics_store
            metrics_store.record(result, entry.latency_ms, entry.is_error)
        except ImportError:
            pass

        if result.is_anomaly:
            anomalies += 1
            notifier.notify(result)

    if batch:
        logger.info("Batch complete. Processed: %d | Anomalies: %d", processed, anomalies)


def start_api(config: dict) -> None:
    api_cfg = config.get("api", {})
    try:
        from src.api.app import run_api
        thread = threading.Thread(
            target=run_api,
            kwargs={"host": api_cfg.get("host", "0.0.0.0"), "port": api_cfg.get("port", 8000)},
            daemon=True,
        )
        thread.start()
        logging.getLogger("api").info(
            "API started at http://%s:%s", api_cfg.get("host", "0.0.0.0"), api_cfg.get("port", 8000)
        )
    except RuntimeError as exc:
        logging.warning("API not started: %s", exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Log Anomaly Detector")
    parser.add_argument("--file",   required=True, help="Path to the log file to monitor")
    parser.add_argument("--config", default="config/config.yaml", help="Path to config YAML")
    parser.add_argument("--batch",  action="store_true", help="Process file once and exit")
    parser.add_argument("--api",    action="store_true", help="Enable REST API")
    args = parser.parse_args()

    if not Path(args.file).exists():
        print(f"Error: log file '{args.file}' not found.", file=sys.stderr)
        sys.exit(1)
    if not Path(args.config).exists():
        print(f"Error: config file '{args.config}' not found.", file=sys.stderr)
        sys.exit(1)

    config = load_config(args.config)
    setup_logging(config)

    if args.api and config.get("api", {}).get("enabled", True):
        start_api(config)

    try:
        run_pipeline(args.file, config, batch=args.batch)
    except KeyboardInterrupt:
        logging.getLogger("main").info("Stopped by user.")


if __name__ == "__main__":
    main()
