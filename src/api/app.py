"""
api/app.py
----------
FastAPI application exposing runtime metrics and anomaly history.
Endpoints:
  GET /health        — liveness check
  GET /metrics       — rolling stats (error rate, avg latency, anomaly count)
  GET /anomalies     — recent anomaly log
  DELETE /anomalies  — clear history
"""

from __future__ import annotations

import threading
from collections import deque
from datetime import datetime
from typing import Deque, Dict, List, Optional

try:
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse
    import uvicorn
    _FASTAPI_AVAILABLE = True
except ImportError:
    _FASTAPI_AVAILABLE = False

from ..detection.detector import AnomalyResult


# ── Shared state (thread-safe with a lock) ─────────────────────────────────────

class MetricsStore:
    def __init__(self, maxlen: int = 200):
        self._lock = threading.Lock()
        self._anomalies: Deque[Dict] = deque(maxlen=maxlen)
        self._total_processed: int = 0
        self._total_anomalies: int = 0
        self._recent_latencies: Deque[float] = deque(maxlen=500)
        self._recent_errors: Deque[int] = deque(maxlen=500)
        self._started_at: datetime = datetime.utcnow()

    def record(self, result: AnomalyResult, latency_ms: float, is_error: bool) -> None:
        with self._lock:
            self._total_processed += 1
            if latency_ms > 0:
                self._recent_latencies.append(latency_ms)
            self._recent_errors.append(1 if is_error else 0)
            if result.is_anomaly:
                self._total_anomalies += 1
                self._anomalies.append({
                    "timestamp": result.timestamp.isoformat(),
                    "type": result.anomaly_type.name if result.anomaly_type else "UNKNOWN",
                    "score": round(result.score, 4),
                    "description": result.description,
                    "raw_line": result.raw_line[:200],
                })

    def get_metrics(self) -> Dict:
        with self._lock:
            lats = list(self._recent_latencies)
            errs = list(self._recent_errors)
            return {
                "uptime_seconds": (datetime.utcnow() - self._started_at).total_seconds(),
                "total_processed": self._total_processed,
                "total_anomalies": self._total_anomalies,
                "anomaly_rate": round(
                    self._total_anomalies / max(self._total_processed, 1), 4
                ),
                "recent_error_rate": round(sum(errs) / max(len(errs), 1), 4),
                "avg_latency_ms": round(sum(lats) / max(len(lats), 1), 2) if lats else None,
                "p95_latency_ms": self._percentile(lats, 95),
                "p99_latency_ms": self._percentile(lats, 99),
            }

    def get_anomalies(self) -> List[Dict]:
        with self._lock:
            return list(reversed(list(self._anomalies)))

    def clear_anomalies(self) -> None:
        with self._lock:
            self._anomalies.clear()

    @staticmethod
    def _percentile(data: list, pct: int) -> Optional[float]:
        if not data:
            return None
        sorted_data = sorted(data)
        idx = int(len(sorted_data) * pct / 100)
        return round(sorted_data[min(idx, len(sorted_data) - 1)], 2)


# ── Singleton store (shared across threads) ────────────────────────────────────
metrics_store = MetricsStore()


# ── FastAPI app ────────────────────────────────────────────────────────────────

def create_app() -> "FastAPI":  # type: ignore[name-defined]
    if not _FASTAPI_AVAILABLE:
        raise RuntimeError("FastAPI is not installed. Run: pip install fastapi uvicorn")

    app = FastAPI(
        title="Log Anomaly Detector",
        description="Real-time log anomaly detection API",
        version="1.0.0",
    )

    @app.get("/health")
    def health():
        return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}

    @app.get("/metrics")
    def metrics():
        return JSONResponse(content=metrics_store.get_metrics())

    @app.get("/anomalies")
    def anomalies(limit: int = 50):
        data = metrics_store.get_anomalies()[:limit]
        return JSONResponse(content={"count": len(data), "anomalies": data})

    @app.delete("/anomalies")
    def clear_anomalies():
        metrics_store.clear_anomalies()
        return {"status": "cleared"}

    return app


def run_api(host: str = "0.0.0.0", port: int = 8000) -> None:
    if not _FASTAPI_AVAILABLE:
        raise RuntimeError("FastAPI is not installed.")
    import uvicorn
    app = create_app()
    uvicorn.run(app, host=host, port=port, log_level="warning")
