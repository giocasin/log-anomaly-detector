"""
detection/detector.py
---------------------
Anomaly detection engine combining:
  - Statistical methods: Z-score, IQR
  - ML method: Isolation Forest
  - Rule-based: error-rate spike, latency spike
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from enum import Enum, auto
from typing import Deque, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Result types ───────────────────────────────────────────────────────────────

class AnomalyType(Enum):
    LATENCY_SPIKE_ZSCORE    = auto()
    LATENCY_SPIKE_IQR       = auto()
    LATENCY_SPIKE_RULE      = auto()
    ERROR_RATE_SPIKE        = auto()
    ISOLATION_FOREST        = auto()


@dataclass
class AnomalyResult:
    is_anomaly: bool
    anomaly_type: Optional[AnomalyType]
    score: float            # 0.0 – 1.0  (higher = more anomalous)
    description: str
    timestamp: datetime
    raw_line: str

    def __str__(self) -> str:
        tag = f"[{self.anomaly_type.name}]" if self.anomaly_type else "[OK]"
        return f"{self.timestamp:%Y-%m-%d %H:%M:%S} {tag} score={self.score:.3f} | {self.description}"


# ── Statistical helpers ────────────────────────────────────────────────────────

def _zscore(value: float, window: np.ndarray) -> float:
    """Return Z-score of *value* relative to *window*."""
    std = window.std()
    if std == 0:
        return 0.0
    return abs((value - window.mean()) / std)


def _iqr_score(value: float, window: np.ndarray) -> float:
    """Return how many IQR widths *value* sits above the upper fence."""
    q1, q3 = np.percentile(window, [25, 75])
    iqr = q3 - q1
    if iqr == 0:
        return 0.0
    upper_fence = q3 + 1.5 * iqr
    return max(0.0, (value - upper_fence) / iqr)


# ── Main detector ──────────────────────────────────────────────────────────────

class AnomalyDetector:
    """
    Stateful detector that maintains a rolling window of recent observations
    and applies multiple anomaly detection strategies.

    Usage:
        detector = AnomalyDetector(config)
        result = detector.evaluate(entry)
        if result.is_anomaly:
            ...
    """

    def __init__(self, config: dict):
        det_cfg = config.get("detection", {})
        self.zscore_threshold: float        = det_cfg.get("zscore_threshold", 3.0)
        self.iqr_multiplier: float          = det_cfg.get("iqr_multiplier", 1.5)
        self.min_samples: int               = det_cfg.get("min_samples_for_ml", 50)
        self.error_rate_threshold: float    = det_cfg.get("error_rate_threshold", 0.2)
        self.latency_spike_mult: float      = det_cfg.get("latency_spike_multiplier", 5.0)

        iso_cfg = det_cfg.get("isolation_forest", {})
        self._iso_contamination: float      = iso_cfg.get("contamination", 0.05)
        self._iso_n_estimators: int         = iso_cfg.get("n_estimators", 100)
        self._iso_random_state: int         = iso_cfg.get("random_state", 42)

        # Rolling windows (last 500 samples)
        self._latencies:   Deque[float] = deque(maxlen=500)
        self._error_flags: Deque[int]   = deque(maxlen=100)   # 1=error, 0=ok
        self._features:    Deque[List[float]] = deque(maxlen=500)

        self._iso_model = None   # trained lazily once min_samples reached
        self._iso_trained_on: int = 0

    # ── public API ─────────────────────────────────────────────────────────────

    def evaluate(self, entry) -> AnomalyResult:  # entry: LogEntry
        """Evaluate one log entry; update internal state; return result."""
        self._update_state(entry)

        # Run each strategy; return the first anomaly found (priority order)
        for check in (
            self._check_error_rate,
            self._check_latency_zscore,
            self._check_latency_iqr,
            self._check_latency_rule,
            self._check_isolation_forest,
        ):
            result = check(entry)
            if result and result.is_anomaly:
                return result

        return AnomalyResult(
            is_anomaly=False,
            anomaly_type=None,
            score=0.0,
            description="Normal",
            timestamp=entry.timestamp,
            raw_line=entry.raw,
        )

    # ── state update ──────────────────────────────────────────────────────────

    def _update_state(self, entry) -> None:
        if entry.latency_ms > 0:
            self._latencies.append(entry.latency_ms)
        self._error_flags.append(1 if entry.is_error else 0)
        self._features.append(self._extract_features(entry))
        self._maybe_train_iso()

    def _extract_features(self, entry) -> List[float]:
        return [
            entry.latency_ms,
            float(entry.is_error),
            float(entry.status_code),
        ]

    # ── checks ─────────────────────────────────────────────────────────────────

    def _check_latency_zscore(self, entry) -> Optional[AnomalyResult]:
        if entry.latency_ms <= 0 or len(self._latencies) < 10:
            return None
        window = np.array(list(self._latencies)[:-1])   # exclude current
        z = _zscore(entry.latency_ms, window)
        if z > self.zscore_threshold:
            score = min(1.0, z / (self.zscore_threshold * 2))
            return AnomalyResult(
                is_anomaly=True,
                anomaly_type=AnomalyType.LATENCY_SPIKE_ZSCORE,
                score=score,
                description=f"Latency {entry.latency_ms:.0f}ms is {z:.1f} std-devs above mean "
                            f"({window.mean():.0f}ms ± {window.std():.0f}ms)",
                timestamp=entry.timestamp,
                raw_line=entry.raw,
            )
        return None

    def _check_latency_iqr(self, entry) -> Optional[AnomalyResult]:
        if entry.latency_ms <= 0 or len(self._latencies) < 10:
            return None
        window = np.array(list(self._latencies)[:-1])
        iqr_s = _iqr_score(entry.latency_ms, window)
        if iqr_s > self.iqr_multiplier:
            score = min(1.0, iqr_s / (self.iqr_multiplier * 3))
            q3 = float(np.percentile(window, 75))
            return AnomalyResult(
                is_anomaly=True,
                anomaly_type=AnomalyType.LATENCY_SPIKE_IQR,
                score=score,
                description=f"Latency {entry.latency_ms:.0f}ms is {iqr_s:.1f}x IQR above Q3 "
                            f"(Q3={q3:.0f}ms)",
                timestamp=entry.timestamp,
                raw_line=entry.raw,
            )
        return None

    def _check_latency_rule(self, entry) -> Optional[AnomalyResult]:
        if entry.latency_ms <= 0 or len(self._latencies) < 5:
            return None
        window = np.array(list(self._latencies)[:-1])
        median = float(np.median(window))
        if median > 0 and entry.latency_ms > self.latency_spike_mult * median:
            ratio = entry.latency_ms / median
            return AnomalyResult(
                is_anomaly=True,
                anomaly_type=AnomalyType.LATENCY_SPIKE_RULE,
                score=min(1.0, ratio / (self.latency_spike_mult * 2)),
                description=f"Latency {entry.latency_ms:.0f}ms is {ratio:.1f}x the rolling "
                            f"median ({median:.0f}ms)",
                timestamp=entry.timestamp,
                raw_line=entry.raw,
            )
        return None

    def _check_error_rate(self, entry) -> Optional[AnomalyResult]:
        if len(self._error_flags) < 10:
            return None
        rate = sum(self._error_flags) / len(self._error_flags)
        if rate > self.error_rate_threshold:
            return AnomalyResult(
                is_anomaly=True,
                anomaly_type=AnomalyType.ERROR_RATE_SPIKE,
                score=min(1.0, rate),
                description=f"Error rate {rate:.1%} over last {len(self._error_flags)} requests "
                            f"(threshold: {self.error_rate_threshold:.0%})",
                timestamp=entry.timestamp,
                raw_line=entry.raw,
            )
        return None

    def _check_isolation_forest(self, entry) -> Optional[AnomalyResult]:
        if self._iso_model is None:
            return None
        feat = np.array([self._extract_features(entry)])
        score_raw = self._iso_model.decision_function(feat)[0]  # negative = anomalous
        prediction = self._iso_model.predict(feat)[0]           # -1 = anomaly
        if prediction == -1:
            # Map score to 0-1 (lower decision_function = more anomalous)
            score = min(1.0, max(0.0, -score_raw))
            return AnomalyResult(
                is_anomaly=True,
                anomaly_type=AnomalyType.ISOLATION_FOREST,
                score=score,
                description=f"Isolation Forest flagged point (decision score: {score_raw:.4f})",
                timestamp=entry.timestamp,
                raw_line=entry.raw,
            )
        return None

    # ── Isolation Forest training ──────────────────────────────────────────────

    def _maybe_train_iso(self) -> None:
        n = len(self._features)
        if n < self.min_samples:
            return
        # Re-train only when dataset has grown by ≥10% since last training
        if n < self._iso_trained_on * 1.1 and self._iso_model is not None:
            return
        try:
            from sklearn.ensemble import IsolationForest
            X = np.array(list(self._features))
            self._iso_model = IsolationForest(
                contamination=self._iso_contamination,
                n_estimators=self._iso_n_estimators,
                random_state=self._iso_random_state,
            )
            self._iso_model.fit(X)
            self._iso_trained_on = n
            logger.info("IsolationForest trained on %d samples.", n)
        except ImportError:
            logger.warning("scikit-learn not installed; ML detection disabled.")
        except Exception as exc:
            logger.error("IsolationForest training failed: %s", exc)
