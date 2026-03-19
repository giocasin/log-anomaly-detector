"""
tests/test_detector.py
----------------------
Full test suite for the anomaly detection engine.
Run with: pytest tests/ -v
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from src.ingestion.parser import LogEntry, LogParser
from src.detection.detector import AnomalyDetector, AnomalyType


# ── Fixtures ───────────────────────────────────────────────────────────────────

BASE_CONFIG = {
    "detection": {
        "zscore_threshold": 3.0,
        "iqr_multiplier": 1.5,
        "error_rate_threshold": 0.2,
        "latency_spike_multiplier": 5.0,
        "min_samples_for_ml": 50,
        "isolation_forest": {
            "contamination": 0.05,
            "n_estimators": 10,
            "random_state": 42,
        },
    }
}


def make_entry(latency_ms: float = 50.0, status_code: int = 200, level: str = "INFO") -> LogEntry:
    return LogEntry(
        timestamp=datetime.now(),
        level=level,
        method="GET",
        path="/api/test",
        status_code=status_code,
        latency_ms=latency_ms,
        raw=f"INFO GET /api/test {status_code} {latency_ms:.0f}ms",
    )


def detector() -> AnomalyDetector:
    return AnomalyDetector(BASE_CONFIG)


# ── Parser tests ───────────────────────────────────────────────────────────────

class TestLogParser:
    def test_parse_custom_format(self):
        parser = LogParser()
        line = "2024-01-15 08:00:01 INFO  GET /api/users 200 45ms"
        entry = parser.parse(line)
        assert entry is not None
        assert entry.level == "INFO"
        assert entry.status_code == 200
        assert entry.latency_ms == 45.0
        assert entry.method == "GET"
        assert entry.path == "/api/users"

    def test_parse_error_line(self):
        parser = LogParser()
        line = "2024-01-15 08:00:06 ERROR GET /api/users 500 8500ms"
        entry = parser.parse(line)
        assert entry is not None
        assert entry.level == "ERROR"
        assert entry.status_code == 500
        assert entry.is_error is True

    def test_parse_json_format(self):
        parser = LogParser()
        import json
        data = {
            "timestamp": "2024-01-15 08:00:01",
            "level": "warn",
            "method": "POST",
            "path": "/api/login",
            "status": 429,
            "latency_ms": 30,
        }
        entry = parser.parse(json.dumps(data))
        assert entry is not None
        assert entry.level == "WARN"
        assert entry.status_code == 429

    def test_parse_empty_line_returns_none(self):
        parser = LogParser()
        assert parser.parse("") is None
        assert parser.parse("   ") is None

    def test_parse_fallback_on_unknown_format(self):
        parser = LogParser()
        entry = parser.parse("some totally random log message with error word")
        assert entry is not None
        assert entry.level == "ERROR"


# ── Detector: normal behaviour ─────────────────────────────────────────────────

class TestDetectorNormal:
    def test_no_anomaly_with_few_samples(self):
        det = detector()
        entry = make_entry(latency_ms=50.0)
        result = det.evaluate(entry)
        assert not result.is_anomaly

    def test_no_anomaly_consistent_latency(self):
        det = detector()
        for _ in range(30):
            result = det.evaluate(make_entry(latency_ms=50.0))
        assert not result.is_anomaly

    def test_score_zero_for_normal(self):
        det = detector()
        for _ in range(20):
            det.evaluate(make_entry(latency_ms=50.0))
        result = det.evaluate(make_entry(latency_ms=52.0))
        assert result.score == 0.0 or not result.is_anomaly


# ── Detector: latency spike detection ─────────────────────────────────────────

class TestLatencySpike:
    def _warm_up(self, det: AnomalyDetector, n: int = 30, latency: float = 50.0):
        for _ in range(n):
            det.evaluate(make_entry(latency_ms=latency))

    def test_zscore_spike_detected(self):
        det = detector()
        self._warm_up(det)
        result = det.evaluate(make_entry(latency_ms=9000.0))
        assert result.is_anomaly
        assert result.anomaly_type in (
            AnomalyType.LATENCY_SPIKE_ZSCORE,
            AnomalyType.LATENCY_SPIKE_IQR,
            AnomalyType.LATENCY_SPIKE_RULE,
        )

    def test_score_between_0_and_1(self):
        det = detector()
        self._warm_up(det)
        result = det.evaluate(make_entry(latency_ms=9000.0))
        assert 0.0 <= result.score <= 1.0

    def test_moderate_spike_not_flagged(self):
        det = detector()
        self._warm_up(det, latency=100.0)
        result = det.evaluate(make_entry(latency_ms=120.0))
        assert not result.is_anomaly

    def test_description_contains_latency(self):
        det = detector()
        self._warm_up(det)
        result = det.evaluate(make_entry(latency_ms=9000.0))
        if result.is_anomaly:
            assert "9000" in result.description or "ms" in result.description.lower()


# ── Detector: error rate ───────────────────────────────────────────────────────

class TestErrorRate:
    def test_high_error_rate_detected(self):
        det = detector()
        for _ in range(25):
            det.evaluate(make_entry(status_code=500, level="ERROR"))
        result = det.evaluate(make_entry(status_code=500, level="ERROR"))
        assert result.is_anomaly
        assert result.anomaly_type == AnomalyType.ERROR_RATE_SPIKE

    def test_low_error_rate_not_flagged(self):
        det = detector()
        for _ in range(9):
            det.evaluate(make_entry(status_code=200))
        result = det.evaluate(make_entry(status_code=500, level="ERROR"))
        # 1/10 = 10%, below threshold
        assert not result.is_anomaly or result.anomaly_type != AnomalyType.ERROR_RATE_SPIKE

    def test_error_rate_description(self):
        det = detector()
        for _ in range(25):
            det.evaluate(make_entry(status_code=500, level="ERROR"))
        result = det.evaluate(make_entry(status_code=500, level="ERROR"))
        if result.anomaly_type == AnomalyType.ERROR_RATE_SPIKE:
            assert "%" in result.description


# ── Detector: properties ───────────────────────────────────────────────────────

class TestAnomalyResult:
    def test_result_has_timestamp(self):
        det = detector()
        entry = make_entry()
        result = det.evaluate(entry)
        assert isinstance(result.timestamp, datetime)

    def test_result_has_raw_line(self):
        det = detector()
        entry = make_entry()
        result = det.evaluate(entry)
        assert result.raw_line == entry.raw

    def test_str_representation(self):
        det = detector()
        for _ in range(30):
            det.evaluate(make_entry(50.0))
        result = det.evaluate(make_entry(9000.0))
        s = str(result)
        assert "score=" in s


# ── Statistical helper tests ───────────────────────────────────────────────────

class TestStatHelpers:
    def test_zscore_obvious_outlier(self):
        from src.detection.detector import _zscore
        window = np.array([10.0] * 50)
        z = _zscore(1000.0, window)
        assert z > 3.0

    def test_zscore_zero_std(self):
        from src.detection.detector import _zscore
        window = np.array([5.0] * 20)
        assert _zscore(5.0, window) == 0.0

    def test_iqr_score_above_fence(self):
        from src.detection.detector import _iqr_score
        window = np.array(list(range(1, 101)), dtype=float)
        score = _iqr_score(9999.0, window)
        assert score > 0.0

    def test_iqr_score_normal_value(self):
        from src.detection.detector import _iqr_score
        window = np.array(list(range(1, 101)), dtype=float)
        score = _iqr_score(50.0, window)
        assert score == 0.0
