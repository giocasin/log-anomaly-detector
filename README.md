# 🔍 Log Anomaly Detector

A production-grade Python tool for **real-time log anomaly detection**, combining statistical methods and machine learning to catch latency spikes, error surges, and unusual patterns in application logs.

---

## ✨ Features

- **Live file tailing** — monitors log files in real time (handles log rotation)
- **Multi-strategy detection:**
  - Z-score analysis on response latencies
  - IQR-based outlier detection
  - Rule-based latency spike detection (configurable multiplier)
  - Error rate spike detection
  - Isolation Forest (ML) — trained on-the-fly once enough data is collected
- **Multi-channel alerting** — console, Slack webhook, email (SMTP)
- **Alert cooldown** — suppresses duplicate alerts to avoid noise storms
- **REST API** — FastAPI endpoint for live metrics and anomaly history
- **Flexible log parsing** — JSON structured logs, Apache/Nginx combined, custom formats
- **Fully tested** — pytest suite with 25+ test cases
- **Docker-ready** — single `docker run` to demo

---

## 🚀 Quick Start

```bash
# 1. Clone and install
git clone https://github.com/giocasin/log-anomaly-detector.git
cd log-anomaly-detector
pip install ".[api]"

# 2. Run on the sample log (batch mode)
python main.py --file data/sample.log --batch

# 3. Watch a live log file
python main.py --file /var/log/myapp.log

# 4. Enable the REST API
python main.py --file data/sample.log --api
# → http://localhost:8000/docs
```

### Docker

```bash
docker build -t log-anomaly-detector .
docker run -p 8000:8000 log-anomaly-detector
```

---

## 📁 Project Structure

```
log-anomaly-detector/
├── src/
│   ├── ingestion/
│   │   └── parser.py        # Log parser (JSON, Apache, custom) + file tailer
│   ├── detection/
│   │   └── detector.py      # Z-score, IQR, rule-based, Isolation Forest
│   ├── alerting/
│   │   └── notifier.py      # Console, webhook, email alerts + cooldown
│   └── api/
│       └── app.py           # FastAPI metrics & anomaly history endpoints
├── config/
│   └── config.yaml          # All tuneable parameters
├── tests/
│   └── test_detector.py     # Full pytest suite (25+ tests)
├── data/
│   └── sample.log           # Demo log file
├── main.py                  # CLI entry point
├── pyproject.toml
└── Dockerfile
```

---

## ⚙️ Configuration

Edit `config/config.yaml` to tune thresholds, enable channels, and adjust behaviour:

```yaml
detection:
  zscore_threshold: 3.0          # Flag if Z-score exceeds this
  error_rate_threshold: 0.2      # Flag if error rate > 20%
  latency_spike_multiplier: 5.0  # Flag if latency > 5x rolling median
  min_samples_for_ml: 50         # Train Isolation Forest after N samples

alerting:
  channels:
    console: true
    webhook:
      enabled: true
      url: "https://hooks.slack.com/services/..."
    email:
      enabled: false
      smtp_host: "smtp.gmail.com"
      recipients: ["oncall@example.com"]
```

---

## 🛰️ REST API

Start with `--api` flag. Swagger UI available at `http://localhost:8000/docs`.

| Method | Endpoint      | Description                         |
|--------|---------------|-------------------------------------|
| GET    | `/health`     | Liveness check                      |
| GET    | `/metrics`    | Rolling stats (error rate, latency) |
| GET    | `/anomalies`  | Recent anomaly log                  |
| DELETE | `/anomalies`  | Clear anomaly history               |

**Example `/metrics` response:**
```json
{
  "total_processed": 1240,
  "total_anomalies": 14,
  "anomaly_rate": 0.0113,
  "recent_error_rate": 0.04,
  "avg_latency_ms": 47.2,
  "p95_latency_ms": 120.0,
  "p99_latency_ms": 8500.0
}
```

---

## 🧪 Running Tests

```bash
pip install ".[dev]"
pytest tests/ -v
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## 🔬 How Detection Works

```
Log line → Parser → LogEntry → AnomalyDetector → AnomalyResult → Notifier
                                     │
                    ┌────────────────┼────────────────────────┐
                    │                │                         │
               Z-score           IQR outlier           Error rate
               on latency        on latency             sliding window
                    │                │                         │
                    └────────────────┴────────────────────────┘
                                     │
                              Isolation Forest
                          (trained lazily, online)
```

Each strategy runs in priority order. The first anomaly found is returned and alerted. Internal rolling windows (deque, maxlen=500) ensure memory is bounded regardless of log volume.

---

## 🧠 ML Details

The **Isolation Forest** model is trained automatically once `min_samples_for_ml` log entries have been seen, and re-trained every time the dataset grows by ≥10%. Features used:

- Response latency (ms)
- Error flag (0/1)
- HTTP status code

The model is entirely in-memory — no disk serialization needed for demo use. For production, replace the `_maybe_train_iso` section with a periodic re-training job that persists the model with `joblib`.

---

## 📦 Dependencies

| Package       | Purpose                          |
|---------------|----------------------------------|
| `numpy`       | Statistical computations         |
| `pandas`      | Data manipulation                |
| `scikit-learn`| Isolation Forest                 |
| `pyyaml`      | Config file parsing              |
| `watchdog`    | File system event monitoring     |
| `fastapi`     | REST API (optional)              |
| `uvicorn`     | ASGI server (optional)           |

---

## 📄 License

MIT — see [LICENSE](LICENSE).
