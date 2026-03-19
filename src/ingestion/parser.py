"""
ingestion/parser.py
-------------------
Parses raw log lines into structured LogEntry objects.
Supports common log formats: Apache/Nginx combined, JSON, and custom patterns.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Generator, Iterator, Optional


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class LogEntry:
    timestamp: datetime
    level: str          # INFO, WARN, ERROR, DEBUG
    method: str         # HTTP method or empty string
    path: str           # URL path or message
    status_code: int    # HTTP status or 0
    latency_ms: float   # Response time in ms or 0.0
    raw: str            # Original log line
    extra: dict = field(default_factory=dict)

    @property
    def is_error(self) -> bool:
        return self.level == "ERROR" or (400 <= self.status_code < 600)


# ── Regex patterns ─────────────────────────────────────────────────────────────

_CUSTOM_PATTERN = re.compile(
    r"(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})"
    r"\s+(?P<level>\w+)"
    r"\s+(?P<method>[A-Z]+)"
    r"\s+(?P<path>\S+)"
    r"\s+(?P<status>\d{3})"
    r"\s+(?P<latency>\d+)ms"
)

_APACHE_PATTERN = re.compile(
    r'(?P<ip>\S+) \S+ \S+ \[(?P<ts>[^\]]+)\] '
    r'"(?P<method>\S+) (?P<path>\S+) \S+" '
    r'(?P<status>\d{3}) \S+(?: "(?P<latency>\d+)")?'
)

_TS_FORMATS = [
    "%Y-%m-%d %H:%M:%S",
    "%d/%b/%Y:%H:%M:%S %z",
    "%Y-%m-%dT%H:%M:%S",
]


def _parse_timestamp(ts_str: str) -> datetime:
    for fmt in _TS_FORMATS:
        try:
            return datetime.strptime(ts_str.strip(), fmt)
        except ValueError:
            continue
    return datetime.now()


# ── Parser ─────────────────────────────────────────────────────────────────────

class LogParser:
    """
    Attempts multiple parsing strategies in order:
      1. JSON structured log
      2. Custom pattern (used by sample.log)
      3. Apache/Nginx combined log
      4. Fallback: store raw line with defaults
    """

    def parse(self, line: str) -> Optional[LogEntry]:
        line = line.strip()
        if not line:
            return None
        return (
            self._try_json(line)
            or self._try_custom(line)
            or self._try_apache(line)
            or self._fallback(line)
        )

    # ── strategies ────────────────────────────────────────────────────────────

    def _try_json(self, line: str) -> Optional[LogEntry]:
        if not line.startswith("{"):
            return None
        try:
            data = json.loads(line)
            return LogEntry(
                timestamp=_parse_timestamp(str(data.get("timestamp", ""))),
                level=str(data.get("level", "INFO")).upper(),
                method=str(data.get("method", "")),
                path=str(data.get("path", data.get("message", ""))),
                status_code=int(data.get("status", 0)),
                latency_ms=float(data.get("latency_ms", 0.0)),
                raw=line,
                extra={k: v for k, v in data.items()
                       if k not in {"timestamp", "level", "method", "path", "status", "latency_ms"}},
            )
        except (json.JSONDecodeError, ValueError):
            return None

    def _try_custom(self, line: str) -> Optional[LogEntry]:
        m = _CUSTOM_PATTERN.match(line)
        if not m:
            return None
        return LogEntry(
            timestamp=_parse_timestamp(m.group("ts")),
            level=m.group("level").upper(),
            method=m.group("method"),
            path=m.group("path"),
            status_code=int(m.group("status")),
            latency_ms=float(m.group("latency")),
            raw=line,
        )

    def _try_apache(self, line: str) -> Optional[LogEntry]:
        m = _APACHE_PATTERN.match(line)
        if not m:
            return None
        status = int(m.group("status"))
        level = "ERROR" if status >= 500 else "WARN" if status >= 400 else "INFO"
        return LogEntry(
            timestamp=_parse_timestamp(m.group("ts")),
            level=level,
            method=m.group("method"),
            path=m.group("path"),
            status_code=status,
            latency_ms=float(m.group("latency") or 0),
            raw=line,
            extra={"ip": m.group("ip")},
        )

    def _fallback(self, line: str) -> LogEntry:
        level = "ERROR" if "error" in line.lower() else \
                "WARN"  if "warn"  in line.lower() else "INFO"
        return LogEntry(
            timestamp=datetime.now(),
            level=level,
            method="",
            path=line[:120],
            status_code=0,
            latency_ms=0.0,
            raw=line,
        )


# ── File tailer ────────────────────────────────────────────────────────────────

class LogTailer:
    """
    Follows a log file in real time (like `tail -f`).
    Yields raw lines as they are appended.
    Handles log rotation by reopening when the file shrinks.
    """

    def __init__(self, path: str | Path, poll_interval: float = 0.5):
        self.path = Path(path)
        self.poll_interval = poll_interval
        self._offset: int = 0

    def tail(self) -> Generator[str, None, None]:
        """Infinite generator; yields new lines forever."""
        self._offset = self.path.stat().st_size if self.path.exists() else 0
        while True:
            yield from self._read_new_lines()
            time.sleep(self.poll_interval)

    def read_all(self) -> Iterator[str]:
        """Read the whole file once (for batch / replay mode)."""
        with self.path.open("r", errors="replace") as fh:
            yield from fh

    # ── internals ─────────────────────────────────────────────────────────────

    def _read_new_lines(self) -> Iterator[str]:
        if not self.path.exists():
            return
        current_size = self.path.stat().st_size
        if current_size < self._offset:           # log rotation detected
            self._offset = 0
        if current_size == self._offset:
            return
        with self.path.open("r", errors="replace") as fh:
            fh.seek(self._offset)
            for line in fh:
                yield line
            self._offset = fh.tell()
