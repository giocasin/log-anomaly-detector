"""
alerting/notifier.py
--------------------
Alert dispatcher: routes anomaly results to one or more output channels.
Channels: console (stdout), webhook (Slack / generic), email (SMTP).
Includes a cooldown mechanism to suppress alert storms.
"""

from __future__ import annotations

import json
import logging
import smtplib
import time
import urllib.request
from datetime import datetime
from email.mime.text import MIMEText
from typing import Optional

from ..detection.detector import AnomalyResult

logger = logging.getLogger(__name__)

_DEFAULT_COOLDOWN_SECONDS = 60   # don't re-alert same anomaly type within this window


class AlertNotifier:
    """
    Dispatches alerts for anomaly results.
    Configure via the 'alerting' block in config.yaml.
    """

    def __init__(self, config: dict):
        alert_cfg = config.get("alerting", {})
        self.enabled: bool = alert_cfg.get("enabled", True)
        channels = alert_cfg.get("channels", {})

        self._console_enabled: bool = channels.get("console", True)

        wh = channels.get("webhook", {})
        self._webhook_enabled: bool = wh.get("enabled", False)
        self._webhook_url: str = wh.get("url", "")

        em = channels.get("email", {})
        self._email_enabled: bool     = em.get("enabled", False)
        self._smtp_host: str          = em.get("smtp_host", "")
        self._smtp_port: int          = em.get("smtp_port", 587)
        self._email_sender: str       = em.get("sender", "")
        self._email_recipients: list  = em.get("recipients", [])

        # Cooldown: map anomaly_type -> last alert timestamp
        self._last_alerted: dict[str, float] = {}
        self._cooldown_seconds: int = alert_cfg.get("cooldown_seconds", _DEFAULT_COOLDOWN_SECONDS)

    # ── public API ─────────────────────────────────────────────────────────────

    def notify(self, result: AnomalyResult) -> None:
        """Send alert if result is anomalous and not in cooldown."""
        if not self.enabled or not result.is_anomaly:
            return
        if self._in_cooldown(result):
            return

        self._update_cooldown(result)

        if self._console_enabled:
            self._send_console(result)
        if self._webhook_enabled and self._webhook_url:
            self._send_webhook(result)
        if self._email_enabled and self._email_sender:
            self._send_email(result)

    # ── channel implementations ────────────────────────────────────────────────

    def _send_console(self, result: AnomalyResult) -> None:
        print(
            f"\n🚨 ANOMALY DETECTED\n"
            f"   Type      : {result.anomaly_type.name if result.anomaly_type else 'UNKNOWN'}\n"
            f"   Score     : {result.score:.3f}\n"
            f"   Time      : {result.timestamp:%Y-%m-%d %H:%M:%S}\n"
            f"   Detail    : {result.description}\n"
            f"   Log line  : {result.raw_line[:120]}\n"
            f"{'─' * 60}"
        )

    def _send_webhook(self, result: AnomalyResult) -> None:
        payload = {
            "text": (
                f":rotating_light: *Anomaly Detected*\n"
                f">*Type:* `{result.anomaly_type.name if result.anomaly_type else 'UNKNOWN'}`\n"
                f">*Score:* `{result.score:.3f}`\n"
                f">*Time:* `{result.timestamp:%Y-%m-%d %H:%M:%S}`\n"
                f">*Detail:* {result.description}\n"
                f">*Log:* `{result.raw_line[:120]}`"
            )
        }
        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                self._webhook_url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5):
                pass
            logger.info("Webhook alert sent.")
        except Exception as exc:
            logger.error("Webhook alert failed: %s", exc)

    def _send_email(self, result: AnomalyResult) -> None:
        subject = (
            f"[Log Anomaly] {result.anomaly_type.name if result.anomaly_type else 'UNKNOWN'} "
            f"— score {result.score:.2f}"
        )
        body = (
            f"Anomaly detected at {result.timestamp:%Y-%m-%d %H:%M:%S}\n\n"
            f"Type    : {result.anomaly_type.name if result.anomaly_type else 'UNKNOWN'}\n"
            f"Score   : {result.score:.3f}\n"
            f"Detail  : {result.description}\n\n"
            f"Log line:\n{result.raw_line}\n"
        )
        msg = MIMEText(body)
        msg["Subject"] = subject
        msg["From"] = self._email_sender
        msg["To"] = ", ".join(self._email_recipients)
        try:
            with smtplib.SMTP(self._smtp_host, self._smtp_port, timeout=10) as smtp:
                smtp.starttls()
                smtp.sendmail(self._email_sender, self._email_recipients, msg.as_string())
            logger.info("Email alert sent to %s", self._email_recipients)
        except Exception as exc:
            logger.error("Email alert failed: %s", exc)

    # ── cooldown helpers ───────────────────────────────────────────────────────

    def _in_cooldown(self, result: AnomalyResult) -> bool:
        key = result.anomaly_type.name if result.anomaly_type else "UNKNOWN"
        last = self._last_alerted.get(key, 0.0)
        return (time.time() - last) < self._cooldown_seconds

    def _update_cooldown(self, result: AnomalyResult) -> None:
        key = result.anomaly_type.name if result.anomaly_type else "UNKNOWN"
        self._last_alerted[key] = time.time()
