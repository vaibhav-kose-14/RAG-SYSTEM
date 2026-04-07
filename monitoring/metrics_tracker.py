"""
monitoring/metrics_tracker.py
Lightweight metrics tracker.

Every query writes one JSON line to a JSONL file.
In production this would be replaced with Prometheus counters and a Grafana
dashboard — but JSONL is portable, requires no infra, and can be fed to
any analytics tool.
"""

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from config.logging_config import get_logger
from config.settings import get_settings

logger = get_logger(__name__)
settings = get_settings()


class MetricsTracker:
    """
    Thread-safe query metrics recorder.
    Writes one JSON record per query to a JSONL file.
    Also maintains in-memory counters for the /health endpoint.
    """

    def __init__(self, log_path: Optional[str] = None):
        self.log_path = Path(log_path or settings.METRICS_LOG_PATH)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

        # In-memory counters (reset on restart)
        self.total_queries: int = 0
        self.total_tokens: int = 0
        self.total_latency_ms: float = 0.0
        self.error_count: int = 0

    def record_query(
        self,
        question: str,
        latency_ms: float,
        tokens: int,
        num_sources: int,
        error: Optional[str] = None,
    ) -> None:
        """Record one query's metrics. Thread-safe."""
        if not settings.ENABLE_QUERY_LOGGING:
            return

        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "question_length": len(question),
            "question_preview": question[:80],
            "latency_ms": round(latency_ms, 2),
            "tokens": tokens,
            "num_sources": num_sources,
            "error": error,
        }

        with self._lock:
            self.total_queries += 1
            self.total_tokens += tokens
            self.total_latency_ms += latency_ms
            if error:
                self.error_count += 1

            try:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
            except OSError as exc:
                logger.error(f"Failed to write metrics: {exc}")

    def get_summary(self) -> dict:
        """Return in-memory summary stats."""
        with self._lock:
            avg_latency = (
                self.total_latency_ms / self.total_queries
                if self.total_queries > 0
                else 0.0
            )
            return {
                "total_queries": self.total_queries,
                "total_tokens": self.total_tokens,
                "avg_latency_ms": round(avg_latency, 2),
                "error_count": self.error_count,
                "error_rate": round(
                    self.error_count / max(self.total_queries, 1), 4
                ),
            }
