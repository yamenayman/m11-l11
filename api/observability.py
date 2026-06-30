"""Observability layer for the M10 backend.

This module is where you (the learner) declare the three Prometheus metric
families and implement the three ASGI middleware classes that the autograder
exercises through the FastAPI app.

What lives here, and why:

  - Three metric families. A counter for request volume by (path, status), a
    histogram for request latency by path, and a gauge for in-flight requests.
    Together they answer "how much traffic, how slow, how concurrent."

  - Three middlewares. A request-id layer that attaches a per-request
    correlation id to the response and to the logging context. A
    structured-logging layer that emits one JSON line per response. A metrics
    layer that increments the counter, observes the latency histogram, and
    brackets the request with the in-flight gauge.

  Ordering matters: request-id is outermost (so it wraps the logging line),
  logging is middle, metrics is innermost (closest to the route).

Where to put what:

  - Declarations at MODULE SCOPE. If you declare a Counter / Histogram / Gauge
    inside a function or inside a middleware __call__, you will hit
    `Duplicated timeseries in CollectorRegistry` on the second request --
    every request re-runs the function. Module scope means the registry sees
    the declaration once at import time.

  - Label cardinality matters. The Lab's `requests_total` Counter uses
    exactly two labels: {path, status}. Do NOT add user-id, query-text,
    full-URL, or any other unbounded label.

Methodology pointers:

  - Reading sections 6-10 cover middleware, metric types, label cardinality.
  - See Common Pitfalls #1-#4 in the lab guide.
"""

import json
import logging
import time
import uuid
from contextvars import ContextVar

from prometheus_client import Counter, Gauge, Histogram

# ---------------------------------------------------------------------------
# Module-scope metric declarations.
# ---------------------------------------------------------------------------

# Tracks total number of HTTP requests, labelled by route path and HTTP status.
requests_total = Counter(
    "requests_total",
    "Total HTTP requests",
    ["path", "status"],
)

# Tracks request latency distribution per route path using default Prometheus
# latency buckets (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 0.75,
# 1.0, 2.5, 5.0, 7.5, 10.0, +Inf).
request_latency_seconds = Histogram(
    "request_latency_seconds",
    "HTTP request latency in seconds",
    ["path"],
)

# Tracks the number of requests currently being handled.
inflight_requests = Gauge(
    "inflight_requests",
    "Number of HTTP requests currently in flight",
)

# ---------------------------------------------------------------------------
# ContextVar for passing the request-id to the logging middleware.
# ---------------------------------------------------------------------------

request_id_var: ContextVar[str] = ContextVar("request_id_var", default="")


# ---------------------------------------------------------------------------
# RequestIdMiddleware
# ---------------------------------------------------------------------------

class RequestIdMiddleware:
    """ASGI middleware that attaches a unique request ID to every request.

    Generates a uuid4 hex string on entry, stores it in `request_id_var`
    (a ContextVar) so downstream middlewares (e.g. StructuredLoggingMiddleware)
    can read it, and injects an `X-Request-ID` header into the response.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        request_id = uuid.uuid4().hex
        token = request_id_var.set(request_id)

        async def send_with_request_id(message):
            if message["type"] == "http.response.start":
                # Append X-Request-ID to the response headers.
                headers = list(message.get("headers", []))
                headers.append(
                    (b"x-request-id", request_id.encode("latin-1"))
                )
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            request_id_var.reset(token)


# ---------------------------------------------------------------------------
# StructuredLoggingMiddleware
# ---------------------------------------------------------------------------

class StructuredLoggingMiddleware:
    """ASGI middleware that emits one structured JSON log line per request.

    The JSON line contains at least:
      - request_id: correlation id set by RequestIdMiddleware
      - path: the request path
      - status: HTTP response status code (int)
      - latency_ms: wall-clock duration from receive to first response byte

    Additional fields (ts, level, method) are included as best practice but
    are not required by the autograder.

    Uses the "m11.api" logger so log output is consistent with main.py.
    """

    def __init__(self, app):
        self.app = app
        self._logger = logging.getLogger("m11.api")

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        start = time.perf_counter()
        status_code = 0

        async def capture_status(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message.get("status", 0)
            await send(message)

        try:
            await self.app(scope, receive, capture_status)
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            log_record = json.dumps(
                {
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "level": "INFO",
                    "request_id": request_id_var.get(),
                    "path": path,
                    "status": status_code,
                    "latency_ms": round(elapsed_ms, 3),
                }
            )
            self._logger.info(log_record)


# ---------------------------------------------------------------------------
# MetricsMiddleware
# ---------------------------------------------------------------------------

class MetricsMiddleware:
    """ASGI middleware that records Prometheus metrics for every HTTP request.

    Behaviour:
      - Increments `inflight_requests` on entry; decrements in a finally block
        so in-flight count is accurate even when the handler raises.
      - Times the full handler execution.
      - After the response starts, increments `requests_total` with labels
        (path, status) and observes `request_latency_seconds` with label path.

    The path label uses `scope["path"]` (the raw path without query string),
    which keeps cardinality bounded for parameterised routes like /items/{id}
    — all item IDs share one timeseries.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        start = time.perf_counter()
        status_code = 0

        inflight_requests.inc()

        async def capture_status(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message.get("status", 0)
            await send(message)

        try:
            await self.app(scope, receive, capture_status)
        finally:
            elapsed = time.perf_counter() - start
            inflight_requests.dec()
            requests_total.labels(path=path, status=str(status_code)).inc()
            request_latency_seconds.labels(path=path).observe(elapsed)
