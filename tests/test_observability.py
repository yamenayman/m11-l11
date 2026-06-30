"""YOUR tests for the observability layer.

Per the lab guide, write at least 3 substantive tests, each with at least
1 assertion. The autograder enforces only the structure (3+ test functions,
each with an `assert` and a non-stub body); the specific behaviors you
choose to verify are up to you.

You name the tests, you decide what to assert, you choose the test
strategy (TestClient + header inspection? caplog + log parsing?
/metrics scrape + counter delta?). The placeholders below show one
possible split (one test per middleware), but you are free to pick any
three behaviors that exercise meaningful properties of your
instrumentation -- e.g. test that the request-id flows across two
sequential requests with distinct ids, test that the metrics counter
reflects a 500 response status correctly, test that the structured log
line carries the X-Request-ID matching the response header.

The autograder does not import your test function names; rename them
freely.
"""

import json
import logging
import re

import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_request_id_header_set_and_non_empty():
    """X-Request-ID response header is set and non-empty after a request.

    Verifies that RequestIdMiddleware is wired and generating IDs correctly.
    """
    resp = client.get("/healthz")
    header = resp.headers.get("x-request-id") or resp.headers.get("X-Request-ID")
    assert header is not None, "X-Request-ID header must be present in the response"
    assert len(header) >= 8, (
        f"X-Request-ID must be at least 8 chars; got {header!r}"
    )


def test_requests_total_counter_increments_for_path_and_status():
    """requests_total counter increments for the correct (path, status) after a request.

    Verifies that MetricsMiddleware is wired and calling
    requests_total.labels(...).inc() after each response.
    """
    def get_counter_value(body: str, path: str) -> float:
        pattern = re.compile(
            r'^requests_total\{[^}]*path="' + re.escape(path) + r'"[^}]*\}\s+([0-9.eE+-]+)',
            re.MULTILINE,
        )
        m = pattern.search(body)
        return float(m.group(1)) if m else 0.0

    before = get_counter_value(client.get("/metrics").text, "/healthz")
    client.get("/healthz")
    after = get_counter_value(client.get("/metrics").text, "/healthz")

    assert after >= before + 1, (
        f"requests_total for /healthz should have incremented by at least 1; "
        f"before={before}, after={after}"
    )


def test_structured_log_contains_same_request_id_as_response_header(caplog):
    """The JSON log line emitted during a request contains the same request_id
    as the X-Request-ID response header.

    Verifies both that StructuredLoggingMiddleware emits valid JSON with the
    required keys, and that the middleware ordering is correct (request-id is
    outermost, so StructuredLoggingMiddleware can read the ContextVar).
    """
    with caplog.at_level(logging.INFO):
        resp = client.get("/healthz")

    response_request_id = (
        resp.headers.get("x-request-id") or resp.headers.get("X-Request-ID")
    )
    assert response_request_id, "X-Request-ID header missing from response"

    # Find a JSON log record that contains all required keys AND matches the
    # request id seen in the response header.
    required_keys = {"request_id", "path", "status", "latency_ms"}
    matching_record = None
    for record in caplog.records:
        msg = record.getMessage()
        try:
            obj = json.loads(msg)
        except (ValueError, TypeError):
            continue
        if required_keys.issubset(set(obj.keys())) and obj.get("request_id") == response_request_id:
            matching_record = obj
            break

    assert matching_record is not None, (
        f"No JSON log line found with all required keys {sorted(required_keys)} "
        f"and request_id={response_request_id!r}. "
        "Check StructuredLoggingMiddleware and middleware ordering."
    )
    assert matching_record["path"] == "/healthz"
    assert matching_record["status"] == 200
