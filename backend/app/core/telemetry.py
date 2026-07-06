"""OpenTelemetry and Prometheus metrics."""

import logging
import time
from contextlib import contextmanager
from typing import Generator, Optional

from prometheus_client import Counter, Histogram

logger = logging.getLogger(__name__)

SEARCH_REQUESTS = Counter("nexus_search_requests_total", "Total search requests", ["intent", "cache_hit"])
SEARCH_LATENCY = Histogram("nexus_search_latency_seconds", "Search latency", ["stage"], buckets=[0.01, 0.05, 0.1, 0.15, 0.25, 0.5, 1.0, 2.0])
INDEX_REQUESTS = Counter("nexus_index_requests_total", "Total index requests", ["status"])
MCP_REQUESTS = Counter("nexus_mcp_requests_total", "MCP tool invocations", ["tool"])
COPILOT_REQUESTS = Counter("nexus_copilot_requests_total", "Copilot requests", ["action"])
GRAPH_QUERIES = Counter("nexus_graph_queries_total", "Neo4j graph queries", ["operation"])


@contextmanager
def track_latency(stage: str) -> Generator[None, None, None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        SEARCH_LATENCY.labels(stage=stage).observe(time.perf_counter() - start)


def setup_telemetry(app) -> None:
    try:
        from opentelemetry import trace
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

        resource = Resource.create({"service.name": "nexus-search-ai"})
        provider = TracerProvider(resource=resource)
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
        trace.set_tracer_provider(provider)
        FastAPIInstrumentor.instrument_app(app)
        logger.info("OpenTelemetry instrumentation enabled")
    except Exception as e:
        logger.warning("OpenTelemetry setup skipped: %s", e)
