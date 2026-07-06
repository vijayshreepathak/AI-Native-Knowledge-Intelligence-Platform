"""Celery application and tasks."""

from celery import Celery

from app.config import get_settings

settings = get_settings()

celery_app = Celery(
    "nexus_search",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    beat_schedule={
        "refresh-trending-cache": {
            "task": "app.workers.tasks.refresh_trending_cache",
            "schedule": 300.0,
        },
    },
)

celery_app.autodiscover_tasks(["app.workers"])
