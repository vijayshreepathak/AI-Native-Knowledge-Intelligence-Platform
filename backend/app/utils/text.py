"""Text normalization and slug utilities."""

import re
import uuid


def slugify(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_-]+", "-", text)
    return text.strip("-") or "item"


def entity_slug(name: str) -> str:
    return slugify(name)


def unique_slug(base: str) -> str:
    suffix = uuid.uuid4().hex[:8]
    return f"{base}-{suffix}" if base else suffix


def normalize_query(query: str) -> str:
    return re.sub(r"\s+", " ", query.strip().lower())


def escape_csv(value: str) -> str:
    if any(c in value for c in [",", '"', "\n", "\r"]):
        return f'"{value.replace(chr(34), chr(34) + chr(34))}"'
    return value
