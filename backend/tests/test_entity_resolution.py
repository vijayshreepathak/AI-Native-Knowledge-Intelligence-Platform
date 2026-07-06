"""Tests for entity resolution."""

import pytest
from app.services.entity.entity_resolution import EntityResolutionEngine, ENTITY_ALIASES_REGISTRY


def test_alias_registry():
    assert ENTITY_ALIASES_REGISTRY["virat"] == "Virat Kohli"
    assert ENTITY_ALIASES_REGISTRY["vk18"] == "Virat Kohli"
    assert ENTITY_ALIASES_REGISTRY["king kohli"] == "Virat Kohli"


def test_register_alias():
    engine = EntityResolutionEngine()
    engine.register_alias("test alias", "Test Canonical")
    assert ENTITY_ALIASES_REGISTRY["test alias"] == "Test Canonical"
