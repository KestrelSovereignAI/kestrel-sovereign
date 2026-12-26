"""Where the model discovery cache lives (``KESTREL_MODEL_DISCOVERY_CACHE_FILE``).

Unset, the cache stays beside the ``kestrel_sovereign`` package, as it always
has. Set, every catalog built without an explicit ``cache_path`` reads and
writes the named file instead, so an isolated host stops sharing the
checkout's cache. Every path here is a temporary synthetic file: the real
package default is replaced by a ``tmp_path`` stand-in before any catalog is
built, so no test can read or write the checkout's cache.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kestrel_sovereign import paths
from kestrel_sovereign.llm import model_catalog
from kestrel_sovereign.llm.model_catalog import (
    ModelCatalogService,
    discovery_cache_file,
    get_catalog_service,
)
from kestrel_sovereign.llm.model_metadata import ModelInfo

ENV = paths.MODEL_DISCOVERY_CACHE_FILE_ENV


@pytest.fixture
def default_cache(tmp_path, monkeypatch) -> Path:
    """Stand in for the package-relative default, inside ``tmp_path``."""
    stand_in = tmp_path / "package-default" / "model_discovery_cache.json"
    stand_in.parent.mkdir()
    monkeypatch.setattr(model_catalog, "DEFAULT_CACHE_PATH", stand_in)
    return stand_in


@pytest.fixture
def configured_cache(tmp_path, monkeypatch) -> Path:
    """An isolated cache file named through the environment."""
    target = tmp_path / "isolated-home" / "model_discovery_cache.json"
    target.parent.mkdir()
    monkeypatch.setenv(ENV, str(target))
    return target


def _catalog(tmp_path: Path) -> ModelCatalogService:
    # No catalog TOML: these tests concern only the cache file.
    return ModelCatalogService(config_path=tmp_path / "absent-model-catalog.toml")


def _model(model_id: str) -> ModelInfo:
    return ModelInfo(id=model_id, provider="synthetic", display_name=model_id)


def _synthetic_cache(path: Path, model_id: str) -> None:
    path.write_text(
        json.dumps({
            "generated_at": "2026-01-01T00:00:00+00:00",
            "model_count": 1,
            "models": [_model(model_id).to_dict()],
        }),
        encoding="utf-8",
    )


def test_the_variable_is_a_registered_runtime_path():
    assert ENV == "KESTREL_MODEL_DISCOVERY_CACHE_FILE"
    assert ENV in paths.RUNTIME_PATH_ENV_NAMES


@pytest.mark.parametrize("unset", [None, ""])
def test_unset_or_empty_keeps_the_package_default(
    tmp_path, monkeypatch, default_cache, unset
):
    if unset is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, unset)

    assert discovery_cache_file() == default_cache
    assert _catalog(tmp_path).cache_path == default_cache


def test_writes_go_to_the_configured_file_and_not_the_default(
    tmp_path, default_cache, configured_cache
):
    catalog = _catalog(tmp_path)
    catalog.write_cache([_model("synthetic-written")])

    assert catalog.cache_path == configured_cache
    written = json.loads(configured_cache.read_text(encoding="utf-8"))
    assert [m["id"] for m in written["models"]] == ["synthetic-written"]
    assert not default_cache.exists()


def test_reads_come_from_the_configured_file_and_not_the_default(
    tmp_path, default_cache, configured_cache
):
    _synthetic_cache(default_cache, "synthetic-shared-default")
    _synthetic_cache(configured_cache, "synthetic-isolated")

    loaded = _catalog(tmp_path).load_cache()

    assert [m.id for m in loaded] == ["synthetic-isolated"]


def test_a_missing_configured_file_does_not_fall_back_to_the_default(
    tmp_path, default_cache, configured_cache
):
    _synthetic_cache(default_cache, "synthetic-shared-default")

    assert _catalog(tmp_path).load_cache() is None


@pytest.mark.parametrize("unset", [None, ""])
def test_the_package_default_is_held_to_the_test_storage_guard(
    tmp_path, monkeypatch, storage_path_refusals, unset
):
    # Only tmp_path/allowed is a storage root; the stand-in for the package
    # default sits beside it, as the checkout sits outside the real roots.
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv(paths.STORAGE_ROOTS_ENV, str(allowed))
    paths.reset_cache()
    outside = tmp_path / "checkout" / "model_discovery_cache.json"
    monkeypatch.setattr(model_catalog, "DEFAULT_CACHE_PATH", outside)
    if unset is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, unset)

    with pytest.raises(paths.StoragePathOutsideTestRootsError):
        discovery_cache_file()
    assert [r.source for r in storage_path_refusals.drain()] == [ENV]


def test_a_configured_file_in_a_new_directory_is_written(tmp_path, monkeypatch):
    target = tmp_path / "fresh-home" / "not-yet" / "model_discovery_cache.json"
    monkeypatch.setenv(ENV, str(target))

    _catalog(tmp_path).write_cache([_model("synthetic-fresh")])

    written = json.loads(target.read_text(encoding="utf-8"))
    assert [m["id"] for m in written["models"]] == ["synthetic-fresh"]


def test_an_explicit_cache_path_still_wins(tmp_path, default_cache, configured_cache):
    explicit = tmp_path / "explicit.json"

    catalog = ModelCatalogService(
        config_path=tmp_path / "absent-model-catalog.toml", cache_path=explicit
    )

    assert catalog.cache_path == explicit


def test_the_process_catalog_uses_the_configured_file(
    monkeypatch, default_cache, configured_cache
):
    # The singleton is what discovery writes through at runtime.
    monkeypatch.setattr(model_catalog, "_catalog_service", None)

    assert get_catalog_service().cache_path == configured_cache


def test_the_path_is_resolved_when_the_catalog_is_built(
    tmp_path, monkeypatch, default_cache
):
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"

    monkeypatch.setenv(ENV, str(first))
    built_first = _catalog(tmp_path)
    monkeypatch.setenv(ENV, str(second))
    built_second = _catalog(tmp_path)

    assert built_first.cache_path == first
    assert built_second.cache_path == second
