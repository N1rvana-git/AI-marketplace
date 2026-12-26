"""Keep the package, settings, and build metadata on one hand-written version."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from src.app import __about__, __version__
from src.app.core.config import Settings

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_pyproject() -> dict[str, Any]:
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)


def test_version_matches_about_and_expected_release() -> None:
    assert __version__ == __about__.__version__
    assert __version__ == "0.5.0"


def test_settings_default_version_matches_about() -> None:
    assert Settings.model_fields["APP_VERSION"].default == __about__.__version__


def test_pyproject_reads_dynamic_version_from_about() -> None:
    pyproject = _load_pyproject()
    project = pyproject["project"]

    assert "version" not in project
    assert project["dynamic"] == ["version"]
    assert pyproject["tool"]["hatch"]["version"] == {"path": "src/app/__about__.py"}
    assert pyproject["build-system"]["build-backend"] == "hatchling.build"
