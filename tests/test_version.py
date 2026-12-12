import json
import re
import tomllib
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from urllib.parse import unquote, urlparse

import pytest

import spapprox

ROOT = Path(__file__).resolve().parents[1]


def _pyproject_version():
    with (ROOT / "pyproject.toml").open("rb") as f:
        return tomllib.load(f)["project"]["version"]


def _installed_source():
    """The source tree of an installation from a local directory (``pip install -e .``), else None."""
    try:
        text = distribution("spapprox").read_text("direct_url.json")
    except PackageNotFoundError:
        return None
    if not text:
        return None
    url = urlparse(json.loads(text).get("url", ""))
    return Path(unquote(url.path)).resolve() if url.scheme == "file" else None


def test_version_matches_pyproject():
    # __version__ comes from the installed metadata. In another worktree of the repository it
    # describes the tree that was installed, not this one, so the check would always fail there
    source = _installed_source()
    if source is not None and source != ROOT:
        pytest.skip(f"spapprox is installed from {source}, not from {ROOT}")
    expected = _pyproject_version()
    assert spapprox.__version__ == expected, (
        f"spapprox.__version__ is {spapprox.__version__!r}, pyproject.toml says {expected!r}; "
        "reinstall the package (pip install -e .) if the installed metadata is stale"
    )


def test_citation_version_matches_pyproject():
    # The Release workflow requires this too; bump CITATION.cff together with pyproject.toml
    match = re.search(r'^version:\s*"?([^"\s]+)"?\s*$', (ROOT / "CITATION.cff").read_text(), re.M)
    assert match is not None, "CITATION.cff has no version"
    assert match.group(1) == _pyproject_version()
