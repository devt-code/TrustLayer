"""What the published package promises: one version everywhere, both command names, the
files the gateway needs, a README whose links work on PyPI, and a release workflow that
publishes only the version its tag names.

CI's package job builds the wheel, installs it into a clean environment and runs
scripts/smoke_installed.py against it; these tests guard the source side of that.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
import yaml

import trustlayer
from trustlayer.cli import main

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def test_the_package_and_pyproject_agree_on_the_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert trustlayer.__version__ == PROJECT["version"]
    with pytest.raises(SystemExit):
        main(["--version"])
    assert capsys.readouterr().out.strip() == f"trustlayer {PROJECT['version']}"


def test_both_command_names_run_the_same_program() -> None:
    assert PROJECT["scripts"] == {
        "trustlayer": "trustlayer.cli:main",
        "mcp-trustlayer": "trustlayer.cli:main",  # for `uvx mcp-trustlayer ...`
    }


@pytest.mark.parametrize(
    "data",
    [
        "policies/default.yaml",
        "policies/strict.yaml",
        "models/injection.npz",
        "models/scorecard.json",
        "testrange/policy.yaml",
        "testrange/policy-marked.yaml",
    ],
)
def test_the_package_holds_the_files_the_gateway_needs(data: str) -> None:
    assert (ROOT / "src" / "trustlayer" / data).is_file()


def test_every_readme_link_works_on_pypi_too() -> None:
    links = re.findall(r"\]\(([^)\s]+)\)", (ROOT / "README.md").read_text(encoding="utf-8"))
    assert links, "the README links somewhere"
    relative = [link for link in links if not link.startswith(("https://", "http://", "#"))]
    assert relative == [], f"PyPI shows the README without the repository around it: {relative}"


def test_the_release_workflow_publishes_the_tag_s_version_through_trusted_publishing() -> None:
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "release.yml").read_text())
    jobs = workflow["jobs"]
    assert list(jobs) == ["build", "testpypi", "check", "pypi"]
    checks = " ".join(step.get("run", "") for step in jobs["build"]["steps"])
    assert "GITHUB_REF_NAME" in checks and "pyproject.toml" in checks
    for name in ("testpypi", "pypi"):
        assert jobs[name]["permissions"] == {"id-token": "write"}
        assert jobs[name]["environment"]["name"] == name
        publish = jobs[name]["steps"][-1]
        assert publish["uses"] == "pypa/gh-action-pypi-publish@release/v1"
        assert "password" not in publish.get("with", {}), "no token: trusted publishing"
    assert jobs["pypi"]["needs"] == ["build", "check"]
    assert jobs["pypi"]["if"] == "needs.build.outputs.final == 'true'"
