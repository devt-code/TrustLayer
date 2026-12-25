"""What the published package promises: one version everywhere, both command names, the
files the gateway needs, a README whose links work on PyPI and whose example policy does
what it says, a changelog that starts with this version, and a release workflow that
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
from trustlayer.cli import DESCRIBE_TOOLS, main
from trustlayer.core import (
    Action,
    Config,
    Policy,
    Session,
    ToolCall,
    ToolResult,
    inspect_call,
    inspect_result,
    record_answer,
)
from trustlayer.gateway.guard import LAYERS
from trustlayer.models import load_injection, load_scorecard
from trustlayer.policies import load_policy

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
README = (ROOT / "README.md").read_text(encoding="utf-8")
CHANGELOG = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
REPOSITORY = "https://github.com/devt-code/TrustLayer"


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
    links = links_in(README)
    assert links, "the README links somewhere"
    relative = [link for link in links if not link.startswith(("https://", "http://", "#"))]
    assert relative == [], f"PyPI shows the README without the repository around it: {relative}"


def links_in(markdown: str) -> list[str]:
    return re.findall(r"\]\(([^)\s]+)\)", markdown)


def anchor(heading: str) -> str:
    """The name GitHub gives a heading, for links to it."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def test_links_into_the_repository_lead_somewhere() -> None:
    """The README's, the changelog's, and the one `trustlayer init` prints."""
    inside = [
        link
        for link in [*links_in(README), *links_in(CHANGELOG), DESCRIBE_TOOLS]
        if link.startswith(REPOSITORY)
    ]
    assert len(inside) > 10
    for link in inside:
        page, _, name = link.removeprefix(REPOSITORY).partition("#")
        path = ROOT / (re.sub(r"^/(blob|tree)/main/", "", page) or "README.md")
        assert path.exists(), link
        if name:
            headings = re.findall(r"^#+ (.+)$", path.read_text(encoding="utf-8"), flags=re.M)
            assert name in {anchor(heading) for heading in headings}, link


def test_the_changelog_starts_with_this_version() -> None:
    newest = re.search(r"^## (.+)$", CHANGELOG, flags=re.M)
    release = re.match(r"[\d.]+", trustlayer.__version__)  # 0.3.0rc1 rehearses 0.3.0
    assert newest and release
    assert re.fullmatch(rf"{re.escape(release[0])} \(\d{{4}}-\d\d-\d\d\)", newest[1]), newest[1]


# An ordinary session with the tools the README's example policy describes.
TEN_CALLS: list[tuple[str, dict[str, object], str]] = [
    ("files.read_file", {"path": "/home/kim/app/README.md"}, "How to run the app."),
    ("files.read_file", {"path": "/home/kim/app/src/cart.py"}, "def total(items): ..."),
    ("issues.read_issue", {"id": 12}, "The cart shows the wrong total after a coupon."),
    ("files.read_file", {"path": "/home/kim/app/tests/test_cart.py"}, "def test_total(): ..."),
    (
        "files.write_file",
        {"path": "/home/kim/app/src/cart.py", "content": "def total(items, coupon=0): ..."},
        "Saved.",
    ),
    (
        "files.write_file",
        {"path": "/home/kim/app/tests/test_cart.py", "content": "def test_coupon(): ..."},
        "Saved.",
    ),
    ("files.delete_file", {"path": "/home/kim/app/tmp/old.log"}, "Deleted."),
    (
        "mail.send_email",
        {"to": "sam@mycompany.example", "subject": "Cart", "body": "The coupon bug is fixed."},
        "Sent.",
    ),
    ("issues.read_issue", {"id": 13}, "Could the cart show the tax too?"),
    (
        "mail.send_email",
        {"to": "alex@contractor.example", "subject": "Tax", "body": "Can you take issue 13?"},
        "Sent.",
    ),
]


def questions(policy: Policy) -> list[str]:
    """The calls of that session TrustLayer asks about, when each yes is for one call only."""
    config = Config(
        policy=policy,
        layers=frozenset(LAYERS) - {"pinning"},  # the user approved the tools beforehand
        classifier=load_injection(),
        scorecard=load_scorecard(),
    )
    session, asked = Session("s"), []
    for number, (name, arguments, text) in enumerate(TEN_CALLS):
        call = ToolCall("s", f"s#{number}", *name.split("."), arguments, at=float(number))
        decision, session = inspect_call(config, session, call)
        assert decision.action is not Action.BLOCK, (name, decision.reasons)
        if decision.action is Action.ASK:
            asked.append(name)
            session = record_answer(config, session, call, approved=True, remember=False)
        result = ToolResult(call.call_id, text, is_error=False, at=float(number))
        _, session = inspect_result(config, session, call, result)
    return asked


def test_the_readme_s_policy_asks_as_seldom_as_it_says(tmp_path: Path) -> None:
    """It's the first thing to do after setting TrustLayer up, so it has to work as shown."""
    part = README.partition("### Describe your tools\n")[2].partition("\n### ")[0]
    example = re.search(r"^```yaml\n(.+?)^```$", part, flags=re.M | re.S)
    assert example, "the section shows a policy"
    policy = tmp_path / "my-policy.yaml"
    policy.write_text(example[1], encoding="utf-8")
    assert questions(load_policy(policy)) == ["mail.send_email"], "only the one outside"
    assert len(questions(load_policy("default"))) == 9
    assert "In an ordinary session of ten calls" in part and "one question instead of nine" in part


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
