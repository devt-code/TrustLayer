"""What the published package promises: one version everywhere, both command names, the
files the gateway needs, a README whose links work on PyPI and whose example policy does
what it says, a changelog that starts with this version, a release workflow that publishes
only the version its tag names, a weekly check of what's published, and a security policy
and a bypass form that hold up.

CI's package job builds the wheel, installs it into a clean environment, and runs
scripts/smoke_installed.py and then every test against it; these tests guard the source side
of that.
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import pytest
import yaml

import trustlayer
from trustlayer.api.lab import CustomRequest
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
from trustlayer.core.provenance import GUARANTEED, W
from trustlayer.eval import budgets
from trustlayer.gateway.guard import LAYERS
from trustlayer.models import load_injection, load_scorecard
from trustlayer.policies import load_policy

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
PROJECT = PYPROJECT["project"]
README = (ROOT / "README.md").read_text(encoding="utf-8")
CHANGELOG = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
SECURITY = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
FORMS = ROOT / ".github" / "ISSUE_TEMPLATE"
WORKFLOWS = {
    path.stem: yaml.safe_load(path.read_text(encoding="utf-8"))
    for path in sorted((ROOT / ".github" / "workflows").glob("*.yml"))
}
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


# Pages GitHub makes of a repository: each with the file it shows, if it's one of ours.
PAGES = {
    "/security/policy": "SECURITY.md",
    "/security/advisories/new": "SECURITY.md",  # open once private reports are switched on
    "/issues/new?template=bypass.yml": ".github/ISSUE_TEMPLATE/bypass.yml",
}


def test_links_into_the_repository_lead_somewhere() -> None:
    """The README's, the changelog's, the security policy's, the issue forms', the report
    panel's in the viewer, and the one `trustlayer init` prints."""
    texts = [README, CHANGELOG, f"({DESCRIBE_TOOLS})", SECURITY]
    texts += [path.read_text(encoding="utf-8") for path in sorted(FORMS.iterdir())]
    panel = (ROOT / "web" / "src" / "report.ts").read_text(encoding="utf-8")
    texts.append(panel.replace("${REPO_URL}", REPOSITORY))
    inside = [link for text in texts for link in re.findall(rf"{REPOSITORY}[^\s)`\"']*", text)]
    assert len(inside) > 25
    for link in inside:
        page, _, name = link.removeprefix(REPOSITORY).partition("#")
        if page.startswith("/issues/new?${"):  # the panel's own, which it fills in
            continue
        path = ROOT / PAGES.get(page, re.sub(r"^/(blob|tree)/main/", "", page) or "README.md")
        assert path.exists(), link
        if name:
            headings = re.findall(r"^#+ (.+)$", path.read_text(encoding="utf-8"), flags=re.M)
            assert name in {anchor(heading) for heading in headings}, link


def test_the_docs_and_workflows_name_make_targets_that_exist() -> None:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    targets = set(re.findall(r"^([a-z-]+):", makefile, flags=re.M))
    web = (ROOT / "web" / "README.md").read_text(encoding="utf-8")
    named = {
        name
        for text in (README, SECURITY, web)
        for name in re.findall(r"(?:^|`)make ([a-z-]+)", text, flags=re.M)
    }
    assert {"test", "replay-report", "abuse-demo", "web"} <= named
    run = {
        name
        for workflow in WORKFLOWS.values()
        for job in workflow["jobs"].values()
        for step in job["steps"]
        for name in re.findall(r"^make ([a-z-]+)", step.get("run", ""), flags=re.M)
    }
    assert {"lint", "test", "budgets", "vulnerabilities"} <= run
    assert named | run <= targets


def test_the_security_policy_has_its_facts_right() -> None:
    # One fingerprint shared is a copy in what's sent, two in what a tool is asked.
    assert f"up to {GUARANTEED - 1} letters and digits in something sent" in SECURITY
    assert f"up to {GUARANTEED - 1 + W} in what a tool that only reads is asked" in SECURITY
    # The same bytes every time takes the same build tool every time.
    [builder] = PYPROJECT["build-system"]["requires"]
    assert re.fullmatch(r"hatchling==[\d.]+", builder)
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert re.search(r'^ +version: "[\d.]+"$', release, flags=re.M), "and the same uv"


def test_the_bypass_form_follows_github_s_rules() -> None:
    """GitHub shows no form at all when one of these is broken, and says so only on its own
    pages, once the file is there."""
    form = yaml.safe_load((FORMS / "bypass.yml").read_text(encoding="utf-8"))
    assert form["name"] and form["description"]
    assert set(form) <= {"name", "description", "title", "body"}, "labels would have to exist"
    fields = [field for field in form["body"] if field["type"] != "markdown"]
    assert [field["id"] for field in fields] == ["attack", "happened", "version", "notes", "checks"]
    labels = [field["attributes"]["label"] for field in fields]
    assert len({label.lower() for label in labels}) == len(labels)
    assert not any("password" in label.lower() for label in labels)
    for field in form["body"]:
        assert field["type"] in {"markdown", "textarea", "input", "checkboxes"}
        assert set(field) <= {"type", "id", "attributes", "validations"}
        assert field["type"] != "markdown" or field["attributes"]["value"].strip()
    boxes = [box["label"] for box in fields[-1]["attributes"]["options"]]
    assert len(set(boxes)) == len(boxes) == 2
    chooser = yaml.safe_load((FORMS / "config.yml").read_text(encoding="utf-8"))
    assert set(chooser) == {"blank_issues_enabled", "contact_links"}
    assert all(set(link) == {"name", "url", "about"} for link in chooser["contact_links"])


def test_the_lab_is_where_the_security_policy_says() -> None:
    routes = (ROOT / "web" / "src" / "describe.ts").read_text(encoding="utf-8")
    form = (FORMS / "bypass.yml").read_text(encoding="utf-8")
    for text in (SECURITY, form):
        [page] = re.findall(r"https://devt-code\.github\.io/TrustLayer/replay/(#[\w/]+)", text)
        assert f'CUSTOM_ROUTE = "{page}"' in routes
    example = ROOT / "tests" / "bypass-report.json"
    asked = yaml.safe_load(example.read_text(encoding="utf-8"))
    fields = {name: asked[name] for name in asked if name not in {"version", "commit"}}
    assert set(fields) == set(CustomRequest.model_fields), "a report is a request to it"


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


def test_a_failed_check_shows_on_the_run_s_own_page() -> None:
    """GitHub shows a log only to someone who's signed in. A matcher it can't read fails the job,
    so these keep to the least its runner takes: an owner, and a pattern with a message."""
    path = ROOT / ".github" / "problem-matcher.json"
    patterns = []
    for matcher in json.loads(path.read_text(encoding="utf-8"))["problemMatcher"]:
        assert set(matcher) == {"owner", "pattern"}
        [pattern] = matcher["pattern"]
        assert set(pattern) == {"regexp", "message"} and pattern["message"] == 1
        patterns.append(re.compile(pattern["regexp"]))

    def shown(line: str) -> list[str]:
        return [match[1] for pattern in patterns if (match := pattern.search(line))]

    assert shown("  FAILED: 25 runs in 2 s: 25 answered") == ["25 runs in 2 s: 25 answered"]
    assert shown("smoke test failed: /healthz gave 502") == ["/healthz gave 502"]
    test = "tests/test_api.py::test_health - assert 1 == 2"
    assert shown(f"FAILED {test}") == shown(f"ERROR {test}") == [test]
    over = budgets.Check(budgets.BUDGETS[0], budgets.OVER, "2.40 ms", "over by 0.40 ms")
    *_, line = budgets.format_checks([over], enforce=True).splitlines()
    assert shown(line) == [line.removeprefix("FAILED: ")] and "2.40 ms" in line
    for fine in ("ok: 25 runs in 2 s", "1 failed, 9 passed in 2.50s", "ERROR: the demo's own log"):
        assert not shown(fine)
    says = {"abuse_demo": "'FAILED'}: {", "xss_demo": "'FAILED'}: {"}
    says |= dict.fromkeys(("smoke_demo", "smoke_installed"), "smoke test failed: {")
    for script, words in says.items():
        assert words in (ROOT / "scripts" / f"{script}.py").read_text(encoding="utf-8"), script

    jobs = {f"weekly {name}": job for name, job in WORKFLOWS["weekly"]["jobs"].items()}
    jobs |= {name: WORKFLOWS["ci"]["jobs"][name] for name in ("check", "package", "image", "demo")}
    for name, job in jobs.items():
        steps = job["steps"]
        [at] = [n for n, step in enumerate(steps) if "actions/checkout@" in step.get("uses", "")]
        matcher = {"run": 'echo "::add-matcher::.github/problem-matcher.json"'}
        assert steps[at + 1] == matcher, f"{name}: right after the file is there"


def test_ci_runs_every_test_on_the_installed_package_too() -> None:
    """The check job has the locked version of everything TrustLayer needs, a new user the
    newest. So the package job adds only the tests' own tools to its clean environment, at
    their locked versions, and never this checkout's source."""
    runs = [step.get("run", "") for step in WORKFLOWS["ci"]["jobs"]["package"]["steps"]]
    python = '"$RUNNER_TEMP/clean/bin/python"'
    export, choose, install, test = runs[-1].splitlines()
    assert export == "uv export --locked --only-group dev --only-group ml --no-hashes \\"
    chosen = re.fullmatch(r"  \| grep -E '\^\((\S+)\)==' > \"\$RUNNER_TEMP/tools\.txt\"", choose)
    assert install == f'uv pip install --python {python} -r "$RUNNER_TEMP/tools.txt"'
    assert test == f"{python} -m pytest"
    assert f"uv pip install --python {python} dist/*.whl" in runs[-3]
    assert runs[-2] == f"{python} scripts/smoke_installed.py"
    assert PYPROJECT["tool"]["pytest"]["ini_options"]["pythonpath"] == ["."], "src isn't on it"
    groups = PYPROJECT["dependency-groups"]
    needed = {re.split("[>=]", tool)[0] for tool in (*groups["dev"], *groups["ml"])}
    assert chosen and set(chosen[1].split("|")) == needed - {"ruff"}, "ruff runs no tests"


def test_the_release_workflow_publishes_the_tag_s_version_through_trusted_publishing() -> None:
    jobs = WORKFLOWS["release"]["jobs"]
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


def test_the_weekly_check_tries_the_release_as_a_new_user_gets_it() -> None:
    weekly = WORKFLOWS["weekly"]
    when = weekly[True]  # what YAML makes of the word "on"
    assert set(when) == {"schedule", "workflow_dispatch"}, "on its own, and by hand"
    [schedule] = when["schedule"]
    assert re.fullmatch(r"[1-9]\d? \d+ \* \* [0-6]", schedule["cron"]), "weekly, off the hour"
    assert weekly["permissions"] == {"contents": "read"}, "it changes nothing"

    package = weekly["jobs"]["package"]
    systems = package["strategy"]["matrix"]
    assert systems["os"] == ["ubuntu-latest", "macos-latest"], "CI only ever tries Linux"
    assert package["runs-on"] == "${{ matrix.os }}"
    assert PROJECT["requires-python"] == f">={systems['python'][0]}", "the oldest it supports"
    uv, install, checkout, _, smoke = package["steps"]
    assert uv["with"] == {"version": "latest", "enable-cache": False}
    # The release, by its name alone, before there's a checkout it could come from instead.
    python = '"$RUNNER_TEMP/clean/bin/python"'
    create, add, version, output = install["run"].splitlines()
    assert create == 'uv venv --python "${{ matrix.python }}" "$RUNNER_TEMP/clean"'
    assert add == f"uv pip install --python {python} {PROJECT['name']}"
    assert (
        version
        == """version="$("$RUNNER_TEMP/clean/bin/trustlayer" --version | cut -d ' ' -f 2)\""""
    )
    assert output == 'echo "version=$version" >> "$GITHUB_OUTPUT"'
    # Then that release's own smoke test: the one on main may expect what isn't out yet.
    assert checkout["with"] == {"ref": f"v${{{{ steps.{install['id']}.outputs.version }}}}"}
    assert smoke["run"] == f"{python} scripts/smoke_installed.py"


def test_the_weekly_check_looks_up_vulnerabilities_and_tries_the_demo() -> None:
    jobs = WORKFLOWS["weekly"]["jobs"]
    assert set(jobs) == {"package", "vulnerabilities", "demo"}
    assert jobs["vulnerabilities"]["steps"][-1]["run"] == "make vulnerabilities"
    assert jobs["demo"]["steps"][-1]["run"] == "make smoke-demo"
    deploy = WORKFLOWS["ci"]["jobs"]["demo"]["concurrency"]
    assert deploy["cancel-in-progress"], "a deploy takes over"
    assert jobs["demo"]["concurrency"] == {**deploy, "cancel-in-progress": False}, (
        "never the reverse"
    )
    # One known vulnerability has no fix yet. It's in a tool that nothing published contains.
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert re.search(r"^NO_FIX_YET := GHSA(-\w{4}){3}$", makefile, flags=re.M)
    groups = PYPROJECT["dependency-groups"]
    assert [name for name in groups if "lightgbm" in str(groups[name])] == ["challenger"]
    assert "lightgbm" not in str(PROJECT["dependencies"])
    assert "challenger" not in PYPROJECT["tool"]["uv"]["default-groups"]


def test_every_other_job_has_the_same_uv() -> None:
    """The version the lock file and the builds were made with. Only the weekly check of the
    published package takes the newest."""
    versions = {
        f"{workflow} {name}": (step["uses"], step["with"]["version"])
        for workflow, content in WORKFLOWS.items()
        for name, job in content["jobs"].items()
        for step in job["steps"]
        if step.get("uses", "").startswith("astral-sh/setup-uv@")
    }
    assert versions.pop("weekly package")[1] == "latest"
    assert len(versions) > 6 and len(set(versions.values())) == 1, versions
    image = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    [(_, pinned)] = set(versions.values())
    assert f"ghcr.io/astral-sh/uv:{pinned} " in image
