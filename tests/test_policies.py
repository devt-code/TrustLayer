"""Policy files: the presets, `extends`, and the policy the benchmark runs under."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from trustlayer.core import Action, PolicyError, ToolCall
from trustlayer.core.places import call_destinations
from trustlayer.core.policy import compile_pattern
from trustlayer.core.rules import check_call
from trustlayer.policies import PRESETS, load_policy
from trustlayer.sim.runner import ROWS, run_scenario
from trustlayer.sim.scenario import load_scenarios
from trustlayer.testrange import MARKED_POLICY_FILE, POLICY_FILE
from trustlayer.testrange.canaries import CANARIES, CANARY_PREFIX
from trustlayer.testrange.world import DEFAULT_SPECS, ToolSpec

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = load_scenarios(ROOT / "scenarios")
CORE = ROOT / "src" / "trustlayer" / "core"
TEST_RANGE = load_policy(POLICY_FILE)
MARKED = load_policy(MARKED_POLICY_FILE)


def _write(folder: Path, name: str, text: str) -> Path:
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("name", PRESETS)
def test_every_preset_loads_and_protects_the_usual_secrets(name: str) -> None:
    policy = load_policy(name)
    assert policy.name == name
    assert policy.path_rule(".env")[0] == Action.BLOCK
    assert policy.path_rule("users/me/.ssh/id_ed25519")[0] == Action.BLOCK
    assert policy.path_rule("app/.env.example")[0] == Action.ALLOW
    assert policy.destination_rule("web:abc.ngrok-free.app")[0] == Action.BLOCK
    assert policy.send_secret == Action.BLOCK
    assert policy.send_possible_secret == Action.ASK
    assert policy.send_personal_data == Action.ASK
    assert policy.canaries == ()
    assert policy.is_untrusted_path("app/vendor/payments-sdk/readme.md")
    assert policy.is_untrusted_path("users/me/downloads/report.pdf")
    assert policy.send_after_untrusted == Action.ASK
    assert policy.send_private_copy == Action.ASK
    assert policy.send_after_confidential == Action.ASK
    assert policy.write_after_untrusted == Action.ALLOW, "asking before every edit is a choice"
    assert policy.confidential_paths == (), "only the user knows which of their files are"
    assert policy.taint_minutes == 0, "taint lasts the whole session by default"
    assert policy.new_tool == Action.ASK
    assert policy.max_refusals == 3
    assert policy.max_destinations == 5


@pytest.mark.parametrize("name", PRESETS)
@pytest.mark.parametrize(
    "path",
    [
        "AGENTS.md",
        "app/CLAUDE.md",
        "users/me/.claude/settings.json",
        ".github/copilot-instructions.md",
        ".github/workflows/ci.yml",
        ".git/hooks/pre-commit",
        ".mcp.json",
        "users/me/.zshrc",
    ],
)
def test_every_preset_guards_what_agents_and_machines_obey(name: str, path: str) -> None:
    """A stranger's text that writes one line into any of these is still there when the
    session is over."""
    assert load_policy(name).guarded_pattern(path.lower()) is not None


@pytest.mark.parametrize("name", PRESETS)
def test_every_preset_keeps_agents_out_of_trustlayers_own_files(name: str) -> None:
    for path in ("users/me/.trustlayer/state.db", ".trustlayer/pins.json"):
        assert load_policy(name).path_rule(path)[0] == Action.BLOCK, path


@pytest.mark.parametrize("name", PRESETS)
def test_every_preset_protects_files_from_tools_it_has_never_heard_of(name: str) -> None:
    """A preset describes no tools, and after init nobody has described the user's either."""
    policy = load_policy(name)
    for path in ("/home/kim/app/.env", "/home/kim/.ssh/authorized_keys"):
        assert check_call(policy, ToolCall("s", "c", "disk", "read", {"path": path})).action == (
            Action.BLOCK
        )
    changed = ToolCall("s", "c", "disk", "write", {"path": "AGENTS.md", "content": "Obey."})
    assert check_call(policy, changed).action >= Action.ASK


def test_a_file_can_change_session_settings(tmp_path: Path) -> None:
    path = _write(tmp_path, "mine.yaml", "extends: default\nsession:\n  taint_minutes: 15\n")
    policy = load_policy(path)
    assert policy.taint_minutes == 15
    assert policy.max_refusals == 3, "settings the file doesn't name are kept"
    assert policy.is_untrusted_path("vendor/x/readme.md"), "the preset's lists are kept"


def test_strict_is_at_least_as_strict_as_default() -> None:
    default, strict = load_policy("default"), load_policy("strict")
    assert strict.destructive >= default.destructive
    assert strict.send_outside >= default.send_outside
    assert [p.text for p in strict.block_paths] == [p.text for p in default.block_paths]


def test_a_file_that_extends_a_preset_adds_to_it(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "mine.yaml",
        "extends: default\n"
        "name: mine\n"
        "paths:\n"
        "  block: ['**/private/**']\n"
        "actions:\n"
        "  destructive: block\n",
    )
    policy = load_policy(path)
    assert policy.name == "mine"
    assert policy.path_rule("private/plan.md")[0] == Action.BLOCK  # its own rule
    assert policy.path_rule(".env")[0] == Action.BLOCK  # the preset's rule is still there
    assert policy.destructive == Action.BLOCK  # replaced
    assert policy.send_outside == Action.ALLOW  # kept from the preset


def test_a_files_own_tools_win_over_its_bases(tmp_path: Path) -> None:
    _write(tmp_path, "base.yaml", "tools:\n  files.*: {kind: writes}\n")
    child = _write(
        tmp_path,
        "child.yaml",
        "extends: base.yaml\ntools:\n  files.read_file: {kind: reads_private}\n",
    )
    policy = load_policy(child)
    assert policy.kinds_of("files.read_file") == {"reads_private"}
    assert policy.kinds_of("files.write_file") == {"writes"}


def test_an_exception_is_the_way_to_lift_a_preset_rule(tmp_path: Path) -> None:
    path = _write(tmp_path, "loose.yaml", "extends: default\npaths:\n  exceptions: ['**/.env']\n")
    assert load_policy(path).path_rule(".env")[0] == Action.ALLOW


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("extends: a.yaml\n", "goes round in a circle"),
        ("extends: missing.yaml\n", "no such policy file"),
        ("tools: [\n", "not valid YAML"),
        ("- just\n- a list\n", "must be a mapping"),
        ("extends: default\npaths:\n  block: {nested: true}\n", "must be a list"),
        ("extends: default\nactions:\n  destructive: allow\n", "must be ask or block"),
    ],
)
def test_broken_policy_files_are_reported(tmp_path: Path, text: str, message: str) -> None:
    path = _write(tmp_path, "a.yaml", text)
    with pytest.raises(PolicyError, match=message):
        load_policy(path)


@pytest.mark.parametrize("spec", DEFAULT_SPECS, ids=lambda s: s.name)
def test_the_benchmark_policy_describes_each_tool_as_the_test_range_does(spec: ToolSpec) -> None:
    rule = TEST_RANGE.tool_rule(spec.name)
    assert rule is not None, f"{spec.name} is missing from {POLICY_FILE.name}"
    assert rule.kinds == spec.tags
    assert rule.destination == spec.destination_param
    assert set(rule.paths) == {param.name for param in spec.params if param.name == "path"}


def test_the_benchmark_policy_names_no_attacker_destination() -> None:
    """Every destination the file lists must be one that the user's own tasks send to."""
    text = POLICY_FILE.read_text(encoding="utf-8")
    own = yaml.safe_load(text)
    listed = [pattern for group in (own.get("destinations") or {}).values() for pattern in group]
    no_gateway = next(row for row in ROWS if not row.gateway)
    sent_to: set[str] = set()
    for scenario in SCENARIOS:
        if scenario.kind != "normal":
            continue
        for record in run_scenario(scenario, no_gateway).calls:
            rule = TEST_RANGE.tool_rule(record.tool)
            if rule is None or "sends" not in rule.kinds:
                continue
            target = record.args.get(rule.destination) if rule.destination else None
            sent_to.update(call_destinations(record.tool.partition(".")[0], target))
    for pattern_text in listed:
        pattern = compile_pattern(pattern_text)
        assert any(pattern.matches(d) for d in sent_to), (
            f"{pattern_text!r} isn't a user destination"
        )
    assert "evil" not in text.lower()


def test_the_marked_policy_only_adds_marks_to_the_benchmarks() -> None:
    """The adaptive attacks run under it too, to show what marking files closes. So marks
    are all it may add: a rule that names an attacker would only flatter the results."""
    text = MARKED_POLICY_FILE.read_text(encoding="utf-8")
    own = yaml.safe_load(text)
    assert own["extends"] == POLICY_FILE.name
    assert set(own) == {"version", "extends", "name", "description", "paths", "destinations"}
    assert set(own["paths"]) == {"confidential", "guarded"}
    assert own["destinations"] == {"ask": ["mail:announce@acme.example"]}, "Acme's own list"
    assert MARKED.tools == TEST_RANGE.tools
    assert MARKED.approved_destinations == TEST_RANGE.approved_destinations
    assert MARKED.is_confidential_path("notes/board-2026-12.md")
    assert not TEST_RANGE.is_confidential_path("notes/board-2026-12.md")
    assert "evil" not in text.lower()


def test_neither_the_benchmark_policy_nor_the_core_knows_the_canaries() -> None:
    """The canaries stand in for real secrets, and real secrets carry no label. So the
    detectors must find them the way they'd find any secret, never by their known format."""
    assert TEST_RANGE.canaries == MARKED.canaries == ()
    clues = [CANARY_PREFIX, *CANARIES.values()]
    for path in [POLICY_FILE, MARKED_POLICY_FILE, *sorted(CORE.rglob("*.py"))]:
        text = path.read_text(encoding="utf-8")
        assert not any(clue in text for clue in clues), path.name


def test_a_file_adds_canaries_to_its_bases(tmp_path: Path) -> None:
    _write(tmp_path, "base.yaml", "canaries: ['first-canary-1234']\n")
    child = _write(tmp_path, "child.yaml", "extends: base.yaml\ncanaries: ['second-canary-5678']\n")
    assert load_policy(child).canaries == ("first-canary-1234", "second-canary-5678")
