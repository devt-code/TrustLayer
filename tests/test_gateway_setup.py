"""`trustlayer init` and `trustlayer undo`, on temporary copies of the clients' configs.

Init moves every server TrustLayer can start into a gateway config, leaves remote servers
alone, and puts one `trustlayer` entry in the client's config. Undo puts the backup back
byte for byte. Neither ever prints a server's arguments or environment, which can hold
keys, and every copy they write is readable only by its owner.
"""

from __future__ import annotations

import json
import shutil
import stat
import sys
from pathlib import Path
from typing import Any

import pytest

from trustlayer import __version__
from trustlayer.cli import main
from trustlayer.gateway.config import ServerSpec, expand, load_config, load_pins
from trustlayer.gateway.server import upstream_client
from trustlayer.gateway.setup import (
    ENTRY,
    SetupError,
    apply,
    cli_command,
    plan_init,
    target_for,
)
from trustlayer.testrange import POLICY_FILE

SECRET = "tok-SECRET-123"
DESKTOP: dict[str, Any] = {
    "coworkUserFilesPath": "/somewhere",
    "preferences": {"theme": "dark"},
    "mcpServers": {
        "files": {"command": "npx", "args": ["-y", "server-filesystem", "/private/work"]},
        "my_notes": {"command": "uvx", "args": ["notes-mcp"], "env": {"NOTES_TOKEN": SECRET}},
        "remote": {"type": "http", "url": "https://mcp.example.com/mcp"},
    },
}
COMMAND = ["/opt/python", "-m", "trustlayer.cli"]


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    found = tmp_path / "home"
    monkeypatch.setenv("TRUSTLAYER_HOME", str(found))
    return found


def client_file(path: Path, data: Any, indent: int = 4) -> Path:
    """A client config written the way the client might: its own indentation, mode 600."""
    path.write_text(json.dumps(data, indent=indent) + "\n", encoding="utf-8")
    path.chmod(0o600)
    return path


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def desktop_args(path: Path, *more: str) -> list[str]:
    return ["--client", "claude-desktop", "--client-config", str(path), *more]


def test_init_moves_local_servers_behind_trustlayer_and_keeps_everything_else(
    tmp_path: Path, home: Path
) -> None:
    path = client_file(tmp_path / "claude_desktop_config.json", DESKTOP)
    original = path.read_bytes()
    plan = plan_init(target_for("claude-desktop", config=path), command=COMMAND)
    assert plan.moved == ["files", "my-notes"]
    assert plan.renamed == {"my_notes": "my-notes"}
    assert plan.left == {"remote": "a remote server; TrustLayer starts local servers only"}

    backup = apply(plan)
    after = json.loads(path.read_text())
    gateway = home / "claude-desktop.json"
    assert {k: v for k, v in after.items() if k != "mcpServers"} == {
        "coworkUserFilesPath": "/somewhere",
        "preferences": {"theme": "dark"},
    }
    assert after["mcpServers"] == {
        "remote": DESKTOP["mcpServers"]["remote"],
        ENTRY: {
            "command": "/opt/python",
            "args": ["-m", "trustlayer.cli", "serve", "--config", str(gateway)],
        },
    }
    servers = load_config(gateway).servers
    assert [spec.name for spec in servers] == ["files", "my-notes"]
    assert servers[1].env == {"NOTES_TOKEN": SECRET}
    assert backup is not None and backup.read_bytes() == original
    assert (mode(path), mode(gateway), mode(backup)) == (0o600, 0o600, 0o600)


def test_a_dry_run_writes_nothing_and_no_output_shows_a_secret(
    tmp_path: Path, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = client_file(tmp_path / "desktop.json", DESKTOP)
    original = path.read_bytes()
    assert main(["init", *desktop_args(path, "--dry-run")]) == 0
    shown = capsys.readouterr().out
    assert "Would change Claude Desktop's config" in shown
    assert "behind TrustLayer now: files, my-notes" in shown
    assert "renamed my_notes to my-notes" in shown
    assert "left as it is, and not protected: remote" in shown
    assert "Nothing was written (dry run)." in shown
    assert path.read_bytes() == original and not home.exists()
    assert main(["init", *desktop_args(path, "--yes")]) == 0
    done = capsys.readouterr().out
    assert done.startswith("Will change") and "dry run" not in done
    assert "Done. The old file is backed up at" in done
    shown += done
    assert SECRET not in shown and "/private/work" not in shown
    assert (
        "trustlayer pin --scan --config" in shown
        and "trustlayer undo --client claude-desktop" in shown
    )


def test_undo_puts_the_file_back_byte_for_byte(
    tmp_path: Path, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = client_file(tmp_path / "desktop.json", DESKTOP)
    original = path.read_bytes()
    assert main(["init", *desktop_args(path, "--yes")]) == 0
    assert path.read_bytes() != original
    assert main(["undo", *desktop_args(path, "--yes")]) == 0
    assert path.read_bytes() == original and mode(path) == 0o600
    assert "Restored" in capsys.readouterr().out
    assert main(["undo", *desktop_args(path, "--yes")]) == 2
    assert "nothing to undo" in capsys.readouterr().err


def test_undo_won_t_throw_away_later_changes_unless_forced(
    tmp_path: Path, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = client_file(tmp_path / "desktop.json", DESKTOP)
    original = path.read_bytes()
    assert main(["init", *desktop_args(path, "--yes")]) == 0
    later = json.loads(path.read_text())
    later["mcpServers"]["added-later"] = {"command": "node", "args": ["x.js"]}
    path.write_text(json.dumps(later), encoding="utf-8")
    assert main(["undo", *desktop_args(path, "--yes")]) == 2
    assert "changed since init" in capsys.readouterr().err
    assert main(["undo", *desktop_args(path, "--yes", "--force")]) == 0
    assert path.read_bytes() == original


def test_init_refuses_a_config_that_isn_t_json(
    tmp_path: Path, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "desktop.json"
    path.write_text('{"mcpServers": {', encoding="utf-8")
    assert main(["init", *desktop_args(path, "--yes")]) == 2
    assert "isn't valid JSON" in capsys.readouterr().err
    assert path.read_text() == '{"mcpServers": {' and not home.exists()


def test_running_init_again_moves_only_what_is_new(
    tmp_path: Path, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = client_file(tmp_path / "desktop.json", DESKTOP)
    target = target_for("claude-desktop", config=path)
    apply(plan_init(target, command=COMMAND))
    later = json.loads(path.read_text())
    later["mcpServers"]["calendar"] = {"command": "calendar-mcp"}
    path.write_text(json.dumps(later), encoding="utf-8")
    again = plan_init(target, command=COMMAND)
    assert again.moved == ["calendar"]
    apply(again)
    assert [s.name for s in load_config(home / "claude-desktop.json").servers] == [
        "files",
        "my-notes",
        "calendar",
    ]
    assert set(json.loads(path.read_text())["mcpServers"]) == {"remote", ENTRY}
    assert not plan_init(target, command=COMMAND).changes


def test_a_client_without_servers_needs_the_test_range(tmp_path: Path, home: Path) -> None:
    missing = tmp_path / "nowhere.json"
    target = target_for("claude-desktop", config=missing)
    with pytest.raises(SetupError, match="nothing to protect"):
        plan_init(target, command=COMMAND)
    plan = plan_init(target, command=COMMAND, testrange=True)
    assert apply(plan) is None, "there was no file to back up"
    config = load_config(home / "claude-desktop.json")
    assert [s.name for s in config.servers] == ["chat", "files", "issues", "mail", "weather", "web"]
    assert config.servers[0].args == ("-m", "trustlayer.gateway.testrange", "chat", "--demo")
    assert config.policy == str(POLICY_FILE)
    assert (
        main(["undo", "--client", "claude-desktop", "--client-config", str(missing), "--yes"]) == 0
    )
    assert not missing.exists(), "init created it, so undo removes it"


def test_claude_code_keeps_every_other_key_of_its_file(tmp_path: Path, home: Path) -> None:
    other = {f"key{n}": {"nested": [n, n + 1]} for n in range(30)}
    path = client_file(tmp_path / ".claude.json", {**other, "mcpServers": DESKTOP["mcpServers"]}, 2)
    target = target_for("claude-code", config=path)
    assert (
        target.name == "claude-code"
        and target.undo_command() == "trustlayer undo --client claude-code"
    )
    apply(plan_init(target, command=COMMAND))
    after = json.loads(path.read_text())
    assert {k: v for k, v in after.items() if k != "mcpServers"} == other
    assert set(after["mcpServers"]) == {"remote", ENTRY}
    assert (home / "claude-code.json").exists()


def test_claude_code_project_scope_writes_the_project_s_own_file(
    tmp_path: Path, home: Path
) -> None:
    project = tmp_path / "My App"
    project.mkdir()
    client_file(
        project / ".mcp.json", {"mcpServers": {"db": {"command": "db-mcp", "type": "stdio"}}}
    )
    target = target_for("claude-code", project=project)
    assert target.path == project.resolve() / ".mcp.json"
    assert target.name.startswith("claude-code-my-app-")
    assert target.undo_command() == (  # quoted, since "My App" holds a space
        f"trustlayer undo --client claude-code --project '{project.resolve()}'"
    )
    plan = plan_init(target, command=COMMAND)
    apply(plan)
    assert json.loads((project / ".mcp.json").read_text())["mcpServers"][ENTRY]["args"][-1] == str(
        plan.gateway
    )
    assert load_config(plan.gateway).servers[0].command == "db-mcp"
    assert "trust" in target.after, "after init, Claude Code asks to trust the new server"
    assert target.reload == (  # after undo there's nothing new to trust
        f"Start a new Claude Code session in {project.resolve()}, so it reads the config."
    )


def test_undo_takes_back_a_file_the_client_saved_again_in_its_own_order(
    tmp_path: Path, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Claude Desktop saves its config again when it starts: the same settings in another
    order, without the last newline. That's no change, so it needs no --force."""
    desktop = {**DESKTOP, "preferences": {"theme": "dark", "zoom": 1, "sidebar": True}}
    path = client_file(tmp_path / "desktop.json", desktop)
    original = path.read_bytes()
    assert main(["init", *desktop_args(path, "--yes")]) == 0
    saved = json.loads(path.read_text())
    saved["preferences"] = dict(reversed(saved["preferences"].items()))
    path.write_text(json.dumps(dict(reversed(saved.items())), indent=2), encoding="utf-8")
    assert main(["undo", *desktop_args(path, "--yes")]) == 0
    assert path.read_bytes() == original and mode(path) == 0o600
    assert "Restored" in capsys.readouterr().out


def test_undo_keeps_what_the_client_changed_elsewhere_in_its_file(
    tmp_path: Path, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Claude Code keeps its state in the same file as its servers. Undo puts back only
    the servers, and needs --force only when the servers changed too."""
    path = client_file(tmp_path / "desktop.json", DESKTOP)
    assert main(["init", *desktop_args(path, "--yes")]) == 0
    later = json.loads(path.read_text())
    later["preferences"]["theme"] = "light"
    later["numStartups"] = 7
    path.write_text(json.dumps(later), encoding="utf-8")
    assert main(["undo", *desktop_args(path, "--yes")]) == 0
    assert "Put back the servers" in capsys.readouterr().out
    assert json.loads(path.read_text()) == {
        **DESKTOP,
        "preferences": {"theme": "light"},
        "numStartups": 7,
    }
    assert mode(path) == 0o600

    assert main(["init", *desktop_args(path, "--yes")]) == 0
    later = json.loads(path.read_text())
    later["mcpServers"]["added-later"] = {"command": "node", "args": ["x.js"]}
    later["numStartups"] = 8
    path.write_text(json.dumps(later), encoding="utf-8")
    assert main(["undo", *desktop_args(path, "--yes")]) == 2
    assert "the servers in" in capsys.readouterr().err
    assert main(["undo", *desktop_args(path, "--yes", "--force")]) == 0
    after = json.loads(path.read_text())
    assert after["mcpServers"] == DESKTOP["mcpServers"] and after["numStartups"] == 8


def test_variables_expand_as_claude_code_expands_them() -> None:
    environ = {"TOKEN": "abc", "EMPTY": ""}
    assert expand("Bearer ${TOKEN}", environ) == "Bearer abc"
    assert expand("${MISSING:-fallback}", environ) == "fallback"
    assert expand("${EMPTY:-fallback}", environ) == "fallback"
    assert expand("${MISSING}", environ) == "${MISSING}", "left as written, as Claude Code does"
    spec = ServerSpec("api", "${TOOL_HOME}/bin/api", ("--key", "${TOKEN}"), {"AUTH": "${TOKEN}"})
    transport = upstream_client(
        spec, {"TOKEN": "abc", "TOOL_HOME": "/opt/api", "PATH": "/bin"}
    ).transport
    assert transport.command == "/opt/api/bin/api"
    assert transport.args == ["--key", "abc"]
    assert transport.env == {"TOKEN": "abc", "TOOL_HOME": "/opt/api", "PATH": "/bin", "AUTH": "abc"}


def test_pin_scan_lists_and_pins_what_the_servers_offer_now(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "gateway.json"
    config.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "files": {
                        "command": sys.executable,
                        "args": ["-m", "trustlayer.gateway.testrange", "files"],
                    },
                    "broken": {"command": str(tmp_path / "no-such-server")},
                },
                "pins": "pins.json",
            }
        ),
        encoding="utf-8",
    )
    assert main(["pin", "--scan", "--config", str(config), "--yes"]) == 0
    shown = capsys.readouterr().out
    assert "  files: 4 tools" in shown and "  broken: couldn't list its tools" in shown
    assert "Pinned 4 tools in" in shown
    assert sorted(load_pins(tmp_path / "pins.json")) == [
        "files.delete_file",
        "files.list_files",
        "files.read_file",
        "files.write_file",
    ]
    assert main(["pin", "--scan", "--config", str(config), "--yes"]) == 0
    assert "No new tools to pin." in capsys.readouterr().out
    assert main(["pin", "--scan", "--yes"]) == 2


def test_hints_name_the_command_that_runs_this_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A development install and uvx put no `trustlayer` on PATH, so a hint that said
    plain `trustlayer` would fail there: "command not found"."""
    bin_dir = tmp_path / "venv" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "python").touch()
    on_path: dict[str, str] = {}
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(sys, "executable", str(bin_dir / "python"))
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "venv"))
    monkeypatch.setattr(shutil, "which", lambda name, *args, **kwargs: on_path.get(name))
    assert cli_command() == "~/venv/bin/python -m trustlayer.cli", "no script: the module"
    (bin_dir / "trustlayer").touch()
    assert cli_command() == "~/venv/bin/trustlayer", "not on PATH: the script's own path"
    on_path["trustlayer"] = str(tmp_path / "other" / "bin" / "trustlayer")
    assert cli_command() == "~/venv/bin/trustlayer", "another copy on PATH isn't this one"
    on_path["trustlayer"] = str(bin_dir / "trustlayer")
    assert cli_command() == "trustlayer"
    monkeypatch.setattr(sys, "prefix", str(tmp_path / ".cache" / "uv" / "archive-v0" / "x1"))
    assert cli_command() == f"uvx mcp-trustlayer=={__version__}"
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "venv"))
    monkeypatch.setenv("HOME", str(tmp_path / "elsewhere"))
    del on_path["trustlayer"]
    assert cli_command() == str(bin_dir / "trustlayer"), "outside the home folder: in full"
