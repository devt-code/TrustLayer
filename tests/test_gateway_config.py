"""The gateway's config and pins files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from trustlayer.core.events import ToolDefinition
from trustlayer.gateway.config import (
    ConfigError,
    ServerSpec,
    config_from_dict,
    load_config,
    load_pins,
    write_pins,
)


def write(path: Path, data: Any) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_a_config_in_claude_s_shape_loads(tmp_path: Path) -> None:
    path = write(
        tmp_path / "gateway.json",
        {
            "mcpServers": {
                "files": {"command": "npx", "args": ["-y", "server-files", "/work"]},
                "notes-2": {
                    "command": "uvx",
                    "args": ["notes"],
                    "env": {"DIR": "/n"},
                    "cwd": "/tmp",
                },
            },
            "pins": "pins.json",
        },
    )
    config = load_config(path)
    assert config.servers == (
        ServerSpec("files", "npx", ("-y", "server-files", "/work")),
        ServerSpec("notes-2", "uvx", ("notes",), {"DIR": "/n"}, "/tmp"),
    )
    assert config.policy == "default"
    assert config.pins == (tmp_path / "pins.json").resolve()


def test_a_policy_file_is_read_from_the_config_s_folder(tmp_path: Path) -> None:
    assert config_from_dict({"policy": "strict"}, tmp_path).policy == "strict"
    found = config_from_dict({"policy": "mine.yaml"}, tmp_path).policy
    assert found == str((tmp_path / "mine.yaml").resolve())


@pytest.mark.parametrize("name", ["my_server", "", "-files", "a" * 33, "files.v2", "ünicode"])
def test_server_names_that_would_be_ambiguous_in_tool_names_are_refused(name: str) -> None:
    with pytest.raises(ConfigError, match="server name"):
        config_from_dict({"mcpServers": {name: {"command": "x"}}}, Path("."))


@pytest.mark.parametrize(
    ("entry", "complaint"),
    [
        ({}, "needs a command"),
        ({"command": ""}, "needs a command"),
        ({"type": "http", "url": "https://x.example/mcp"}, "unknown keys url"),
        ({"type": "http", "command": "x"}, "only servers started with a command"),
        ({"command": "x", "args": "--flag"}, "args must be a list"),
        ({"command": "x", "env": {"PORT": 8080}}, "env must map names to text"),
        ({"command": "x", "disabled": True}, "unknown keys disabled"),
        ("npx server", "must be an object"),
    ],
)
def test_entries_that_cant_be_started_are_refused(entry: Any, complaint: str) -> None:
    with pytest.raises(ConfigError, match=complaint):
        config_from_dict({"mcpServers": {"files": entry}}, Path("."))


def test_a_config_that_isn_t_one_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="unknown keys in the config: servers"):
        config_from_dict({"servers": {}}, tmp_path)
    with pytest.raises(ConfigError, match="must be a JSON object"):
        config_from_dict([], tmp_path)
    broken = tmp_path / "broken.json"
    broken.write_text('{"mcpServers": {', encoding="utf-8")
    with pytest.raises(ConfigError, match=r"isn't valid JSON \(line 1, column 17\)"):
        load_config(broken)
    with pytest.raises(ConfigError, match="config file not found"):
        load_config(tmp_path / "missing.json")


def test_pins_survive_a_round_trip_and_are_written_sorted(tmp_path: Path) -> None:
    tools = {
        "mail.send_email": ToolDefinition("mail", "send_email", "Send.", {"type": "object"}),
        "files.read_file": ToolDefinition("files", "read_file", "Read.", {"type": "object"}),
    }
    path = write_pins(tmp_path / "pins.json", tools)
    assert load_pins(path) == tools
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["version"] == 1
    assert [tool["tool"] for tool in written["tools"]] == ["read_file", "send_email"]


@pytest.mark.parametrize(
    ("data", "complaint"),
    [
        ({"version": 2, "tools": []}, "version 1"),
        ({"version": 1}, "list of tools"),
        ({"version": 1, "tools": ["files.read_file"]}, "must be an object"),
        ({"version": 1, "tools": [{"tool": "read_file"}]}, "server must be non-empty text"),
        ({"version": 1, "tools": [{"server": "f", "tool": "t", "input_schema": []}]}, "an object"),
    ],
)
def test_pins_that_can_t_be_trusted_are_refused(tmp_path: Path, data: Any, complaint: str) -> None:
    with pytest.raises(ConfigError, match=complaint):
        load_pins(write(tmp_path / "pins.json", data))
