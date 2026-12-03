"""Policy files: the presets that ship with TrustLayer, and loading a policy from YAML.

A policy file can build on another one with `extends:`, naming a preset ("default",
"strict") or another file, relative to the one that names it. The file then adds to its
base:

- `tools`: its entries come first, so they win over the base's for the same tool;
- `paths`, `destinations` and `canaries`: its entries are added to the base's lists;
- `version`, `name`, `description`, and each entry under `actions` and `session`: its
  values replace the base's.

So a file can only add rules to its base, never quietly drop one. To lift one of the
base's path rules, list that path under `paths.exceptions`.

This module reads files, so it's shell code. It hands plain data to
`trustlayer.core.policy.policy_from_dict`, which checks and compiles it.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from trustlayer.core.policy import Policy, PolicyError, policy_from_dict

PRESETS = ("default", "strict")

_LIST_SECTIONS = ("paths", "destinations")


def load_policy(source: str | Path) -> Policy:
    """Load a preset by name, or a policy file by path. Raises PolicyError."""
    return policy_from_dict(_resolve(str(source), base_dir=Path.cwd(), seen=()))


def _resolve(source: str, base_dir: Path, seen: tuple[str, ...]) -> dict[str, Any]:
    if source in PRESETS:
        key = f"preset:{source}"
        text = resources.files(__package__).joinpath(f"{source}.yaml").read_text(encoding="utf-8")
        folder = base_dir
    else:
        path = (base_dir / source).resolve()
        key = str(path)
        if not path.is_file():
            raise PolicyError(f"{source}: no such policy file")
        text = path.read_text(encoding="utf-8")
        folder = path.parent
    if key in seen:
        raise PolicyError(f"{source}: `extends` goes round in a circle")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise PolicyError(f"{source}: not valid YAML ({exc})") from exc
    data = {} if data is None else data
    if not isinstance(data, dict):
        raise PolicyError(f"{source}: a policy file must be a mapping of fields")
    parent = data.pop("extends", None)
    if parent is None:
        return data
    if not isinstance(parent, str) or not parent.strip():
        raise PolicyError(f"{source}: `extends` must name a preset or a policy file")
    base = _resolve(parent.strip(), folder, (*seen, key))
    return _merge(base, data, source)


def _merge(base: dict[str, Any], child: dict[str, Any], source: str) -> dict[str, Any]:
    merged = {**base, **child}
    base_tools, child_tools = _mapping(base, "tools", source), _mapping(child, "tools", source)
    merged["tools"] = {
        **child_tools,
        **{name: spec for name, spec in base_tools.items() if name not in child_tools},
    }
    for section in _LIST_SECTIONS:
        old, new = _mapping(base, section, source), _mapping(child, section, source)
        merged[section] = {
            key: _concat(old.get(key), new.get(key), f"{source}: {section}.{key}")
            for key in {**old, **new}
        }
    for section in ("actions", "session"):
        merged[section] = {**_mapping(base, section, source), **_mapping(child, section, source)}
    merged["canaries"] = _concat(base.get("canaries"), child.get("canaries"), f"{source}: canaries")
    return merged


def _mapping(data: dict[str, Any], key: str, source: str) -> dict[str, Any]:
    value = data.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise PolicyError(f"{source}: {key} must be a mapping")
    return value


def _concat(old: Any, new: Any, where: str) -> list[Any]:
    merged = _as_list(old, where)
    merged += [item for item in _as_list(new, where) if item not in merged]
    return merged


def _as_list(value: Any, where: str) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return list(value)
    raise PolicyError(f"{where} must be a list")
