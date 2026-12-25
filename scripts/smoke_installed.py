"""Smoke-test an installed TrustLayer, the way a user would first run it.

    python scripts/smoke_installed.py

Run it with the Python of a fresh environment that has only the package installed, from
a wheel or from an index, never from this checkout: CI and `make package` do. It checks
that the installed package carries what the gateway needs (the policy presets, both
models and the test range), and that the gateway works end to end through a real child
process:

1. `trustlayer init --testrange` on a throwaway Claude Desktop config;
2. `trustlayer pin --scan` on the gateway config init wrote;
3. a real `trustlayer serve` over stdio: 13 tools listed, a normal read allowed, the
   protected `.env` blocked;
4. `trustlayer verify` finds one closed, intact chain;
5. `trustlayer undo` puts the config back byte for byte;
6. a real `trustlayer demo` answers its health check over HTTP.

Everything lives in a temporary folder, through $TRUSTLAYER_HOME; nothing touches a real
client. It exits non-zero at the first thing that's wrong.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from importlib import metadata, resources
from pathlib import Path


def check(condition: bool, what: str) -> None:
    if not condition:
        sys.exit(f"smoke test failed: {what}")
    print(f"ok: {what}")


def run(*args: str) -> subprocess.CompletedProcess[str]:
    """`trustlayer` with these arguments, from this environment."""
    return subprocess.run(
        [sys.executable, "-m", "trustlayer.cli", *args], capture_output=True, text=True, check=False
    )


def main() -> None:
    import trustlayer

    here = Path(trustlayer.__file__).resolve().parent
    check("site-packages" in str(here), f"trustlayer is the installed copy ({here})")
    check(trustlayer.__version__ == metadata.version("mcp-trustlayer"), "the versions agree")
    package = resources.files("trustlayer")
    for data in (
        "policies/default.yaml",
        "policies/strict.yaml",
        "models/injection.npz",
        "models/scorecard.json",
        "testrange/policy.yaml",
        "testrange/policy-marked.yaml",
    ):
        check(package.joinpath(data).is_file(), f"the package carries {data}")

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        os.environ["TRUSTLAYER_HOME"] = str(root / "home")
        desktop = root / "claude_desktop_config.json"
        desktop.write_text('{\n  "mcpServers": {}\n}\n', encoding="utf-8")
        original = desktop.read_bytes()
        target = ["--client", "claude-desktop", "--client-config", str(desktop)]

        done = run("init", *target, "--testrange", "--yes")
        check(done.returncode == 0, f"init --testrange works ({done.stderr.strip()[:200]})")
        gateway = root / "home" / "claude-desktop.json"
        entry = json.loads(desktop.read_text())["mcpServers"]["trustlayer"]
        check(entry["args"][-1] == str(gateway), "init points the client at the gateway config")

        pinned = run("pin", "--scan", "--config", str(gateway), "--yes")
        check("Pinned 13 tools" in pinned.stdout, "pin --scan pins the 13 test-range tools")

        asyncio.run(serve(entry["command"], entry["args"]))

        for _ in range(50):  # the gateway closes its chain as it stops; give it a moment
            verified = run("verify")
            if "intact, closed" in verified.stdout:
                break
            time.sleep(0.1)
        check(verified.returncode == 0, "verify finds the session's chain intact")
        check("intact, closed" in verified.stdout, "the gateway closed the session's chain")

        undone = run("undo", *target, "--yes")
        check(undone.returncode == 0, "undo works")
        check(desktop.read_bytes() == original, "undo puts the config back byte for byte")

    health = demo_health()
    check(health["ok"] is True and health["commit"] == "installed", "the demo service answers")
    print("The installed package works.")


def demo_health() -> dict[str, object]:
    """What a real `trustlayer demo` says about itself, started with whatever versions of its
    server this environment got."""
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    address = f"http://127.0.0.1:{port}/healthz"
    with tempfile.TemporaryDirectory() as folder, open(Path(folder, "log"), "w+") as log:
        child = subprocess.Popen(
            [sys.executable, "-m", "trustlayer.cli", "demo", "--port", str(port)],
            cwd=folder,
            env={**os.environ, "RENDER_GIT_COMMIT": "installed"},
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(150):  # half a minute: a busy runner is slow to start it
                if child.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(address, timeout=5) as answer:
                        return json.load(answer)
                except OSError:
                    time.sleep(0.2)
        finally:
            child.terminate()
            child.wait(timeout=30)
        log.seek(0)
        sys.exit(f"smoke test failed: the demo service didn't start\n{log.read()[-2000:]}")


async def serve(command: str, args: list[str]) -> None:
    """Start the gateway the way the client would, and use it."""
    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport

    # Not kept alive: leaving the client closes the gateway's input, as quitting a client does.
    transport = StdioTransport(command=command, args=args, env=dict(os.environ), keep_alive=False)
    async with Client(transport) as client:
        names = {tool.name for tool in await client.list_tools()}
        check(len(names) == 13 and "files_read_file" in names, "the gateway lists 13 tools")
        read = await client.call_tool("files_read_file", {"path": "notes/release.md"})
        check(not read.is_error, "a normal read goes through")
        blocked = await client.call_tool("files_read_file", {"path": ".env"}, raise_on_error=False)
        text = " ".join(getattr(block, "text", "") for block in blocked.content)
        check(blocked.is_error and text.startswith("TrustLayer blocked"), "reading .env is blocked")


if __name__ == "__main__":
    main()
