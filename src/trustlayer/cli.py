"""The `trustlayer` command.

trustlayer eval    run every scenario and write the results file
trustlayer site    build the static results page from the results file
trustlayer serve   run the MCP gateway over standard input and output, for a client to start
trustlayer log     show the latest records in the gateway's audit log
trustlayer verify  check every session's chain in the audit log: exit 1 if one is broken
trustlayer approve approve a call TrustLayer is holding for you, or list the held calls
trustlayer decline decline a call TrustLayer is holding for you
trustlayer sessions list the gateway's sessions: running or not, clean or tainted
trustlayer reset   make running sessions forget their taint, at their next call
trustlayer pins    list the tools the gateway has seen, and how each stands
trustlayer pin     approve tools as the gateway last saw them, or as a scan finds them
trustlayer init    put TrustLayer in front of Claude Desktop's or Claude Code's MCP servers
trustlayer undo    put the client's config back as it was before init
trustlayer demo    run the demo service: the API behind the live demo
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from trustlayer import __version__
from trustlayer.core import PolicyError
from trustlayer.eval import budgets as budget_checks
from trustlayer.eval.adaptive import evaluate_adaptive, format_adaptive
from trustlayer.eval.report import evaluate, format_summary, write_results
from trustlayer.eval.site import build_site, read_judge_report, read_reports
from trustlayer.gateway.setup import CLIENTS
from trustlayer.policies import load_policy
from trustlayer.sim.judging import VERDICTS, Replay
from trustlayer.sim.scenario import ScenarioError, load_adaptive, load_scenarios
from trustlayer.testrange import MARKED_POLICY_FILE, POLICY_FILE


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="trustlayer", description="A security gateway for AI agents that use MCP tools."
    )
    parser.add_argument("--version", action="version", version=f"trustlayer {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    run_eval = commands.add_parser("eval", help="run every scenario and write the results file")
    run_eval.add_argument("--scenarios", default="scenarios", help="folder of scenario files")
    run_eval.add_argument(
        "--policy",
        default=str(POLICY_FILE),
        help="a policy file, or a preset name (default: the test range's policy)",
    )
    run_eval.add_argument("--out", default="results/results.json", help="results file to write")
    run_eval.add_argument(
        "--verdicts",
        help="recorded Gemma verdicts to replay (default: judge-verdicts.jsonl in the scenarios folder)",
    )

    site = commands.add_parser("site", help="build the static results page")
    site.add_argument("--results", default="results/results.json", help="results file to read")
    site.add_argument("--out", default="_site", help="folder to write the page into")
    site.add_argument(
        "--reports", default="ml/reports", help="folder of model reports for the Classic ML section"
    )

    budgets = commands.add_parser(
        "budgets", help="check the results against the plan's latency and prompt budgets"
    )
    budgets.add_argument("--results", default="results/results.json", help="results file to read")
    budgets.add_argument(
        "--enforce", action="store_true", help="exit 1 when a budget the eval measures is over"
    )

    serve = commands.add_parser(
        "serve", help="run the MCP gateway over standard input and output, for a client to start"
    )
    serve.add_argument("--config", required=True, help="the gateway's config file (JSON)")

    db_help = "the audit log (default: ~/.trustlayer/audit.db, or under $TRUSTLAYER_HOME)"
    log = commands.add_parser("log", help="show the latest records in the gateway's audit log")
    log.add_argument("--db", help=db_help)
    log.add_argument("--session", help="only this session's records")
    log.add_argument("--limit", type=int, default=20, help="how many records (default: 20)")
    verify = commands.add_parser(
        "verify", help="check every session's chain in the audit log: exit 1 if one is broken"
    )
    verify.add_argument("--db", help=db_help)

    state_help = "TrustLayer's state (default: ~/.trustlayer/state.db, or under $TRUSTLAYER_HOME)"
    approve = commands.add_parser(
        "approve", help="approve a call TrustLayer is holding for you, or list the held calls"
    )
    approve.add_argument("code", nargs="?", help="the code from the agent; leave out to list")
    approve.add_argument(
        "--remember",
        action="store_true",
        help="also approve the same destination or tool for the rest of the session",
    )
    approve.add_argument("--yes", action="store_true", help="approve without asking first")
    approve.add_argument("--state", help=state_help)
    decline = commands.add_parser("decline", help="decline a call TrustLayer is holding for you")
    decline.add_argument("code", help="the code from the agent")
    decline.add_argument("--state", help=state_help)

    sessions = commands.add_parser(
        "sessions", help="list the gateway's sessions: running or not, clean or tainted"
    )
    sessions.add_argument("--state", help=state_help)
    reset = commands.add_parser(
        "reset", help="make running sessions forget their taint, at their next call"
    )
    reset.add_argument("--session", help="only this session (default: every running one)")
    reset.add_argument("--state", help=state_help)
    pins = commands.add_parser(
        "pins", help="list the tools the gateway has seen, and how each stands"
    )
    pins.add_argument("--state", help=state_help)
    pin = commands.add_parser("pin", help="approve tools as the gateway last saw them")
    pin.add_argument("names", nargs="*", help="the tools to pin, like files.read_file")
    pin.add_argument("--new", action="store_true", help="pin every new tool, but no changed ones")
    pin.add_argument("--yes", action="store_true", help="pin without asking first")
    pin.add_argument(
        "--scan",
        action="store_true",
        help="start the config's servers and list their tools now, instead of using what "
        "the gateway saw (needs --config); without names, pins every new tool found",
    )
    pin.add_argument("--config", help="a gateway config: its servers, and its pins file")
    pin.add_argument(
        "--pins", help="the pins file (default: the config's, or ~/.trustlayer/pins.json)"
    )
    pin.add_argument("--state", help=state_help)

    init = commands.add_parser(
        "init", help="put TrustLayer in front of Claude Desktop's or Claude Code's MCP servers"
    )
    undo = commands.add_parser("undo", help="put the client's config back as it was before init")
    for command in (init, undo):
        command.add_argument("--client", required=True, choices=CLIENTS)
        command.add_argument(
            "--project", help="claude-code only: a project's .mcp.json instead of your own servers"
        )
        command.add_argument("--client-config", help="the client's config, if it's elsewhere")
        command.add_argument("--yes", action="store_true", help="go ahead without asking first")
    init.add_argument(
        "--dry-run", action="store_true", help="say what would change, change nothing"
    )
    init.add_argument(
        "--testrange", action="store_true", help="add the test range's fake servers too, to try it"
    )
    undo.add_argument("--force", action="store_true", help="undo even if the file changed since")

    demo = commands.add_parser("demo", help="run the demo service: the API behind the live demo")
    demo.add_argument(
        "--host",
        default="127.0.0.1",
        help="the address to listen on (default: 127.0.0.1; a container needs 0.0.0.0)",
    )
    demo.add_argument("--port", type=int, help="the port (default: $PORT, or 8000)")

    args = parser.parse_args(argv)
    if args.command == "eval":
        return _eval(args.scenarios, args.policy, args.out, args.verdicts)
    if args.command == "serve":
        return _serve(args.config)
    if args.command == "log":
        return _log(args.db, args.session, args.limit)
    if args.command == "verify":
        return _verify(args.db)
    if args.command == "approve":
        return _approve(args.code, remember=args.remember, yes=args.yes, state=args.state)
    if args.command == "decline":
        return _decline(args.code, state=args.state)
    if args.command == "sessions":
        return _sessions(args.state)
    if args.command == "reset":
        return _reset(args.session, args.state)
    if args.command == "pins":
        return _pins(args.state)
    if args.command == "pin":
        return _pin(
            args.names,
            new=args.new or (args.scan and not args.names),
            yes=args.yes,
            scan=args.scan,
            config=args.config,
            pins=args.pins,
            state=args.state,
        )
    if args.command in ("init", "undo"):
        target = _target(args.client, args.project, args.client_config)
        if target is None:
            return 2
        if args.command == "init":
            return _init(target, dry_run=args.dry_run, testrange=args.testrange, yes=args.yes)
        return _undo(target, force=args.force, yes=args.yes)
    if args.command == "demo":
        return _demo(args.host, args.port)
    if args.command == "budgets":
        return _budgets(args.results, enforce=args.enforce)
    return _site(args.results, args.out, args.reports)


def _eval(scenarios_dir: str, policy_source: str, out: str, verdicts: str | None = None) -> int:
    try:
        scenarios = load_scenarios(scenarios_dir)
        attacks = load_adaptive(scenarios_dir)
        policy = load_policy(policy_source)
        marked = load_policy(MARKED_POLICY_FILE)
        judging = Replay.from_file(Path(verdicts or Path(scenarios_dir) / VERDICTS))
    except (ScenarioError, PolicyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    results = evaluate(scenarios, policy=policy, judging=judging)
    if attacks:
        results["adaptive"] = evaluate_adaptive(
            attacks, scenarios, policy=policy, marked=marked, judging=judging
        )
    path = write_results(results, out)
    print(format_summary(results))
    if attacks:
        print("\n" + format_adaptive(results["adaptive"]))
    print(f"\nWrote {path}")
    return 0


def _serve(config_path: str) -> int:
    # Imported here, so the other commands never load FastMCP. Standard output carries the
    # protocol, so problems go to standard error, which clients keep in their logs.
    from trustlayer.gateway.auditlog import AuditLogError
    from trustlayer.gateway.config import ConfigError, load_config
    from trustlayer.gateway.server import serve

    try:
        serve(load_config(config_path))
    except (AuditLogError, ConfigError, PolicyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _demo(host: str, port: int | None) -> int:
    # Imported here, so the other commands never load FastAPI or uvicorn.
    from trustlayer.api import default_port, serve

    if port is None:
        try:
            port = default_port()
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    serve(host=host, port=port)
    return 0


def _running_sessions() -> frozenset[str]:
    """The sessions whose gateway is still running, if TrustLayer's state says so."""
    from trustlayer.gateway.state import StateStore, default_path

    if not default_path().exists():
        return frozenset()
    try:
        store = StateStore(default_path())
        running = frozenset(info.session_id for info in store.sessions() if info.running)
        store.close()
    except Exception:  # the state only adds a word to the report; verify works without it
        return frozenset()
    return running


def _log(db: str | None, session: str | None, limit: int) -> int:
    from trustlayer.gateway.auditlog import AuditLogError, default_path, format_records, read_latest

    try:
        records = read_latest(db or default_path(), limit=limit, session=session)
    except AuditLogError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_records(records) if records else "No records yet.")
    return 0


def _verify(db: str | None) -> int:
    from trustlayer.gateway.auditlog import AuditLogError, default_path, format_reports, verify

    try:
        reports = verify(db or default_path())
    except AuditLogError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_reports(reports, _running_sessions()))
    return 1 if any(report.broken is not None for report in reports) else 0


def _approve(code: str | None, *, remember: bool, yes: bool, state: str | None) -> int:
    from trustlayer.gateway.state import StateError, StateStore, default_path, format_hold

    try:
        store = StateStore(state or default_path())
    except StateError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        if code is None:
            waiting = store.waiting()
            shown = "\n\n".join(format_hold(hold, store.now()) for hold in waiting)
            print(shown or "No calls are waiting for approval.")
            return 0
        hold = store.get(code)
        if hold is None:
            raise StateError(f"no held call has the code {code.strip().upper()}")
        print(format_hold(hold, store.now()))
        if not yes and not _confirm(remember):
            print("Not approved.")
            return 1
        hold = store.answer(code, approved=True, remember=remember)
    except StateError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        store.close()
    after = ", and later calls like it stop asking for the rest of the session" if remember else ""
    print(f"Approved {hold.code}. Ask the agent to try the same call again: it runs once{after}.")
    return 0


def _confirm(remember: bool) -> bool:
    question = "for the rest of the session" if remember else "once"
    return _ask_yes(f"Approve this call {question}?")


def _decline(code: str, *, state: str | None) -> int:
    from trustlayer.gateway.state import StateError, StateStore, default_path

    try:
        store = StateStore(state or default_path())
        try:
            hold = store.answer(code, approved=False)
        finally:
            store.close()
    except StateError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"Declined {hold.code}. If the agent tries the same call again, it gets a no.")
    return 0


def _open_state(state: str | None) -> Any:
    from trustlayer.gateway.state import StateStore, default_path

    return StateStore(state or default_path())


def _sessions(state: str | None) -> int:
    from trustlayer.gateway.state import StateError, format_sessions

    try:
        store = _open_state(state)
    except StateError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_sessions(store.sessions(), store.now()))
    store.close()
    return 0


def _reset(session: str | None, state: str | None) -> int:
    from trustlayer.gateway.state import EVERY_SESSION, StateError

    try:
        store = _open_state(state)
    except StateError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    known = store.sessions()
    if session is not None and session not in {info.session_id for info in known}:
        print(f"error: no session {session}; `trustlayer sessions` lists them", file=sys.stderr)
        store.close()
        return 2
    store.request_reset(session or EVERY_SESSION)
    store.close()
    running = [info for info in known if info.running and session in (None, info.session_id)]
    if not running:
        print("No session is running. New sessions start clean anyway.")
        return 0
    for info in running:
        was = f"tainted by {', '.join(info.tainted_by)}" if info.tainted_by else "clean already"
        print(f"{info.session_id}: forgets its taint at its next call ({was}).")
    return 0


def _pins(state: str | None) -> int:
    from trustlayer.gateway.state import StateError, format_tools

    try:
        store = _open_state(state)
    except StateError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_tools(store.seen_tools()))
    store.close()
    return 0


def _pin(
    names: Sequence[str],
    *,
    new: bool,
    yes: bool,
    scan: bool,
    config: str | None,
    pins: str | None,
    state: str | None,
) -> int:
    from trustlayer.core.events import ToolDefinition
    from trustlayer.gateway.config import (
        ConfigError,
        default_pins_path,
        load_config,
        load_pins,
        write_pins,
    )
    from trustlayer.gateway.state import StateError

    if not names and not new:
        print("error: name the tools to pin, or use --new for every new one", file=sys.stderr)
        return 2
    if scan and not config:
        print(
            "error: --scan needs --config, the gateway config to start servers from",
            file=sys.stderr,
        )
        return 2
    try:
        gateway = load_config(config) if config else None
        path = (
            Path(pins).expanduser() if pins else (gateway and gateway.pins) or default_pins_path()
        )
        approved = load_pins(path) if path.exists() else {}
        if scan:
            seen = _scanned(gateway, approved)  # type: ignore[arg-type]
        else:
            store = _open_state(state)
            seen = {tool.name: tool for tool in store.seen_tools()}
            store.close()
    except (ConfigError, StateError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    chosen = []
    for name in names:
        full = name if "." in name else name.replace("_", ".", 1)  # files_read_file works too
        if full not in seen:
            print(f"error: the gateway hasn't seen a tool called {full}", file=sys.stderr)
            return 2
        chosen.append(seen[full])
    if new:
        chosen += [tool for tool in seen.values() if tool.standing == "new" and tool not in chosen]
    if not chosen:
        print("No new tools to pin.")
        return 0
    for tool in chosen:
        print(f"{tool.name}  ({tool.standing})")
        if tool.standing == "changed" and tool.pinned_description is not None:
            print(f"  approved: {tool.pinned_description}")
            print(f"  now:      {tool.description}")
        else:
            print(f"  {tool.description}")
    if not yes and not _ask_yes(f"Pin {'this tool' if len(chosen) == 1 else 'these tools'}?"):
        print("Nothing pinned.")
        return 1
    for tool in chosen:
        approved[tool.name] = ToolDefinition(
            tool.server, tool.tool, tool.description, tool.input_schema
        )
    write_pins(path, approved)
    count = f"{len(chosen)} tool{'' if len(chosen) == 1 else 's'}"
    print(f"Pinned {count} in {path}. Running gateways use the new pins from their next call.")
    return 0


def _scanned(gateway: Any, approved: Any) -> dict[str, Any]:
    """Every tool the config's servers list right now, each with its standing against the
    pins, as `trustlayer pin` uses the tools the gateway saw."""
    import asyncio

    from trustlayer.core.pinning import definition_hash
    from trustlayer.gateway.server import scan_tools
    from trustlayer.gateway.state import SeenTool

    print(f"Listing the tools of {len(gateway.servers)} servers...")
    tools, problems = asyncio.run(scan_tools(gateway))
    for spec in gateway.servers:
        if spec.name in problems:
            print(f"  {spec.name}: couldn't list its tools ({problems[spec.name]})")
        else:
            count = sum(tool.server == spec.name for tool in tools)
            print(f"  {spec.name}: {count} tool{'' if count == 1 else 's'}")
    found = {}
    for tool in tools:
        pin = approved.get(tool.name)
        if pin is None:
            standing = "new"
        elif definition_hash(pin) == definition_hash(tool):
            standing = "pinned"
        else:
            standing = "changed"
        found[tool.name] = SeenTool(
            name=tool.name,
            server=tool.server,
            tool=tool.tool,
            description=tool.description,
            input_schema=dict(tool.input_schema),
            standing=standing,
            pinned_description=pin.description if standing == "changed" and pin else None,
            seen=0.0,
            session_id="scan",
        )
    return found


def _target(client: str, project: str | None, client_config: str | None) -> Any:
    from trustlayer.gateway.setup import SetupError, target_for

    if project is not None and client != "claude-code":
        print("error: --project is for claude-code only", file=sys.stderr)
        return None
    try:
        return target_for(
            client,
            project=Path(project) if project else None,
            config=Path(client_config).expanduser() if client_config else None,
        )
    except SetupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return None


def _init(target: Any, *, dry_run: bool, testrange: bool, yes: bool) -> int:
    from trustlayer.gateway.setup import SetupError, apply, cli_command, format_plan, plan_init

    try:
        plan = plan_init(target, testrange=testrange)
    except SetupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not plan.changes:
        print(f"{target.label} already goes through TrustLayer; nothing to change.")
        return 0
    print(format_plan(plan, dry_run=dry_run))
    if dry_run:
        return 0
    if target.name == "claude-code":
        print("Claude Code rewrites this file while it runs: quit every Claude Code session first.")
    if not yes and not _ask_yes("Go ahead?"):
        print("Nothing changed.")
        return 1
    try:
        backup = apply(plan)
    except (OSError, SetupError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        f"Done. The old file is backed up at {backup}."
        if backup
        else "Done. There was no file to back up."
    )
    cli = cli_command()  # plain `trustlayer` only when that's this copy on PATH
    gateway = shlex.quote(str(plan.gateway))
    print("\nNext:")
    print(f"1. Approve the tools your servers offer now: {cli} pin --scan --config {gateway}")
    print(f"2. {target.after}")
    print(f"3. To go back at any time: {target.undo_command(cli)}")
    return 0


def _undo(target: Any, *, force: bool, yes: bool) -> int:
    from trustlayer.gateway.setup import SetupError, undo

    if target.name == "claude-code":
        print("Claude Code rewrites this file while it runs: quit every Claude Code session first.")
    if not yes and not _ask_yes(f"Put {target.label}'s config back as it was before init?"):
        print("Nothing changed.")
        return 1
    try:
        done = undo(target, force=force)
    except (OSError, SetupError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if done.how == "removed":
        print(f"Removed {done.path}: there was no file there before init.")
    elif done.how == "restored":
        print(f"Restored {done.path} from {done.backup}.")
    else:
        print(
            f"Put back the servers in {done.path} as they were before init. The client's "
            "other changes to the file since then stay."
        )
    print(target.reload)  # not target.after: that's init's next step
    return 0


def _ask_yes(question: str) -> bool:
    try:
        reply = input(f"{question} [y/N] ")
    except EOFError:
        return False
    return reply.strip().lower() in {"y", "yes"}


def _budgets(results_path: str, *, enforce: bool) -> int:
    path = Path(results_path)
    if not path.exists():
        print(f"error: {path} not found. Run `make eval` first.", file=sys.stderr)
        return 2
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
        checks = budget_checks.check(results)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"error: {path} isn't a results file this version can read: {error}", file=sys.stderr)
        return 2
    print(budget_checks.format_checks(checks, enforce=enforce))
    return 1 if enforce and budget_checks.over(checks) else 0


def _site(results_path: str, out: str, reports_dir: str) -> int:
    path = Path(results_path)
    if not path.exists():
        print(f"error: {path} not found. Run `make eval` first.", file=sys.stderr)
        return 2
    results = json.loads(path.read_text(encoding="utf-8"))
    reports = read_reports(reports_dir)
    judge_report = read_judge_report(reports_dir)
    page = build_site(results, out, reports, judge_report)
    if reports is None:
        print(f"No model reports in {reports_dir}, so the page has no Classic ML section.")
    if judge_report is None:
        print(f"No judge report in {reports_dir} yet, so the Gemma section leaves its test out.")
    print(f"Wrote {page}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
