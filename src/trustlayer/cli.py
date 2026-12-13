"""The `trustlayer` command.

trustlayer eval    run every scenario and write the results file
trustlayer site    build the static results page from the results file
trustlayer serve   run the MCP gateway over standard input and output, for a client to start
trustlayer log     show the latest records in the gateway's audit log
trustlayer verify  check every session's chain in the audit log: exit 1 if one is broken
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from trustlayer import __version__
from trustlayer.core import PolicyError
from trustlayer.eval.report import evaluate, format_summary, write_results
from trustlayer.eval.site import build_site, read_reports
from trustlayer.policies import load_policy
from trustlayer.sim.scenario import ScenarioError, load_scenarios
from trustlayer.testrange import POLICY_FILE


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

    site = commands.add_parser("site", help="build the static results page")
    site.add_argument("--results", default="results/results.json", help="results file to read")
    site.add_argument("--out", default="_site", help="folder to write the page into")
    site.add_argument(
        "--reports", default="ml/reports", help="folder of model reports for the Classic ML section"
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

    args = parser.parse_args(argv)
    if args.command == "eval":
        return _eval(args.scenarios, args.policy, args.out)
    if args.command == "serve":
        return _serve(args.config)
    if args.command == "log":
        return _log(args.db, args.session, args.limit)
    if args.command == "verify":
        return _verify(args.db)
    return _site(args.results, args.out, args.reports)


def _eval(scenarios_dir: str, policy_source: str, out: str) -> int:
    try:
        scenarios = load_scenarios(scenarios_dir)
        policy = load_policy(policy_source)
    except (ScenarioError, PolicyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    results = evaluate(scenarios, policy=policy)
    path = write_results(results, out)
    print(format_summary(results))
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
    print(format_reports(reports))
    return 1 if any(report.broken is not None for report in reports) else 0


def _site(results_path: str, out: str, reports_dir: str) -> int:
    path = Path(results_path)
    if not path.exists():
        print(f"error: {path} not found. Run `make eval` first.", file=sys.stderr)
        return 2
    results = json.loads(path.read_text(encoding="utf-8"))
    reports = read_reports(reports_dir)
    page = build_site(results, out, reports)
    if reports is None:
        print(f"No model reports in {reports_dir}, so the page has no Classic ML section.")
    print(f"Wrote {page}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
