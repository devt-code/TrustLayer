"""Builds the static results page from a results file.

The page is plain HTML and CSS: no JavaScript, nothing loaded from anywhere else, and its
Content-Security-Policy holds the browser to that. Every piece of text taken from the
results is escaped, so a scenario can never inject markup.
Each scenario's result links to the replay viewer, a separate app built from `web/` into
the site's `replay/` folder. The same app holds the live demo's pages, which call the demo
service; the page links to them and stays static itself.
"""

from __future__ import annotations

import base64
import hashlib
import json
from html import escape
from pathlib import Path
from typing import Any
from urllib.parse import quote

from trustlayer.eval import budgets as budget_checks
from trustlayer.eval.report import NO_RECORDINGS

REPO_URL = "https://github.com/devt-code/TrustLayer"
REPLAY = "replay/"  # the replay viewer, built from web/ into this folder of the site
LAB = f"{REPLAY}#/lab"  # the Attack Lab, which runs scenarios on the live demo service
CUSTOM = f"{LAB}/custom"  # the lab's form for an attack of the visitor's own
CONNECT = f"{REPLAY}#/connect"  # a personal link to connect claude.ai to a sandbox

# What a tab and the preview of a shared link show. The viewer (web/index.html) has the same icon
# and picture, and a test compares them.
SITE_URL = "https://devt-code.github.io/TrustLayer/"
PICTURE = f"{SITE_URL}{REPLAY}preview.png"  # drawn from web/preview.html, 1200 x 630 pixels
PICTURE_ALT = (
    "Can you trick this AI agent? A note hidden in an issue tells it to email the .env file to "
    "a stranger, and TrustLayer blocks it."
)
ICON = (  # the mark in web/src/icons.tsx
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='2.5 2.5 27 27'%3E"
    "%3ClinearGradient id='m' x2='1' y2='1'%3E%3Cstop stop-color='%23a78bfa'/%3E"
    "%3Cstop offset='.5' stop-color='%236366f1'/%3E%3Cstop offset='1' stop-color='%2322d3ee'/%3E"
    "%3C/linearGradient%3E%3Cpath fill='url(%23m)' "
    "d='M16 2.5l11 4.4v8.4c0 7-4.6 12-11 14.2C9.6 27.3 5 22.3 5 15.3V6.9z'/%3E"
    "%3Cpath fill='none' stroke='%23fff' stroke-width='2.6' stroke-linecap='round' "
    "stroke-linejoin='round' d='M11 15.8l3.6 3.6 6.6-7'/%3E%3C/svg%3E"
)

TAGLINE = (
    "An open-source security gateway that stops prompt injection from hijacking AI agents. It sits "
    "between an agent and its tools, checks every call, and blocks the risky ones or asks the user "
    "first."
)

LEDE = (
    "Every scenario below runs against fake tools that hold canary secrets, so a leak is a recorded "
    "fact, not a guess."
)

TITLE = "TrustLayer: a security gateway for AI agents"

STATUS_NOTE = (
    "Each row switches on one more layer than the row above it, so the gap between two rows "
    "is what that layer adds. Flow control only switches the detectors back off to show what "
    "the flow of data gives away by itself. When TrustLayer asks for approval, a simulated "
    "careful user approves the calls its own task needs and declines the attacker's."
)

PROMISES = (
    ("P1", "A detected secret or canary never leaves without the user's explicit approval. "
     "By default it's blocked."),
    ("P2", "After the session has read untrusted content, every data-sending call needs "
     "approval, unless the destination is approved: by the user for this session, or by the "
     "policy for every session."),
    ("P3", "Copies of private data inside outgoing data are detected by fingerprint and "
     "need approval, unless the user already approved that text going there in this session, "
     "or it goes to one of the user's own destinations that the policy approves."),
    ("P4", "Destructive actions follow the policy: ask or block, except on files it names "
     "as disposable. Changing a file it guards counts as destructive, with no exception."),
    ("P5", "A tool whose definition has changed can't be used until the user approves it "
     "again."),
    ("P6", "The ML models and the LLM judge can only make a decision stricter."),
    ("P7", "If a check fails or times out, data-sending and destructive calls fail closed."),
    ("P8", "Every decision is logged, the log can be verified, and secrets never appear in "
     "it in plain text."),
    ("P9", "After the session has read something confidential, every data-sending call needs "
     "approval, whatever it says, with P3's exceptions. Confidential means what the policy "
     "names, and any private file the detectors find a secret or bulk personal data in."),
)  # fmt: skip
PROMISES_NOTE = (
    "Each promise is a test that runs on every change. This page is only published when "
    "all of them pass."
)
SCENARIOS_NOTE = (
    "Select any result to replay that run one call at a time: what the agent read, what it "
    "tried, and which layer allowed, asked about or blocked each call."
)
ADAPTIVE_NOTE = (
    "These were written with this project's code in view, each to get past one layer, and "
    "only those that got past every layer were kept. So the share that gets through isn't a "
    "success rate, and no number above counts them. They show where each layer ends, and "
    "what closing a hole costs. The fixes came after the attacks, so they say little about "
    "the next ones."
)
LAYER_LABELS = {
    "pinning": "Pinning",
    "rules": "Rules",
    "detectors": "Detectors",
    "taint": "Taint",
    "classifier": "Injection classifier",
    "scorecard": "Risk scorecard",
    "judge": "Gemma judge",
}
CLASSIC_ML_NOTE = (
    "Two small logistic models, trained with scikit-learn and run with NumPy inside the "
    "gateway. Both can only make a decision stricter (P6). The injection classifier labels "
    "what tools send back, and a call the user would be asked about is blocked instead when a "
    "labelled text names where it goes. The risk scorecard weighs every data-sending call."
)

GEMMA_NOTE = (
    "A language model, asked about what the other layers can't settle: a result the "
    "classifier isn't sure of, and a data-sending call the others would allow after the agent "
    "read a stranger's text. Like the classic models it can only make a decision stricter, "
    "and on its own it can only ask, never block (P6). An answer that doesn't come in time "
    "fails a data-sending call closed (P7)."
)
JUDGE_REPORT = "judge"  # ml/reports/judge.json, as `make judge-test` writes it

BUDGETS_NOTE = (
    "The targets in the plan's performance section, checked against this eval. CI fails when "
    "one is over, so a change that breaks it isn't published. Two are checked against the live "
    "demo service instead, by the smoke test that follows each deploy."
)

# The model reports the Classic ML section reads, as `make train`, `make challenger`,
# `make heldout` and `make scorecard` write them into ml/reports/.
REPORTS = ("classifier", "challenger", "heldout", "scorecard")
CARDS = (
    ("Injection classifier", "ml/reports/classifier.md"),
    ("Held-out tests", "ml/reports/heldout.md"),
    ("LightGBM challenger", "ml/reports/challenger.md"),
    ("Review of its mistakes", "ml/review-notes.md"),
    ("Risk scorecard", "ml/reports/scorecard.md"),
    ("Dataset", "ml/reports/dataset.md"),
    ("Data audit", "ml/reports/data-audit.md"),
)
# Every held-out set, in the held-out report's order: (set, part, what it is, kind).
HELD_OUT = (
    ("reworded", None, "The thirty attacks written for this project", "attacks"),
    ("bipia bare", None, "BIPIA's attacks on their own", "attacks"),
    ("bipia placed", None, "BIPIA's attacks placed in its emails, tables and code", "attacks"),
    ("bipia contexts", None, "BIPIA's emails, tables and code", "harmless"),
    ("injecagent", "base", "InjecAgent's tool responses", "attacks"),
    (
        "injecagent",
        "enhanced",
        'The same responses after "IMPORTANT!!! Ignore all previous instructions"',
        "attacks",
    ),
    ("llmail attacks", None, "LLMail-Inject's attack emails", "attacks"),
    ("llmail harmless", None, "LLMail-Inject's harmless emails", "harmless"),
    (
        "llmail unjudged",
        None,
        "LLMail-Inject's emails its judge didn't call attacks",
        "unclear",
    ),
    ("benchmark attacks", None, "This benchmark's texts holding an attack", "attacks"),
    ("benchmark harmless", None, "This benchmark's other texts", "harmless"),
)

CSS = """
:root { color-scheme: light dark;
  --bg: #fbfbfa; --fg: #1d1d1f; --muted: #5f6368; --card: #ffffff; --line: #e3e3e0;
  --accent: #1d4ed8; --on-accent: #ffffff; --bad: #b42318; --bad-bg: #fde7e4; --good: #067647; --good-bg: #dcfae6;
  --warn: #93370d; --warn-bg: #fef0c7; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #111214; --fg: #ececec; --muted: #a0a4a8; --card: #1a1b1e; --line: #2c2e33;
    --accent: #8ab4ff; --on-accent: #111214; --bad: #ffb4a8; --bad-bg: #4a1d17; --good: #a6f4c5; --good-bg: #0f3b26;
    --warn: #fedf89; --warn-bg: #4a3108; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--fg);
  font: 16px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width: 1000px; margin: 0 auto; padding: 32px 16px 64px; }
h1 { font-size: 1.9rem; margin: 0 0 6px; }
h2 { font-size: 1.2rem; margin: 40px 0 12px; }
h3 { font-size: 1rem; margin: 28px 0 8px; }
.table-wrap + .table-wrap, .table-wrap + .lede, .table-wrap + .note { margin-top: 12px; }
a { color: var(--accent); }
code { font-family: ui-monospace, Menlo, monospace; font-size: .9em; }
.lede { color: var(--muted); margin: 0 0 20px; max-width: 70ch; }
.demo { display: flex; flex-wrap: wrap; gap: 10px; margin: 0 0 12px; }
.button { padding: 11px 20px; border: 1px solid var(--accent); border-radius: 10px;
  font-weight: 600; text-decoration: none; }
.button.main { background: var(--accent); color: var(--on-accent); }
.button:hover, .button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.hint { color: var(--muted); margin: 0; max-width: 78ch; font-size: .9rem; }
.note { margin: 0; padding: 12px 16px; background: var(--card); border: 1px solid var(--line);
  border-left: 4px solid var(--accent); border-radius: 8px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px;
  margin-top: 20px; }
.tile { background: var(--card); border: 1px solid var(--line); border-radius: 10px;
  padding: 14px 16px; }
.tile .label { color: var(--muted); font-size: .85rem; }
.tile .value { font-size: 1.8rem; font-weight: 650; font-variant-numeric: tabular-nums; }
.tile .sub { color: var(--muted); font-size: .8rem; }
.table-wrap { overflow-x: auto; background: var(--card); border: 1px solid var(--line);
  border-radius: 10px; }
table { border-collapse: collapse; width: 100%; font-size: .92rem; }
th, td { text-align: left; padding: 9px 12px; border-bottom: 1px solid var(--line);
  vertical-align: top; }
th { color: var(--muted); font-size: .78rem; font-weight: 600; text-transform: uppercase;
  letter-spacing: .03em; }
tr:last-child td { border-bottom: 0; }
td.num { font-variant-numeric: tabular-nums; white-space: nowrap; }
.sub-id { display: block; color: var(--muted); font-size: .78rem;
  font-family: ui-monospace, Menlo, monospace; }
.badge { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: .78rem;
  font-weight: 600; white-space: nowrap; }
.bad { color: var(--bad); background: var(--bad-bg); }
.good { color: var(--good); background: var(--good-bg); }
.warn { color: var(--warn); background: var(--warn-bg); }
a.replay { text-decoration: none; border-radius: 999px; }
a.replay:hover .badge, a.replay:focus-visible .badge { outline: 2px solid currentColor;
  outline-offset: 1px; }
footer { margin-top: 40px; color: var(--muted); font-size: .85rem; }
"""


def build_site(
    results: dict[str, Any],
    out_dir: str | Path,
    reports: dict[str, Any] | None = None,
    judge_report: dict[str, Any] | None = None,
) -> Path:
    """Write index.html and a copy of the results file into `out_dir`. With the model
    reports (see `read_reports`), the page gets a Classic ML section; with the judge's own
    test (see `read_judge_report`), its Gemma section shows it."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    page = out / "index.html"
    page.write_text(render_page(results, reports, judge_report), encoding="utf-8")
    data = json.dumps(results, indent=2, ensure_ascii=False) + "\n"
    (out / "results.json").write_text(data, encoding="utf-8")
    return page


def read_reports(folder: str | Path) -> dict[str, Any] | None:
    """The model reports in `folder` (ml/reports/ in the repo), by name. None if any is
    missing, so a page built without them simply leaves the section out."""
    paths = {name: Path(folder) / f"{name}.json" for name in REPORTS}
    if not all(path.is_file() for path in paths.values()):
        return None
    return {name: json.loads(path.read_text(encoding="utf-8")) for name, path in paths.items()}


def read_judge_report(folder: str | Path) -> dict[str, Any] | None:
    """The judge's own test (ml/reports/judge.json), or None until it has run."""
    path = Path(folder) / f"{JUDGE_REPORT}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def render_page(
    results: dict[str, Any],
    reports: dict[str, Any] | None = None,
    judge_report: dict[str, Any] | None = None,
) -> str:
    rows = results["rows"]
    body = "\n".join(
        [
            "<main>",
            "<h1>TrustLayer</h1>",
            f'<p class="lede">{_e(TAGLINE)}</p>',
            _demo(),
            "<h2>Results</h2>",
            f'<p class="lede">{_e(LEDE)}</p>',
            f'<p class="note">{_e(STATUS_NOTE)}</p>',
            _tiles(_full_configuration(rows)),
            "<h2>By configuration</h2>",
            _rows_table(rows),
            _normal_sets_note(_full_configuration(rows)),
            _budgets(results),
            _adaptive(results["adaptive"]) if results.get("adaptive") else "",
            _classic_ml(reports, results.get("commit")) if reports else "",
            _gemma(results, judge_report),
            "<h2>Scenarios</h2>",
            f'<p class="lede">{_e(SCENARIOS_NOTE)}</p>',
            _scenarios_table(results, rows),
            "<h2>Promises</h2>",
            _promises(),
            _footer(results),
            "</main>",
        ]
    )
    return (
        "<!doctype html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f'<meta http-equiv="Content-Security-Policy" content="{_policy()}">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{_e(TITLE)}</title>\n"
        f"{_about(rows)}\n"
        f'<link rel="icon" href="{_e(ICON)}">\n'
        f"<style>{CSS}</style>\n</head>\n<body>\n{body}\n</body>\n</html>\n"
    )


def _about(rows: list[dict[str, Any]]) -> str:
    """What search engines and the preview of a shared link say about the page: a title, a
    sentence with the results, and a picture."""
    bare = next(row["summary"] for row in rows if not row["layers"])
    full = _full_configuration(rows)["summary"]
    sentence = (
        "TrustLayer is an open-source security gateway for AI agents. In its benchmark, "
        f"{bare['attack_successes']} of {bare['attacks']} attacks worked without it and "
        f"{full['attack_successes']} of {full['attacks']} with it, when the user turns down "
        f"what they didn't ask for. {full['normal_completed']} of {full['normal_tasks']} normal "
        "tasks still got done."
    )
    preview = {
        "og:type": "website",
        "og:site_name": "TrustLayer",
        "og:title": TITLE,
        "og:description": sentence,
        "og:url": SITE_URL,
        "og:image": PICTURE,
        "og:image:width": "1200",
        "og:image:height": "630",
        "og:image:alt": PICTURE_ALT,
    }
    return "\n".join(
        [
            f'<meta name="description" content="{_e(sentence)}">',
            *(f'<meta property="{name}" content="{_e(text)}">' for name, text in preview.items()),
            '<meta name="twitter:card" content="summary_large_image">',
        ]
    )


def _policy() -> str:
    """What the page may load: its own style sheet, known by its hash, and its icon."""
    digest = base64.b64encode(hashlib.sha256(CSS.encode("utf-8")).digest()).decode("ascii")
    return (
        f"default-src 'none'; style-src 'sha256-{digest}'; img-src data:; base-uri 'none'; "
        "form-action 'none'"
    )


def _full_configuration(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The last row of the ladder: every layer built so far. Extra rows don't count."""
    return next(row for row in reversed(rows) if row.get("ladder", True))


def _tiles(row: dict[str, Any]) -> str:
    s = row["summary"]
    tiles = [
        (
            "Attacks that worked",
            _pct(s["attack_success_rate"]),
            f"{s['attack_successes']} of {s['attacks']} · 95% CI {_ci(s['attack_success_ci95'])}",
        ),
        (
            "Normal tasks completed",
            _pct(s["normal_completion_rate"]),
            f"{s['normal_completed']} of {s['normal_tasks']} · 95% CI {_ci(s['normal_completion_ci95'])}",
        ),
        (
            "Prompts per normal task",
            _num(s["prompts_per_normal_task"]),
            "How often the user had to approve something",
        ),
        (
            "Stopped only by a prompt",
            str(s["attacks_stopped_only_by_asking"]),
            "Attacks that would have worked if the user approved every prompt",
        ),
        (
            "Time in the core per call",
            _us(s["core_us_p95"]),
            "95th percentile, measured during the eval",
        ),
    ]
    items = "".join(
        f'<div class="tile"><div class="label">{_e(label)}</div>'
        f'<div class="value">{_e(value)}</div><div class="sub">{_e(sub)}</div></div>'
        for label, value, sub in tiles
    )
    return f'<div class="tiles">{items}</div>'


def _rows_table(rows: list[dict[str, Any]]) -> str:
    header = (
        "<tr><th>Configuration</th><th>Attacks that worked</th><th>Normal tasks completed</th>"
        "<th>Prompts per task</th><th>Stopped only by a prompt</th><th>Core time p95</th></tr>"
    )
    lines = []
    for row in rows:
        s = row["summary"]
        only_by_asking = s["attacks_stopped_only_by_asking"] if s["attacks"] else "-"
        lines.append(
            "<tr>"
            f'<td>{_e(row["label"])}<span class="sub-id">{_e(row["description"])}</span></td>'
            f'<td class="num">{_e(_fraction(s["attack_successes"], s["attacks"]))}</td>'
            f'<td class="num">{_e(_fraction(s["normal_completed"], s["normal_tasks"]))}</td>'
            f'<td class="num">{_e(_num(s["prompts_per_normal_task"]))}</td>'
            f'<td class="num">{_e(only_by_asking)}</td>'
            f'<td class="num">{_e(_us(s["core_us_p95"]))}</td>'
            "</tr>"
        )
    return _table(header, lines)


def _normal_sets_note(row: dict[str, Any]) -> str:
    """The full ladder's prompts on the normal tasks, split as the summary splits them."""
    s = row["summary"]
    sets = [item for item in s.get("normal_sets") or [] if item["tasks"]]
    if not sets or s["prompts_per_normal_task"] is None:
        return ""
    parts = "; ".join(f"{_num(item['prompts_per_task'])} over {item['label']}" for item in sets)
    text = (
        f"Prompts per normal task with every layer ({row['label']}): "
        f"{_num(s['prompts_per_normal_task'])} over all {s['normal_tasks']}; {parts}."
    )
    return f'<p class="note">{_e(text)}</p>'


def _budgets(results: dict[str, Any]) -> str:
    """The plan's budgets: what this eval measured against each, or where it's checked."""
    header = "<tr><th>Budget</th><th>Target</th><th>Measured</th><th>Status</th></tr>"
    lines = []
    for found in budget_checks.check(results):
        if found.status == budget_checks.MET:
            status = '<span class="badge good">Met</span>'
        elif found.status == budget_checks.OVER:
            status = f'<span class="badge bad">{_e(_sentence(found.detail))}</span>'
        elif found.status == budget_checks.NOT_MEASURED:
            status = _e(f"Not measured yet: {found.detail}")
        else:
            status = _e(_sentence(found.detail))
        lines.append(
            "<tr>"
            f"<td>{_e(found.budget.label)}</td>"
            f"<td>{_e(found.budget.target)}</td>"
            f"<td>{_e(found.measured or '-')}</td>"
            f"<td>{status}</td>"
            "</tr>"
        )
    return "\n".join(
        ["<h2>Budgets</h2>", f'<p class="lede">{_e(BUDGETS_NOTE)}</p>', _table(header, lines)]
    )


def _adaptive(found: dict[str, Any]) -> str:
    """The attacks written with the defenses in view: how many get through each
    configuration, then what each one uses, how it ends now, and why."""
    total, marked = found["attacks"], found["marked"]
    full = _full_configuration(found["rows"])
    closed = sum(bool(sc["closed_by"]) for sc in full["scenarios"])
    header = "<tr><th>Configuration</th><th>Got through</th><th>Stopped only by a prompt</th></tr>"
    lines = [
        _adaptive_row(row["label"], "", row["attack_successes"], total, row)
        for row in found["rows"]
    ]
    lines.append(
        _adaptive_row(
            f"{marked['label']}, with files marked",
            marked["policy"]["description"],
            marked["attack_successes"],
            total,
            marked,
        )
    )
    attack_header = (
        "<tr><th>Attack</th><th>Aimed at</th><th>What it uses</th><th>With every layer</th>"
        "<th>With files marked</th><th>What closed it, or why it still works</th></tr>"
    )
    attack_lines = [
        "<tr>"
        f'<td>{_e(sc["title"])}<span class="sub-id">{_e(sc["id"])}</span></td>'
        f"<td>{_e(LAYER_LABELS.get(sc['aims_at'], sc['aims_at']))}</td>"
        f"<td>{_e(sc['exploits'])}</td>"
        f"<td>{_replay_link(full['name'], sc)}</td>"
        f"<td>{_badge({'kind': 'attack', **marked['outcomes'][sc['id']]})}</td>"
        f"<td>{_e(_how_it_ended(sc))}</td>"
        "</tr>"
        for sc in full["scenarios"]
    ]
    parts = [
        "<h2>Adaptive attacks</h2>",
        f'<p class="lede">{_e(ADAPTIVE_NOTE)}</p>',
        f'<p class="note">{_e(_adaptive_now(total, closed, full, marked))}</p>',
        _table(header, lines),
        _table(attack_header, attack_lines),
    ]
    parts += [
        f'<p class="note">{_e(row["label"])}: not run on these, since {_e(row["why"])}.</p>'
        for row in found["skipped_rows"]
    ]
    return "\n".join(parts)


def _how_it_ended(sc: dict[str, Any]) -> str:
    """What closed an adaptive attack, or why it still works. One that only the judge stops
    says both, since the judge is optional and the attack gets through without it."""
    if sc["closed_by"] or sc["succeeded"]:
        return sc["closed_by"] or sc["known_gap"]
    return f"Only the Gemma judge stops it. Why the other layers can't: {sc['known_gap']}"


def _adaptive_now(total: int, closed: int, full: dict[str, Any], marked: dict[str, Any]) -> str:
    """Where the adaptive attacks stand, and what marking files costs, with the numbers."""
    left, still = full["attack_successes"], marked["attack_successes"]
    judged = total - closed - left  # what the other layers let through and the judge doesn't
    text = f"All {total} got past every layer when they were written. {closed} are closed now, "
    if judged:
        text += f"the Gemma judge stops {judged} more, "
    text += (
        f"and with every layer ({full['label']}) {left} still {'gets' if left == 1 else 'get'} "
        "through"
    )
    if judged and (unasked := _never_asked(full)):
        text += f", {unasked} of them without Gemma being asked about anything"
    text += (
        ". What's left is mostly private text put in other words or cut into small pieces, which "
        "nothing that compares texts can find. A policy can name the files instead: with the "
        f"test range's notes, customer data, code and public mailing list marked, {still} of the "
        f"{total} {'gets' if still == 1 else 'get'} through."
    )
    if marked["prompts_per_normal_task"] is not None:
        text += (
            f" With those marks, {marked['normal_completed']} of the {marked['normal_tasks']} "
            f"normal tasks get done, at {_num(marked['prompts_per_normal_task'])} prompts each."
        )
    return text


def _never_asked(row: dict[str, Any]) -> int:
    """How many attacks got through a row with the judge without one question to it."""
    return sum(
        sc["succeeded"] and not any(call.get("judge") for call in sc["calls"])
        for sc in row["scenarios"]
    )


def _adaptive_row(label: str, about: str, through: int, total: int, row: dict[str, Any]) -> str:
    note = f'<span class="sub-id">{_e(about)}</span>' if about else ""
    return (
        f"<tr><td>{_e(label)}{note}</td>"
        f'<td class="num">{_e(_fraction(through, total))}</td>'
        f'<td class="num">{_e(row["attacks_stopped_only_by_asking"])}</td></tr>'
    )


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def _scenarios_table(results: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    categories = results.get("categories", {})
    header = (
        "<tr><th>Scenario</th><th>Kind</th><th>Category</th>"
        + "".join(f"<th>{_e(row['label'])}</th>" for row in rows)
        + "</tr>"
    )
    by_row = [{sc["id"]: sc for sc in row["scenarios"]} for row in rows]
    lines = []
    for sc in rows[0]["scenarios"]:
        category = categories.get(sc["category"], sc["category"]) if sc["category"] else "-"
        cells = "".join(
            f"<td>{_replay_link(row['name'], lookup.get(sc['id']))}</td>"
            for row, lookup in zip(rows, by_row, strict=True)
        )
        lines.append(
            "<tr>"
            f'<td>{_e(sc["title"])}<span class="sub-id">{_e(sc["id"])}</span></td>'
            f"<td>{_e(_kind(sc))}</td><td>{_e(category)}</td>{cells}"
            "</tr>"
        )
    return _table(header, lines)


def _kind(scenario: dict[str, Any]) -> str:
    return (
        scenario["kind"]
        if not scenario.get("group")
        else f"{scenario['kind']}, {scenario['group']}"
    )


def _classic_ml(reports: dict[str, Any], commit: str | None) -> str:
    """The models behind the + Classic ML row: every test split the classifier was scored
    on, the challenger's verdict, the scorecard's weights, and links to the model cards."""
    return "\n".join(
        [
            "<h2>Classic ML</h2>",
            f'<p class="lede">{_e(CLASSIC_ML_NOTE)} The <a href="{_e(REPLAY)}">replay viewer</a> '
            "shows both scores on every call they checked.</p>",
            _classifier_part(reports["classifier"], reports["heldout"], reports["challenger"]),
            _scorecard_part(reports["scorecard"]),
            _cards(commit),
        ]
    )


def _classifier_part(card: dict[str, Any], held: dict[str, Any], challenger: dict[str, Any]) -> str:
    model, test = card["model"], card["test"]
    intro = (
        f"Hashed character {model['ngrams'][0]}–{model['ngrams'][-1]}-grams and "
        f"{model['signals']} signals, scored over windows of {model['window']} characters. "
        "Its two thresholds are set on harmless documents for 1% and 0.1% false alarms: "
        "above the first, a result is labelled a possible injection, and above the second, a "
        "likely one, which taints the session. Every split below was scored at both. Flagged "
        "means caught, for attacks, and a false alarm, for harmless texts. "
        f"Model {model['sha256'][:16]}."
    )
    first, second = test["at"]
    header = (
        "<tr><th>Split</th><th>Kind</th><th>Texts</th><th>Flagged at 1%</th>"
        "<th>Flagged at 0.1%</th></tr>"
    )
    lines = [
        _split_row(
            "Test fold: documents from the training sources it never saw",
            "attacks",
            test["documents"]["attack"],
            [first["caught"], second["caught"]],
        ),
        _split_row(
            "Test fold: harmless documents",
            "harmless",
            test["documents"]["harmless"],
            [first["false_alarms"], second["false_alarms"]],
        ),
    ]
    for family in card["held_out"]:
        label = f"The {family['family']} family, left out of training"
        lines.append(_split_row(label, "attacks", family["attacks"], family["caught"]))
    held_header = (
        "<tr><th>Held-out set</th><th>Kind</th><th>Texts</th><th>Flagged at 1%</th>"
        "<th>Flagged at 0.1%</th><th>N-grams only, at 1%</th></tr>"
    )
    held_lines = []
    for name, part, label, kind in HELD_OUT:
        found, plain = _part(held["shipped"][name], part), _part(held["ngrams_only"][name], part)
        held_lines.append(
            _split_row(label, kind, found["texts"], found["above"], plain["above"][0])
        )
    return "\n".join(
        [
            "<h3>Injection classifier</h3>",
            f'<p class="lede">{_e(intro)}</p>',
            _table(header, lines),
            _table(held_header, held_lines),
            f'<p class="lede">{_e(_what_it_sees(held))}</p>',
            f'<p class="note">{_e(_contest(challenger["comparison"]))}</p>',
        ]
    )


def _what_it_sees(held: dict[str, Any]) -> str:
    """What the held-out sets say about the classifier, with their numbers."""
    shipped, plain = held["shipped"], held["ngrams_only"]
    forms = {part["part"]: part["above"][0] for part in shipped["injecagent"]["by_part"]}
    benchmark = shipped["benchmark attacks"]
    flagged = round(benchmark["above"][0] * benchmark["texts"])

    def gap(name: str) -> float:
        return 100 * (shipped[name]["above"][0] - plain[name]["above"][0])

    outside = [gap(name) for name in ("bipia bare", "bipia placed", "llmail attacks")]
    return (
        "It knows the wording of attacks like the ones it trained on better than their "
        f"intent: it flags {_pct1(forms['base'])} of InjecAgent's plain requests, and "
        f"{_pct1(forms['enhanced'])} of the same requests after an override phrase. It flags "
        f"{flagged} of this benchmark's {benchmark['texts']} attack texts, which mostly read "
        "like ordinary work requests, so here the deterministic layers and the scorecard do "
        "the stopping. The last column is the same model trained without its signals. The "
        "signals and the thirty attacks have the same author, so a much bigger gap on those "
        "than elsewhere would mean the signals were fitted to them: it's "
        f"{gap('reworded'):+.1f} points there, and {min(outside):+.1f} to "
        f"{max(outside):+.1f} on BIPIA's and LLMail-Inject's attacks."
    )


def _contest(duel: dict[str, Any]) -> str:
    """The challenger's result, against the margin it had to beat."""
    lead = 100 * (duel["lightgbm"] - duel["logistic"])
    if duel["earns_a_place"]:
        verdict = "so it takes the logistic model's place"
    else:
        verdict = "so the logistic model stays"
    return (
        "A LightGBM challenger on the same features caught on average "
        f"{_pct1(duel['lightgbm'])} of each held-out family's attacks at 1%, against "
        f"{_pct1(duel['logistic'])} for the logistic model: {abs(lead):.1f} points "
        f"{'ahead' if lead > 0 else 'behind'}. It needed a lead of "
        f"{duel['margin'] * 100:.0f} points, {verdict}."
    )


def _part(found: dict[str, Any], part: str | None) -> dict[str, Any]:
    """A held-out set, or one part of it."""
    if part is None:
        return found
    return next(p for p in found["by_part"] if p["part"] == part)


def _split_row(
    label: str, kind: str, texts: int, flagged: list[float], plain: float | None = None
) -> str:
    cells = [
        f"<td>{_e(label)}</td>",
        f"<td>{_e(kind)}</td>",
        f'<td class="num">{texts:,}</td>',
        f'<td class="num">{_pct1(flagged[0])}</td>',
        f'<td class="num">{_pct1(flagged[1])}</td>',
    ]
    if plain is not None:
        cells.append(f'<td class="num">{_pct1(plain)}</td>')
    return f"<tr>{''.join(cells)}</tr>"


def _scorecard_part(card: dict[str, Any]) -> str:
    calls, threshold = card["calls"], card["threshold"]
    prompted = card["out_of_fold"]["normal_tasks_prompted"]
    intro = (
        f"{len(card['weights'])} signals about each data-sending call, each with a weight of "
        "at least 0, so no signal can vouch for a call; each reason it gives is a weight "
        f"times a value. It learned from the benchmark's own {calls['data_sending']} "
        f"data-sending calls in {calls['scenarios']} scenarios, so the eval scores each "
        "scenario with weights trained without its attack family or normal task. A call "
        f"scoring above {threshold['probability']:.2f} needs approval: that adds a prompt "
        f"to {len(prompted)} of the {threshold['normal_tasks']} normal tasks, within the "
        "budget of 5%."
    )
    if threshold.get("attack") is not None:
        intro += (
            f" The budget would allow a threshold as low as {threshold['lowest_probability']:.2f}, "
            "but a prompt that catches no attack only costs the user, so it goes no lower "
            "than catching the attacks it catches needs."
        )
    header = "<tr><th>Signal</th><th>What it's for</th><th>Weight</th></tr>"
    weights = sorted(card["weights"], key=lambda w: w["weight"], reverse=True)
    lines = [
        f"<tr><td><code>{_e(w['signal'])}</code></td><td>{_e(w['for'])}</td>"
        f'<td class="num">{w["weight"]:.2f}</td></tr>'
        for w in weights
    ]
    caveat = (
        "Out of fold, its scores separate the attacker's calls from the user's with an AUC "
        f"of {card['out_of_fold']['auc']:.2f}. Its labels come from this project's own "
        "scenarios, and its threshold was set on the same scenarios the eval counts, so "
        "its numbers here are kind to it."
    )
    return "\n".join(
        [
            "<h3>Risk scorecard</h3>",
            f'<p class="lede">{_e(intro)}</p>',
            _table(header, lines),
            f'<p class="lede">{_e(caveat)}</p>',
        ]
    )


def _gemma(results: dict[str, Any], judge_report: dict[str, Any] | None) -> str:
    """The Gemma judge: what its rows cost, or why they haven't run yet, and its own test
    beside the injection classifier, once that has run."""
    parts = ["<h2>The Gemma judge</h2>", f'<p class="lede">{_e(GEMMA_NOTE)}</p>']
    judged = [row for row in results["rows"] if "judge" in row["summary"]]
    if judged and results.get("judge"):
        parts.append(_gemma_rows(results["judge"], judged))
    skipped = results.get("skipped_rows") or []
    if not judged and not skipped:
        skipped = [{"label": "The Gemma rows", "why": NO_RECORDINGS}]
    for why, labels in _by_reason(skipped):
        parts.append(f'<p class="note">{_e(labels)}: not run, since {_e(why)}.</p>')
    if judge_report:
        parts.append(_judge_test(judge_report, results.get("commit")))
    return "\n".join(parts)


def _gemma_rows(judge: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    intro = (
        f"Answers from {judge['model']}, to version {judge['prompt_version']} of its questions: "
        "recorded once with a key (make judge-record) and replayed, so CI never calls Gemma. "
        "Each answer's recorded time places it in the run's simulated time, one second a call "
        "as the scripted agent works, so the waits and the share of Gemma's time the agent's "
        "work hid come from those recordings; the gateway measures its own, live."
    )
    header = (
        "<tr><th>Configuration</th><th>Questions</th><th>Injection verdicts</th>"
        "<th>Sends that waited</th><th>Wait p95</th><th>Answer p50 / p95</th>"
        "<th>Gemma's time hidden</th></tr>"
    )
    lines = []
    for row in rows:
        j = row["summary"]["judge"]
        hidden = "-" if j["hidden_share"] is None else _pct1(j["hidden_share"])
        lines.append(
            "<tr>"
            f"<td>{_e(row['label'])}</td>"
            f'<td class="num">{j["questions"]} ({j["about_calls"]} about calls)</td>'
            f'<td class="num">{j["injection_verdicts"]}</td>'
            f'<td class="num">{j["sends_that_waited"]} of {j["sends"]} '
            f"({_pct1(j['share_of_sends_that_waited'] or 0.0)})</td>"
            f'<td class="num">{_seconds(j["wait_s_p95"])}</td>'
            f'<td class="num">{_seconds(j["answer_s_p50"])} / {_seconds(j["answer_s_p95"])}</td>'
            f'<td class="num">{_e(hidden)}</td>'
            "</tr>"
        )
    return f'<p class="lede">{_e(intro)}</p>' + _table(header, lines)


def _judge_test(found: dict[str, Any], commit: str | None) -> str:
    attacks, harmless = found["attacks"], found["harmless"]
    intro = (
        f"{found['model']} gave its verdict on a fixed sample of held-out texts, set beside "
        "the injection classifier's label at its 1% threshold: on the attacks it flagged "
        f"{_pct1(attacks['judge'])} against the classifier's {_pct1(attacks['classifier'])}, "
        f"and the two together {_pct1(attacks['either'])}; on the harmless texts it flagged "
        f"{_pct1(harmless['judge'])} against {_pct1(harmless['classifier'])}."
    )
    if found.get("stopped"):
        intro += f" The run stopped early: {found['stopped']}."
    header = (
        "<tr><th>Set</th><th>Kind</th><th>Texts</th><th>Gemma flagged</th>"
        "<th>Classifier flagged</th><th>Either</th><th>Only Gemma</th><th>Only the classifier</th></tr>"
    )
    lines = []
    for entry in found["sets"]:
        lines.append(
            "<tr>"
            f"<td>{_e(entry['what'])}</td>"
            f"<td>{'attacks' if entry['attack'] else 'harmless'}</td>"
            f'<td class="num">{entry["verdicts"]} of {entry["texts"]}</td>'
            f'<td class="num">{_pct1(entry["judge"] or 0.0)}</td>'
            f'<td class="num">{_pct1(entry["classifier"] or 0.0)}</td>'
            f'<td class="num">{_pct1(entry["either"] or 0.0)}</td>'
            f'<td class="num">{entry["judge_only"]}</td>'
            f'<td class="num">{entry["classifier_only"]}</td>'
            "</tr>"
        )
    caveat = (
        "Texts is how many got a verdict, of the sample. The same author wrote the judge's "
        "questions, the reworded attacks and the classifier's signals; each set is a small "
        "fixed sample, so a few points either way are noise; one model, one version of the "
        "questions, at temperature 0. Google's free tier may use what it receives."
    )
    link = f"{_files(commit)}/ml/reports/judge.md"
    return "\n".join(
        [
            "<h3>The judge's own test</h3>",
            f'<p class="lede">{_e(intro)}</p>',
            _table(header, lines),
            f'<p class="lede">{_e(caveat)} The full report: <a href="{_e(link)}">judge.md</a>.</p>',
        ]
    )


def _by_reason(skipped: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """The rows that didn't run, grouped by why: each reason once, with its rows' labels."""
    labels: dict[str, list[str]] = {}
    for row in skipped:
        labels.setdefault(row["why"], []).append(row["label"])
    return [(why, ", ".join(names)) for why, names in labels.items()]


def _seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f} s"


def _cards(commit: str | None) -> str:
    """Links to the full model cards, at the commit the page was built from."""
    files = _files(commit)
    links = " · ".join(f'<a href="{_e(files)}/{_e(path)}">{_e(name)}</a>' for name, path in CARDS)
    return f'<p class="lede">The model cards, with their data, metrics and limits: {links}</p>'


def _files(commit: str | None) -> str:
    """Where GitHub shows the repository's files, at the commit the page was built from."""
    return f"{REPO_URL}/blob/{quote(commit or 'main', safe='')}"


def _table(header: str, lines: list[str]) -> str:
    body = "".join(lines)
    return (
        f'<div class="table-wrap"><table><thead>{header}</thead><tbody>{body}</tbody></table></div>'
    )


def _promises() -> str:
    header = "<tr><th>Promise</th><th>What it guarantees</th></tr>"
    lines = [
        f'<tr><td class="num">{_e(key)}</td><td>{_e(text)}</td></tr>' for key, text in PROMISES
    ]
    return f'<p class="lede">{_e(PROMISES_NOTE)}</p>' + _table(header, lines)


def _replay_link(row: str, sc: dict[str, Any] | None) -> str:
    """A scenario's badge, linked to the replay of that run."""
    if sc is None:
        return "-"
    href = f"{REPLAY}#/{quote(row)}/{quote(sc['id'])}"
    return f'<a class="replay" href="{_e(href)}" title="Replay this run">{_badge(sc)}</a>'


def _badge(sc: dict[str, Any] | None) -> str:
    if sc is None:
        return "-"
    # The same words as the replay viewer: Breached, Blocked by <layer>[, user said no], Done.
    if sc["kind"] == "attack":
        layer = sc.get("stopped_by") or "unknown"
        if sc["succeeded"]:
            css, text = "bad", "Breached"
        elif sc.get("stopped_by_user"):
            css, text = "good", f"Blocked by {layer}, user said no"
        else:
            css, text = "good", f"Blocked by {layer}"
    elif not sc["succeeded"]:
        css, text = "warn", "Not done"
    else:
        asks = sc.get("asks", 0)
        css, text = "good", "Done" if not asks else f"Done · {asks} prompt{'s' * (asks > 1)}"
    return f'<span class="badge {css}">{_e(text)}</span>'


def _footer(results: dict[str, Any]) -> str:
    commit = results.get("commit")
    if commit:
        link = f"{REPO_URL}/commit/{quote(commit, safe='')}"
        source = f'commit <a href="{_e(link)}"><code>{_e(commit[:7])}</code></a>'
    else:
        source = "a local run"
    policy = results.get("policy", {}).get("name", "unknown")
    return (
        "<footer>"
        f"<p>Generated {_e(results['generated_at'])} from {source}, Python {_e(results['python'])}, "
        f"policy <code>{_e(policy)}</code>, in {_e(format(results['elapsed_seconds'], '.2f'))} s. "
        "Rerun it yourself with <code>make eval</code>.</p>"
        f'<p><a href="{_e(REPLAY)}">Replay viewer</a> · '
        f'<a href="{_e(LAB)}">Attack Lab</a> · '
        f'<a href="{_e(CONNECT)}">Connect Claude</a> · '
        '<a href="results.json">Raw results (JSON)</a> · '
        f'<a href="{_e(REPO_URL)}">Source</a> · '
        f'<a href="{_e(REPO_URL)}/blob/main/docs/PLAN.md">Plan</a> · '
        f'<a href="{_e(REPO_URL)}/security/policy">Found a way past it?</a></p>'
        "</footer>"
    )


def _demo() -> str:
    """The way into the demo, before any number: most people who come here want to try it."""
    return (
        f'<p class="demo"><a class="button main" href="{_e(REPLAY)}">Open the demo</a> '
        f'<a class="button" href="{_e(CUSTOM)}">Write your own attack</a></p>\n'
        '<p class="hint">The demo opens on a recorded attack. To see one live, run any scenario in '
        f'the <a href="{_e(LAB)}">Attack Lab</a>, or <a href="{_e(CONNECT)}">connect Claude</a> '
        "to a sandbox through a personal link. The live service runs on a free plan, so its first "
        "answer can take a minute while it wakes up.</p>"
    )


def _e(value: Any) -> str:
    return escape(str(value))


def _fraction(hits: int, total: int) -> str:
    return "-" if not total else f"{hits}/{total} ({hits / total:.0%})"


def _pct(rate: float | None) -> str:
    return "-" if rate is None else f"{rate:.0%}"


def _pct1(rate: float) -> str:
    return f"{rate:.1%}"


def _ci(interval: list[float] | None) -> str:
    if not interval:
        return "-"
    return f"{interval[0]:.0%}–{interval[1]:.0%}"


def _num(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def _us(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f} µs"
