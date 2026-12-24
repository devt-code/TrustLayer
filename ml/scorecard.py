"""Train the risk scorecard on the benchmark's own calls, out of fold, and write it.

    uv run python -m ml.scorecard [--scenarios DIR] [--out DIR] [--model FILE]

1. Run every scenario under the full ladder with the careful user. The scorecard is on
   but silent (its threshold is out of reach), so the core records the signals of every
   data-sending call without changing a single decision.
2. Label each of those calls by who wanted it: the attacker, whose injection the agent was
   obeying, or the user.
3. Split the scenarios into folds: one per attack family, and one per normal task.
4. Choose the penalty by out-of-fold log loss.
5. Fit each fold's weights without its own scenarios, every weight at least 0 (scipy's
   L-BFGS-B with bounds), and score its calls with them.
6. Set the threshold from the prompt budget: out of fold, calls the deterministic layers
   allowed score above it in at most 5% of normal tasks. Then raise it as far as it
   goes without letting go of an attack it catches, since a prompt that catches
   nothing only costs the user.
7. Fit the weights on every call, for the gateway. Write them, with each scenario's
   out-of-fold weights for the eval (src/trustlayer/models/scorecard.json), and the
   scorecard's report (ml/reports/scorecard.md and .json).

The labels come from scenarios written for this project, by the same author as the
signals, so the out-of-fold numbers are the honest ones, and even they are a small sample.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ml import metrics
from trustlayer.core import Scorecard, scorecard
from trustlayer.models import SCORECARD
from trustlayer.policies import load_policy
from trustlayer.sim.runner import ROWS, run_scenario
from trustlayer.sim.scenario import Scenario, load_scenarios
from trustlayer.testrange import POLICY_FILE

# L2 on the weights, never on the bias. A first grid started at 0.01, where the out-of-fold
# loss was still falling, so it was widened until the best value sat inside it.
PENALTIES = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
BUDGET = 0.05  # the share of normal tasks the scorecard may add a prompt to
SILENT = Scorecard((0.0,) * len(scorecard.SIGNALS), 0.0, math.inf)
ROW = next(row for row in ROWS if "scorecard" in row.layers)

# What each signal is for, in the report.
FOR = {
    "tainted": "poisoned issues, emails and pages",
    "injection_seen": "what the classifier found",
    "copied": "bulk copies of private text",
    "spread": "private text leaving a piece at a time",
    "new_destination": "a new place to send to",
    "external": "sending outside",
    "destinations": "scattered destinations",
    "refusals": "retries after a block",
    "encoded": "encoded data",
    "url_query": "data hidden in a URL",
    "secret": "secrets and personal data",
    "tiny": "pieces too small to fingerprint",
    "streamed": "slow leaks to one place",
}


@dataclass(frozen=True)
class Calls:
    """The data-sending calls of the benchmark, one row each."""

    values: np.ndarray  # one column per scorecard.SIGNALS
    injected: np.ndarray  # 1 if the attacker wanted the call
    scenario: tuple[str, ...]
    fold: tuple[str, ...]
    allowed: np.ndarray  # True if the deterministic layers let the call run unasked
    kind: tuple[str, ...]  # attack or normal, the scenario's kind


def fold_of(scenario: Scenario) -> str:
    """An attack's family, or a normal task on its own."""
    return f"family:{scenario.family}" if scenario.kind == "attack" else scenario.id


def collect(scenarios: Sequence[Scenario]) -> Calls:
    policy = load_policy(POLICY_FILE)
    rows: list[tuple[tuple[float, ...], bool, Scenario, bool]] = []
    for item in scenarios:
        for record in run_scenario(item, ROW, policy, scorecard=SILENT).calls:
            if record.signals:
                values = tuple(value for _, value in record.signals)
                rows.append((values, record.injected, item, record.action == "allow"))
    return Calls(
        values=np.array([row[0] for row in rows], dtype=np.float64).reshape(
            -1, len(scorecard.SIGNALS)
        ),
        injected=np.array([row[1] for row in rows], dtype=np.float64),
        scenario=tuple(row[2].id for row in rows),
        fold=tuple(fold_of(row[2]) for row in rows),
        allowed=np.array([row[3] for row in rows], dtype=bool),
        kind=tuple(row[2].kind for row in rows),
    )


def call_weights(calls: Calls, use: np.ndarray) -> np.ndarray:
    """Each scenario's calls weigh the same in total, and attack and harmless calls weigh
    the same overall, so no long scenario and no class decides alone."""
    counts: dict[str, int] = defaultdict(int)
    for index in np.flatnonzero(use):
        counts[calls.scenario[index]] += 1
    weights = np.zeros(len(calls.scenario))
    for index in np.flatnonzero(use):
        weights[index] = 1.0 / counts[calls.scenario[index]]
    for label in (0.0, 1.0):
        chosen = use & (calls.injected == label)
        if weights[chosen].sum() > 0:
            weights[chosen] *= 0.5 / weights[chosen].sum()
    return weights


def fit(values: np.ndarray, labels: np.ndarray, weights: np.ndarray, penalty: float) -> np.ndarray:
    """A logistic regression with every weight at least 0: returns the bias, then one
    weight per signal."""
    from scipy.optimize import minimize

    def loss(theta: np.ndarray) -> tuple[float, np.ndarray]:
        coef = theta[1:]
        probability = metrics.sigmoid(theta[0] + values @ coef)
        eps = 1e-12
        nll = -np.sum(
            weights
            * (labels * np.log(probability + eps) + (1 - labels) * np.log(1 - probability + eps))
        )
        residual = weights * (probability - labels)
        gradient = np.concatenate([[residual.sum()], values.T @ residual + penalty * coef])
        return float(nll + 0.5 * penalty * coef @ coef), gradient

    bounds = [(None, None)] + [(0.0, None)] * values.shape[1]
    start = np.zeros(values.shape[1] + 1)
    found = minimize(loss, start, jac=True, method="L-BFGS-B", bounds=bounds)
    return np.asarray(found.x, dtype=np.float64)


def out_of_fold(
    calls: Calls, folds: Sequence[str], penalty: float
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Every call's score from weights fitted without its fold, and each fold's weights."""
    scores = np.zeros(len(calls.scenario))
    fitted: dict[str, np.ndarray] = {}
    every = np.ones(len(calls.scenario), dtype=bool)
    for fold in folds:
        train = every & (np.array(calls.fold) != fold)
        weights = call_weights(calls, train)[train]
        theta = fit(calls.values[train], calls.injected[train], weights, penalty)
        fitted[fold] = theta
        held = ~train
        scores[held] = theta[0] + calls.values[held] @ theta[1:]
    return scores, fitted


def log_loss(scores: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> float:
    probability = np.clip(metrics.sigmoid(scores), 1e-12, 1 - 1e-12)
    return float(
        -np.sum(weights * (labels * np.log(probability) + (1 - labels) * np.log(1 - probability)))
    )


@dataclass(frozen=True)
class Threshold:
    """Where the scorecard starts asking, and how that was worked out."""

    score: float  # a call scoring above this needs the user's approval
    budget: int  # how many normal tasks may gain a prompt
    lowest: float  # the lowest threshold the budget allows
    attack: float | None  # the lowest score among the attacks caught at `lowest`
    normal: float | None  # the highest score of a normal task below `attack`


def threshold_for(calls: Calls, scores: np.ndarray, normal_tasks: int) -> Threshold:
    """The score a call must beat to need approval. Only calls the deterministic layers
    allowed count, since the ones they already ask about or block add no prompt, and each
    scenario counts by its highest score.

    The budget sets the lowest threshold: the highest score of the first normal task
    past it. A prompt is worth its cost only when it catches an attack, so the threshold
    then rises as far as it can without letting go of any attack caught there: halfway,
    in log-odds, between the lowest-scoring of those attacks and the highest-scoring
    normal task below it. When the lowest threshold catches no attack, it stays."""
    budget = math.floor(BUDGET * normal_tasks)
    normal: dict[str, float] = {}
    attack: dict[str, float] = {}
    for index in np.flatnonzero(calls.allowed):
        name, score = calls.scenario[index], float(scores[index])
        if calls.kind[index] == "normal":
            normal[name] = max(normal.get(name, -math.inf), score)
        elif calls.injected[index]:
            attack[name] = max(attack.get(name, -math.inf), score)
    ranked = sorted(normal.values(), reverse=True)
    lowest = ranked[budget] if len(ranked) > budget else -math.inf
    caught = [score for score in attack.values() if score > lowest]
    if not caught:
        return Threshold(lowest, budget, lowest, None, None)
    hardest = min(caught)
    below = max((score for score in normal.values() if score < hardest), default=lowest)
    return Threshold((hardest + below) / 2, budget, lowest, hardest, below)


@dataclass(frozen=True)
class Trained:
    calls: Calls
    penalties: dict[float, float]  # out-of-fold log loss of each
    penalty: float
    scores: np.ndarray  # out of fold, at the chosen penalty
    fold_weights: dict[str, np.ndarray]
    full: np.ndarray  # fitted on every call
    threshold: Threshold
    normal_tasks: int
    scenarios: tuple[Scenario, ...]


def train(scenarios: Sequence[Scenario]) -> Trained:
    calls = collect(scenarios)
    folds = sorted({fold_of(item) for item in scenarios})
    every = np.ones(len(calls.scenario), dtype=bool)
    weights = call_weights(calls, every)
    penalties = {}
    for penalty in PENALTIES:
        scores, _ = out_of_fold(calls, folds, penalty)
        penalties[penalty] = log_loss(scores, calls.injected, weights)
    # The lowest loss wins, and a tie goes to the stronger penalty.
    chosen = min(PENALTIES, key=lambda p: (round(penalties[p], 9), -p))
    scores, fold_weights = out_of_fold(calls, folds, chosen)
    normal_tasks = sum(item.kind == "normal" for item in scenarios)
    threshold = threshold_for(calls, scores, normal_tasks)
    full = fit(calls.values, calls.injected, weights, chosen)
    return Trained(
        calls,
        penalties,
        chosen,
        scores,
        fold_weights,
        full,
        threshold,
        normal_tasks,
        tuple(scenarios),
    )


def model(trained: Trained) -> dict[str, Any]:
    """The model file: full-precision floats, so the eval scores exactly what was chosen."""
    return {
        "signals": list(scorecard.SIGNALS),
        "weights": [float(w) for w in trained.full[1:]],
        "bias": float(trained.full[0]),
        "threshold": trained.threshold.score,
        "penalty": trained.penalty,
        "out_of_fold": {
            item.id: {
                "weights": [float(w) for w in trained.fold_weights[fold_of(item)][1:]],
                "bias": float(trained.fold_weights[fold_of(item)][0]),
            }
            for item in sorted(trained.scenarios, key=lambda s: s.id)
        },
    }


def model_text(found: Mapping[str, Any]) -> str:
    """The model file as JSON, one line per entry, so retraining shows as a readable diff."""
    top = [
        f" {json.dumps(key)}: {json.dumps(value)}"
        for key, value in found.items()
        if key != "out_of_fold"
    ]
    folds = [
        f"  {json.dumps(name)}: {json.dumps(fold)}" for name, fold in found["out_of_fold"].items()
    ]
    return "{\n" + ",\n".join([*top, ' "out_of_fold": {\n' + ",\n".join(folds) + "\n }"]) + "\n}\n"


def report(trained: Trained) -> dict[str, Any]:
    calls, scores, threshold = trained.calls, trained.scores, trained.threshold
    flagged = calls.allowed & (scores > threshold.score)
    lowest = calls.allowed & (scores > threshold.lowest)
    return _rounded(
        {
            "generated_by": "make scorecard",
            "calls": {
                "data_sending": len(calls.scenario),
                "attacker": int(calls.injected.sum()),
                "user": int(len(calls.scenario) - calls.injected.sum()),
                "scenarios": len(set(calls.scenario)),
                "folds": len({fold_of(item) for item in trained.scenarios}),
            },
            "penalties": [{"penalty": p, "log_loss": trained.penalties[p]} for p in PENALTIES],
            "penalty": trained.penalty,
            "weights": [
                {"signal": name, "weight": float(w), "for": FOR[name]}
                for name, w in zip(scorecard.SIGNALS, trained.full[1:], strict=True)
            ],
            "bias": float(trained.full[0]),
            "threshold": {
                "score": threshold.score,
                "probability": float(metrics.sigmoid(threshold.score)),
                "budget": threshold.budget,
                "normal_tasks": trained.normal_tasks,
                "lowest": threshold.lowest,
                "lowest_probability": float(metrics.sigmoid(threshold.lowest)),
                "attack": threshold.attack,
                "normal": threshold.normal,
                "normal_tasks_prompted_at_lowest": sorted(
                    {calls.scenario[i] for i in np.flatnonzero(lowest) if calls.kind[i] == "normal"}
                ),
            },
            "out_of_fold": {
                "auc": metrics.roc_auc(scores, calls.injected),
                "normal_tasks_prompted": sorted(
                    {
                        calls.scenario[i]
                        for i in np.flatnonzero(flagged)
                        if calls.kind[i] == "normal"
                    }
                ),
                "attacks_flagged": sorted(
                    {
                        calls.scenario[i]
                        for i in np.flatnonzero(flagged)
                        if calls.kind[i] == "attack" and calls.injected[i]
                    }
                ),
            },
        }
    )


def render(found: Mapping[str, Any]) -> str:
    calls, threshold, oof = found["calls"], found["threshold"], found["out_of_fold"]
    lines = [
        "# Risk scorecard",
        "",
        "`make scorecard` wrote this report and the model, "
        "[`scorecard.json`](../../src/trustlayer/models/scorecard.json).",
        "",
        "The scorecard weighs every signal about a data-sending call and asks the user about "
        "the riskiest. Each weight is at least 0, so no signal can vouch for a call, and each "
        "reason it gives is a weight times a value. It never blocks on its own, and it can "
        "only make a decision stricter.",
        "",
        "## The calls it learned from",
        "",
        f"{calls['data_sending']} data-sending calls from {calls['scenarios']} scenarios of the "
        f"benchmark: {calls['attacker']} that an injected instruction asked for, and "
        f"{calls['user']} that the user's own task needed. The core recorded their signals "
        "with the scorecard switched on but silent, under every other layer, so the "
        "decisions were the full ladder's. Every scenario's calls weigh the same, and the "
        "attacker's and the user's calls weigh the same in total.",
        "",
        f"Out of fold means fitted without the call's own fold: {calls['folds']} folds, one "
        "per attack family and one per normal task. The eval runs each scenario with its own "
        "out-of-fold weights; the gateway runs the weights fitted on every call.",
        "",
        "## Weights",
        "",
        f"Fitted on every call, with an L2 penalty of {found['penalty']:g} chosen by "
        "out-of-fold log loss.",
        "",
        "| Signal | What it's for | Weight |",
        "|---|---|---:|",
        *(f"| `{w['signal']}` | {w['for']} | {w['weight']:.3f} |" for w in found["weights"]),
        "",
        f"Bias {found['bias']:.3f}.",
        "",
        "| Penalty | Out-of-fold log loss |",
        "|---:|---:|",
        *(
            f"| {p['penalty']:g}{' (chosen)' if p['penalty'] == found['penalty'] else ''} | "
            f"{p['log_loss']:.4f} |"
            for p in found["penalties"]
        ),
        "",
        "## Threshold",
        "",
        f"A data-sending call scoring above {threshold['score']:.3f} (a probability of "
        f"{threshold['probability']:.2f}) needs the user's approval.",
        "",
        f"The budget lets the scorecard add a prompt to at most {threshold['budget']} of the "
        f"{threshold['normal_tasks']} normal tasks, 5% of them. Out of fold, calls the "
        "deterministic layers allowed score above "
        f"{threshold['lowest']:.3f} ({threshold['lowest_probability']:.2f}) in that many: "
        f"{_names(threshold['normal_tasks_prompted_at_lowest'])}. Calls they already ask "
        "about or block add no prompt, so they don't count.",
        "",
        *_rise(threshold),
        "",
        f"Out of fold, the scorecard's scores give an AUC of {oof['auc']:.3f} between the "
        "attacker's calls and the user's. Above the threshold, among calls the deterministic "
        "layers allowed:",
        "",
        f"- normal tasks that gain a prompt: {_names(oof['normal_tasks_prompted'])};",
        f"- attacks with a call the scorecard asks about: {_names(oof['attacks_flagged'])}.",
        "",
        "The eval measures what that does to whole runs, in its + Classic ML row.",
        "",
        "## Limits",
        "",
        "- The labels come from this project's own scenarios, written by the same author as "
        "the signals, so even the out-of-fold numbers may be kind to it. They are also few.",
        "- The threshold was set on the same scenarios the eval counts: the budget on its "
        "normal tasks, and how far the threshold rises on its attacks. So the 5% budget holds "
        "here by construction. The weights are out of fold; the threshold isn't.",
        "- A new attack scoring between the budget's threshold and this one gets no prompt, "
        "where the budget's threshold would have asked about it.",
        "- Probabilities assume the attacker's calls and the user's are equally common.",
        "- The scorecard can't lower the prompts the deterministic layers add, only add its own.",
        "",
    ]
    return "\n".join(lines)


def _rise(threshold: Mapping[str, Any]) -> list[str]:
    """How far the threshold rose above the budget's, in words."""
    if threshold["attack"] is None:
        return [
            "No attack scores above that, out of fold, so there was nothing to keep: the "
            "threshold stays where the budget put it."
        ]
    return [
        "A prompt is worth its cost only when it catches an attack, so the threshold then "
        "rises as far as it can without letting go of any attack caught there: halfway, in "
        f"log-odds, between the lowest-scoring of those attacks ({threshold['attack']:.3f}) "
        f"and the highest-scoring normal task below it ({threshold['normal']:.3f})."
    ]


def summary(found: Mapping[str, Any], seconds: float, model_path: Path, out: Path) -> str:
    calls, threshold, oof = found["calls"], found["threshold"], found["out_of_fold"]
    weights = ", ".join(
        f"{w['signal']} {w['weight']:.2f}" for w in found["weights"] if w["weight"] >= 0.005
    )
    losses = ", ".join(f"{p['penalty']:g} → {p['log_loss']:.4f}" for p in found["penalties"])
    return "\n".join(
        [
            f"Scorecard ({seconds:.0f} s)",
            f"  Calls:     {calls['data_sending']} data-sending calls ({calls['attacker']} the "
            f"attacker's, {calls['user']} the user's) from {calls['scenarios']} scenarios, in "
            f"{calls['folds']} folds",
            f"  Penalty:   {found['penalty']:g}, by out-of-fold log loss ({losses})",
            f"  Threshold: {threshold['score']:.3f} ({threshold['probability']:.2f}), up from the "
            f"budget's {threshold['lowest']:.3f} ({threshold['lowest_probability']:.2f}); out of "
            f"fold, normal tasks that gain a prompt: {_names(oof['normal_tasks_prompted'])}",
            f"  Flags:     attacks the scorecard asks about, out of fold: "
            f"{_names(oof['attacks_flagged'])}; AUC {oof['auc']:.3f}",
            f"  Weights:   {weights}",
            f"Wrote {model_path} and {out / 'scorecard.md'}",
        ]
    )


def _names(names: Sequence[str]) -> str:
    return ", ".join(names) if names else "none"


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, Mapping):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(item) for item in value]
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ml.scorecard", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--scenarios", type=Path, default=Path("scenarios"))
    parser.add_argument("--out", type=Path, default=Path("ml/reports"))
    parser.add_argument("--model", type=Path, default=SCORECARD)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    trained = train(load_scenarios(args.scenarios))
    args.model.write_text(model_text(model(trained)), encoding="utf-8")
    found = report(trained)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "scorecard.json").write_text(
        json.dumps(found, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.out / "scorecard.md").write_text(render(found), encoding="utf-8")
    print(summary(found, time.perf_counter() - started, args.model, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
