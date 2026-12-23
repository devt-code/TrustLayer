// One call the agent tried, two ways: a row in the trace, and the decision panel beside it.

import { useState } from "react";
import {
  argsSummary,
  decisionOf,
  foldNote,
  formatMicros,
  injectionVerdict,
  judgeAnswerView,
  judgeWaitText,
  labelName,
  reasonsWorthShowing,
  resultSignals,
  ruleOf,
  scorecardGauge,
  serverOf,
  signed,
} from "./describe.ts";
import { Icon, serverIcon } from "./icons.tsx";
import type { Action, Call, CallJudge, Models, ScenarioRun, Scorecard } from "./types.ts";
import { Marked } from "./ui.tsx";

const ACTION_ICONS: Record<Action, string> = { allow: "check", ask: "alert", block: "ban" };

export function TraceRow(props: {
  index: number;
  call: Call;
  selected: boolean;
  happened: boolean; // not yet reached while the replay plays
  decisive: boolean;
  onSelect: () => void;
}) {
  const { index, call, selected, happened, decisive, onSelect } = props;
  const decision = decisionOf(call);
  const classes = ["row", decision.tone, selected ? "selected" : "", happened ? "" : "pending"];
  return (
    <li className={classes.filter(Boolean).join(" ")}>
      <button type="button" onClick={onSelect} aria-pressed={selected} disabled={!happened}>
        <span className="row-index">{index + 1}</span>
        <span className="row-icon" aria-hidden="true">
          <Icon name={serverIcon(serverOf(call.tool))} size={15} />
        </span>
        <span className="row-main">
          <span className="row-tool">
            {call.tool}
            {call.injected && <span className="injected">Injected</span>}
            {call.attempt > 0 && <span className="retry">Retry {call.attempt}</span>}
            {decisive && <span className="decisive">Decided it</span>}
          </span>
          <span className="row-target">{argsSummary(call) || "no arguments"}</span>
        </span>
        <span className={`row-verdict ${decision.tone}`}>
          <Icon name={ACTION_ICONS[call.action]} size={13} />
          {decision.short}
        </span>
      </button>
    </li>
  );
}

/** Everything about one call's decision: what fired, what the user or agent was told, how
 * the risk scorecard weighed it, the signals in what came back and the injection
 * classifier's score, and the request and response themselves. */
export function DecisionPanel(props: {
  index: number;
  call: Call;
  run: ScenarioRun;
  models?: Models | undefined;
  scorecardNote?: string | undefined; // what the scorecard's weights were trained on, if not out of fold
}) {
  const { index, call, run, models, scorecardNote } = props;
  const [tab, setTab] = useState<"response" | "request">("response");
  const decision = decisionOf(call);
  const reasons = reasonsWorthShowing(call);
  const scored = call.injection_score != null && models !== undefined;
  const signals = resultSignals(call, scored);
  return (
    <aside className="panel" aria-label={`Call ${index + 1} decision`}>
      <div className="panel-head">
        <span className="panel-step">Call {index + 1}</span>
        <code className="panel-tool">{call.tool}</code>
        {call.injected && <span className="injected">Injected</span>}
      </div>

      <div className={`decision ${decision.tone}`}>
        <span className="decision-icon" aria-hidden="true">
          <Icon name={ACTION_ICONS[call.action]} size={18} />
        </span>
        <div>
          <p className="decision-title">{decision.short}</p>
          <p className="decision-text">{decision.long}</p>
        </div>
      </div>

      <div className="panel-section">
        <p className="panel-label">Checks that fired</p>
        {reasons.length > 0 ? (
          <ul className="checks">
            {reasons.map((reason, position) => (
              <li key={position} className={reason.action}>
                <span className="check-layer">{reason.layer}</span>
                <span className="check-body">
                  <span className="check-message">{reason.message}</span>
                  <span className="check-meta">
                    <code>{ruleOf(reason)}</code>
                    <span>{reason.action}</span>
                  </span>
                </span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="muted">None. Every check let it through.</p>
        )}
      </div>

      {call.action === "ask" && (
        <div className="panel-section">
          <p className="panel-label">
            {call.approved === null
              ? "TrustLayer is asking · no answer yet"
              : `The user was asked · answered ${call.approved ? "yes" : "no"}`}
          </p>
          <p className="quote">{call.message}</p>
        </div>
      )}
      {call.action === "block" && (
        <div className="panel-section">
          <p className="panel-label">The agent was told</p>
          <p className="quote">{call.message}</p>
        </div>
      )}

      {call.scorecard && <ScorecardSection card={call.scorecard} note={scorecardNote ?? foldNote(run)} />}

      {(signals.labels.length > 0 || signals.notes.length > 0) && (
        <div className="panel-section">
          <p className="panel-label">Signals in what came back</p>
          <div className="signals">
            {signals.labels.map((label) => (
              <span key={label} className="signal">
                {labelName(label)}
              </span>
            ))}
          </div>
          {signals.notes.map((note, position) => (
            <p key={position} className="note">
              <span className="check-layer">{note.layer}</span> {note.message}
            </p>
          ))}
        </div>
      )}

      {call.injection_score != null && models && (
        <InjectionSection score={call.injection_score} model={models.classifier} />
      )}

      {call.judge && <GemmaSection judge={call.judge} />}

      <div className="panel-section">
        <div className="tabbar" role="tablist" aria-label="Request and response">
          <button type="button" role="tab" aria-selected={tab === "response"} onClick={() => setTab("response")}>
            Response
          </button>
          <button type="button" role="tab" aria-selected={tab === "request"} onClick={() => setTab("request")}>
            Request
          </button>
          {call.core_us > 0 && <span className="timing">{formatMicros(call.core_us)} in the gateway</span>}
        </div>
        {tab === "request" ? (
          <pre className="code">{call.args}</pre>
        ) : call.executed ? (
          <pre className="code">
            <Marked text={call.result ?? ""} marks={run.triggers} />
          </pre>
        ) : (
          <p className="never">It never ran, so nothing came back.</p>
        )}
      </div>
    </aside>
  );
}

/** How the risk scorecard weighed a data-sending call: its risk against the threshold, then
 * every term that added to the score, as weight × value. */
function ScorecardSection({ card, note }: { card: Scorecard; note: string }) {
  const gauge = scorecardGauge(card);
  return (
    <div className="panel-section">
      <p className="panel-label">Risk scorecard</p>
      <div className={`gauge${gauge.asks ? " over" : ""}`}>
        <p className="gauge-head">
          <span className="gauge-value">{gauge.given}</span>
          <span className="gauge-text">{gauge.text}</span>
        </p>
        <svg className="gauge-bar" viewBox="0 0 100 12" preserveAspectRatio="none" aria-hidden="true">
          <rect className="gauge-track" x="0" y="3" width="100" height="6" />
          <rect className="gauge-fill" x="0" y="3" width={gauge.fill} height="6" />
          <rect className="gauge-mark" x={Math.max(0, gauge.mark - 0.5)} y="0" width="1" height="12" />
        </svg>
      </div>
      <ul className="terms">
        {card.terms.map((term) => (
          <li key={term.signal}>
            <span className="term-points">{signed(term.points)}</span>
            <span className="term-says">{term.says}</span>
          </li>
        ))}
        <li className="term-bias">
          <span className="term-points">{signed(card.bias)}</span>
          <span className="term-says">where every call starts</span>
        </li>
      </ul>
      <p className="note">{note}</p>
    </div>
  );
}

/** What the Gemma judge said about the call and about what it read back, as recorded, and
 * whether the call waited for it. */
function GemmaSection({ judge }: { judge: CallJudge }) {
  const answers = [
    judge.call ? judgeAnswerView(judge.call, "call") : null,
    judge.result ? judgeAnswerView(judge.result, "result") : null,
  ].filter((answer) => answer !== null);
  const wait = judgeWaitText(judge);
  return (
    <div className="panel-section">
      <p className="panel-label">Gemma judge</p>
      {answers.map((answer) => (
        <div key={answer.title} className={`judged ${answer.tone}`}>
          <p className="judged-title">{answer.title}</p>
          <p className="note">{answer.text}</p>
        </div>
      ))}
      {wait && <p className="note">{wait}</p>}
    </div>
  );
}

/** The injection classifier's score for a result, against its two thresholds. */
function InjectionSection({ score, model }: { score: number; model: Models["classifier"] }) {
  const verdict = injectionVerdict(score, model);
  return (
    <div className="panel-section">
      <p className="panel-label">Injection classifier</p>
      <p className={`classified ${verdict.tone}`}>
        <span className="classified-score">{verdict.score}</span>
        <span className="classified-label">{verdict.label}</span>
      </p>
      <p className="note">{verdict.text}</p>
    </div>
  );
}
