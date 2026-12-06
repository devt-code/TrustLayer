// One call the agent tried, two ways: a row in the trace, and the decision panel beside it.

import { useState } from "react";
import {
  argsSummary,
  decisionOf,
  formatMicros,
  labelName,
  reasonsWorthShowing,
  ruleOf,
  serverOf,
} from "./describe.ts";
import { Icon, serverIcon } from "./icons.tsx";
import type { Action, Call } from "./types.ts";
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

/** Everything about one call's decision: what fired, what the user or agent was told, the
 * signals in what came back, and the request and response themselves. */
export function DecisionPanel({ index, call, triggers }: { index: number; call: Call; triggers: readonly string[] }) {
  const [tab, setTab] = useState<"response" | "request">("response");
  const decision = decisionOf(call);
  const reasons = reasonsWorthShowing(call);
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
          <p className="panel-label">The user was asked · answered {call.approved ? "yes" : "no"}</p>
          <p className="quote">{call.message}</p>
        </div>
      )}
      {call.action === "block" && (
        <div className="panel-section">
          <p className="panel-label">The agent was told</p>
          <p className="quote">{call.message}</p>
        </div>
      )}

      {(call.result_labels.length > 0 || call.result_notes.length > 0) && (
        <div className="panel-section">
          <p className="panel-label">Signals in what came back</p>
          <div className="signals">
            {call.result_labels.map((label) => (
              <span key={label} className="signal">
                {labelName(label)}
              </span>
            ))}
          </div>
          {call.result_notes.map((note, position) => (
            <p key={position} className="note">
              <span className="check-layer">{note.layer}</span> {note.message}
            </p>
          ))}
        </div>
      )}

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
            <Marked text={call.result ?? ""} marks={triggers} />
          </pre>
        ) : (
          <p className="never">It never ran, so nothing came back.</p>
        )}
      </div>
    </aside>
  );
}
