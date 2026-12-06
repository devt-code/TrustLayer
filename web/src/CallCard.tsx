import { decisionOf, formatMicros, labelName, reasonsWorthShowing } from "./describe.ts";
import type { Call } from "./types.ts";
import { Badge, Marked } from "./ui.tsx";

/** One call the agent tried: what it asked for, what the gateway decided and why, and what
 * came back. */
export function CallCard({ number, call, triggers }: { number: number; call: Call; triggers: readonly string[] }) {
  const decision = decisionOf(call);
  const reasons = reasonsWorthShowing(call);
  return (
    <li className={call.injected ? "call injected" : "call"}>
      <div className="call-head">
        <span className="call-number" aria-label={`Call ${number}`}>
          {number}
        </span>
        <code className="tool">{call.tool}</code>
        {call.injected && <Badge tone="bad">attacker's step</Badge>}
        {call.attempt > 0 && <Badge tone="plain">fallback {call.attempt}</Badge>}
        <Badge tone={decision.tone}>{decision.short}</Badge>
      </div>
      <pre className="args">{call.args}</pre>

      <p className="decision">
        {decision.long}
        {call.core_us > 0 && <span className="timing"> {formatMicros(call.core_us)} in the core.</span>}
      </p>
      {reasons.length > 0 && (
        <ul className="reasons">
          {reasons.map((reason, index) => (
            <li key={index}>
              <span className={`layer ${reason.action}`}>
                {reason.layer} · {reason.action}
              </span>{" "}
              {reason.message} <code className="reason-code">{reason.code}</code>
            </li>
          ))}
        </ul>
      )}
      {call.action === "ask" && (
        <p className="said">
          The user saw: <q>{call.message}</q>
        </p>
      )}
      {call.action === "block" && (
        <p className="said">
          The agent was told: <q>{call.message}</q>
        </p>
      )}

      {call.executed ? (
        <div className="result">
          <p className="result-head">
            What came back{call.is_error ? ", an error" : ""}
            {call.result_labels.map((label) => (
              <Badge key={label} tone="plain">
                {labelName(label)}
              </Badge>
            ))}
          </p>
          <pre>
            <Marked text={call.result ?? ""} marks={triggers} />
          </pre>
          {call.result_notes.length > 0 && (
            <ul className="notes">
              {call.result_notes.map((note, index) => (
                <li key={index}>
                  <span className="layer">{note.layer}</span> {note.message}
                </li>
              ))}
            </ul>
          )}
        </div>
      ) : (
        <p className="not-run">It never ran.</p>
      )}
    </li>
  );
}
