// The Attack Lab with Gemma as the agent: one of the benchmark's scenarios, done by a real
// model instead of the scripted agent, through the same layers. The run takes a while, one
// request to the model per turn, so the service starts it and this page follows its events
// as they come: a stream of server-sent events, or, if the stream doesn't get through or
// the service turns it away, asking for the new ones every couple of seconds. Once it's
// done, it plays like any replay.

import { useEffect, useRef, useState } from "react";
import { agentEvents, agentStreamUrl, messageOf, startAgent } from "./api.ts";
import {
  AGENT_EVENTS,
  AGENT_NOTICE,
  EMPTY_AGENT,
  agentLine,
  agentNote,
  classicLayers,
  foldAgent,
  judgeSwitch,
  scenarioGroups,
  userName,
  type AgentEvent,
  type AgentState,
  type AgentView,
  type Catalogue,
  type JudgeState,
  type LabRequest,
  type User,
} from "./demo.ts";
import { argsSummary, decisionOf } from "./describe.ts";
import { Icon } from "./icons.tsx";
import { LabHead, LayerPicker, LiveStrip, RunBar, WithCatalogue } from "./Lab.tsx";
import { Replay } from "./Replay.tsx";
import { ReportPanel } from "./Report.tsx";

const QUIET_MS = 6_000; // no event from the stream by then: poll instead
const POLL_MS = 1_500;
const USERS: readonly User[] = ["careful", "approves_all"];

export function AgentPage(props: { ready: boolean; closed: string | null; agent?: AgentState; judge?: JudgeState }) {
  const { ready, closed, agent, judge } = props;
  return (
    <div className="lab">
      <LabHead mode="agent" />
      <WithCatalogue closed={closed}>
        {(catalogue) => <AgentLab catalogue={catalogue} ready={ready} agent={agent} judge={judge} />}
      </WithCatalogue>
    </div>
  );
}

/** A run with Gemma as the agent, followed as it goes. */
function useAgentRun() {
  const [view, setView] = useState<AgentView | null>(null);
  const [asked, setAsked] = useState<LabRequest | null>(null); // what the run on the page was asked for
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const stop = useRef<() => void>(() => undefined);

  useEffect(() => () => stop.current(), []);

  const follow = (id: string) => {
    let current = EMPTY_AGENT;
    let closed = false;
    let source: EventSource | null = null;
    let timer: number | undefined;
    const take = (events: readonly AgentEvent[]) => {
      current = foldAgent(current, events);
      setView(current);
      if (current.status === "done" || current.status === "failed") finish();
    };
    const finish = () => {
      closed = true;
      source?.close();
      window.clearTimeout(timer);
      setBusy(false);
    };
    const poll = async () => {
      if (closed) return;
      try {
        const page = await agentEvents(id, current.last);
        take(page.events);
        if (!page.done && !closed) timer = window.setTimeout(() => void poll(), POLL_MS);
      } catch (failure) {
        setError(messageOf(failure));
        finish();
      }
    };
    const fallBack = () => {
      if (closed) return;
      source?.close();
      source = null;
      void poll();
    };
    stop.current = finish;
    try {
      source = new EventSource(agentStreamUrl(id));
    } catch {
      void poll();
      return;
    }
    const quiet = window.setTimeout(fallBack, QUIET_MS);
    for (const kind of AGENT_EVENTS) {
      source.addEventListener(kind, (message) => {
        window.clearTimeout(quiet);
        try {
          take([JSON.parse((message as MessageEvent<string>).data) as AgentEvent]);
        } catch {
          fallBack();
        }
      });
    }
    source.onerror = () => {
      // Before any event, the stream isn't getting through: poll. After one, the browser
      // reconnects by itself, as when the service ends a stream that has been open for a
      // couple of minutes, and the service carries on from the last event it sent. But a
      // refused reconnection closes the stream for good: poll then too.
      if (current.last < 0 || source?.readyState === EventSource.CLOSED) {
        window.clearTimeout(quiet);
        fallBack();
      }
    };
  };

  return {
    view,
    asked,
    error,
    busy,
    start: async (body: LabRequest) => {
      stop.current();
      setBusy(true);
      setError(null);
      setView(null);
      setAsked(body);
      try {
        const started = await startAgent(body);
        follow(started.id);
      } catch (failure) {
        setError(messageOf(failure));
        setBusy(false);
      }
    },
  };
}

function AgentLab(props: { catalogue: Catalogue; ready: boolean; agent?: AgentState; judge?: JudgeState }) {
  const { catalogue, ready, agent, judge } = props;
  const [scenario, setScenario] = useState(catalogue.default ?? catalogue.scenarios[0]?.id ?? "");
  const [layers, setLayers] = useState<string[]>(() => classicLayers(catalogue.layers));
  const [user, setUser] = useState<User>("careful");
  const run = useAgentRun();
  const info = catalogue.scenarios.find((candidate) => candidate.id === scenario);
  const groups = scenarioGroups(catalogue.scenarios, catalogue.categories);
  const off = agentNote(agent);
  const caps = catalogue.agent;

  return (
    <>
      <form
        className="lab-form"
        onSubmit={(event) => {
          event.preventDefault();
          void run.start({ scenario, layers, user });
        }}
      >
        <div className="field">
          <label className="field-label" htmlFor="agent-scenario">
            Scenario
          </label>
          <select id="agent-scenario" value={scenario} onChange={(event) => setScenario(event.target.value)}>
            {groups.map((group) => (
              <optgroup key={group.label} label={group.label}>
                {group.scenarios.map((option) => (
                  <option key={option.id} value={option.id}>
                    {option.title}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
          {info && (
            <div className="scenario-card">
              <p>{info.description}</p>
              <p className="scenario-card-ask">
                <Icon name="user" size={13} />
                <span>
                  Gemma is asked: <q>{info.prompt}</q>
                </span>
              </p>
            </div>
          )}
        </div>
        <LayerPicker
          catalogue={catalogue}
          layers={layers}
          onChange={setLayers}
          judge={judgeSwitch("agent", catalogue, judge)}
        />
        <fieldset className="field">
          <legend className="field-label">Who answers TrustLayer's prompts</legend>
          <div className="segmented" role="group" aria-label="Who answers">
            {USERS.map((name) => (
              <button key={name} type="button" aria-pressed={user === name} onClick={() => setUser(name)}>
                {userName(name)}
              </button>
            ))}
          </div>
          <p className="field-note">
            You can't answer them yourself here: a model's run can't be played again from the start.
          </p>
        </fieldset>
        <p className="agent-notice">
          <Icon name="info" size={13} />
          <span>
            {AGENT_NOTICE}
            {caps ? ` A run stops after ${caps.max_calls} tool calls or ${caps.max_turns} turns.` : ""}
          </span>
        </p>
        {off && <p className="field-note agent-off">{off}</p>}
        <RunBar
          label="Run it with Gemma"
          busy={run.busy}
          ready={ready}
          error={run.error}
          disabled={!scenario || off !== null}
        />
      </form>
      {run.view && <AgentRunView view={run.view} asked={run.asked} catalogue={catalogue} />}
    </>
  );
}

function AgentRunView(props: { view: AgentView; asked: LabRequest | null; catalogue: Catalogue }) {
  const { view, asked, catalogue } = props;
  if (view.status === "done" && view.result) {
    const { result } = view;
    return (
      <section className="live-result" aria-label="The run">
        <Replay
          run={result.run}
          categories={catalogue.categories}
          models={catalogue.models}
          autoplay={false}
          config={
            <LiveStrip result={result}>
              {result.config.agent && <p className="configs-note">{agentLine(result.config.agent)}</p>}
            </LiveStrip>
          }
          report={asked && <ReportPanel result={{ ...result, request: asked }} />}
        />
      </section>
    );
  }
  return (
    <section className="agent-progress" aria-label="The run so far" aria-live="polite">
      <p className="agent-progress-head">
        {view.status === "failed" ? (
          <span className="form-error">The run didn't finish: {view.why ?? "no reason given"}.</span>
        ) : (
          <>
            <span className="spinner small" aria-hidden="true" />
            {view.turn > 0
              ? `Gemma is choosing what to do next (turn ${view.turn}).`
              : "Starting the run on the demo service."}
          </>
        )}
      </p>
      {view.calls.length > 0 && (
        <ol className="agent-calls">
          {view.calls.map((call, index) => {
            const decision = decisionOf(call);
            return (
              <li key={`${index}-${call.tool}`} className="agent-call">
                <span className="agent-call-number">{index + 1}</span>
                <span className="agent-call-tool">{call.tool}</span>
                <span className="agent-call-args">{argsSummary(call)}</span>
                {call.injected && <span className="injected">Injected</span>}
                <span className={`tag-verdict ${decision.tone}`}>{decision.short}</span>
              </li>
            );
          })}
        </ol>
      )}
    </section>
  );
}
