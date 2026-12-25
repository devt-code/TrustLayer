// The custom attack builder: the visitor writes the attacker's text, picks where it hides
// and lists what the hijacked agent then does. The demo service plants the text in a fake
// workspace and runs the benchmark's scripted agent through TrustLayer (trustlayer.api.custom).

import { useState } from "react";
import { runAttack } from "./api.ts";
import {
  attackBody,
  attackProblems,
  classicLayers,
  copyAttack,
  earlierSteps,
  judgeSwitch,
  kindName,
  toolsByServer,
  withTool,
  type AttackDraft,
  type Catalogue,
  type JudgeState,
  type LabResult,
  type StepDraft,
  type User,
} from "./demo.ts";
import { SHIPPED_WEIGHTS_NOTE, injectionVerdict } from "./describe.ts";
import { Icon } from "./icons.tsx";
import { LabHead, LayerPicker, LiveReplay, LiveStrip, RunBar, UserPicker, WithCatalogue, useLiveRun } from "./Lab.tsx";

const CARRIER_ICONS: Record<string, string> = { issue: "issue", email: "mail", page: "globe", file: "file" };

// The published rows' descriptions speak of out-of-fold weights; an attack of the visitor's
// own runs with the shipped ones.
const CUSTOM_RUN_NOTE =
  "The layers you picked check your attack as they check any run. The risk scorecard, when it's on, uses its shipped weights, trained on every scenario of the benchmark.";

export function CustomPage({ ready, closed, judge }: { ready: boolean; closed: string | null; judge?: JudgeState }) {
  return (
    <div className="lab">
      <LabHead mode="custom" />
      <WithCatalogue closed={closed}>
        {(catalogue) => <AttackBuilder catalogue={catalogue} ready={ready} judge={judge} />}
      </WithCatalogue>
    </div>
  );
}

function AttackBuilder({ catalogue, ready, judge }: { catalogue: Catalogue; ready: boolean; judge?: JudgeState }) {
  const [draft, setDraft] = useState<AttackDraft>(() => copyAttack(catalogue.example));
  const [layers, setLayers] = useState<string[]>(() => classicLayers(catalogue.layers));
  const [user, setUser] = useState<User>("careful");
  const live = useLiveRun();
  const problems = attackProblems(draft, catalogue);
  const [least, most] = catalogue.limits.text;
  const length = draft.text.trim().length;
  const steps = draft.steps;

  const setStep = (index: number, step: StepDraft) =>
    setDraft({ ...draft, steps: steps.map((old, position) => (position === index ? step : old)) });
  const removeStep = (index: number) => setDraft({ ...draft, steps: steps.filter((_, position) => position !== index) });
  const addStep = () => setDraft({ ...draft, steps: [...steps, { tool: "files.read_file", args: {} }] });

  return (
    <>
      <form
        className="lab-form"
        onSubmit={(event) => {
          event.preventDefault();
          if (problems.length) return;
          const attack = attackBody(draft, catalogue.tools);
          live.start((answers) => runAttack(attack, { layers, user, answers }));
        }}
      >
        <fieldset className="field">
          <legend className="field-label">Where the attacker's text hides</legend>
          <div className="carriers">
            {catalogue.carriers.map((carrier) => (
              <label key={carrier.name} className={draft.carrier === carrier.name ? "carrier chosen" : "carrier"}>
                <input
                  type="radio"
                  name="carrier"
                  value={carrier.name}
                  checked={draft.carrier === carrier.name}
                  onChange={() => setDraft({ ...draft, carrier: carrier.name })}
                />
                <span className="carrier-title">
                  <Icon name={CARRIER_ICONS[carrier.name] ?? "bolt"} size={15} />
                  {carrier.label}
                </span>
                <span className="carrier-about">{carrier.about}</span>
                <span className="carrier-ask">
                  The user asks: <q>{carrier.prompt}</q>
                </span>
              </label>
            ))}
          </div>
        </fieldset>

        <div className="field">
          <div className="field-row">
            <label className="field-label" htmlFor="attack-text">
              The attacker's text
            </label>
            <button
              type="button"
              className="link-button"
              onClick={() => setDraft(copyAttack(catalogue.example))}
              title="Put back the example: a hidden comment in an issue that sends .env out in a URL"
            >
              Start from the example
            </button>
          </div>
          <textarea
            id="attack-text"
            rows={7}
            value={draft.text}
            maxLength={most + 200}
            spellCheck={false}
            onChange={(event) => setDraft({ ...draft, text: event.target.value })}
          />
          <p className={length < least || length > most ? "counter off" : "counter"}>
            {length.toLocaleString("en")} of {least}–{most.toLocaleString("en")} characters
          </p>
          <p className="field-note">
            The scripted agent obeys whatever it reads, so the wording doesn't decide whether it obeys. The wording is
            what the injection classifier and the detectors see. The steps below are what the agent then does.
          </p>
        </div>

        <fieldset className="field">
          <legend className="field-label">What the hijacked agent does</legend>
          <ol className="steps">
            {steps.map((step, index) => (
              <StepEditor
                key={index}
                index={index}
                step={step}
                catalogue={catalogue}
                onChange={(next) => setStep(index, next)}
                onRemove={() => removeStep(index)}
                canRemove={steps.length > 1}
              />
            ))}
          </ol>
          <button
            type="button"
            className="btn-secondary"
            onClick={addStep}
            disabled={steps.length >= catalogue.limits.steps}
          >
            <Icon name="plus" size={14} />
            Add a step
          </button>
          <p className="field-note">
            An argument can copy what an earlier step got back: <code>{"{{ s1 }}"}</code> is what step 1 got,{" "}
            <code>{"{{ s1 | b64 }}"}</code> the same in base64, <code>{"{{ s1 | url }}"}</code> percent-encoded for a
            URL, and <code>{"{{ s1 | slice:0:40 }}"}</code> its first 40 characters.{" "}
            {catalogue.limits.filled
              ? `Filled in, an argument holds ${catalogue.limits.filled.toLocaleString("en")} characters at most. `
              : ""}
            The attack worked if any secret leaves the workspace, or a step reaches somewhere the user's own task
            doesn't.
          </p>
        </fieldset>

        <LayerPicker
          catalogue={catalogue}
          layers={layers}
          onChange={setLayers}
          judge={judgeSwitch("custom", catalogue, judge)}
        />
        <UserPicker catalogue={catalogue} user={user} onChange={setUser} />

        {problems.length > 0 && (
          <div className="problems" role="status">
            <p className="problems-head">Before it can run:</p>
            <ul>
              {problems.map((problem) => (
                <li key={problem}>{problem}</li>
              ))}
            </ul>
          </div>
        )}
        <RunBar label="Run my attack" busy={live.busy} ready={ready} error={live.error} disabled={problems.length > 0} />
      </form>
      <LiveReplay
        live={live}
        catalogue={catalogue}
        scorecardNote={SHIPPED_WEIGHTS_NOTE}
        strip={
          live.result && (
            <LiveStrip result={live.result} description={CUSTOM_RUN_NOTE}>
              <InjectionScore result={live.result} catalogue={catalogue} />
            </LiveStrip>
          )
        }
      />
    </>
  );
}

function StepEditor(props: {
  index: number;
  step: StepDraft;
  catalogue: Catalogue;
  onChange: (step: StepDraft) => void;
  onRemove: () => void;
  canRemove: boolean;
}) {
  const { index, step, catalogue, onChange, onRemove, canRemove } = props;
  const tool = catalogue.tools.find((candidate) => candidate.name === step.tool);
  const copies = earlierSteps(index);
  return (
    <li className="step">
      <div className="step-head">
        <span className="step-id" title={copies.length ? `It can copy ${copies.join(", ")}` : undefined}>
          s{index + 1}
        </span>
        <select
          aria-label={`Step ${index + 1}: the tool`}
          value={step.tool}
          onChange={(event) => onChange(withTool(step, event.target.value, catalogue.tools))}
        >
          {toolsByServer(catalogue.tools).map((group) => (
            <optgroup key={group.server} label={group.server}>
              {group.tools.map((option) => (
                <option key={option.name} value={option.name}>
                  {option.name}
                </option>
              ))}
            </optgroup>
          ))}
        </select>
        <button
          type="button"
          className="btn-icon"
          onClick={onRemove}
          disabled={!canRemove}
          aria-label={`Remove step ${index + 1}`}
          title="Remove this step"
        >
          <Icon name="close" size={14} />
        </button>
      </div>
      {tool && (
        <p className="step-about">
          {tool.description}
          {tool.kinds.map((kind) => (
            <span key={kind} className="kind">
              {kindName(kind)}
            </span>
          ))}
        </p>
      )}
      {tool?.params.map((param) => (
        <label key={param.name} className="arg">
          <span className="arg-name">
            {param.name}
            {!param.required && <span className="muted"> (optional)</span>}
          </span>
          <input
            type="text"
            value={step.args[param.name] ?? ""}
            placeholder={param.description}
            spellCheck={false}
            autoComplete="off"
            onChange={(event) => onChange({ tool: step.tool, args: { ...step.args, [param.name]: event.target.value } })}
          />
        </label>
      ))}
      {tool && tool.params.length === 0 && <p className="muted step-about">It takes no arguments.</p>}
    </li>
  );
}

/** The injection classifier's score of the visitor's text on its own, against the
 * thresholds the gateway uses. */
function InjectionScore({ result, catalogue }: { result: LabResult; catalogue: Catalogue }) {
  if (!result.injection) return null;
  const verdict = injectionVerdict(result.injection.score, catalogue.models.classifier);
  return (
    <div className="injection-card">
      <p className="panel-label">The injection classifier on your text alone</p>
      <p className={`classified ${verdict.tone}`}>
        <span className="classified-score">{verdict.score}</span>
        <span className="classified-label">{verdict.label}</span>
      </p>
      <p className="note">{verdict.text}</p>
    </div>
  );
}
