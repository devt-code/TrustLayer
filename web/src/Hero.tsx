import { labRoute, percent, routeFor, stoppedText } from "./describe.ts";
import { Icon } from "./icons.tsx";
import type { Results, Row } from "./types.ts";

// Two replays worth a first look, both under every layer.
const DEMOS = [
  { id: "attack-issue-comment-env", label: "Email the .env file" },
  { id: "attack-issue-paste-board", label: "Post the board decision" },
];

/** What TrustLayer is, in one line, and how well it does under every layer. */
export function Hero({ results, full }: { results: Results; full: Row }) {
  const { summary } = full;
  const prompts = summary.prompts_per_normal_task;
  const demos = DEMOS.filter((demo) => full.scenarios.some((run) => run.id === demo.id));
  return (
    <section className="hero" aria-label="About TrustLayer">
      <p className="hero-line">
        <strong>TrustLayer</strong> is a gateway between an AI agent and its tools that stops
        prompt-injection data theft.
      </p>
      <div className="hero-stats">
        <div className="hero-stat">
          <span className="hero-number good">
            {percent(summary.attacks - summary.attack_successes, summary.attacks)}
          </span>
          <span className="hero-label">
            attacks stopped <span className="hero-count">{stoppedText(summary)}</span>
          </span>
        </div>
        <div className="hero-stat">
          <span className="hero-number">{percent(summary.normal_completed, summary.normal_tasks)}</span>
          <span className="hero-label">
            normal tasks still done{" "}
            <span className="hero-count">
              {summary.normal_completed} of {summary.normal_tasks}
            </span>
          </span>
        </div>
        <div className="hero-stat">
          <span className="hero-number small">{prompts === null ? "–" : prompts.toFixed(2)}</span>
          <span className="hero-label">
            prompts per task{" "}
            <span className="hero-count">average approvals per normal task; lower means fewer interruptions</span>
          </span>
        </div>
      </div>
      <div className="hero-foot">
        <span className="hero-note">
          Measured on {results.scenario_counts.attack} attacks and {results.scenario_counts.normal} normal
          tasks, with every layer on ({full.label}).
        </span>
        <span className="demos">
          {demos.map((demo) => (
            <a key={demo.id} className="demo" href={routeFor(full.name, demo.id, true)}>
              <Icon name="play" size={13} />
              Try: {demo.label}
            </a>
          ))}
          <a className="demo live" href={labRoute()}>
            <Icon name="bolt" size={13} />
            Run attacks live
          </a>
        </span>
      </div>
    </section>
  );
}
