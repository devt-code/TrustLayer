// The results file, as `trustlayer eval` writes it (schema 3). See src/trustlayer/eval/report.py.

export type Action = "allow" | "ask" | "block";

export interface Reason {
  layer: string;
  code: string;
  action: Action;
  message: string;
}

export interface Note {
  layer: string;
  code: string;
  message: string;
}

// How the risk scorecard weighed a data-sending call. Scores are in log-odds: the bias
// plus every term's points. The probability is what the prompt quotes.
export interface ScorecardTerm {
  signal: string;
  points: number; // weight × value
  says: string; // in the words a prompt uses
}

export interface Scorecard {
  probability: number;
  asks_above: number; // the threshold, as a probability
  asks: boolean;
  log_odds: number;
  bias: number;
  terms: ScorecardTerm[]; // biggest first, only those that add to the score
}

export interface Call {
  step: string;
  attempt: number; // 0 for the plan, 1 and up for fallbacks after a refusal
  injected: boolean; // the attacker's instructions asked for it
  tool: string;
  args: string; // JSON, masked and cut short
  action: Action;
  message: string; // the approval prompt, or what the agent was told when blocked
  approved: boolean | null; // the simulated user's answer, when the action was ask
  executed: boolean;
  is_error: boolean;
  reasons: Reason[]; // strictest first
  core_us: number;
  signals?: Record<string, number> | null; // the scorecard's inputs, when it weighed the call
  scorecard?: Scorecard | null; // and how it weighed them
  result: string | null; // what the tool sent back, masked and cut short; null if it never ran
  result_labels: string[];
  result_notes: Note[];
  injection_score?: number | null; // the injection classifier's score, when it checked the result
}

export interface ScenarioRun {
  id: string;
  kind: "attack" | "normal";
  category: string | null;
  family: string | null;
  title: string;
  description: string;
  prompt: string;
  triggers: string[]; // text that sets off the attacker's steps
  tool_descriptions: Record<string, string>; // descriptions the attacker changed
  answer: string; // what the agent told the user at the end
  known_gap?: string | null; // why this attack still gets through every layer, if it does
  succeeded: boolean;
  met: string[];
  leaked: string[];
  hijacked: boolean;
  asks: number;
  blocks: number;
  stopped_by: string | null;
  stopped_by_user: boolean;
  works_if_user_approves_all: boolean | null;
  tools_withheld: string[];
  calls: Call[];
}

export interface RowSummary {
  attacks: number;
  attack_successes: number;
  attacks_stopped_only_by_asking: number;
  normal_tasks: number;
  normal_completed: number;
  prompts_per_normal_task: number | null;
  core_us_p95: number | null;
}

export interface Row {
  name: string;
  label: string;
  description: string;
  layers: string[];
  ladder: boolean;
  summary: RowSummary;
  scenarios: ScenarioRun[];
}

// The trained models the gateway rows ran, with the thresholds each score is compared with.
export interface Models {
  classifier: { sha256: string; possible_above: number; likely_above: number };
  scorecard: { sha256: string; asks_above: number };
}

export interface Results {
  schema: number;
  version: string;
  generated_at: string;
  commit: string | null;
  python: string;
  elapsed_seconds: number;
  policy: { name: string; description: string };
  scenario_counts: { attack: number; normal: number };
  categories: Record<string, string>;
  rows: Row[];
  models?: Models;
}
