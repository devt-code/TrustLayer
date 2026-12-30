# Common tasks. Each target is a thin wrapper around a uv command.

# On macOS, iCloud Drive marks dot-folders such as .venv as hidden, and Python
# 3.12 skips hidden .pth files, which breaks the project's editable install.
# So when the project sits in a synced Documents folder, the environment lives
# outside it. In that case, use these targets (`make install`, not `uv sync`).
ifneq (,$(findstring /Documents/,$(CURDIR)))
export UV_PROJECT_ENVIRONMENT := $(HOME)/.venvs/trustlayer
endif

# The data the models train and test on stays outside the project, which may sync to iCloud.
DATA ?= $(HOME)/.cache/trustlayer/data

.PHONY: install fmt lint test eval budgets site check clean web-install web-test web-dev web data audit dataset train card challenger heldout scorecard bench package demo smoke-demo abuse-demo xss-demo replay-report vulnerabilities probe-gemma judge-test judge-record agent-check

install:  ## Create the environment and install the project plus dev tools
	uv sync

fmt:  ## Format the code and apply safe lint fixes
	uv run ruff format .
	uv run ruff check --fix .

lint:  ## Check formatting and lint rules without changing files
	uv run ruff format --check .
	uv run ruff check .

test:  ## Run the test suite (ARGS="tests/test_x.py" to run only some of it)
	uv run pytest $(ARGS)

eval:  ## Run every scenario and write results/results.json (POLICY=file to try another policy)
	uv run trustlayer eval --scenarios scenarios $(if $(POLICY),--policy $(POLICY)) --out results/results.json

site:  ## Build the static results page into _site/
	uv run trustlayer site --results results/results.json --out _site

web-install:  ## Install the replay viewer's packages (exactly as web/package-lock.json pins them)
	cd web && if [ -f package-lock.json ]; then npm ci; else npm install; fi

web-test:  ## Type-check and test the replay viewer
	cd web && npm run typecheck && npm test

web-dev:  ## Run the viewer locally on results/results.json (run make eval first; make demo beside it for the live pages)
	cd web && npm run dev

web:  ## Build the replay viewer into _site/replay/ (run make site first)
	cd web && npm run build
	rm -rf _site/replay
	cp -R web/dist _site/replay

data:  ## Download the datasets pinned in ml/sources.py into DATA (about 120 MB, outside the project)
	uv run python -m ml.fetch --data "$(DATA)"

audit:  ## Audit the datasets and write ml/reports/data-audit.md (run make data first)
	uv run python -m ml.audit --data "$(DATA)" --out ml/reports

dataset:  ## Build the classifier's dataset into DATA/build, and write ml/reports/dataset.md (write ml/reworded.yaml first)
	uv run python -m ml.dataset --data "$(DATA)" --out ml/reports

train:  ## Train the injection classifier: the model in src/trustlayer/models, ml/reports/classifier.md, and DATA/build/review.md (run make dataset first)
	uv run python -m ml.classifier --data "$(DATA)" --out ml/reports

card:  ## Write ml/reports/classifier.md again from its report and ml/review-notes.md, without training
	uv run python -m ml.classifier --card --out ml/reports

challenger:  ## Train LightGBM the same way and compare it, in ml/reports/challenger.md (run make train first; on macOS, brew install libomp)
	uv run --group challenger python -m ml.challenger --data "$(DATA)" --out ml/reports

heldout:  ## Test the injection classifier on text training never saw, in ml/reports/heldout.md (run make dataset first)
	uv run python -m ml.heldout --data "$(DATA)" --scenarios scenarios --out ml/reports

scorecard:  ## Train the risk scorecard on the benchmark's calls, out of fold: src/trustlayer/models/scorecard.json and ml/reports/scorecard.md
	uv run python -m ml.scorecard --scenarios scenarios --out ml/reports

bench:  ## Time calls through the MCP gateway, end to end, in memory and through a child process, and the judge with a stand-in model (ARGS=--live: with Gemma, GEMINI_API_KEY in .env)
	uv run $(if $(wildcard .env),--env-file .env) python -m trustlayer.gateway.bench $(ARGS)

CLEAN ?= $(HOME)/.cache/trustlayer/clean

package:  ## Build the package, install it into a clean environment and smoke-test it, as CI does
	rm -rf dist "$(CLEAN)"
	uv build
	uv venv --python 3.12 "$(CLEAN)"
	uv pip install --python "$(CLEAN)/bin/python" dist/*.whl
	"$(CLEAN)/bin/python" scripts/smoke_installed.py

# Known, with no fix yet, and no danger here: LightGBM is only ever trained, on our own data. It's
# in nothing that's published or deployed. Once there's a fix, the lookup fails until it's in.
NO_FIX_YET := GHSA-fhjh-xqqj-cjf5

vulnerabilities:  ## Look up every locked package, Python and npm, in the public lists of known vulnerabilities
	@bad=0; \
	uv audit --locked --preview-features audit --ignore-until-fixed $(NO_FIX_YET) || bad=1; \
	(cd web && npm audit --package-lock-only) || bad=1; \
	if [ $$bad = 1 ]; then echo "FAILED: a locked package has a known vulnerability, or the lookup didn't work"; fi; \
	exit $$bad

DEMO_URL ?= https://trustlayer-demo.onrender.com
PUBLISHED ?= https://devt-code.github.io/TrustLayer/results.json

demo:  ## Run the demo service locally, on http://127.0.0.1:8000 (with the Gemma judge when .env has GEMINI_API_KEY)
	uv run $(if $(wildcard .env),--env-file .env) trustlayer demo

smoke-demo:  ## Smoke-test a running demo service (DEMO_URL=... to pick one; the live one by default)
	uv run python scripts/smoke_demo.py --url "$(DEMO_URL)" --published "$(PUBLISHED)"

abuse-demo:  ## Attack demo services of its own on this machine, to see that their limits hold (ARGS="--url ..." visits a running one, gently)
	uv run python scripts/abuse_demo.py $(ARGS)

xss-demo:  ## Show every page hostile text in Google Chrome, to see that it stays text (run `make eval` and `make web-install` first)
	uv run python scripts/xss_demo.py

replay-report:  ## Run the attack from a bypass report again: REPORT=file, or `pbpaste | make replay-report` (ARGS="--scenario ID" prints it as a scenario file)
	@uv run python scripts/replay_report.py $(REPORT) $(ARGS)

probe-gemma:  ## Check your Gemini API key with Gemma and time the answers (reads GEMINI_API_KEY from .env; never prints it)
	uv run $(if $(wildcard .env),--env-file .env) python scripts/probe_gemma.py

judge-test:  ## Ask Gemma about held-out texts beside the classifier, in ml/reports/judge.md (GEMINI_API_KEY in .env; ARGS=--plan only shows what it would send)
	uv run $(if $(wildcard .env),--env-file .env) python -m ml.judge --data "$(DATA)" --scenarios scenarios --out ml/reports $(ARGS)

judge-record:  ## Ask Gemma every question the eval's Gemma rows ask, into scenarios/judge-verdicts.jsonl (GEMINI_API_KEY in .env; ARGS=--plan counts what's missing)
	uv run $(if $(wildcard .env),--env-file .env) python -m ml.judge_record --scenarios scenarios $(ARGS)

agent-check:  ## Run a sample of scenarios with Gemma as the agent, into ml/reports/agent.md (GEMINI_API_KEY in .env; ARGS=--plan only shows the runs)
	uv run $(if $(wildcard .env),--env-file .env) python -m ml.agent_check --scenarios scenarios --out ml/reports $(ARGS)

budgets:  ## Check the results against the plan's budgets, and fail if one is over
	uv run trustlayer budgets --results results/results.json --enforce

check: lint test eval budgets site web-test web  ## Everything CI runs, in the same order

clean:  ## Delete generated files and tool caches
	rm -rf results _site web/dist .pytest_cache .ruff_cache .hypothesis
