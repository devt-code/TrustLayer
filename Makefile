# Common tasks. Each target is a thin wrapper around a uv command.

# On macOS, iCloud Drive marks dot-folders such as .venv as hidden, and Python
# 3.12 skips hidden .pth files, which breaks the project's editable install.
# So when the project sits in a synced Documents folder, the environment lives
# outside it. In that case, use these targets (`make install`, not `uv sync`).
ifneq (,$(findstring /Documents/,$(CURDIR)))
export UV_PROJECT_ENVIRONMENT := $(HOME)/.venvs/trustlayer
# The replay viewer's packages would be synced too, thousands of small files. iCloud skips
# anything named *.nosync, so they go in web/node_modules.nosync, and node_modules links there.
NOSYNC_MODULES := yes
endif

.PHONY: install fmt lint test eval site check clean web-install web-test web-dev web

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
	@if [ -n "$(NOSYNC_MODULES)" ] && [ ! -e web/node_modules ] && [ ! -L web/node_modules ]; then \
		mkdir -p web/node_modules.nosync && ln -s node_modules.nosync web/node_modules && \
		echo "web/node_modules now points to web/node_modules.nosync, which iCloud skips"; \
	fi
	cd web && if [ -f package-lock.json ]; then npm ci; else npm install; fi

web-test:  ## Type-check and test the replay viewer
	cd web && npm run typecheck && npm test

web-dev:  ## Run the replay viewer locally on results/results.json (run make eval first)
	cd web && npm run dev

web:  ## Build the replay viewer into _site/replay/ (run make site first)
	cd web && npm run build
	rm -rf _site/replay
	cp -R web/dist _site/replay

check: lint test eval site web-test web  ## Everything CI runs, in the same order

clean:  ## Delete generated files and tool caches
	rm -rf results _site web/dist .pytest_cache .ruff_cache .hypothesis
