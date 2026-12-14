# The live demo service, `trustlayer demo`: the package and its locked runtime
# dependencies, without the dev tools or the training libraries. Python and uv are the
# versions CI uses (.python-version, and setup-uv in .github/workflows/ci.yml).

FROM python:3.12.13-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.7 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0
WORKDIR /app
# The dependencies first: this layer stays cached until the lockfile changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-default-groups --no-install-project
# Then the package itself, installed into the environment rather than linked to the source.
COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-default-groups --no-editable

# The same Python image without uv or the source: just the environment.
FROM python:3.12.13-slim
RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin trustlayer
COPY --from=build /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
# The benchmark's scenarios, for the Attack Lab. The package doesn't hold them.
COPY scenarios ./scenarios
USER trustlayer
EXPOSE 10000
# The command reads the port from PORT, which Render sets (10000 unless told otherwise).
CMD ["trustlayer", "demo", "--host", "0.0.0.0"]
