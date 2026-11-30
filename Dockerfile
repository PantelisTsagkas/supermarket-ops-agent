FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

# Install dependencies first, so this layer is cached when only the code changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY docs ./docs
COPY README.md ./
RUN uv sync --frozen --no-dev

# Run as a non-root user.
RUN useradd --create-home app && mkdir -p data storage && chown -R app:app /app
USER app

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
# OPENAI_API_KEY must be passed at run time, never baked into the image.
CMD ["uvicorn", "ops_agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
