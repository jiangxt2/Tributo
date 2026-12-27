ARG NODE_IMAGE=node:24.24.0-bookworm-slim
ARG PYTHON_IMAGE=python:3.12.16-slim-bookworm

FROM ${NODE_IMAGE} AS frontend
WORKDIR /build/studio
COPY studio/package.json studio/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci --no-audit --no-fund
COPY studio/index.html studio/tsconfig.json studio/vite.config.ts ./
COPY studio/src/ src/
COPY studio/public/ public/
RUN npm run build

FROM ${PYTHON_IMAGE} AS builder
WORKDIR /build
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy
RUN python -m pip install --no-cache-dir uv==0.14.0
COPY pyproject.toml README.md LICENSE ./
COPY server/pyproject.toml server/uv.lock server/hatch_build.py server/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --project server --locked --no-dev --no-install-local

COPY src/ src/
COPY server/src/ server/src/
# The Server wheel hook packages the frontend from this sibling directory.
COPY --from=frontend /build/studio/dist/ studio/dist/
RUN uv sync --project server --locked --no-dev --no-editable && \
    uv pip check --python /opt/venv/bin/python && \
    cd /opt/venv/lib/python3.12/site-packages/tributo_server && \
    test -s static/index.html && test -s samples/covertype.npz && \
    test -s samples/NOTICE.md && test -s migrations/env.py && \
    test -s tributo_platform_worker/training.py

FROM ${PYTHON_IMAGE}
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    sed -i 's|^URIs: http://deb.debian.org/|URIs: https://deb.debian.org/|' /etc/apt/sources.list.d/debian.sources && \
    apt-get update && apt-get install -y --no-install-recommends libgomp1 && \
    useradd --create-home --uid 10001 studio && \
    install -d -o studio -g studio -m 0700 /data
COPY --from=builder /opt/venv /opt/venv
COPY LICENSE /opt/tributo/LICENSE
ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RAY_USAGE_STATS_ENABLED=0
USER studio
WORKDIR /home/studio
EXPOSE 8080
ENTRYPOINT ["tributo-server", "studio", "--container", "--data-dir", "/data"]
