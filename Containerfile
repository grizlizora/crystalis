# Daemonless rootless multi-stage pure OCI Containerfile for Podman / Buildah (0% Docker daemon)
FROM docker.io/library/rust:1.85-slim-bookworm AS rust-builder
COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv
WORKDIR /src
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates patchelf \
    && rm -rf /var/lib/apt/lists/*
COPY --chown=10001:10001 pyproject.toml README.md LICENSE ./
COPY --chown=10001:10001 rust_core ./rust_core
COPY --chown=10001:10001 python ./python
RUN uv venv --python 3.12 /opt/build-venv \
    && uv pip install --python /opt/build-venv/bin/python maturin==1.8.3 \
    && /opt/build-venv/bin/maturin build --release --interpreter /opt/build-venv/bin/python --out /wheels

FROM docker.io/library/node:24.0.0-bookworm-slim AS gateway-builder
WORKDIR /app/gateway-ts
COPY --chown=10001:10001 gateway-ts/package.json gateway-ts/package-lock.json ./
RUN npm ci --omit=dev --ignore-scripts
COPY --chown=10001:10001 gateway-ts/src ./src

FROM docker.io/library/python:3.12.9-slim-bookworm AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=docker.io/library/node:24.0.0-bookworm-slim /usr/local/bin/node /usr/local/bin/node
COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv
RUN groupadd -g 10001 crystalis && useradd -u 10001 -g 10001 -m -s /usr/sbin/nologin crystalis
WORKDIR /app
COPY --from=rust-builder --chown=10001:10001 /wheels /wheels
COPY --from=gateway-builder --chown=10001:10001 /app/gateway-ts /app/gateway-ts
RUN uv pip install --system --no-cache /wheels/*.whl && rm -rf /wheels
USER 10001:10001
ENV CRYSTALIS_HOST=0.0.0.0 CRYSTALIS_PORT=8080 CRYSTALIS_PYTHON=python3 PYTHONUNBUFFERED=1
EXPOSE 8080
ENTRYPOINT ["node", "--experimental-strip-types", "/app/gateway-ts/src/optimade-rest.ts"]
