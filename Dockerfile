# Multi-stage production runtime image for zkml-emotion
FROM python:3.14-slim@sha256:6d1ef73b35eb9aa9e2e268517bc82e2e8ec7a74dbac397b46c70b020331084d0 AS builder

COPY --from=ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_NO_CACHE=1

WORKDIR /build

COPY pyproject.toml README.md LICENSE THIRD_PARTY_NOTICES.md requirements.txt ./
COPY src ./src

RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/python -m pip install --no-cache-dir --only-binary :all: --require-hashes -r requirements.txt \
    && uv build --no-sources --wheel --out-dir /tmp/dist \
    && /opt/venv/bin/python -m pip install --no-cache-dir --no-deps /tmp/dist/*.whl \
    && rm -rf /tmp/dist

FROM python:3.14-slim@sha256:6d1ef73b35eb9aa9e2e268517bc82e2e8ec7a74dbac397b46c70b020331084d0 AS runtime

ARG PREBAKE_PUBLIC_ARTIFACTS=1
ARG ZKML_RELEASE_SHA=""

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    HOME=/tmp \
    TMPDIR=/tmp \
    HF_HOME=/app/runtime_artifacts/.cache/huggingface \
    XDG_CACHE_HOME=/app/runtime_artifacts/.cache \
    ZKML_ENV=production \
    ZKML_RUNTIME_DIR=/app/runtime_artifacts \
    ZKML_PREBUILT_DIR=/app/prebuilt_artifacts \
    ZKML_RELEASE_SHA="${ZKML_RELEASE_SHA}" \
    ZKML_FLASK_HOST=0.0.0.0 \
    ZKML_FLASK_PORT=5000

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/runtime_artifacts/.cache/huggingface /app/prebuilt_artifacts/.cache/huggingface \
    && chown -R appuser:appgroup /app \
    && chmod 0775 /app/runtime_artifacts /app/runtime_artifacts/.cache /app/runtime_artifacts/.cache/huggingface

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY LICENSE THIRD_PARTY_NOTICES.md /app/
COPY scripts/docker-entrypoint.sh /usr/local/bin/zkml-entrypoint.sh
RUN chmod 0755 /usr/local/bin/zkml-entrypoint.sh

USER 10001:10001

RUN if [ "${PREBAKE_PUBLIC_ARTIFACTS}" = "1" ]; then \
        ZKML_RUNTIME_DIR=/app/prebuilt_artifacts \
        HF_HOME=/app/prebuilt_artifacts/.cache/huggingface \
        XDG_CACHE_HOME=/app/prebuilt_artifacts/.cache \
        zkml-emotion export-model \
        && ZKML_RUNTIME_DIR=/app/prebuilt_artifacts \
           HF_HOME=/app/prebuilt_artifacts/.cache/huggingface \
           XDG_CACHE_HOME=/app/prebuilt_artifacts/.cache \
           zkml-emotion prepare-backend --backend zkp \
        && ZKML_RUNTIME_DIR=/app/prebuilt_artifacts \
           HF_HOME=/app/prebuilt_artifacts/.cache/huggingface \
           XDG_CACHE_HOME=/app/prebuilt_artifacts/.cache \
           zkml-emotion prepare-backend --backend zkp --check; \
    fi

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; port = os.environ.get('PORT') or os.environ.get('ZKML_FLASK_PORT') or '5000'; urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3)"]

CMD ["/usr/local/bin/zkml-entrypoint.sh"]
