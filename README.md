<div align="center">

# zkml-emotion

**Privacy-preserving Bluesky emotion analysis combining [`minishlab/potion-base-8M`](https://huggingface.co/minishlab/potion-base-8M) static embeddings, a distilled polynomial MLP (`256 -> 64 -> poly -> 7`), TenSEAL CKKS FHE, and EZKL Halo2/KZG ZKP.**

[![Python 3.14](https://img.shields.io/badge/Python-3.14_(3.12--3.14)-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![uv](https://img.shields.io/badge/uv-locked-DE5FE9.svg)](uv.lock)
[![License: Unlicense](https://img.shields.io/badge/License-Unlicense-blue.svg)](LICENSE)
[![Security Policy](https://img.shields.io/badge/Security-Policy-2ea44f)](SECURITY.md)

[![CI](https://github.com/aka-0x4C3DD/encode-zkML-bootcamp-project/actions/workflows/ci.yml/badge.svg)](https://github.com/aka-0x4C3DD/encode-zkML-bootcamp-project/actions/workflows/ci.yml)
[![Packaging](https://github.com/aka-0x4C3DD/encode-zkML-bootcamp-project/actions/workflows/packaging.yml/badge.svg)](https://github.com/aka-0x4C3DD/encode-zkML-bootcamp-project/actions/workflows/packaging.yml)
[![Codecov](https://codecov.io/gh/aka-0x4C3DD/encode-zkML-bootcamp-project/branch/main/graph/badge.svg)](https://app.codecov.io/gh/aka-0x4C3DD/encode-zkML-bootcamp-project)
[![Quality Gate Status](https://sonarcloud.io/api/project_badges/measure?project=aka-0x4C3DD_encode-zkML-bootcamp-project&metric=alert_status)](https://sonarcloud.io/dashboard?id=aka-0x4C3DD_encode-zkML-bootcamp-project)
[![CodeFactor](https://www.codefactor.io/repository/github/aka-0x4c3dd/encode-zkML-bootcamp-project/badge)](https://www.codefactor.io/repository/github/aka-0x4c3dd/encode-zkML-bootcamp-project)
[![Codacy](https://img.shields.io/badge/Codacy-Static_Analysis-24292e?logo=codacy&logoColor=white)](https://app.codacy.com/gh/aka-0x4C3DD/encode-zkML-bootcamp-project)

[Architecture](#architecture) · [Live Showcase](#option-d-streamlit-live-capability-showcase) · [Privacy Model](#privacy-and-verification-model) · [Quick Start](#quick-start) · [CLI & HTTP API](#cli-and-http-api) · [Configuration](#configuration) · [Security & Quality](#security-controls-and-quality-gates) · [Packaging](#packaging--distribution) · [License](#license)

</div>

`zkml-emotion` (`v1.0.0`) fetches and semantically reranks public Bluesky posts for a user question (or analyses visitor-entered text directly), encodes text into fixed-width vectors, and executes 7-class Ekman emotion classification (`anger`, `disgust`, `fear`, `joy`, `neutral`, `sadness`, `surprise`) across four explicit privacy modes: **TenSEAL CKKS FHE** (`fhe`), **EZKL Halo2/KZG ZKP** (`zkp`), **Plaintext baseline** (`plaintext`), and **Mock ZK** (`mock_zk`).

- **Showcase & Entry Points:** [Live Streamlit Showcase](https://zkml-emotion.streamlit.app/) · [GitHub Pages Entry Point](https://aka-0x4c3dd.github.io/encode-zkML-bootcamp-project/) · [Streamlit Showcase Entrypoint](deploy/streamlit/app.py) · [GitHub Environments & Deployments](https://github.com/aka-0x4C3DD/encode-zkML-bootcamp-project/deployments) (`github-pages`)

> [!IMPORTANT]
> **Honest Cryptographic & Privacy Boundaries**
>
> - **Single-node vs. Split-Client FHE (`fhe`)**: In single-node CLI/web mode, the server fetches **public** Bluesky posts and separates `FHEClientKeyring` (secret key, `0600`) from `FHEPublicEvaluator` (public context only, zero `.decrypt()` calls). In **Split-Client FHE** (`GET /api/v1/fhe/public-info`, `POST /api/v1/fhe/classify`) and Streamlit ephemeral FHE (`deploy/streamlit/runtime.py`), raw features and secret keys are never held by the public evaluator (`eval_ctx.is_private() == False`), and Streamlit discards each request's keyring immediately after decrypting.
> - **Verifiable Head Scope (`zkp`)**: `EZKLBackend` proves and verifies **only** the compact `[1, D] -> [1, 7]` classification head (`proof_scope: "classification_head_only"`), capped at `ZKML_MAX_ZKP_POSTS` (`8` default, `1..10`) per job. Bluesky retrieval, semantic reranking, and feature extraction run outside the Halo2 circuit.
> - **Honest Non-Verifying Modes (`plaintext`, `mock_zk`)**: Both explicitly report `verified: false` (and `is_mock: true` for `mock_zk`) across CLI output, Streamlit/Flask UIs, SVG charts, and API JSON responses.

![zkml-emotion Streamlit Live Capability Showcase — Plaintext Baseline Text Analysis](screenshots/ui-streamlit-showcase.png)

![zkml-emotion Live Web UI — Verified TenSEAL CKKS FHE Analysis](screenshots/ui-live-analysis.png)

## Architecture

### System Overview

```mermaid
flowchart TB
    subgraph EP["Entrypoints (Streamlit, Flask & CLI)"]
        STUI["Streamlit Showcase (deploy/streamlit/app.py)"]
        CLI["zkml-emotion CLI (export-model, prepare-backend, analyze, serve)"]
        WEB["Flask + Gunicorn Web UI (create_app, CSRFProtect, app.js)"]
        SPLIT["Split-Client FHE Caller (public-info & classify)"]
    end

    subgraph ORCH["Orchestration (Single-Source AnalysisService)"]
        STRT["Streamlit Runtime (deploy/streamlit/runtime.py, bounded concurrency)"]
        SVC["AnalysisService (analyze_question & analyze_texts)"]
        JOBS["JobRunner (ThreadPoolExecutor: max_workers=2, max_queued=16)"]
    end

    subgraph ML["Ingestion & ML Pipeline"]
        QB["BlueskyQueryBuilder (BM25 + tech acronyms, zero spaCy)"]
        BSKY["BlueskyClient (atproto, public.api.bsky.app, public_feed_fallback)"]
        RERANK["SemanticPostReranker (cosine similarity >= 0.12, min_keep=3)"]
        ENC["EmotionClassifier (PotionEmotionClassifier / TransformerEmotionClassifier)"]
        HEAD["ClassificationHeadSpec + ONNX Exporter (opset 14, ORT parity)"]
    end

    subgraph PB["Privacy Backends (4)"]
        FHE["TenSEALFHEBackend (FHEClientKeyring + FHEPublicEvaluator, ZKF1)"]
        ZKP["EZKLBackend (Halo2/KZG spawn prove + ezkl.verify)"]
        BASE["PlaintextBaselineBackend (verified=false)"]
        MOCK["MockZKBackend (is_mock=true, verified=false)"]
    end

    subgraph SEC["Artifacts & Security Layer"]
        IO["io_safe.py (realpath + commonpath containment, 0600 keys)"]
        ART["runtime_artifacts/ (models/, fhe/, ezkl/, results/)"]
        LOG["SecretRedactingFilter (logging_config.py)"]
    end

    STUI --> STRT --> SVC
    CLI --> SVC
    WEB --> JOBS --> SVC
    SPLIT -->|"GET /api/v1/fhe/public-info & POST /api/v1/fhe/classify"| WEB
    WEB -->|"Split-Client FHE"| SVC

    SVC --> QB --> BSKY --> RERANK --> ENC --> HEAD
    SVC -->|"fhe"| FHE
    SVC -->|"zkp"| ZKP
    SVC -->|"plaintext"| BASE
    SVC -->|"mock_zk"| MOCK

    STRT -->|"ephemeral FHEClientKeyring + evaluate_split_client_fhe"| FHE
    SVC -->|"FHEPublicEvaluator"| FHE
    HEAD --> IO
    FHE --> IO
    ZKP --> IO
    IO --> ART
    SVC -.-> LOG
```

### Streamlit Live Showcase Sequence

```mermaid
sequenceDiagram
    autonumber
    participant Visitor as Visitor Browser (Desktop or Mobile)
    participant App as Streamlit UI (deploy/streamlit/app.py)
    participant Rt as Streamlit Runtime (deploy/streamlit/runtime.py)
    participant Svc as AnalysisService (Cached Resource)
    participant Eval as Plaintext / Ephemeral FHE / EZKL

    Visitor->>App: Submit Analyse text or Search Bluesky with mode selection
    App->>Rt: run_text_analysis(...) or run_bluesky_analysis(...)
    Rt->>Rt: Validate mode flag, bounds, and BoundedSemaphore(1) slot
    Rt->>Svc: analyze_texts(...) or analyze_question(...)
    Svc->>Eval: Execute plaintext, ephemeral Split-Client FHE, or spawn EZKL ZKP
    Eval-->>Svc: Logits + honest privacy metadata (verified, privacy_boundary)
    Svc-->>Rt: AnalysisResult (data_source: user_text, bluesky_search, or bluesky_public_feed_fallback)
    Rt-->>App: Sanitized result dict + telemetry (elapsed_ms, peak_rss_mb)
    App-->>Visitor: Render 7-emotion Altair chart, native table, data source, and Actual Processing Mode
```

### Split-Client CKKS FHE Sequence

```mermaid
sequenceDiagram
    autonumber
    participant Client as Client (Local FHEClientKeyring)
    participant Web as Flask API (routes.py + CSRFProtect)
    participant Svc as AnalysisService
    participant Eval as FHEPublicEvaluator (Zero Secret Key)

    Client->>Web: GET /api/v1/fhe/public-info
    Web->>Svc: classifier.head_spec()
    Web-->>Client: 200 JSON (architecture, input_dim, poly_coeffs, head_manifest_sha256)

    Note over Client: Generate CKKS context (N=8192), strip secret key, encrypt features with ZKF1 framing

    Client->>Web: POST /api/v1/fhe/classify (public_context_b64, encrypted_features_b64)
    Web->>Svc: evaluate_split_client_fhe(pub_ctx, enc_features)
    Svc->>Eval: evaluate_encrypted(public_context_bytes, payload, head_spec)
    Eval->>Eval: Assert not eval_ctx.is_private() and unpack ZKF1 frames
    Eval->>Eval: Homomorphic matmul + polyval(0.125*z^2 + 0.5*z) + matmul
    Eval-->>Svc: ZKF1 encrypted_logits payload
    Svc-->>Web: encrypted_logits bytes
    Web-->>Client: 200 JSON (encrypted_logits_b64, evaluator_context_is_private=false, framing_format=ZKF1)

    Note over Client: Decrypt ZKF1 logits locally using FHEClientKeyring.decrypt_predictions()
```

### Async Web Job & EZKL Halo2 Proving Sequence

```mermaid
sequenceDiagram
    autonumber
    participant UI as Browser UI (app.js)
    participant Web as Flask API (routes.py)
    participant Runner as JobRunner (TTL=900s)
    participant Svc as AnalysisService
    participant EZKL as EZKLBackend (spawn subprocess)

    UI->>Web: POST /api/v1/analyze (X-CSRFToken, question, limit, privacy_backend=zkp)
    Web->>Runner: submit(analyze_question)
    Runner-->>Web: JobRecord (status=queued)
    Web-->>UI: 202 Accepted (job_id, poll_url)

    Runner->>Svc: analyze_question(question, limit, backend_mode=zkp)
    Svc->>Svc: BlueskyQueryBuilder -> BlueskyClient -> SemanticPostReranker
    Svc->>Svc: Cap ranked posts to ZKML_MAX_ZKP_POSTS (1..10) and extract features
    Svc->>EZKL: execute(features, head_spec, artifact_dir, tmp_job_dir)
    EZKL->>EZKL: Verify SHA-256 digests in ezkl.prepared.json

    loop Each post sample within ZKML_ZKP_TIMEOUT_SEC
        EZKL->>EZKL: spawn _ezkl_prove_worker: gen_witness -> prove -> ezkl.verify()
    end

    EZKL->>EZKL: Re-check vk.key SHA-256 and read rescaled_outputs from proof.json
    EZKL-->>Svc: PrivacyExecutionResult (verified=true, proof_scope=classification_head_only)
    Svc-->>Runner: AnalysisResult payload

    UI->>Web: POST /api/v1/jobs/status (job_id)
    Web-->>UI: 200 OK (status=completed, result, privacy metadata)
```

### Model & Classification Head Profiles

| Profile (`ZKML_CLASSIFIER_PROFILE`) | Encoder & Pinned Commit SHA | Dim | Head Architecture | Optional Extra |
| :--- | :--- | :--- | :--- | :--- |
| `potion_8m` (default) | [`minishlab/potion-base-8M`](https://huggingface.co/minishlab/potion-base-8M) (`bf8b056651a2c21b8d2565580b8569da283cab23`) | `256` | Distilled 2-layer poly MLP (`256 -> 64 -> 0.125z^2 + 0.5z -> 7`) | None (bundled) |
| `distilroberta_hartmann` | [`j-hartmann/emotion-english-distilroberta-base`](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base) (`0e1cd914e3d46199ed785853e12b57304e04178b`) | `768` | Linear `out_proj` (`768 -> 7`) | `[transformers]` |
| `twitter_roberta` | [`cardiffnlp/twitter-roberta-base-emotion-multilabel-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-emotion-multilabel-latest) (`30a56d88e47e493f08f93c786d49c526550b55b9`) | `768` | Deterministic `(7, 11)` projection over `out_proj` (`768 -> 7`) | `[transformers]` |

<details>
<summary>Repository Directory Layout (<code>src/zkml_emotion/</code>, <code>scripts/</code>, <code>tests/</code>, packaging)</summary>

```text
.
├── src/
│   ├── main.py                              # Backward-compatible CLI shim (main, visualize_emotions)
│   └── zkml_emotion/
│       ├── cli.py                           # zkml-emotion CLI & XML-escaped SVG chart renderer
│       ├── config.py                        # Pydantic Settings (ZKML_*), Python >=3.12 & NumPy >=2.5.5 check
│       ├── io_safe.py                       # realpath/commonpath artifact containment & 0600 key mode
│       ├── logging_config.py                # SecretRedactingFilter scrubbing tokens/passwords/cookies
│       ├── domain/
│       │   ├── exceptions.py                # ZkmlError hierarchy (ConfigurationError, PrivacyBackendError, ...)
│       │   └── models.py                    # EMOTION_LABELS, EMOTION_COLORS, ClassificationHeadSpec, AnalysisResult
│       ├── ingestion/
│       │   ├── bluesky.py                   # Thread-safe atproto BlueskyClient (AppView fallback, retries=2)
│       │   ├── query_builder.py             # Deterministic BM25 & tech-acronym BlueskyQueryBuilder
│       │   └── reranker.py                  # Cosine-similarity SemanticPostReranker
│       ├── ml/
│       │   ├── assets/                      # Bundled potion_emotion_head_v1.npz & .json (SHA-256 verified)
│       │   ├── classifier.py                # PotionEmotionClassifier & TransformerEmotionClassifier
│       │   ├── head.py                      # forward_head, softmax, allow_pickle=False NPZ loader
│       │   └── onnx_exporter.py             # Fixed-shape [1, D] -> [1, 7] ONNX export & ORT parity check
│       ├── privacy/
│       │   ├── base.py & factory.py         # PrivacyBackend protocol & lazy backend factory
│       │   ├── fhe_tenseal.py               # TenSEALFHEBackend, FHEClientKeyring, FHEPublicEvaluator
│       │   ├── framing.py                   # ZKF1 length-prefixed binary framing (zero pickle)
│       │   ├── zk_ezkl.py                   # EZKLBackend (compile, SHA-256 pin, spawn prove + ezkl.verify)
│       │   ├── baseline.py                  # PlaintextBaselineBackend (verified=false)
│       │   └── mock_zk.py                   # MockZKBackend (is_mock=true, verified=false)
│       ├── services/
│       │   ├── jobs.py                      # Bounded ThreadPoolExecutor JobRunner (TTL=900s)
│       │   └── pipeline.py                  # AnalysisService end-to-end & Split-Client FHE orchestrator
│       └── web/
│           ├── __init__.py                  # create_app() with CSRFProtect, Flask-Limiter, strict CSP
│           ├── routes.py                    # UI, /health, /api/v1/*, and legacy compatibility routes
│           ├── schemas.py                   # Pydantic request schemas & strict base64 decoding
│           ├── static/                      # css/styles.css & js/app.js (.textContent-only DOM updates)
│           └── templates/index.html         # Bootstrap 5.3.3, Font Awesome 6.5.2, Chart.js 4.4.4 (SRI)
├── .agents/templates/                       # Sanitized MCP, skill manifest & agent env templates
├── .devcontainer/                           # Dev container definition (Dockerfile.dev, devcontainer.json)
├── .streamlit/config.toml                   # Repo-root Streamlit Cloud headless & privacy configuration
├── deploy/
│   └── streamlit/                           # Streamlit Community Cloud showcase (app.py, runtime.py, validation.py, requirements.txt)
├── docs/
│   ├── PACKAGING.md                         # 4-layer packaging, SBOM/checksum QA & external requirements
│   └── pages/                               # Static GitHub Pages source (index.html, styles.css)
├── screenshots/
│   ├── README.md                            # Showcase capture context (viewports, metrics, sanitization)
│   ├── ui-live-analysis.png                 # Live TenSEAL CKKS FHE Flask Web UI showcase capture
│   └── ui-streamlit-showcase.png            # Live Streamlit capability showcase capture
├── scripts/
│   ├── build_pages.py                       # GitHub Pages static site builder (decoupled LIVE_APP_URL)
│   ├── check-upstream-drift.sh              # Python SSOT, NumPy >=2.5.5, lock/requirements & SHA-pin checks
│   ├── distill_potion_head.py               # Teacher-student distillation script for potion_emotion_head_v1
│   ├── generate_sbom.py                     # Deterministic CycloneDX 1.5, SPDX 2.3 & SHA256SUMS generator
│   ├── install.sh                           # Single-command lifecycle installer (--mode, --update, --uninstall)
│   ├── streamlit_live_helpers.py            # URL validation, browser discovery, wake/parity helpers
│   ├── verify_live_deployment.py            # Generic HTTPS /health + / header verifier
│   ├── verify_packaging.py                  # Clean-environment wheel build, venv smoke & upgrade/uninstall QA
│   └── verify_streamlit_live.py             # Real-browser Playwright verification (desktop + mobile + parity)
├── tests/
│   ├── unit/                                # Unit & Hypothesis property tests (FHE, EZKL, ingestion, web)
│   └── integration/                         # End-to-end Flask security, CSRF, job queue & Split-Client FHE tests
├── compose.yaml & compose.dev.yml           # Hardened production (read-only rootfs) & dev Compose stacks
├── Dockerfile                               # Digest-pinned multi-stage python:3.14-slim, non-root UID 10001, hash-verified wheels, Gunicorn
├── pyproject.toml                           # Hatchling package metadata, Python >=3.12,<3.15, Ruff/Mypy/Coverage
├── requirements.txt & uv.lock               # Locked dependencies with hashes
├── run_web_app.py                           # Backward-compatible Flask entrypoint
├── setup_and_run.sh & setup_and_run.bat     # Automated environment sync, backend prep & server startup
└── LICENSE, THIRD_PARTY_NOTICES.md & SECURITY.md  # Unlicense dedication, third-party notices & threat model
```

</details>

## Privacy and Verification Model

| Backend (`ZKML_PRIVACY_BACKEND`) | Implementation | Cryptographic Scope & Pinned Artifacts | `verified` / `is_mock` | `privacy_boundary` |
| :--- | :--- | :--- | :--- | :--- |
| `fhe` (default) | `TenSEALFHEBackend` (`fhe_tenseal.py`) | CKKS (`poly_modulus_degree=8192`, `global_scale=2^30`, `mod_chain=[45,30,30,30,30,45]` for poly MLP or `[45,30,30,45]` for linear). `FHEClientKeyring` holds `client_keyring_context.ts` (`0600`); `FHEPublicEvaluator` uses only `public_context.ts` via `ZKF1` framing (`fhe.prepared.json`). | `verified: true` / `is_mock: false` | `"single_node_verifiable_fhe"` (or Split-Client API) |
| `zkp` | `EZKLBackend` (`zk_ezkl.py`) | Exports `head_model.onnx`, calibrates (`calibration.json`), compiles Halo2/KZG circuit (`settings.json`, `circuit.ezkl`, `kzg.srs`, `vk.key`, `pk.key`), pins all 6 SHA-256 digests in `ezkl.prepared.json`, proves & verifies per sample in isolated `spawn` subprocesses (`proof.json`). | `verified: true` / `is_mock: false` | `"verifiable_head_zkp"` (`classification_head_only`) |
| `plaintext` | `PlaintextBaselineBackend` (`baseline.py`) | Direct NumPy `forward_head` execution (`plaintext.prepared.json`); no encryption or proof. | `verified: false` / `is_mock: false` | `"plaintext_baseline"` |
| `mock_zk` | `MockZKBackend` (`mock_zk.py`) | Computes real `forward_head` logits and writes SHA-256 input/output commitments to `mock_proof.json` (`mock_zk.prepared.json`); dev/UI testing only. | `verified: false` / `is_mock: true` | `"mock_non_cryptographic"` |

> [!NOTE]
> The default `potion_8m` head replaces non-polynomial activations with `0.125 * z^2 + 0.5 * z` (`poly_coeffs = (0.125, 0.5, 0.0)`), keeping multiplicative depth bounded for CKKS homomorphic evaluation and EZKL Halo2 arithmetic circuits.

<details>
<summary>Head Distillation Details (<code>scripts/distill_potion_head.py</code>)</summary>

The bundled `src/zkml_emotion/ml/assets/potion_emotion_head_v1.npz` weights (SHA-256 `0f8283d6326458094848aad524e7e4c4a7ba5d7642fa367245d4cf96a5aa3503`) are distilled from pinned `mrm8488/goemotions` (`bd3ed9a7817b7a9f0742593ac893ab7b2dc2b996`) + curated social examples using `j-hartmann/emotion-english-distilroberta-base` teacher logits (`corpus_size=2450`, `val_accuracy=0.4103`, `teacher_agreement=0.5489`), trained with KL divergence, cross-entropy, and pre-activation bound regularization (`|z1| <= 3.0`).

```bash
uv pip install --torch-backend=cpu "torch>=2.5,<3.0" "transformers>=4.48,<6.0"
uv run python scripts/distill_potion_head.py --samples-per-class 350 --epochs 450
```

</details>

## Quick Start

**Prerequisites:** Python `>=3.12,<3.15` (`3.14` recommended, per `.python-version`) and [`uv`](https://docs.astral.sh/uv/) (or Docker).

### Option A: `uv` Setup (Recommended)

```bash
# 1. Install locked dependencies with FHE + ZKP backends
uv sync --extra fhe --extra zkp

# 2. Export fixed-shape ONNX head & prepare active privacy backend (fhe by default)
uv run zkml-emotion export-model
uv run zkml-emotion prepare-backend

# 3. Start Gunicorn (1 worker + 4 threads keeps in-memory JobRunner & rate limits coherent)
uv run gunicorn --workers 1 --threads 4 --bind 127.0.0.1:5000 "zkml_emotion.web:create_app()"
```

### Option B: Automated Setup Scripts

```bash
# Linux / macOS (syncs [fhe,zkp], exports ONNX head, prepares backend, starts Gunicorn)
./setup_and_run.sh
```

On Windows, run `setup_and_run.bat` (installs `[fhe,zkp]` and launches `run_web_app.py`). Note that both setup scripts install `fhe` and `zkp` unconditionally from locked manifests.

### Option C: Container & Compose (`podman` / `docker`)

`Dockerfile` uses a multi-stage build pinned by multi-arch digest (`python:3.14-slim@sha256:...` + `ghcr.io/astral-sh/uv`), installing hash-verified `requirements.txt` wheels (`--only-binary :all: --require-hashes`) and the `zkml-emotion` wheel (`--no-deps`) into `/opt/venv`. Inside the container, both `zkml-emotion` and `python -m zkml_emotion.cli` are available on `PATH`, running as non-root `appuser` (`10001:10001`) with `ZKML_RUNTIME_DIR=/app/runtime_artifacts` and `HF_HOME=/app/runtime_artifacts/.cache/huggingface`.

```bash
# Build with podman (or docker)
podman build -t zkml-emotion:local .

# 1. Prepare artifacts inside a named volume as UID 10001 (appuser)
podman run --rm -v zkml_artifacts:/app/runtime_artifacts zkml-emotion:local \
  sh -c "zkml-emotion export-model && zkml-emotion prepare-backend"

# 2. Run Gunicorn (ZKML_ENV=production requires ZKML_SECRET_KEY >= 32 chars and TLS termination)
podman run --rm -p 127.0.0.1:5000:5000 \
  -e ZKML_SECRET_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')" \
  -v zkml_artifacts:/app/runtime_artifacts \
  zkml-emotion:local

# Or run the hardened read-only Compose stack (podman compose / docker compose)
ZKML_SECRET_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')" \
  podman compose up --build
```

> [!WARNING]
> **Production & Container Operational Constraints**
>
> - **Single-worker Gunicorn**: `Dockerfile`, `compose.yaml`, and `setup_and_run.sh` run `--workers 1 --threads 4` because `JobRunner` and `Flask-Limiter` (`memory://`) store state in-process; multiple workers break async job polling.
> - **Readiness, Ownership & `/health`**: Prepare artifacts inside the container's named volume (`zkml_artifacts:/app/runtime_artifacts`) before routing traffic so `GET /health` returns `200 {"status": "ready"}` instead of `503`. Because `TenSEALFHEBackend.prepare()` writes `runtime_artifacts/fhe/client_keyring_context.ts` with mode `0600` (`io_safe.py`) and `is_prepared()` reads it for SHA-256 verification, if you instead bind-mount host-prepared artifacts (`-v "$(pwd)/runtime_artifacts:/app/runtime_artifacts"`), assign ownership to UID `10001` (`chown -R 10001:10001 runtime_artifacts`) while preserving mode `0600` on `runtime_artifacts/fhe/client_keyring_context.ts`.
> - **Cookies & TLS**: `Dockerfile` and `compose.yaml` set `ZKML_ENV=production`, which enforces `SESSION_COOKIE_SECURE=True` (cannot be disabled via `ZKML_SESSION_COOKIE_SECURE=false` while `ZKML_ENV=production`). Terminate HTTPS/TLS in front of the container, or pass `-e ZKML_ENV=development` for local non-TLS HTTP testing.

### Option D: Streamlit Live Capability Showcase

The verified public deployment at [`https://zkml-emotion.streamlit.app/`](https://zkml-emotion.streamlit.app/) runs [`deploy/streamlit/app.py`](deploy/streamlit/app.py), [`deploy/streamlit/runtime.py`](deploy/streamlit/runtime.py), and [`deploy/streamlit/validation.py`](deploy/streamlit/validation.py) as a session-isolated live capability showcase backed by the single-source-of-truth `AnalysisService` (`analyze_texts` for visitor-entered text and `analyze_question` for live Bluesky topic queries). On the target Streamlit Community Cloud host, signed-out desktop and mobile Playwright checks (`scripts/verify_streamlit_live.py` + `scripts/streamlit_live_helpers.py`) verified exact 7-score Python parity, Bluesky `public_feed_fallback` and 0-match recovery, and `1`-sample execution for TenSEAL CKKS FHE (`873.57 MiB` peak RSS) and EZKL Halo2/KZG ZKP (`985.34 MiB` peak RSS).

- **Isolated Dependency Precedence**: [`deploy/streamlit/requirements.txt`](deploy/streamlit/requirements.txt) sits beside `deploy/streamlit/app.py` so Streamlit Community Cloud installs only the showcase runtime without requiring `-e .` or touching Flask/Gunicorn dependencies; [`.streamlit/config.toml`](.streamlit/config.toml) configures headless serving and disables usage telemetry (`gatherUsageStats = false`).
- **Capability Gating & Bounds**: `plaintext` is always enabled (`max 15` Bluesky posts or `10` text items); `fhe` and `zkp` are gated behind `ZKML_STREAMLIT_ENABLE_FHE` / `ZKML_STREAMLIT_ENABLE_ZKP` (bounded by `ZKML_STREAMLIT_MAX_FHE_SAMPLES=3` and `ZKML_STREAMLIT_MAX_ZKP_SAMPLES=1`, defaulting to `false` in code until enabled per deployment) and protected by a fast-fail `BoundedSemaphore(1)` concurrency guard. When enabled, `fhe` uses ephemeral per-request `FHEClientKeyring` + `evaluate_split_client_fhe` and immediately releases the keyring on return.
- **GitHub Pages `LIVE_APP_URL` Decoupling**: [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml) passes `--app-url "${{ vars.LIVE_APP_URL }}"` to [`scripts/build_pages.py`](scripts/build_pages.py). When `LIVE_APP_URL` is configured, GitHub Pages renders `Launch Live Demo`; when unset, it renders `Browse Source on GitHub` and `Streamlit Entrypoint` so no live-demo CTA ever points to the repository or an unverified host.

```bash
# Run the Streamlit capability showcase locally (plaintext default)
uv sync --extra fhe --extra zkp --group dev
uv run streamlit run deploy/streamlit/app.py

# Optional: enable FHE or ZKP locally for showcase testing
ZKML_STREAMLIT_ENABLE_FHE=true uv run streamlit run deploy/streamlit/app.py

# Run signed-out desktop + mobile Playwright verification (via verify_streamlit_live.py & streamlit_live_helpers.py)
uv run --with playwright python scripts/verify_streamlit_live.py --start-local --check-flask --headed=false
```

#### Rollback Instructions

1. **Revert to plaintext-only on Streamlit Cloud (no code redeploy required):** Set `ZKML_STREAMLIT_ENABLE_FHE = "false"` and `ZKML_STREAMLIT_ENABLE_ZKP = "false"` in Streamlit Cloud Secrets to disable heavy cryptographic modes while keeping `"Analyse text"` and `"Search Bluesky"` available.
2. **Unlink GitHub Pages live demo CTA:** Clear or delete the `LIVE_APP_URL` repository variable in GitHub repository settings and re-run `Deploy GitHub Pages` (`deploy-pages.yml`) so Pages reverts to repository/entrypoint links.
3. **Full showcase rollback:** Revert the showcase commit (`git revert <commit>`) or re-point `LIVE_APP_URL` to a previously verified deployment.

## CLI and HTTP API

### `zkml-emotion` CLI

```bash
# Verify prepared backend artifacts via exit code (0 = ready, 1 = unprepared)
uv run zkml-emotion prepare-backend --backend fhe --check

# Analyze public Bluesky posts with TenSEAL FHE and write an SVG chart
uv run zkml-emotion analyze --question "How do people feel about Ethereum zkML?" --backend fhe --visualize

# Prepare and verify with EZKL Halo2 ZKP (up to ZKML_MAX_ZKP_POSTS posts)
ZKML_PRIVACY_BACKEND=zkp uv run zkml-emotion prepare-backend
uv run zkml-emotion analyze --question "zero knowledge proofs" --backend zkp --limit 4

# Start Flask development server (use Gunicorn for production)
uv run zkml-emotion serve --host 127.0.0.1 --port 5000
```

| Subcommand | Key Flags & Defaults | Behavior |
| :--- | :--- | :--- |
| `export-model` | — | Exports `[1, D] -> [1, 7]` ONNX graph to `runtime_artifacts/models/emotion_head.onnx` + `.onnx.json` and verifies CPU ORT parity (`atol=1e-4`). |
| `prepare-backend` | `--backend {fhe,zkp,mock_zk,plaintext}`, `--check` | Generates and SHA-256-pins backend artifacts; `--check` exits `0` iff manifest & digests verify. |
| `analyze` | `--question TEXT` (req), `--limit 20`, `--backend`, `--username`, `--prompt-password`, `--visualize` | Runs full pipeline. `--visualize` writes an XML-escaped SVG bar chart to `runtime_artifacts/results/emotion_analysis.svg`. |
| `serve` | `--host` (default `ZKML_FLASK_HOST`), `--port` (default `ZKML_FLASK_PORT`) | Lazily constructs `create_app()` and starts the Flask dev server. |

Bluesky authentication accepts `ZKML_BLUESKY_APP_PASSWORD` or `--prompt-password`; passing `--password` on the CLI is intentionally rejected (exits `2`) so credentials never appear in process listings.

### HTTP API Endpoints

| Method & Path | Rate Limit & Auth | Purpose & Response |
| :--- | :--- | :--- |
| `GET /` | `120/min` | Renders the web UI (`templates/index.html`, SRI-pinned CDN assets, `<meta name="csrf-token">`). |
| `GET /health` | `120/min` | Lazily initializes `AnalysisService` and checks `is_backend_prepared()` (`200` `ready` or `503` `unprepared`/`degraded`). |
| `POST /api/v1/analyze` | `20/min`, CSRF | Validates `AnalyzeRequest` and queues async job (`202` with `job_id`, `poll_url`); pass `?wait=true` for synchronous `200`. |
| `GET /api/v1/jobs/<job_id>` | `120/min` | Polls async job state (`queued`, `running`, `completed`, `failed`; `200` or `404`). |
| `POST /api/v1/jobs/status` | `120/min`, CSRF | Constant-URL CSRF-protected job status polling (`JobStatusRequest`, used by `app.js`). |
| `GET /api/v1/fhe/public-info` | `120/min` | Exposes `classifier_profile`, `head_architecture`, `input_dim`, `output_dim`, `labels`, `poly_coeffs`, `head_manifest_sha256`. |
| `POST /api/v1/fhe/classify` | `20/min`, CSRF | Evaluates `public_context_b64` + `ZKF1`-framed `encrypted_features_b64` (`<= 128 MiB` chars); rejects private contexts (`400`). |
| `POST /api/v1/auth/test` | `10/min`, CSRF | Verifies optional Bluesky credentials without logging secrets (`200` or `401`). |
| `POST /analyze`, `/generate_proof`, `/test_auth` | `20/min` / `120/min` / `10/min`, CSRF | Legacy synchronous/session-backed compatibility endpoints. |

**Error Status Mapping:** `400` (invalid Pydantic schema, malformed base64, missing/invalid CSRF token, or private CKKS context in Split-Client FHE), `401` (Bluesky authentication failure), `404` (expired/unknown `job_id` or zero matching posts), `422` (`PrivacyBackendError`), `429` (`JobQueueFullError` or `Flask-Limiter`), `502` (`ExternalServiceError` from Bluesky), `503` (unprepared or degraded backend on `/health`).

## Configuration

Copy `.env.example` to `.env` and adjust as needed (`ZKML_` prefix):

```bash
cp .env.example .env
```

<details>
<summary>All <code>ZKML_*</code> Environment Variables, Types, Bounds, and Defaults (<code>src/zkml_emotion/config.py</code>)</summary>

| Variable | Type / Choices | Default | Constraints / Notes |
| :--- | :--- | :--- | :--- |
| `ZKML_ENV` | `development` \| `testing` \| `production` | `development` | `production` requires `ZKML_SECRET_KEY >= 32` chars, forbids debug, forces `Secure` cookies. |
| `ZKML_SECRET_KEY` | `str \| None` | `None` | Required (`>= 32` chars) in `production`; `FLASK_SECRET_KEY` fallback in non-prod. |
| `ZKML_BASE_DIR` | `Path` | Repo root | Base path used to resolve `runtime_artifacts/`. |
| `ZKML_RUNTIME_DIR` | `Path \| None` | `None` | Overrides `<base_dir>/runtime_artifacts`. |
| `ZKML_PRIVACY_BACKEND` | `fhe` \| `zkp` \| `mock_zk` \| `plaintext` | `fhe` | Active privacy backend for CLI, web UI, and `/health`. |
| `ZKML_CLASSIFIER_PROFILE` | `potion_8m` \| `distilroberta_hartmann` \| `twitter_roberta` | `potion_8m` | Transformer profiles require `--extra transformers`. |
| `ZKML_POTION_MODEL_ID` | `str` | `minishlab/potion-base-8M` | Paired with `ZKML_POTION_REVISION` (`bf8b056651a2c21b8d2565580b8569da283cab23`). |
| `ZKML_HARTMANN_MODEL_ID` | `str` | `j-hartmann/emotion-english-distilroberta-base` | Paired with `ZKML_HARTMANN_REVISION` (`0e1cd914e3d46199ed785853e12b57304e04178b`). |
| `ZKML_TWITTER_MODEL_ID` | `str` | `cardiffnlp/twitter-roberta-base-emotion-multilabel-latest` | Paired with `ZKML_TWITTER_REVISION` (`30a56d88e47e493f08f93c786d49c526550b55b9`). |
| `ZKML_MAX_QUESTION_LENGTH` | `int` | `500` | `10..2000` characters. |
| `ZKML_DEFAULT_POST_LIMIT` | `int` | `20` | `1..50` posts. |
| `ZKML_MAX_POST_LIMIT` | `int` | `50` | `1..100` posts. |
| `ZKML_MAX_ZKP_POSTS` | `int` | `8` | `1..10` per-job EZKL sample proving cap. |
| `ZKML_ZKP_TIMEOUT_SEC` | `float` | `60.0` | `5.0..600.0` seconds per EZKL job budget. |
| `ZKML_MIN_SIMILARITY` | `float` | `0.12` | `-1.0..1.0` cosine similarity filter threshold. |
| `ZKML_BLUESKY_PUBLIC_APPVIEW` | `str` | `https://public.api.bsky.app` | Unauthenticated Bluesky AppView base URL. |
| `ZKML_BLUESKY_TIMEOUT_SEC` | `float` | `10.0` | `1.0..60.0` seconds per search request. |
| `ZKML_FLASK_HOST` | `str` | `127.0.0.1` | Bind host (`0.0.0.0` in `Dockerfile`). |
| `ZKML_FLASK_PORT` | `int` | `5000` | `1..65535`. |
| `ZKML_FLASK_DEBUG` | `bool` | `false` | Forbidden (`ConfigurationError`) when `ZKML_ENV=production`. |
| `ZKML_SESSION_COOKIE_SECURE` | `bool` | `false` | Auto-enabled when `ZKML_ENV=production`. |
| `ZKML_TRUST_PROXY_HEADERS` | `bool` | `false` | Enables single-hop `ProxyFix` behind TLS reverse proxies (e.g., Nginx/Caddy). |
| `ZKML_ALLOW_EMBED_ORIGIN` | `str \| None` | `None` | Optional HTTPS `frame-ancestors` origin (`SameSite=None`, requires secure cookies). |
| `ZKML_SYNC_UI` | `bool` | `false` | Routes UI `/api/v1/analyze` via `?wait=true` for serverless hosts without background threads. |
| `ZKML_RATE_LIMIT_ENABLED` | `bool` | `true` | Toggles `Flask-Limiter` enforcement. |
| `ZKML_JOB_WORKERS` | `int` | `2` | `1..8` `JobRunner` worker threads. |
| `ZKML_MAX_QUEUED_JOBS` | `int` | `16` | `1..128` pending jobs before returning `429`. |
| `ZKML_JOB_TTL_SEC` | `int` | `900` | `30..86400` seconds before finished jobs expire. |
| `ZKML_BLUESKY_USERNAME` | `str` | `""` | Optional operator Bluesky handle (used only when `ZKML_ALLOW_OPERATOR_BLUESKY_FALLBACK=true`). |
| `ZKML_BLUESKY_APP_PASSWORD` | `str` | `""` | App password for CLI or opt-in web fallback (never accepted via `--password`). |
| `ZKML_ALLOW_OPERATOR_BLUESKY_FALLBACK` | `bool` | `false` | Enables operator Bluesky credential fallback for unauthenticated web requests. |
| `ZKML_RELEASE_SHA` | `str` | `""` | Optional revision identifier exposed in `/health` `release` field during deployment rollouts. |

</details>

## Security Controls and Quality Gates

Key defensive controls enforced across the codebase (see [`SECURITY.md`](SECURITY.md) for the full threat model and private advisory process):

- **Cryptographic Key & Artifact Integrity**: `FHEPublicEvaluator` rejects private CKKS contexts (`eval_ctx.is_private()`); `ZKF1` binary framing replaces `pickle` across `src/` (`allow_pickle=False` in `head.py`); `fhe.prepared.json` and `ezkl.prepared.json` pin SHA-256 digests checked before every inference/proving run.
- **Path Containment & Secret Hygiene**: [`io_safe.py`](src/zkml_emotion/io_safe.py) enforces `os.path.realpath` + `os.path.commonpath` single-segment containment and `0600` mode for `client_keyring_context.ts`; [`logging_config.py`](src/zkml_emotion/logging_config.py) attaches `SecretRedactingFilter`.
- **Web Hardening**: `CSRFProtect`, `HttpOnly` / `SameSite=Lax` / `Secure` cookies, `MAX_CONTENT_LENGTH` (`140 MiB`), strict `Content-Security-Policy` (`frame-ancestors 'none'`), `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, and `.textContent`-only DOM updates in `app.js`.
- **Supply-Chain Pinning**: Pinned 40-char Hugging Face commit SHAs, `trust_remote_code=False`, `numpy>=2.5.5` security floor, SHA-pinned GitHub Actions, and `--only-binary :all: --require-hashes` in `Dockerfile`.

### Live Quality & Coverage Metrics

Verified across all 15 active GitHub checks (`quality-and-tests`, `Codecov LCOV Coverage`, `codecov/patch`, `Dependency Security Review`, `package-and-sbom`, `container-smoke`, `Analyze (python)`, `Analyze (javascript-typescript)`, `Analyze (actions)`, `CodeQL`, `SonarCloud Code Analysis`, `Codacy Static Code Analysis`, `CodeFactor`, `Gitar`, and `documentation-coverage`):

| Gate / Tool | Scope | Verified Result |
| :--- | :--- | :--- |
| `pytest` + `pytest-cov` | `tests/unit/` + `tests/integration/` (`branch = true`, `80%` floor) | **`141 passed`**, **`93.48%`** total line+branch coverage (`2101` stmts / `110` missed, `444` branches / `48` partial) |
| Codecov (`branch/main`) | LCOV aggregation (`codecov.yml`, `80%` patch target) | Live Codecov badge (LCOV aggregation alongside `93.48%` raw `pytest-cov` line+branch baseline) |
| `ruff` / `mypy` / `bandit` / `pip-audit` | `src/`, `tests/`, `scripts/`, `deploy/`, `run_web_app.py` | `0` lint, type, or SAST issues; `0` vulnerabilities in `requirements.txt` (temporary `pillow==13.0.0` / `CVE-2026-137940` exception for `streamlit` documented in `SECURITY.md`) |
| `scripts/check-upstream-drift.sh` | `.python-version` (`3.14`), `Dockerfile`, `pyproject.toml`, `uv.lock` / `requirements.txt`, Actions SHA pins | Passing (`--offline` & `--online`) |
| Packaging & Container QA | `scripts/verify_packaging.py`, `scripts/generate_sbom.py`, `package-and-sbom`, `container-smoke` | Clean-env wheel/CLI/health smoke, CycloneDX 1.5 + SPDX 2.3 SBOMs & `SHA256SUMS` passing |
| Static, Docs & Security CI | `CodeQL` (`python`, `javascript-typescript`, `actions`), `SonarCloud`, `Codacy`, `CodeFactor`, `Dependency Security Review`, `Gitar`, `documentation-coverage` | All passing (`Quality Gate: OK`) |

Run the full local verification suite before pushing changes:

```bash
uv sync --extra fhe --extra zkp --group dev
uv run ruff check src tests scripts deploy run_web_app.py
uv run mypy src deploy/streamlit
uv run bandit -q -r src deploy/streamlit
uv run pip-audit -r requirements.txt
uv run pytest -q --cov=src/zkml_emotion --cov-report=term-missing --cov-fail-under=80
./scripts/check-upstream-drift.sh --offline
uv run python scripts/verify_packaging.py
node --check src/zkml_emotion/web/static/js/app.js
```

> [!NOTE]
> `test_ezkl_backend_end_to_end_prove_verify_and_tamper_rejection` downloads `kzg.srs` and proves inside the `60s` per-job timeout; offline or slow networks may hit that timeout locally while GitHub CI (`ubuntu-latest`) runs the full 141-test suite.

## Packaging & Distribution

`zkml-emotion` separates production runtime, contributor development, QA/SBOM verification, and sanitized AI agent configuration into four distinct layers (see [`docs/PACKAGING.md`](docs/PACKAGING.md) for full details and non-bundleable external requirements):

- **Single-command lifecycle**: [`scripts/install.sh`](scripts/install.sh) (`--mode runtime|dev|wheel`, `--init-env`, `--update`, `--uninstall`, `--dry-run`)
- **Production container & compose**: [`Dockerfile`](Dockerfile) (optional `PREBAKE_PUBLIC_ARTIFACTS=1` pre-seeding for serverless `/tmp` hosts) + [`compose.yaml`](compose.yaml) (read-only rootfs, non-root `10001`, named `zkml_artifacts` volume)
- **Streamlit live showcase**: [`deploy/streamlit/app.py`](deploy/streamlit/app.py), [`deploy/streamlit/runtime.py`](deploy/streamlit/runtime.py), [`deploy/streamlit/validation.py`](deploy/streamlit/validation.py), [`deploy/streamlit/requirements.txt`](deploy/streamlit/requirements.txt), and [`.streamlit/config.toml`](.streamlit/config.toml)
- **GitHub Pages & deployment verification**: [`deploy-pages.yml`](.github/workflows/deploy-pages.yml) + [`scripts/build_pages.py`](scripts/build_pages.py) (`github-pages`, decoupled via `LIVE_APP_URL`), [`scripts/verify_streamlit_live.py`](scripts/verify_streamlit_live.py) + [`scripts/streamlit_live_helpers.py`](scripts/streamlit_live_helpers.py), and [`scripts/verify_live_deployment.py`](scripts/verify_live_deployment.py) (with paused manual [`scripts/hf_space.py`](scripts/hf_space.py))
- **Development environment**: [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json), [`.devcontainer/Dockerfile.dev`](.devcontainer/Dockerfile.dev), and [`compose.dev.yml`](compose.dev.yml)
- **SBOM, checksums & clean-env QA**: [`scripts/generate_sbom.py`](scripts/generate_sbom.py) (CycloneDX 1.5, SPDX 2.3, `SHA256SUMS`) and [`scripts/verify_packaging.py`](scripts/verify_packaging.py)
- **Sanitized AI agent templates**: [`.agents/templates/README.md`](.agents/templates/README.md) (zero secrets, tokens, or private history)
- **Licensing & notices**: [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)

## License

Released into the public domain under the [Unlicense](LICENSE). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for bundled third-party Python package and SRI-pinned CDN notices.

Preserved historical bootcamp snapshots remain tagged at `archive/fhe-bootcamp` and `archive/ezkl-mock-bootcamp`.

---

<div align="center">

**Made with 🧡 for the privacy-preserving ML and zero-knowledge engineering community.**

zkml-emotion (`v1.0.0`) · [Unlicense](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Security policy](SECURITY.md)

[↑ Back to top](#zkml-emotion)

</div>
