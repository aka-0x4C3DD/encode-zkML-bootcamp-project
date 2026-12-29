# Packaging, Reproducibility & Distribution Guide

`zkml-emotion` is packaged with strict separation across four operational layers, deterministic lockfile/SBOM/checksum generation, and non-destructive single-command lifecycle tooling.

## 1. Supported Platforms, Architectures & Packaging Formats

| Format | Artifact / Entrypoint | Supported Platforms & Constraints |
| :--- | :--- | :--- |
| Python Wheel & Sdist | `pyproject.toml` (`hatchling`, `zkml_emotion-*.whl` / `.tar.gz`) | Python `>=3.12,<3.15` (`3.14` recommended). Core + `[fhe]` + `[zkp]` target Linux `x86_64` (`manylinux`); `tenseal` (`0.3.18`) and `ezkl` (`23.0.5`) have platform/architecture-specific native wheel availability (`arm64`/non-Linux users may use `plaintext` / `mock_zk` or build/install extras selectively). |
| Production OCI Container | `Dockerfile` + `compose.yaml` | Multi-stage `python:3.14-slim@sha256:...` (`linux/amd64`, `linux/arm64` base index; `requirements.txt` includes `tenseal` + `ezkl` wheels for `linux/amd64`). Runs as non-root UID/GID `10001` with read-only rootfs support in `compose.yaml`. |
| Development Container | `.devcontainer/devcontainer.json`, `.devcontainer/Dockerfile.dev`, `compose.dev.yml` | Digest-pinned `python:3.14-slim`, pinned `uv`, non-root `devuser` (`10001`), `UV_LINK_MODE=copy`, VS Code Python/Ruff/Mypy extensions. |
| Streamlit Community Cloud Showcase | `deploy/streamlit/app.py`, `deploy/streamlit/runtime.py`, `deploy/streamlit/requirements.txt`, `.streamlit/config.toml` | Isolated dependency manifest placed beside `deploy/streamlit/app.py` (taking precedence over root `uv.lock` / `requirements.txt` on Streamlit Cloud); shares `AnalysisService` from `src/zkml_emotion/` via `sys.path` with zero `-e .` install. |
| GitHub Pages Entry Point | `.github/workflows/deploy-pages.yml`, `scripts/build_pages.py`, `docs/pages/index.html` | Static site decoupled via `LIVE_APP_URL` repository variable; falls back cleanly to honest repository/entrypoint links when `LIVE_APP_URL` is unset. |
| Single-Command CLI Installer | `scripts/install.sh`, `setup_and_run.sh`, `setup_and_run.bat` | Linux/macOS (`bash` + `uv`); Windows quick-start (`setup_and_run.bat`). |

---

## 2. Separated Packaging Layers

### Layer 1 — Production / Runtime

Minimal runtime installation with zero development/test tooling:

- **Python CLI / venv (`scripts/install.sh`)**:

  ```bash
  ./scripts/install.sh --mode runtime --extras fhe,zkp --init-env
  ```

- **Standalone wheel install (from `dist/` or isolated staging)**:

  ```bash
  ./scripts/install.sh --mode wheel --extras fhe,zkp --prefix ~/.local/share/zkml-emotion/venv
  ```

- **Container (`podman` or `docker`)**:

  ```bash
  podman build -t zkml-emotion:local .
  podman volume create zkml_artifacts
  podman run --rm -v zkml_artifacts:/app/runtime_artifacts zkml-emotion:local \
    sh -c "zkml-emotion export-model && zkml-emotion prepare-backend --backend fhe"
  podman run --rm -p 127.0.0.1:5000:5000 \
    -e ZKML_SECRET_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')" \
    -v zkml_artifacts:/app/runtime_artifacts \
    zkml-emotion:local
  ```

- **Compose (`podman compose` or `docker compose`)**:

  ```bash
  export ZKML_SECRET_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
  podman compose up --build
  ```

  `compose.yaml` enforces `read_only: true`, `cap_drop: [ALL]`, `no-new-privileges:true`, a `256m` `noexec,nosuid` `/tmp` `tmpfs`, and persists `runtime_artifacts` + Hugging Face cache inside the `zkml_artifacts` named volume (`/app/runtime_artifacts`).

### Layer 2 — Development

Reproducible contributor environment synced from `uv.lock` with `--group dev`:

```bash
./scripts/install.sh --mode dev --extras fhe,zkp --init-env
# Or via compose.dev.yml / VS Code Dev Containers:
podman compose -f compose.dev.yml up --build
```

Open the repository in VS Code / Dev Containers to use `.devcontainer/devcontainer.json` (runs `uv sync --frozen --extra fhe --extra zkp --group dev` as `devuser`).

### Layer 3 — QA / Testing, SBOM & Checksum Verification

Build reproducible wheel/sdist archives, generate deterministic CycloneDX 1.5 + SPDX 2.3 SBOMs and `SHA256SUMS`, and verify clean-environment installation outside the repository:

```bash
# Build wheel + sdist cleanly into dist/
uv build --no-sources --out-dir dist

# Generate deterministic CycloneDX 1.5 + SPDX 2.3 SBOMs + SHA256SUMS
SOURCE_DATE_EPOCH="$(git log -1 --format=%ct)" \
  uv run python scripts/generate_sbom.py --out-dir sbom --dist-dir dist

# Verify checksums via both sha256sum and generate_sbom.py --verify-only
(cd sbom && sha256sum -c SHA256SUMS)
uv run python scripts/generate_sbom.py --out-dir sbom --verify-only

# Clean-environment wheel build, isolated venv install, CLI & /health smoke, upgrade & uninstall
uv run python scripts/verify_packaging.py
```

`scripts/check-upstream-drift.sh --offline` verifies single-source Python (`3.14`), NumPy (`>=2.5.5`), `uv.lock`/`requirements.txt` parity, digest-pinned `Dockerfile` and `.devcontainer/Dockerfile.dev`, and 40-char SHA-pinned GitHub Actions workflows.

### Layer 4 — Sanitized AI Agent & Automation Layer

Repository agent assets are strictly decoupled from host secrets, tokens, and private transcripts:

- `.agents/templates/README.md` — Repository-vs-host boundary rules
- `.agents/templates/mcp-servers.example.json` — Placeholder `${ENV_VAR}` MCP configuration
- `.agents/templates/skills-manifest.json` — Declarative skills and local verification gates
- `.agents/templates/env.agent.example` — Placeholder environment template

---

## 3. Single-Command Lifecycle (`scripts/install.sh`)

```bash
# Help & dry-run preview
./scripts/install.sh --help
./scripts/install.sh --mode runtime --dry-run

# Update existing installation
./scripts/install.sh --mode runtime --update
./scripts/install.sh --mode wheel --update --prefix ~/.local/share/zkml-emotion/venv

# Safe uninstall (requires managed markers; never deletes /, $HOME, repo root, or .env)
./scripts/install.sh --uninstall --prefix .venv
./scripts/install.sh --uninstall --purge-artifacts --prefix .venv
```

---

## 4. Streamlit Community Cloud Showcase & GitHub Pages Wiring

- **Isolated Entrypoint & Dependency Precedence**: Streamlit Community Cloud resolves dependencies in the entrypoint directory (`deploy/streamlit/requirements.txt`) before the repository root (`uv.lock`, `requirements.txt`, `pyproject.toml`), while reading `.streamlit/config.toml` from the repository root (`headless = true`, `gatherUsageStats = false`). `deploy/streamlit/app.py` and `deploy/streamlit/runtime.py` prepend `src/` to `sys.path` and `PYTHONPATH` so `zkml_emotion` and EZKL `spawn` workers resolve cleanly without an editable install.
- **Local Showcase & Browser Verification**:

  ```bash
  # Launch the Streamlit capability showcase locally (plaintext default; opt-in FHE/ZKP via env)
  uv run streamlit run deploy/streamlit/app.py

  # Run signed-out desktop + mobile Playwright verification and Flask /health + / header checks
  uv run --with playwright python scripts/verify_streamlit_live.py --start-local --check-flask --headed=false
  ```

- **Decoupled GitHub Pages (`deploy-pages.yml` + `scripts/build_pages.py`)**: `.github/workflows/deploy-pages.yml` passes `--app-url "${{ vars.LIVE_APP_URL }}"` to `scripts/build_pages.py`. When `LIVE_APP_URL` is set, the built page renders `Launch Live Demo` pointing to that URL; when `LIVE_APP_URL` is unset or empty, it renders `Browse Source on GitHub` and `Streamlit Entrypoint` so no CTA ever points a live-demo label at the repository or a dead service.
- **Rollback Instructions**:
  1. **Disable heavy crypto modes on Streamlit Cloud without redeploying code**: Set `ZKML_STREAMLIT_ENABLE_FHE = "false"` and `ZKML_STREAMLIT_ENABLE_ZKP = "false"` in Streamlit Cloud Secrets to revert immediately to `Plaintext Baseline` while keeping `"Analyse text"` and `"Search Bluesky"` functional.
  2. **Unlink GitHub Pages live CTA**: Clear or remove the `LIVE_APP_URL` repository variable in GitHub Settings → Actions → Variables and re-run `Deploy GitHub Pages` (`deploy-pages.yml`); Pages automatically reverts to honest repository/entrypoint links.
  3. **Full code rollback**: Revert the showcase commit on `main` (`git revert <commit>`) or re-point `LIVE_APP_URL` to a verified deployment.

---

## 5. Non-Bundleable External Requirements

The following external resources and host tools are intentionally **not bundled** inside Python wheels, sdists, or OCI images:

1. **Hugging Face Model Weights**: `minishlab/potion-base-8M` (default), `j-hartmann/emotion-english-distilroberta-base`, and `cardiffnlp/twitter-roberta-base-emotion-multilabel-latest` (optional `[transformers]`), fetched by pinned commit SHA into `HF_HOME` (`~/.cache/huggingface` or `/app/runtime_artifacts/.cache/huggingface`).
2. **EZKL KZG Structured Reference String (`kzg.srs`)**: Downloaded/generated into `runtime_artifacts/ezkl/` when preparing the `[zkp]` backend (`zkml-emotion prepare-backend --backend zkp`).
3. **Bluesky AppView API & Optional App Passwords**: Live post queries contact `https://public.api.bsky.app` (configurable via `ZKML_BLUESKY_PUBLIC_APPVIEW`); authenticated sessions use `ZKML_BLUESKY_APP_PASSWORD` or `--prompt-password`.
4. **Host Container & Toolchain Runtimes**: `uv`, `podman` / `docker`, `shellcheck`, `actionlint`, `zizmor`, `gitleaks`, `qlty`, and `sonar` CLI are installed on the host or CI runner.
5. **External CI / Code-Quality SaaS Credentials**: Codecov OIDC, SonarCloud, Codacy, CodeFactor, and Gitar integrations operate via GitHub repository configuration and secrets/OIDC, never local repo files.

---

## 6. Licensing & Third-Party Notices

`zkml-emotion` is dedicated to the public domain under the [Unlicense](../LICENSE). See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) (bundled inside both wheel `.dist-info/licenses/` and sdist) for third-party Python package and SRI-pinned CDN notices.
