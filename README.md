# Privacy-Preserving Bluesky Emotion Analysis (`zkml-emotion`)

A modular, cryptographically sound Bluesky emotion-analysis platform combining **`minishlab/potion-base-8M`** static text embeddings, a distilled **2-layer polynomial MLP head (`256 -> 64 -> poly -> 7`)**, **TenSEAL CKKS FHE**, and **EZKL Halo2/KZG ZKP**.

---

## Architecture Overview

```text
User Question ─▶ BlueskyQueryBuilder (0 MB deterministic BM25 query)
                        │
                        ▼
                 BlueskyClient (public.api.bsky.app fallback, timeouts/retries)
                        │
                        ▼
                 SemanticPostReranker (potion-base-8M cosine similarity filter)
                        │
                        ▼
                 EmotionClassifier (256-dim embeddings / optional 768-dim RoBERTa)
                        │
          ┌─────────────┼─────────────┬─────────────┐
          ▼             ▼             ▼             ▼
   TenSEALFHE      EZKLBackend    Plaintext     MockZK
   (CKKS FHE)    (Halo2/KZG ZKP)  (Baseline)  (Dev/CI Only)
```

### Model & NLP Stack

| Component | Default Profile (`potion_8m`) | Optional Profiles (`[transformers]`) |
| :--- | :--- | :--- |
| **Query Planning** | `BlueskyQueryBuilder` (deterministic BM25 + `\b` acronyms; zero `spaCy`) | Same |
| **Semantic Filter** | `SemanticPostReranker` (cosine similarity on encoder vectors) | Same |
| **Text Encoder** | `minishlab/potion-base-8M` (`256`-dim, pinned HF SHA) | `distilroberta_hartmann` or `twitter_roberta` (`768`-dim) |
| **Classification Head** | Distilled 2-layer polynomial MLP (`256 -> 64 -> 0.125z² + 0.5z -> 7`) | Linear `out_proj` (`768 -> 7`) |

---

## Honest Privacy & Verification Boundaries

1. **Single-Node Web Mode (`PRIVACY_BACKEND=fhe`):**
   - Server fetches **public** Bluesky posts and encodes features.
   - `FHEClientKeyring` holds the secret CKKS key; `FHEPublicEvaluator` receives **only** the public evaluation context (`assert not eval_ctx.is_private()`) and executes the entire 2-layer polynomial MLP homomorphically with **zero `.decrypt()` calls**.
   - Returned emotion counts and charts come directly from the decrypted FHE output logits.
2. **Split-Client FHE Mode (`GET /api/v1/fhe/public-info`, `POST /api/v1/fhe/classify`):**
   - Client encodes & encrypts features locally and sends only `public_context_b64` + `ZKF1`-framed ciphertexts (`encrypted_features_b64`).
   - Server holds **no secret key**, evaluates homomorphically, and returns `encrypted_logits_b64` for client-side decryption.
3. **Verifiable Head ZKP Mode (`PRIVACY_BACKEND=zkp`):**
   - Exports the compact `[1, D] -> [1, 7]` classification head ONNX graph, pins `settings.json`, `circuit.ezkl`, `vk.key`, `pk.key`, and `kzg.srs` SHA-256 digests, and proves/verifies up to `ZKML_MAX_ZKP_POSTS` (default `8`) per job inside isolated temp directories.
   - Returned predictions are bound to `proof.json` public outputs (`rescaled_outputs`). Note: feature extraction runs outside the Halo2 circuit.
4. **Plaintext & Mock Modes (`plaintext`, `mock_zk`):**
   - Explicitly report `verified: false` (and `is_mock: true` for `mock_zk`) in both CLI and web UI.

---

## Quick Start

### Using `uv` (Recommended, Python `>=3.12,<3.15`)

```bash
# 1. Sync environment with FHE + ZKP backends
uv sync --extra fhe --extra zkp

# 2. Export fixed-shape ONNX head & prepare active privacy backend (fhe by default)
uv run zkml-emotion export-model
uv run zkml-emotion prepare-backend

# 3. Run Gunicorn (1 worker + 4 threads when using in-memory JobRunner)
uv run gunicorn --workers 1 --threads 4 --bind 127.0.0.1:5000 "zkml_emotion.web:create_app()"
```

Or run the automated setup script:

```bash
./setup_and_run.sh
```

### CLI Usage

```bash
# Analyze public Bluesky posts with TenSEAL FHE and save chart
uv run zkml-emotion analyze --question "How do people feel about Ethereum zkML?" --backend fhe --visualize

# Prepare and verify with EZKL Halo2 ZKP (up to ZKML_MAX_ZKP_POSTS posts)
ZKML_PRIVACY_BACKEND=zkp uv run zkml-emotion prepare-backend
uv run zkml-emotion analyze --question "zero knowledge proofs" --backend zkp --limit 4
```

Optional Bluesky authentication uses `ZKML_BLUESKY_APP_PASSWORD` or `--prompt-password` (CLI `--password` is intentionally rejected so credentials never leak into process listings).

---

## Configuration

Copy `.env.example` to `.env` and adjust as needed (`ZKML_` prefix):

- `ZKML_ENV`: `development` | `testing` | `production` (`production` requires `ZKML_SECRET_KEY >= 32` chars and forbids `ZKML_FLASK_DEBUG=true`).
- `ZKML_PRIVACY_BACKEND`: `fhe` | `zkp` | `mock_zk` | `plaintext`.
- `ZKML_CLASSIFIER_PROFILE`: `potion_8m` | `distilroberta_hartmann` | `twitter_roberta` (requires `--extra transformers`).
- `ZKML_MAX_ZKP_POSTS`: per-job EZKL proving cap (`1..10`, default `8`).

---

## Development & Verification Gates

```bash
uv sync --extra fhe --extra zkp --group dev
uv run ruff check src tests scripts run_web_app.py
uv run mypy src
uv run bandit -q -r src
uv run pip-audit
uv run pytest -q --cov=src/zkml_emotion --cov-report=term-missing --cov-fail-under=80
./scripts/check-upstream-drift.sh --offline
```

To regenerate the distilled `potion-base-8M` classification head from GoEmotions + Hartmann DistilRoBERTa:

```bash
uv pip install --torch-backend=cpu "torch>=2.5,<3.0" "transformers>=4.48,<6.0"
uv run python scripts/distill_potion_head.py --samples-per-class 350 --epochs 450
```
