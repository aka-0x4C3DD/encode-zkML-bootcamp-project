# Repository Engineering Instructions

- Package root: `src/zkml_emotion/` (`uv` managed Python 3.13, `requires-python = ">=3.12,<3.14"`).
- Default NLP/ML stack: deterministic `BlueskyQueryBuilder` + `SemanticPostReranker` (no `spacy`) + `minishlab/potion-base-8M` (`bf8b056651a2c21b8d2565580b8569da283cab23`) + distilled 2-layer polynomial MLP head (`256 -> 64 -> 0.125*z^2 + 0.5*z -> 7`).
- Cryptographic invariants:
  - `TenSEALFHEBackend`: `FHEPublicEvaluator` must never hold a secret key (`assert not eval_ctx.is_private()`) or call `.decrypt()`. Zero `pickle` anywhere in `src/`.
  - `EZKLBackend`: prove compact head ONNX per sample within `max_zkp_posts`, pin `vk.key`/`settings.json`/`kzg.srs` SHA-256 digests, and enforce `ezkl.verify()`.
- Web security invariants: `create_app()` loads models lazily, disables `debug=True` by default, enforces `CSRFProtect`, strict CSP, and `.textContent`-only DOM rendering in `app.js`.
- Verification gate: run `uv run ruff check src tests scripts run_web_app.py`, `uv run mypy src`, `uv run bandit -q -r src`, and `uv run pytest -q --cov=src/zkml_emotion --cov-fail-under=80`.
