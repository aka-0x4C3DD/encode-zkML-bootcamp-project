# Repository Engineering Instructions

- Package root: `src/zkml_emotion/` (`uv` managed Python 3.14, `requires-python = ">=3.12,<3.15"`).
- Default NLP/ML stack: deterministic `BlueskyQueryBuilder` + `SemanticPostReranker` (no `spacy`) + `minishlab/potion-base-8M` (`bf8b056651a2c21b8d2565580b8569da283cab23`) + distilled 2-layer polynomial MLP head (`256 -> 64 -> 0.125*z^2 + 0.5*z -> 7`).
- Cryptographic invariants:
  - `TenSEALFHEBackend`: `FHEPublicEvaluator` must never hold a secret key (`assert not eval_ctx.is_private()`) or call `.decrypt()`. Zero `pickle` anywhere in `src/`.
  - `EZKLBackend`: prove compact head ONNX per sample within `max_zkp_posts`, pin `vk.key`/`settings.json`/`kzg.srs` SHA-256 digests, and enforce `ezkl.verify()`.
- Web security invariants: `create_app()` loads models lazily, disables `debug=True` by default, enforces `CSRFProtect`, strict CSP, and `.textContent`-only DOM rendering in `app.js`.
- Documentation, Screenshot & Mermaid invariants: `README.md` must embed an authentic, secret-sanitized live-UI showcase screenshot stored under `screenshots/` (documented in `screenshots/README.md`) near the top before `## Architecture`, and must maintain both a Mermaid architecture diagram (`flowchart`) and a Mermaid sequence diagram (`sequenceDiagram`) reflecting verified code paths, using GitHub-valid Mermaid syntax (in `flowchart` blocks, enclose node labels and `subgraph` titles in double quotes whenever parentheses `()` or brackets `[]` appear; in `sequenceDiagram` blocks, do **not** wrap `participant` aliases, messages, `Note` text, or `loop` labels in surrounding literal double quotes; use zero HTML tags such as `<br>`, `<br/>`, `<b>`, or `<code>` anywhere in any Mermaid block; and use only GitHub-supported diagram types).
- Verification gate: run `uv run ruff check src tests scripts run_web_app.py`, `uv run mypy src`, `uv run bandit -q -r src`, and `uv run pytest -q --cov=src/zkml_emotion --cov-fail-under=80`.
