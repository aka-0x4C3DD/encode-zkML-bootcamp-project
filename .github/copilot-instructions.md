# Copilot Code Review Instructions

Check every pull request for:

1. No `.decrypt()` calls or private CKKS context loading inside `src/zkml_emotion/privacy/fhe_tenseal.py:FHEPublicEvaluator`.
2. No `pickle` imports or unpinned `from_pretrained()` calls without `revision=`.
3. No unescaped HTML interpolation (`innerHTML` / jQuery `.append(...)` of template strings) in `src/zkml_emotion/web/static/js/app.js`.
4. Single-worker Gunicorn alignment (`--workers 1`) while using the in-memory `JobRunner`, and >= 80% test coverage via `uv run pytest`.
5. Every PR touching `README.md` or architectural documentation maintains:
   - An authentic, secret-sanitized live-UI showcase screenshot stored under `screenshots/` (documented in `screenshots/README.md`) and embedded near the top of `README.md` before `## Architecture` (never mocked or fabricated).
   - Both a Mermaid architecture diagram (`flowchart`) and a Mermaid sequence diagram (`sequenceDiagram`) in `README.md` using valid GitHub Mermaid syntax (double-quoted `flowchart` node labels and `subgraph` titles whenever parentheses `()` or brackets `[]` appear; **no** surrounding literal double quotes on `sequenceDiagram` `participant` aliases, messages, `Note` text, or `loop` labels; zero HTML tags in any node, subgraph, participant, note, loop, or message label; and verified codebase symbols only).
