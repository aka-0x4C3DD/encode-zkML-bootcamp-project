# Copilot Code Review Instructions

Check every pull request for:

1. No `.decrypt()` calls or private CKKS context loading inside `src/zkml_emotion/privacy/fhe_tenseal.py:FHEPublicEvaluator`.
2. No `pickle` imports or unpinned `from_pretrained()` calls without `revision=`.
3. No unescaped HTML interpolation (`innerHTML` / jQuery `.append(...)` of template strings) in `src/zkml_emotion/web/static/js/app.js`.
4. Single-worker Gunicorn alignment (`--workers 1`) while using the in-memory `JobRunner`, and >= 80% test coverage via `uv run pytest`.
