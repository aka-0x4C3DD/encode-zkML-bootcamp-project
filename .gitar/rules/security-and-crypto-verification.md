---
title: "Security, Cryptographic Boundary & CI Verification"
description: "Enforce TenSEAL CKKS key separation, EZKL proof verification, Flask CSRF/CSP/XSS safety, path containment, and SHA-pinned workflows on sensitive PRs."
type: check
when: "PRs modifying src/zkml_emotion/privacy/**, src/zkml_emotion/web/**, src/zkml_emotion/io_safe.py, src/zkml_emotion/config.py, src/zkml_emotion/ml/**, scripts/**, .github/workflows/**, .github/dependabot.yml, .aikido, codecov.yml, or .codacy.yml"
actions: "Verify every cryptographic, web, path-containment, and CI invariant below and flag missing negative security tests or SHA-pinning regressions."
---

## Security, Cryptographic Boundary & CI Verification

When any listed path is changed:

- Confirm `FHEPublicEvaluator` in `src/zkml_emotion/privacy/fhe_tenseal.py` enforces non-private CKKS contexts (`assert not eval_ctx.is_private()` / `if eval_ctx.is_private()` rejection), makes zero `.decrypt()` calls, and never imports or uses `pickle`.
- Confirm `EZKLBackend` in `src/zkml_emotion/privacy/zk_ezkl.py` pins SHA-256 digests for `vk.key`, `pk.key`, `settings.json`, `circuit.ezkl`, `head_model.onnx`, and `kzg.srs`, enforces bounded sample caps, and verifies proofs via `ezkl.verify()`.
- Confirm Flask app setup in `src/zkml_emotion/web/__init__.py` enforces `CSRFProtect`, strict CSP, and production secret checks, and `src/zkml_emotion/web/static/js/app.js` uses `.textContent`-only DOM rendering without `innerHTML`.
- Confirm artifact writes use `io_safe.py` path-containment checks (`os.path.realpath` / `os.path.commonpath`) and model downloads pin commit `revision=` SHAs.
- Confirm all workflow actions under `.github/workflows/**` use 40-character commit SHAs, Node 24+ runtimes, `persist-credentials: false`, and least-privilege `permissions` blocks.
