# zkml-emotion Review Invariants

When reviewing pull requests in `aka-0x4C3DD/encode-zkML-bootcamp-project`, enforce every invariant below:

## TenSEAL CKKS FHE Public/Secret Split

- Enforce strict context separation in `src/zkml_emotion/privacy/fhe_tenseal.py`: `FHEPublicEvaluator.evaluate_encrypted()` must receive only a public evaluation context (`assert not eval_ctx.is_private()` / reject private contexts with `PrivacyBackendError`) and perform **zero** `.decrypt()` calls.
- Reject `pickle` across `src/`: serialize ciphertexts exclusively via length-prefixed `ZKF1` binary framing (`pack_frames` / `unpack_frames` in `src/zkml_emotion/privacy/framing.py`).
- Keep `client_keyring_context.ts` restricted to owner-only permissions (`0600`) via `_write_private_file`.

## EZKL Halo2/KZG ZKP Verification & Digest Pinning

- Enforce bounded per-job proving (`max_zkp_posts` cap and timeout checks) in `src/zkml_emotion/privacy/zk_ezkl.py`.
- Verify SHA-256 digests for `head_model.onnx`, `settings.json`, `circuit.ezkl`, `vk.key`, `pk.key`, and `kzg.srs` in `EZKLBackend.is_prepared()` before proving.
- Require `ezkl.verify()` via `EZKLBackend.verify_proof_file()` and bind returned predictions to `proof.json` public outputs (`rescaled_outputs`), keeping `verified: false` / `is_mock: true` honest for `plaintext` and `mock_zk`.

## Web Security, Path Containment & Model Pinning

- Require `CSRFProtect`, strict `Content-Security-Policy` (default `frame-ancestors 'none'` + `X-Frame-Options: DENY`, `base-uri 'self'`, `form-action 'self'`, permitting `frame-ancestors 'self' <origin>` only when `ZKML_ALLOW_EMBED_ORIGIN` is set to a validated HTTPS origin), `HttpOnly` cookies (`SameSite=Lax` by default, or `SameSite=None` with `SESSION_COOKIE_SECURE=True` only when `ZKML_ALLOW_EMBED_ORIGIN` is set), rate limiting, and `Settings.validate_security()` in `src/zkml_emotion/web/__init__.py` and `src/zkml_emotion/config.py`.
- Require `.textContent`-only DOM updates (zero `innerHTML` or unescaped HTML interpolation) in `src/zkml_emotion/web/static/js/app.js`.
- Enforce `io_safe.py` (`write_text_artifact` / `write_json_artifact`) `os.path.realpath` and `os.path.commonpath` containment on generated artifacts, and pin Hugging Face `from_pretrained()` calls with explicit `revision=` commit SHAs.

## CI & Workflow Security

- Require 40-character commit SHA pinning on every GitHub Action in `.github/workflows/**`, Node 24+ runtimes, `persist-credentials: false`, least-privilege `permissions` blocks, and >=80% coverage via `pytest --cov=src/zkml_emotion`.
