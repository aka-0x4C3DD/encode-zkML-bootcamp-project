# Security Policy

## Supported Versions

| Version | Release / Tags | Supported |
| --- | --- | --- |
| `1.0.x` | Current consolidated release (`main`, [`pyproject.toml`](pyproject.toml)) | Yes |
| `< 1.0.0` | Bootcamp snapshots (`archive/fhe-bootcamp`, `archive/ezkl-mock-bootcamp`) | No |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities (especially CKKS private-key leakage, EZKL proof/digest bypasses, Flask CSRF/CSP/XSS issues, path traversal, or credential exposure) in public GitHub issues or pull requests.

Instead, submit a private report via **[GitHub Security Advisories for `aka-0x4C3DD/encode-zkML-bootcamp-project`](https://github.com/aka-0x4C3DD/encode-zkML-bootcamp-project/security/advisories/new)** with:

1. Affected component(s) (`fhe_tenseal.py`, `zk_ezkl.py`, `framing.py`, `io_safe.py`, `web/`, `cli.py`, or CI workflows) and commit SHA.
2. Minimal reproduction steps and expected vs. actual cryptographic, privacy, or web security boundary behavior.
3. Redacted configuration context (remove any `ZKML_SECRET_KEY`, `FLASK_SECRET_KEY`, or Bluesky app passwords before sharing).

Maintainers aim to acknowledge private reports within **72 hours**, validate impact, prepare a regression-tested fix privately when needed, and coordinate disclosure once patched commits are merged.

## Cryptographic & Application Threat Model

- **TenSEAL CKKS FHE (`src/zkml_emotion/privacy/fhe_tenseal.py`, `src/zkml_emotion/privacy/framing.py`):**
  - `FHEClientKeyring` retains the secret CKKS context (`client_keyring_context.ts`, created with owner-only `0600` permissions via `_write_private_file`) for encryption and client-side decryption.
  - `FHEPublicEvaluator` receives only the stripped evaluation context (`save_secret_key=False`), rejects private contexts (`if eval_ctx.is_private()` raises `PrivacyBackendError`), executes the 2-layer polynomial MLP homomorphically with **zero** `.decrypt()` calls, and uses length-prefixed `ZKF1` binary framing (`pack_frames` / `unpack_frames`) with zero `pickle`.
  - In single-node web mode (`ZKML_PRIVACY_BACKEND=fhe`), the backend operates on public Bluesky posts using a local keyring; in Split-Client FHE mode (`/api/v1/fhe/public-info` and `/api/v1/fhe/classify`), clients encrypt features locally and the server holds no secret key.
- **EZKL Halo2/KZG ZKP (`src/zkml_emotion/privacy/zk_ezkl.py`):**
  - Generates and verifies Halo2/KZG proofs exclusively for the compact classification head (`proof_scope: "classification_head_only"`, bounded by `ZKML_MAX_ZKP_POSTS` in `1..10` and `ZKML_ZKP_TIMEOUT_SEC`). Bluesky retrieval, semantic reranking, and `potion-base-8M` embedding extraction occur outside the ZK circuit.
  - `EZKLBackend.is_prepared()` pins SHA-256 digests of `head_model.onnx`, `settings.json`, `circuit.ezkl`, `vk.key`, `pk.key`, and `kzg.srs` in `ezkl.prepared.json`, and `EZKLBackend.verify_proof_file()` runs `ezkl.verify()` before accepting `rescaled_outputs` from `proof.json`.
- **Honest Non-Verifying Modes (`plaintext`, `mock_zk`):**
  - Explicitly report `verified: false` (and `is_mock: true` for `mock_zk`) in both CLI outputs and web API responses.
- **Web, Artifact & Credential Hardening:**
  - `ZKML_ENV=production` in [`src/zkml_emotion/config.py`](src/zkml_emotion/config.py) forbids `ZKML_FLASK_DEBUG=true` and requires `ZKML_SECRET_KEY` (`>= 32` characters).
  - `create_app()` in [`src/zkml_emotion/web/__init__.py`](src/zkml_emotion/web/__init__.py) enforces `CSRFProtect`, `HttpOnly` / `SameSite=Lax` / `Secure` cookies, strict `Content-Security-Policy`, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, and `Flask-Limiter` rate limits, paired with `.textContent`-only DOM rendering in [`src/zkml_emotion/web/static/js/app.js`](src/zkml_emotion/web/static/js/app.js).
  - [`src/zkml_emotion/io_safe.py`](src/zkml_emotion/io_safe.py) enforces `os.path.realpath` and `os.path.commonpath` directory containment for serialized artifacts.
  - Bluesky authentication uses `ZKML_BLUESKY_APP_PASSWORD` or `--prompt-password` rather than exposing passwords in CLI process arguments, and Hugging Face model downloads pin commit `revision=` SHAs.

## Dependency Vulnerability Exceptions

Temporary exceptions are tracked transparently here and revisited when upstream releases a patched version:

- **`pillow==13.0.0` (`CVE-2026-137940` / `GHSA-rr9w-vmjp-9cg9`, medium severity):**
  - **Upstream status:** Unpatched (`fix_versions: []` on PyPI at the time of recording).
  - **Exposure & impact assessment:** Affects only `PIL.ImageMath` TIFF mode-`I` arithmetic, which is unused by `zkml_emotion` and `deploy/streamlit/`. Production Flask/CLI dependencies (`requirements.txt`) do not include `pillow`; it enters solely as a transitive dependency of `streamlit` (`deploy/streamlit/requirements.txt` and the `dev` dependency group).
  - **CI controls:** Audited explicitly via `--ignore-vuln CVE-2026-137940` in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (for `.venv` and `deploy/streamlit/requirements.txt`) and `allow-ghsas: GHSA-rr9w-vmjp-9cg9` in [`.github/workflows/dependency-review.yml`](.github/workflows/dependency-review.yml), while `requirements.txt` continues to be scanned without exceptions and all other `moderate`+ advisories remain blocking.
