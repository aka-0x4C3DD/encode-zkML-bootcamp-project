---
title: zkML Bluesky Emotion Analysis
emoji: 🔐
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 5000
pinned: false
license: unlicense
short_description: Privacy-preserving Bluesky emotion analysis with Model2Vec, TenSEAL CKKS FHE & EZKL ZKP
---

## zkML Bluesky Emotion Analysis (`zkml-emotion`)

Privacy-preserving 7-class Ekman emotion analysis over public Bluesky posts combining [`minishlab/potion-base-8M`](https://huggingface.co/minishlab/potion-base-8M) static embeddings, a distilled 2-layer polynomial MLP (`256 -> 64 -> 0.125z^2 + 0.5z -> 7`), **TenSEAL CKKS FHE**, and **EZKL Halo2/KZG ZKP**.

## Links

- **GitHub Repository:** [aka-0x4C3DD/encode-zkML-bootcamp-project](https://github.com/aka-0x4C3DD/encode-zkML-bootcamp-project)
- **GitHub Pages Documentation:** [aka-0x4c3dd.github.io/encode-zkML-bootcamp-project](https://aka-0x4c3dd.github.io/encode-zkML-bootcamp-project/)
- **Security Policy:** [SECURITY.md](https://github.com/aka-0x4C3DD/encode-zkML-bootcamp-project/blob/main/SECURITY.md)

## Privacy & Verification Modes

| Mode | Cryptographic Scope | `verified` / `is_mock` |
| :--- | :--- | :--- |
| `fhe` (default) | TenSEAL CKKS encrypted classification head with `FHEClientKeyring` / `FHEPublicEvaluator` separation and `ZKF1` binary framing | `verified: true`, `is_mock: false` |
| `zkp` | EZKL Halo2/KZG proof and verification over the `[1, 256] -> [1, 7]` classification head (`classification_head_only`) | `verified: true`, `is_mock: false` |
| `plaintext` | Direct NumPy forward pass baseline (no encryption or proof) | `verified: false`, `is_mock: false` |
| `mock_zk` | SHA-256 commitment simulation for development/UI testing only | `verified: false`, `is_mock: true` |

## Runtime Notes

- **Split-Client FHE API:** `GET /api/v1/fhe/public-info` and `POST /api/v1/fhe/classify` allow clients to encrypt features locally so raw features and secret keys never leave the caller.
- **Health Endpoint:** `GET /health` returns HTTP `200` (`{"status": "ready"}`) once the `potion-base-8M` ONNX head and configured privacy backend artifacts are prepared.
- **Embedded vs. Direct URL:** If your browser blocks third-party cookies inside the `huggingface.co` Space iframe during CSRF-protected `POST` requests, open the Space directly via its `*.hf.space` URL.
