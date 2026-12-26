"""TenSEAL CKKS FHE backend with strict public/secret context separation."""

from __future__ import annotations

import json
import stat
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import tenseal as ts

from zkml_emotion.domain.exceptions import PrivacyBackendError
from zkml_emotion.domain.models import (
    BackendReadiness,
    ClassificationHeadSpec,
    ClassifierProfile,
    HeadArchitecture,
    PrivacyExecutionResult,
    PrivacyMode,
)
from zkml_emotion.io_safe import (
    resolve_contained_path,
    write_bytes_artifact,
    write_json_artifact,
)
from zkml_emotion.ml.head import compute_file_sha256, compute_head_fingerprint
from zkml_emotion.privacy.framing import pack_frames, unpack_frames

_MANIFEST_NAME = "fhe.prepared.json"
_PUBLIC_CTX_NAME = "public_context.ts"
_KEYRING_FILE_NAME = "client_keyring_context.ts"
_OWNER_RW_MODE = stat.S_IRUSR | stat.S_IWUSR


class FHEClientKeyring:
    """Client-side CKKS keyring holding the secret key for encryption and decryption."""

    def __init__(self, secret_context: ts.Context, architecture: HeadArchitecture) -> None:
        """Initialize keyring from a private TenSEAL CKKS context."""
        if not secret_context.is_private():
            raise PrivacyBackendError("FHEClientKeyring requires a private CKKS context.")
        self._secret_context = secret_context
        self._architecture = architecture

    @classmethod
    def generate(cls, architecture: HeadArchitecture) -> FHEClientKeyring:
        """Generate a fresh 8192-degree CKKS keyring sized for linear or poly MLP."""
        poly_degree = 8192
        if architecture == "poly_mlp_2layer":
            mod_chain = [45, 30, 30, 30, 30, 45]
        else:
            mod_chain = [45, 30, 30, 45]

        ctx = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=poly_degree,
            coeff_mod_bit_sizes=mod_chain,
        )
        ctx.global_scale = 2**30
        ctx.generate_galois_keys()
        return cls(ctx, architecture=architecture)

    @classmethod
    def from_secret_bytes(
        cls,
        secret_bytes: bytes,
        architecture: HeadArchitecture,
    ) -> FHEClientKeyring:
        """Restore keyring from serialized private context bytes."""
        try:
            ctx = ts.context_from(secret_bytes)
        except Exception as exc:
            raise PrivacyBackendError("Failed to deserialize client FHE secret context.") from exc
        return cls(ctx, architecture=architecture)

    def public_context_bytes(self) -> bytes:
        """Export evaluation-only CKKS context with the secret key stripped."""
        return bytes(self._secret_context.serialize(save_secret_key=False))

    def secret_context_bytes(self) -> bytes:
        """Export full private CKKS context bytes (for client persistence only)."""
        return bytes(self._secret_context.serialize(save_secret_key=True))

    def encrypt_features(self, features: np.ndarray) -> bytes:
        """Encrypt (N, D) float32 feature vectors into ZKF1-framed CKKS ciphertexts."""
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise PrivacyBackendError(f"Expected non-empty 2D feature array, got {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise PrivacyBackendError("Feature array contains non-finite values.")

        frames = [
            bytes(ts.ckks_vector(self._secret_context, row.astype(np.float64).tolist()).serialize())
            for row in arr
        ]
        return pack_frames(frames)

    def decrypt_predictions(self, framed_logits: bytes, output_dim: int) -> np.ndarray:
        """Decrypt ZKF1-framed encrypted logit ciphertexts on the client side."""
        frames = unpack_frames(framed_logits)
        if not frames:
            raise PrivacyBackendError("No encrypted prediction frames to decrypt.")
        rows: list[list[float]] = []
        for frame in frames:
            try:
                ct = ts.ckks_vector_from(self._secret_context, frame)
                plain = ct.decrypt()
            except Exception as exc:
                raise PrivacyBackendError("Failed to decrypt FHE prediction vector.") from exc
            rows.append([float(v) for v in plain[:output_dim]])
        return np.asarray(rows, dtype=np.float32)


def _load_public_eval_context(public_context_bytes: bytes) -> Any:
    """Deserialize a public TenSEAL CKKS context and reject any secret-key material."""
    try:
        eval_ctx = ts.context_from(public_context_bytes)
    except Exception as exc:
        raise PrivacyBackendError("Malformed public FHE evaluation context.") from exc
    if eval_ctx.is_private():
        raise PrivacyBackendError(
            "Refusing private CKKS context with secret key in server evaluator."
        )
    return eval_ctx


def _extract_poly_head_lists(
    head_spec: ClassificationHeadSpec,
) -> tuple[list[list[float]], list[float], tuple[float, float, float]]:
    """Extract second-layer weights and polynomial coefficients when using poly_mlp_2layer."""
    if head_spec.architecture != "poly_mlp_2layer":
        return [], [], (0.0, 0.0, 0.0)
    if head_spec.w2 is None or head_spec.b2 is None:
        raise PrivacyBackendError("Polynomial MLP head is missing second-layer weights.")
    w2_t = head_spec.w2.astype(np.float64).T.tolist()
    b2_list = head_spec.b2.astype(np.float64).tolist()
    return w2_t, b2_list, head_spec.poly_coeffs


class FHEPublicEvaluator:
    """Server-side homomorphic evaluator that never holds secret keys or calls decrypt."""

    def evaluate_encrypted(
        self,
        public_context_bytes: bytes,
        encrypted_features_payload: bytes,
        head_spec: ClassificationHeadSpec,
    ) -> bytes:
        """Evaluate classification head homomorphically using a public CKKS context only."""
        eval_ctx = _load_public_eval_context(public_context_bytes)
        frames = unpack_frames(encrypted_features_payload)
        if not frames:
            raise PrivacyBackendError("Encrypted feature payload contains zero vectors.")

        w1_t = head_spec.w1.astype(np.float64).T.tolist()
        b1_list = head_spec.b1.astype(np.float64).tolist()
        w2_t, b2_list, (c2, c1, c0) = _extract_poly_head_lists(head_spec)

        out_frames: list[bytes] = []
        for blob in frames:
            try:
                enc_vec = ts.ckks_vector_from(eval_ctx, blob)
                z1 = enc_vec.mm(w1_t) + b1_list
                if head_spec.architecture == "linear":
                    out_ct = z1
                else:
                    h1 = z1.polyval([float(c0), float(c1), float(c2)])
                    out_ct = h1.mm(w2_t) + b2_list
                out_frames.append(bytes(out_ct.serialize()))
            except Exception as exc:
                raise PrivacyBackendError("Homomorphic head evaluation failed.") from exc

        return pack_frames(out_frames)


class TenSEALFHEBackend:
    """PrivacyBackend running TenSEAL CKKS with strict key separation and ZKF1 framing."""

    mode: PrivacyMode = "fhe"

    def __init__(self, classifier_profile: ClassifierProfile = "potion_8m") -> None:
        """Initialize FHE backend and thread-safe verified context byte cache."""
        self._classifier_profile = classifier_profile
        self._evaluator = FHEPublicEvaluator()
        self._cache_lock = threading.Lock()
        self._cached_key: tuple[Path, str, str] | None = None
        self._cached_bytes: tuple[bytes, bytes] | None = None

    def prepare(
        self,
        head_spec: ClassificationHeadSpec,
        artifact_dir: Path,
    ) -> BackendReadiness:
        """Generate separated client/public CKKS contexts and write pinned manifest."""
        artifact_dir = Path(artifact_dir).resolve()
        artifact_dir.mkdir(parents=True, exist_ok=True)

        keyring = FHEClientKeyring.generate(head_spec.architecture)
        pub_bytes = keyring.public_context_bytes()
        sec_bytes = keyring.secret_context_bytes()

        pub_path = write_bytes_artifact(artifact_dir, _PUBLIC_CTX_NAME, pub_bytes)
        sec_path = write_bytes_artifact(
            artifact_dir,
            _KEYRING_FILE_NAME,
            sec_bytes,
            mode=_OWNER_RW_MODE,
        )

        pub_sha = compute_file_sha256(pub_path)
        sec_sha = compute_file_sha256(sec_path)
        head_fp = compute_head_fingerprint(head_spec)
        manifest = {
            "backend": self.mode,
            "classifier_profile": self._classifier_profile,
            "architecture": head_spec.architecture,
            "input_dim": head_spec.input_dim,
            "output_dim": head_spec.output_dim,
            "head_manifest_sha256": head_spec.manifest_sha256,
            "head_fingerprint": head_fp,
            "public_context_sha256": pub_sha,
            "secret_context_sha256": sec_sha,
        }
        write_json_artifact(artifact_dir, _MANIFEST_NAME, manifest)
        with self._cache_lock:
            self._cached_key = (artifact_dir, pub_sha, sec_sha)
            self._cached_bytes = (pub_bytes, sec_bytes)

        return BackendReadiness(
            backend=self.mode,
            classifier_profile=self._classifier_profile,
            prepared=True,
            artifact_dir=str(artifact_dir),
            artifacts_digest=pub_sha,
            details={"architecture": head_spec.architecture, "input_dim": head_spec.input_dim},
        )

    def is_prepared(
        self,
        head_spec: ClassificationHeadSpec,
        artifact_dir: Path,
    ) -> bool:
        """Return True iff public/secret context files exist and match pinned SHA-256."""
        artifact_dir = Path(artifact_dir).resolve()
        manifest_path = resolve_contained_path(artifact_dir, _MANIFEST_NAME, create_base=False)
        pub_path = resolve_contained_path(artifact_dir, _PUBLIC_CTX_NAME, create_base=False)
        sec_path = resolve_contained_path(artifact_dir, _KEYRING_FILE_NAME, create_base=False)
        if not manifest_path.is_file() or not pub_path.is_file() or not sec_path.is_file():
            return False
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False

        expected_pairs = (
            ("classifier_profile", self._classifier_profile),
            ("architecture", head_spec.architecture),
            ("input_dim", head_spec.input_dim),
            ("output_dim", head_spec.output_dim),
            ("head_manifest_sha256", head_spec.manifest_sha256),
            ("head_fingerprint", compute_head_fingerprint(head_spec)),
            ("public_context_sha256", compute_file_sha256(pub_path)),
            ("secret_context_sha256", compute_file_sha256(sec_path)),
        )
        return all(data.get(key) == expected_val for key, expected_val in expected_pairs)

    def _load_context_bytes(
        self,
        artifact_dir: Path,
        pub_path: Path,
        sec_path: Path,
    ) -> tuple[bytes, bytes, str]:
        """Load verified public/secret CKKS context bytes using an in-memory digest cache."""
        pub_sha = compute_file_sha256(pub_path)
        cache_key = (artifact_dir, pub_sha, compute_file_sha256(sec_path))
        with self._cache_lock:
            if self._cached_key == cache_key and self._cached_bytes is not None:
                pub_bytes, sec_bytes = self._cached_bytes
                return pub_bytes, sec_bytes, pub_sha
            pub_bytes = pub_path.read_bytes()
            sec_bytes = sec_path.read_bytes()
            self._cached_key = cache_key
            self._cached_bytes = (pub_bytes, sec_bytes)
        return pub_bytes, sec_bytes, pub_sha

    def execute(
        self,
        features: np.ndarray,
        head_spec: ClassificationHeadSpec,
        artifact_dir: Path,
        job_dir: Path,
    ) -> PrivacyExecutionResult:
        """Encrypt client features, evaluate on public context, and decrypt output logits."""
        start = time.perf_counter()
        artifact_dir = Path(artifact_dir).resolve()
        if not self.is_prepared(head_spec, artifact_dir):
            raise PrivacyBackendError(
                "TenSEAL FHE artifacts are missing, stale, or failed SHA-256 verification. "
                "Run `zkml-emotion prepare-backend` first."
            )

        pub_path = resolve_contained_path(artifact_dir, _PUBLIC_CTX_NAME, create_base=False)
        sec_path = resolve_contained_path(artifact_dir, _KEYRING_FILE_NAME, create_base=False)
        pub_bytes, sec_bytes, pub_sha = self._load_context_bytes(artifact_dir, pub_path, sec_path)
        keyring = FHEClientKeyring.from_secret_bytes(sec_bytes, head_spec.architecture)

        job_dir = Path(job_dir).resolve()
        job_dir.mkdir(parents=True, exist_ok=True)
        enc_features_payload = keyring.encrypt_features(features)
        write_bytes_artifact(job_dir, "encrypted_features.zkf", enc_features_payload)

        enc_logits_payload = self._evaluator.evaluate_encrypted(
            public_context_bytes=pub_bytes,
            encrypted_features_payload=enc_features_payload,
            head_spec=head_spec,
        )
        write_bytes_artifact(job_dir, "encrypted_logits.zkf", enc_logits_payload)

        logits = keyring.decrypt_predictions(enc_logits_payload, head_spec.output_dim)
        return PrivacyExecutionResult(
            logits=logits,
            mode=self.mode,
            verified=True,
            is_mock=False,
            privacy_boundary="single_node_verifiable_fhe",
            execution_ms=round((time.perf_counter() - start) * 1000.0, 2),
            artifacts_digest=pub_sha,
            metadata={
                "sample_count": int(features.shape[0]),
                "architecture": head_spec.architecture,
                "evaluator_context_is_private": False,
                "framing_format": "ZKF1",
            },
        )
