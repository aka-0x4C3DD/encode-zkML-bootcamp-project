"""Safe length-prefixed binary framing for serialized ciphertexts (no pickle)."""

from __future__ import annotations

import struct
from collections.abc import Sequence

from zkml_emotion.domain.exceptions import PrivacyBackendError

_MAGIC = b"ZKF1"
_VERSION = 1
_HEADER_STRUCT = struct.Struct("<4sBI")
_LEN_STRUCT = struct.Struct("<I")

MAX_FRAME_COUNT = 512
MAX_SINGLE_FRAME_BYTES = 96 * 1024 * 1024
MAX_TOTAL_PAYLOAD_BYTES = 160 * 1024 * 1024


def pack_frames(frames: Sequence[bytes]) -> bytes:
    """Serialize a sequence of binary blobs into ZKF1 length-prefixed framing."""
    if len(frames) > MAX_FRAME_COUNT:
        raise PrivacyBackendError(f"Frame count {len(frames)} exceeds maximum {MAX_FRAME_COUNT}.")
    chunks = [_HEADER_STRUCT.pack(_MAGIC, _VERSION, len(frames))]
    total_size = 0
    for frame in frames:
        if not isinstance(frame, (bytes, bytearray)):
            raise PrivacyBackendError("Each framed element must be bytes.")
        blob = bytes(frame)
        if len(blob) > MAX_SINGLE_FRAME_BYTES:
            raise PrivacyBackendError("Single frame exceeds maximum allowed byte size.")
        total_size += len(blob)
        if total_size > MAX_TOTAL_PAYLOAD_BYTES:
            raise PrivacyBackendError("Combined framed payload exceeds maximum allowed size.")
        chunks.append(_LEN_STRUCT.pack(len(blob)))
        chunks.append(blob)
    return b"".join(chunks)


def _read_single_frame(payload: bytes, offset: int) -> tuple[bytes, int]:
    """Decode one ZKF1 length-prefixed frame from payload at offset."""
    if offset + _LEN_STRUCT.size > len(payload):
        raise PrivacyBackendError("Truncated frame length prefix in ciphertext payload.")
    (frame_len,) = _LEN_STRUCT.unpack_from(payload, offset)
    offset += _LEN_STRUCT.size
    if frame_len > MAX_SINGLE_FRAME_BYTES:
        raise PrivacyBackendError("Ciphertext frame length exceeds safety cap.")
    if offset + frame_len > len(payload):
        raise PrivacyBackendError("Truncated frame body in ciphertext payload.")
    return payload[offset : offset + frame_len], offset + frame_len


def unpack_frames(payload: bytes) -> list[bytes]:
    """Decode and validate a ZKF1 binary frame payload safely."""
    if len(payload) < _HEADER_STRUCT.size:
        raise PrivacyBackendError("Ciphertext frame payload is truncated.")
    if len(payload) > MAX_TOTAL_PAYLOAD_BYTES + (_HEADER_STRUCT.size * MAX_FRAME_COUNT):
        raise PrivacyBackendError("Ciphertext payload exceeds maximum allowed byte size.")

    magic, version, count = _HEADER_STRUCT.unpack_from(payload, 0)
    if magic != _MAGIC or version != _VERSION:
        raise PrivacyBackendError("Unsupported or malformed ciphertext framing header.")
    if count > MAX_FRAME_COUNT:
        raise PrivacyBackendError(f"Frame count {count} exceeds maximum {MAX_FRAME_COUNT}.")

    offset = _HEADER_STRUCT.size
    frames: list[bytes] = []
    for _ in range(count):
        frame, offset = _read_single_frame(payload, offset)
        frames.append(frame)

    if offset != len(payload):
        raise PrivacyBackendError("Trailing unexpected bytes after ciphertext frames.")
    return frames
