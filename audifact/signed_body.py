"""Check a signed body without raising on a bad match."""

from __future__ import annotations

import base64
import binascii
import hashlib
from dataclasses import dataclass

from nacl.exceptions import BadSignatureError
from nacl.signing import VerifyKey


@dataclass(frozen=True)
class BodyCheck:
    """One check. ok is false when the bytes do not match."""

    name: str
    ok: bool
    reason: str


@dataclass(frozen=True)
class SignedBodyVerification:
    """Every check that ran. A bad match is a failed check, not an exception."""

    ok: bool
    checks: tuple[BodyCheck, ...]
    reason: str

    def check(self, name: str) -> BodyCheck:
        for item in self.checks:
            if item.name == name:
                return item
        raise KeyError(name)


@dataclass(frozen=True)
class SignedBodyDownload:
    """Body bytes plus the four signed-body response headers."""

    body: bytes
    signature: str
    signed_body_hash: str
    signature_hash: str
    agent_public_key: str


def body_digest(body: bytes) -> bytes:
    """SHA-256 of the exact body bytes."""
    return hashlib.sha256(body).digest()


def signature_digest(signature_b64: str) -> bytes | None:
    """SHA-256 of the decoded 64-byte signature.

    Returns None when the text is not standard base64, or the decoded
    value is not 64 bytes. That is the same digest the server stores.
    """
    if not isinstance(signature_b64, str):
        return None
    try:
        raw = base64.b64decode(signature_b64, validate=True)
    except (binascii.Error, ValueError):
        return None
    if len(raw) != 64:
        return None
    return hashlib.sha256(raw).digest()


def _as_digest(value, name: str) -> bytes:
    if isinstance(value, memoryview):
        value = value.tobytes()
    if isinstance(value, bytearray):
        value = bytes(value)
    if isinstance(value, bytes):
        if len(value) != 32:
            raise ValueError(f"{name} must be 32 bytes")
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        try:
            raw = bytes.fromhex(text)
        except ValueError:
            raw = b""
        if len(raw) != 32:
            raise ValueError(f"{name} must be 32 bytes")
        return raw
    raise ValueError(f"{name} must be 32 bytes")


def _public_key(public_key: str) -> VerifyKey:
    if not isinstance(public_key, str) or not public_key.strip():
        raise ValueError("public key must be text")
    try:
        raw = base64.b64decode(public_key, validate=True)
        if len(raw) != 32:
            raise ValueError("length")
        return VerifyKey(raw)
    except Exception:
        raise ValueError("public key is not usable") from None


def verify_signed_body(
    body,
    signature_b64,
    public_key,
    signed_body_hash=None,
    signature_hash=None,
) -> SignedBodyVerification:
    """Check the signature over the body, and the hashes when they are given.

    SHA-256 of the body is compared with signed_body_hash.
    SHA-256 of the decoded 64-byte signature is compared with signature_hash.
    A mismatch returns a failed check. This raises only when the input
    cannot be checked: the body is not bytes, the signature is not text,
    the public key is not usable, or a provided hash is not 32 bytes.
    """
    if isinstance(body, bytearray):
        body = bytes(body)
    if not isinstance(body, bytes):
        raise ValueError("body must be bytes")
    if not isinstance(signature_b64, str):
        raise ValueError("signature must be text")

    expected_body = None
    expected_sig = None
    if signed_body_hash is not None:
        expected_body = _as_digest(signed_body_hash, "signed_body_hash")
    if signature_hash is not None:
        expected_sig = _as_digest(signature_hash, "signature_hash")

    verify_key = _public_key(public_key)
    checks: list[BodyCheck] = []

    try:
        raw_sig = base64.b64decode(signature_b64)
        verify_key.verify(body, raw_sig)
    except (binascii.Error, ValueError):
        checks.append(BodyCheck(
            "signature",
            False,
            "signature is not valid base64",
        ))
    except BadSignatureError:
        checks.append(BodyCheck(
            "signature",
            False,
            "signature does not match the body",
        ))
    else:
        checks.append(BodyCheck(
            "signature",
            True,
            "signature matches the body",
        ))

    if expected_body is not None:
        actual = body_digest(body)
        if actual == expected_body:
            checks.append(BodyCheck(
                "signed_body_hash",
                True,
                "SHA-256 of the body matches",
            ))
        else:
            checks.append(BodyCheck(
                "signed_body_hash",
                False,
                "SHA-256 of the body does not match",
            ))

    if expected_sig is not None:
        actual_sig = signature_digest(signature_b64)
        if actual_sig is None:
            checks.append(BodyCheck(
                "signature_hash",
                False,
                "signature is not 64 decoded bytes",
            ))
        elif actual_sig == expected_sig:
            checks.append(BodyCheck(
                "signature_hash",
                True,
                "SHA-256 of the decoded signature matches",
            ))
        else:
            checks.append(BodyCheck(
                "signature_hash",
                False,
                "SHA-256 of the decoded signature does not match",
            ))

    failed = [item.reason for item in checks if not item.ok]
    if failed:
        reason = "; ".join(failed)
    else:
        reason = "ok"
    return SignedBodyVerification(
        ok=not failed,
        checks=tuple(checks),
        reason=reason,
    )
