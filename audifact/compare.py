"""Compare a local signed-body copy with the server copy.

Nothing is uploaded. Each local row is fetched and reported on its own.
One failed fetch does not stop the rest.
"""

from __future__ import annotations

from dataclasses import dataclass

from audifact.local_bodies import SignedBodyRow, UnreadableSignedBody


_MISSING = frozenset({"EVENT_NOT_FOUND", "SIGNED_BODY_NOT_STORED"})


@dataclass(frozen=True)
class SignedBodyCompare:
    """One local row. status is match, mismatch, missing, unreadable, or unanswered."""

    status: str
    event_hash: str | None
    field: str | None
    fields: tuple[str, ...]
    reason: str


def compare_signed_bodies(store, client) -> list[SignedBodyCompare]:
    """Report every local row against the server copy of that event."""
    try:
        rows = store.rows()
    except Exception as exc:
        return [SignedBodyCompare(
            status="unanswered",
            event_hash=None,
            field=None,
            fields=(),
            reason=f"the local store did not answer: {exc}",
        )]

    results: list[SignedBodyCompare] = []
    for row in rows:
        if isinstance(row, UnreadableSignedBody):
            results.append(SignedBodyCompare(
                status="unreadable",
                event_hash=row.name if row.name and not row.name.startswith("row") else None,
                field=None,
                fields=(),
                reason=f"the local row {row.name} could not be read",
            ))
            continue
        results.append(_compare_row(row, client))
    return results


def _compare_row(row: SignedBodyRow, client) -> SignedBodyCompare:
    try:
        remote = client.get_signed_body(row.event_hash)
    except Exception as exc:
        code = getattr(exc, "code", None)
        status_code = getattr(exc, "status_code", None)
        if code in _MISSING or status_code == 404:
            return SignedBodyCompare(
                status="missing",
                event_hash=row.event_hash,
                field=None,
                fields=(),
                reason="missing on server",
            )
        return SignedBodyCompare(
            status="unanswered",
            event_hash=row.event_hash,
            field=None,
            fields=(),
            reason=f"the server did not answer: {exc}",
        )

    mismatched: list[str] = []
    if _body(remote) != row.body:
        mismatched.append("body")
    if _text(remote, "signature") != row.signature:
        mismatched.append("signature")
    if _hex(remote, "signed_body_hash") != row.signed_body_hash.strip().lower():
        mismatched.append("signed_body_hash")
    if _hex(remote, "signature_hash") != row.signature_hash.strip().lower():
        mismatched.append("signature_hash")
    if row.agent_public_key and _text(remote, "agent_public_key") != row.agent_public_key:
        mismatched.append("agent_public_key")

    if not mismatched:
        return SignedBodyCompare(
            status="match",
            event_hash=row.event_hash,
            field=None,
            fields=(),
            reason="match",
        )
    return SignedBodyCompare(
        status="mismatch",
        event_hash=row.event_hash,
        field=mismatched[0],
        fields=tuple(mismatched),
        reason="mismatch: " + ", ".join(mismatched),
    )


def _body(remote) -> bytes:
    value = getattr(remote, "body", None)
    if isinstance(value, bytearray):
        return bytes(value)
    if isinstance(value, bytes):
        return value
    return b""


def _text(remote, name: str) -> str:
    value = getattr(remote, name, None)
    if isinstance(value, str):
        return value
    return ""


def _hex(remote, name: str) -> str:
    return _text(remote, name).strip().lower()
