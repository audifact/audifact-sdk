"""Signed-body helpers. No network."""

import base64
import hashlib
import logging
import os
import sqlite3
from pathlib import Path

import pytest
from nacl.signing import SigningKey

from audifact import canonical_json, compare_signed_bodies, verify_signed_body
from audifact.client import AudifactClient
from audifact.compare import SignedBodyCompare
from audifact.local_bodies import (
    LocalFileError,
    SignedBodyRow,
    SignedBodyStore,
    UnreadableSignedBody,
    default_signed_body_path,
)
from audifact.signed_body import SignedBodyDownload, signature_digest


LABEL = "Approuvé - café"


def _keys():
    signing = SigningKey.generate()
    private = base64.b64encode(signing.encode()).decode()
    public = base64.b64encode(signing.verify_key.encode()).decode()
    return signing, private, public


def _sign(signing: SigningKey, body: bytes) -> str:
    return base64.b64encode(signing.sign(body).signature).decode()


class _Response:
    def __init__(self, payload, status_code=200, content=b"", headers=None):
        self._payload = payload
        self.ok = 200 <= status_code < 300
        self.status_code = status_code
        self.content = content
        self.text = content.decode("utf-8", errors="replace")
        self.headers = headers or {}

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def _client(tmp_path, **kwargs):
    _signing, private, _public = _keys()
    return AudifactClient(
        private,
        base_url="http://127.0.0.1:9",
        debug=False,
        api_key="af_test",
        **kwargs,
    )


def test_canonical_json_sorts_keys_and_keeps_non_ascii():
    body = canonical_json({"b": 1, "label": LABEL})
    assert body == ('{"b":1,"label":"Approuvé - café"}').encode("utf-8")
    assert b"\\u00e9" not in body


def test_client_serializer_is_canonical_json():
    client = _client(None)
    payload = {"label": LABEL, "a": 1}
    assert client._serialize(payload) == canonical_json(payload)


def test_non_ascii_body_digest_matches_sha256_of_those_bytes():
    body = canonical_json({"label": LABEL})
    digest = hashlib.sha256(body).hexdigest()
    assert digest == hashlib.sha256('{"label":"Approuvé - café"}'.encode("utf-8")).hexdigest()
    assert signature_digest(_sign(SigningKey.generate(), body)) is not None


def test_verify_signed_body_accepts_a_real_signature_and_hashes():
    signing, _private, public = _keys()
    body = canonical_json({"label": LABEL})
    signature = _sign(signing, body)
    result = verify_signed_body(
        body,
        signature,
        public,
        signed_body_hash=hashlib.sha256(body).hexdigest(),
        signature_hash=signature_digest(signature).hex(),
    )
    assert result.ok is True
    assert result.check("signature").ok is True
    assert result.check("signed_body_hash").reason == "SHA-256 of the body matches"
    assert "decoded signature" in result.check("signature_hash").reason


def test_verify_signed_body_reports_a_bad_match_without_raising():
    signing, _private, public = _keys()
    body = canonical_json({"label": LABEL})
    signature = _sign(signing, body)
    result = verify_signed_body(
        body + b" ",
        signature,
        public,
        signed_body_hash=hashlib.sha256(body).digest(),
        signature_hash=b"\x11" * 32,
    )
    assert result.ok is False
    assert result.check("signature").ok is False
    assert result.check("signed_body_hash").ok is False
    assert result.check("signature_hash").ok is False


def test_verify_signed_body_skips_hashes_that_were_not_given():
    signing, _private, public = _keys()
    body = b"{}"
    result = verify_signed_body(body, _sign(signing, body), public)
    assert [item.name for item in result.checks] == ["signature"]
    assert result.ok is True


def test_verify_signed_body_raises_only_for_unusable_input():
    signing, _private, public = _keys()
    body = b"{}"
    signature = _sign(signing, body)
    with pytest.raises(ValueError, match="body must be bytes"):
        verify_signed_body("nope", signature, public)
    with pytest.raises(ValueError, match="signature must be text"):
        verify_signed_body(body, b"sig", public)
    with pytest.raises(ValueError, match="public key is not usable"):
        verify_signed_body(body, signature, "not-a-key")
    with pytest.raises(ValueError, match="signed_body_hash must be 32 bytes"):
        verify_signed_body(body, signature, public, signed_body_hash="abcd")
    bad = verify_signed_body(body, "not base64!!!", public, signature_hash=b"\x22" * 32)
    assert bad.check("signature").ok is False
    assert bad.check("signature_hash").reason == "signature is not 64 decoded bytes"


def test_get_signed_body_returns_bytes_and_four_headers(monkeypatch):
    client = _client(None)
    body = canonical_json({"label": LABEL})
    headers = {
        "X-Signature": "c2ln",
        "X-Signed-Body-Hash": hashlib.sha256(body).hexdigest(),
        "X-Signature-Hash": "ab" * 32,
        "X-Agent-Public-Key": client.public_key,
    }
    seen = {}

    def fake_get(url, timeout):
        seen["url"] = url
        seen["timeout"] = timeout
        return _Response({}, content=body, headers=headers)

    monkeypatch.setattr(client.session, "get", fake_get)
    downloaded = client.get_signed_body("ab" * 32)
    assert seen["url"].endswith("/events/" + ("ab" * 32) + "/signed-body")
    assert downloaded.body == body
    assert downloaded.signature == "c2ln"
    assert downloaded.signed_body_hash == headers["X-Signed-Body-Hash"]
    assert downloaded.signature_hash == headers["X-Signature-Hash"]
    assert downloaded.agent_public_key == client.public_key
    assert hashlib.sha256(downloaded.body).hexdigest() == downloaded.signed_body_hash


def test_keep_signed_bodies_is_off_by_default(tmp_path, monkeypatch):
    client = _client(tmp_path)
    assert client.keep_signed_bodies is False
    created = {}

    def refuse(path):
        created["called"] = True
        raise AssertionError("store should stay closed")

    monkeypatch.setattr("audifact.client.SignedBodyStore", refuse)
    monkeypatch.setattr(
        client.session,
        "post",
        lambda *args, **kwargs: _Response({"status": "accepted", "event_hash": "cd" * 32}),
    )
    result = client.submit_event({"event_type": "decision", "decision_label": LABEL})
    assert result["event_hash"] == "cd" * 32
    assert created == {}


def test_local_copy_stores_exact_body_and_server_hashes(tmp_path, monkeypatch):
    path = tmp_path / "state" / "signed-bodies.sqlite"
    client = _client(tmp_path, keep_signed_bodies=True, signed_body_path=path)
    sent = {}

    def fake_post(url, data, headers, timeout):
        sent["body"] = data
        sent["signature"] = headers["X-Signature"]
        return _Response({
            "status": "accepted",
            "event_hash": "ef" * 32,
            "signed_body_hash": "11" * 32,
            "signature_hash": "22" * 32,
            "hash_version": 2,
        })

    monkeypatch.setattr(client.session, "post", fake_post)
    client.submit_event({"event_type": "decision", "decision_label": LABEL})
    assert "Approuvé - café".encode("utf-8") in sent["body"]
    assert b"\\u00e9" not in sent["body"]
    rows = SignedBodyStore(path).rows()
    assert len(rows) == 1
    row = rows[0]
    assert row.body == sent["body"]
    assert row.signature == sent["signature"]
    assert row.event_hash == "ef" * 32
    assert row.signed_body_hash == "11" * 32
    assert row.signature_hash == "22" * 32
    assert row.hash_version == 2
    assert row.agent_public_key == client.public_key
    assert hashlib.sha256(row.body).hexdigest() != row.signed_body_hash


def test_local_copy_computes_hashes_when_the_server_omits_them(tmp_path, monkeypatch):
    path = tmp_path / "signed-bodies.sqlite"
    client = _client(tmp_path, keep_signed_bodies=True, signed_body_path=path)
    sent = {}

    def fake_post(url, data, headers, timeout):
        sent["body"] = data
        sent["signature"] = headers["X-Signature"]
        return _Response({"status": "accepted", "event_hash": "ab" * 32})

    monkeypatch.setattr(client.session, "post", fake_post)
    client.submit_event({"event_type": "decision", "decision_label": LABEL})
    row = SignedBodyStore(path).rows()[0]
    assert row.signed_body_hash == hashlib.sha256(sent["body"]).hexdigest()
    assert row.signature_hash == signature_digest(sent["signature"]).hex()
    assert row.hash_version is None


def test_local_write_failure_is_logged_and_does_not_fail_the_send(tmp_path, monkeypatch, caplog):
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("x")
    client = _client(
        tmp_path,
        keep_signed_bodies=True,
        signed_body_path=blocker / "signed-bodies.sqlite",
    )
    monkeypatch.setattr(
        client.session,
        "post",
        lambda *args, **kwargs: _Response({"status": "accepted", "event_hash": "ab" * 32}),
    )
    with caplog.at_level(logging.WARNING, logger="audifact.client"):
        result = client.submit_event({"event_type": "decision"})
    assert result["event_hash"] == "ab" * 32
    assert "local signed body was not saved" in caplog.text


def test_store_modes_retry_and_unreadable_row(tmp_path):
    path = tmp_path / "private" / "signed-bodies.sqlite"
    store = SignedBodyStore(path)
    store.remember(
        event_hash="aa" * 32,
        body=canonical_json({"label": LABEL}),
        signature="c2ln",
        signed_body_hash="bb" * 32,
        signature_hash="cc" * 32,
        agent_public_key="pub",
    )
    assert (path.parent.stat().st_mode & 0o777) == 0o700
    assert (path.stat().st_mode & 0o777) == 0o600
    assert default_signed_body_path() == (
        Path.home() / ".local" / "state" / "audifact-sdk" / "signed-bodies.sqlite"
    )
    runtime = Path.home() / ".local" / "state" / "audifact-runtime"
    assert default_signed_body_path().parent.parent == runtime.parent

    attempts = {"n": 0}

    def flaky(conn):
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise sqlite3.OperationalError("locked")
        return "ok"

    assert store._run(flaky) == "ok"
    assert attempts["n"] == 2

    def locked(conn):
        raise sqlite3.OperationalError("locked")

    with pytest.raises(LocalFileError):
        store._run(locked)

    store.close()
    conn = sqlite3.connect(path)
    conn.execute(
        "INSERT INTO signed_bodies (event_hash, body, signature, signed_body_hash, signature_hash, agent_public_key) VALUES (?, ?, ?, ?, ?, ?)",
        ("bad-row", "not-bytes", "", "hh", "ii", None),
    )
    conn.commit()
    conn.close()
    rows = SignedBodyStore(path).rows()
    assert any(isinstance(row, UnreadableSignedBody) and row.name == "bad-row" for row in rows)
    good = [row for row in rows if getattr(row, "event_hash", None) == "aa" * 32]
    assert good and good[0].body.startswith(b"{")


def test_compare_reports_match_mismatch_missing_and_unreadable(tmp_path):
    path = tmp_path / "signed-bodies.sqlite"
    store = SignedBodyStore(path)
    body = canonical_json({"label": LABEL})
    store.remember(
        event_hash="11" * 32,
        body=body,
        signature="sig-a",
        signed_body_hash="aa" * 32,
        signature_hash="bb" * 32,
        agent_public_key="pub",
    )
    store.remember(
        event_hash="22" * 32,
        body=body,
        signature="sig-b",
        signed_body_hash="aa" * 32,
        signature_hash="bb" * 32,
        agent_public_key="pub",
    )
    store.remember(
        event_hash="33" * 32,
        body=body,
        signature="sig-c",
        signed_body_hash="aa" * 32,
        signature_hash="bb" * 32,
        agent_public_key="pub",
    )
    store.close()
    conn = sqlite3.connect(path)
    conn.execute(
        "INSERT INTO signed_bodies (event_hash, body, signature, signed_body_hash, signature_hash) VALUES (?, ?, ?, ?, ?)",
        ("44" * 32, "text", "", "aa", "bb"),
    )
    conn.commit()
    conn.close()

    downloads = {
        "11" * 32: SignedBodyDownload(body, "sig-a", "AA" * 32, "BB" * 32, "pub"),
        "22" * 32: SignedBodyDownload(body, "sig-b", "cc" * 32, "bb" * 32, "pub"),
    }

    class FakeClient:
        def __init__(self):
            self.seen = []

        def get_signed_body(self, event_hash):
            self.seen.append(event_hash)
            if event_hash == "33" * 32:
                raise RuntimeError("offline")
            if event_hash not in downloads:
                error = type("Missing", (Exception,), {})("gone")
                error.code = "EVENT_NOT_FOUND"
                error.status_code = 404
                raise error
            return downloads[event_hash]

    client = FakeClient()
    results = compare_signed_bodies(SignedBodyStore(path), client)
    by_hash = {item.event_hash: item for item in results}
    assert by_hash["11" * 32].status == "match"
    assert by_hash["22" * 32].status == "mismatch"
    assert by_hash["22" * 32].field == "signed_body_hash"
    assert "33" * 32 in client.seen
    assert by_hash["33" * 32].status == "unanswered"
    unreadable = [item for item in results if item.status == "unreadable"]
    assert unreadable and "could not be read" in unreadable[0].reason
    assert all(isinstance(item, SignedBodyCompare) for item in results)


def test_old_local_row_without_hash_version_still_loads_and_compares(tmp_path):
    path = tmp_path / "old.sqlite"
    body = b'{"label":"old"}'
    event_hash = "66" * 32
    conn = sqlite3.connect(path)
    conn.execute(
        """
        CREATE TABLE signed_bodies (
            event_hash TEXT PRIMARY KEY,
            body BLOB NOT NULL,
            signature TEXT NOT NULL,
            signed_body_hash TEXT NOT NULL,
            signature_hash TEXT NOT NULL,
            agent_public_key TEXT
        )
        """
    )
    conn.execute(
        """
        INSERT INTO signed_bodies (
            event_hash, body, signature, signed_body_hash,
            signature_hash, agent_public_key
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (event_hash, body, "sig-old", "aa" * 32, "bb" * 32, "pub"),
    )
    conn.commit()
    conn.close()

    store = SignedBodyStore(path)
    loaded = store.rows()
    assert len(loaded) == 1
    assert isinstance(loaded[0], SignedBodyRow)
    assert loaded[0].hash_version is None
    assert loaded[0].body == body

    class Server:
        def get_signed_body(self, requested):
            assert requested == event_hash
            return SignedBodyDownload(body, "sig-old", "aa" * 32, "bb" * 32, "pub")

    compared = compare_signed_bodies(store, Server())
    assert compared[0].status == "match"
    assert compared[0].event_hash == event_hash

    store.remember(
        event_hash="77" * 32,
        body=b"{}",
        signature="sig-new",
        signed_body_hash="cc" * 32,
        signature_hash="dd" * 32,
        agent_public_key="pub",
        hash_version=2,
    )
    by_hash = {row.event_hash: row for row in store.rows() if isinstance(row, SignedBodyRow)}
    assert by_hash[event_hash].hash_version is None
    assert by_hash["77" * 32].hash_version == 2


def test_compare_reports_missing_on_server(tmp_path):
    path = tmp_path / "signed-bodies.sqlite"
    store = SignedBodyStore(path)
    store.remember(
        event_hash="55" * 32,
        body=b"{}",
        signature="sig",
        signed_body_hash="aa" * 32,
        signature_hash="bb" * 32,
        agent_public_key="pub",
    )

    class Missing:
        def get_signed_body(self, event_hash):
            from audifact.client import AudifactError
            raise AudifactError("SIGNED_BODY_NOT_STORED", "v1 events have no stored body", 404)

    result = compare_signed_bodies(store, Missing())
    assert result[0].status == "missing"
    assert result[0].reason == "missing on server"
