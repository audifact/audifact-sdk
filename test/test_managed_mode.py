"""Managed mode posts /events/managed. A client key still posts /events."""

import json

import pytest

from audifact import AudifactPermanentError
from audifact.client import AudifactClient


class _Resp:
    def __init__(self, payload):
        self.ok = True
        self.status_code = 200
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


def _capture(client: AudifactClient):
    captured = {}

    def fake_post(url, timeout=None, **kwargs):
        captured["url"] = url
        captured["headers"] = kwargs.get("headers") or {}
        captured["body"] = kwargs.get("data")
        if str(url).endswith("/agents"):
            return _Resp({"id": "agent-1"})
        return _Resp({"event_hash": "ab" * 32, "status": "accepted"})

    client.session.post = fake_post
    return captured


def test_api_key_only_posts_managed_without_a_signature():
    client = AudifactClient(api_key="af_test", base_url="http://managed.test", debug=False)
    assert client.managed is True
    assert client.public_key is None
    captured = _capture(client)
    result = client.log_decision(
        agent_name="radar",
        context_json={"n": 1},
        ts="2026-12-20T10:15:00Z",
        idempotency_key="k1",
    )
    assert result["event_hash"] == "ab" * 32
    assert captured["url"] == "http://managed.test/events/managed"
    assert "X-Signature" not in captured["headers"]
    assert captured["headers"]["Idempotency-Key"] == "k1"
    body = json.loads(captured["body"])
    assert body["agent_name"] == "radar"
    assert "idempotency_key" not in body

    captured = _capture(client)
    client.log_outcome(
        agent_id="agent-1",
        decision_event_hash="cd" * 32,
        outcome_type="trade_exit",
        outcome_value=1,
        ts="2026-12-21T03:40:00Z",
        idempotency_key="k2",
    )
    outcome = json.loads(captured["body"])
    assert captured["url"].endswith("/events/managed")
    assert outcome["agent_id"] == "agent-1"
    assert outcome["decision_event_hash"] == "cd" * 32
    assert "X-Signature" not in captured["headers"]


def test_managed_mode_requires_an_agent_name_or_id():
    client = AudifactClient(api_key="af_test", base_url="http://managed.test", debug=False)
    with pytest.raises(AudifactPermanentError) as caught:
        client.log_decision(context_json={"n": 1}, ts="2026-12-20T10:15:00Z")
    assert caught.value.code == "AGENT_NAME_REQUIRED"


def test_managed_outcome_can_omit_the_agent():
    client = AudifactClient(api_key="af_test", base_url="http://managed.test", debug=False)
    captured = _capture(client)
    client.log_outcome(
        decision_event_hash="cd" * 32,
        outcome_type="trade_exit",
        outcome_value=1,
        ts="2026-12-21T03:40:00Z",
    )
    outcome = json.loads(captured["body"])
    assert captured["url"].endswith("/events/managed")
    assert outcome["event_type"] == "outcome"
    assert "agent_name" not in outcome
    assert "agent_id" not in outcome
    assert "name" not in outcome


def test_client_signed_still_posts_events_with_a_signature():
    keys = AudifactClient.generate_keypair()
    client = AudifactClient(
        keys["private_key"],
        base_url="http://signed.test",
        api_key="af_test",
        debug=False,
    )
    assert client.managed is False
    captured = _capture(client)
    client.log_decision(
        context_json={"n": 1},
        ts="2026-12-20T10:15:00Z",
        idempotency_key="signed-1",
    )
    assert captured["url"] == "http://signed.test/events"
    assert captured["headers"]["X-Signature"]
    body = json.loads(captured["body"])
    assert body["agent_public_key"] == keys["public_key"]
    assert "idempotency_key" not in body


def test_managed_constructor_needs_an_api_key():
    with pytest.raises(ValueError):
        AudifactClient(base_url="http://managed.test", debug=False)


class _Err:
    def __init__(self, status, payload):
        self.ok = False
        self.status_code = status
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (404, "AGENT_NOT_FOUND"),
        (400, "INVALID_FIELD"),
        (400, "AGENT_MISMATCH"),
        (409, "AGENT_NAME_TAKEN"),
    ],
)
def test_managed_http_errors_keep_the_server_code(status, code):
    client = AudifactClient(api_key="af_test", base_url="http://managed.test", debug=False)

    def fake_post(url, timeout=None, **kwargs):
        return _Err(status, {"detail": {"code": code, "message": "server said no"}})

    client.session.post = fake_post
    with pytest.raises(AudifactPermanentError) as caught:
        client.log_decision(
            agent_name="radar",
            context_json={"n": 1},
            ts="2026-12-20T10:15:00Z",
        )
    assert caught.value.code == code
    assert caught.value.status_code == status
    assert caught.value.message == "server said no"
    assert caught.value.retryable is False


def test_register_or_get_agent_surfaces_name_taken():
    keys = AudifactClient.generate_keypair()
    client = AudifactClient(
        private_key_b64=keys["private_key"],
        api_key="af_test",
        base_url="http://managed.test",
        debug=False,
    )
    message = 'An agent named "radar" already exists in this organization.'

    def fake_post(url, timeout=None, **kwargs):
        return _Err(
            409,
            {"detail": {"code": "AGENT_NAME_TAKEN", "message": message}},
        )

    client.session.post = fake_post
    with pytest.raises(AudifactPermanentError) as caught:
        client.register_or_get_agent("radar")
    assert caught.value.code == "AGENT_NAME_TAKEN"
    assert caught.value.status_code == 409
    assert caught.value.message == message
    assert "radar" in caught.value.message
    assert caught.value.retryable is False
