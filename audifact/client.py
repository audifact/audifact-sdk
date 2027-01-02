__version__ = "0.9.0"

import base64
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import requests
from nacl.signing import SigningKey
from requests.adapters import HTTPAdapter

from audifact.canonical import canonical_json
from audifact.local_bodies import SignedBodyStore, default_signed_body_path
from audifact.signed_body import (
    SignedBodyDownload,
    body_digest,
    signature_digest,
)

# Hosted ingest. Callers override with base_url, then AUDIFACT_BASE_URL.
DEFAULT_BASE_URL = "https://api.audifact.io"
# Proof pages and the explorer. Not the API host.
DEFAULT_SITE_URL = "https://audifact.io"

_warn_lock = threading.Lock()
_logger = logging.getLogger("audifact.client")


_PUBLIC_LABEL_KEYS = (
    "public_decision_type",
    "public_decision_value",
    "public_decision_label",
    "public_outcome_type",
    "public_outcome_value",
    "public_outcome_label",
)
_PUBLIC_CONTEXT_KEYS = (
    "public_context_json",
    "public_output_json",
)


def resolve_public_flags(
    client: Any,
    include_public_labels: bool | None,
    include_public_context: bool | None,
) -> tuple[bool, bool]:
    """Effective public flags for a tracer.

    None inherits the client setting. A client without the attributes is off.
    An explicit False stays off even when the client opted in.
    """
    if include_public_labels is None:
        include_public_labels = bool(getattr(client, "include_public_labels", False))
    if include_public_context is None:
        include_public_context = bool(getattr(client, "include_public_context", False))
    return bool(include_public_labels), bool(include_public_context)


def public_event_fields(
    *,
    include_public_labels: bool,
    include_public_context: bool,
    **fields: Any,
) -> dict[str, Any]:
    """Keep only the public_* fields the flags allow. Omit the rest."""
    kept: dict[str, Any] = {}
    if include_public_labels:
        for key in _PUBLIC_LABEL_KEYS:
            if key in fields and fields[key] is not None:
                kept[key] = fields[key]
    if include_public_context:
        for key in _PUBLIC_CONTEXT_KEYS:
            if key in fields and fields[key] is not None:
                kept[key] = fields[key]
    return kept


def tracer_public_fields(tracer: Any, **fields: Any) -> dict[str, Any]:
    """Public fields for one tracer event. Both flags default off."""
    return public_event_fields(
        include_public_labels=bool(getattr(tracer, "include_public_labels", False)),
        include_public_context=bool(getattr(tracer, "include_public_context", False)),
        **fields,
    )


def private_error_text(exc: BaseException, include_context: bool, limit: int = 300) -> str:
    """Exception type only, unless include_context stores the message."""
    if include_context:
        return str(exc)[:limit]
    return type(exc).__name__


def open_tracer_client(client_cls, owner: Any, **kwargs: Any):
    """Build a tracer client and copy the owner's public-field flags onto it.

    ``client_cls`` is the tracer module's ``AudifactClient`` name so tests can
    replace that name.
    """
    kwargs.setdefault(
        "include_public_labels",
        bool(getattr(owner, "include_public_labels", False)),
    )
    kwargs.setdefault(
        "include_public_context",
        bool(getattr(owner, "include_public_context", False)),
    )
    return client_cls(**kwargs)


def resolve_base_url(base_url: str | None = None) -> str:
    """base_url argument, then AUDIFACT_BASE_URL, then DEFAULT_BASE_URL."""
    explicit = (base_url or "").strip()
    if explicit:
        return explicit.rstrip("/")
    env = (os.getenv("AUDIFACT_BASE_URL") or "").strip()
    if env:
        return env.rstrip("/")
    return DEFAULT_BASE_URL


def tracer_base_url(tracer: object) -> str:
    client = getattr(tracer, "client", None)
    url = getattr(client, "base_url", None)
    if url:
        return str(url).rstrip("/")
    kwargs = getattr(tracer, "_client_kwargs", None) or {}
    explicit = kwargs.get("base_url") if isinstance(kwargs, dict) else None
    return resolve_base_url(explicit if isinstance(explicit, str) else None)


def warn_once(owner: object, key: str, message: str) -> None:
    """Print message once per owner and key. The seen-set is guarded by a lock."""
    with _warn_lock:
        seen = getattr(owner, "_audifact_warned", None)
        if not isinstance(seen, set):
            seen = set()
            try:
                setattr(owner, "_audifact_warned", seen)
            except Exception:
                print(message, flush=True)
                return
        if key in seen:
            return
        seen.add(key)
        print(message, flush=True)


def log_tracer(owner: object, prefix: str, msg: str, *, debug: bool) -> None:
    """Debug log only. Send failures call warn_send_failure explicitly."""
    if debug:
        print(f"{prefix} {msg}", flush=True)


def warn_send_failure(owner: object, prefix: str, error: BaseException | str) -> None:
    """One warning per tracer instance, including where the event was sent."""
    warn_once(
        owner,
        "send",
        f"{prefix} WARNING: send failed (base_url={tracer_base_url(owner)}): {error}",
    )


def warn_missing_client(owner: object, prefix: str, error: BaseException) -> None:
    warn_once(
        owner,
        "missing-client",
        f"{prefix} WARNING: tracing skipped, no Audifact client: {error}",
    )


def acquire_client(tracer: object, prefix: str):
    """Return the tracer client, or None after one warning. Never raises."""
    try:
        return tracer._get_client()
    except Exception as exc:
        warn_missing_client(tracer, prefix, exc)
        return None


def _stable_json(obj) -> str:
    return canonical_json(obj).decode("utf-8")


def _hash_version(value) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _returned_or_computed(returned, computed: str | None) -> str | None:
    if isinstance(returned, str) and returned.strip():
        return returned.strip().lower()
    return computed


class AudifactError(Exception):
    """Base error for the SDK. ``retryable`` is False unless a subclass says otherwise."""

    retryable = False

    def __init__(self, code: str, message: str, status_code: int = None, retry_after: float | None = None):
        self.code = code
        self.message = message
        self.status_code = status_code
        self.retry_after = retry_after
        super().__init__(f"{code}: {message}")


class AudifactRetryableError(AudifactError):
    """The caller may retry. The SDK does not retry this class.

    Raised for a timeout (``TIMEOUT``), a connection failure
    (``CONNECTION_ERROR``), any other transport failure before a response
    (``REQUEST_FAILED``), HTTP 5xx, and HTTP 429.

    HTTP 429 sets ``retry_after`` in seconds from the ``Retry-After`` header
    when that header is a number. Otherwise it uses ``detail.retry_after``
    from the JSON body. An HTTP-date header is left unset when the body has
    no number.

    A bounded retry of ``DECISION_NOT_COMMITTED_YET`` is separate. That code
    is HTTP 400, so it is :class:`AudifactPermanentError`. Pass ``retry=True``
    to retry that one code. The default is off.
    """

    retryable = True


class AudifactPermanentError(AudifactError):
    """Do not retry.

    Raised for HTTP 4xx other than 429, including bad input and auth
    (401 and 403). A body that is not JSON is permanent on 4xx and
    retryable on 5xx or when the status is missing.
    """

    retryable = False


def _retry_after_seconds(resp, detail) -> float | None:
    header = resp.headers.get("Retry-After") if resp is not None else None
    if isinstance(header, str) and header.strip():
        try:
            return float(header.strip())
        except ValueError:
            pass
    if isinstance(detail, dict):
        raw = detail.get("retry_after")
        if isinstance(raw, bool) or raw is None:
            return None
        if isinstance(raw, (int, float)):
            return float(raw)
        if isinstance(raw, str):
            try:
                return float(raw.strip())
            except ValueError:
                return None
    return None


def _error_for_response(resp) -> AudifactError:
    """Map an HTTP error to a retryable or permanent error. Does not retry."""
    status = getattr(resp, "status_code", None)
    try:
        data = resp.json()
    except Exception:
        message = resp.text or "response was not JSON"
        if status == 429 or (isinstance(status, int) and status >= 500) or status is None:
            return AudifactRetryableError(
                "INVALID_RESPONSE",
                message,
                status,
                retry_after=_retry_after_seconds(resp, {}) if status == 429 else None,
            )
        return AudifactPermanentError("INVALID_RESPONSE", message, status)

    detail = data.get("detail", {}) if isinstance(data, dict) else data
    extra = detail if isinstance(detail, dict) else {}
    if isinstance(detail, dict):
        code = str(detail.get("code") or "UNKNOWN_ERROR")
        message = str(detail.get("message") or detail)
    else:
        code = str(detail) if detail else "UNKNOWN_ERROR"
        message = str(detail) if detail else (resp.text or "request failed")

    if status == 429 or (isinstance(status, int) and status >= 500):
        return AudifactRetryableError(
            code,
            message,
            status,
            retry_after=_retry_after_seconds(resp, extra) if status == 429 else None,
        )
    return AudifactPermanentError(code, message, status)


class AudifactClient:
    """
    Minimal, correct SDK for Audifact event ingestion.

    Managed mode: pass ``api_key`` and no ``private_key_b64``. ``log_decision``
    names the agent with ``agent_name`` or ``agent_id``. ``log_outcome`` can
    omit the agent and then uses the decision's agent. The server signs with
    that agent's key over HTTPS.

    Client signed mode: pass ``private_key_b64``. This client signs and posts
    ``/events``. That path is unchanged.

    Pass ``api_key`` for normal use: the server scopes organization from the
    key. Do not send ``organization_id`` on events or agent registration.

    Responsibilities:
    - submit events
    - sign payloads when this client holds the key
    - surface retryable and permanent errors without a hidden retry loop
    - log what it's doing (debug visibility)

    Public proof fields are off unless you opt in. ``include_public_labels``
    publishes decision and outcome labels, values, and types.
    ``include_public_context`` publishes ``public_context_json`` and
    ``public_output_json``. Tracers inherit these defaults. Nothing is public
    unless you turn a flag on. Passing public fields yourself to
    ``log_decision`` or ``log_outcome`` is unchanged.
    """

    RETRYABLE_CODES = {
        "DECISION_NOT_COMMITTED_YET",
    }

    DEFAULT_AGENT_NAME = "default-agent"
    API_KEY_CONTEXT_PATHS = (
        "/auth/api-key/context",
        "/auth/api-keys/context",
    )

    def __init__(
        self,
        private_key_b64: str | None = None,
        base_url: str | None = None,
        timeout: float = 10.0,
        debug: bool = True,
        api_key: str | None = None,
        default_organization_id: str | None = None,
        keep_signed_bodies: bool = False,
        signed_body_path: str | Path | None = None,
        include_public_labels: bool = False,
        include_public_context: bool = False,
    ):
        self.base_url = resolve_base_url(base_url)
        self.timeout = timeout
        self.debug = debug
        self.default_organization_id = default_organization_id
        self.keep_signed_bodies = bool(keep_signed_bodies)
        self.signed_body_path = signed_body_path
        self.include_public_labels = bool(include_public_labels)
        self.include_public_context = bool(include_public_context)
        self._signed_body_store: SignedBodyStore | None = None
        self.managed = private_key_b64 is None

        if private_key_b64 is None:
            if not api_key:
                raise ValueError(
                    "Pass api_key for managed mode, or private_key_b64 to sign on this machine."
                )
            self.signing_key = None
            self.public_key = None
        else:
            self.signing_key = SigningKey(base64.b64decode(private_key_b64))
            self.public_key = base64.b64encode(
                self.signing_key.verify_key.encode()
            ).decode()

        self._agent_id_cache = None
        self._org_cache: Dict[str, str] | None = None

        self.session = requests.Session()
        self.session.headers.update({
            "Connection": "close"
        })

        if api_key:
            self.session.headers["X-API-Key"] = api_key
            # Org is derived server-side from the API key. No client-side
            # organization_id is required for /events or /agents.

        if False:
            self.session = requests.Session()

            adapter = HTTPAdapter(
                pool_connections=24,
                pool_maxsize=24,
            )

            self.session.mount(
                "http://",
                adapter,
            )

        print(
            f"[SDK] base_url={self.base_url}",
            flush=True,
        )

    def _log(self, msg: str):
        if self.debug:
            print(f"[SDK] {msg}", flush=True)

    @staticmethod
    def generate_keypair():
        signing_key = SigningKey.generate()
        verify_key = signing_key.verify_key

        return {
            "private_key": base64.b64encode(signing_key.encode()).decode(),
            "public_key": base64.b64encode(verify_key.encode()).decode(),
        }

    def _serialize(self, payload: dict) -> bytes:
        return canonical_json(payload)

    def _sign(self, body: bytes) -> str:
        if self.signing_key is None:
            raise AudifactPermanentError(
                "CLIENT_KEY_REQUIRED",
                "This client has no signing key. Use log_decision or log_outcome.",
            )
        return base64.b64encode(
            self.signing_key.sign(body).signature
        ).decode()

    def _request(self, method: str, url: str, **kwargs):
        """One HTTP call. Transport failures become retryable errors. No retry."""
        try:
            if method == "GET":
                return self.session.get(url, timeout=self.timeout, **kwargs)
            if method == "POST":
                return self.session.post(url, timeout=self.timeout, **kwargs)
            return self.session.request(method, url, timeout=self.timeout, **kwargs)
        except requests.Timeout as exc:
            raise AudifactRetryableError(
                "TIMEOUT",
                "The request timed out.",
            ) from exc
        except requests.ConnectionError as exc:
            raise AudifactRetryableError(
                "CONNECTION_ERROR",
                "The connection failed.",
            ) from exc
        except requests.RequestException as exc:
            raise AudifactRetryableError(
                "REQUEST_FAILED",
                "The request failed before a response.",
            ) from exc

    def _post(
        self,
        path: str,
        payload: dict,
        *,
        _org_retry: bool = True,
        idempotency_key: str | None = None,
    ) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"

        body = self._serialize(payload)
        signature = self._sign(body)

        headers = {
            "Content-Type": "application/json",
            "X-Signature": signature,
        }
        if idempotency_key is not None:
            # Header only. The key is not part of the signed body or the event hash.
            headers["Idempotency-Key"] = idempotency_key

        self._log(f"POST {path}")

        resp = self._request("POST", url, data=body, headers=headers)
        if resp.ok:
            try:
                data = resp.json()
            except Exception:
                raise AudifactRetryableError(
                    "INVALID_RESPONSE",
                    resp.text or "response was not JSON",
                    resp.status_code,
                )
            self._keep_local_copy(body, signature, data)
            return data

        err = _error_for_response(resp)
        self._log(f"ERROR {err.code}: {err.message}")
        raise err

    def _post_unsigned(
        self,
        path: str,
        payload: dict,
        *,
        idempotency_key: str | None = None,
    ) -> Dict[str, Any]:
        """POST JSON with no client signature. The server signs in managed mode."""
        url = f"{self.base_url}{path}"
        body = self._serialize(payload)
        headers = {"Content-Type": "application/json"}
        if idempotency_key is not None:
            headers["Idempotency-Key"] = idempotency_key

        self._log(f"POST {path}")
        resp = self._request("POST", url, data=body, headers=headers)
        if resp.ok:
            try:
                data = resp.json()
            except Exception:
                raise AudifactRetryableError(
                    "INVALID_RESPONSE",
                    resp.text or "response was not JSON",
                    resp.status_code,
                )
            return data

        err = _error_for_response(resp)
        self._log(f"ERROR {err.code}: {err.message}")
        raise err

    def get_signed_body(self, event_hash: str) -> SignedBodyDownload:
        """GET /events/{event_hash}/signed-body. Returns the body and four headers."""
        url = f"{self.base_url}/events/{event_hash}/signed-body"
        self._log(f"GET /events/{event_hash}/signed-body")
        resp = self._request("GET", url)
        if not resp.ok:
            self._raise_http(resp)
        return SignedBodyDownload(
            body=resp.content,
            signature=resp.headers.get("X-Signature") or "",
            signed_body_hash=resp.headers.get("X-Signed-Body-Hash") or "",
            signature_hash=resp.headers.get("X-Signature-Hash") or "",
            agent_public_key=resp.headers.get("X-Agent-Public-Key") or "",
        )

    def _raise_http(self, resp) -> None:
        raise _error_for_response(resp)

    def _body_store(self) -> SignedBodyStore:
        if self._signed_body_store is None:
            path = self.signed_body_path
            if path is None:
                path = default_signed_body_path()
            self._signed_body_store = SignedBodyStore(path)
        return self._signed_body_store

    def _keep_local_copy(self, body: bytes, signature: str, data: dict) -> None:
        """Best effort. A local failure is logged and never fails the send."""
        if not self.keep_signed_bodies:
            return
        try:
            event_hash = data.get("event_hash") if isinstance(data, dict) else None
            if not isinstance(event_hash, str) or not event_hash.strip():
                _logger.warning("local signed body was not saved: response has no event_hash")
                return
            signed_body_hash = _returned_or_computed(
                data.get("signed_body_hash") if isinstance(data, dict) else None,
                body_digest(body).hex(),
            )
            computed_sig = signature_digest(signature)
            signature_hash = _returned_or_computed(
                data.get("signature_hash") if isinstance(data, dict) else None,
                computed_sig.hex() if computed_sig is not None else None,
            )
            if signature_hash is None:
                _logger.warning("local signed body was not saved: signature hash is not available")
                return
            self._body_store().remember(
                event_hash=event_hash.strip(),
                body=body,
                signature=signature,
                signed_body_hash=signed_body_hash,
                signature_hash=signature_hash,
                agent_public_key=self.public_key,
                hash_version=_hash_version(
                    data.get("hash_version") if isinstance(data, dict) else None
                ),
            )
        except Exception as exc:
            _logger.warning("local signed body was not saved: %s", exc)

    def _has_api_key(self) -> bool:
        return bool(self.session.headers.get("X-API-Key"))

    def _resolve_organization_id(self, organization_id: str | None) -> str | None:
        """Return org id for rare no-API-key (dev) paths.

        With an API key, organization is server-derived - clients should omit it.
        """
        if self._has_api_key():
            return None
        resolved = organization_id or self.default_organization_id
        if not resolved:
            raise AudifactError(
                "ORGANIZATION_ID_REQUIRED",
                "Provide api_key (recommended - org is taken from the key). "
                "Without a key (dev only), pass organization_id or default_organization_id.",
            )
        return resolved

    def _cache_org(self, org_id: str, *, name: str | None = None) -> Dict[str, str]:

        org = {
            "id": org_id,
            "organization_id": org_id,
        }
        if name:
            org["name"] = name
        self._org_cache = org
        if not self.default_organization_id:
            self.default_organization_id = org_id
        return org

    def _org_resolution_hint(self) -> str:
        return (
            "With api_key, organization is always taken from the key server-side "
            "(create one key per org for multi-org). "
            "Without a key (dev only), pass organization_id or default_organization_id."
        )

    def _parse_api_error(self, resp: requests.Response) -> tuple[str, str]:

        code = "ORG_RESOLUTION_FAILED"
        message = resp.text or f"HTTP {resp.status_code}"

        try:
            data = resp.json()
            detail = data.get("detail", data)
            if isinstance(detail, dict):
                code = detail.get("code", code)
                message = detail.get("message", str(detail))
            else:
                message = str(detail)
        except Exception:
            if resp.status_code == 404 and message.strip().lower() == "not found":
                message = (
                    "API key context endpoint not found on server "
                    "(upgrade Audifact or explicitly pass organization_id)"
                )

        return code, message

    def _apply_api_key_context(self, data: dict, *, status_code: int) -> Dict[str, str]:

        org_id = data.get("id") or data.get("organization_id")
        if not org_id:
            raise AudifactError(
                "ORG_RESOLUTION_FAILED",
                f"API key context missing organization id. {self._org_resolution_hint()}",
                status_code,
            )

        org = self._cache_org(str(org_id), name=data.get("name"))
        self.default_organization_id = str(org_id)
        self._log(f"Resolved organization {org_id} from API key")
        return org

    def _resolve_org_from_api_key(self) -> Dict[str, str]:

        if not self.session.headers.get("X-API-Key"):
            raise AudifactError(
                "API_KEY_REQUIRED",
                f"No API key configured. {self._org_resolution_hint()}",
            )

        last_error: AudifactError | None = None

        for path in self.API_KEY_CONTEXT_PATHS:
            url = f"{self.base_url}{path}"

            try:
                resp = self.session.get(url, timeout=self.timeout)
            except requests.RequestException as exc:
                last_error = AudifactError(
                    "ORG_RESOLUTION_FAILED",
                    f"Could not reach {url}: {exc}. {self._org_resolution_hint()}",
                )
                continue

            if resp.status_code == 200:
                return self._apply_api_key_context(resp.json(), status_code=resp.status_code)

            code, message = self._parse_api_error(resp)

            if resp.status_code == 404 and code == "ORG_RESOLUTION_FAILED":
                last_error = AudifactError(
                    code,
                    f"{message} (tried {url})",
                    resp.status_code,
                )
                continue

            raise AudifactError(
                code,
                f"{message} {self._org_resolution_hint()}",
                resp.status_code,
            )

        if last_error:
            raise AudifactError(
                last_error.code,
                f"{last_error.message} {self._org_resolution_hint()}",
                last_error.status_code,
            )

        raise AudifactError(
            "ORG_RESOLUTION_FAILED",
            f"Could not resolve organization from API key. {self._org_resolution_hint()}",
        )

    def get_or_create_org(self) -> Dict[str, str]:

        if self._org_cache:
            return self._org_cache

        if self.session.headers.get("X-API-Key"):
            return self._resolve_org_from_api_key()

        resp = self.session.get(
            f"{self.base_url}/org/by-public-key/{self.public_key}",
            timeout=self.timeout,
        )

        if resp.status_code == 200:
            data = resp.json()
            org_id = data.get("organization_id") or data.get("id")
            if org_id:
                return self._cache_org(str(org_id), name=data.get("name"))

        payload = {
            "name": "SDK Org",
            "owner_public_key": self.public_key,
        }

        resp = self.session.post(
            f"{self.base_url}/org/",
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        org_id = data.get("organization_id") or data.get("id")
        return self._cache_org(str(org_id))

    def register_or_get_agent(
        self,
        name: str,
        organization_id: str | None = None,
    ):
        if self._agent_id_cache:
            return self._agent_id_cache

        payload = {
            "name": name,
            "public_key": self.public_key,
        }
        # Only send org without API key (dev/test). With a key, server sets org.
        org_id = self._resolve_organization_id(organization_id)
        if org_id:
            payload["organization_id"] = org_id

        try:
            resp = self._request(
                "POST",
                f"{self.base_url}/agents",
                json=payload,
            )

            if resp.status_code == 200:
                agent_id = resp.json()["id"]
                self._agent_id_cache = agent_id
                return agent_id
            if resp.status_code == 409:
                err = _error_for_response(resp)
                if err.code == "AGENT_NAME_TAKEN":
                    raise err

        except AudifactPermanentError:
            raise
        except AudifactError:
            pass

        resp = self._request("GET", f"{self.base_url}/agents")
        if not resp.ok:
            self._raise_http(resp)

        agents = resp.json().get("agents", [])

        for a in agents:
            if a["public_key"] == self.public_key:
                self._agent_id_cache = a["id"]
                return a["id"]

        raise RuntimeError("Agent create + lookup failed")

    def ensure_agent(
        self,
        name: str = DEFAULT_AGENT_NAME,
        organization_id: str | None = None,
    ) -> str:

        if self._agent_id_cache:
            return self._agent_id_cache

        return self.register_or_get_agent(
            name,
            organization_id=organization_id,
        )

    def _ensure_agent_for_submit(self, agent_name: str = DEFAULT_AGENT_NAME) -> None:

        if self._agent_id_cache:
            return

        # With API key, /agents derives org from the key. Without a key (dev),
        # resolve org first so body can include organization_id.
        if not self._has_api_key() and not self.default_organization_id:
            self.get_or_create_org()

        self._log(
            f"No agent registered; auto-registering '{agent_name}' "
            "(call ensure_agent() to choose a name)"
        )
        self.ensure_agent(agent_name)

    def submit_event(
        self,
        payload: dict,
        *,
        retry: bool = False,
        max_retries: int = 5,
        backoff_start: float = 0.05,
        backoff_max: float = 1.0,
        idempotency_key: str | None = None,
    ) -> Dict[str, Any]:
        """POST /events once, unless ``retry`` is true.

        ``retry`` defaults to false so this call cannot outlive the caller's
        own loop. When true, only ``DECISION_NOT_COMMITTED_YET`` is retried,
        at most ``max_retries`` attempts, with the existing backoff. Timeouts,
        connection failures, HTTP 5xx, and HTTP 429 are not retried here.
        ``idempotency_key`` is sent as the Idempotency-Key header, not in the body.
        Managed mode uses ``log_decision`` and ``log_outcome`` instead.
        """

        if self.managed:
            raise AudifactPermanentError(
                "CLIENT_KEY_REQUIRED",
                "submit_event signs on this machine. "
                "Use log_decision or log_outcome in managed mode.",
            )

        payload = dict(payload)
        payload["agent_public_key"] = self.public_key
        if "idempotency_key" in payload:
            payload.pop("idempotency_key")

        attempt = 0
        backoff = backoff_start

        while True:
            attempt += 1

            try:
                result = self._post("/events", payload, idempotency_key=idempotency_key)
                return result

            except AudifactError as e:

                if (
                    retry
                    and e.code in self.RETRYABLE_CODES
                    and attempt < max_retries
                ):
                    print(
                        f"[RETRY] attempt={attempt} code={e.code} "
                        f"sleep={backoff:.3f}s",
                        flush=True,
                    )

                    time.sleep(backoff)
                    backoff = min(backoff * 2, backoff_max)
                    continue

                raise

    def _require_managed_agent(self, payload: dict) -> None:
        if payload.get("event_type") == "outcome":
            return
        agent_id = payload.get("agent_id")
        name = payload.get("agent_name") or payload.get("name")
        if agent_id or (isinstance(name, str) and name.strip()):
            return
        raise AudifactPermanentError(
            "AGENT_NAME_REQUIRED",
            "Managed mode needs agent_name or agent_id.",
        )

    def _submit_managed(
        self,
        payload: dict,
        *,
        retry: bool = False,
        max_retries: int = 5,
        backoff_start: float = 0.05,
        backoff_max: float = 1.0,
        idempotency_key: str | None = None,
    ) -> Dict[str, Any]:
        payload = dict(payload)
        payload.pop("idempotency_key", None)
        if self._has_api_key():
            payload.pop("organization_id", None)
        self._require_managed_agent(payload)

        attempt = 0
        backoff = backoff_start
        while True:
            attempt += 1
            try:
                return self._post_unsigned(
                    "/events/managed",
                    payload,
                    idempotency_key=idempotency_key,
                )
            except AudifactError as e:
                if (
                    retry
                    and e.code in self.RETRYABLE_CODES
                    and attempt < max_retries
                ):
                    print(
                        f"[RETRY] attempt={attempt} code={e.code} "
                        f"sleep={backoff:.3f}s",
                        flush=True,
                    )
                    time.sleep(backoff)
                    backoff = min(backoff * 2, backoff_max)
                    continue
                raise

    def log_decision(
        self,
        *,
        organization_id: str | None = None,
        scenario_hash: Optional[str] = None,
        context_json: Optional[dict] = None,
        public_context_json: Optional[dict] = None,
        ts: Optional[str] = None,
        metadata_json: Optional[dict] = None,
        idempotency_key: str | None = None,
        retry: bool = False,
        **kwargs,
    ):
        """Log a decision event.

        Managed mode posts ``/events/managed`` and names the agent with
        ``agent_name`` or ``agent_id``. Client signed mode posts ``/events``.
        With ``api_key``, omit ``organization_id``. The server sets it from the key.
        ``idempotency_key`` is the Idempotency-Key header. A resend of the same
        body returns the stored receipt. ``retry`` defaults to false.
        """
        payload = {
            "event_type": "decision",
            "scenario_hash": scenario_hash,
            "context_json": context_json,
            "ts": ts,
            "metadata_json": metadata_json,
        }
        org_id = self._resolve_organization_id(organization_id)
        if org_id:
            payload["organization_id"] = org_id
        if public_context_json is not None:
            payload["public_context_json"] = public_context_json
        payload.update(kwargs)
        # Never let kwargs re-introduce org when using an API key.
        if self._has_api_key():
            payload.pop("organization_id", None)

        if self.managed:
            return self._submit_managed(
                payload,
                retry=retry,
                idempotency_key=idempotency_key,
            )

        self._ensure_agent_for_submit()
        return self.submit_event(
            payload,
            retry=retry,
            idempotency_key=idempotency_key,
        )

    def log_outcome(
        self,
        *,
        organization_id: str | None = None,
        decision_event_hash: str,
        outcome_type: str,
        outcome_value: float,
        ts: Optional[str] = None,
        metadata_json: Optional[dict] = None,
        output_json: Optional[dict] = None,
        public_output_json: Optional[dict] = None,
        idempotency_key: str | None = None,
        retry: bool = False,
        **kwargs,
    ):
        """Log an outcome event that cites a decision.

        Managed mode posts ``/events/managed``. Omit the agent and the outcome
        uses the decision's agent. Pass ``agent_name`` or ``agent_id`` only when
        it is that same agent. A different agent is rejected by the server.
        Client signed mode posts ``/events``.
        ``decision_event_hash`` is required. ``output_json`` is stored with the
        outcome (for example usd_pnl, fees, and exit_reason).
        With ``api_key``, omit ``organization_id``. The server sets it from the key.
        ``idempotency_key`` is the Idempotency-Key header. ``retry`` defaults to false.
        """
        payload = {
            "event_type": "outcome",
            "decision_event_hash": decision_event_hash,
            "outcome_type": outcome_type,
            "outcome_value": outcome_value,
        }

        org_id = self._resolve_organization_id(organization_id)
        if org_id:
            payload["organization_id"] = org_id

        if ts is not None:
            payload["ts"] = ts

        if metadata_json is not None:
            payload["metadata_json"] = metadata_json

        if output_json is not None:
            payload["output_json"] = output_json

        if public_output_json is not None:
            payload["public_output_json"] = public_output_json

        payload.update(kwargs)
        if self._has_api_key():
            payload.pop("organization_id", None)

        if self.managed:
            return self._submit_managed(
                payload,
                retry=retry,
                idempotency_key=idempotency_key,
            )

        self._ensure_agent_for_submit()
        return self.submit_event(
            payload,
            retry=retry,
            idempotency_key=idempotency_key,
        )

    def submit_decision(self, **kwargs):
        """Deprecated alias for :meth:`log_decision`. Prefer ``log_decision()``."""
        return self.log_decision(**kwargs)

    def submit_outcome(self, **kwargs):
        """Deprecated alias for :meth:`log_outcome`. Prefer ``log_outcome()``."""
        return self.log_outcome(**kwargs)