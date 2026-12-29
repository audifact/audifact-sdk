__version__ = "0.5.1"

import base64
import json
import os
import threading
import time
from typing import Any, Dict, Optional

import requests
from nacl.signing import SigningKey
from requests.adapters import HTTPAdapter

# Hosted ingest. Callers override with base_url, then AUDIFACT_BASE_URL.
DEFAULT_BASE_URL = "https://api.audifact.io"
# Proof pages and the explorer. Not the API host.
DEFAULT_SITE_URL = "https://audifact.io"

_warn_lock = threading.Lock()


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


def _stable_json(obj):
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


class AudifactError(Exception):
    def __init__(self, code: str, message: str, status_code: int = None):
        self.code = code
        self.message = message
        self.status_code = status_code
        super().__init__(f"{code}: {message}")


class AudifactClient:
    """
    Minimal, correct SDK for Audifact event ingestion.

    Pass ``api_key`` for normal use: the server scopes organization from the
    key. Do not send ``organization_id`` on events or agent registration.

    Responsibilities:
    - sign payloads
    - submit events
    - retry when appropriate
    - log what it's doing (debug visibility)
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
        private_key_b64: str,
        base_url: str | None = None,
        timeout: float = 10.0,
        debug: bool = True,
        api_key: str | None = None,
        default_organization_id: str | None = None,
    ):
        self.base_url = resolve_base_url(base_url)
        self.timeout = timeout
        self.debug = debug
        self.default_organization_id = default_organization_id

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
        return json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()

    def _sign(self, body: bytes) -> str:
        return base64.b64encode(
            self.signing_key.sign(body).signature
        ).decode()

    def _post(self, path: str, payload: dict, *, _org_retry: bool = True) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"

        body = self._serialize(payload)

        headers = {
            "Content-Type": "application/json",
            "X-Signature": self._sign(body),
        }

        self._log(f"POST {path}")

        resp = self.session.post(
            url,
            data=body,
            headers=headers,
            timeout=self.timeout,
        )
        try:
            data = resp.json()
        except Exception:
            raise AudifactError(
                code="INVALID_RESPONSE",
                message=resp.text,
                status_code=resp.status_code,
            )

        if resp.ok:
            return data

        detail = data.get("detail", {})

        if isinstance(detail, dict):
            code = detail.get("code", "UNKNOWN_ERROR")
            message = detail.get("message", str(detail))
        else:
            code = str(detail)
            message = str(detail)

        self._log(f"ERROR {code}: {message}")

        raise AudifactError(code, message, resp.status_code)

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
            resp = self.session.post(
                f"{self.base_url}/agents",
                json=payload,
                timeout=5,
            )

            if resp.status_code == 200:
                agent_id = resp.json()["id"]
                self._agent_id_cache = agent_id
                return agent_id

        except Exception:
            pass

        resp = self.session.get(f"{self.base_url}/agents", timeout=5)
        resp.raise_for_status()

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
        retry: bool = True,
        max_retries: int = 5,
        backoff_start: float = 0.05,
        backoff_max: float = 1.0,
    ) -> Dict[str, Any]:

        payload = dict(payload)
        payload["agent_public_key"] = self.public_key

        attempt = 0
        backoff = backoff_start

        while True:
            attempt += 1

            try:
                result = self._post("/events", payload)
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

    def log_decision(
        self,
        *,
        organization_id: str | None = None,
        scenario_hash: Optional[str] = None,
        context_json: Optional[dict] = None,
        public_context_json: Optional[dict] = None,
        ts: Optional[str] = None,
        metadata_json: Optional[dict] = None,
        **kwargs,
    ):
        """Log a decision event to the ledger (signed POST /events).

        With ``api_key``, omit ``organization_id`` - the server sets it from the key.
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

        self._ensure_agent_for_submit()
        return self.submit_event(payload)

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
        retry: bool = True,
        **kwargs,
    ):
        """Log an outcome event linked to a prior decision (signed POST /events).

        With ``api_key``, omit ``organization_id`` - the server sets it from the key.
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

        self._ensure_agent_for_submit()
        return self.submit_event(payload, retry=retry)

    def submit_decision(self, **kwargs):
        """Deprecated alias for :meth:`log_decision`. Prefer ``log_decision()``."""
        return self.log_decision(**kwargs)

    def submit_outcome(self, **kwargs):
        """Deprecated alias for :meth:`log_outcome`. Prefer ``log_outcome()``."""
        return self.log_outcome(**kwargs)