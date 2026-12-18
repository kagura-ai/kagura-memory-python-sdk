"""Shared construction/auth/lifecycle/error spine for Kagura REST clients.

FilesClient, ResourceClient, SecretClient, and WorkspaceClient carried
four near-verbatim copies of the same scaffolding, and the copies had
already drifted (403 credential scrubbing and the OAuth-aware 401 hint
existed in some clients but not others — found by the #228 review).
:class:`KaguraRestClient` owns the spine once; each client keeps only
its wire-contract differences via the ``_error_401``/``_error_403``/
``_error_429`` builder hooks (#229).

Invariants the base enforces for every client:

- credentials are required up front (``api_key`` or a ``KaguraOAuth``
  handler) with an actionable ValueError naming the class's factory;
- HTTPS-only base URLs (loopback exempt) via ``validate_https_url``;
- the API key is baked into the ``Authorization`` header exactly once
  and never stored as an instance attribute (python.md);
- one ``httpx.AsyncClient`` per client instance, closed by
  ``close()`` / ``async with``.
"""

from __future__ import annotations

from typing import Any, Literal, Self, TypeVar

import httpx
from pydantic import BaseModel

from ._auth import _AuthSource, _OAuthAuth, _resolve_auth, _StaticAuth
from ._http import (
    SDK_VERSION,
    ErrorBody,
    _retry_after_seconds,
    annotate_server_error,
    base_url_from_mcp,
    gate_error,
    insufficient_scope_error,
    parse_response,
    response_shape_error,
    sanitize_server_detail,
    service_unavailable_error,
    store_turns_notice_error,
    validate_https_url,
    version_conflict_error,
)
from .auth.credentials import KaguraOAuth
from .exceptions import (
    KaguraAuthError,
    KaguraConnectionError,
    KaguraError,
    KaguraFileBlockedError,
    KaguraFileScanPendingError,
    KaguraNotFoundError,
    KaguraQuotaError,
    _exc_message,
)

HttpMethod = Literal["GET", "POST", "PUT", "PATCH", "DELETE"]

_M = TypeVar("_M", bound=BaseModel)


class KaguraRestClient:
    """Base class for the Kagura REST API clients.

    Subclasses add their domain methods on top of :meth:`_request` and
    override the ``_error_*`` builder hooks where their contract differs.
    The default hooks implement the majority behavior:

    - a plan or quota refusal, at any status →
      :class:`KaguraFeatureNotAvailableError` / :class:`KaguraQuotaError`
      (see :meth:`_gate_error`; runs before the status hooks, so it
      applies to every subclass); a ``QUOTA-001`` with no gate, no known
      ``quota_type`` and no ``Retry-After`` (e.g. the 1 MB memory-size
      guard) → a plain :class:`KaguraError`
    - the Free capacity lock (``403 CAPACITY-001``, ``details.gate ==
      "capacity"``, memory-cloud v0.99.0+) →
      :class:`KaguraCapacityLockedError`, typed by the same rule
    - 401 → :class:`KaguraAuthError` with an OAuth-aware recovery hint
    - 403 ``insufficient_scope`` (an OAuth token without the scope the
      method needs, v0.79.0+) → :class:`KaguraAuthError` naming the scope,
      before any client's 403 hook
    - 403 → the generic ``HTTP 403: <detail>`` mapping
    - 404 → :class:`KaguraNotFoundError` (server detail or "Not found")
    - any other 429 → :class:`KaguraQuotaError` with a tolerant ``Retry-After``
    - 503 (``DB-002``, the database unavailable) →
      :class:`KaguraServiceUnavailableError` with ``retry_after`` from
      ``Retry-After`` and ``reason`` from ``details.reason``
    - a refused ``expected_version`` (memory ``PATCH``'s ``409 RES-002``
      with ``details.reason == "version_conflict"``, v0.113.0+, #2043) →
      :class:`KaguraVersionConflictError` (#302), after the gate rule
    - the ``store_turns`` notice refusal (``409 RES-002`` with
      ``details.reason == "store_turns_notice_required"``, memory-cloud
      v0.193.0+) → :class:`KaguraStoreTurnsNoticeError` with ``notice`` and
      ``notice_version`` (#361)
    - a file the malware scan holds (``409 SCAN-001``, memory-cloud
      v0.160.0+) → :class:`KaguraFileScanPendingError` with ``retry_after``
      from ``Retry-After``, and one it blocked (``409 SCAN-002``) →
      :class:`KaguraFileBlockedError` (#337), after the version-conflict rule
    - other statuses → :class:`KaguraConnectionError`, e.g. the files API's
      sha256 dedup ``409 RES-002`` (no ``reason``)
    - transport errors → :class:`KaguraConnectionError`
    - whatever the class, an error built from a response keeps the body's
      error code as ``code`` and its ``details`` (the REST envelope's
      ``details``, or an OAuth-style body's fields) as ``details`` — set by
      :meth:`_request`, so every hook's error gets them too
    - the error body is decoded at most once: :meth:`_request` builds one
      :class:`~kagura_memory._http.ErrorBody` and hands it to
      :meth:`_map_status_error` and the hooks (#311)
    - a 2xx JSON body its model or envelope rejects →
      :class:`KaguraResponseError` (via :meth:`_parse` / :meth:`_expect_list`)
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://memory.kagura-ai.com",
        timeout: float = 30.0,
        *,
        _oauth: KaguraOAuth | None = None,
        _session_cookie: str | None = None,
        _auth_source: _AuthSource | None = None,
        _workspace_id_hint: str | None = None,
    ) -> None:
        """Initialize with a static API key or a pre-built OAuth handler.

        For credential resolution (the auto chain env → ``~/.kagura/
        credentials.json`` → ``.kagura.json``), use :meth:`from_mcp_url` —
        a bare constructor deliberately does not read disk state.

        Args:
            api_key: Kagura API key (Bearer token). Required unless
                ``_oauth`` is supplied.
            base_url: REST API base URL (without path).
            timeout: API request timeout in seconds.
            _oauth: Private. ``from_mcp_url`` passes a ``KaguraOAuth``
                httpx.Auth handler when the resolver picked an OAuth
                profile.
            _auth_source: Private. Provenance tag from ``_resolve_auth``;
                clients use it to flavor 403 hints (issue #115).
            _workspace_id_hint: Private. Workspace UUID associated with
                the credential source — hint display only, never sent on
                the wire.

        Raises:
            ValueError: If neither ``api_key`` nor ``_oauth`` is given,
                or the base URL is plain HTTP on a non-loopback host.
        """
        if api_key is None and _oauth is None and _session_cookie is None:
            name = type(self).__name__
            raise ValueError(
                f"{name} requires api_key, or use {name}.from_mcp_url(...) "
                "to resolve credentials from environment, OAuth profile, or .kagura.json."
            )

        stripped_url = base_url.rstrip("/")
        validate_https_url(stripped_url, label="Base URL")
        self.base_url = stripped_url

        self._uses_web_session = _session_cookie is not None
        if _session_cookie is not None:
            if not _session_cookie or any(c.isspace() or c in ";," for c in _session_cookie):
                raise ValueError("Expected a single nonempty kagura_session cookie value")
            self._client = httpx.AsyncClient(
                timeout=timeout,
                cookies={"kagura_session": _session_cookie},
                headers={"User-Agent": f"kagura-memory-sdk/{SDK_VERSION}"},
            )
        elif _oauth is not None:
            # OAuth path: the handler injects a fresh access_token per
            # request and coordinates refresh via the credentials lock.
            self._client = httpx.AsyncClient(
                timeout=timeout,
                headers={"User-Agent": f"kagura-memory-sdk/{SDK_VERSION}"},
                auth=_oauth,
            )
        else:
            # Static path: bake the bearer header once. The key is never
            # stored as an instance attribute (python.md "Never store API
            # keys as instance attributes").
            self._client = httpx.AsyncClient(
                timeout=timeout,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "User-Agent": f"kagura-memory-sdk/{SDK_VERSION}",
                },
            )
        self._oauth: KaguraOAuth | None = _oauth
        self._auth_source: _AuthSource | None = _auth_source
        self._workspace_id_hint: str | None = _workspace_id_hint

    # -------------------------------------------------------------------
    # Factories
    # -------------------------------------------------------------------

    @classmethod
    def from_mcp_url(
        cls,
        api_key: str | None = None,
        mcp_url: str | None = None,
        timeout: float = 30.0,
        *,
        profile: str | None = None,
    ) -> Self:
        """Create a client by resolving credentials from the SDK chain.

        Precedence: explicit ``api_key`` > ``KAGURA_API_KEY`` env > OAuth
        profile from ``~/.kagura/credentials.json`` > ``.kagura.json``.
        The REST ``base_url`` is derived from the resolved ``mcp_url``
        (strips ``/mcp`` and any ``/mcp/w/{workspace_id}`` suffix); a
        static key bakes the Bearer header once, an OAuth profile
        installs a ``KaguraOAuth`` httpx.Auth handler with auto-refresh.

        Args:
            api_key: Explicit Kagura API key. Skips the resolution chain.
            mcp_url: Explicit MCP URL, used with whichever credential
                resolves. When omitted, the resolved credential's own URL:
                ``KAGURA_MCP_URL`` for ``KAGURA_API_KEY``, the profile's
                stored URL for an OAuth profile, the same file's ``mcp_url``
                for a ``.kagura.json`` ``api_key``, else the default
                ``https://memory.kagura-ai.com/mcp``. A ``.kagura.json``
                ``mcp_url`` never goes with another credential.
            timeout: API request timeout in seconds.
            profile: Named OAuth profile to load (overrides
                ``KAGURA_PROFILE`` env and the file's default).
        """
        resolved = _resolve_auth(api_key=api_key, mcp_url=mcp_url, profile=profile)
        return cls._from_resolved_auth(resolved, timeout=timeout)

    @classmethod
    def _from_resolved_auth(
        cls,
        resolved: _StaticAuth | _OAuthAuth,
        *,
        timeout: float = 30.0,
        workspace_id_hint: str | None = None,
    ) -> Self:
        """Construct from a pre-resolved auth — internal CLI helper.

        Shared by :meth:`from_mcp_url` (SDK entry) and the CLI command
        runners, which resolve once so api_key and workspace can be
        paired from the same credential source (#115).

        ``workspace_id_hint`` threads the workspace bound to a static
        api_key into the client for 403 hint display. On the OAuth
        branch the resolver already carries ``workspace_id``, so the
        hint is taken from there and the parameter is ignored.
        """
        base_url = base_url_from_mcp(resolved.mcp_url.rstrip("/"))
        if isinstance(resolved, _StaticAuth):
            return cls(
                api_key=resolved.api_key,
                base_url=base_url,
                timeout=timeout,
                _auth_source=resolved.source,
                _workspace_id_hint=workspace_id_hint,
            )
        return cls(
            base_url=base_url,
            timeout=timeout,
            _oauth=resolved.oauth,
            _auth_source="oauth",
            _workspace_id_hint=resolved.workspace_id,
        )

    # -------------------------------------------------------------------
    # Lifecycle
    # -------------------------------------------------------------------

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_val: BaseException | None,
        _exc_tb: Any,
    ) -> None:
        await self.close()

    # -------------------------------------------------------------------
    # Request spine
    # -------------------------------------------------------------------

    async def _request(
        self,
        method: HttpMethod,
        path: str,
        *,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        """Make an authenticated request with standard error mapping."""
        url = f"{self.base_url}{path}"
        try:
            response = await self._client.request(
                method, url, json=json, params=params, headers=extra_headers
            )
            response.raise_for_status()
            return response
        except httpx.HTTPStatusError as e:
            body = ErrorBody(e.response)
            err = self._map_status_error(e, body, request_json=json, request_params=params)
            # One place for every hook: a typed error keeps what it already set.
            if body.fields is not None:
                annotate_server_error(err, *body.fields)
            raise err from e
        except httpx.RequestError as e:
            raise KaguraConnectionError(f"Connection failed: {_exc_message(e)}") from e

    def _map_status_error(
        self,
        e: httpx.HTTPStatusError,
        body: ErrorBody,
        *,
        request_json: dict[str, Any] | None,
        request_params: dict[str, Any] | None,
    ) -> KaguraError:
        """Build the Kagura exception for an HTTP status error.

        Hooks RETURN the exception rather than raising it so ``_request``
        owns the single raise site — one uniform ``from e`` chain, a
        pyright-enforced ``KaguraError`` contract on every hook, and no
        NoReturn dispatch that static analysis cannot see through
        (CodeQL py/mixed-returns vs py/illegal-raise both flagged the
        raising-hook shape).

        ``body`` is ``e.response``'s :class:`~kagura_memory._http.ErrorBody`,
        built once by :meth:`_request`; the hooks read it from there rather
        than decoding the body again.
        """
        typed = (
            self._gate_error(e, body)
            or self._version_conflict_error(e, body)
            or self._file_scan_error(e, body)
            or self._store_turns_notice_error(e, body)
        )
        if typed is not None:
            return typed
        status = e.response.status_code
        if status == 401:
            return self._error_401(e)
        if status == 403:
            scope_error = insufficient_scope_error(e.response, body)
            if scope_error is not None:
                return scope_error
            return self._error_403(
                e, body, request_json=request_json, request_params=request_params
            )
        if status == 404:
            return KaguraNotFoundError(body.detail or "Not found")
        if status == 429:
            return self._error_429(e, body)
        if status == 503:
            message = f"HTTP 503: {body.detail}" if body.detail else "HTTP 503"
            return service_unavailable_error(e.response, message, body)
        return self._generic_error(e, body)

    def _gate_error(self, e: httpx.HTTPStatusError, body: ErrorBody) -> KaguraError | None:
        """Type a plan, quota or capacity refusal from the canonical envelope (#256).

        Runs before the per-status hooks: a refusal is typed by its
        ``gate`` / error code (see :func:`gate_error`), whatever the status
        and whichever client hook would otherwise word it — e.g. the 403
        ``QUOTA-001`` resource-token cap is a quota and the 403
        ``CAPACITY-001`` capacity lock a :class:`KaguraCapacityLockedError`,
        not an access problem.
        """
        envelope = self._safe_envelope(e, body)
        if envelope is None:
            return None
        code, message, details = envelope
        return gate_error(code, message, details, retry_after=_retry_after_seconds(e.response))

    def _version_conflict_error(
        self, e: httpx.HTTPStatusError, body: ErrorBody
    ) -> KaguraError | None:
        """Type a refused ``expected_version`` from the canonical envelope (#302).

        Memory ``PATCH`` answers ``409 RES-002`` with ``details.reason ==
        "version_conflict"`` (memory-cloud v0.113.0+, #2043); the files API's
        dedup ``409 RES-002`` has no such reason and stays the generic error
        ``FilesClient.upload`` reads its ``existing_file`` from.
        """
        envelope = self._safe_envelope(e, body)
        return None if envelope is None else version_conflict_error(*envelope)

    def _file_scan_error(self, e: httpx.HTTPStatusError, body: ErrorBody) -> KaguraError | None:
        """Type a download the malware scan holds (memory-cloud v0.160.0+, #565; SDK #337).

        ``GET /api/v1/files/{id}/download-url`` answers ``409 SCAN-001``
        (``Retry-After``; the scan has not finished) or ``409 SCAN-002`` (the
        scan blocked the file). Read by code and status only, so a 404 stays
        :class:`KaguraNotFoundError` and the files API's dedup ``409 RES-002``
        stays the generic error ``FilesClient.upload`` reads its
        ``existing_file`` from. The server's ``code`` and ``details`` are set
        on the error by :meth:`_request`.
        """
        envelope = self._safe_envelope(e, body)
        if envelope is None or e.response.status_code != 409:
            return None
        code, message, _ = envelope
        text = f"HTTP 409: {message}"
        if code == "SCAN-001":
            return KaguraFileScanPendingError(text, retry_after=_retry_after_seconds(e.response))
        if code == "SCAN-002":
            return KaguraFileBlockedError(text)
        return None

    def _store_turns_notice_error(
        self, e: httpx.HTTPStatusError, body: ErrorBody
    ) -> KaguraError | None:
        """Type the ``store_turns`` notice refusal (memory-cloud v0.193.0+, #3091; SDK #361).

        ``PUT /api/v1/contexts/{id}/store-turns`` turning the setting on
        without the notice's version as ``ack`` answers ``409 RES-002`` with
        ``details.reason == "store_turns_notice_required"``, ``notice`` and
        ``notice_version`` → :class:`KaguraStoreTurnsNoticeError`. Every
        other ``409 RES-002`` stays the generic error.
        """
        envelope = self._safe_envelope(e, body)
        if envelope is None or e.response.status_code != 409:
            return None
        code, message, details = envelope
        return store_turns_notice_error(code, f"HTTP 409: {message}", details)

    @staticmethod
    def _safe_envelope(
        e: httpx.HTTPStatusError, body: ErrorBody
    ) -> tuple[str, str, dict[str, Any]] | None:
        """``body.envelope`` (decoded once) with its message sanitized for an exception."""
        if body.envelope is None:
            return None
        code, message, details = body.envelope
        return code, sanitize_server_detail(message) or f"HTTP {e.response.status_code}", details

    # ---- per-status hooks (override where the wire contract differs) ----

    def _error_401(self, e: httpx.HTTPStatusError) -> KaguraError:
        """401 -> auth error with a recovery hint matching the auth mode."""
        if self._uses_web_session:
            return KaguraAuthError("Authentication failed. Renew the signed-in web session.")
        hint = (
            "Re-run `kagura auth login` or inspect ~/.kagura/credentials.json."
            if self._oauth is not None
            else "Check your API key."
        )
        return KaguraAuthError(f"Authentication failed. {hint}")

    def _error_403(
        self,
        e: httpx.HTTPStatusError,
        body: ErrorBody,
        *,
        request_json: dict[str, Any] | None,
        request_params: dict[str, Any] | None,
    ) -> KaguraError:
        """403 -> generic mapping by default; clients with a richer story
        (workspace hints, secret existence-hiding) override this."""
        return self._generic_error(e, body)

    def _error_429(self, e: httpx.HTTPStatusError, body: ErrorBody) -> KaguraError:
        """429 -> quota error with a tolerant ``Retry-After`` parse."""
        return KaguraQuotaError(
            "Quota exceeded. Try again later.",
            retry_after=_retry_after_seconds(e.response),
        )

    def _generic_error(self, e: httpx.HTTPStatusError, body: ErrorBody) -> KaguraError:
        status = e.response.status_code
        msg = f"HTTP {status}: {body.detail}" if body.detail else f"HTTP {status}"
        return KaguraConnectionError(msg)

    # -------------------------------------------------------------------
    # Response-body helpers
    # -------------------------------------------------------------------

    def _json(self, resp: httpx.Response) -> Any:
        """Parse a 2xx body as JSON, mapping garbage to a Kagura error.

        A proxy/CDN can 200 with an HTML maintenance page; that must not
        surface as a raw ``json.JSONDecodeError`` traceback.
        """
        try:
            return resp.json()
        except ValueError as exc:
            raise KaguraConnectionError(
                f"Server returned a non-JSON body (HTTP {resp.status_code}) for "
                f"{resp.request.method} {resp.request.url.path}."
            ) from exc

    def _operation(self, method_name: str) -> str:
        """``<Client>.<method>`` label carried by :class:`KaguraResponseError`."""
        return f"{type(self).__name__}.{method_name}"

    def _parse(self, model: type[_M], data: Any, operation: str) -> _M:
        """Validate a decoded 2xx payload into ``model``.

        Drift raises :class:`KaguraResponseError` labelled
        ``<Client>.<operation>`` (e.g. ``ResourceClient.get_indexer_status``)
        rather than a raw pydantic ``ValidationError`` (#250).
        """
        return parse_response(model, data, operation=self._operation(operation))

    def _expect_list(self, resp: httpx.Response, operation: str) -> list[Any]:
        """Parse a 2xx body that the contract says is a JSON array.

        Any other JSON raises :class:`KaguraResponseError` labelled like
        :meth:`_parse` (#250).
        """
        payload = self._json(resp)
        if not isinstance(payload, list):
            raise response_shape_error(
                self._operation(operation),
                f"{resp.request.method} {resp.request.url.path}: expected a JSON array, "
                f"got {type(payload).__name__}",
            )
        return payload

    def _expect_wrapped_list(self, resp: httpx.Response, key: str, operation: str) -> list[Any]:
        """Parse a 2xx body that wraps a JSON array under ``key``.

        Guards the FIELD, not just the envelope: ``key: null`` would
        TypeError on iteration and ``key: {}`` would feed dict keys into
        ``model_validate`` (Copilot review, PR #228 — the rationale used
        to live only in WorkspaceClient's copy; hoisted at the third
        call site). Either raises :class:`KaguraResponseError` (#250).
        """
        payload = self._json(resp)
        rows = payload.get(key) if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            raise response_shape_error(
                self._operation(operation),
                f"{resp.request.method} {resp.request.url.path}: expected an object "
                f"carrying a '{key}' array",
            )
        return rows
