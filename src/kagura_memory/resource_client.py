"""REST API client for Kagura Memory Cloud Resource Tokens."""

from __future__ import annotations

import warnings
from datetime import UTC, datetime
from typing import Any, Literal

from ._auth import _AuthSource, _OAuthAuth, _StaticAuth
from ._http import public_id_segment
from ._rest_base import KaguraRestClient
from .auth.credentials import KaguraOAuth
from .client import _SETUP_SUMMARY_DEPRECATED, KaguraClient
from .exceptions import (
    KaguraAuthError,
    KaguraNotFoundError,
    _exc_message,
)
from .logger import VerboseLogger, normalize_logger
from .models import (
    IndexerStatusResponse,
    PaginatedResourceTokensResponse,
    ResourceEventBatchRequest,
    ResourceEventBatchResponse,
    ResourceEventRequest,
    ResourceEventResponse,
    ResourceEventsListResponse,
    ResourceImpactResponse,
    ResourceListResponse,
    ResourceSchemaResponse,
    ResourceSetupResponse,
    ResourceTokenCreate,
    ResourceTokenCreateResponse,
    ResourceTokenResponse,
    ResourceTokenUpdate,
)

# Message surfaced when ``setup_resource`` is called on an OAuth-resolved
# client. Defined at module scope so the CLI test can assert against the
# stable constant instead of pinning a substring of the rendered output.
#
# The hint MUST point at a credential source that outranks OAuth in the
# resolver chain (``env > OAuth profile > .kagura.json``). Suggesting
# ``.kagura.json`` is misleading — it ranks BELOW OAuth and would still
# be skipped while the OAuth profile is present.
_SETUP_OAUTH_NOT_SUPPORTED_MSG = (
    "setup_resource() is not yet available in OAuth mode. "
    "To run it, switch to a credential source that outranks OAuth: "
    "set KAGURA_API_KEY (and KAGURA_MCP_URL too if your api_key is "
    "not for the default cloud server — the env branch uses "
    "KAGURA_MCP_URL or the default URL, not the OAuth profile's "
    "stored mcp_url or a .kagura.json mcp_url) and retry, or remove the active OAuth profile "
    "(e.g. `kagura auth logout`, or `kagura auth logout --profile <name>` "
    "for named profiles selected via KAGURA_PROFILE) so .kagura.json "
    "is consulted. The CRUD/ingest endpoints continue to work in "
    "OAuth mode."
)


class ResourceClient(KaguraRestClient):
    """REST API client for Kagura Memory Cloud Resource Tokens.

    Handles two authentication modes:
    - Token CRUD: ``Authorization: Bearer <api_key>`` (set once in constructor)
    - Event ingestion: ``X-Resource-API-Key`` (passed per-call, never stored)

    Token management is workspace-scoped (memory-cloud v0.94.0+, #1863): an
    owner lists, updates and revokes every token of the workspace, whoever
    minted it, and a token stays reachable after its resource's contexts
    are deleted. A token of another workspace answers 404 uniformly since
    v0.97.0 (#1919); older servers answered some of those 403.

    All methods may raise:
        KaguraAuthError: Authentication failed (401)
        KaguraNotFoundError: Resource not found (404)
        KaguraConnectionError: Connection or HTTP error
        KaguraQuotaError: Quota exceeded (429), or the active-token cap on
            ``create_token`` (403 ``QUOTA-001``, server v0.75.0+)
        KaguraFeatureNotAvailableError: The plan lacks the feature
            (403 ``FEAT-001``, e.g. ``resources`` on ``create_token``)
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://memory.kagura-ai.com",
        timeout: float = 30.0,
        *,
        _oauth: KaguraOAuth | None = None,
        _auth_source: _AuthSource | None = None,
        _workspace_id_hint: str | None = None,
    ) -> None:
        """Initialize ResourceClient (see :class:`KaguraRestClient`).

        Adds ``_mcp_url`` (None until :meth:`_from_resolved_auth` stamps
        it) — :meth:`setup_resource` needs the ORIGINAL MCP URL, which the
        REST ``base_url`` no longer carries.
        """
        super().__init__(
            api_key,
            base_url,
            timeout,
            _oauth=_oauth,
            _auth_source=_auth_source,
            _workspace_id_hint=_workspace_id_hint,
        )
        self._mcp_url: str | None = None

    @classmethod
    def _from_resolved_auth(
        cls,
        resolved: _StaticAuth | _OAuthAuth,
        *,
        timeout: float = 30.0,
        workspace_id_hint: str | None = None,
    ) -> ResourceClient:
        """Construct from a pre-resolved auth, stamping ``_mcp_url``.

        ``setup_resource()`` needs the ORIGINAL MCP URL to build its
        MCP session — the resolved auth always carries one, whether
        sourced from the OAuth profile or the priority-4 config.
        """
        instance = super()._from_resolved_auth(
            resolved, timeout=timeout, workspace_id_hint=workspace_id_hint
        )
        instance._mcp_url = resolved.mcp_url.rstrip("/")
        return instance

    # -------------------------------------------------------------------
    # Token CRUD (Bearer auth)
    # -------------------------------------------------------------------

    async def create_token(
        self,
        resource_id: str,
        description: str | None = None,
        quota_events_per_hour: int = 1000,
    ) -> ResourceTokenCreateResponse:
        """Create a new resource token.

        The active-token cap (``max_resource_tokens``) counts the
        workspace's active, non-connector tokens, whoever minted them
        (memory-cloud v0.97.0+, #1919; per creator before). Minting needs a
        live context for the resource.

        Args:
            resource_id: Resource identifier this token is scoped to.
            description: Human-readable description.
            quota_events_per_hour: Event ingestion quota per hour (1-10000).

        Returns:
            Created token including plaintext token (shown only once).
        """
        body = ResourceTokenCreate(
            resource_id=resource_id,
            description=description,
            quota_events_per_hour=quota_events_per_hour,
        ).model_dump(exclude_none=True)

        response = await self._request("POST", "/api/v1/resource-tokens", json=body)
        return self._parse(ResourceTokenCreateResponse, self._json(response), "create_token")

    async def list_tokens(
        self,
        resource_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> PaginatedResourceTokensResponse:
        """List resource tokens with optional filtering.

        Since memory-cloud v0.94.0 (#1863) this lists the workspace's tokens,
        whoever minted them (the caller's own before), including tokens whose
        resource's contexts were all deleted. Legacy tokens with no resource
        are listed too.

        Args:
            resource_id: Filter by resource ID.
            limit: Number of tokens per page (1-100).
            offset: Starting offset for pagination.

        Returns:
            Paginated list of resource tokens.
        """
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if resource_id is not None:
            params["resource_id"] = resource_id

        response = await self._request("GET", "/api/v1/resource-tokens", params=params)
        return self._parse(PaginatedResourceTokensResponse, self._json(response), "list_tokens")

    async def update_token(
        self,
        token_id: int | str,
        description: str | None = None,
        quota_events_per_hour: int | None = None,
    ) -> ResourceTokenResponse:
        """Update a resource token's metadata.

        Args:
            token_id: Token id — an int before server v0.89.0, an opaque
                ``rtok_…`` string from v0.89.0 on.
            description: Updated description.
            quota_events_per_hour: Updated quota (1-10000).

        Returns:
            Updated token metadata.

        Raises:
            KaguraNotFoundError: No such token in the caller's workspace.
                Since memory-cloud v0.94.0 (#1863) any token of the workspace
                can be updated; a token of another workspace answers 404
                uniformly since v0.97.0 (#1919), where older servers answered
                some of those 403, raised as :class:`KaguraConnectionError`.
        """
        segment = public_id_segment(token_id, label="token_id")
        body = ResourceTokenUpdate(
            description=description,
            quota_events_per_hour=quota_events_per_hour,
        ).model_dump(exclude_none=True)

        response = await self._request("PATCH", f"/api/v1/resource-tokens/{segment}", json=body)
        return self._parse(ResourceTokenResponse, self._json(response), "update_token")

    async def revoke_token(self, token_id: int | str) -> None:
        """Revoke (soft-delete) a resource token.

        Any token of the workspace can be revoked, whoever minted it, also
        after its resource's contexts were deleted (memory-cloud v0.94.0+,
        #1863).

        Args:
            token_id: Token id — an int before server v0.89.0, an opaque
                ``rtok_…`` string from v0.89.0 on.

        Raises:
            KaguraNotFoundError: No such token in the caller's workspace (a
                token of another workspace: 404 uniformly since v0.97.0,
                #1919; older servers answered some of those 403, raised as
                :class:`KaguraConnectionError`).
        """
        segment = public_id_segment(token_id, label="token_id")
        await self._request("DELETE", f"/api/v1/resource-tokens/{segment}")

    # -------------------------------------------------------------------
    # Setup helper
    # -------------------------------------------------------------------

    async def setup_resource(
        self,
        resource_id: str,
        context_name: str | None = None,
        summary: str | None = None,
        description: str | None = None,
        quota_events_per_hour: int = 1000,
    ) -> ResourceSetupResponse:
        """Atomically set up a resource for data ingestion (server v0.14+).

        Calls the server-side atomic ``setup_resource`` MCP tool which creates
        Context + Resource entity + token in a single transaction. On failure,
        no orphan Context rows are left on the server. Requires the client to
        be created via ``from_mcp_url()``.

        Args:
            resource_id: Resource identifier for data ingestion: lowercase
                letters, digits, ``_`` and ``-``, at most 255 characters. It
                is unique on the server, so a slug another workspace's
                context uses conflicts too (``resource_id_conflict``; the
                message says so since memory-cloud v0.129.0, #2284).
            context_name: Context name, which the server requires. Defaults
                to ``resource_id``; pass one when the id is over 100
                characters or already names a context in the workspace (see
                :meth:`KaguraClient.setup_resource`).
            summary: Deprecated and not sent (#273): the server's
                ``setup_resource`` has no summary, so it was always dropped.
                Passing it emits a :class:`DeprecationWarning`. Set it
                afterwards with :meth:`KaguraClient.update_context` on the
                returned ``context_id`` (owner only).
            description: Token description.
            quota_events_per_hour: Token quota (1-10000).

        Returns:
            ResourceSetupResponse with plaintext token (shown only once).

        Raises:
            RuntimeError: If client was not created via ``from_mcp_url()``.
            NotImplementedError: If the client was constructed via the
                OAuth resolution path. ``setup_resource`` currently
                requires a static api_key because the underlying MCP
                client construction does not yet accept the OAuth
                httpx.Auth instance. Track follow-up work to lift this.
            KaguraAuthError: If the stored Authorization header is
                missing or malformed in the static path.

        Note:
            Idempotency for repeated calls with the same ``resource_id`` is
            not guaranteed; server-side behavior may evolve. Avoid retrying
            setup for an existing ``resource_id`` without first verifying state.
        """
        if summary is not None:
            # Warned here, at the caller's line, and not forwarded.
            warnings.warn(_SETUP_SUMMARY_DEPRECATED, DeprecationWarning, stacklevel=2)
        if not self._mcp_url:
            raise RuntimeError(
                "setup_resource() requires MCP URL. "
                "Create client via ResourceClient.from_mcp_url()."
            )

        if self._oauth is not None:
            # ``KaguraClient`` does not yet accept the resolved
            # ``KaguraOAuth`` httpx.Auth, so the underlying MCP call
            # in this method cannot be authenticated without a static
            # api_key. Surface the workaround instead of failing with
            # a header-scraping error a few lines down.
            raise NotImplementedError(_SETUP_OAUTH_NOT_SUPPORTED_MSG)

        auth = self._client.headers.get("authorization", "")
        if not auth.startswith("Bearer "):
            raise KaguraAuthError("Authorization header missing or invalid")
        api_key = auth[7:]

        async with KaguraClient(api_key=api_key, mcp_url=self._mcp_url) as mcp:
            response = await mcp.setup_resource(
                resource_id=resource_id,
                name=context_name,
                description=description,
                quota_events_per_hour=quota_events_per_hour,
            )
        return self._parse(ResourceSetupResponse, response, "setup_resource")

    # -------------------------------------------------------------------
    # Resource Stats (Bearer auth)
    # -------------------------------------------------------------------

    async def get_resource_impact(
        self,
        resource_id: str,
    ) -> ResourceImpactResponse:
        """Get impact statistics for a resource.

        Args:
            resource_id: Resource identifier.

        Returns:
            Resource impact stats (token_count, memory_count, schema version).
        """
        response = await self._request("GET", f"/api/v1/resources/{resource_id}/impact")
        return self._parse(ResourceImpactResponse, self._json(response), "get_resource_impact")

    async def list_resources(self) -> ResourceListResponse:
        """List all resources in the caller's workspace (server v0.14+).

        Returns workspace-scoped resources with aggregated stats
        (token_count, memory_count, current_schema_version, ...). The
        endpoint is currently non-paginated; the server caps a workspace
        at well under 50 resources by design.

        A resource whose contexts were all deleted while it still holds
        active tokens is listed with ``context_id`` / ``context_name`` set
        to ``None`` (server v0.94.0+, kagura-ai/memory-cloud#1863). The
        server keeps such a row only so its tokens stay reachable: list
        them with :meth:`list_tokens` and drop the row by revoking the last
        one with :meth:`revoke_token`. Resource-level reads such as
        :meth:`get_resource_impact` / :meth:`get_resource_schema` answer
        404 for it.

        Workspace owners only — non-owners receive 403.

        Returns:
            ResourceListResponse with ``resources`` and ``total`` count.
        """
        response = await self._request("GET", "/api/v1/resources")
        return self._parse(ResourceListResponse, self._json(response), "list_resources")

    async def get_indexer_status(self, resource_id: str) -> IndexerStatusResponse:
        """Get indexer state and recent ingest events for a resource.

        Args:
            resource_id: Resource identifier slug.

        Returns:
            IndexerStatusResponse. ``state`` is ``None`` when the indexer
            has never run for this resource — this is a normal 200 response,
            distinct from a 404. ``recent_events`` is server-capped at 5.

        Raises:
            KaguraNotFoundError: Resource slug does not exist in the caller's
                workspace (404; cross-workspace probe protection).
        """
        response = await self._request("GET", f"/api/v1/resources/{resource_id}/indexer-status")
        return self._parse(IndexerStatusResponse, self._json(response), "get_indexer_status")

    async def get_resource_schema(
        self,
        resource_id: str,
        schema_version: int | None = None,
    ) -> ResourceSchemaResponse | None:
        """Get field definitions for a resource.

        Args:
            resource_id: Resource identifier.
            schema_version: Specific schema version to retrieve.
                Omit for latest version.

        Returns:
            Resource schema with field definitions, or None if no schema
            is registered for the resource.
        """
        params: dict[str, Any] | None = None
        if schema_version is not None:
            params = {"schema_version": schema_version}
        try:
            response = await self._request(
                "GET", f"/api/v1/resources/{resource_id}/schema", params=params
            )
        except KaguraNotFoundError:
            return None
        return self._parse(ResourceSchemaResponse, self._json(response), "get_resource_schema")

    async def list_resource_events(
        self,
        resource_id: str,
        *,
        limit: int = 50,
        cursor: str | None = None,
        op: Literal["upsert", "delete"] | None = None,
        doc_id: str | None = None,
        version: int | None = None,
        since: datetime | None = None,
    ) -> ResourceEventsListResponse:
        """List ingested events for a resource (server v0.15+).

        Mirrors ``GET /api/v1/resources/{resource_id}/events``. Results are
        cursor-paginated: pass the returned ``next_cursor`` back as
        ``cursor`` to fetch the next page (``next_cursor`` is ``None`` on
        the last page). Note this method uses ``limit``/``cursor``
        pagination, unlike :meth:`list_tokens` which uses ``limit``/``offset``.

        Uses Bearer auth (workspace read), not the ``X-Resource-API-Key``
        ingestion credential.

        Args:
            resource_id: Resource identifier slug.
            limit: Maximum events per page (1-100).
            cursor: Opaque pagination cursor from a prior ``next_cursor``.
            op: Filter by operation (``upsert`` or ``delete``).
            doc_id: Filter by document ID.
            version: Filter by document version.
            since: Return only events with ``created_at`` at or after this
                time (inclusive). Serialized to ISO 8601; a tz-naive value
                is assumed to be UTC.

        Returns:
            A page of :class:`ResourceEventRecord` plus ``next_cursor``. An
            unknown ``resource_id`` returns an empty page (``events=[]``,
            ``next_cursor=None``) rather than a 404 — observed against
            memory-cloud production.

        Raises:
            KaguraNotFoundError: The server returned 404 for this resource
                (cross-workspace probe protection). This endpoint currently
                returns an empty page for an unknown slug, so this path
                applies only if the server does respond with 404.
        """
        params: dict[str, Any] = {"limit": limit}
        if cursor is not None:
            params["cursor"] = cursor
        if op is not None:
            params["op"] = op
        if doc_id is not None:
            params["doc_id"] = doc_id
        if version is not None:
            params["version"] = version
        if since is not None:
            if since.tzinfo is None:
                since = since.replace(tzinfo=UTC)
            params["since"] = since.isoformat()

        response = await self._request(
            "GET", f"/api/v1/resources/{resource_id}/events", params=params
        )
        return self._parse(ResourceEventsListResponse, self._json(response), "list_resource_events")

    # -------------------------------------------------------------------
    # Event Ingestion (X-Resource-API-Key auth)
    # -------------------------------------------------------------------

    async def ingest_event(
        self,
        resource_id: str,
        resource_api_key: str,
        event: ResourceEventRequest,
    ) -> ResourceEventResponse:
        """Ingest a single resource event.

        The indexer applies an ``upsert`` to the memory that holds the
        document (see :meth:`ingest_events` for what a re-index keeps).

        Args:
            resource_id: Resource identifier.
            resource_api_key: Resource API key (X-Resource-API-Key header).
            event: Event data to ingest.

        Returns:
            Ingestion result with event_id.

        Raises:
            KaguraQuotaError: The resource-token events-per-hour ceiling or
                another quota was hit.
            KaguraFeatureNotAvailableError: The workspace's plan allowance
                for resource ingest is 0, e.g. back on Free (``FEAT-001``,
                memory-cloud v0.99.0+, #1939); nothing is deleted and a plan
                that includes it resumes ingest.
        """
        response = await self._request(
            "POST",
            f"/api/v1/resources/{resource_id}/events",
            json=event.model_dump(exclude_none=True),
            extra_headers={"X-Resource-API-Key": resource_api_key},
        )
        return self._parse(ResourceEventResponse, self._json(response), "ingest_event")

    async def ingest_events(
        self,
        resource_id: str,
        resource_api_key: str,
        events: list[ResourceEventRequest],
        logger: VerboseLogger | None = None,
    ) -> ResourceEventBatchResponse:
        """Ingest a batch of resource events (max 100).

        How the indexer applies an ``upsert`` on newer servers:

        - Since memory-cloud v0.135.0 (#2254), indexing a document again at
          the same ``version`` keeps the memory's ``external_blob``,
          ``trigger``, ``location``, ``tool_trigger`` and ``importance``
          instead of overwriting them.
        - Since v0.141.0 (#2481), the lookup of the memory a document
          already has (by resource, ``doc_id`` and ``version``) no longer
          filters on the context's creator: a row written under those keys
          by a linked account, another member or a context merge is updated
          in place (it keeps its author) instead of being created again.

        A failed event is one ``errors`` row on the result (see
        :class:`ResourceEventBatchResponse`); the rest of the batch is
        stored.

        Args:
            resource_id: Resource identifier.
            resource_api_key: Resource API key (X-Resource-API-Key header).
            events: List of events to ingest (1-100).
            logger: Optional :class:`VerboseLogger` for progress events.
                Honors the terminal-event contract — an unhandled
                exception still emits ``kind=error`` with partial
                progress in ``detail`` before propagating.

        Returns:
            Batch ingestion result with created/failed counts.

        Raises:
            KaguraQuotaError: As :meth:`ingest_event`.
            KaguraFeatureNotAvailableError: As :meth:`ingest_event` — the
                plan allowance for resource ingest is 0 (memory-cloud
                v0.99.0+).
        """
        log = normalize_logger(logger)
        log.action(
            "Ingesting events batch",
            f"{len(events)} event(s) for resource {resource_id}",
            stage="ingest_events",
        )
        try:
            batch = ResourceEventBatchRequest(events=events)
            response = await self._request(
                "POST",
                f"/api/v1/resources/{resource_id}/events/batch",
                json=batch.model_dump(exclude_none=True),
                extra_headers={"X-Resource-API-Key": resource_api_key},
            )
            result = self._parse(ResourceEventBatchResponse, self._json(response), "ingest_events")
        except BaseException as e:
            log.error(
                f"Batch ingest failed: {_exc_message(e)}",
                stage="complete",
                detail={"events_attempted": len(events), "resource_id": resource_id},
            )
            raise
        log.success(
            "Batch ingested",
            stage="complete",
            detail={
                "created": result.created_count,
                "failed": result.failed_count,
            },
        )
        return result

    # -------------------------------------------------------------------
    # Lifecycle
    # -------------------------------------------------------------------
