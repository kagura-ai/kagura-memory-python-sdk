"""REST client for the memory guardrail endpoints (#253, server v0.74.0+) and
the ``store_turns`` setting of a context (#361, server v0.193.0+).

Covers the ``/api/v1/memory`` tool-guardrail routes (memory-cloud #1619,
#1621), authenticated with ``APIKeyOrSessionUser`` — so a client hook or a
setup script holding only an API key (including an agent-bound key, which
may read guardrails but never author them) can load them without opening an
MCP session:

- ``POST /guardrails`` — the REST twin of the MCP ``load_guardrails`` tool
  (:meth:`KaguraClient.load_guardrails`); same body, same response.
- ``GET /guardrails/digest`` — the rendered tool-triggered set for clients
  without tool hooks: the ``AGENTS.md`` export block or a preview of the MCP
  server ``instructions``, with the ``tool_triggered_version`` in a header.
- ``GET`` / ``PUT /api/v1/contexts/{id}/store-turns`` — a context's
  stored-conversation-turn setting and its retention period (memory-cloud
  #3091). The SDK reads the setting, turns it off and sets the retention
  period (here or in the web UI only: MCP has no argument for it); turning
  it on is for a person in the web UI (memory-cloud v0.195.0+, #3104).

Construction, credential resolution, lifecycle, and the base error mapping
live in :class:`~kagura_memory._rest_base.KaguraRestClient` (#229); this
module keeps only the wire calls.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from ._http import STORE_TURNS_WEB_ONLY, normalize_add_tools, normalize_uuid
from ._rest_base import KaguraRestClient
from .models import (
    GuardrailDigest,
    GuardrailDigestTarget,
    GuardrailSet,
    StoreTurns,
    _validate_int_range,
)

# The server's bounds on ``turn_retention_days`` (#3091).
_TURN_RETENTION_MIN_DAYS = 1
_TURN_RETENTION_MAX_DAYS = 365

GUARDRAIL_VERSION_HEADER = "X-Kagura-Guardrails-Tool-Triggered-Version"


class MemoryClient(KaguraRestClient):
    """REST API client for tool guardrails (memory-cloud v0.74.0+) and a context's
    ``store_turns`` setting (:meth:`get_store_turns` / :meth:`set_store_turns`,
    v0.193.0+; turning it on is for a person in the web UI from v0.195.0).

    Every method works with an API key; a workspace-scoped key is confined to
    its workspace and an agent-bound key to its bindings. An OAuth token's
    REST scope follows the HTTP method instead, so :meth:`load_guardrails` —
    a ``POST``, although it only reads — needs ``memory:write`` (a
    ``kagura auth login --read-only`` token gets a 403), while
    :meth:`get_guardrail_digest` needs only ``memory:read``. A read-only
    OAuth caller loads the set with the MCP
    :meth:`KaguraClient.load_guardrails <kagura_memory.client.KaguraClient.load_guardrails>`,
    where memory reads and writes otherwise live.

    All methods may raise:
        KaguraAuthError: Authentication failed (401), or an OAuth token
            without the scope (403 ``insufficient_scope``; the message names
            it)
        KaguraNotFoundError: Context not found (404). The 404 is uniform
            (CWE-639) — unknown, other-workspace and not-yours contexts are
            indistinguishable by design. A server older than v0.74.0 also
            answers :meth:`get_guardrail_digest` with this 404.
        KaguraConnectionError: Invalid arguments (422), a server older than
            v0.74.0 answering :meth:`load_guardrails` (405), or any other
            HTTP/connection error
        KaguraResponseError: A 2xx body that does not parse as the result
            model (e.g. a ``GuardrailSet`` missing a truncation flag)
        ValueError: ``context_id`` is not a UUID (raised before any request)
    """

    async def load_guardrails(self, context_id: str, *, cap: int | None = None) -> GuardrailSet:
        """Load a context's guardrail set (``POST /api/v1/memory/guardrails``).

        REST twin of :meth:`KaguraClient.load_guardrails` — same two
        independently capped lanes, same truncation flags (see
        :class:`~kagura_memory.models.GuardrailSet`). Use this surface from a
        hook or script that holds an API key but no MCP session.

        Unlike the MCP tool, the route takes no ``max_chars`` (memory-cloud
        v0.141.0's request body is ``{context_id, cap}``), so this reply is
        bounded by the caps alone and ``context_summary_omitted`` stays
        ``False``.

        Args:
            context_id: Context UUID whose guardrail set to load.
            cap: Max tool-triggered memories returned (1-1000; the REST route
                rejects anything else with a 422). Bounds the
                ``tool_triggered`` lane only. Omit for the server default (50).

        Returns:
            :class:`~kagura_memory.models.GuardrailSet` (``context_id`` /
            ``context_name`` are ``None`` on this surface).
        """
        body: dict[str, Any] = {"context_id": normalize_uuid(context_id, label="context_id")}
        if cap is not None:
            body["cap"] = cap
        resp = await self._request("POST", "/api/v1/memory/guardrails", json=body)
        return self._parse(GuardrailSet, self._json(resp), "load_guardrails")

    async def get_guardrail_digest(
        self,
        context_id: str,
        *,
        target: GuardrailDigestTarget = "export",
        profile: str | None = None,
        tools: str | None = None,
        add_tools: Sequence[str] | None = None,
    ) -> GuardrailDigest:
        """Render a context's tool guardrails (``GET /api/v1/memory/guardrails/digest``).

        For clients without tool hooks (Codex cloud, ChatGPT, Claude Desktop):
        summaries only — never content, details or patterns — from the same
        trusted-only, binding-filtered read as :meth:`load_guardrails`.

        Args:
            context_id: Context UUID whose tool guardrails to render.
            target: ``"export"`` (default) — the ``AGENTS.md`` block as
                ``text/markdown`` (up to 20 entries, ≤ 12,000 characters,
                empty when the context has none); ``"instructions"`` — the
                exact MCP server ``instructions`` string this credential
                would receive for this context.
            profile: ``target="instructions"`` only — the MCP URL's
                ``?profile=`` value (``full`` | ``core``), so the truncation
                suffix names the tool that URL lists. Without it (and without
                ``tools``), memory-cloud 0.93.0+ previews the ``core`` view
                a bare MCP URL lists (memory-cloud#1849).
            tools: ``target="instructions"`` only — the MCP URL's ``?tools=``
                allowlist.
            add_tools: ``target="instructions"`` only — the MCP URL's
                ``?add_tools=`` names (server v0.129.0+, memory-cloud#2354),
                validated and joined by
                :func:`~kagura_memory._http.normalize_add_tools`. Sent only
                when it names a tool; an older server ignores it.

        Returns:
            :class:`~kagura_memory.models.GuardrailDigest` with the body text
            and the ``X-Kagura-Guardrails-Tool-Triggered-Version`` header.

        Raises:
            TypeError: ``add_tools`` is a ``str``, or holds a non-``str`` item.
            ValueError: ``context_id`` is not a UUID, or ``add_tools`` names
                more than 100 tools or one starting with ``-``.
        """
        ctx = normalize_uuid(context_id, label="context_id")
        added = normalize_add_tools(add_tools) if add_tools is not None else ""
        params: dict[str, Any] = {"context_id": ctx, "target": target}
        if profile is not None:
            params["profile"] = profile
        if tools is not None:
            params["tools"] = tools
        if added:
            params["add_tools"] = added
        resp = await self._request("GET", "/api/v1/memory/guardrails/digest", params=params)
        return GuardrailDigest(
            context_id=ctx,
            target=target,
            text=resp.text,
            tool_triggered_version=resp.headers.get(GUARDRAIL_VERSION_HEADER),
            content_type=resp.headers.get("content-type"),
        )

    async def get_store_turns(self, context_id: str) -> StoreTurns:
        """Read a context's ``store_turns`` setting (``GET /api/v1/contexts/{id}/store-turns``).

        memory-cloud v0.193.0+ (#3091): whether connected clients store whole
        conversation turns in this context, whether that is in effect now
        (``send``, else ``reason``), the retention period, the count of
        stored turns, whether this caller could turn it on (``can_change``,
        else ``disabled_reason``; from v0.195.0 ``web_session`` for an API
        key or OAuth token that could otherwise, since only a person in the
        web UI turns it on), whether it could turn it off (``can_turn_off``,
        v0.195.0+) and the notice a person reads before turning it on. Read
        access to the context is enough. A server older than
        v0.193.0 answers ``404`` (:class:`KaguraNotFoundError`). From
        v0.194.0 (#3098) the answer also carries ``unjudged_count`` (stored
        turns the user-fact mark has not judged yet) and
        ``unjudged_hold_days`` (how long past the retention period such a
        turn is kept); both read ``None`` from an older server.

        A client that sends turns reads the ``context.store_turns`` block of
        :meth:`KaguraClient.get_context_info` or :meth:`KaguraClient.bootstrap`
        instead (:class:`~kagura_memory.models.StoreTurnsBlock`): it is there
        only while the setting is on.

        Args:
            context_id: Context UUID.

        Returns:
            :class:`~kagura_memory.models.StoreTurns`.

        Raises:
            ValueError: ``context_id`` is not a UUID (before any request).
        """
        ctx = normalize_uuid(context_id, label="context_id")
        resp = await self._request("GET", f"/api/v1/contexts/{ctx}/store-turns")
        return self._parse(StoreTurns, self._json(resp), "get_store_turns")

    async def set_store_turns(
        self,
        context_id: str,
        *,
        enabled: Literal[False] | None = None,
        turn_retention_days: int | None = None,
        reset_turn_retention: bool = False,
    ) -> StoreTurns:
        """Turn a context's ``store_turns`` setting off, or change its retention period.

        ``PUT /api/v1/contexts/{id}/store-turns`` (memory-cloud v0.193.0+,
        #3091). Sending the stored value changes nothing, and turning it off
        deletes nothing: stored turns stay until their retention period ends
        or they are deleted.

        Turning it on is not here: from memory-cloud v0.195.0 (#3104) only a
        person's web session turns it on, after reading its notice in the
        context's settings in the web UI; an API key or an OAuth access token
        is refused (``403`` ``AUTH-101``). ``enabled=True`` and the former
        ``ack`` argument are gone (SDK 0.54.0).

        ``enabled=False`` alone (memory-cloud v0.195.0+) works for the
        context owner or a workspace owner/admin, and for the person whose
        private context it is whatever their workspace role, also while the
        workspace is over its capacity (``StoreTurns.can_turn_off`` says
        whether this caller can). A change of the retention period needs the
        context owner or a workspace owner/admin. Both need a user
        credential: an agent credential is refused (``403``,
        :class:`KaguraConnectionError` with ``code == "AUTH-101"``).

        Args:
            context_id: Context UUID.
            enabled: ``False`` turns it off. Omit to change only the
                retention period.
            turn_retention_days: The context's retention period, 1-365 days
                (turns the user-fact mark did not keep, that are not pinned
                or linked, are removed after it).
            reset_turn_retention: ``True`` sends ``turn_retention_days:
                null``, which returns the context to the deployment default.
                Not with ``turn_retention_days``.

        Returns:
            :class:`~kagura_memory.models.StoreTurns` after the change.

        Raises:
            ValueError: Nothing to change, ``enabled`` other than ``False`` /
                ``None`` (turning it on is for the web UI),
                ``turn_retention_days`` out of range or not an ``int``, or
                both retention arguments (before any request); ``context_id``
                is not a UUID.
            KaguraConnectionError: ``403`` (not allowed to change it, or an
                agent credential); ``409`` with ``code == "RES-002"`` and
                ``details["reason"] == "store_turns_changed"`` (the context
                changed hands meanwhile; read it again); ``422`` (a value the
                server refuses); a ``404`` from a server older than v0.193.0
                is :class:`KaguraNotFoundError`.
        """
        ctx = normalize_uuid(context_id, label="context_id")
        body: dict[str, Any] = {}
        if enabled is not None:
            if enabled is not False:
                raise ValueError(STORE_TURNS_WEB_ONLY)
            body["enabled"] = False
        if turn_retention_days is not None and reset_turn_retention:
            raise ValueError("pass turn_retention_days or reset_turn_retention, not both")
        if turn_retention_days is not None:
            _validate_int_range(
                "turn_retention_days",
                turn_retention_days,
                _TURN_RETENTION_MIN_DAYS,
                _TURN_RETENTION_MAX_DAYS,
            )
            body["turn_retention_days"] = turn_retention_days
        elif reset_turn_retention:
            body["turn_retention_days"] = None
        if "enabled" not in body and "turn_retention_days" not in body:
            raise ValueError(
                "nothing to change: pass enabled=False, turn_retention_days or reset_turn_retention"
            )
        resp = await self._request("PUT", f"/api/v1/contexts/{ctx}/store-turns", json=body)
        return self._parse(StoreTurns, self._json(resp), "set_store_turns")
