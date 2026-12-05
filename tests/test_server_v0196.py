"""memory-cloud v0.194.0-v0.196.0 (SDK #363, #364, #365).

**#363.** memory-cloud v0.194.0 (memory-cloud#3098) judges stored
conversation turns on a lane of their own and keeps a turn the user-fact mark
has not judged yet up to ``TURN_UNJUDGED_HOLD_DAYS`` past its retention
period: ``GET`` / ``PUT .../store-turns`` add ``unjudged_count`` and
``unjudged_hold_days`` (``StoreTurns``), and ``get_context_info`` adds
``stats.turns_unjudged`` when it is above 0 (``ContextStats``). Additive: a
reply from an older server parses with ``None``.

**#364.** memory-cloud v0.195.0 (memory-cloud#3104): a ``conversation`` write
to a context that does not store turns is refused (``conflict`` /
``RES-002`` with ``reason`` ``store_turns_off``; the lint of that name is
gone), which the SDK types as ``KaguraStoreTurnsOffError`` and, per
``remember_batch`` row, ``RememberBatchItemResult.store_turns_off``. Only a web
session turns ``store_turns`` on: the SDK drops ``store_turns_ack`` / ``ack``
and refuses ``True`` locally, and keeps reading and turning it off.
``StoreTurns`` gains ``can_turn_off`` and the ``disabled_reason`` value
``web_session``; the notice is version ``"3"``. The ``write`` tool profile
(memory-cloud#3107) is documented; the SDK passes profile names through.

**#365.** memory-cloud v0.196.0: member key listings and the mint response
carry ``issued_by_other`` (``MemberAPIKey``); ``required_plan`` of a quota
refusal can be ``null`` in more cases, which the SDK keeps as ``None`` and
never fills in; a plan storage limit of ``0`` is refused as an ordinary
storage quota with ``limit == 0``. The regenerate routes, the connector key
rotation and the admin plan API are not wrapped by the SDK.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from kagura_memory import (
    ContextInfo,
    KaguraClient,
    KaguraError,
    KaguraQuotaError,
    KaguraStoreTurnsNoticeError,
    KaguraStoreTurnsOffError,
    MemberAPIKey,
    MemoryClient,
    RememberBatchItemResult,
    StoreTurns,
    WorkspaceClient,
)
from kagura_memory._http import gate_error, normalize_tool_profile, store_turns_off_error
from kagura_memory.cli import _cli_error_message

CTX = "11111111-2222-3333-4444-555555555555"

_NOTICE = "Turning this on stores every conversation turn ...\nEach stored turn is sent ..."

# models/schemas.py StoreTurnsResponse at v0.194.0.
_STORE_TURNS_V0194 = {
    "enabled": True,
    "send": True,
    "reason": None,
    "type": "conversation",
    "retention_days": 30,
    "turn_retention_days": None,
    "retention_default_days": 30,
    "tombstone_grace_days": 7,
    "changed_at": "2026-12-04T10:00:00Z",
    "changed_by": "user-1",
    "turn_count": 40,
    "unjudged_count": 3,
    "unjudged_hold_days": 7,
    "can_change": True,
    "disabled_reason": None,
    "notice": _NOTICE,
    "notice_version": "2",
    "also_changed": [],
}


def _wire_client(reply: dict[str, Any], sent: list[dict[str, Any]]) -> KaguraClient:
    """A client whose transport answers every tools/call with ``reply``."""

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        text = json.dumps(reply, ensure_ascii=False, separators=(",", ":"))
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "result": {"content": [{"type": "text", "text": text}]},
            },
        )

    client = KaguraClient(api_key="test", mcp_url="https://test.com/mcp")
    client._session_id = "pre-set-session"
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


async def _run(reply: dict[str, Any], call: Any) -> tuple[Any, dict[str, Any]]:
    sent: list[dict[str, Any]] = []
    client = _wire_client(reply, sent)
    try:
        result = await call(client)
    finally:
        await client.close()
    assert len(sent) == 1
    return result, sent[0]["params"]["arguments"]


def _memory_client(status: int, body: Any, requests: list[httpx.Request]) -> MemoryClient:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, json=body)

    client = MemoryClient(api_key="kagura_test", base_url="https://test.com")
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


# ===========================================================================
# #363: unjudged stored turns (memory-cloud v0.194.0, #3098)
# ===========================================================================


@pytest.mark.asyncio
async def test_get_store_turns_reads_the_unjudged_fields() -> None:
    requests: list[httpx.Request] = []
    client = _memory_client(200, _STORE_TURNS_V0194, requests)
    try:
        state = await client.get_store_turns(CTX)
    finally:
        await client.close()
    assert (state.turn_count, state.unjudged_count, state.unjudged_hold_days) == (40, 3, 7)


def test_store_turns_hold_of_zero_is_kept_as_zero() -> None:
    state = StoreTurns.model_validate({**_STORE_TURNS_V0194, "unjudged_hold_days": 0})
    assert state.unjudged_hold_days == 0


def test_store_turns_from_an_older_server_reads_none() -> None:
    older = {k: v for k, v in _STORE_TURNS_V0194.items() if not k.startswith("unjudged_")}
    state = StoreTurns.model_validate(older)
    assert (state.unjudged_count, state.unjudged_hold_days) == (None, None)


def test_store_turns_ignores_keys_a_newer_server_adds() -> None:
    state = StoreTurns.model_validate({**_STORE_TURNS_V0194, "a_newer_key": {"x": 1}})
    assert not hasattr(state, "a_newer_key")


def _context_info(**stats: Any) -> dict[str, Any]:
    return {
        "status": "success",
        "context": {"id": CTX, "name": "journal"},
        "stats": {"total_memories": 12, "working_memories": 2, "persistent_memories": 10, **stats},
    }


@pytest.mark.asyncio
async def test_get_context_info_reads_turns_unjudged() -> None:
    info, _ = await _run(
        _context_info(turn_memories=5, turns_unjudged=2), lambda c: c.get_context_info(CTX)
    )
    assert isinstance(info, ContextInfo)
    assert (info.stats.turn_memories, info.stats.turns_unjudged) == (5, 2)


@pytest.mark.asyncio
async def test_get_context_info_without_turns_unjudged_reads_none() -> None:
    info, _ = await _run(_context_info(turn_memories=5), lambda c: c.get_context_info(CTX))
    assert info.stats.turns_unjudged is None


# ===========================================================================
# #364: store_turns tightened (memory-cloud v0.195.0, #3104, #3107)
# ===========================================================================

# turn_store.OFF_MESSAGE at v0.195.0.
_OFF_MESSAGE = (
    "This context does not store conversation turns, so a memory of type 'conversation' "
    "is not accepted here. Nothing was stored."
)
# mcp_server/tools/_errors.py describe_tool_exception(ConflictError(reason=...)).
_OFF_ENVELOPE = {
    "status": "error",
    "error": "conflict",
    "message": _OFF_MESSAGE,
    "reason": "store_turns_off",
    "help": "Read the target's current state before deciding whether to call again.",
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call",
    [
        lambda c: c.remember(CTX, summary="User asked about X", content="...", type="conversation"),
        lambda c: c.update_memory(
            CTX, external_id="s:0", summary="User asked about X", content="...", type="conversation"
        ),
        lambda c: c.update_memory(CTX, memory_id=CTX, type="conversation"),
    ],
    ids=["remember", "upsert", "type-change"],
)
async def test_a_conversation_write_where_turns_are_off_is_typed(call: Any) -> None:
    with pytest.raises(KaguraStoreTurnsOffError) as excinfo:
        await _run(_OFF_ENVELOPE, call)
    err = excinfo.value
    assert isinstance(err, KaguraError)
    assert (err.code, err.details["reason"]) == ("conflict", "store_turns_off")


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["store_turns_changed", "store_turns_on", None])
async def test_other_conflicts_stay_plain(reason: str | None) -> None:
    envelope = {"status": "error", "error": "conflict", "message": "Refused."}
    if reason is not None:
        envelope["reason"] = reason
    with pytest.raises(KaguraError) as excinfo:
        await _run(envelope, lambda c: c.remember(CTX, summary="Some summary", content="x"))
    assert type(excinfo.value) is KaguraError


@pytest.mark.parametrize(
    ("code", "fields", "typed"),
    [
        ("conflict", {"reason": "store_turns_off"}, True),
        ("RES-002", {"reason": "store_turns_off"}, True),
        ("RES-002", {"reason": "version_conflict"}, False),
        ("validation_error", {"reason": "store_turns_off"}, False),
        (
            "batch_failed",
            {"results": [{"index": 0, "error": "conflict", "reason": "store_turns_off"}]},
            True,
        ),
        (
            "batch_failed",
            {"results": [{"index": 0, "error": "conflict", "reason": "store_turns_changed"}]},
            False,
        ),
        ("batch_failed", {"results": "not a list"}, False),
        ("batch_failed", {}, False),
        (
            "batch_refused",
            {"results": [{"index": 0, "error": "conflict", "reason": "store_turns_off"}]},
            False,
        ),
    ],
)
def test_store_turns_off_error_reads_both_surfaces(
    code: str, fields: dict[str, Any], typed: bool
) -> None:
    err = store_turns_off_error(code, "refused", fields)
    assert isinstance(err, KaguraStoreTurnsOffError) is typed


def test_store_turns_off_is_not_the_notice_error() -> None:
    assert not issubclass(KaguraStoreTurnsOffError, KaguraStoreTurnsNoticeError)


@pytest.mark.asyncio
async def test_remember_batch_row_says_store_turns_off() -> None:
    reply = {
        "status": "partial",
        "results": [
            {"index": 0, "status": "success", "memory_id": CTX, "scope": "context"},
            {
                "index": 1,
                "status": "error",
                "error": "conflict",
                "message": _OFF_MESSAGE,
                "reason": "store_turns_off",
            },
            {
                "index": 2,
                "status": "error",
                "error": "conflict",
                "message": "Changed.",
                "reason": "store_turns_changed",
            },
        ],
        "count": 3,
        "succeeded": 1,
        "failed": 2,
    }
    items = [
        {"summary": "A fact about X", "content": "x", "type": "fact"},
        {"summary": "User asked about X", "content": "x", "type": "conversation"},
        {"summary": "User asked about Y", "content": "y", "type": "conversation"},
    ]
    result, _ = await _run(reply, lambda c: c.remember_batch(CTX, items))
    assert [row.store_turns_off for row in result.results] == [False, True, False]
    assert result.results[1].model_extra == {"reason": "store_turns_off"}


def _batch_failed(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The envelope batch.py answers when no item was written, atomic or not."""
    failed = sum(1 for row in rows if row["status"] == "error")
    return {
        "status": "error",
        "error": "batch_failed",
        "message": "No item was written; see results.",
        "results": rows,
        "count": len(rows),
        "succeeded": 0,
        "candidates": 0,
        "failed": failed,
        "skipped": len(rows) - failed,
    }


_OFF_ROW = {
    "status": "error",
    "error": "conflict",
    "message": _OFF_MESSAGE,
    "reason": "store_turns_off",
}


@pytest.mark.asyncio
async def test_remember_batch_of_turns_only_raises_store_turns_off() -> None:
    """A non-atomic batch whose every turn is refused is ``batch_failed`` on the wire."""
    rows = [{"index": 0, **_OFF_ROW}, {"index": 1, **_OFF_ROW}]
    items = [
        {"summary": "User asked about X", "content": "x", "type": "conversation"},
        {"summary": "User asked about Y", "content": "y", "type": "conversation"},
    ]
    with pytest.raises(KaguraStoreTurnsOffError) as excinfo:
        await _run(_batch_failed(rows), lambda c: c.remember_batch(CTX, items))
    assert excinfo.value.code == "batch_failed"
    assert excinfo.value.details["results"] == rows
    assert excinfo.value.details["succeeded"] == 0


@pytest.mark.asyncio
async def test_remember_atomic_batch_with_a_refused_turn_raises_store_turns_off() -> None:
    rows = [
        {"index": 0, "status": "skipped", "message": "batch rolled back: item 1 failed"},
        {"index": 1, **_OFF_ROW},
    ]
    items = [
        {"summary": "A fact about X", "content": "x", "type": "fact"},
        {"summary": "User asked about X", "content": "x", "type": "conversation"},
    ]
    with pytest.raises(KaguraStoreTurnsOffError) as excinfo:
        await _run(_batch_failed(rows), lambda c: c.remember_batch(CTX, items, atomic=True))
    assert excinfo.value.code == "batch_failed"
    assert excinfo.value.details["results"][1]["reason"] == "store_turns_off"


@pytest.mark.asyncio
async def test_remember_batch_failed_without_store_turns_off_stays_plain() -> None:
    rows = [{"index": 0, "status": "error", "error": "invalid_argument", "message": "Bad."}]
    items = [{"summary": "A fact about X", "content": "x", "type": "fact"}]
    with pytest.raises(KaguraError) as excinfo:
        await _run(_batch_failed(rows), lambda c: c.remember_batch(CTX, items))
    assert type(excinfo.value) is KaguraError
    assert excinfo.value.code == "batch_failed"


def test_batch_row_without_a_reason_is_not_store_turns_off() -> None:
    row = RememberBatchItemResult.model_validate(
        {"index": 0, "status": "error", "error": "conflict", "message": "x"}
    )
    assert row.store_turns_off is False


@pytest.mark.asyncio
async def test_update_context_turns_store_turns_off_only() -> None:
    _, arguments = await _run(
        {"status": "success", "updated_fields": ["store_turns"]},
        lambda c: c.update_context(CTX, store_turns=False),
    )
    assert arguments == {"context_id": CTX, "store_turns": False}


@pytest.mark.asyncio
async def test_update_context_refuses_turning_store_turns_on() -> None:
    sent: list[dict[str, Any]] = []
    client = _wire_client({"status": "success"}, sent)
    try:
        with pytest.raises(ValueError, match="web UI"):
            await client.update_context(CTX, store_turns=True)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            await client.update_context(CTX, store_turns=True, store_turns_ack="3")  # type: ignore[call-arg]
    finally:
        await client.close()
    assert sent == []


@pytest.mark.asyncio
async def test_update_context_permission_denied_passes_through() -> None:
    envelope = {
        "status": "error",
        "error": "permission_denied",
        "message": "store_turns is turned on in the context's settings in the web UI ...",
    }
    with pytest.raises(KaguraError) as excinfo:
        await _run(envelope, lambda c: c.update_context(CTX, store_turns=False))
    assert excinfo.value.code == "permission_denied"


# models/schemas.py StoreTurnsResponse at v0.195.0, read with an API key.
_STORE_TURNS_V0195 = {
    **_STORE_TURNS_V0194,
    "enabled": False,
    "send": False,
    "reason": "off",
    "can_change": False,
    "disabled_reason": "web_session",
    "can_turn_off": True,
    "notice_version": "3",
}


@pytest.mark.asyncio
async def test_get_store_turns_reads_web_session_and_can_turn_off() -> None:
    requests: list[httpx.Request] = []
    client = _memory_client(200, _STORE_TURNS_V0195, requests)
    try:
        state = await client.get_store_turns(CTX)
    finally:
        await client.close()
    assert (state.can_change, state.disabled_reason) == (False, "web_session")
    assert (state.can_turn_off, state.notice_version) == (True, "3")


def test_can_turn_off_defaults_to_false_on_an_older_server() -> None:
    older = {k: v for k, v in _STORE_TURNS_V0195.items() if k != "can_turn_off"}
    assert StoreTurns.model_validate(older).can_turn_off is False


@pytest.mark.asyncio
async def test_set_store_turns_turns_it_off() -> None:
    requests: list[httpx.Request] = []
    client = _memory_client(200, _STORE_TURNS_V0195, requests)
    try:
        state = await client.set_store_turns(CTX, enabled=False)
    finally:
        await client.close()
    assert json.loads(requests[0].content) == {"enabled": False}
    assert state.enabled is False


@pytest.mark.asyncio
async def test_set_store_turns_refuses_turning_it_on_and_ack() -> None:
    requests: list[httpx.Request] = []
    client = _memory_client(200, _STORE_TURNS_V0195, requests)
    try:
        with pytest.raises(ValueError, match="web UI"):
            await client.set_store_turns(CTX, enabled=True)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            await client.set_store_turns(CTX, enabled=False, ack="3")  # type: ignore[call-arg]
    finally:
        await client.close()
    assert requests == []


@pytest.mark.asyncio
async def test_set_store_turns_web_session_refusal_passes_through() -> None:
    """A 403 from the PUT stays the server's AUTH-101 (REST strips its details)."""
    requests: list[httpx.Request] = []
    body = {
        "error": "AUTH-101",
        "message": "store_turns is turned on in the context's settings in the web UI ...",
        "details": {},
    }
    client = _memory_client(403, body, requests)
    try:
        with pytest.raises(KaguraError) as excinfo:
            await client.set_store_turns(CTX, turn_retention_days=30)
    finally:
        await client.close()
    assert excinfo.value.code == "AUTH-101"


def test_write_profile_passes_through() -> None:
    assert normalize_tool_profile(" write ") == "write"


def test_no_sdk_signature_takes_an_ack() -> None:
    import inspect

    assert "store_turns_ack" not in inspect.signature(KaguraClient.update_context).parameters
    assert "ack" not in inspect.signature(MemoryClient.set_store_turns).parameters


# ===========================================================================
# #365: credentials, upgrade hint, storage (memory-cloud v0.196.0)
# ===========================================================================

WS = "99999999-8888-7777-6666-555555555555"

# models/schemas.py MemberAPIKeyResponse at v0.196.0.
_KEY = {
    "id": "akey_0123456789abcdef",
    "name": "ci-bot",
    "key_prefix": "kagura_abcdef123",
    "plaintext_key": None,
    "is_visible": False,
    "visibility_expires_at": None,
    "created_at": "2026-12-05T00:00:00Z",
    "last_used_at": None,
    "revoked_at": None,
    "expires_at": "2027-03-05T00:00:00Z",
    "bound_context_id": None,
    "default_context_id": None,
    "default_context_name": None,
    "agent_id": None,
    "connector_id": None,
    "issued_by_other": True,
}


def _workspace_client(handler: Any) -> WorkspaceClient:
    client = WorkspaceClient(api_key="kagura_test")
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


@pytest.mark.asyncio
async def test_list_member_keys_reads_issued_by_other() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        own = {**_KEY, "id": "akey_fedcba9876543210", "issued_by_other": False}
        return httpx.Response(200, json={"api_keys": [_KEY, own], "target_user_role": "member"})

    async with _workspace_client(handler) as c:
        keys = await c.list_member_keys(WS, "google_2")
    assert [k.issued_by_other for k in keys] == [True, False]


@pytest.mark.asyncio
async def test_mint_member_key_reads_issued_by_other() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(201, json={**_KEY, "plaintext_key": "kagura_once"})

    async with _workspace_client(handler) as c:
        key = await c.mint_member_key(WS, "google_2", "ci-bot", 90)
    assert (key.plaintext_key, key.issued_by_other) == ("kagura_once", True)


def test_issued_by_other_defaults_to_false_on_an_older_server() -> None:
    older = {k: v for k, v in _KEY.items() if k != "issued_by_other"}
    assert MemberAPIKey.model_validate(older).issued_by_other is False


@pytest.mark.parametrize(
    "fields",
    [
        {"quota_type": "memories", "gate": "quota", "limit": 50000, "current": 50000},
        {
            "quota_type": "memories",
            "gate": "quota",
            "limit": 50000,
            "current": 50000,
            "required_plan": None,
            "required_plan_display": None,
            "current_plan": "promax",
        },
    ],
    ids=["absent", "explicit-null"],
)
def test_a_null_required_plan_stays_none(fields: dict[str, Any]) -> None:
    err = gate_error("quota_exceeded", "Memory limit reached.", fields)
    assert isinstance(err, KaguraQuotaError)
    assert (err.required_plan, err.required_plan_display) == (None, None)
    assert "Required plan" not in _cli_error_message(err)


def test_a_named_required_plan_is_passed_through() -> None:
    fields = {
        "quota_type": "contexts",
        "gate": "quota",
        "required_plan": "pro",
        "required_plan_display": "Pro",
    }
    err = gate_error("quota_exceeded", "Context limit reached.", fields)
    assert isinstance(err, KaguraQuotaError)
    assert "Required plan: Pro (pro)" in _cli_error_message(err)


@pytest.mark.parametrize("gate", ["quota", None])
def test_a_storage_limit_of_zero_is_a_quota_error_with_limit_zero(gate: str | None) -> None:
    details: dict[str, Any] = {
        "quota_type": "storage_bytes",
        "limit": 0,
        "current": 0,
        "requested": 1024,
    }
    if gate is not None:
        details["gate"] = gate
    err = gate_error("QUOTA-001", "Storage limit reached.", details)
    assert isinstance(err, KaguraQuotaError)
    assert (err.quota_type, err.limit, err.current) == ("storage_bytes", 0, 0)
    assert err.details["requested"] == 1024
