"""memory-cloud v0.194.0-v0.196.0 (SDK #363, #364, #365).

**#363.** memory-cloud v0.194.0 (memory-cloud#3098) judges stored
conversation turns on a lane of their own and keeps a turn the user-fact mark
has not judged yet up to ``TURN_UNJUDGED_HOLD_DAYS`` past its retention
period: ``GET`` / ``PUT .../store-turns`` add ``unjudged_count`` and
``unjudged_hold_days`` (``StoreTurns``), and ``get_context_info`` adds
``stats.turns_unjudged`` when it is above 0 (``ContextStats``). Additive: a
reply from an older server parses with ``None``.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from kagura_memory import ContextInfo, KaguraClient, MemoryClient, StoreTurns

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
