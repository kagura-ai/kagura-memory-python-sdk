"""memory-cloud v0.203.0 to v0.210.0 (SDK #373, #349).

**restore_memory** (v0.208.0, memory-cloud#3216). The core MCP tool brings
back one memory ``forget`` deleted, until the cleanup purge removes the row.
``context_id`` is a filter, never filled from a connection default: ``forget``
deletes by id in whichever context the memory is, so without one the memory is
restored where it lives and the reply names that context. ``restored: false``
(the memory was not deleted) is a success. Refusals: ``memory_not_found``,
``not_restorable`` with ``reason``, and the memory cap (``quota_exceeded``).

The replies below are shaped like memory-cloud v0.210.0's
``mcp_server/tools/memory.py::handle_restore_memory`` and
``services/memory_restore.py``.

**rollback_session ``blocked``** (v0.209.0, memory-cloud#3223). An un-forget
the plan's memory limit has no room for stays deleted and is ``blocked``: not
a skip, not a failure, and the rollback is not completed. The reply carries a
``blocked`` block ``{cause, count, current, limit, remedies}`` (on a dry run's
forecast, an ``in_progress`` reply and the ``partial_rollback`` error too),
``summary.blocked`` / ``summary.blocked_items``, and ``status: "blocked"``
once only freeing space lets a further call progress. Shaped like
``mcp_server/tools/session_rollback.py`` and ``services/session_rollback.py``.

**kagura bootstrap --notices off** (#349, memory-cloud v0.161.0). The one CLI
command that calls ``bootstrap`` itself puts ``?notices=off`` on the MCP URL of
that call, whichever credential source resolved it, so a headless run does not
use up a person's service notices. Nothing is stored.
"""

from __future__ import annotations

import inspect
import json
import json as _json
import re
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from click.testing import CliRunner

from kagura_memory import (
    ChangeEvent,
    ForgetBatchResult,
    ForgetIdResult,
    KaguraClient,
    KaguraError,
    KaguraNotFoundError,
    KaguraPartialSessionRollbackError,
    KaguraQuotaError,
    RestoreMemoryResult,
    SessionRollbackBlocked,
    SessionRollbackResult,
)
from kagura_memory._http import mcp_url_notices_off, mcp_url_with_query
from kagura_memory.cli import main
from kagura_memory.exceptions import KaguraResponseError

CTX = "11111111-2222-3333-4444-555555555555"
OTHER_CTX = "11111111-2222-3333-4444-666666666666"
MEM_A = "aaaaaaaa-0000-0000-0000-000000000001"
MEM_B = "aaaaaaaa-0000-0000-0000-000000000002"

RESTORED_NOTE = (
    "Searchable once re-embedded. The graph edges the delete removed are not restored. "
    "An older memory this one superseded may be visible in search results beside it again; "
    "if a newer memory superseded this one, that link may be gone too and both are visible."
)
RELINK_HELP = (
    "Relink with create_edge(edge_type='supersedes', source_id=<the newer memory>, "
    "target_id=<the older one>) where one memory should shadow the other again."
)

RESTORE_REPLY: dict[str, Any] = {
    "status": "success",
    "restored": True,
    "memory_id": MEM_A,
    "version": 3,
    "embedding_status": "pending",
    "edges_restored": False,
    "note": RESTORED_NOTE,
    "help": RELINK_HELP,
    "session_id": "sess-1",
    "context_id": OTHER_CTX,
    "context_name": "notes",
}

LIVE_REPLY: dict[str, Any] = {
    "status": "success",
    "restored": False,
    "memory_id": MEM_A,
    "version": 2,
    "embedding_status": "completed",
    "edges_restored": False,
    "note": "This memory is not deleted; nothing changed.",
    "context_id": CTX,
    "context_name": "dev",
}

RESTORE_REFUSAL_REASONS = (
    "merged_by_sleep",
    "resource_row",
    "author_erased",
    "rolled_back",
    "replaced",
    "turn_not_private",
    "not_forgotten",
)


def _client() -> KaguraClient:
    client = KaguraClient(api_key="test", mcp_url="https://test.com/mcp")
    client._session_id = "pre-set-session"
    return client


def _wire_client(reply: dict[str, Any], sent: list[dict[str, Any]]) -> KaguraClient:
    """A client whose transport answers every tools/call with ``reply`` as the server sends it."""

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

    client = _client()
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


async def _call(reply: dict[str, Any], method: str, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
    """Call ``method`` with ``_call_tool`` answering ``reply``; return (result, call args)."""
    client = _client()
    try:
        with patch.object(client, "_call_tool", new_callable=AsyncMock) as mock:
            mock.return_value = reply
            result = await getattr(client, method)(*args, **kwargs)
            return result, mock.call_args[0]
    finally:
        await client.close()


async def _raised(reply: dict[str, Any], method: str, *args: Any, **kwargs: Any) -> Exception:
    client = _client()
    try:
        with patch.object(client, "_call_tool", new_callable=AsyncMock) as mock:
            mock.return_value = reply
            with pytest.raises(Exception) as info:
                await getattr(client, method)(*args, **kwargs)
    finally:
        await client.close()
    return info.value


# ---------------------------------------------------------------------------
# KaguraClient.restore_memory
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_restore_memory_sends_only_the_memory_id_and_parses_the_reply():
    sent: list[dict[str, Any]] = []
    client = _wire_client(RESTORE_REPLY, sent)
    try:
        result = await client.restore_memory(MEM_A)
    finally:
        await client.close()

    params = sent[0]["params"]
    assert params == {"name": "restore_memory", "arguments": {"memory_id": MEM_A}}
    assert isinstance(result, RestoreMemoryResult)
    assert result.restored is True
    assert result.memory_id == MEM_A
    assert result.version == 3
    assert result.embedding_status == "pending"
    assert result.edges_restored is False
    assert result.note == RESTORED_NOTE
    assert result.help == RELINK_HELP
    assert result.session_id == "sess-1"
    # The reply names the context the memory lives in, not the call's.
    assert result.context_id == OTHER_CTX and result.context_name == "notes"


@pytest.mark.asyncio
async def test_restore_memory_context_id_is_a_filter_sent_only_when_given():
    _, (tool, arguments) = await _call(RESTORE_REPLY, "restore_memory", MEM_A, context_id=CTX)
    assert tool == "restore_memory"
    assert arguments == {"memory_id": MEM_A, "context_id": CTX}


@pytest.mark.asyncio
async def test_restore_memory_context_id_is_keyword_only():
    client = _client()
    try:
        with pytest.raises(TypeError):
            await client.restore_memory(MEM_A, CTX)  # type: ignore[misc]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_restore_memory_of_a_live_memory_is_a_result_not_an_error():
    result, _ = await _call(LIVE_REPLY, "restore_memory", MEM_A)
    assert result.restored is False
    assert result.note == "This memory is not deleted; nothing changed."
    assert result.help is None and result.session_id is None


@pytest.mark.asyncio
async def test_restore_memory_tolerates_new_keys_and_a_null_context():
    reply = {**LIVE_REPLY, "context_id": None, "context_name": None, "newer_key": 1}
    result, _ = await _call(reply, "restore_memory", MEM_A)
    assert result.context_id is None and result.context_name is None


@pytest.mark.asyncio
async def test_restore_memory_reply_without_its_fields_is_a_response_error():
    err = await _raised({"status": "success", "memory_id": MEM_A}, "restore_memory", MEM_A)
    assert isinstance(err, KaguraResponseError)
    assert err.operation == "restore_memory"


@pytest.mark.asyncio
@pytest.mark.parametrize("memory_id", ["", "  ", "not-a-uuid", f"{MEM_A}x"])
async def test_restore_memory_refuses_a_non_uuid_before_any_request(memory_id):
    client = _client()
    try:
        with patch.object(client, "_call_tool", new_callable=AsyncMock) as mock:
            with pytest.raises(ValueError, match="memory_id is not a memory UUID"):
                await client.restore_memory(memory_id)
            mock.assert_not_awaited()
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("memory_id", [None, 1, [MEM_A]])
async def test_restore_memory_refuses_a_non_str_before_any_request(memory_id):
    client = _client()
    try:
        with patch.object(client, "_call_tool", new_callable=AsyncMock) as mock:
            with pytest.raises(TypeError, match="memory_id must be a str"):
                await client.restore_memory(memory_id)
            mock.assert_not_awaited()
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_restore_memory_sends_the_id_as_given():
    """Any UUID spelling the server reads goes through unchanged."""
    _, (_, arguments) = await _call(RESTORE_REPLY, "restore_memory", MEM_A.upper())
    assert arguments == {"memory_id": MEM_A.upper()}


@pytest.mark.asyncio
async def test_restore_memory_not_found_is_kagura_not_found_with_help():
    reply = {
        "status": "error",
        "error": "memory_not_found",
        "message": f"Memory not found or you don't have access: {MEM_A}",
        "help": "Call restore_memory without context_id to look in every context you can write.",
    }
    err = await _raised(reply, "restore_memory", MEM_A, context_id=CTX)
    assert isinstance(err, KaguraNotFoundError)
    assert err.code == "memory_not_found"
    assert err.help is not None and "without context_id" in err.help


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", RESTORE_REFUSAL_REASONS)
async def test_restore_memory_not_restorable_is_a_plain_kagura_error_with_reason(reason):
    reply = {
        "status": "error",
        "error": "not_restorable",
        "message": "This memory cannot come back.",
        "reason": reason,
    }
    if reason == "merged_by_sleep":
        reply["help"] = "rollback_sleep_run(report_id) undoes the Sleep run that merged it."
    err = await _raised(reply, "restore_memory", MEM_A)
    assert type(err) is KaguraError
    assert err.code == "not_restorable"
    assert err.details["reason"] == reason


@pytest.mark.asyncio
async def test_restore_memory_memory_cap_is_a_quota_error():
    reply = {
        "status": "error",
        "error": "quota_exceeded",
        "message": "Memory limit reached (1000/1000).",
        "gate": "quota",
        "quota_type": "memories",
        "limit": 1000,
        "current": 1000,
        "remedies": ["cleanup", "upgrade"],
    }
    err = await _raised(reply, "restore_memory", MEM_A)
    assert isinstance(err, KaguraQuotaError)
    assert err.quota_type == "memories" and err.limit == 1000


@pytest.mark.asyncio
async def test_restore_memory_on_an_older_server_is_unknown_tool():
    reply = {"status": "error", "error": "unknown_tool", "message": "Unknown tool: restore_memory"}
    err = await _raised(reply, "restore_memory", MEM_A)
    assert type(err) is KaguraError and err.code == "unknown_tool"


# ---------------------------------------------------------------------------
# kagura restore
# ---------------------------------------------------------------------------


def _invoke(*args: str, restore: Any = None) -> tuple[Any, AsyncMock]:
    """Run ``kagura <args>`` with a mocked client; the config names a default context."""
    client = AsyncMock()
    if isinstance(restore, BaseException):
        client.restore_memory.side_effect = restore
    else:
        client.restore_memory.return_value = restore
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=None)
    config = {"api_key": "key", "mcp_url": "https://test.com/mcp", "context_id": CTX}
    with (
        patch("kagura_memory.cli.load_config", return_value=config),
        patch("kagura_memory.cli.KaguraClient", return_value=client),
    ):
        result = CliRunner().invoke(main, list(args))
    return result, client


def test_cli_restore_applies_no_default_context_and_prints_the_reply():
    reply = RestoreMemoryResult.model_validate(RESTORE_REPLY)
    result, client = _invoke("restore", MEM_A, restore=reply)
    assert result.exit_code == 0, result.output
    client.restore_memory.assert_awaited_once_with(MEM_A, context_id=None)
    assert json.loads(result.stdout) == reply.model_dump(mode="json")


def test_cli_restore_context_id_is_passed_as_the_filter():
    reply = RestoreMemoryResult.model_validate({**RESTORE_REPLY, "context_id": CTX})
    for flag in ("--context-id", "-c"):
        result, client = _invoke("restore", MEM_A, flag, OTHER_CTX, restore=reply)
        assert result.exit_code == 0, result.output
        client.restore_memory.assert_awaited_once_with(MEM_A, context_id=OTHER_CTX)


def test_cli_restore_of_a_live_memory_exits_zero():
    reply = RestoreMemoryResult.model_validate(LIVE_REPLY)
    result, _ = _invoke("restore", MEM_A, restore=reply)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["restored"] is False


def test_cli_restore_needs_a_memory_id():
    result, client = _invoke("restore")
    assert result.exit_code == 2
    client.restore_memory.assert_not_called()


def test_cli_restore_refusal_prints_the_error_and_its_help():
    err = KaguraError("restore_memory failed (not_restorable): This memory was merged.")
    err.code = "not_restorable"
    err.details = {"reason": "merged_by_sleep", "help": "rollback_sleep_run(report_id) undoes it."}
    result, _ = _invoke("restore", MEM_A, restore=err)
    assert result.exit_code == 1
    assert "not_restorable" in result.output
    assert "Help: rollback_sleep_run(report_id) undoes it." in result.output


def test_cli_restore_help_names_the_floor_and_no_default_context():
    result = CliRunner().invoke(main, ["restore", "--help"])
    assert result.exit_code == 0
    text = " ".join(result.output.split())
    assert "v0.208.0" in text
    assert "no default context" in text.lower()


def test_cli_forget_help_points_to_restore():
    result = CliRunner().invoke(main, ["forget", "--help"])
    assert "kagura restore" in " ".join(result.output.split())


# ---------------------------------------------------------------------------
# rollback_session: blocked
# ---------------------------------------------------------------------------

BLOCKED_BLOCK: dict[str, Any] = {
    "cause": "memory_limit",
    "count": 2,
    "current": 1000,
    "limit": 1000,
    "remedies": ["cleanup", "upgrade"],
}
BLOCKED_ITEMS = [
    {"memory_id": MEM_A, "kind": "forgotten", "cause": "memory_limit"},
    {"memory_id": MEM_B, "kind": "forgotten", "cause": "memory_limit"},
]


def _summary(**counts: Any) -> dict[str, Any]:
    return {
        "forgotten": 0,
        "restored": 0,
        "updated_restored": 0,
        "skipped": 0,
        "failed": 0,
        "chunks_requeued": 0,
        "points_requeued": 0,
        "skipped_items": [],
        "blocked": 0,
        "blocked_items": [],
        "errors": [],
        **counts,
    }


BLOCKED_REPLY: dict[str, Any] = {
    "status": "blocked",
    "dry_run": False,
    "rollback_status": "in_progress",
    "summary": _summary(blocked=2, blocked_items=BLOCKED_ITEMS),
    "totals": {"forgotten": 1, "restored": 0, "calls": 2},
    "blocked": BLOCKED_BLOCK,
    "session_id": "sess-1",
    "events": 0,
    "remaining": 2,
    "rollback_id": 7,
    "context_id": CTX,
    "context_name": "dev",
    "help": "2 forgotten memories were not restored: the workspace is at its memory limit "
    "(1000/1000). Free space first. Then call rollback_session again; calling before that "
    "restores none of them.",
}


@pytest.mark.asyncio
async def test_rollback_session_blocked_reply_parses_the_block_and_the_summary():
    result, _ = await _call(
        BLOCKED_REPLY, "rollback_session", CTX, session_id="sess-1", dry_run=False
    )
    assert isinstance(result, SessionRollbackResult)
    assert result.status == "blocked" and result.rollback_status == "in_progress"
    assert isinstance(result.blocked, SessionRollbackBlocked)
    assert result.blocked.cause == "memory_limit"
    assert result.blocked.count == 2
    assert result.blocked.current == 1000 and result.blocked.limit == 1000
    assert result.blocked.remedies == ["cleanup", "upgrade"]
    assert result.summary is not None
    assert result.summary.blocked == 2
    assert result.summary.blocked_items == BLOCKED_ITEMS
    assert result.remaining == 2 and result.help is not None


@pytest.mark.asyncio
async def test_rollback_session_in_progress_reply_can_carry_the_block():
    """Other work remains: in_progress (call again now) with the block beside it."""
    reply = {
        **BLOCKED_REPLY,
        "status": "in_progress",
        "events": 500,
        "remaining": 40,
        "blocked": {**BLOCKED_BLOCK, "count": 1},
    }
    result, _ = await _call(reply, "rollback_session", CTX, session_id="sess-1", dry_run=False)
    assert result.status == "in_progress"
    assert result.blocked is not None and result.blocked.count == 1


@pytest.mark.asyncio
async def test_rollback_session_dry_run_forecasts_blocked_items():
    reply = {
        "status": "dry_run",
        "dry_run": True,
        "plan": {"forget": 0, "restore": 0, "unforget": 1, "skip": 0, "blocked": 2},
        "items": [
            {"memory_id": MEM_A, "kind": "forgotten", "action": "blocked", "cause": "memory_limit"},
            {"memory_id": MEM_B, "kind": "forgotten", "action": "unforget", "unforget": True},
        ],
        "blocked": {**BLOCKED_BLOCK, "current": 999},
        "session_id": "sess-1",
        "events": 3,
        "remaining": 3,
        "context_id": CTX,
        "context_name": "dev",
        "help": "2 forgotten memories would not be restored.",
    }
    result, (_, arguments) = await _call(reply, "rollback_session", CTX, session_id="sess-1")
    assert arguments["dry_run"] is True
    assert result.plan == {"forget": 0, "restore": 0, "unforget": 1, "skip": 0, "blocked": 2}
    assert result.items[0].action == "blocked" and result.items[0].cause == "memory_limit"
    assert result.blocked is not None and result.blocked.current == 999


@pytest.mark.asyncio
async def test_rollback_session_without_a_block_reads_none_and_zero():
    reply = {
        "status": "rolled_back",
        "dry_run": False,
        "rollback_status": "completed",
        "summary": {"forgotten": 1, "restored": 0, "skipped": 0, "failed": 0},
        "session_id": "sess-1",
        "events": 1,
        "remaining": 0,
    }
    result, _ = await _call(reply, "rollback_session", CTX, session_id="sess-1", dry_run=False)
    assert result.blocked is None
    assert result.summary is not None
    assert result.summary.blocked == 0 and result.summary.blocked_items == []


def test_blocked_block_tolerates_missing_numbers_and_new_keys():
    """A refusal without figures sends null current/limit; a newer key is kept."""
    block = SessionRollbackBlocked.model_validate(
        {"cause": "memory_limit", "count": 1, "current": None, "limit": None, "extra_key": 1}
    )
    assert block.current is None and block.limit is None and block.remedies == []
    assert block.model_extra == {"extra_key": 1}


@pytest.mark.asyncio
async def test_partial_rollback_error_carries_the_block():
    reply = {
        "status": "error",
        "error": "partial_rollback",
        "message": "Rollback finished this call with 1 failed item(s); summary shows what was "
        "reversed.",
        "retryable": True,
        "rollback_status": "partial",
        "summary": _summary(forgotten=3, failed=1, blocked=2, blocked_items=BLOCKED_ITEMS),
        "totals": {"forgotten": 3, "calls": 1},
        "blocked": BLOCKED_BLOCK,
        "session_id": "sess-1",
        "events": 4,
        "remaining": 3,
        "rollback_id": 7,
    }
    err = await _raised(reply, "rollback_session", CTX, session_id="sess-1", dry_run=False)
    assert isinstance(err, KaguraPartialSessionRollbackError)
    assert isinstance(err.blocked, SessionRollbackBlocked)
    assert err.blocked.count == 2
    assert err.session_summary is not None and err.session_summary.blocked == 2
    assert err.remaining == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("block", [None, "not-a-block", {"cause": "memory_limit"}])
async def test_partial_rollback_error_without_a_readable_block_reads_none(block):
    reply = {
        "status": "error",
        "error": "partial_rollback",
        "message": "Rollback finished this call with 1 failed item(s).",
        "summary": _summary(failed=1),
        "remaining": 1,
    }
    if block is not None:
        reply["blocked"] = block
    err = await _raised(reply, "rollback_session", CTX, session_id="sess-1", dry_run=False)
    assert isinstance(err, KaguraPartialSessionRollbackError)
    assert err.blocked is None


# ---------------------------------------------------------------------------
# forget: the context of each deleted row (v0.209.0, memory-cloud#3224)
# ---------------------------------------------------------------------------

FORGET_HELP = (
    "restore_memory(memory_id) brings a deleted memory back until the purge (default 30 days), "
    "without its graph edges."
)


@pytest.mark.asyncio
async def test_forget_ids_rows_name_their_context_and_the_mixed_pair_is_null():
    reply = {
        "status": "success",
        "deleted_count": 2,
        "memory_ids": [MEM_A, MEM_B],
        "results": [
            {
                "memory_id": MEM_A,
                "status": "deleted",
                "context_id": CTX,
                "context_name": "dev",
            },
            {
                "memory_id": MEM_B,
                "status": "deleted",
                "context_id": OTHER_CTX,
                "context_name": "notes",
            },
        ],
        "count": 2,
        "succeeded": 2,
        "skipped": 0,
        "failed": 0,
        "help": FORGET_HELP,
        "context_id": None,
        "context_name": None,
    }
    result, _ = await _call(reply, "forget", CTX, memory_ids=[MEM_A, MEM_B])
    assert isinstance(result, ForgetBatchResult)
    assert result.context_id is None and result.context_name is None
    assert [(r.context_id, r.context_name) for r in result.results] == [
        (CTX, "dev"),
        (OTHER_CTX, "notes"),
    ]
    assert result.help == FORGET_HELP


def test_forget_row_context_is_optional():
    """Skipped and error rows, and an older server's rows, carry no context."""
    row = ForgetIdResult.model_validate({"memory_id": MEM_A, "status": "skipped"})
    assert row.context_id is None and row.context_name is None
    batch = ForgetBatchResult.model_validate(
        {
            "deleted_count": 0,
            "results": [{"memory_id": MEM_A, "status": "skipped"}],
            "count": 1,
            "succeeded": 0,
            "skipped": 1,
            "failed": 0,
        }
    )
    assert batch.help is None


@pytest.mark.asyncio
async def test_forget_single_form_passes_the_memorys_context_through():
    """The single form stays a dict: its pair names the context the memory was in."""
    reply = {
        "status": "success",
        "deleted_count": 1,
        "memory_ids": [MEM_A],
        "help": FORGET_HELP,
        "context_id": OTHER_CTX,
        "context_name": "notes",
    }
    result, (_, arguments) = await _call(reply, "forget", CTX, memory_id=MEM_A)
    assert arguments == {"context_id": CTX, "memory_id": MEM_A}
    assert result == reply


# ---------------------------------------------------------------------------
# Reply fields passed through, refusals and write hints: docs only
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("obj", "terms"),
    [
        # changes_since: restore_memory's restored events reach every lane (v0.208.0).
        (
            KaguraClient.changes_since,
            ["``restored``", "restore_memory", "v0.208.0", "rollback_session"],
        ),
        (ChangeEvent, ["``restored``", "restore_memory", "v0.208.0"]),
        # recall rows: also_current (#3217, #3228) and the #3210 candidate keys.
        (
            KaguraClient.recall,
            [
                "``also_current``",
                "``own_date``",
                "``dates``",
                "#3217",
                "#3228",
                "``target_superseded_by``",
                "``already_current``",
                "#3210",
            ],
        ),
        (KaguraClient.reference, ["``target_superseded_by``", "``already_current``"]),
        (
            KaguraClient.update_memory,
            ["``target_superseded``", "``supersede_target_busy``", "retryable", "v0.207.0"],
        ),
        (KaguraClient.list_contexts, ["``matched``", "#3211", "v0.207.0"]),
        (
            KaguraClient.remember,
            [
                "``supersede_sibling``",
                "``observed_at_no_offset``",
                "``supersedes_shorter``",
                "``event_unresolved``",
                "``event_phrase``",
                "Japanese",
                "#3213",
            ],
        ),
        (KaguraClient.get_tool_definitions, ["22 tools", "(75)"]),
        (KaguraClient.__init__, ["22 tools", "(75)"]),
    ],
    ids=lambda v: getattr(v, "__qualname__", "terms"),
)
def test_docstrings_name_the_v0210_reply_fields(obj: object, terms: list[str]) -> None:
    doc = inspect.getdoc(obj) or ""
    missing = [term for term in terms if term not in doc]
    assert not missing, f"{getattr(obj, '__qualname__', obj)} docstring lacks {missing}"


def test_no_text_says_event_phrases_are_english_only():
    """v0.208.0 (#3213) resolves Japanese phrases too."""
    root = Path(__file__).resolve().parents[1]
    files = sorted((root / "src" / "kagura_memory").rglob("*.py"))
    files += [*sorted((root / "skills").rglob("SKILL.md")), root / "README.md"]
    files += [root / "AGENTS.md", root / "CLAUDE.md"]
    english_only = re.compile(r"english[ -]only|only in english")
    for path in files:
        text = " ".join(path.read_text(encoding="utf-8").split()).lower()
        for match in english_only.finditer(text):
            window = text[max(0, match.start() - 200) : match.end() + 200]
            assert "phrase" not in window, f"{path.name}: {window}"


def test_cli_changes_kinds_help_lists_restored_in_the_change_log():
    result = CliRunner().invoke(main, ["changes", "--help"])
    text = " ".join(result.output.split())
    assert "created,updated,superseded,forgotten,restored" in text
    assert "v0.208.0" in text


# ---------------------------------------------------------------------------
# kagura bootstrap --notices off (#349, memory-cloud v0.161.0)
# ---------------------------------------------------------------------------

_BOOTSTRAP_REPLY = {"status": "success", "format": "full", "components": {}}


@pytest.fixture
def mcp_posts(monkeypatch) -> list[str]:
    """Answer every MCP POST in-process and record the URL each one went to."""
    urls: list[str] = []

    async def fake_post(self, url, *, json=None, headers=None, **kwargs):  # noqa: A002
        urls.append(str(url))
        request = httpx.Request("POST", url)
        if json.get("method") == "initialize":
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": json["id"], "result": {}},
                headers={"mcp-session-id": "sess-1"},
                request=request,
            )
        text = _json.dumps(_BOOTSTRAP_REPLY)
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": json["id"],
                "result": {"content": [{"type": "text", "text": text}]},
            },
            request=request,
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    return urls


@pytest.fixture
def no_credentials(tmp_path, monkeypatch, isolated_kagura_credentials):
    """No env key, no OAuth profile, no .kagura.json in the cwd or the home."""
    home = tmp_path / "home"
    home.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(work)
    return work


def _bootstrap_urls(mcp_posts: list[str], *flags: str) -> list[str]:
    mcp_posts.clear()
    result = CliRunner().invoke(main, ["bootstrap", "-c", CTX, *flags])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["status"] == "success"
    assert mcp_posts, "no MCP request was made"
    return list(mcp_posts)


def _assert_notices_off_only_with_the_flag(mcp_posts: list[str]) -> None:
    plain = _bootstrap_urls(mcp_posts)
    assert not any(mcp_url_notices_off(url) for url in plain)
    off = _bootstrap_urls(mcp_posts, "--notices", "off")
    assert off == [mcp_url_with_query(url, notices="off") for url in plain]
    assert all(mcp_url_notices_off(url) for url in off)


def test_cli_bootstrap_notices_off_with_an_env_api_key(no_credentials, monkeypatch, mcp_posts):
    monkeypatch.setenv("KAGURA_API_KEY", "kagura_env")
    monkeypatch.setenv("KAGURA_MCP_URL", "https://env.example.com/mcp?guardrails=off")
    _assert_notices_off_only_with_the_flag(mcp_posts)
    assert mcp_posts[0].startswith("https://env.example.com/mcp?guardrails=off&")


def test_cli_bootstrap_notices_off_with_an_oauth_profile(no_credentials, mcp_posts):
    import kagura_memory.auth.credentials as credentials

    from .conftest import make_oauth_creds

    creds_file = credentials.CredentialsFile()
    creds_file.set_profile("default", make_oauth_creds(server="https://oauth.example.com"))
    # isolated_kagura_credentials patched the path: read it from the module.
    credentials.save_credentials_file(creds_file, credentials.DEFAULT_CREDENTIALS_PATH)
    _assert_notices_off_only_with_the_flag(mcp_posts)


def test_cli_bootstrap_notices_off_with_a_kagura_json(no_credentials, mcp_posts):
    config = {
        "api_key": "kagura_json",
        "mcp_url": "https://json.example.com/mcp?notices=on&context=" + CTX,
    }
    (no_credentials / ".kagura.json").write_text(json.dumps(config), encoding="utf-8")
    _assert_notices_off_only_with_the_flag(mcp_posts)
    # The earlier value is replaced, never appended after it (the server reads the first).
    assert all("notices=on" not in url for url in mcp_posts)
    assert mcp_posts[0].startswith("https://json.example.com/mcp?")


@pytest.mark.parametrize("value", ["OFF", " off "])
def test_cli_bootstrap_notices_takes_off_in_any_case(no_credentials, monkeypatch, mcp_posts, value):
    monkeypatch.setenv("KAGURA_API_KEY", "kagura_env")
    monkeypatch.setenv("KAGURA_MCP_URL", "https://env.example.com/mcp")
    urls = _bootstrap_urls(mcp_posts, "--notices", value)
    assert all(url.endswith("?notices=off") for url in urls)


@pytest.mark.parametrize("value", ["on", "", "of"])
def test_cli_bootstrap_notices_refuses_another_value_before_any_request(
    no_credentials, monkeypatch, mcp_posts, value
):
    monkeypatch.setenv("KAGURA_API_KEY", "kagura_env")
    result = CliRunner().invoke(main, ["bootstrap", "-c", CTX, "--notices", value])
    assert result.exit_code == 2
    assert "notices must be 'off'" in result.output
    assert mcp_posts == []


def test_cli_bootstrap_notices_help_names_the_floor_and_headless_use():
    result = CliRunner().invoke(main, ["bootstrap", "--help"])
    text = " ".join(result.output.split())
    assert "--notices" in text
    assert "v0.161.0" in text
    assert "headless" in text


def test_cli_bootstrap_notices_applies_to_that_call_only(no_credentials, monkeypatch, mcp_posts):
    """Nothing is stored: .kagura.json is unchanged and the next call has notices on."""
    config = {"api_key": "kagura_json", "mcp_url": "https://json.example.com/mcp"}
    path = no_credentials / ".kagura.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    _bootstrap_urls(mcp_posts, "--notices", "off")
    assert json.loads(path.read_text(encoding="utf-8")) == config
    assert not any(mcp_url_notices_off(url) for url in _bootstrap_urls(mcp_posts))
