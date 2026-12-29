"""memory-cloud v0.226.0 - v0.231.0: dates on the REST list, measurement counts, strict view.

**Date bounds and more fields on the memory list** (memory-cloud#3376, v0.231.0).
``GET /api/v1/memory/list`` takes ``created_*`` / ``observed_*`` / ``event_*``
bounds, and each row carries ``tags``, ``context_id``, ``delivery_mode``,
``event_start`` / ``event_end`` and, when positive, ``measurement_count``.

**Measurement count** (memory-cloud#3372, v0.230.0) on ``reference``'s memory,
``recall`` rows and ``list`` rows, absent when there are none.

**Strict tool view** (memory-cloud#3363, v0.229.0). ``?strict=1`` on the MCP URL
refuses a tool outside the URL's view (``MCP-STRICT-001``).

**Passed through:** ``replayed: false`` on a first write with observations
(memory-cloud#3351, v0.226.0) and the refusal of ``update_context`` on a
feed-managed context (memory-cloud#3367, v0.229.0).

An older server ignores the date bounds and ``strict``; the new keys are then
absent.
"""

from __future__ import annotations

import inspect
import json
from datetime import UTC, datetime, timedelta, timezone
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from click.testing import CliRunner

from kagura_memory import (
    KaguraClient,
    KaguraConnectionError,
    KaguraError,
    ListMatchingResponse,
    MemoryListItem,
    ToolDescriptions,
)
from kagura_memory._http import mcp_url_with_query
from kagura_memory.cli import main
from kagura_memory.mcp_proxy import _build_parser
from tests.conftest import kagura_client_on

CTX = "11111111-2222-3333-4444-555555555555"
MEM = "aaaaaaaa-0000-0000-0000-000000000001"
OBS = "cccccccc-0000-0000-0000-000000000001"
KEY = "weigh-in-2026-12-20"
SOURCE = "msrc_0123456789ABCDEFGHijkl"

BOUNDS = (
    "created_after",
    "created_before",
    "observed_after",
    "observed_before",
    "event_after",
    "event_before",
)
NEW_FIELDS = (
    "tags",
    "context_id",
    "delivery_mode",
    "event_start",
    "event_end",
    "measurement_count",
)

# A row as v0.231.0 sends it, and the same row from a server before it.
ROW: dict[str, Any] = {
    "id": MEM,
    "summary": "Morning check",
    "type": "note",
    "scope": "persistent",
    "importance": 0.6,
    "created_at": "2026-03-10T08:00:00Z",
    "updated_at": "2026-03-10T08:00:00Z",
    "location": None,
    "observed_at": "2026-03-10",
    "event_start": None,
    "event_end": None,
    "source_ref": SOURCE,
    "tags": ["health", "morning"],
    "context_id": CTX,
    "delivery_mode": "on_recall",
    "measurement_count": 2,
}
OLD_ROW = {key: value for key, value in ROW.items() if key not in NEW_FIELDS}

STRICT_REFUSAL: dict[str, Any] = {
    "status": "error",
    "error": "permission_denied",
    "message": "This tool is not in this connection's tool list, and the connection's URL "
    "sets strict=1: only listed tools can be called.",
    "error_code": "MCP-STRICT-001",
    "help": "Call a tool that tools/list returns. To use another one, the person who "
    "configured this connection adds it to the MCP URL (profile=, tools= or add_tools=) or "
    "removes strict=1.",
}


def _handler(
    reply: dict[str, Any],
    sent: list[dict[str, Any]] | None = None,
    urls: list[httpx.URL] | None = None,
):
    """An MCP endpoint that answers every ``tools/call`` with ``reply``."""

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if urls is not None:
            urls.append(request.url)
        if body["method"] == "initialize":
            result: dict[str, Any] = {"protocolVersion": "2025-03-26", "capabilities": {}}
        else:
            if body["method"] == "tools/call" and sent is not None:
                sent.append(body["params"])
            result = {"content": [{"type": "text", "text": json.dumps(reply)}]}
        return httpx.Response(
            200,
            json={"jsonrpc": "2.0", "id": body.get("id"), "result": result},
            headers={"mcp-session-id": "s-1"},
        )

    return handle


def _list_route(rows: list[dict[str, Any]], urls: list[httpx.URL]):
    """``GET /api/v1/memory/list`` answering one page of ``rows``."""

    def handle(request: httpx.Request) -> httpx.Response:
        urls.append(request.url)
        page = {"memories": rows, "total": len(rows), "has_more": False}
        return httpx.Response(200, json=page)

    return handle


def _cli_client(monkeypatch: pytest.MonkeyPatch, **returns: Any) -> AsyncMock:
    """Patch the CLI's ``KaguraClient`` with a mock whose methods return ``returns``."""
    client = AsyncMock()
    for name, value in returns.items():
        getattr(client, name).return_value = value
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=None)
    monkeypatch.setattr(
        "kagura_memory.cli.load_config",
        lambda: {"api_key": "key", "mcp_url": "https://test.com/mcp", "context_id": CTX},
    )
    monkeypatch.setattr("kagura_memory.cli.KaguraClient", lambda *a, **k: client)
    return client


# ---------------------------------------------------------------------------
# Date bounds on the REST memory list (#3376)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_list_memories_sends_the_date_bounds() -> None:
    """A string goes as given, a ``datetime`` as ISO 8601 with its offset, if it has one."""
    urls: list[httpx.URL] = []
    async with kagura_client_on(_list_route([ROW], urls)) as client:
        await client.list_memories(
            CTX,
            created_after="2026-03-01",
            created_before=datetime(2026, 4, 1),
            observed_after="2026-03-01T00:00:00+09:00",
            observed_before=datetime(2026, 4, 1, tzinfo=timezone(timedelta(hours=9))),
            event_after="2026-03-01",
            event_before=datetime(2026, 4, 1, tzinfo=UTC),
        )
    assert urls[0].path == "/api/v1/memory/list"
    assert {name: urls[0].params[name] for name in BOUNDS} == {
        "created_after": "2026-03-01",
        "created_before": "2026-04-01T00:00:00",
        "observed_after": "2026-03-01T00:00:00+09:00",
        "observed_before": "2026-04-01T00:00:00+09:00",
        "event_after": "2026-03-01",
        "event_before": "2026-04-01T00:00:00+00:00",
    }
    # A raw "+" in a query reads as a space.
    query = urls[0].query.decode()
    assert "+" not in query
    assert query.count("%2B") == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("bound", BOUNDS)
async def test_each_bound_goes_under_its_own_name(bound: str) -> None:
    urls: list[httpx.URL] = []
    async with kagura_client_on(_list_route([], urls)) as client:
        await client.list_memories(CTX, **{bound: "2026-03-01"})  # pyright: ignore
    assert {name for name in BOUNDS if name in urls[0].params} == {bound}


@pytest.mark.asyncio
async def test_no_bound_is_sent_unless_given() -> None:
    urls: list[httpx.URL] = []
    async with kagura_client_on(_list_route([], urls)) as client:
        await client.list_memories(CTX)
        await client.list_memories(CTX, **dict.fromkeys(BOUNDS))  # pyright: ignore
    for url in urls:
        assert set(url.params) == {"limit", "offset", "context_id"}


@pytest.mark.asyncio
async def test_a_bound_the_server_does_not_read_is_its_422() -> None:
    """The SDK checks no form: a blank or odd value goes as given and the server refuses it."""
    urls: list[httpx.URL] = []

    def handle(request: httpx.Request) -> httpx.Response:
        urls.append(request.url)
        return httpx.Response(
            422,
            json={
                "error": "VAL-001",
                "message": "filters.created_after must be an ISO 8601 date (2024-03-07) or "
                "datetime (2024-03-07T10:00:00Z)",
                "details": {"field": "created_after"},
            },
        )

    async with kagura_client_on(handle) as client:
        with pytest.raises(KaguraConnectionError) as err:
            await client.list_memories(CTX, created_after="")
    assert urls[0].params["created_after"] == ""
    assert err.value.code == "VAL-001"
    assert err.value.details["field"] == "created_after"


@pytest.mark.asyncio
async def test_a_row_carries_the_new_fields() -> None:
    event = {**ROW, "event_start": "2026-03-01", "event_end": "2026-03-03", "tags": []}
    del event["measurement_count"]
    unbound = {**ROW, "context_id": None, "delivery_mode": "always"}
    async with kagura_client_on(_list_route([ROW, event, unbound, OLD_ROW], [])) as client:
        page = await client.list_memories()
    first, second, third, old = page.memories
    assert {name: getattr(first, name) for name in NEW_FIELDS} == {
        "tags": ["health", "morning"],
        "context_id": CTX,
        "delivery_mode": "on_recall",
        "event_start": None,
        "event_end": None,
        "measurement_count": 2,
    }
    assert (second.event_start, second.event_end) == ("2026-03-01", "2026-03-03")
    assert second.tags == []  # no tags, unlike None: a server that sends no tags key
    assert second.measurement_count is None
    assert (third.context_id, third.delivery_mode) == (None, "always")
    assert [getattr(old, name) for name in NEW_FIELDS] == [None] * len(NEW_FIELDS)
    assert old.source_ref == SOURCE


@pytest.mark.parametrize(
    ("field", "unreadable"),
    [
        ("tags", "a"),
        ("tags", [1]),
        ("context_id", 7),
        ("delivery_mode", ["always"]),
        ("event_start", 20260301),
        ("event_end", {}),
        ("measurement_count", "many"),
    ],
)
def test_an_unreadable_new_field_does_not_fail_the_row(field: str, unreadable: Any) -> None:
    item = MemoryListItem.model_validate({**ROW, field: unreadable})
    assert getattr(item, field) is None
    assert item.summary == "Morning check"
    assert item.created_at == datetime(2026, 3, 10, 8, tzinfo=UTC)


# ---------------------------------------------------------------------------
# measurement_count on the MCP reads (#3372)
# ---------------------------------------------------------------------------

COUNTED = {"memory_id": MEM, "summary": "Morning check", "measurement_count": 2}
UNCOUNTED = {"memory_id": OBS, "summary": "A plain note"}
RECALLED: dict[str, Any] = {
    "status": "success",
    "confidence": {"level": "high"},
    "results": [COUNTED, UNCOUNTED],
    "user_facts": [{**COUNTED, "memory_id": CTX}],
    "count": 2,
}
LISTED: dict[str, Any] = {
    "status": "success",
    "memories": [COUNTED, UNCOUNTED],
    "count": 2,
    "total": 2,
    "has_more": False,
}
REFERENCED: dict[str, Any] = {"status": "success", "memory": COUNTED}


@pytest.mark.asyncio
async def test_measurement_count_passes_through() -> None:
    async with kagura_client_on(_handler(RECALLED)) as client:
        recalled = await client.recall(CTX, "weigh-in")
    assert recalled["results"] == [COUNTED, UNCOUNTED]
    assert "measurement_count" not in recalled["results"][1]
    assert recalled["user_facts"][0]["measurement_count"] == 2

    async with kagura_client_on(_handler(LISTED)) as client:
        listed = await client.list_matching(CTX)
    assert listed.memories == [COUNTED, UNCOUNTED]

    async with kagura_client_on(_handler(REFERENCED)) as client:
        referenced = await client.reference(CTX, MEM)
    assert referenced["memory"]["measurement_count"] == 2


@pytest.mark.parametrize(
    ("args", "method", "rows"),
    [
        (["recall", "weigh-in"], "recall", "results"),
        (["list"], "list_matching", "memories"),
        (["reference", "-m", MEM], "reference", "memory"),
    ],
    ids=["recall", "list", "reference"],
)
def test_the_cli_prints_the_count(
    monkeypatch: pytest.MonkeyPatch, args: list[str], method: str, rows: str
) -> None:
    replies = {
        "recall": {**RECALLED, "user_facts": []},
        "list_matching": ListMatchingResponse.model_validate(LISTED),
        "reference": REFERENCED,
    }
    _cli_client(monkeypatch, **{method: replies[method]})
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    printed = json.loads(result.stdout)[rows]
    if rows == "memory":
        printed = [printed]
    assert printed[0]["measurement_count"] == 2
    assert all("measurement_count" not in row for row in printed[1:])


# ---------------------------------------------------------------------------
# replayed: false on a first write (#3351)
# ---------------------------------------------------------------------------

REMEMBERED: dict[str, Any] = {
    "status": "success",
    "memory_id": MEM,
    "scope": "working",
    "version": 1,
    "measurement_ids": [OBS],
    "replayed": False,
}


@pytest.mark.asyncio
async def test_a_first_write_says_it_is_no_replay() -> None:
    async with kagura_client_on(_handler(REMEMBERED)) as client:
        reply = await client.remember(
            CTX, "s", "c", observations=[{"metric": "m", "value": 1}], idempotency_key=KEY
        )
    assert reply == REMEMBERED
    assert reply["replayed"] is False


def test_the_cli_prints_the_first_writes_replayed(monkeypatch: pytest.MonkeyPatch) -> None:
    _cli_client(monkeypatch, remember=REMEMBERED)
    args = ["remember", "-s", "Morning weigh-in", "--content", "scale", "--idempotency-key", KEY]
    args += ["--observations", '[{"metric": "weight", "value": 71.2}]']
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["replayed"] is False


# ---------------------------------------------------------------------------
# Strict tool view (#3363)
# ---------------------------------------------------------------------------

STRICT_URL = "https://test.com/mcp?tools=recall,reference&strict=1"


@pytest.mark.asyncio
async def test_strict_reaches_the_server_as_written() -> None:
    urls: list[httpx.URL] = []
    async with kagura_client_on(_handler(RECALLED, urls=urls), mcp_url=STRICT_URL) as client:
        await client.recall(CTX, "weigh-in")
    assert urls and {str(url) for url in urls} == {STRICT_URL}


def test_setting_another_query_key_keeps_strict() -> None:
    url = mcp_url_with_query("https://test.com/mcp?strict=1", tool_profile="write")
    assert url == "https://test.com/mcp?strict=1&profile=write"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call",
    [
        lambda c: c.explore(CTX, MEM),
        lambda c: c.list_workspaces(),
        lambda c: c.describe_tools(),
        lambda c: c.guide(),
    ],
    ids=["explore", "list_workspaces", "describe_tools", "guide"],
)
async def test_a_strict_refusal_keeps_its_code_and_help(call: Any) -> None:
    async with kagura_client_on(_handler(STRICT_REFUSAL), mcp_url=STRICT_URL) as client:
        with pytest.raises(KaguraError, match="strict=1") as err:
            await call(client)
    assert type(err.value) is KaguraError
    assert err.value.code == "permission_denied"
    assert err.value.details["error_code"] == "MCP-STRICT-001"
    assert err.value.help == STRICT_REFUSAL["help"]


@pytest.mark.asyncio
async def test_an_invalid_strict_value_refuses_every_call() -> None:
    """The refusal names the problem in ``url_error``, the text ``tools/list`` fails with."""
    problem = (
        "Invalid params: unknown value 'yes' for the 'strict' query parameter. Valid values: 1, 0."
    )
    refused = {**STRICT_REFUSAL, "url_error": problem}
    async with kagura_client_on(_handler(refused)) as client:
        with pytest.raises(KaguraError) as err:
            await client.recall(CTX, "weigh-in")
    assert err.value.details["url_error"] == problem


@pytest.mark.asyncio
async def test_describe_tools_on_a_strict_url() -> None:
    note = {
        "note": "This MCP URL sets strict=1: only the tools in its list can be called or "
        "described here. The person who configured the connection chooses the list."
    }
    listing = {
        "status": "success",
        "tools": [],
        "count": 0,
        "listed": ["describe_tools", "recall"],
        "hint": 'describe_tools(names=["<tool>"]) returns the full schema of a tool in listed.',
        "strict": True,
        "url": note,
    }
    async with kagura_client_on(_handler(listing)) as client:
        reply = await client.describe_tools()
    assert isinstance(reply, ToolDescriptions)
    assert reply.model_extra is not None
    assert reply.model_extra["strict"] is True
    assert (reply.tools, reply.listed, reply.url) == ([], ["describe_tools", "recall"], note)

    named = {
        "status": "success",
        "definitions": [{"name": "recall", "description": "Search."}],
        "strict": True,
        "url": note,
        "unknown": ["explore"],
        "hint": "Only the tools tools/list returns can be described on this connection.",
    }
    async with kagura_client_on(_handler(named)) as client:
        reply = await client.describe_tools(names=["recall", "explore"])
    assert [tool["name"] for tool in reply.definitions] == ["recall"]
    assert reply.unknown == ["explore"]


# ---------------------------------------------------------------------------
# update_context on a feed-managed context (#3367)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("fields", [{"summary": "New"}, {"store_turns": False}])
async def test_update_context_on_a_feed_managed_context(fields: dict[str, Any]) -> None:
    refused = {
        "status": "error",
        "error": "conflict",
        "message": "This data is feed-managed. Finish switching to manual operation before "
        "editing or deleting it.",
        "management_mode": "feed",
        "help": "Read the target's current state before deciding whether to call again.",
    }
    async with kagura_client_on(_handler(refused)) as client:
        with pytest.raises(KaguraError, match="feed-managed") as err:
            await client.update_context(CTX, **fields)
    assert type(err.value) is KaguraError
    assert err.value.code == "conflict"
    assert err.value.details["management_mode"] == "feed"


# ---------------------------------------------------------------------------
# Docstrings and help
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("obj", "terms"),
    [
        (
            KaguraClient.list_memories,
            ["created_after", "observed_before", "event_before", "v0.231.0", "#3376"]
            + ["**unfiltered** page", "``tags`` is ``None``", ":meth:`list_matching`"]
            + ["equal ``created_at``"],
        ),
        (
            MemoryListItem,
            ["``measurement_count``", "``delivery_mode``", "``event_start``", "v0.231.0", "#3376"],
        ),
        (KaguraClient.recall, ["``measurement_count``", "v0.230.0", "#3372"]),
        (KaguraClient.reference, ['``memory["measurement_count"]``', "v0.230.0", "#3372"]),
        (KaguraClient.list_matching, ["``measurement_count``", "v0.230.0", "#3372"]),
        (ListMatchingResponse, ["``measurement_count``", "v0.230.0"]),
        (KaguraClient.remember, ["``replayed: false``", "v0.226.0", "#3351"]),
        (KaguraClient.update_context, ["feed-managed", "``management_mode``", "#3367"]),
        (
            KaguraClient.__init__,
            ["22 tools on 0.231.0", "(77)", "``?strict=1``", "MCP-STRICT-001", "v0.229.0"],
        ),
        (
            KaguraClient.get_tool_definitions,
            ["22 tools on 0.231.0", "(77)", "``?strict=1``", "v0.229.0"],
        ),
        (KaguraClient.describe_tools, ["``?strict=1``", "``unknown``", "#3363"]),
        (KaguraClient.guide, ["``?strict=1``"]),
        (KaguraClient.list_workspaces, ["``?strict=1``"]),
        (ToolDescriptions, ['``model_extra["strict"]``', "v0.229.0"]),
    ],
    ids=lambda v: getattr(v, "__qualname__", "terms"),
)
def test_docstrings_name_the_new_surface(obj: object, terms: list[str]) -> None:
    doc = " ".join((inspect.getdoc(obj) or "").split())
    missing = [term for term in terms if term not in doc]
    assert not missing, f"{getattr(obj, '__qualname__', obj)} docstring lacks {missing}"


_STRICT_CLAUSE = (
    "and that a URL with strict=1 (server v0.229.0+) refuses every unlisted tool "
    "(permission_denied)"
)


@pytest.mark.parametrize(
    ("command", "terms"),
    [
        (["recall"], ["A row's measurement_count is the number of measurements", "v0.230.0+"]),
        (["setup", "claude"], [_STRICT_CLAUSE, "22 tools on 0.231.0"]),
        (["setup", "codex"], [_STRICT_CLAUSE, "22 tools on 0.231.0"]),
    ],
    ids=["recall", "setup-claude", "setup-codex"],
)
def test_cli_help_names_the_new_surface(command: list[str], terms: list[str]) -> None:
    result = CliRunner().invoke(main, [*command, "--help"], terminal_width=400)
    assert result.exit_code == 0, result.output
    text = " ".join(result.output.split())
    missing = [term for term in terms if term not in text]
    assert not missing, f"{' '.join(command)} --help lacks {missing}"


def test_proxy_help_names_the_strict_view() -> None:
    text = " ".join(_build_parser().format_help().split())
    assert _STRICT_CLAUSE in text and "22 tools on 0.231.0" in text
