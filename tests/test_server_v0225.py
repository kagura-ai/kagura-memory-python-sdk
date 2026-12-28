"""memory-cloud v0.225.0: measurement lists, attached observations, creation source.

**Measurement lists** (memory-cloud#3344). ``list_measurement_metrics`` and
``list_measurements`` (``mcp_server/tools/measurement.py``), keyset-paged by an
opaque cursor bound to the context and the filters.

**Observations on a memory** (memory-cloud#3345). ``remember(observations=,
idempotency_key=)`` stores both in one transaction, the reply carries
``measurement_ids`` (and ``replayed``), the two lists filter by the parent's
tags and an observation names its ``memory_id``.

**Creation source** (memory-cloud#3346). ``source_ref`` on ``reference``'s
memory and on both memory lists, ``"unknown"`` when none was recorded, and a
filter on the lists and the two measurement lists. ``recall`` has none and
refuses one in ``filters``.

**A context merge** (memory-cloud#3345) counts the observations it copied in
``merged_observations``.

Every optional argument is sent only when set, so an older server never sees
it; an older server has no such tools and answers "tool not found".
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

import kagura_memory
from kagura_memory import (
    KaguraClient,
    KaguraError,
    KaguraNotFoundError,
    KaguraResponseError,
    ListMatchingResponse,
    MeasurementList,
    MeasurementMetricList,
    MemoryListItem,
)
from kagura_memory.cli import main
from tests.conftest import kagura_client_on

CTX = "11111111-2222-3333-4444-555555555555"
MEM = "aaaaaaaa-0000-0000-0000-000000000001"
OBS = "cccccccc-0000-0000-0000-000000000001"
KEY = "weigh-in-2026-12-20"
SOURCE = "msrc_0123456789ABCDEFGHIJab"
CURSOR = "WzEsIm8iLCIwMTIzNDU2Nzg5YWJjZGVmIl0"

METRICS_PAGE: dict[str, Any] = {
    "status": "success",
    "metrics": [
        {
            "metric": "weight",
            "unit": None,
            "count": 1,
            "latest_value": 70.0,
            "latest_measured_at": "2026-12-01T07:00:00Z",
        },
        {
            "metric": "weight",
            "unit": "kg",
            "count": 42,
            "latest_value": 71.2,
            "latest_measured_at": "2026-12-20T07:00:00Z",
        },
    ],
    "count": 2,
    "has_more": True,
    "next_cursor": CURSOR,
}
OBSERVATIONS_PAGE: dict[str, Any] = {
    "status": "success",
    "measurements": [
        {
            "id": OBS,
            "metric": "weight",
            "value": 71.2,
            "unit": "kg",
            "measured_at": "2026-12-20T07:00:00Z",
            "memory_id": MEM,
        }
    ],
    "count": 1,
    "has_more": False,
    "next_cursor": None,
}


def _handler(reply: dict[str, Any], sent: list[dict[str, Any]]):
    """An MCP endpoint that answers every ``tools/call`` with ``reply``."""

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["method"] == "initialize":
            result: dict[str, Any] = {"protocolVersion": "2025-03-26", "capabilities": {}}
        else:
            if body["method"] == "tools/call":
                sent.append(body["params"])
            result = {"content": [{"type": "text", "text": json.dumps(reply)}]}
        return httpx.Response(
            200,
            json={"jsonrpc": "2.0", "id": body.get("id"), "result": result},
            headers={"mcp-session-id": "s-1"},
        )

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
# Measurement lists (#3344)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_metrics_are_one_row_per_exact_pair() -> None:
    sent: list[dict[str, Any]] = []
    async with kagura_client_on(_handler(METRICS_PAGE, sent)) as client:
        page = await client.list_measurement_metrics(CTX)
    assert sent == [{"name": "list_measurement_metrics", "arguments": {"context_id": CTX}}]
    assert isinstance(page, MeasurementMetricList)
    assert [(row.metric, row.unit, row.count) for row in page.metrics] == [
        ("weight", None, 1),
        ("weight", "kg", 42),
    ]
    assert page.metrics[1].latest_value == 71.2
    assert page.metrics[1].latest_measured_at == datetime(2026, 12, 20, 7, tzinfo=UTC)
    assert (page.count, page.has_more, page.next_cursor) == (2, True, CURSOR)


@pytest.mark.asyncio
async def test_observations_without_filters_send_the_context_only() -> None:
    sent: list[dict[str, Any]] = []
    async with kagura_client_on(_handler(OBSERVATIONS_PAGE, sent)) as client:
        page = await client.list_measurements(CTX)
    assert sent == [{"name": "list_measurements", "arguments": {"context_id": CTX}}]
    assert isinstance(page, MeasurementList)
    row = page.measurements[0]
    assert (row.id, row.metric, row.value, row.unit) == (OBS, "weight", 71.2, "kg")
    assert row.measured_at == datetime(2026, 12, 20, 7, tzinfo=UTC)
    assert row.memory_id == MEM
    assert (page.count, page.has_more, page.next_cursor) == (1, False, None)


@pytest.mark.asyncio
async def test_observation_filters_go_as_given() -> None:
    """A ``datetime`` bound is ISO 8601 with its offset; a string passes untouched."""
    sent: list[dict[str, Any]] = []
    jst = timezone(timedelta(hours=9))
    async with kagura_client_on(_handler(OBSERVATIONS_PAGE, sent)) as client:
        await client.list_measurements(
            CTX,
            metric="weight",
            unit="kg",
            unit_mode="exact",
            start=datetime(2026, 12, 1, tzinfo=jst),
            end="2026-12-31T00:00:00Z",
            tags=["health", "morning"],
            tags_match="all",
            source_ref=SOURCE,
            limit=100,
            cursor=CURSOR,
        )
    async with kagura_client_on(_handler(METRICS_PAGE, sent)) as client:
        await client.list_measurement_metrics(
            CTX, tags=["health"], source_ref="unknown", limit=5, cursor=CURSOR
        )
    assert sent[0]["arguments"] == {
        "context_id": CTX,
        "metric": "weight",
        "unit": "kg",
        "unit_mode": "exact",
        "start": "2026-12-01T00:00:00+09:00",
        "end": "2026-12-31T00:00:00Z",
        "tags": ["health", "morning"],
        "tags_match": "all",
        "source_ref": SOURCE,
        "limit": 100,
        "cursor": CURSOR,
    }
    assert sent[1]["arguments"] == {
        "context_id": CTX,
        "tags": ["health"],
        "source_ref": "unknown",
        "limit": 5,
        "cursor": CURSOR,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("unit_mode", ["all", "unitless", "exact"])
async def test_the_server_judges_unit_mode_against_unit(unit_mode: Any) -> None:
    """``unit_mode`` goes as given: which ones take a ``unit`` is the server's rule."""
    sent: list[dict[str, Any]] = []
    async with kagura_client_on(_handler(OBSERVATIONS_PAGE, sent)) as client:
        await client.list_measurements(CTX, unit_mode=unit_mode)
    assert sent[0]["arguments"] == {"context_id": CTX, "unit_mode": unit_mode}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"metric": ""}, "metric must be a non-empty string"),
        ({"metric": "m" * 65}, "at most 64"),
        ({"unit": ""}, "unit must be a non-empty string"),
        ({"unit": "u" * 33}, "at most 32"),
    ],
)
async def test_metric_and_unit_are_checked_like_record_measurement(
    kwargs: dict[str, Any], match: str
) -> None:
    sent: list[dict[str, Any]] = []
    async with kagura_client_on(_handler(OBSERVATIONS_PAGE, sent)) as client:
        with pytest.raises(ValueError, match=match):
            await client.list_measurements(CTX, **kwargs)
    assert sent == []


_READS = [
    ("list_measurement_metrics", lambda c, **kw: c.list_measurement_metrics(CTX, **kw)),
    ("list_measurements", lambda c, **kw: c.list_measurements(CTX, **kw)),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool", "call"), _READS, ids=[name for name, _ in _READS])
async def test_list_refusals_are_typed(tool: str, call: Any) -> None:
    refused = {
        "status": "error",
        "error": "validation_error",
        "message": f"cursor must be the next_cursor of a previous {tool} response "
        "with the same context and filters",
    }
    async with kagura_client_on(_handler(refused, [])) as client:
        with pytest.raises(KaguraError, match="next_cursor") as err:
            await call(client, cursor="other")
    assert err.value.code == "validation_error"

    gone = {"status": "error", "error": "context_not_found", "message": "Context not found."}
    async with kagura_client_on(_handler(gone, [])) as client:
        with pytest.raises(KaguraNotFoundError, match=tool):
            await call(client)


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool", "call"), _READS, ids=[name for name, _ in _READS])
async def test_a_server_without_the_tool_is_an_error(tool: str, call: Any) -> None:
    unknown = {"status": "error", "error": "unknown_tool", "message": f"Unknown tool: {tool}"}
    async with kagura_client_on(_handler(unknown, [])) as client:
        with pytest.raises(KaguraError, match="Unknown tool") as err:
            await call(client)
    assert err.value.code == "unknown_tool"


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool", "call"), _READS, ids=[name for name, _ in _READS])
async def test_list_drift_is_a_response_error(tool: str, call: Any) -> None:
    """A page without its rows is drift, never an empty page."""
    reply = {"status": "success", "count": 0, "has_more": False, "next_cursor": None}
    async with kagura_client_on(_handler(reply, [])) as client:
        with pytest.raises(KaguraResponseError) as err:
            await call(client)
    assert err.value.operation == tool


def test_measure_metrics_command(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _cli_client(
        monkeypatch,
        list_measurement_metrics=MeasurementMetricList.model_validate(METRICS_PAGE),
    )
    result = CliRunner().invoke(
        main,
        ["measure", "metrics", CTX, "--tags", "health, morning", "--tags-match", "all"]
        + ["--source-ref", SOURCE, "--limit", "2", "--cursor", CURSOR],
    )
    assert result.exit_code == 0, result.output
    client.list_measurement_metrics.assert_awaited_once_with(
        CTX,
        tags=["health", "morning"],
        tags_match="all",
        source_ref=SOURCE,
        limit=2,
        cursor=CURSOR,
    )
    printed = json.loads(result.output)
    assert printed["next_cursor"] == CURSOR
    assert printed["metrics"][0]["unit"] is None


def test_measure_list_command(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _cli_client(
        monkeypatch, list_measurements=MeasurementList.model_validate(OBSERVATIONS_PAGE)
    )
    args = ["measure", "list", CTX, "--metric", "weight", "--unit", "kg", "--unit-mode", "exact"]
    args += ["--start", "2026-12-01T00:00:00Z", "--end", "2026-12-31T00:00:00Z", "--limit", "10"]
    args += ["--tags", "health"]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    client.list_measurements.assert_awaited_once_with(
        CTX,
        metric="weight",
        unit="kg",
        unit_mode="exact",
        start="2026-12-01T00:00:00Z",
        end="2026-12-31T00:00:00Z",
        tags=["health"],
        tags_match=None,
        source_ref=None,
        limit=10,
        cursor=None,
    )
    assert json.loads(result.output)["measurements"][0]["id"] == OBS


@pytest.mark.parametrize(
    ("command", "method", "reply"),
    [
        ("metrics", "list_measurement_metrics", (MeasurementMetricList, METRICS_PAGE)),
        ("list", "list_measurements", (MeasurementList, OBSERVATIONS_PAGE)),
    ],
    ids=["metrics", "list"],
)
def test_measure_commands_take_every_parent_filter(
    monkeypatch: pytest.MonkeyPatch, command: str, method: str, reply: Any
) -> None:
    """Tags, their match mode and the source go to both lists; a blank cursor is the first page.

    The server refuses an empty cursor, so a script's ``--cursor "$cursor"``
    has to work before there is one.
    """
    # Built here, not in the parametrize list: a model made at import time
    # lives until interpreter exit.
    model, page = reply
    client = _cli_client(monkeypatch, **{method: model.model_validate(page)})
    args = ["measure", command, CTX, "--tags", "a,b", "--tags-match", "all"]
    args += ["--source-ref", "unknown", "--cursor", ""]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    kwargs = getattr(client, method).await_args.kwargs
    assert (kwargs["tags"], kwargs["tags_match"]) == (["a", "b"], "all")
    assert (kwargs["source_ref"], kwargs["cursor"]) == ("unknown", None)


@pytest.mark.parametrize("args", [["--limit", "0"], ["--limit", "101"], ["--unit-mode", "none"]])
def test_measure_list_refuses_a_bad_option(args: list[str]) -> None:
    result = CliRunner().invoke(main, ["measure", "list", CTX, *args])
    assert result.exit_code == 2


# ---------------------------------------------------------------------------
# Observations stored with a memory (#3345)
# ---------------------------------------------------------------------------

REMEMBERED: dict[str, Any] = {
    "status": "success",
    "memory_id": MEM,
    "scope": "working",
    "version": 1,
    "measurement_ids": [OBS],
}


@pytest.mark.asyncio
async def test_remember_sends_observations_and_the_key() -> None:
    sent: list[dict[str, Any]] = []
    given = [
        {"metric": "weight", "value": 71.2, "unit": "kg", "measured_at": datetime(2026, 12, 20, 7)},
        {"metric": "reps", "value": 12, "unit": None, "measured_at": None},
    ]
    before = [dict(entry) for entry in given]
    async with kagura_client_on(_handler(REMEMBERED, sent)) as client:
        reply = await client.remember(
            CTX, "Morning weigh-in", "scale", observations=given, idempotency_key=KEY
        )
    arguments = sent[0]["arguments"]
    assert arguments["observations"] == [
        {"metric": "weight", "value": 71.2, "unit": "kg", "measured_at": "2026-12-20T07:00:00"},
        {"metric": "reps", "value": 12},
    ]
    assert arguments["idempotency_key"] == KEY
    assert reply["measurement_ids"] == [OBS]
    assert "replayed" not in reply
    assert given == before


@pytest.mark.asyncio
async def test_a_replay_is_returned_as_sent() -> None:
    async with kagura_client_on(_handler({**REMEMBERED, "replayed": True}, [])) as client:
        reply = await client.remember(
            CTX, "s", "c", observations=[{"metric": "m", "value": 1}], idempotency_key=KEY
        )
    assert reply["replayed"] is True
    assert reply["measurement_ids"] == [OBS]


@pytest.mark.asyncio
async def test_a_plain_remember_sends_neither_argument() -> None:
    sent: list[dict[str, Any]] = []
    async with kagura_client_on(_handler(REMEMBERED, sent)) as client:
        await client.remember(CTX, "s", "c")
    assert not {"observations", "idempotency_key"} & sent[0]["arguments"].keys()


@pytest.mark.asyncio
async def test_the_server_judges_the_pairing_count_and_keys() -> None:
    """Observations without a key, none at all, and an unknown field go as given."""
    sent: list[dict[str, Any]] = []
    async with kagura_client_on(_handler(REMEMBERED, sent)) as client:
        await client.remember(CTX, "s", "c", observations=[])
        await client.remember(CTX, "s", "c", idempotency_key="")
        await client.remember(CTX, "s", "c", observations=[{"metric": "m", "value": 1, "x": 2}])
    assert [
        {k: v for k, v in call["arguments"].items() if k in ("observations", "idempotency_key")}
        for call in sent
    ] == [
        {"observations": []},
        {"idempotency_key": ""},
        {"observations": [{"metric": "m", "value": 1, "x": 2}]},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("observations", "error", "match"),
    [
        ({"metric": "m", "value": 1}, TypeError, "must be a list of dicts, got dict"),
        (["m=1"], TypeError, r"observations\[0\] must be a dict"),
        ([{"value": 1}], ValueError, r"observations\[0\]: metric must be"),
        ([{"metric": "m", "value": 1}, {"metric": "m"}], ValueError, r"observations\[1\]: value"),
        ([{"metric": "m", "value": float("nan")}], ValueError, "must be finite"),
        ([{"metric": "m", "value": 1, "unit": ""}], ValueError, r"observations\[0\]: unit must"),
    ],
)
async def test_observations_get_record_measurements_checks(
    observations: Any, error: type[Exception], match: str
) -> None:
    sent: list[dict[str, Any]] = []
    async with kagura_client_on(_handler(REMEMBERED, sent)) as client:
        with pytest.raises(error, match=match):
            await client.remember(CTX, "s", "c", observations=observations, idempotency_key=KEY)
    assert sent == []


@pytest.mark.asyncio
async def test_a_key_used_for_another_request_is_refused() -> None:
    refused = {
        "status": "error",
        "error": "idempotency_key_reused",
        "message": "idempotency_key was already used with a different request. Nothing was "
        "written; send a new key for a new memory.",
    }
    async with kagura_client_on(_handler(refused, [])) as client:
        with pytest.raises(KaguraError, match="already used") as err:
            await client.remember(
                CTX, "s", "c", observations=[{"metric": "m", "value": 1}], idempotency_key=KEY
            )
    assert err.value.code == "idempotency_key_reused"


@pytest.mark.asyncio
async def test_a_batch_item_with_observations_is_that_items_error() -> None:
    """``remember_batch`` has neither argument; the server refuses an item that carries one."""
    for name in ("observations", "idempotency_key"):
        assert name not in inspect.signature(KaguraClient.remember_batch).parameters
    rows = [
        {"index": 0, "status": "success", "memory_id": MEM},
        {
            "index": 1,
            "status": "error",
            "error": "invalid_argument",
            "message": "item does not accept idempotency_key (single remember only), "
            "observations (single remember only).",
        },
    ]
    reply = {"status": "partial", "results": rows, "count": 2, "succeeded": 1}
    reply |= {"candidates": 0, "failed": 1, "skipped": 0}
    item = {"summary": "Morning weigh-in", "content": "scale", "type": "note"}
    refused = {**item, "observations": [{"metric": "m", "value": 1}], "idempotency_key": KEY}
    async with kagura_client_on(_handler(reply, [])) as client:
        result = await client.remember_batch(CTX, [item, refused])
    assert result.results[1].error == "invalid_argument"


@pytest.mark.asyncio
async def test_a_merge_reports_the_observations_it_copied() -> None:
    """The reply passes through; a server before v0.225.0 sends no such count."""
    reply = {
        "status": "success",
        "message": "Merged 3 memories from source to target.",
        "merged": 3,
        "merged_observations": 7,
        "pending_embedding": 0,
        "source_id": CTX,
        "target_id": MEM,
        "delete_source": False,
    }
    async with kagura_client_on(_handler(reply, [])) as client:
        result = await client.merge_contexts(CTX, MEM)
    assert (result["merged"], result["merged_observations"]) == (3, 7)


def test_a_standalone_observation_has_no_memory() -> None:
    row = {k: v for k, v in OBSERVATIONS_PAGE["measurements"][0].items() if k != "memory_id"}
    page = MeasurementList.model_validate(
        {**OBSERVATIONS_PAGE, "measurements": [row, {**row, "memory_id": None}]}
    )
    assert [observation.memory_id for observation in page.measurements] == [None, None]


def test_remember_command_with_observations(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _cli_client(monkeypatch, remember=REMEMBERED)
    observations = [{"metric": "weight", "value": 71.2, "unit": "kg"}]
    args = ["remember", "-s", "Morning weigh-in", "--content", "scale"]
    args += ["--observations", json.dumps(observations), "--idempotency-key", KEY]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    kwargs = client.remember.await_args.kwargs
    assert kwargs["observations"] == observations
    assert kwargs["idempotency_key"] == KEY
    assert json.loads(result.output)["measurement_ids"] == [OBS]


def test_remember_command_without_observations_sends_neither(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _cli_client(monkeypatch, remember=REMEMBERED)
    result = CliRunner().invoke(main, ["remember", "-s", "s", "--content", "c"])
    assert result.exit_code == 0, result.output
    kwargs = client.remember.await_args.kwargs
    assert (kwargs["observations"], kwargs["idempotency_key"]) == (None, None)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("[{", "Invalid JSON for --observations"),
        ('{"metric": "m", "value": 1}', "must be a JSON array of objects"),
        ("[1]", "must be a JSON array of objects"),
    ],
)
def test_remember_command_refuses_bad_observations(value: str, message: str) -> None:
    args = ["remember", "-s", "s", "--content", "c", "--observations", value]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 2
    assert message in result.output


# ---------------------------------------------------------------------------
# Creation source (#3346)
# ---------------------------------------------------------------------------

ITEM: dict[str, Any] = {
    "id": MEM,
    "summary": "A memory",
    "type": "note",
    "scope": "working",
    "importance": 0.5,
    "created_at": "2026-12-20T07:00:00Z",
    "updated_at": "2026-12-20T07:00:00Z",
}


@pytest.mark.asyncio
async def test_list_memories_filters_by_source() -> None:
    urls: list[httpx.URL] = []

    def handle(request: httpx.Request) -> httpx.Response:
        urls.append(request.url)
        items = [{**ITEM, "source_ref": SOURCE}, {**ITEM, "source_ref": "unknown"}, ITEM]
        return httpx.Response(200, json={"memories": items, "total": 3, "has_more": False})

    async with kagura_client_on(handle) as client:
        page = await client.list_memories(CTX, source_ref=SOURCE)
        await client.list_memories(CTX)
    assert urls[0].path == "/api/v1/memory/list"
    assert urls[0].params["source_ref"] == SOURCE
    assert "source_ref" not in urls[1].params
    assert [item.source_ref for item in page.memories] == [SOURCE, "unknown", None]


@pytest.mark.asyncio
async def test_list_matching_passes_the_filter_and_the_field() -> None:
    sent: list[dict[str, Any]] = []
    row = {"memory_id": MEM, "summary": "A memory", "source_ref": "unknown"}
    reply = {"status": "success", "memories": [row], "count": 1, "total": 1, "has_more": False}
    async with kagura_client_on(_handler(reply, sent)) as client:
        page = await client.list_matching(CTX, filters={"source_ref": "unknown"})
    assert sent[0]["arguments"]["filters"] == {"source_ref": "unknown"}
    assert page.memories[0]["source_ref"] == "unknown"


@pytest.mark.asyncio
async def test_reference_returns_the_source_as_sent() -> None:
    reply = {"status": "success", "memory": {"memory_id": MEM, "source_ref": SOURCE}}
    async with kagura_client_on(_handler(reply, [])) as client:
        memory = (await client.reference(CTX, MEM))["memory"]
    assert memory["source_ref"] == SOURCE


@pytest.mark.asyncio
async def test_recall_refuses_a_source_filter() -> None:
    """``recall`` has no such argument, and one in ``filters`` is the server's refusal."""
    assert "source_ref" not in inspect.signature(KaguraClient.recall).parameters
    refused = {
        "status": "error",
        "error": "validation_error",
        "message": "source_ref is a filter of list; recall does not filter by source",
    }
    async with kagura_client_on(_handler(refused, [])) as client:
        with pytest.raises(KaguraError, match="recall does not filter") as err:
            await client.recall(CTX, "weigh-in", filters={"source_ref": SOURCE})
    assert err.value.code == "validation_error"


@pytest.mark.parametrize(
    ("args", "filters"),
    [
        (["--source-ref", SOURCE], {"source_ref": SOURCE}),
        (
            ["--source-ref", "unknown", "--filters", '{"type": "fact"}'],
            {"type": "fact", "source_ref": "unknown"},
        ),
        (["--source-ref", SOURCE, "--filters", f'{{"source_ref": "{SOURCE}"}}'], None),
    ],
)
def test_list_command_source_ref(
    monkeypatch: pytest.MonkeyPatch, args: list[str], filters: dict[str, Any] | None
) -> None:
    """``--source-ref`` is the ``source_ref`` filter; given twice is an error."""
    reply = {"status": "success", "memories": [], "count": 0, "total": 0, "has_more": False}
    client = _cli_client(monkeypatch, list_matching=ListMatchingResponse.model_validate(reply))
    result = CliRunner().invoke(main, ["list", *args])
    if filters is None:
        assert result.exit_code == 2
        assert "--source-ref" in result.output
        client.list_matching.assert_not_awaited()
        return
    assert result.exit_code == 0, result.output
    assert client.list_matching.await_args.kwargs["filters"] == filters


@pytest.mark.parametrize("blank", ["", " "], ids=["empty", "space"])
@pytest.mark.parametrize(
    ("command", "method"),
    [
        (["list"], "list_matching"),
        (["measure", "metrics", CTX], "list_measurement_metrics"),
        (["measure", "list", CTX], "list_measurements"),
    ],
    ids=["list", "measure-metrics", "measure-list"],
)
def test_a_blank_source_ref_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, command: list[str], method: str, blank: str
) -> None:
    """An unset shell variable must not turn a filtered list into an unfiltered one."""
    client = _cli_client(monkeypatch, **{method: None})
    result = CliRunner().invoke(main, [*command, "--source-ref", blank])
    assert result.exit_code == 2, result.output
    assert "--source-ref" in result.output
    assert "must not be empty" in result.output
    getattr(client, method).assert_not_awaited()


@pytest.mark.parametrize("blank", ["", " ", ","], ids=["empty", "space", "comma"])
@pytest.mark.parametrize(
    ("command", "method"),
    [("metrics", "list_measurement_metrics"), ("list", "list_measurements")],
    ids=["metrics", "list"],
)
def test_measure_tags_that_name_no_tag_are_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, command: str, method: str, blank: str
) -> None:
    client = _cli_client(monkeypatch, **{method: None})
    result = CliRunner().invoke(main, ["measure", command, CTX, "--tags", blank])
    assert result.exit_code == 2, result.output
    assert "--tags" in result.output
    assert "must name at least one tag" in result.output
    getattr(client, method).assert_not_awaited()


@pytest.mark.parametrize("blank", ["", " "], ids=["empty", "space"])
@pytest.mark.parametrize(
    ("option", "other"),
    [
        ("--observations", ["--idempotency-key", KEY]),
        ("--idempotency-key", ["--observations", '[{"metric": "m", "value": 1}]']),
    ],
    ids=["observations", "idempotency-key"],
)
def test_remember_command_refuses_a_blank_observation_option(
    monkeypatch: pytest.MonkeyPatch, option: str, other: list[str], blank: str
) -> None:
    """An unset shell variable must not store the memory without what it was given."""
    client = _cli_client(monkeypatch, remember=REMEMBERED)
    args = ["remember", "-s", "s", "--content", "c", *other, option, blank]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 2, result.output
    assert f"Invalid value for '{option}'" in result.output
    assert "must not be empty" in result.output
    client.remember.assert_not_awaited()


# ---------------------------------------------------------------------------
# Exports, docstrings and help
# ---------------------------------------------------------------------------


def test_new_models_are_exported() -> None:
    for name in (
        "MeasurementUnitMode",
        "MeasurementMetric",
        "MeasurementMetricList",
        "MeasurementObservation",
        "MeasurementList",
    ):
        assert name in kagura_memory.__all__


@pytest.mark.parametrize(
    ("obj", "terms"),
    [
        (KaguraClient.list_measurement_metrics, ["v0.225.0", "#3344", "never merged"]),
        (
            KaguraClient.list_measurements,
            [
                "v0.225.0",
                "#3344",
                "no default window",
                "same context and filters",
                "ISO 8601 only",
                "at most 50",
            ],
        ),
        (
            KaguraClient.remember,
            ["#3345", "``measurement_ids``", "``replayed: true``", "idempotency_key_reused"]
            + ["in the order given", "a new key", "some of those ids may be gone"],
        ),
        (KaguraClient.recall, ["``source_ref`` is no filter here"]),
        (KaguraClient.recall_series, ["#3345", "only while the caller can read that memory"]),
        (KaguraClient.merge_contexts, ["``merged_observations``", "v0.225.0", "a new write"]),
        (KaguraClient.remember_batch, ["refuses an item that carries one"]),
        (
            KaguraClient.reference,
            ['``memory["source_ref"]``', "#3346", '``"unknown"``', "``msrc_``"],
        ),
        (KaguraClient.list_matching, ["``source_ref``", "#3346", ":meth:`recall` refuses"]),
        (KaguraClient.list_memories, ["#3346", "**unfiltered** page", "``HTTP 422``"]),
        (MemoryListItem, ["``source_ref``", "v0.225.0", "grants nothing"]),
    ],
    ids=lambda v: getattr(v, "__qualname__", "terms"),
)
def test_docstrings_name_the_new_surface(obj: object, terms: list[str]) -> None:
    doc = " ".join((inspect.getdoc(obj) or "").split())
    missing = [term for term in terms if term not in doc]
    assert not missing, f"{getattr(obj, '__qualname__', obj)} docstring lacks {missing}"
