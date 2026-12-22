"""memory-cloud v0.212.0 to v0.214.0: origin, Sleep's experimental jobs, day windows.

**origin** (memory-cloud#3288, v0.214.0). ``recall`` rows, ``user_facts`` rows,
the recall rows of ``get_agent_bootstrap`` and ``reference``'s memory carry
``origin`` when the memory is not the caller's own manual write. Rows stay
dicts, so it passes through as sent. Values from ``services/memory_origin.py``.

**Sleep's experimental jobs** (memory-cloud#3245, v0.213.0; off by default).
``bootstrap``'s ``questions`` (``mcp_server/tools/_questions.py``),
``get_sleep_report``'s ``withheld`` and the ``lane_*`` / ``bundles_*``
rollback counters (``mcp_server/tools/sleep.py``), and what
``get_context_info`` says about the lane caps, the jobs and the bundles
(``mcp_server/tools/context.py``; the caps v0.212.0).

**Day windows** (memory-cloud#3246, v0.212.0). ``changes_since`` takes
``"<N>d"``, and a refused argument is named in the error envelope.

**Daily limit resets** (memory-cloud#3260, v0.213.0). The operation history's
``workspace`` target and the two extra keys of a daily-limit refusal.

Every new field is optional, read fail-open, and printed by the CLI only when
the server sent it.
"""

from __future__ import annotations

import inspect
import json
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from click.testing import CliRunner

import kagura_memory
from kagura_memory import (
    AgentBootstrapResponse,
    BootstrapResponse,
    ContextStats,
    KaguraClient,
    KaguraError,
    KaguraPartialRollbackError,
    KaguraQuotaError,
    MemoryRevision,
    OperationHistoryPage,
    RevisionsPage,
    RollbackResult,
    RollbackSummary,
    SearchConfig,
    ServerFeatures,
    SleepAction,
    SleepQuestion,
    SleepQuestions,
    SleepReportDetail,
    UserFactsLaneStats,
    WorkspaceClient,
)
from kagura_memory.cli import main
from kagura_memory.mcp_proxy import _build_parser
from tests.conftest import bootstrap_envelope_dict, kagura_client_on, sleep_report_detail_dict

CTX = "11111111-2222-3333-4444-555555555555"
WS = "11111111-2222-3333-4444-777777777777"
MEM = "aaaaaaaa-0000-0000-0000-000000000001"
REPORT = "bbbbbbbb-0000-0000-0000-000000000001"

ORIGINS = ["connector", "turns", "agent", "member", "unknown", "sleep"]
QUESTION = {
    "memory_id": MEM,
    "question": "Is this a lasting fact about you that should always be kept in mind?",
    "about": "Prefers the stairs to the lift",
    "expires_at": "2027-01-04T09:00:00Z",
}
QUESTIONS = {"provenance": "Sleep's questions about the user's own memories.", "items": [QUESTION]}
WITHHELD = {
    "lane_select_actions": 3,
    "reason": "own_credential_required",
    "help": "The lane picker's actions are shown and undone only with the person's own credential.",
}
COUNTERS = {
    "lane_picks_reversed": 1,
    "lane_picks_kept": 2,
    "lane_evictions_kept": 3,
    "lane_questions_withdrawn": 4,
    "lane_questions_kept": 5,
    "lane_answers_kept": 6,
    "bundles_reverted": 7,
    "bundles_kept": 8,
}
UNREADABLE: list[Any] = [None, "text", 42, ["a", "list"], {}]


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


async def _call(reply: dict[str, Any], method: str, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
    """Call ``method`` over a mocked transport; return (result, sent arguments)."""
    sent: list[dict[str, Any]] = []
    async with kagura_client_on(_handler(reply, sent)) as client:
        result = await getattr(client, method)(*args, **kwargs)
    return result, sent[-1]["arguments"]


def _invoke(reply: dict[str, Any], *args: str) -> tuple[Any, list[dict[str, Any]]]:
    """Run ``kagura <args>`` with a real client over a mocked transport."""
    sent: list[dict[str, Any]] = []
    transport = httpx.MockTransport(_handler(reply, sent))

    def make(**_: Any) -> KaguraClient:
        client = KaguraClient(api_key="test", mcp_url="https://test.com/mcp")
        client._client = httpx.AsyncClient(transport=transport)
        return client

    config = {"api_key": "key", "mcp_url": "https://test.com/mcp", "context_id": CTX}
    with (
        patch("kagura_memory.cli.load_config", return_value=config),
        patch("kagura_memory.cli.KaguraClient", side_effect=make),
    ):
        result = CliRunner().invoke(main, list(args))
    return result, sent


# ---------------------------------------------------------------------------
# origin (#3288)
# ---------------------------------------------------------------------------


def _recall_reply(**extra: Any) -> dict[str, Any]:
    rows = [{"memory_id": f"m{i}", "summary": o, "origin": o} for i, o in enumerate(ORIGINS)]
    rows.append({"memory_id": "own", "summary": "mine"})
    rows.append({"memory_id": "new", "summary": "newer", "origin": "a_newer_value"})
    return {
        "confidence": {"level": "high"},
        "status": "success",
        "results": rows,
        "count": len(rows),
        **extra,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("verbosity", [None, "compact", "minimal", "full"])
async def test_recall_rows_carry_origin_as_sent(verbosity: Any) -> None:
    facts = [{"memory_id": "f1", "summary": "fact", "origin": "member"}]
    reply = _recall_reply(user_facts=facts)
    result, _ = await _call(reply, "recall", query="q", context_id=CTX, verbosity=verbosity)
    assert result == reply
    assert [row.get("origin") for row in result["results"]] == [*ORIGINS, None, "a_newer_value"]
    assert "origin" not in result["results"][-2]


@pytest.mark.asyncio
@pytest.mark.parametrize("sent", [{"origin": "agent"}, {}], ids=["agent", "absent"])
async def test_reference_memory_carries_origin_as_sent(sent: dict[str, str]) -> None:
    memory = {"memory_id": MEM, "summary": "s", "content": "c", **sent}
    result, _ = await _call({"status": "success", "memory": memory}, "reference", CTX, MEM)
    assert result["memory"] == memory


def test_agent_bootstrap_recall_rows_carry_origin() -> None:
    rows = [{"memory_id": MEM, "summary": "s", "origin": "connector"}]
    envelope = bootstrap_envelope_dict()
    envelope["components"] = {"recall": {"status": "ok", "results": rows}}
    parsed = AgentBootstrapResponse.model_validate(envelope)
    assert parsed.components["recall"]["results"] == rows


def test_cli_recall_and_reference_print_origin() -> None:
    result, _ = _invoke(_recall_reply(), "recall", "q")
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["results"][0]["origin"] == "connector"
    memory = {"memory_id": MEM, "summary": "s", "origin": "sleep"}
    result, _ = _invoke({"status": "success", "memory": memory}, "reference", "-m", MEM)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["memory"]["origin"] == "sleep"


# ---------------------------------------------------------------------------
# recall: user_facts_truncated and topic_bundles (#3245)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_recall_passes_a_long_lane_and_a_topic_bundle_through() -> None:
    facts = [{"memory_id": f"f{i}", "summary": f"fact {i}"} for i in range(5)]
    bundle = {"bundle_id": "b1", "type": "topic_bundle", "derived": True, "items": []}
    reply = _recall_reply(user_facts=facts, user_facts_truncated=True, topic_bundles=[bundle])
    result, _ = await _call(reply, "recall", query="q", context_id=CTX)
    assert len(result["user_facts"]) == 5
    assert result["user_facts_truncated"] is True
    assert result["topic_bundles"] == [bundle]


@pytest.mark.parametrize(
    ("extra", "line"),
    [
        ({}, "user facts (1, not in results):"),
        (
            {"user_facts_truncated": True},
            "user facts (1, not in results; more left out to fit --max-chars):",
        ),
    ],
    ids=["whole", "truncated"],
)
def test_cli_recall_footer_says_when_facts_were_left_out(extra: dict[str, Any], line: str) -> None:
    reply = _recall_reply(user_facts=[{"memory_id": "f1", "summary": "fact"}], **extra)
    result, _ = _invoke(reply, "recall", "q")
    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines()[0] == line
    assert json.loads(result.stdout).get("user_facts_truncated") == extra.get(
        "user_facts_truncated"
    )


# ---------------------------------------------------------------------------
# bootstrap: questions (#3245)
# ---------------------------------------------------------------------------


def _bootstrap_reply(**extra: Any) -> dict[str, Any]:
    return {
        "status": "success",
        "degraded": False,
        "context": {"id": CTX, "name": "dev"},
        "components": {"pinned": {"status": "ok", "memories": []}},
        **extra,
    }


@pytest.mark.asyncio
async def test_bootstrap_reads_questions() -> None:
    result, _ = await _call(_bootstrap_reply(questions=QUESTIONS), "bootstrap", CTX)
    assert isinstance(result.questions, SleepQuestions)
    assert result.questions.provenance == QUESTIONS["provenance"]
    (question,) = result.questions.items
    assert isinstance(question, SleepQuestion)
    assert question.memory_id == MEM
    assert question.question == QUESTION["question"]
    assert question.about == QUESTION["about"]
    assert question.expires_at == datetime(2027, 1, 4, 9, tzinfo=UTC)


def test_bootstrap_without_questions_reads_none() -> None:
    assert BootstrapResponse.model_validate(_bootstrap_reply()).questions is None


@pytest.mark.parametrize(
    "bad", [*UNREADABLE, {"items": []}, {"items": "x"}, {"items": [{"about": "no question"}]}]
)
def test_bootstrap_reads_unreadable_questions_as_none(bad: Any) -> None:
    parsed = BootstrapResponse.model_validate(_bootstrap_reply(questions=bad))
    assert parsed.questions is None
    assert parsed.components.pinned is not None


def test_a_question_survives_unreadable_side_fields() -> None:
    """The delivery is already counted, so only ``question`` is required."""
    block = {
        "provenance": 7,
        "items": [
            {"question": "Q1", "memory_id": 1, "about": ["x"], "expires_at": "soon", "new": 1},
            {"question": None, "memory_id": MEM},
            "not an object",
            {"question": "Q2"},
        ],
    }
    parsed = BootstrapResponse.model_validate(_bootstrap_reply(questions=block)).questions
    assert parsed is not None
    assert parsed.provenance is None
    assert [item.question for item in parsed.items] == ["Q1", "Q2"]
    first = parsed.items[0]
    assert (first.memory_id, first.about, first.expires_at) == (None, None, None)


def test_cli_bootstrap_prints_questions_only_when_sent() -> None:
    result, _ = _invoke(_bootstrap_reply(questions=QUESTIONS), "bootstrap")
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["questions"] == QUESTIONS
    for reply in (_bootstrap_reply(), _bootstrap_reply(questions="unreadable")):
        result, _ = _invoke(reply, "bootstrap")
        assert result.exit_code == 0, result.output
        printed = json.loads(result.stdout)
        assert "questions" not in printed
        assert printed["notices"] is None  # the older field keeps its null
        config = printed["context"]["search_config"]
        assert not {"user_facts_lane_rows", "user_facts_lane_chars", "sleep_jobs"} & set(config)
        assert "user_facts_lane" in config


# ---------------------------------------------------------------------------
# get_context_info: lane caps, sleep_jobs, stats (#3245)
# ---------------------------------------------------------------------------

LANE_STATS = {
    "rows": 9,
    "chars": 1200,
    "fact_rows": 6,
    "marked_rows": 3,
    "max_rows": 8,
    "max_chars": 4000,
    "over_cap": True,
    "picked": 2,
    "confirmed": 1,
    "questions_open": 1,
}


def _context_info(config: dict[str, Any], stats: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": "success",
        "context": {"id": CTX, "name": "dev", "search_config": {"use_rerank": False, **config}},
        "workspace": {"id": WS, "name": "Main"},
        "stats": {"total_memories": 12, **stats},
        "instructions": "",
    }


@pytest.mark.asyncio
async def test_get_context_info_reads_the_lane_and_the_jobs() -> None:
    jobs = {"sleep_lane_picker": "on", "sleep_topic_bundles": "a_newer_state"}
    reply = _context_info(
        {"user_facts_lane_rows": 8, "user_facts_lane_chars": 4000, "sleep_jobs": jobs},
        {"user_facts_lane": {**LANE_STATS, "new": 1}, "topic_bundles": 4, "topic_bundles_stale": 0},
    )
    info, _ = await _call(reply, "get_context_info", CTX)
    config = info.context.search_config
    assert (config.user_facts_lane_rows, config.user_facts_lane_chars) == (8, 4000)
    assert config.sleep_jobs == jobs
    lane = info.stats.user_facts_lane
    assert isinstance(lane, UserFactsLaneStats)
    assert lane.model_dump() == {**LANE_STATS, "new": 1}
    assert (info.stats.topic_bundles, info.stats.topic_bundles_stale) == (4, 0)


@pytest.mark.asyncio
async def test_get_context_info_from_an_older_server() -> None:
    info, _ = await _call(_context_info({}, {}), "get_context_info", CTX)
    config, stats = info.context.search_config, info.stats
    assert config.user_facts_lane_rows is config.user_facts_lane_chars is config.sleep_jobs is None
    assert stats.user_facts_lane is stats.topic_bundles is stats.topic_bundles_stale is None


@pytest.mark.parametrize("bad", [None, "text", ["a", "list"], {"k": {}}])
def test_unreadable_context_fields_read_as_none(bad: Any) -> None:
    names = ("user_facts_lane_rows", "user_facts_lane_chars", "sleep_jobs")
    config = SearchConfig.model_validate({"use_rerank": True, **dict.fromkeys(names, bad)})
    assert config.use_rerank is True
    assert [getattr(config, name) for name in names] == [None] * 3
    stats = ContextStats.model_validate(
        {"total_memories": 1, "topic_bundles": bad, "topic_bundles_stale": bad}
    )
    assert stats.topic_bundles is stats.topic_bundles_stale is None


def test_an_unreadable_job_state_drops_only_that_job() -> None:
    config = SearchConfig.model_validate({"sleep_jobs": {"a": "on", "b": None, "c": 1}})
    assert config.sleep_jobs == {"a": "on"}


def test_unreadable_lane_stats_do_not_fail_the_stats() -> None:
    parsed = ContextStats.model_validate({"total_memories": 1, "user_facts_lane": "text"})
    assert parsed.user_facts_lane is None
    lane = UserFactsLaneStats.model_validate({"rows": 3, "chars": "many", "over_cap": "perhaps"})
    assert (lane.rows, lane.chars, lane.over_cap) == (3, None, False)


# ---------------------------------------------------------------------------
# get_sleep_report: withheld (#3245)
# ---------------------------------------------------------------------------


def _report_reply(**extra: Any) -> dict[str, Any]:
    return {
        "status": "success",
        "report": sleep_report_detail_dict(REPORT),
        "actions": [],
        "action_count": 0,
        "actions_has_more": False,
        "actions_next_cursor": None,
        **extra,
    }


@pytest.mark.asyncio
async def test_get_sleep_report_reads_withheld() -> None:
    detail, _ = await _call(_report_reply(withheld=WITHHELD), "get_sleep_report", CTX, REPORT)
    assert detail.withheld == WITHHELD
    detail, _ = await _call(_report_reply(), "get_sleep_report", CTX, REPORT)
    assert detail.withheld is None


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [None, "text", 42, ["a"]])
async def test_get_sleep_report_reads_an_unreadable_withheld_as_none(bad: Any) -> None:
    detail, _ = await _call(_report_reply(withheld=bad), "get_sleep_report", CTX, REPORT)
    assert detail.withheld is None
    assert detail.report_id == REPORT


def test_cli_sleep_report_prints_withheld_only_when_sent() -> None:
    result, _ = _invoke(_report_reply(withheld=WITHHELD), "sleep", "report", CTX, REPORT)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["withheld"] == WITHHELD
    result, _ = _invoke(_report_reply(), "sleep", "report", CTX, REPORT)
    assert result.exit_code == 0, result.output
    assert "withheld" not in json.loads(result.stdout)


@pytest.mark.parametrize(
    ("types", "blobs", "has_more", "note"),
    [
        ([], {}, False, ""),
        (["merge"], {}, True, ""),
        # Nothing of these is undone, and a complete page needs no blob.
        (["lane_evict", "bundle_drop"], {}, False, ""),
        ([], {"importance_result": {"lane_select": {}}}, False, ""),
        (["lane_pick"], {}, False, "lane picks or questions"),
        (["lane_ask", "bundle_write"], {}, False, "lane picks or questions and topic bundles"),
        ([], {"importance_result": {"lane_select": {}}}, True, "lane picks or questions"),
        ([], {"consolidation_result": {"topic_bundle": {}}}, True, "topic bundles"),
    ],
)
def test_cli_rollback_prompt_names_the_experimental_work_of_the_run_only(
    types: list[str], blobs: dict[str, Any], has_more: bool, note: str
) -> None:
    reply = _report_reply(
        report=sleep_report_detail_dict(REPORT, **blobs),
        actions=[{"id": str(i), "phase": "p", "action_type": t} for i, t in enumerate(types)],
        actions_has_more=has_more,
    )
    result, sent = _invoke(reply, "sleep", "rollback", CTX, REPORT)  # no input: aborts
    assert result.exit_code == 1
    assert len(sent) == 1  # the report only
    assert "promotions, and archives." in result.output
    if note:
        assert f"archives. It also undoes any {note} of the run." in result.output
    else:
        assert "It also undoes" not in result.output


# ---------------------------------------------------------------------------
# rollback_sleep_run: counters and own_credential_required (#3245)
# ---------------------------------------------------------------------------


def _rollback_reply(summary: dict[str, Any]) -> dict[str, Any]:
    return {"status": "rolled_back", "report_id": REPORT, "rollback_summary": summary}


def _partial_reply(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": "error",
        "error": "partial_rollback",
        "message": "1 step failed",
        "report_id": REPORT,
        "rollback_summary": {**summary, "errors": ["merge x"]},
    }


@pytest.mark.asyncio
async def test_rollback_reads_the_new_counters() -> None:
    result, _ = await _call(_rollback_reply(COUNTERS), "rollback_sleep_run", CTX, REPORT)
    assert isinstance(result, RollbackResult)
    assert {name: getattr(result.rollback_summary, name) for name in COUNTERS} == COUNTERS


@pytest.mark.asyncio
async def test_partial_rollback_error_carries_the_new_counters() -> None:
    with pytest.raises(KaguraPartialRollbackError) as caught:
        await _call(_partial_reply(COUNTERS), "rollback_sleep_run", CTX, REPORT)
    summary = caught.value.summary
    assert summary is not None and summary.errors == ["merge x"]
    assert {name: getattr(summary, name) for name in COUNTERS} == COUNTERS


@pytest.mark.parametrize("bad", ["many", None, [1]])
def test_unreadable_counters_read_zero(bad: Any) -> None:
    summary = RollbackSummary.model_validate({"edges_deleted": 2, **dict.fromkeys(COUNTERS, bad)})
    assert summary.edges_deleted == 2
    assert {getattr(summary, name) for name in COUNTERS} == {0}
    assert {getattr(RollbackSummary(), name) for name in COUNTERS} == {0}


@pytest.mark.parametrize("make", [_rollback_reply, _partial_reply], ids=["whole", "partial"])
def test_cli_rollback_prints_a_counter_only_when_sent(make: Any) -> None:
    reply = make({"edges_deleted": 2, "lane_picks_kept": 0, "bundles_reverted": 1})
    result, _ = _invoke(reply, "sleep", "rollback", CTX, REPORT, "-y")
    assert result.exit_code == (0 if make is _rollback_reply else 1), result.output
    printed = json.loads(result.stdout)["rollback_summary"]
    assert {name: printed[name] for name in COUNTERS if name in printed} == {
        "lane_picks_kept": 0,
        "bundles_reverted": 1,
    }
    assert printed["supersede_links_kept"] == 0  # the older counters stay


@pytest.mark.asyncio
async def test_rollback_needs_the_persons_own_credential() -> None:
    refusal = {
        "status": "error",
        "error": "permission_denied",
        "message": "Nothing was changed.",
        "reason": "own_credential_required",
        "help": "Call rollback_sleep_run with your own account or your own API key.",
    }
    with pytest.raises(KaguraError) as caught:
        await _call(refusal, "rollback_sleep_run", CTX, REPORT)
    assert caught.value.code == "permission_denied"
    assert caught.value.details["reason"] == "own_credential_required"
    assert caught.value.help == refusal["help"]


# ---------------------------------------------------------------------------
# Sleep's action types and the revision log (#3245)
# ---------------------------------------------------------------------------


def test_sleep_action_types_and_revision_writer_parse() -> None:
    for phase, kind in (
        ("lane_select", "lane_pick"),
        ("lane_select", "lane_evict"),
        ("lane_select", "lane_ask"),
        ("topic_bundle", "bundle_write"),
        ("topic_bundle", "bundle_drop"),
    ):
        action = SleepAction.model_validate({"id": "1", "phase": phase, "action_type": kind})
        assert (action.phase, action.action_type) == (phase, kind)
    revision = MemoryRevision.model_validate(
        {
            "version": 2,
            "kind": "updated",
            "at": "2026-12-21T00:00:00Z",
            "changed_fields": ["type"],
            "writer": "sleep",
            "by_you": False,
        }
    )
    assert revision.writer == "sleep"


# ---------------------------------------------------------------------------
# changes_since: "<N>d" (#3246)
# ---------------------------------------------------------------------------

CHANGES = {"status": "success", "changes": [], "count": 0, "has_more": False}


@pytest.mark.asyncio
async def test_changes_since_sends_a_day_window_verbatim() -> None:
    resolved = {"since": "2026-12-15T09:00:00Z", "until": "2026-12-21T09:00:00Z"}
    result, sent = await _call({**CHANGES, **resolved}, "changes_since", CTX, "7d", until="1D")
    assert sent == {"context_id": CTX, "since": "7d", "until": "1D"}
    assert result.since == datetime(2026, 12, 15, 9, tzinfo=UTC)
    _, sent = await _call(CHANGES, "changes_since", CTX, "7d", until="1d", cursor="c1")
    assert sent == {"context_id": CTX, "since": "7d", "until": "1d", "cursor": "c1"}


def test_cli_changes_sends_a_day_window_verbatim() -> None:
    result, sent = _invoke(CHANGES, "changes", "7d", "--until", "1d")
    assert result.exit_code == 0, result.output
    assert sent[-1]["arguments"] == {"context_id": CTX, "since": "7d", "until": "1d"}


@pytest.mark.asyncio
async def test_a_refused_date_names_the_argument_and_an_example() -> None:
    refusal = {
        "status": "error",
        "error": "validation_error",
        "message": "since must be ISO 8601 or '<N>d'",
        "argument": "since",
        "example": 'changes_since(..., since="7d")',
    }
    with pytest.raises(KaguraError) as caught:
        await _call(refusal, "changes_since", CTX, "7h")
    assert caught.value.code == "validation_error"
    assert caught.value.details == {"argument": "since", "example": refusal["example"]}


# ---------------------------------------------------------------------------
# Daily limit resets (#3260) and the system info flag
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_daily_limit_refusal_keeps_the_reset_fields() -> None:
    refusal = {
        "status": "error",
        "error": "quota_exceeded",
        "message": "Daily limit reached",
        "gate": "quota",
        "quota_type": "memories_per_day",
        "limit": 100,
        "used_today": 100,
        "resets_left": 2,
        "reset_hint": "2 daily limit reset(s) left",
    }
    with pytest.raises(KaguraQuotaError) as caught:
        await _call(refusal, "remember", CTX, summary="s", content="c")
    assert caught.value.details["resets_left"] == 2
    assert caught.value.details["reset_hint"] == refusal["reset_hint"]


@pytest.mark.asyncio
async def test_operation_history_filters_on_the_workspace_target() -> None:
    client = WorkspaceClient.from_web_session(
        base_url="https://test.com", session_cookie="cookie-value"
    )
    page = {"items": [], "total": 0, "next_cursor": None, "retention_days": 90}
    reply = httpx.Response(200, json={**page, "offers_daily_limit_resets": True})
    async with client:
        with patch.object(client, "_request", new=AsyncMock(return_value=reply)) as request:
            result = await client.list_operation_history(
                WS, target_type="workspace", operation="workspace.daily_limit_reset"
            )
    assert request.call_args.kwargs["params"] == {
        "target_type": "workspace",
        "operation": "workspace.daily_limit_reset",
    }
    assert result.offers_daily_limit_resets is True
    assert OperationHistoryPage.model_validate(page).offers_daily_limit_resets is False


@pytest.mark.parametrize(
    ("sent", "expected"),
    [({"sleep_experimental_jobs": True}, True), ({}, False), ({"sleep_experimental_jobs": {}}, 0)],
    ids=["on", "older-server", "unreadable"],
)
def test_server_features_read_the_sleep_jobs_flag(sent: dict[str, Any], expected: bool) -> None:
    features = ServerFeatures.model_validate({"byok": True, **sent})
    assert features.sleep_experimental_jobs == expected
    assert features.byok is True


# ---------------------------------------------------------------------------
# Exports, docstrings and help
# ---------------------------------------------------------------------------


def test_new_models_are_exported() -> None:
    for name in ("SleepQuestion", "SleepQuestions", "UserFactsLaneStats"):
        assert name in kagura_memory.__all__


@pytest.mark.parametrize(
    ("obj", "terms"),
    [
        (
            KaguraClient.recall,
            [
                "``origin``",
                *(f"``{origin}``" for origin in ORIGINS),
                "v0.214.0",
                "#3288",
                "names no user",
                "``user_facts_truncated``",
                "``topic_bundles``",
                "1-20",
                "a quarter of ``max_chars``",
            ],
        ),
        (KaguraClient.reference, ['``memory["origin"]``', "v0.214.0"]),
        (AgentBootstrapResponse, ["``origin``", "v0.214.0"]),
        (KaguraClient.bootstrap, ["``questions``", "never answer for them", "``lane_questions``"]),
        (BootstrapResponse, ["``questions``", "v0.213.0", "never answer for them"]),
        (SleepQuestions, ["never answer for", "``lane_questions``", "web UI"]),
        (KaguraClient.changes_since, ['``"<N>d"``', "v0.212.0", "#3246", '``"999d"``']),
        (KaguraClient.rollback_session, ['``"<N>d"``']),
        (KaguraClient.rollback_sleep_run, ["own_credential_required", "v0.213.0"]),
        (KaguraClient.update_search_config, ["``user_facts_lane_rows``", "not arguments"]),
        (SearchConfig, ["``deployment_off``", "v0.212.0", "v0.213.0"]),
        (SleepAction, ["``lane_pick``", "``bundle_write``", "``topic_bundle``"]),
        (SleepReportDetail, ["``withheld``", "can be 0", "``consolidation_result``"]),
        (RollbackSummary, ["``lane_answers_kept``", "v0.213.0"]),
        (MemoryRevision, ["``sleep``", "v0.213.0"]),
        (RevisionsPage, ["``sleep``"]),
        (
            KaguraError,
            [
                '``details.get("argument")``',
                '``details.get("example")``',
                "Others carry neither",
                "v0.212.0",
            ],
        ),
        (KaguraQuotaError, ['``details["resets_left"]``', "v0.213.0"]),
        (WorkspaceClient.list_operation_history, ["``workspace.daily_limit_reset``", "v0.213.0"]),
    ],
    ids=lambda v: getattr(v, "__qualname__", "terms"),
)
def test_docstrings_name_the_new_surface(obj: object, terms: list[str]) -> None:
    doc = " ".join((inspect.getdoc(obj) or "").split())
    missing = [term for term in terms if term not in doc]
    assert not missing, f"{getattr(obj, '__qualname__', obj)} docstring lacks {missing}"


@pytest.mark.parametrize(
    ("command", "terms"),
    [
        (["changes"], ["'<N>d'", "v0.212.0", "kagura changes 7d --until 1d"]),
        (["recall"], ["origin says whose record", "v0.214.0"]),
        (["bootstrap"], ["Sleep's questions", "v0.213.0"]),
        (["setup", "claude"], ["none of Sleep's questions", "every tool (75)"]),
        (["setup", "codex"], ["none of Sleep's questions", "every tool (75)"]),
        (["sleep", "report"], ["withheld"]),
        (["sleep", "rollback"], ["topic bundles", "your own credential"]),
    ],
    ids=lambda v: " ".join(v) if len(v) < 3 else "terms",
)
def test_cli_help_names_the_new_surface(command: list[str], terms: list[str]) -> None:
    result = CliRunner().invoke(main, [*command, "--help"], terminal_width=400)
    assert result.exit_code == 0, result.output
    text = " ".join(result.output.split())
    missing = [term for term in terms if term not in text]
    assert not missing, f"{command} --help lacks {missing}"


def test_proxy_help_names_the_new_surface() -> None:
    text = " ".join(_build_parser().format_help().split())
    assert "none of Sleep's questions" in text and "every tool (75)" in text
