"""memory-cloud v0.211.0: by-id writes name the memory's own context.

**forget ``context_mismatch``** (memory-cloud#3235). A by-id ``forget``
deletes the memory wherever it is; the call's ``context_id`` (passed or
defaulted) does not filter it. When the deleted memory's context is not the
call's, the reply adds ``context_mismatch {call_context_id,
call_context_name}`` naming the call's context: in the single form at the top
level next to ``context_name``; with ``memory_ids`` on each such ``deleted``
row only, never on a ``skipped`` / ``error`` row and never at the batch top
level. Shaped like v0.211.0's ``mcp_server/tools/memory.py::
_context_mismatch_field`` in ``handle_forget`` and ``_handle_forget_many``.

**update_memory context** (memory-cloud#3237). The in-place form
(``memory_id``) names the edited memory's own context in ``context_id`` /
``context_name`` / ``context_display_name`` / ``context_is_private`` /
``context_is_locked``; when its name cannot be read after the commit,
``context_id`` stays and the name and flags are ``null``. The upsert form
(``external_id``) keeps the call's context. Shaped like
``_edited_memory_context``.

The history event of a by-id forget is recorded under the memory's own
context (memory-cloud#3236, server only), and the recall guide explains
``also_current``, ``folded``, equal scores and ``target_superseded_by``
(memory-cloud#3234, docs only).
"""

from __future__ import annotations

import inspect
import json
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from click.testing import CliRunner
from pydantic import ValidationError

from kagura_memory import (
    ForgetBatchResult,
    ForgetContextMismatch,
    ForgetIdResult,
    KaguraClient,
    models,
)
from kagura_memory.cli import main
from kagura_memory.exceptions import KaguraResponseError

CTX = "11111111-2222-3333-4444-555555555555"
OTHER_CTX = "11111111-2222-3333-4444-666666666666"
MEM_A = "aaaaaaaa-0000-0000-0000-000000000001"
MEM_B = "aaaaaaaa-0000-0000-0000-000000000002"
MEM_C = "aaaaaaaa-0000-0000-0000-000000000003"

FORGET_HELP = (
    "restore_memory(memory_id) brings a deleted memory back until the purge (default 30 days), "
    "without its graph edges."
)
MISMATCH = {"call_context_id": CTX, "call_context_name": "dev"}


def _client() -> KaguraClient:
    client = KaguraClient(api_key="test", mcp_url="https://test.com/mcp")
    client._session_id = "pre-set-session"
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


def _batch_reply(rows: list[dict[str, Any]], **top: Any) -> dict[str, Any]:
    deleted = [r["memory_id"] for r in rows if r["status"] == "deleted"]
    return {
        "status": "success",
        "deleted_count": len(deleted),
        "memory_ids": deleted,
        "results": rows,
        "count": len(rows),
        "succeeded": len(deleted),
        "skipped": sum(r["status"] == "skipped" for r in rows),
        "failed": sum(r["status"] == "error" for r in rows),
        "help": FORGET_HELP,
        **top,
    }


# ---------------------------------------------------------------------------
# forget: context_mismatch (#3235)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_forget_single_form_passes_context_mismatch_through():
    """The single form stays a dict: ``context_mismatch`` sits next to ``context_name``."""
    reply = {
        "status": "success",
        "deleted_count": 1,
        "memory_ids": [MEM_A],
        "help": FORGET_HELP,
        "context_id": OTHER_CTX,
        "context_name": "notes",
        "context_mismatch": MISMATCH,
    }
    result, (_, arguments) = await _call(reply, "forget", CTX, memory_id=MEM_A)
    assert arguments == {"context_id": CTX, "memory_id": MEM_A}
    assert result == reply
    assert ForgetContextMismatch.model_validate(result["context_mismatch"]).call_context_id == CTX


@pytest.mark.asyncio
async def test_forget_single_form_same_context_has_no_mismatch():
    reply = {
        "status": "success",
        "deleted_count": 1,
        "memory_ids": [MEM_A],
        "context_id": CTX,
        "context_name": "dev",
    }
    result, _ = await _call(reply, "forget", CTX, memory_id=MEM_A)
    assert "context_mismatch" not in result


@pytest.mark.asyncio
async def test_forget_ids_mismatch_only_on_deleted_rows_from_another_context():
    reply = _batch_reply(
        [
            {
                "memory_id": MEM_A,
                "status": "deleted",
                "context_id": OTHER_CTX,
                "context_name": "notes",
                "context_mismatch": MISMATCH,
            },
            {"memory_id": MEM_B, "status": "deleted", "context_id": CTX, "context_name": "dev"},
            {"memory_id": MEM_C, "status": "skipped"},
        ],
        context_id=None,
        context_name=None,
    )
    result, _ = await _call(reply, "forget", CTX, memory_ids=[MEM_A, MEM_B, MEM_C])
    assert isinstance(result, ForgetBatchResult)
    mismatched, same, skipped = result.results
    assert isinstance(mismatched.context_mismatch, ForgetContextMismatch)
    assert mismatched.context_mismatch.call_context_id == CTX
    assert mismatched.context_mismatch.call_context_name == "dev"
    assert (mismatched.context_id, mismatched.context_name) == (OTHER_CTX, "notes")
    assert same.context_mismatch is None
    assert skipped.context_mismatch is None


def test_forget_batch_has_no_top_level_mismatch():
    """The field is a row field only: a top-level one is not read."""
    batch = ForgetBatchResult.model_validate(
        _batch_reply(
            [{"memory_id": MEM_A, "status": "deleted", "context_id": OTHER_CTX}],
            context_id=OTHER_CTX,
            context_name="notes",
            context_mismatch=MISMATCH,
        )
    )
    assert "context_mismatch" not in ForgetBatchResult.model_fields
    assert not hasattr(batch, "context_mismatch")
    assert "context_mismatch" not in batch.model_dump()


def test_forget_context_mismatch_tolerates_a_null_name_and_new_keys():
    mismatch = ForgetContextMismatch.model_validate(
        {"call_context_id": CTX, "call_context_name": None, "call_context_display_name": "Dev"}
    )
    assert mismatch.call_context_name is None
    assert mismatch.model_extra == {"call_context_display_name": "Dev"}


def test_forget_row_from_an_older_server_reads_no_mismatch():
    row = ForgetIdResult.model_validate(
        {"memory_id": MEM_A, "status": "deleted", "context_id": OTHER_CTX, "context_name": "n"}
    )
    assert row.context_mismatch is None


@pytest.mark.parametrize("bad", [{"call_context_name": "dev"}, "not-an-object"])
def test_forget_context_mismatch_without_its_id_is_unreadable(bad):
    with pytest.raises(ValidationError):
        ForgetIdResult.model_validate(
            {"memory_id": MEM_A, "status": "deleted", "context_mismatch": bad}
        )


@pytest.mark.asyncio
async def test_forget_ids_reply_with_an_unreadable_mismatch_is_a_response_error():
    reply = _batch_reply(
        [{"memory_id": MEM_A, "status": "deleted", "context_mismatch": {"call_context_name": "x"}}]
    )
    with pytest.raises(KaguraResponseError):
        await _call(reply, "forget", CTX, memory_ids=[MEM_A])


def test_forget_context_mismatch_is_exported():
    import kagura_memory

    assert "ForgetContextMismatch" in kagura_memory.__all__
    assert models.ForgetContextMismatch is ForgetContextMismatch


# ---------------------------------------------------------------------------
# kagura forget prints the field
# ---------------------------------------------------------------------------


def _invoke(*args: str, **replies: Any) -> tuple[Any, AsyncMock]:
    """Run ``kagura <args>`` with a mocked client; the config names a default context."""
    client = AsyncMock()
    for method, reply in replies.items():
        getattr(client, method).return_value = reply
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=None)
    config = {"api_key": "key", "mcp_url": "https://test.com/mcp", "context_id": CTX}
    with (
        patch("kagura_memory.cli.load_config", return_value=config),
        patch("kagura_memory.cli.KaguraClient", return_value=client),
    ):
        result = CliRunner().invoke(main, list(args))
    return result, client


def test_cli_forget_prints_the_single_form_mismatch():
    reply = {
        "status": "success",
        "deleted_count": 1,
        "memory_ids": [MEM_A],
        "context_id": OTHER_CTX,
        "context_name": "notes",
        "context_mismatch": MISMATCH,
    }
    result, client = _invoke("forget", "-m", MEM_A, forget=reply)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["context_mismatch"] == MISMATCH
    assert client.forget.call_args.kwargs["context_id"] == CTX


def test_cli_forget_ids_prints_each_rows_mismatch():
    reply = ForgetBatchResult.model_validate(
        _batch_reply(
            [
                {
                    "memory_id": MEM_A,
                    "status": "deleted",
                    "context_id": OTHER_CTX,
                    "context_name": "notes",
                    "context_mismatch": MISMATCH,
                },
                {"memory_id": MEM_B, "status": "skipped"},
            ],
            context_id=OTHER_CTX,
            context_name="notes",
        )
    )
    result, _ = _invoke("forget", "--ids", f"{MEM_A},{MEM_B}", forget=reply)
    assert result.exit_code == 0, result.output
    printed = json.loads(result.stdout)
    assert printed["results"][0]["context_mismatch"] == MISMATCH
    assert printed["results"][1]["context_mismatch"] is None
    assert "context_mismatch" not in printed


def test_cli_forget_help_says_the_context_does_not_filter_ids():
    result = CliRunner().invoke(main, ["forget", "--help"])
    text = " ".join(result.output.split())
    assert "does not filter --memory-id / --ids" in text
    assert "context_mismatch" in text and "v0.211.0" in text


# ---------------------------------------------------------------------------
# update_memory names the edited memory's context (#3237)
# ---------------------------------------------------------------------------

_UPDATE_REPLY: dict[str, Any] = {
    "status": "success",
    "memory_id": MEM_A,
    "operation": "updated",
    "re_embedded": True,
    "scope": "shared",
    "version": 4,
    "context_id": OTHER_CTX,
    "context_name": "notes",
    "context_display_name": "Notes",
    "context_is_private": False,
    "context_is_locked": False,
}


@pytest.mark.asyncio
async def test_update_memory_in_place_reply_names_the_memorys_context():
    result, (_, arguments) = await _call(
        _UPDATE_REPLY, "update_memory", CTX, memory_id=MEM_A, summary="s"
    )
    assert arguments["context_id"] == CTX
    assert result == _UPDATE_REPLY
    assert result["context_id"] == OTHER_CTX


@pytest.mark.asyncio
async def test_update_memory_context_lookup_failure_keeps_the_id_and_nulls_the_rest():
    reply = {
        **_UPDATE_REPLY,
        "context_name": None,
        "context_display_name": None,
        "context_is_private": None,
        "context_is_locked": None,
    }
    result, _ = await _call(reply, "update_memory", CTX, memory_id=MEM_A, summary="s")
    assert result["context_id"] == OTHER_CTX
    assert all(
        result[key] is None
        for key in (
            "context_name",
            "context_display_name",
            "context_is_private",
            "context_is_locked",
        )
    )


def test_cli_update_memory_prints_the_edited_memorys_context():
    reply = {**_UPDATE_REPLY, "context_name": None, "context_is_locked": None}
    result, client = _invoke("update-memory", "-m", MEM_A, "-s", "new", update_memory=reply)
    assert result.exit_code == 0, result.output
    printed = json.loads(result.stdout)
    assert printed["context_id"] == OTHER_CTX
    assert printed["context_name"] is None and printed["context_is_locked"] is None
    assert client.update_memory.call_args.kwargs["context_id"] == CTX


def test_cli_update_memory_help_names_the_edited_memorys_context():
    result = CliRunner().invoke(main, ["update-memory", "--help"])
    text = " ".join(result.output.split())
    assert "edited in the context it is in" in text and "v0.211.0" in text


# ---------------------------------------------------------------------------
# Docstrings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("obj", "terms"),
    [
        (
            KaguraClient.forget,
            [
                "``context_mismatch``",
                "#3235",
                "v0.211.0",
                "does not filter",
                "ForgetContextMismatch",
            ],
        ),
        (ForgetIdResult, ["``context_mismatch``", "#3235", "``skipped``"]),
        (ForgetBatchResult, ["``context_mismatch``", "never at the top level"]),
        (ForgetContextMismatch, ["#3235", "``call_context_name``", "Informational"]),
        (
            KaguraClient.update_memory,
            [
                "#3237",
                "edited memory's own context",
                "``context_is_locked``",
                "``None``",
                "upsert (``external_id``) writes into the call's context",
            ],
        ),
        (
            models._ContextEcho,
            ["``update_memory`` by ``memory_id``", "v0.211.0", "``restore_memory``"],
        ),
        (
            KaguraClient.recall,
            [
                "#3234",
                "Equal ``score``",
                "compared by date with the row that id names",
                "A ``folded`` version is not superseded",
                "leaves out an id the row already names",
            ],
        ),
    ],
    ids=lambda v: getattr(v, "__qualname__", "terms"),
)
def test_docstrings_name_the_v0211_reply_fields(obj: object, terms: list[str]) -> None:
    doc = " ".join((inspect.getdoc(obj) or "").split())
    missing = [term for term in terms if term not in doc]
    assert not missing, f"{getattr(obj, '__qualname__', obj)} docstring lacks {missing}"


def test_context_echo_no_longer_says_every_reply_names_the_calls_context():
    doc = " ".join((inspect.getdoc(models._ContextEcho) or "").split())
    assert "They name the context the call ran in" not in doc
    assert "Most replies name the context the call ran in" in doc
