"""Store finished conversation turns only while the context asks for them.

memory-cloud v0.193.0+ lets a person turn on a context's ``store_turns`` (from
v0.195.0 only in the context's settings in the web UI): while it is on, a connected client stores every finished conversation turn, unchanged,
as a memory of type ``conversation``. The context says whether to send in the
``context.store_turns`` block of ``bootstrap`` / ``get_context_info``
(``StoreTurnsBlock``): send only when the block is there and ``send`` is true.

The sending contract, as the server's ``guide(["store_turns"])`` gives it:

1. Read the block once per session; no block means do not send.
2. One write per finished turn: the block's ``type``, the turn unchanged as
   ``content`` and a short ``summary``; no pin, no links. An ``external_id``
   of ``<session id>:<turn index>`` makes a retried call replace the turn
   instead of storing it twice.
3. Stop for the session on ``KaguraStoreTurnsOffError`` (memory-cloud
   v0.195.0+: the context does not store turns; on v0.193.0-v0.194.x the lint
   code ``store_turns_off``), an error with ``store_turns_paused``, or a quota
   error whose ``quota_type`` is ``turn_memories`` or ``turns_per_day``. Drop
   a turn another refusal hits.
4. Never turn the setting on from code like this: a person turns it on in the
   web UI after reading its notice, and the SDK cannot.

    export KAGURA_API_KEY="kagura_..."
    export KAGURA_MCP_URL="https://.../mcp"
    export KAGURA_CONTEXT_ID="<private context uuid>"
    uv run python examples/store_turns.py
"""

from __future__ import annotations

import asyncio
import os
import uuid
from typing import Any

from kagura_memory import (
    KaguraClient,
    KaguraError,
    KaguraFeatureNotAvailableError,
    KaguraQuotaError,
    KaguraStoreTurnsOffError,
    StoreTurnsBlock,
)

_TURN_QUOTAS = frozenset({"turn_memories", "turns_per_day"})


class TurnSender:
    """Sends a session's turns while the context's block says ``send``."""

    def __init__(self, client: KaguraClient, context_id: str) -> None:
        self.client = client
        self.context_id = context_id
        self.session = uuid.uuid4().hex
        self.block: StoreTurnsBlock | None = None
        self.sent = 0

    async def start(self) -> None:
        """Read the block once, at session start."""
        reply = await self.client.bootstrap(
            self.context_id, include=["pinned"], format="index", max_chars=5000
        )
        self.block = reply.context.store_turns if reply.context else None

    @property
    def sending(self) -> bool:
        return self.block is not None and self.block.send

    async def send_turn(self, user_message: str, assistant_reply: str) -> None:
        """Store one finished turn, or nothing when the context does not ask for it."""
        if self.block is None or not self.block.send:
            return
        index = self.sent
        self.sent += 1
        try:
            reply: dict[str, Any] = await self.client.update_memory(
                self.context_id,
                external_id=f"{self.session}:{index}",
                summary=user_message[:120],
                content=f"User: {user_message}\n\nAssistant: {assistant_reply}",
                type=self.block.type,
            )
        except KaguraStoreTurnsOffError:
            self.block = None  # the context does not store turns: stop for this session
            return
        except KaguraFeatureNotAvailableError as e:
            if e.store_turns_paused is not None:
                self.block = None  # paused: stop for this session
                return
            raise
        except KaguraQuotaError as e:
            if e.quota_type in _TURN_QUOTAS:
                self.block = None  # the turn pool is full: stop for this session
                return
            raise
        except KaguraError:
            return  # any other refusal: drop this turn and go on
        if any(item.get("code") == "store_turns_off" for item in reply.get("lint") or []):
            self.block = None  # memory-cloud v0.193.0-v0.194.x: the setting was off


async def main() -> None:
    context_id = os.environ["KAGURA_CONTEXT_ID"]
    async with KaguraClient(
        api_key=os.environ.get("KAGURA_API_KEY"), mcp_url=os.environ.get("KAGURA_MCP_URL")
    ) as client:
        sender = TurnSender(client, context_id)
        await sender.start()
        print("sending turns:", sender.sending)
        await sender.send_turn("What did we decide about the release date?", "The 12th.")


if __name__ == "__main__":
    asyncio.run(main())
