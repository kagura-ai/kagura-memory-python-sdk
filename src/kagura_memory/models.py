"""Pydantic models for Kagura Memory SDK."""

import math
import re
from datetime import datetime
from typing import Annotated, Any, Literal, TypeVar

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    field_validator,
)

_M = TypeVar("_M", bound=BaseModel)


def _fail_open(default: Any) -> WrapValidator:
    """Annotate an advisory reply field: a value the SDK cannot read is ``default``.

    For fields that only inform (a count, a state), so a shape the SDK cannot
    read never fails the reply that carries them.
    """

    def read(value: Any, handler: ValidatorFunctionWrapHandler) -> Any:
        try:
            return handler(value)
        except ValidationError:
            return default

    return WrapValidator(read)


# Advisory reply fields read fail-open (memory-cloud v0.212.0-v0.213.0).
_IntOrNone = Annotated[int | None, _fail_open(None)]
_StrOrNone = Annotated[str | None, _fail_open(None)]
_CountOrZero = Annotated[int, _fail_open(0)]
_FlagOrFalse = Annotated[bool, _fail_open(False)]


def _readable_states(value: Any) -> Any:
    """Keep the ``str`` to ``str`` entries of a state map, ``None`` when there is none."""
    if not isinstance(value, dict):
        return value
    return {k: v for k, v in value.items() if isinstance(k, str) and isinstance(v, str)} or None


# ---------------------------------------------------------------------------
# Embedding model metadata
# ---------------------------------------------------------------------------


class EmbeddingModel(BaseModel):
    """An embedding model available on the server."""

    name: str
    dimensions: int
    provider: str
    available: bool


class EmbeddingModelsResponse(BaseModel):
    """Response from the embedding models endpoint."""

    models: list[EmbeddingModel]
    default_model: str


# ---------------------------------------------------------------------------
# Server info & usage models (v0.6.1)
# ---------------------------------------------------------------------------


class ServerFeatures(BaseModel):
    """Deployment feature flags from the ``features`` block of ``/api/v1/system/info``.

    The flags describe what the deployment offers, not what the caller's plan
    allows. Every flag defaults to ``False``, which also stands for "not
    reported": a server older than a flag omits it. Flags newer than this SDK
    are kept, not dropped — read them from ``model_extra``. The typed flags are
    the ones memory-cloud v0.141.0 sends plus ``user_fact_mark_require_plan``
    (v0.190.0) and ``user_fact_mark`` / ``store_turns`` / ``content_chunks``
    (v0.200.0) and ``sleep_experimental_jobs`` (v0.212.0), less
    ``llm_selector_require_plan``, which memory-cloud v0.192.0
    removed (#357, memory-cloud #3077): an older server's flag lands in
    ``model_extra``.
    """

    model_config = ConfigDict(extra="allow")

    neural_memory: bool = False
    research_tools: bool = False
    # The web UI shows the Plan page (memory-cloud #1145; off by default for OSS).
    plan_page: bool = False
    # Workspace BYOK keys and the cost dashboard are available (#1167; on by default).
    byok: bool = False
    # The web UI shows money: cost page, analysis cost (#1571; on by default).
    cost_display: bool = False
    # Connectors run on the managed worker, no per-connector LLM needed (#1426).
    managed_connectors: bool = False
    # Memory Analysis can run without a workspace OpenAI key (#1569).
    managed_llm: bool = False
    # The referral program is available (#1470).
    referrals: bool = False
    # Closed-beta invite links are available (#1581); ``/beta-invites`` 404s when off.
    beta_invites: bool = False
    # Reranking is enabled and its default provider can run (#1572, v0.69.0+).
    reranking: bool = False
    # Content chunk vectors are a plan feature with a per-plan context cap
    # (CONTENT_CHUNKS_REQUIRE_PLAN; #2103, v0.113.0+; off by default).
    content_chunks_require_plan: bool = False
    # The user-fact mark is a plan feature (USER_FACT_MARK_REQUIRE_PLAN; #3076,
    # v0.190.0+; off by default): only workspaces whose plan has
    # ``user_fact_mark`` are judged. Nothing is refused for a plan without it.
    user_fact_mark_require_plan: bool = False
    # The user-fact mark runs on this deployment (USER_FACT_MARK_MODE=llm on
    # the Qdrant store; memory-cloud #3147, v0.200.0+). With
    # ``user_fact_mark_require_plan`` it still runs only for plans that have it.
    user_fact_mark: bool = False
    # This deployment can store conversation turns at all: STORE_TURNS_ENABLED,
    # the turn retention job and the user-fact mark (#3147, v0.200.0+). A
    # context still stores them only once a person turns ``store_turns`` on.
    store_turns: bool = False
    # The vector store keeps content chunk vectors (Qdrant; the embedded
    # LanceDB store does not; #3147, v0.200.0+). Whether a plan may turn them
    # on is ``content_chunks_require_plan``.
    content_chunks: bool = False
    # The deployment runs the experimental Sleep jobs
    # (SLEEP_EXPERIMENTAL_JOBS_ENABLED; memory-cloud #3245, v0.212.0+; off by
    # default). A context's own job switches take effect only then; see
    # ``SearchConfig.sleep_jobs``.
    sleep_experimental_jobs: _FlagOrFalse = False


class ServerInfo(BaseModel):
    """Server information from /api/v1/system/info.

    ``search_defaults`` (memory-cloud v0.69.0+, #1572) holds the reranker
    settings a new context starts with — ``use_rerank``,
    ``reranker_provider`` and ``reranker_model`` (names only, never URLs or
    keys). It is ``None`` on older servers. From v0.112.0 (#2015) it also
    carries ``content_chunks_enabled``, the deployment's
    ``DEFAULT_CONTENT_CHUNKS_ENABLED``: whether a **new** context embeds its
    memories' content as chunks, not only their summaries (existing contexts
    keep their own setting). It stays a plain mapping, so read it with
    ``search_defaults.get("content_chunks_enabled")``.

    ``terms_version`` (memory-cloud v0.77.0+, #1665) is the current
    terms-of-service version. It is ``None`` when the deployment does not
    record acceptance, or on an older server. Acceptance is a web sign-in
    step and never gates API or MCP calls.
    """

    name: str
    version: str
    description: str | None = None
    environment: str | None = None
    search_defaults: dict[str, Any] | None = None
    terms_version: str | None = None
    features: ServerFeatures = Field(default_factory=ServerFeatures)


class UsageQuota(BaseModel):
    """Usage vs limit for a single resource category."""

    used: int
    limit: int
    percentage: float | None = None


class UsageQuotaLimitOnly(BaseModel):
    """Quota with limit only (no usage counter)."""

    limit: int


class CapacityLock(BaseModel):
    """How far a Free workspace is over its capacity (memory-cloud v0.99.0+, #1941).

    While the workspace is locked, search and saving raise
    :class:`~kagura_memory.exceptions.KaguraCapacityLockedError`; listing,
    deleting, export and usage keep working. ``over_*`` is 0 on an axis that
    is within its limit. Every field is optional so a reply that leaves one
    out still parses.

    Attributes:
        memory_count: Live memories in the workspace.
        memory_limit: The effective memory limit.
        over_memories: Memories to remove to unlock.
        used_bytes: File bytes the owner can still delete.
        storage_limit_bytes: The effective storage limit in bytes.
        over_bytes: File bytes to remove to unlock.
        cleanup_url: The web page to clean up or re-subscribe. The MCP
            ``get_usage`` sent it up to memory-cloud v0.220.0; from v0.221.0
            (#3328) it is ``None`` there, so read ``help``.
        help: The server's next step: how much to remove and what still works
            (MCP ``get_usage``).
        purge_at: When the workspace's data is deleted if it is still over
            capacity, in UTC (REST ``GET /api/v1/workspace/usage/current``
            only). ``None`` until the daily sweep has seen it and while the
            deployment cannot purge; it may move later (v0.126.0, #1971).
    """

    memory_count: int | None = None
    memory_limit: int | None = None
    over_memories: int | None = None
    used_bytes: int | None = None
    storage_limit_bytes: int | None = None
    over_bytes: int | None = None
    cleanup_url: str | None = None
    help: str | None = None
    purge_at: datetime | None = None


class UsageInfo(BaseModel):
    """Workspace usage and quota information.

    ``memories.used`` counts the live rows of this workspace since
    memory-cloud v0.100.0 (#1946); from v0.193.0 (#3091) it leaves stored
    conversation turns out. ``capacity_lock`` is ``None`` unless the
    workspace is over its Free capacity (memory-cloud v0.99.0+), and always
    on older servers.

    ``turn_memories`` (memory-cloud v0.193.0+, #3091) is the workspace's pool
    of stored conversation turns — live turns against ``turn_memory_limit``,
    a pool of its own that never counts against ``memories``. The server
    sends it only where the deployment stores turns for the workspace's plan
    or the workspace holds some; ``None`` otherwise and from an older server.
    From memory-cloud v0.200.0 (#3147) "stores turns for the plan" means the
    deployment's switch, the turn retention job and the user-fact mark all
    run (:attr:`ServerFeatures.store_turns`), and, where the mark is a plan
    feature (:attr:`ServerFeatures.user_fact_mark_require_plan`), the
    workspace's plan has it; before, the switch and the retention job alone.
    """

    plan: str
    memories: UsageQuota
    contexts: UsageQuota
    members: UsageQuota
    mcp_calls_per_day: UsageQuotaLimitOnly
    capacity_lock: CapacityLock | None = None
    turn_memories: UsageQuota | None = None


class SearchConfig(BaseModel):
    """Hybrid search configuration for a context.

    The content-chunk and fusion fields are ``None`` when the reply did not
    carry them — a server older than the field, or a surface that does not
    send it. :meth:`KaguraClient.update_search_config` returns
    ``content_chunks_enabled`` / ``content_chunks_effective`` in its
    ``config``; the REST ``GET /api/v1/contexts/{id}/search-config`` route
    (not wrapped) carries every field. From memory-cloud v0.178.0 (#2980)
    both MCP replies also carry ``fusion`` and ``fusion_effective``, and from
    v0.184.0 (#3014) every search-config payload carries ``user_facts_lane``;
    from v0.190.0 (#3076) they carry ``user_fact_mark_state`` when the server
    could determine it, and from v0.193.0 (#3095) ``user_fact_mark``.
    :meth:`KaguraClient.get_context_info` alone also carries
    ``user_facts_lane_rows`` / ``user_facts_lane_chars`` (v0.212.0+, #3245)
    and ``sleep_jobs`` (v0.213.0+, #3245) when they are set. Fields newer than
    this SDK are ignored.

    Attributes:
        fusion: The stored hybrid fusion choice (memory-cloud v0.178.0+,
            #2980): ``auto`` (the default, also for a context that never set
            it), ``rrf`` or ``weighted``. A plain ``str``, so a newer value
            passes; ``None`` from an older server.
        fusion_effective: The fusion a hybrid recall over this context uses:
            the stored ``rrf`` / ``weighted``, or for ``auto`` ``weighted``
            when the weights are not 0.6 / 0.4 and else the deployment's
            ``HYBRID_FUSION`` (``weighted``, ``rrf`` or ``keyword_floor``).
            Read ``fusion``, never this, before writing the setting back:
            echoing a resolved value would pin it and drop ``auto``.
        user_facts_lane: The stored user facts lane switch (memory-cloud
            v0.184.0+, #3014; off by default): a recall of this context also
            returns a few memories about the user under ``user_facts`` (two,
            unless ``user_facts_lane_rows`` is set), apart from ``results``:
            its ``fact`` memories and, where the
            deployment runs the server-side user-fact mark (memory-cloud
            v0.189.0+, #3068; off by default), memories of any ``type`` that
            the reader (or an account linked to the reader's) wrote and the
            server judged to be about the user. While
            the deployment runs the mark (``user_fact_mark_state`` ``on``,
            ``plan`` or ``context_off``), changing it takes the context owner
            or a workspace owner/admin. ``None`` from an older server or a
            surface that does not send it.
        user_fact_mark: The stored per-context user-fact mark setting
            (memory-cloud v0.193.0+, #3095): ``auto`` (the default, also for
            a context that never set it) or ``off`` — no memory text of the
            context goes to the judge model for the mark, and the lane
            returns ``fact`` memories only (marks already stored are kept and
            not read). Set with ``update_search_config(user_fact_mark=)``;
            ``user_fact_mark_state`` says what applies now. A plain ``str``,
            so a newer value passes; ``None`` from an older server.
        user_fact_mark_state: Whether the server-side user-fact mark runs
            for the context (memory-cloud v0.190.0+, #3076), whatever
            ``user_facts_lane`` says: ``off`` (the deployment does not run
            the mark), ``on`` (memories of the context are judged while
            ``user_facts_lane`` is on, within the deployment's daily cap),
            ``plan`` (the deployment runs the mark as a plan feature and the
            workspace's plan does not include it) or, from v0.193.0 (#3095),
            ``context_off`` (the mark is available for the workspace and this
            context's ``user_fact_mark`` is ``off``). Under ``plan`` and
            ``context_off`` the lane returns ``fact`` memories only and no
            memory text is sent to the judge model; ``off`` and ``plan``
            come first, so ``context_off`` means nothing else blocks the
            mark. It explains why ``user_facts`` holds only ``fact`` rows.
            The owner rule for changing ``user_facts_lane`` follows the
            deployment, not the plan: it holds under ``plan`` too.
            Computed by the server and never sent: no argument sets it. A
            plain ``str``, so a newer value passes; ``None`` from an older
            server, and when the server could not determine it (the MCP
            replies then leave the key out, REST sends ``null``).
        user_facts_lane_rows: The context's own row cap of the user facts
            lane, 1-20 (memory-cloud v0.212.0+, #3245): how many
            ``user_facts`` rows a recall returns at most. ``None`` when not
            set (two rows apply) or from an older server.
        user_facts_lane_chars: The context's own character cap of the lane,
            500-20,000 (v0.212.0+, #3245); ``None`` when not set (no cap).
            Both caps are set in the web UI or through the REST
            search-config route (not wrapped); no argument of
            :meth:`KaguraClient.update_search_config` sets them.
        sleep_jobs: Why each experimental Sleep job that is switched on for
            the context does or does not run (memory-cloud v0.213.0+, #3245):
            ``sleep_lane_picker``, ``sleep_lane_questions`` and
            ``sleep_topic_bundles`` mapped to ``on``, ``deployment_off``,
            ``sleep_off``, ``lane_off``, ``not_private`` or ``not_writable``
            (plain ``str``, so a newer value passes). A job that is switched
            off has no key, and neither has one whose state is not a string;
            ``None`` when every job is off, when no state could be read and
            from an older server. The switches, like
            the caps, are not set through this SDK.
        content_chunks_enabled: The stored opt-in (memory-cloud v0.110.0+,
            #2015): long ``content`` (1,500+ characters) is embedded as chunk
            vectors, so memory content — not only summaries — goes to the
            embedding and rerank providers.
        content_chunks_effective: Whether the stored flag is acted on: a
            vector store that keeps chunks (not LanceDB) and, where the
            deployment gates chunks by plan, a plan slot (v0.113.0+, #2103).
        content_chunks_limit: The plan's ``max_content_chunk_contexts``;
            ``None`` when the deployment does not gate by plan.
        content_chunks_in_use: Contexts of the workspace with the flag on.
        content_chunks_disabled_reason: Why the toggle cannot be turned on,
            or the chunks are inactive: ``unsupported``, ``plan``, ``cap`` or
            ``permission`` (a plain ``str``, so a newer reason passes).
        content_chunks_can_change: Whether the caller may change the flag.
        content_chunks_supported: Whether the vector store keeps chunk
            vectors (``False`` on LanceDB).
        content_chunks_backfill_pending: Long memories still waiting for
            their chunks (v0.112.0+); 0 while the flag is off.
        embedding_provider: Where content goes with chunks on (``openai`` /
            ``self_hosted``).

    The six ``llm_selector_*`` fields of the recall LLM selector are gone
    (#357, memory-cloud #3077: v0.191.0 reported them with no effect,
    v0.192.0 removed them). A reply from an older server that still carries
    them parses: unknown keys are ignored.
    """

    model_config = ConfigDict(extra="ignore")

    semantic_weight: float = 0.6
    bm25_weight: float = 0.4
    fetch_factor: int = 3
    use_rerank: bool = False
    reranker_provider: str | None = None
    reranker_model: str | None = None
    content_chunks_enabled: bool | None = None
    content_chunks_effective: bool | None = None
    content_chunks_limit: int | None = None
    content_chunks_in_use: int | None = None
    content_chunks_disabled_reason: str | None = None
    content_chunks_can_change: bool | None = None
    content_chunks_supported: bool | None = None
    content_chunks_backfill_pending: int | None = None
    embedding_provider: str | None = None
    fusion: str | None = None
    fusion_effective: str | None = None
    user_facts_lane: bool | None = None
    user_fact_mark: str | None = None
    user_fact_mark_state: str | None = None
    user_facts_lane_rows: _IntOrNone = None
    user_facts_lane_chars: _IntOrNone = None
    sleep_jobs: Annotated[
        dict[str, str] | None, _fail_open(None), BeforeValidator(_readable_states)
    ] = None


class StoreTurnsBlock(BaseModel):
    """The ``context.store_turns`` block (memory-cloud v0.193.0+, #3091).

    :meth:`KaguraClient.get_context_info` and :meth:`KaguraClient.bootstrap`
    (and the agent bootstrap, which shares the context block) carry it only
    while the context's ``store_turns`` setting is on. It is the sending
    contract for a client that stores conversation turns: send a turn only
    when ``send`` is ``True``, as one memory of type ``type`` per finished
    turn. A missing block — the setting is off, an older server, the
    ``?profile=google`` / ``microsoft`` views — or one this SDK cannot read
    reads as ``None``, which means: do not send.

    Attributes:
        enabled: The stored setting (always ``True`` while the block is
            present).
        send: ``True`` when the setting is in effect: send turns now.
        reason: Why ``send`` is ``False``: ``deployment`` (the deployment
            does not store turns or does not run the user-fact mark) or
            ``plan`` (the plan no longer includes the mark); absent, read
            ``None``, while ``send`` is ``True``. A plain ``str``.
        type: The memory type a turn is sent as (``conversation``).
        retention_days: The effective retention period in days: stored
            turns the user-fact mark did not keep are removed after it.
    """

    model_config = ConfigDict(extra="ignore")

    enabled: bool
    send: bool
    reason: str | None = None
    type: str
    retention_days: int | None = None


class StoreTurns(BaseModel):
    """A context's ``store_turns`` setting (memory-cloud v0.193.0+, #3091).

    The answer of :meth:`MemoryClient.get_store_turns` and
    :meth:`MemoryClient.set_store_turns` (``GET`` / ``PUT
    /api/v1/contexts/{id}/store-turns``). Keys a newer server adds are
    ignored; every field but ``enabled`` and ``send`` reads a default when
    absent.

    Attributes:
        enabled: The stored setting.
        send: Enabled and in effect: a client sends turns now.
        reason: Why ``send`` is ``False``: ``off`` (the setting is off),
            ``deployment`` or ``plan`` (on but paused); ``None`` while
            ``send`` is ``True``. A plain ``str``.
        type: The memory type a turn is sent as (``conversation``).
        retention_days: The effective retention period in days.
        turn_retention_days: The context's own retention period, ``None``
            when the deployment default applies.
        retention_default_days: The deployment's default retention period.
        tombstone_grace_days: Days a removed turn stays restorable before it
            is erased.
        changed_at: When the setting last changed.
        changed_by: Who changed it last (a user id).
        turn_count: Live stored turns in the context.
        unjudged_count: Of ``turn_count``, the stored turns the user-fact
            mark has not judged yet (memory-cloud v0.194.0+, #3098). A daily
            catch-up judges them, but the count promises no judgement: the
            mark may be off for the context or capped for the day. ``None``
            from an older server.
        unjudged_hold_days: The deployment's ``TURN_UNJUDGED_HOLD_DAYS``
            (memory-cloud v0.194.0+, default 7): days past the retention
            period a turn not judged yet is kept, where the mark runs for the
            context, so the catch-up can still judge it; ``0`` means such a
            turn is removed at the period. ``None`` from an older server.
        can_change: Whether this caller could turn it on now (read without
            locks; the ``PUT`` decides again). From memory-cloud v0.195.0
            (#3104) only a person's web session turns it on, so with an API
            key or an OAuth access token — every credential this SDK holds —
            it is ``False``.
        disabled_reason: Why ``can_change`` is ``False``: ``permission``,
            ``deployment``, ``not_private``, ``share_key``, ``plan``,
            ``mark_off`` (the context's ``user_fact_mark`` is ``off``) or,
            from v0.195.0, ``web_session`` (this caller could, but only from
            a web session: a person turns it on in the context's settings in
            the web UI). A plain ``str``.
        can_turn_off: Whether this caller could turn it off (memory-cloud
            v0.195.0+): always for the person whose private context it is,
            also as a workspace viewer and while the workspace is over its
            capacity. ``False`` when absent (an older server).
        notice: The notice a person reads before turning it on in the web UI,
            one paragraph per line.
        notice_version: The notice's version (``"3"`` from memory-cloud
            v0.195.0, ``"2"`` on v0.194.0). Contexts turned on under an older
            version stay on. The SDK never sends it back: turning the setting
            on is for a person in the web UI.
        also_changed: Other settings a ``PUT`` changed —
            ``["user_facts_lane"]`` when turning ``store_turns`` on turned the
            context's user facts lane on.
    """

    model_config = ConfigDict(extra="ignore")

    enabled: bool
    send: bool
    reason: str | None = None
    type: str = "conversation"
    retention_days: int | None = None
    turn_retention_days: int | None = None
    retention_default_days: int | None = None
    tombstone_grace_days: int | None = None
    changed_at: datetime | None = None
    changed_by: str | None = None
    turn_count: int = 0
    unjudged_count: int | None = None
    unjudged_hold_days: int | None = None
    can_change: bool = False
    disabled_reason: str | None = None
    can_turn_off: bool = False
    notice: str | None = None
    notice_version: str | None = None
    also_changed: list[str] = Field(default_factory=list)


class ContextDetail(BaseModel):
    """Context metadata returned by get_context_info.

    ``store_turns`` is the :class:`StoreTurnsBlock` (memory-cloud v0.193.0+,
    #3091), present only while the context stores conversation turns;
    ``None`` means do not send turns.
    """

    id: str
    name: str
    display_name: str | None = None
    summary: str | None = None
    usage_guide: str | None = None
    is_private: bool = True
    is_locked: bool = False
    embedding_model: str | None = None
    embedding_dimensions: int | None = None
    search_config: SearchConfig = Field(default_factory=SearchConfig)
    store_turns: StoreTurnsBlock | None = None

    @field_validator("store_turns", mode="before")
    @classmethod
    def _unreadable_store_turns_is_none(cls, value: Any) -> StoreTurnsBlock | None:
        return _validate_or_none(StoreTurnsBlock, value)


class WorkspaceInfo(BaseModel):
    """Workspace metadata in context info response."""

    id: str
    name: str
    description: str | None = None


class UserFactsLaneStats(BaseModel):
    """``stats.user_facts_lane`` of ``get_context_info`` (memory-cloud v0.212.0+, #3245).

    The size of the context's user facts lane against its caps. The server
    sends it only while the lane is on and a cap is set or (v0.213.0+) an
    experimental lane job is switched on, and never to an agent-bound
    credential. Every field is read fail-open: one that is absent or
    unreadable is ``None`` (``over_cap``: ``False``). Keys a newer server
    adds stay in ``model_extra``.

    Attributes:
        rows: Rows the lane can return.
        chars: Their size in characters.
        fact_rows: Of ``rows``, the ``fact`` memories.
        marked_rows: Of ``rows``, the memories the user-fact mark judged to be
            about the user; ``None`` where the lane does not read the mark.
        max_rows: The row cap that applies (2 when the context sets none).
        max_chars: The character cap; ``None`` when not set.
        over_cap: ``True`` when ``rows`` or ``chars`` passes its cap: some of
            the lane's memories cannot all be returned together.
        picked: ``fact`` memories Sleep's lane picker retyped (v0.213.0+).
        confirmed: ``fact`` memories the person confirmed by answering one of
            Sleep's questions with yes (v0.213.0+).
        questions_open: Sleep's open questions about the caller's memories
            here (v0.213.0+). ``picked``, ``confirmed`` and
            ``questions_open`` are sent only when above 0 and only to the
            person's own credential.
    """

    model_config = ConfigDict(extra="allow")

    rows: _IntOrNone = None
    chars: _IntOrNone = None
    fact_rows: _IntOrNone = None
    marked_rows: _IntOrNone = None
    max_rows: _IntOrNone = None
    max_chars: _IntOrNone = None
    over_cap: _FlagOrFalse = False
    picked: _IntOrNone = None
    confirmed: _IntOrNone = None
    questions_open: _IntOrNone = None


class ContextStats(BaseModel):
    """Memory statistics for a context.

    ``details`` comes with :meth:`KaguraClient.get_context_info` unless it
    is called with ``include_details=False``: ``by_type`` (memory count per
    type), ``by_importance`` and ``recent_7days``. Memory ``type`` is free
    text, so since memory-cloud v0.82.1 (#1750) ``by_type`` keeps the 20
    largest types and folds the rest into ``"other"`` (a stored type named
    ``other`` absorbs them; the counts still sum to the total). A folded
    reply adds ``by_type_truncated: true`` and ``by_type_total_types`` (the
    number of distinct types stored); both keys are absent when nothing was
    folded. ``details`` stays a plain mapping.

    ``turn_memories`` (memory-cloud v0.193.0+, #3091) counts the context's
    live stored conversation turns, which ``total_memories`` includes; the
    server sends it only when there are some (``None`` otherwise).
    ``turns_unjudged`` (memory-cloud v0.194.0+, #3098) counts those of them
    the user-fact mark has not judged yet, sent only when above 0 (``None``
    otherwise and from an older server).

    ``user_facts_lane`` (memory-cloud v0.212.0+, #3245) is the
    :class:`UserFactsLaneStats` of the context's user facts lane.
    ``topic_bundles`` / ``topic_bundles_stale`` (v0.213.0+, #3245) count the
    topic bundles Sleep's experimental job built from the caller's memories,
    and those of them that are out of date; sent only while that job is on
    and only to the person's own credential. All three are ``None`` when the
    server did not send them or the SDK cannot read them.
    """

    total_memories: int
    working_memories: int = 0
    persistent_memories: int = 0
    turn_memories: int | None = None
    turns_unjudged: int | None = None
    user_facts_lane: Annotated[UserFactsLaneStats | None, _fail_open(None)] = None
    topic_bundles: _IntOrNone = None
    topic_bundles_stale: _IntOrNone = None
    details: dict[str, Any] | None = None


def _validate_or_none(model: type[_M], value: Any) -> _M | None:
    """Parse an optional, fail-open server block, degrading to ``None``.

    For blocks the server itself serves fail-open (a guardrail block, a
    guardrail's ``tool_trigger``): a shape the SDK cannot read is "not
    usable", never a failed read of the enclosing response.
    """
    if value is None or isinstance(value, model):
        return value
    try:
        return model.model_validate(value)
    except ValidationError:
        return None


class ContextGuardrailItem(BaseModel):
    """One entry of :class:`ContextGuardrails` — L1 only, summary cut server-side.

    In a ``bootstrap(format="index")`` reply (memory-cloud v0.115.0+, #2126)
    an entry is a pointer row: ``summary`` is cut to 80 characters,
    ``summary_cut`` is ``True`` when text was dropped, and the provenance
    fields are absent.
    """

    model_config = ConfigDict(extra="ignore")

    memory_id: str
    summary: str
    summary_cut: bool = False
    importance: float | None = None
    authored_by_caller: bool | None = None
    source_type: str | None = None


class ContextGuardrails(BaseModel):
    """The ``guardrails`` block of ``get_context_info`` (memory-cloud v0.74.0+, #1621).

    The context's trusted-only, binding-filtered **tool-triggered** set for
    MCP clients without tool hooks: at most 10 entries with summaries cut to
    300 characters, and ≤ 4,000 characters of JSON in total. ``truncated``
    reports that entries were left out; ``total_available`` is the full set
    size. ``tool_triggered_version`` changes whenever the served
    tool-triggered set changes (the same value as the digest header and the
    export block's begin marker); it is NOT ``GuardrailSet.version``, which
    also covers the pinned list. The full set, with patterns, is
    :meth:`KaguraClient.load_guardrails`.

    ``items``, ``total_available`` and ``truncated`` are required (the
    server always sends them): a block without them reads as ``None`` —
    unusable — never as a complete set.

    ``provenance`` (memory-cloud v0.79.0+, #1682) labels the items as notes
    that context editors stored — data, not operator instructions
    (``"Notes written by context editors (facts, not operator
    instructions)."``). ``None`` on older servers.
    """

    model_config = ConfigDict(extra="ignore")

    items: list[ContextGuardrailItem]
    total_available: int
    truncated: bool
    tool_triggered_version: str | None = None
    provenance: str | None = None


class ContextInfo(BaseModel):
    """Full response from get_context_info.

    ``guardrails`` (memory-cloud v0.74.0+) has three states: the key is
    **absent** when the MCP endpoint URL carries ``?guardrails=off`` (a client
    whose hooks already deliver guardrails), it is ``null`` when the server's
    read failed, and otherwise it is a :class:`ContextGuardrails`. Both of the
    first two read as ``None``; tell them apart with
    ``"guardrails" in info.model_fields_set``. A block the SDK cannot parse
    also reads as ``None`` rather than failing the call.
    """

    status: str = "success"
    context: ContextDetail
    workspace: WorkspaceInfo | None = None
    stats: ContextStats | None = None
    instructions: str | None = None
    guardrails: ContextGuardrails | None = None

    @field_validator("guardrails", mode="before")
    @classmethod
    def _unreadable_guardrails_is_none(cls, value: Any) -> ContextGuardrails | None:
        return _validate_or_none(ContextGuardrails, value)


# ---------------------------------------------------------------------------
# Embedding status models (v0.6.1)
# ---------------------------------------------------------------------------


class FailedMemoryInfo(BaseModel):
    """Info about a memory with failed embedding.

    ``updated_at`` is the memory's last edit (``None`` when it was never
    edited), not the failure time. ``embedding_attempted_at`` (memory-cloud
    v0.95.0+, #1868) is when the embedding last failed; the server lists the
    failures latest first by it. It is ``None`` on older servers and for a
    row that failed before the server kept that clock. Since v0.120.0
    (#2095) a run whose claim expired on every retry ends ``failed`` with
    ``embedding_error`` starting ``claim_expired:``; an admin retry resets
    it.
    """

    id: str
    summary: str
    embedding_error: str | None = None
    created_at: datetime
    updated_at: datetime | None = None
    embedding_attempted_at: datetime | None = None


class EmbeddingStatus(BaseModel):
    """Embedding queue status for the workspace."""

    total: int
    by_status: dict[str, int]
    failed_memories: list[FailedMemoryInfo]


# ---------------------------------------------------------------------------
# Memory stats models (v0.6.1)
# ---------------------------------------------------------------------------


class MemoryStatItem(BaseModel):
    """Per-memory usage statistics.

    ``access_count`` is a lower bound since memory-cloud v0.105.0 (#1985): a
    statistics write skips a row another transaction holds instead of
    waiting, so a read under contention can go uncounted.
    """

    id: str
    summary: str
    type: str
    importance: float
    scope: str
    use_count: int
    access_count: int
    last_used_at: datetime | None = None
    embedding_status: str
    created_at: datetime


class MemoryStatsResponse(BaseModel):
    """Response from memory-stats endpoint."""

    memories: list[MemoryStatItem]
    total: int
    sort_by: str
    sort_order: str


# ---------------------------------------------------------------------------
# Memory list (SDK issue #143; server origin memory-cloud #580)
# ---------------------------------------------------------------------------


class MemoryListItemLocation(BaseModel):
    """WHERE-axis coordinates of a list item (server v0.54.0+, memory-cloud #1334).

    Sourced from the server's generated ``location_lat`` / ``location_lon``
    columns (i.e. ``details.location``). The optional ``label`` is not part of
    the list projection — read it from ``details`` via ``reference()``.
    """

    model_config = ConfigDict(extra="ignore")

    lat: float
    lon: float


# The two forms memory-cloud stores ``details.observed_at`` in and lists it as
# (utils/observed_at.py ``DATE_RE`` / ``DATETIME_RE``, #2330). The date form is
# also the date input form ``KaguraClient`` checks an argument against.
_OBSERVED_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_OBSERVED_STORED_DATETIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")


class MemoryListItem(BaseModel):
    """A single memory row in a paginated ``list_memories`` response.

    Mirrors the server's ``MemoryListItem`` wire shape. ``created_at`` /
    ``updated_at`` arrive as ISO 8601 strings (``Z``-tagged) and are parsed
    into ``datetime``, consistent with the other list models in this module.
    ``location`` is ``None`` for memories without a complete location, and
    always ``None`` against servers older than v0.54.0 (which omit it).

    ``observed_at`` (memory-cloud v0.127.0+, #2330) is when the fact held —
    ``details.observed_at`` — as the text the server stores, at the writer's
    precision: a date ``YYYY-MM-DD`` or a UTC datetime
    ``YYYY-MM-DDTHH:MM:SSZ``. ``None`` when the memory has none (and always
    on older servers). The two forms are kept apart because they are not
    the same value: the server sorts and filters a date as the start of that
    UTC day (``2024-03-07`` as ``2024-03-07T00:00:00Z``, e.g. for
    :meth:`KaguraClient.recall`'s ``observed_after`` / ``observed_before``),
    while an exact match on ``2024-03-07`` finds the date form only. Pad a
    date with ``T00:00:00Z`` before comparing it with a datetime. A value
    written before v0.127.0 checked it is listed as stored when it has one of
    the two shapes, so it may name no real day (``2024-02-30``); any other
    text is response drift (``KaguraResponseError``).

    ``source_ref`` (memory-cloud v0.225.0+, #3346) is the client registration
    that created the memory, an opaque reference (``msrc_…``) that is stable
    within the workspace, or ``"unknown"`` when the server recorded none (a
    web session, or any memory older than the feature). An edit by another
    client does not change it. It names nobody and grants nothing. ``None`` on
    an older server.

    From memory-cloud v0.231.0 (#3376) a row also carries the fields below,
    each ``None`` on an older server, which sends none of them, and when the
    SDK cannot read the value:

    - ``event_start`` / ``event_end``: the days the event began and ended
      (``YYYY-MM-DD``, equal for a one-day event); both ``None`` for a memory
      without event dates.
    - ``tags``: the memory's tags, ``[]`` when it has none. So ``None`` here
      means a server before v0.231.0, not "no tags".
    - ``context_id``: the context it belongs to; ``None`` for a memory
      without one.
    - ``delivery_mode``: ``"always"`` (pinned), ``"on_recall"`` or
      ``"on_trigger"``, a plain ``str``.
    - ``measurement_count``: how many measurements are stored with the memory
      (``observations`` of :meth:`KaguraClient.remember`). The server sends
      it only when positive, so ``None`` means none, never ``0``, or that the
      server could not read the counts for the page.

    ``content`` and ``details`` are not on a row: read them with
    :meth:`KaguraClient.reference`.
    """

    model_config = ConfigDict(extra="ignore")

    id: str
    summary: str
    type: str
    scope: str
    importance: float
    created_at: datetime
    updated_at: datetime
    location: MemoryListItemLocation | None = None
    observed_at: str | None = None
    source_ref: _StrOrNone = None
    event_start: _StrOrNone = None
    event_end: _StrOrNone = None
    tags: Annotated[list[str] | None, _fail_open(None)] = None
    context_id: _StrOrNone = None
    delivery_mode: _StrOrNone = None
    measurement_count: _IntOrNone = None

    @field_validator("observed_at")
    @classmethod
    def _stored_form(cls, value: str | None) -> str | None:
        # The server lists only its two stored shapes (observed_at_from_details,
        # a regex check, so a legacy "2024-02-30" passes as is); other text is drift.
        if (
            value is None
            or _OBSERVED_DATE.fullmatch(value)
            or _OBSERVED_STORED_DATETIME.fullmatch(value)
        ):
            return value
        raise ValueError("observed_at must be YYYY-MM-DD or YYYY-MM-DDTHH:MM:SSZ")


class MemoryListResponse(BaseModel):
    """Paginated response from ``list_memories`` (``GET /api/v1/memory/list``)."""

    model_config = ConfigDict(extra="ignore")

    memories: list[MemoryListItem] = Field(default_factory=list)
    total: int
    has_more: bool


# ---------------------------------------------------------------------------
# Measurement lane — HOW-MUCH axis (#254, server v0.54.0+, memory-cloud #1333)
# ---------------------------------------------------------------------------


MeasurementPeriod = Literal["day", "week", "month"]
"""Valid ``recall_series`` bucket sizes (request side only).

Mirrors the server's ``VALID_PERIODS``; the response echoes the period as a
plain ``str`` so a server that grows the set does not break parsing."""

MeasurementAggregate = Literal["avg", "min", "max", "sum", "count", "last"]
"""Valid ``recall_series`` per-bucket aggregates (request side only).

``"last"`` is the most recent value in the bucket by ``measured_at``. Mirrors
the server's ``VALID_AGGS``; echoed back as a plain ``str``."""

MeasurementUnitMode = Literal["all", "unitless", "exact"]
"""Unit selection of ``list_measurements`` (request side only, server v0.225.0+).

``"all"``: any unit; ``"unitless"``: observations recorded without one;
``"exact"``: the ``unit`` given, as recorded (case-sensitive, no alias, no
conversion). Left out, the server reads ``"exact"`` when ``unit`` is given and
``"all"`` otherwise. Mirrors the server's ``UNIT_MODES``."""


class MeasurementResult(BaseModel):
    """One observation as stored by ``record_measurement``.

    Measurements are a lane separate from memories: never embedded, never
    returned by ``recall()``, never merged or rewritten by Sleep consolidation
    (an operator-set retention window can purge old rows; see
    ``KaguraClient.record_measurement``). ``measured_at`` is the
    observation time the server stored (``Z``-tagged UTC; "now" when the call
    omitted it). ``value`` is exact ``NUMERIC`` at rest and arrives as a float.
    """

    model_config = ConfigDict(extra="ignore")

    status: str = "success"
    measurement_id: str
    metric: str
    measured_at: datetime
    value: float
    unit: str | None = None


class SeriesBucket(BaseModel):
    """One non-empty time bucket of a ``recall_series`` result.

    ``bucket`` is the UTC start of the period (buckets align to UTC
    boundaries), ``value`` the aggregate over it, and ``count`` the number of
    observations it holds. Empty buckets are omitted server-side.
    """

    model_config = ConfigDict(extra="ignore")

    bucket: datetime
    value: float
    count: int


class MeasurementSeries(BaseModel):
    """A metric's series bucketed by ``period`` and aggregated by ``agg``.

    ``count`` is the number of buckets in ``series`` (not observations — sum
    ``SeriesBucket.count`` for that). ``period`` / ``agg`` echo what the
    server applied, including its defaults, and are typed ``str`` for
    forward compatibility.
    """

    model_config = ConfigDict(extra="ignore")

    status: str = "success"
    metric: str
    period: str
    agg: str
    series: list[SeriesBucket] = Field(default_factory=list)
    count: int


class MeasurementMetric(BaseModel):
    """One exact ``(metric, unit)`` pair of a ``list_measurement_metrics`` page.

    Units are never merged or converted: ``kg``, ``KG`` and no unit
    (``unit=None``) are three rows. ``count`` and the latest value cover the
    observations of the pair the caller can read; of equal times the latest is
    the one with the highest id.
    """

    model_config = ConfigDict(extra="ignore")

    metric: str
    unit: str | None = None
    count: int
    latest_value: float
    latest_measured_at: datetime


class MeasurementMetricList(BaseModel):
    """One page of ``list_measurement_metrics`` (memory-cloud v0.225.0+, #3344).

    ``count`` is the number of rows on this page, not of observations. While
    ``has_more`` is true, pass ``next_cursor`` back as ``cursor``.
    """

    model_config = ConfigDict(extra="ignore")

    status: str = "success"
    metrics: list[MeasurementMetric]
    count: int
    has_more: bool
    next_cursor: str | None = None


class MeasurementObservation(BaseModel):
    """One raw observation of a ``list_measurements`` page.

    ``unit`` is ``None`` for one recorded without a unit. The free-form
    ``details`` of :meth:`KaguraClient.record_measurement` are not returned.
    ``memory_id`` is the memory it was stored with (``observations`` of
    :meth:`KaguraClient.remember`), ``None`` for a standalone one; an
    observation of a memory the caller cannot read now is not listed.
    """

    model_config = ConfigDict(extra="ignore")

    id: str
    metric: str
    value: float
    unit: str | None = None
    measured_at: datetime
    memory_id: str | None = None


class MeasurementList(BaseModel):
    """One page of ``list_measurements`` (memory-cloud v0.225.0+, #3344).

    Newest first; equal times by descending id. ``count`` is the number of
    rows on this page. While ``has_more`` is true, pass ``next_cursor`` back
    as ``cursor`` with the same filters.
    """

    model_config = ConfigDict(extra="ignore")

    status: str = "success"
    measurements: list[MeasurementObservation]
    count: int
    has_more: bool
    next_cursor: str | None = None


# ---------------------------------------------------------------------------
# Duplicate detection models (v0.6.1)
# ---------------------------------------------------------------------------


class DuplicateMemoryInfo(BaseModel):
    """Memory info for duplicate pair display."""

    id: str
    summary: str
    type: str
    created_at: datetime


class DuplicatePair(BaseModel):
    """A pair of similar memories."""

    memory_a: DuplicateMemoryInfo
    memory_b: DuplicateMemoryInfo
    similarity: float


class DuplicatesResponse(BaseModel):
    """Response from duplicate detection endpoint."""

    pairs: list[DuplicatePair]
    total_pairs: int
    threshold: float
    memories_scanned: int


# ---------------------------------------------------------------------------
# Resource Token models
# ---------------------------------------------------------------------------


class ResourceTokenCreate(BaseModel):
    """Request model for creating a resource token."""

    resource_id: str = Field(..., min_length=1, max_length=255)
    description: str | None = None
    quota_events_per_hour: int = Field(default=1000, ge=1, le=10000)


class ResourceTokenUpdate(BaseModel):
    """Request model for updating a resource token."""

    description: str | None = None
    quota_events_per_hour: int | None = Field(default=None, ge=1, le=10000)


class ResourceTokenResponse(BaseModel):
    """Resource token metadata (no plaintext token).

    ``id`` is an int before server v0.89.0 and an opaque ``rtok_…`` string
    from v0.89.0 on (memory-cloud#1008).
    """

    id: int | str
    resource_id: str
    description: str | None = None
    quota_events_per_hour: int
    created_by: str | None = None
    created_at: datetime
    last_used_at: datetime | None = None
    is_active: bool
    status: Literal["active", "revoked"]


class ResourceTokenCreateResponse(ResourceTokenResponse):
    """Resource token creation response (includes plaintext token, shown once)."""

    token: str


class PaginatedResourceTokensResponse(BaseModel):
    """Paginated list of resource tokens."""

    tokens: list[ResourceTokenResponse]
    total: int
    limit: int
    offset: int


class ResourceSetupResponse(BaseModel):
    """Atomic resource setup response (server v0.14+).

    Returned by ``ResourceClient.setup_resource()`` and
    ``KaguraClient.setup_resource()``, which create a Context, Resource entity,
    and ingestion token in a single transaction. The plaintext ``token`` is
    shown only once — save it immediately.
    """

    context_id: str
    context_name: str
    resource_id: str
    token: str
    token_id: int | str  # opaque ``rtok_…`` string from server v0.89.0
    warning: str | None = None


class ResourceEventRequest(BaseModel):
    """Request model for resource event ingestion."""

    op: Literal["upsert", "delete"]
    doc_id: str = Field(..., min_length=1, max_length=255)
    version: int | None = Field(default=None, ge=1)
    payload: dict[str, Any] | None = None
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=255)
    event_metadata: dict[str, Any] = Field(default_factory=dict)
    importance: float | None = Field(default=None, ge=0.0, le=1.0)


class ResourceEventResponse(BaseModel):
    """Response from single event ingestion."""

    status: str = "success"
    event_id: int
    queued: bool = True
    estimated_indexing_time_seconds: int | None = None


class ResourceEventBatchRequest(BaseModel):
    """Request model for batch event ingestion."""

    events: list[ResourceEventRequest] = Field(..., min_length=1, max_length=100)


class ResourceEventBatchResponse(BaseModel):
    """Response from batch event ingestion.

    Each ``errors`` row is ``{index, doc_id, error}``: the event's position
    in the batch, its ``doc_id`` and a message (e.g. ``"Duplicate version
    3"``, ``"Payload too large: … bytes"``). The REST batch route keeps this
    historic shape (checked against v0.141.0); the ``cause`` / ``constraint`` /
    ``correlation_id`` / ``help`` fields memory-cloud v0.82.0 (#1742) added
    to failed events are on the MCP ``ingest_events`` tool only. Rows stay
    plain mappings.
    """

    status: str = "success"
    created_count: int
    failed_count: int = 0
    event_ids: list[int] = Field(default_factory=list)
    errors: list[dict[str, Any]] = Field(default_factory=list)


class ResourceEventRecord(BaseModel):
    """A single ingested event row returned by ``list_resource_events``.

    Mirrors the server's ``ResourceEventRecord`` for
    ``GET /api/v1/resources/{resource_id}/events``. This is the full
    read shape — distinct from :class:`ResourceEventItem`, the 5-field
    minimal row embedded in :class:`IndexerStatusResponse.recent_events`.
    """

    id: int
    op: Literal["upsert", "delete"]
    doc_id: str
    version: int | None = None
    idempotency_key: str | None = None
    importance: float | None = None
    created_at: datetime | None = None
    payload: dict[str, Any] | None = None
    event_metadata: dict[str, Any] = Field(default_factory=dict)
    payload_bytes: int | None = None
    payload_truncated: bool = False


class ResourceEventsListResponse(BaseModel):
    """Paginated resource events response.

    Mirrors the server's ``ResourceEventsResponse``: a page of events
    plus an opaque ``next_cursor`` (``None`` on the last page). Pass the
    cursor back to :meth:`ResourceClient.list_resource_events` to page
    forward. Unlike the ``limit``/``offset`` token list, events use
    ``limit``/``cursor`` pagination.
    """

    events: list[ResourceEventRecord] = Field(default_factory=list)
    next_cursor: str | None = None


class ResourceImpactResponse(BaseModel):
    """Resource impact statistics per resource_id."""

    resource_id: str
    token_count: int
    memory_count: int
    current_schema_version: int | None = None


class FieldDefinition(BaseModel):
    """Field metadata definition within a resource schema."""

    name: str
    type: Literal["text", "number", "boolean", "date", "array", "object"]
    description: str
    classification: Literal["public", "internal", "pii", "confidential"] = "public"
    index_hint: str = ""
    unit: str | None = None
    enum_values: list[str] | None = None
    example: str | None = None
    required: bool = False


class ResourceSchemaResponse(BaseModel):
    """Resource schema with field definitions (schema registry)."""

    resource_id: str
    schema_version: int
    field_definitions: list[FieldDefinition]
    created_at: datetime


# ============================================================================
# Resource list (workspace-scoped, server v0.14+)
# ============================================================================


class ResourceListItem(BaseModel):
    """Single resource entry in the workspace resource list.

    ``context_id`` and ``context_name`` are ``None`` for a resource whose
    contexts have all been deleted while it still holds active tokens
    (server v0.94.0+, kagura-ai/memory-cloud#1863): the server lists such a
    row only so those tokens stay reachable, and revoking the resource's
    last token removes the row. ``context_display_name`` is ``None`` then
    too, and whenever the context has no display name.
    """

    resource_id: str
    context_id: str | None = None
    context_name: str | None = None
    context_display_name: str | None = None
    token_count: int
    memory_count: int
    current_schema_version: int | None = None
    created_at: datetime
    updated_at: datetime


class ResourceListResponse(BaseModel):
    """Workspace resource list response (non-paginated; server caps at < 50)."""

    resources: list[ResourceListItem]
    total: int


# ============================================================================
# Indexer status (server v0.14+)
# ============================================================================


IndexerJobStatus = Literal["idle", "queued", "running", "failed"]
"""Known indexer job statuses. Mirrors the server-side CHECK constraint on
``indexer_state.job_status``.

Documents the known values only: :attr:`IndexerState.job_status` is typed
``str`` so a status a newer server adds does not break
``get_indexer_status`` (#250)."""


IndexerSkippedReason = Literal[
    "no_pending_events",
    "schema_not_found",
    "context_not_found",
    "empty_valid_points",
    "resource_entity_missing",
    "memories_per_day_exceeded",
    "plan_suspended",
    "memory_limit_exceeded",
]
"""Known reasons the indexer records under ``metrics.skipped_reason`` when a
run was skipped. ``memories_per_day_exceeded`` (server v0.68.0+,
memory-cloud #1549) means the batch was deferred until the workspace's daily
memory quota resets (UTC). ``plan_suspended`` (the plan no longer carries
this ingest) and ``memory_limit_exceeded`` (the workspace memory limit is
reached) arrived in server v0.99.0 (memory-cloud #1939).

Documents the known values only: :attr:`IndexerStateMetrics.skipped_reason`
is typed ``str`` (#250). The server nulls reasons *it* does not know, but a
reason newer than this SDK arrives verbatim — and must stay a string, since
``None`` on this field means the last run was not skipped."""


class IndexerStateMetrics(BaseModel):
    """Per-run indexer metrics, flattened from the server JSONB column.

    ``skipped_reason`` is set only when the last run was skipped; see
    :data:`IndexerSkippedReason` for the known values.

    ``failed_events`` (memory-cloud v0.135.0+, #2254) counts the events that
    failed and were neither run again nor cleared by an operator, capped at
    20. An event below ``last_offset`` is not retried: an operator rewinds
    the indexer to replay it. Since v0.139.0 (#2477) the count stays until
    an operator clears or rewinds it (v0.135.0-v0.138.x emptied it on the
    next clean batch). ``0`` on older servers.
    """

    applied_upserts: int = 0
    applied_deletes: int = 0
    errors: int = 0
    failed_events: int = 0
    skipped_reason: str | None = None


class IndexerState(BaseModel):
    """Indexer state snapshot for one resource.

    ``job_status`` is a ``str`` for forward compatibility; see
    :data:`IndexerJobStatus` for the known values.
    """

    job_status: str
    last_run_at: datetime | None = None
    next_run_at: datetime | None = None
    active_version: int
    last_offset: int
    lag_seconds: float | None = None
    metrics: IndexerStateMetrics


class ResourceEventItem(BaseModel):
    """Single row in the indexer's recent ingest events list."""

    id: int
    op: Literal["upsert", "delete"]
    doc_id: str
    version: int | None = None
    created_at: datetime | None = None


class IndexerStatusResponse(BaseModel):
    """Response body for ``GET /api/v1/resources/{resource_id}/indexer-status``.

    ``state`` is ``None`` when the indexer has never run for this resource
    (the endpoint still returns 200 in that case). A 404 means the resource
    slug does not exist in the caller's workspace.

    ``pending_events`` (memory-cloud v0.186.0+, #3038) counts the resource's
    events the indexer has not applied yet: those after
    ``state.last_offset``, or all of them when ``state`` is ``None``; 0 once
    the indexer has caught up. ``None`` from an older server, or when the
    server has no resource row for the slug (``recent_events`` is then empty).
    """

    resource_id: str
    state: IndexerState | None = None
    recent_events: list[ResourceEventItem] = Field(default_factory=list)
    pending_events: int | None = None


# ---------------------------------------------------------------------------
# Sleep Maintenance (issue #85)
# ---------------------------------------------------------------------------


SleepRunStatus = Literal["running", "completed", "degraded", "failed", "cancelled", "rolled_back"]
"""Known Sleep run statuses. Mirrors the server's ``valid_sleep_report_status``
CHECK constraint; ``degraded`` arrived in memory-cloud v0.43.0 (#1183).

Documents the known values only: ``SleepReport.status`` and
``RollbackResult.status`` are typed ``str`` so a status a newer server adds
does not break ``get_sleep_history`` (#250)."""


SleepReportSource = Literal["sleep", "analysis"]
"""Known values of ``SleepReport.source`` (memory-cloud v0.138.0+, #2219).

``sleep`` is a Sleep Maintenance run; ``analysis`` is the row a Memory
Analysis run writes to record its LLM spend: no Sleep phase ran under it,
it has no Sleep actions and ``rollback_sleep_run`` refuses it with
``analysis_report`` (v0.140.0+, #2547).
Documents the known values only: the field is typed ``str``."""


class SleepReport(BaseModel):
    """Summary of a Sleep Maintenance run, returned by ``get_sleep_history``.

    ``status`` is a ``str`` for forward compatibility; see
    :data:`SleepRunStatus` for the known values. ``degraded`` means the run
    finished but some judge-LLM calls failed (server v0.43.0+) or a phase
    failed (v0.46.0+) — its merges/promotions still happened, so it stays
    rollbackable.
    ``llm_call_failures`` is the judge-LLM failure count behind a
    ``degraded``/``failed`` grade; ``None`` from servers older than v0.43.0.
    ``llm_calls_made`` counts successful calls only since memory-cloud
    v0.112.0 (#2060), so it reads lower than an older server's count for
    the same traffic.
    ``source`` (memory-cloud v0.138.0+, #2219) is ``"sleep"`` or
    ``"analysis"`` (see :data:`SleepReportSource`); ``None`` on older
    servers. Typed ``str`` for forward compatibility.
    ``budget_limited_phases`` (memory-cloud v0.186.0+, #3019) maps each phase
    that ran short of its budget to ``"skipped"`` or ``"cut"`` (plain
    ``str``); ``{}`` when none did, ``None`` on older servers. The server
    derives it when the report is read, so it is set on reports written
    before v0.186.0 too.
    """

    report_id: str
    context_id: str | None = None
    status: str
    started_at: datetime | None = None
    completed_at: datetime | None = None
    memories_processed: int
    edges_created: int
    memories_merged: int
    memories_promoted: int
    llm_calls_made: int
    llm_tokens_used: int
    llm_call_failures: int | None = None
    source: str | None = None
    budget_limited_phases: dict[str, str] | None = None


class SleepAction(BaseModel):
    """One audit log entry from a Sleep Maintenance run.

    ``action_type`` and ``phase`` are free-form strings — the server may add
    new types over time. Known ``action_type`` values include ``create_edge``,
    ``merge``, ``update_importance``, ``promote``, ``archive``, ``flag`` and
    ``index_related`` (memory-cloud v0.153.0+, #2728: an entry of the opt-in
    Sleep related index, undone by ``rollback_sleep_run``) and
    ``apply_supersede`` (v0.188.0+, #3020: a verified supersede suggestion
    turned into a link, undone by ``rollback_sleep_run``). From v0.213.0
    (#3245) the experimental Sleep jobs, off by default, add ``lane_pick``
    (a memory retyped to ``fact`` for the user facts lane), ``lane_evict`` (a
    pick taken back) and ``lane_ask`` (a question for the user), all in phase
    ``lane_select``, and ``bundle_write`` / ``bundle_drop`` (a topic bundle
    written or removed) in phase ``topic_bundle``. ``rollback_sleep_run``
    undoes ``lane_pick``, ``lane_ask`` and ``bundle_write``, and leaves
    ``lane_evict`` and ``bundle_drop`` as they are.
    ``details`` is a generic dict whose shape depends on ``action_type``.

    An action too large for its page (memory-cloud v0.82.0+, #1743) comes
    without ``details``: ``details`` is ``None``, ``details_omitted`` is
    ``True`` and ``details_total_chars`` gives the size it would have had.
    """

    id: str
    phase: str
    action_type: str
    memory_id: str | None = None
    target_id: str | None = None
    details: dict[str, Any] | None = None
    created_at: datetime | None = None
    details_omitted: bool = False
    details_total_chars: int | None = None


class SleepReportDetail(SleepReport):
    """Full Sleep Maintenance report with audit log, returned by ``get_sleep_report``.

    Extends ``SleepReport`` with per-phase result blobs and the per-action
    audit log. Fields ending in ``_result`` are server-side phase outputs
    kept as raw dicts because their shape evolves with the maintenance
    pipeline.

    Since memory-cloud v0.82.0 (#1743) ``actions`` is one page of the run's
    actions in id order: ``action_count`` is the run's total,
    ``actions_has_more`` says more actions follow, and
    ``actions_next_cursor`` is the ``actions_cursor`` for the next page
    (``None`` on the last page). Older servers send every action and
    neither paging field. ``note`` (v0.140.0+, #2547) is set on an analysis
    report (``source="analysis"``): Memory Analysis spend with no Sleep
    actions, so there is nothing to roll back.

    ``withheld`` (memory-cloud v0.213.0+, #3245) says that the report is not
    complete for this credential: ``{lane_select_actions, reason, help}``,
    where ``lane_select_actions`` counts the ``lane_select`` actions left out
    of ``actions`` and ``action_count`` and ``reason`` is
    ``own_credential_required``. Only the person's own credential reads them
    (not an agent-bound, delegated or connector key).
    ``importance_result["lane_select"]`` is left out in the same case, so the
    count can be 0 when only that was withheld. ``None`` when nothing was
    withheld, from an older server and when it cannot be read. The two
    experimental phases report inside existing blobs: ``lane_select`` in
    ``importance_result`` and ``topic_bundle`` in ``consolidation_result``;
    both names can be keys of ``budget_limited_phases``.
    """

    memories_flagged: int
    embedding_calls_made: int
    error_message: str | None = None
    edge_discovery_result: dict[str, Any] | None = None
    dedup_result: dict[str, Any] | None = None
    merge_retention_result: dict[str, Any] | None = None
    importance_result: dict[str, Any] | None = None
    consolidation_result: dict[str, Any] | None = None
    reindex_result: dict[str, Any] | None = None
    actions: list[SleepAction] = Field(default_factory=list)
    action_count: int
    actions_has_more: bool = False
    actions_next_cursor: str | None = None
    note: str | None = None
    withheld: Annotated[dict[str, Any] | None, _fail_open(None)] = None


class RollbackSummary(BaseModel):
    """Per-category counts of actions reversed by ``rollback_sleep_run``.

    ``merges_unreversible`` (server v0.61.0+) counts recorded merges the
    rollback could not reverse because a later write changed the edge.
    Each one is also an ``errors`` entry, so a non-zero count means the
    server answered ``partial_rollback``: read it from
    :class:`~kagura_memory.exceptions.KaguraPartialRollbackError`'s
    ``summary`` — on :class:`RollbackResult` it is always 0.
    ``importance_kept`` / ``promotions_kept`` (server v0.66.0+) are
    by-design skips, not errors: the memory was pinned, forgotten or
    deleted since the run, so its recorded change is left standing.
    ``chunks_requeued`` (#2061) / ``points_requeued`` (#2065) (server
    v0.112.0+) count restored memories whose content chunks / vector could
    not be written during the rollback and were queued for the embedding
    sweep to rebuild — the restore itself went through, so they are not
    errors either. ``related_indexes_reverted`` (server v0.153.0+, #2728)
    counts the ``index_related`` actions of the opt-in Sleep related index
    (``SLEEP_RELATED_INDEX_ENABLED``) that were undone; the server sends it
    only when at least one was, so it reads 0 otherwise.
    ``supersede_links_reversed`` / ``supersede_links_kept`` /
    ``supersede_candidates_restored`` (server v0.188.0+, #3020) count the
    ``apply_supersede`` actions of a run that turned verified supersede
    suggestions into links (the deployment switch
    ``sleep_supersede_apply_enabled``, off by default): links removed (or the
    edge they retyped put back), links left standing, and suggestions
    restored. The server sends them only for a run with such actions, so
    they read 0 otherwise.
    The eight ``lane_*`` / ``bundles_*`` counters (server v0.213.0+, #3245)
    belong to the experimental Sleep jobs, are sent only when the run has
    such actions and read 0 otherwise: ``lane_picks_reversed`` (the memory's
    old type is back) / ``lane_picks_kept`` (answered, retyped or taken back
    since), ``lane_evictions_kept`` (a pick Sleep took back stays taken
    back), ``lane_questions_withdrawn`` (open questions) /
    ``lane_questions_kept`` (expired or withdrawn already),
    ``lane_answers_kept`` (the person's answers stand),
    ``bundles_reverted`` / ``bundles_kept`` (topic bundles). The ``_kept``
    ones are by design, not errors.
    Failed undo steps are listed in ``errors``.
    """

    edges_deleted: int = 0
    merges_reversed: int = 0
    merges_unreversible: int = 0
    importance_restored: int = 0
    promotions_reversed: int = 0
    importance_kept: int = 0
    promotions_kept: int = 0
    archives_restored: int = 0
    chunks_requeued: int = 0
    points_requeued: int = 0
    related_indexes_reverted: int = 0
    supersede_links_reversed: int = 0
    supersede_links_kept: int = 0
    supersede_candidates_restored: int = 0
    lane_picks_reversed: _CountOrZero = 0
    lane_picks_kept: _CountOrZero = 0
    lane_evictions_kept: _CountOrZero = 0
    lane_questions_withdrawn: _CountOrZero = 0
    lane_questions_kept: _CountOrZero = 0
    lane_answers_kept: _CountOrZero = 0
    bundles_reverted: _CountOrZero = 0
    bundles_kept: _CountOrZero = 0
    errors: list[str] = Field(default_factory=list)


class RollbackResult(BaseModel):
    """Result of ``rollback_sleep_run`` on a successful (no-error) run.

    ``status`` is ``"rolled_back"`` today; typed ``str`` like
    ``SleepReport.status``. A rollback with failed steps raises
    :class:`~kagura_memory.exceptions.KaguraPartialRollbackError` instead.
    """

    report_id: str
    status: str
    rollback_summary: RollbackSummary


# ---------------------------------------------------------------------------
# Edge model
# ---------------------------------------------------------------------------


class Edge(BaseModel):
    """A neural memory edge between two memories.

    Represents a directed link from ``source_id`` to ``target_id`` with a
    semantic ``edge_type`` and a ``weight``/``confidence`` pair. Edges are
    created either by users (manual curation) or by server-side processes
    (Sleep Maintenance, k-NN seeding, declared links, tag co-occurrence).

    Note:
        ``edge_type`` is intentionally typed as ``str`` (not a ``Literal``)
        because the server's ``VALID_EDGE_TYPES`` set is open-ended and grows
        with new auto-discovery processes (currently 7 values:
        ``neural_association``, ``related_to``, ``depends_on``,
        ``learned_from``, ``semantic_similarity``, ``declared_link``,
        ``tag_cooccurrence``). The server is the authority on validation.
    """

    model_config = ConfigDict(extra="ignore")

    source_id: str
    target_id: str
    edge_type: str
    weight: float = Field(ge=0.0, le=3.0)
    confidence: float = Field(ge=0.0, le=1.0)
    created_at: datetime | None = None
    last_updated: datetime | None = None


# ---------------------------------------------------------------------------
# Tag vocabulary (server v0.15.4+, SDK issue #620; server origin #614)
# ---------------------------------------------------------------------------


class TagInfo(BaseModel):
    """A tag with its usage count and last-used timestamp.

    Mirrors the wire shape of the server's ``RelatedTagItem`` as emitted by
    the ``list_tags`` MCP tool. ``sample_summary`` from the server-side
    pydantic model is intentionally omitted because no MCP tool sends it:
    ``list_tags`` never populated it, and ``recall``'s ``related_tags``
    carries only ``{tag, count}`` since memory-cloud v0.73.0 (#1599). The
    schema is otherwise aligned so callers can unify their tag-info type
    between the two surfaces.
    """

    model_config = ConfigDict(extra="ignore")

    tag: str
    count: int
    last_used_at: datetime | None = None


class ListTagsResponse(BaseModel):
    """Response from ``list_tags``: tag vocabulary for a context.

    ``has_more`` (memory-cloud v0.82.0+, #1743) is ``True`` when more tags
    matched than this reply holds: the MCP tool returns at most 200 tags
    whatever the ``limit``. There is no cursor — narrow with ``prefix`` or
    ``min_count``. Always ``False`` on a ``with_tags`` drill-down (the REST
    route returns up to ``limit`` tags and reports nothing) and on older
    servers.
    """

    model_config = ConfigDict(extra="ignore")

    context_id: str
    context_name: str
    tags: list[TagInfo] = Field(default_factory=list)
    total: int
    has_more: bool = False


class ContextTagsResponse(BaseModel):
    """Internal response from ``GET /api/v1/contexts/{id}/tags`` (#273).

    ``list_tags`` reshapes it into :class:`ListTagsResponse`. Not exported;
    it carries the server model's name, which a drift error reports.
    Unlike the MCP tool, the route sends no ``context_name`` before
    memory-cloud v0.77.0 (memory-cloud#1669), and it adds a
    ``sample_summary`` per tag, which :class:`TagInfo` drops.
    """

    model_config = ConfigDict(extra="ignore")

    context_id: str
    context_name: str | None = None
    tags: list[TagInfo]
    total: int


# ---------------------------------------------------------------------------
# File objects (server v0.15.1+)
# ---------------------------------------------------------------------------


class FileObject(BaseModel):
    """File metadata returned by upload / list / dedup operations.

    Mirrors the server's ``FileObjectOut``. The ``workspace_id`` field
    name is preserved on the wire; SDK public methods accept the same
    value as ``context_id`` for vocabulary consistency with the rest of
    the SDK.

    ``status`` is typed as ``str`` (not a ``Literal``) because the server
    may add new lifecycle states over time. Known values today:
    ``reserved``, ``uploaded``, ``confirmed``.

    ``context_id`` is the owning context a file is bound to for access
    control (server v0.41.0+). It is ``None`` for legacy/workspace-scoped
    files that were uploaded with no binding context — those stay fully
    listable and accessible to the workspace.

    ``scan_status`` is the upload malware scan's state (memory-cloud
    v0.160.0+, #565), a plain ``str``: ``unscanned`` (uploaded while scanning
    was off; downloadable), ``pending`` (being scanned: ``download_url``
    raises :class:`~kagura_memory.exceptions.KaguraFileScanPendingError`
    until it finishes), ``clean``, ``infected`` or ``error`` (blocked:
    :class:`~kagura_memory.exceptions.KaguraFileBlockedError`). ``None`` on
    an older server.

    ``extra="ignore"`` is explicit (matching the other wire-shape response
    models): a strict model would 500 the SDK the moment the server adds a
    field, so forward-compat tolerance is a deliberate contract, not an
    accident of the pydantic default.
    """

    model_config = ConfigDict(extra="ignore")

    id: str
    workspace_id: str
    filename: str
    content_type: str
    size_bytes: int
    sha256: str
    status: str
    created_at: datetime
    uploaded_at: datetime | None = None
    context_id: str | None = None
    scan_status: str | None = None


class FileReserveResponse(BaseModel):
    """Internal response from ``POST /api/v1/files/reserve``."""

    file_id: str
    upload_url: str
    expires_at: datetime


class FileDownloadUrlResponse(BaseModel):
    """Internal response from ``GET /api/v1/files/{file_id}/download-url``."""

    download_url: str


class FileListResponse(BaseModel):
    """Paginated list of files.

    ``next_cursor`` is forward-compatible — the current server
    (memory-cloud v0.15.x) returns at most ``limit`` items with no
    cursor field; SDK preserves the field as ``None`` so a future
    server bump can populate it without breaking callers.
    """

    files: list[FileObject]
    next_cursor: str | None = None


# =============================================================================
# File ingestion (Issue #80)
# =============================================================================
# These models are returned by the file-ingestion module
# (``kagura_memory.ingest``) and exposed to CLI users via ``kagura ingest``.
# Heavy parsing dependencies (pymupdf, pillow) are loaded lazily inside the
# ingest subpackage; importing this models module never triggers them.


class CostBreakdown(BaseModel):
    """Cost and token usage for one ingest operation.

    Used both for ``--dry-run`` cost estimation (``is_estimate=True``, no
    network egress to LLM providers) and for the final cost reported by an
    actual ingestion. Token counts are computed via ``litellm.token_counter``
    when possible; ``None`` indicates the counter could not estimate that
    field.
    """

    model_config = ConfigDict(extra="ignore")

    is_estimate: bool = False
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    vision_tokens: int | None = None
    est_usd: float | None = None
    text_provider: str | None = None
    vision_provider: str | None = None


class IngestErrorRecord(BaseModel):
    """A single per-step failure during ingestion.

    Best-effort ingestion collects these in ``IngestResult.errors`` instead
    of aborting. The Exception class for fatal orchestration failures is
    :class:`kagura_memory.exceptions.KaguraIngestError` — these records
    represent recoverable per-section issues.
    """

    model_config = ConfigDict(extra="ignore")

    step: Literal[
        "fetch",
        "extract",
        "chunk",
        "summarize",
        "vision",
        "remember",
        "archive",
    ]
    section_index: int | None = None
    message: str
    exception_type: str | None = None


class IngestResult(BaseModel):
    """Result of a single ``kagura ingest`` invocation.

    Best-effort semantics: a non-empty ``errors`` list does NOT mean the
    overall ingestion failed — partial successes (e.g. 4 of 5 sections
    written) still return a populated result with the error recorded.
    Callers should check ``IngestResult.success`` (or equivalently
    ``overview_id is not None``) to confirm the overview memory was
    created; downstream sections are guaranteed to reference an existing
    overview when present.
    """

    model_config = ConfigDict(extra="ignore")

    is_dry_run: bool = False
    source_uri: str
    source_type: Literal["file", "url"]
    overview_id: str | None = None
    section_ids: list[str] = Field(default_factory=list)
    estimated_section_count: int | None = None
    """Number of sections detected during ``--dry-run`` extraction.

    Populated only by :meth:`FileIngestor.estimate_cost` (the dry-run
    path) where no memories are written and ``section_ids`` is empty.
    The Rich renderer reads this for the dry-run "Sections:" row.
    ``None`` on actual ingest runs — use ``len(section_ids)`` then.
    """
    skipped_images: int = 0
    archived_file_id: str | None = None
    """``FileObject.id`` when the source was archived to file storage, else ``None``.

    ``None`` covers three cases: archival was opt-out (``archive_original=False``),
    no ``FilesClient`` was supplied, or the upload failed (also visible as an
    ``errors[*].step == "archive"`` record).
    """
    cost: CostBreakdown
    warnings: list[str] = Field(default_factory=list)
    errors: list[IngestErrorRecord] = Field(default_factory=list)

    @property
    def success(self) -> bool:
        """True iff the overview memory was created.

        Best-effort design: per-section ``errors`` do NOT flip this to
        ``False``. Callers wanting a stricter "completed cleanly" check
        should combine ``success`` with ``not errors``.
        """
        return self.overview_id is not None


# ---------------------------------------------------------------------------
# Workspace member / invitation management (#225, server v0.42.0+)
# ---------------------------------------------------------------------------


class WorkspaceMember(BaseModel):
    """A workspace member row (#225).

    ``extra="ignore"`` — the server may add fields; ignore them instead of
    breaking deserialization (#222 lesson). The list endpoint populates
    the display/audit fields (``user_name``, ``user_email``,
    ``last_login_at``, ``allowed_context_ids``, ``credentials_status``);
    add/set-role responses carry the minimal ``user_id``/``role``/
    ``joined_at`` shape and leave the rest ``None``.
    ``credentials_status`` stays an untyped mapping — its inner shape is
    server-owned display metadata (key counts / visibility booleans) that
    the SDK forwards without interpreting.

    ``seat_paused`` (memory-cloud v0.100.0+, #1943) is ``True`` for a member
    past the seats the workspace's plan carries: every workspace route
    refuses them (``403 FEAT-001``, ``feature: members``) until the plan
    carries enough seats or a member is removed. The owner always has a
    seat. ``False`` on older servers.
    """

    model_config = ConfigDict(extra="ignore")

    user_id: str
    role: str
    user_name: str | None = None
    user_email: str | None = None
    joined_at: datetime | None = None
    last_login_at: datetime | None = None
    allowed_context_ids: list[str] | None = None
    credentials_status: dict[str, Any] | None = None
    seat_paused: bool = False


class AssignableContext(BaseModel):
    id: str
    name: str
    display_name: str | None = None
    summary: str | None = None
    is_private: bool
    is_own_private: bool = False


class MemberContextAccess(BaseModel):
    user_id: str
    role: str
    allowed_context_ids: list[str] | None
    contexts: list[AssignableContext]


class MemberContextAccessUpdate(BaseModel):
    status: Literal["ok"]
    user_id: str
    allowed_context_ids: list[str] | None


class ContextMember(BaseModel):
    user_id: str
    role: str
    user_name: str | None = None
    user_email: str | None = None
    added_at: str | None = None
    is_workspace_admin: bool = False
    access_list_extended: bool = False


class WorkspaceInvitation(BaseModel):
    """A workspace invitation (#225). Non-strict like :class:`WorkspaceMember`.

    Server shape (``WorkspaceInvitationResponse``): ``id`` is an integer
    before server v0.89.0 and an opaque ``winv_…`` string from v0.89.0 on
    (memory-cloud#1008); there is no ``status`` field — pending is derived from
    ``is_accepted``/``is_expired``. ``token``/``invitation_url`` are bearer
    join-credentials: the server nulls them on programmatic LIST responses,
    so they are optional here and the CLI prints them only on create.
    """

    model_config = ConfigDict(extra="ignore")

    id: int | str
    email: str | None = None
    role: str
    token: str | None = None
    invitation_url: str | None = None
    is_accepted: bool = False
    is_expired: bool = False
    created_at: datetime | None = None
    expires_at: datetime | None = None
    allowed_context_ids: list[str] | None = None


class MemberAPIKey(BaseModel):
    """A member API key row (#201, server v0.42.0+). Non-strict.

    Server shape (``MemberAPIKeyResponse``): ``id`` is an integer before
    server v0.89.0 and an opaque ``akey_…`` string from v0.89.0 on
    (memory-cloud#1008); the plaintext field is named ``plaintext_key`` — non-null ONLY in the
    mint 201 response. Owner-provisioned keys are force-hidden at
    creation, so no later call ever returns the plaintext.

    ``default_context_id`` / ``default_context_name`` (memory-cloud
    v0.118.0+, #2188) are the key's MCP default context; the name is
    ``None`` when none is set or the caller cannot read that context.
    ``agent_id`` (v0.118.0+) is set when the key is bound to an agent (such
    a key carries no default context: the agent's default binding applies).
    ``connector_id`` (v0.129.0+, #2299) is set when the key is a connector's
    shared key; ``None`` for an ordinary key. All four are ``None`` on older
    servers.

    ``issued_by_other`` (memory-cloud v0.196.0+) is ``True`` when an account
    other than the holder issued the key — a workspace owner minted it with
    :meth:`WorkspaceClient.mint_member_key
    <kagura_memory.workspace_client.WorkspaceClient.mint_member_key>`, or it is
    a connector key another administrator rotated before memory-cloud 0.196.0
    (from 0.196.0 a rotated key is its holder's own, whoever rotates it).
    Such a key acts as a member at most: the holder's private contexts answer
    404, owner-only and workspace administration operations 403
    (``AUTH-101``; MCP ``permission_denied``), and its role in a context is
    capped at editor. The holder can revoke it,
    and a key the holder regenerates is the holder's own again. ``False``
    when absent (an older server).
    """

    model_config = ConfigDict(extra="ignore")

    id: int | str
    name: str
    key_prefix: str
    plaintext_key: str | None = None
    is_visible: bool = False
    visibility_expires_at: datetime | None = None
    created_at: datetime | None = None
    last_used_at: datetime | None = None
    revoked_at: datetime | None = None
    expires_at: datetime | None = None
    bound_context_id: str | None = None
    default_context_id: str | None = None
    default_context_name: str | None = None
    agent_id: str | None = None
    connector_id: str | None = None
    issued_by_other: bool = False


# ---------------------------------------------------------------------------
# Workspace operation history (#332, server v0.154.0+, memory-cloud#2739)
# ---------------------------------------------------------------------------


OperationHistoryTargetType = Literal[
    "memory", "context", "member", "credential", "integration", "sleep", "workspace"
]
"""``target_type`` values of the operation history at memory-cloud v0.213.0.

``workspace`` needs v0.213.0+ (#3260); an older server refuses it (422).

A type hint for :meth:`WorkspaceClient.list_operation_history`'s
``target_type`` filter only: the SDK does not check it, so a value a newer
server adds is sent as given (the server refuses an unknown one)."""

OperationHistoryOutcome = Literal["success", "failure", "denied"]
"""``outcome`` values of the operation history at memory-cloud v0.155.0.

A type hint only, like :data:`OperationHistoryTargetType`."""


class OperationHistoryItem(BaseModel):
    """One event of a workspace's operation history (memory-cloud v0.154.0+).

    The server stores identifiers, timestamps, allowlisted operation and
    outcome values, counts and changed-field NAMES only — never memory
    bodies, changed values, e-mail addresses, credential names or secrets.
    ``actor_name`` is resolved live (``None`` once the account is gone).

    ``principal_kind`` (``session`` | ``api_key`` | ``oauth`` |
    ``resource_token`` | ``management_grant`` | ``system`` | ``unknown``),
    ``surface`` (``web`` | ``api`` | ``mcp`` | ``system`` | ``unknown``),
    ``operation`` (see :meth:`WorkspaceClient.list_operation_history`),
    ``target_type`` (:data:`OperationHistoryTargetType`) and ``outcome``
    (:data:`OperationHistoryOutcome`) are plain ``str``: the values listed
    are those of v0.213.0, and a newer one parses. ``credential_id`` /
    ``client_id`` are the non-secret public id of the API key or the
    registered OAuth client of a programmatic call; a shared credential's
    owner (``actor_user_id``) is not asserted to be the physical caller.
    ``subject_user_id`` is the affected member, apart from actor and target.
    ``count`` is the number of changes the event stands for (bulk and Sleep
    events carry more than one). Keys a newer server adds are ignored.
    """

    model_config = ConfigDict(extra="ignore")

    id: str
    occurred_at: datetime
    context_id: str | None = None
    actor_user_id: str | None = None
    actor_name: str | None = None
    subject_user_id: str | None = None
    agent_id: str | None = None
    principal_kind: str
    credential_id: str | None = None
    client_id: str | None = None
    surface: str
    operation: str
    target_type: str
    target_id: str | None = None
    outcome: str
    count: int
    changed_fields: list[str]


class OperationHistoryPage(BaseModel):
    """One page of :meth:`WorkspaceClient.list_operation_history` (v0.154.0+).

    ``items`` come newest first (event time, then event id). ``total``
    counts every match of the filters across pages but stops at 1,000:
    above that it is 1000 and ``total_capped`` is ``True``, while paging
    still reaches every match. ``next_cursor`` is the opaque ``cursor`` for
    the next page, ``None`` on the last one. ``retention_days`` is the
    workspace's effective window (90 days plus its add-on); older events
    are not returned. ``offers_daily_limit_resets`` (v0.213.0+, #3260) is
    ``True`` where the deployment offers daily creation limit resets, so
    ``workspace.daily_limit_reset`` events can occur; the server leaves it
    out otherwise, which reads ``False``. Keys a newer server adds are
    ignored.
    """

    model_config = ConfigDict(extra="ignore")

    items: list[OperationHistoryItem]
    total: int
    total_capped: bool = False
    next_cursor: str | None = None
    retention_days: int
    offers_daily_limit_resets: _FlagOrFalse = False


# ---------------------------------------------------------------------------
# Agent bootstrap (#231, server v0.49.0+, RFC-0002 P0-3)
# ---------------------------------------------------------------------------


AgentBootstrapComponentName = Literal["pinned", "recall", "upcoming", "state", "policy"]
"""Valid values for ``get_agent_bootstrap``'s ``include`` component selector.

Mirrors the server's closed component set; the server rejects unknown
names with ``invalid_arguments``."""


def _bootstrap_payload(
    *,
    context_id: str | None,
    session_id: str | None,
    query: str | None,
    recall_k: int | None,
    pinned_cap: int | None,
    upcoming_until: str | None,
    include: list[AgentBootstrapComponentName] | None,
    max_chars: int | None,
) -> dict[str, Any]:
    """Build the omit-when-None bootstrap payload shared by both surfaces.

    ``KaguraClient.get_agent_bootstrap`` (MCP tool arguments) and
    ``AgentsClient.bootstrap`` (REST JSON body) carry the same eight
    optional keys; a single builder keeps the two surfaces in lockstep —
    ``agent_id`` stays transport-specific (MCP argument vs URL path).
    Lives beside the bootstrap models because it IS the request half of
    this wire contract.

    Raises:
        ValueError: ``max_chars`` is not an integer in [10,000, 100,000].
    """
    payload: dict[str, Any] = {}
    if context_id is not None:
        payload["context_id"] = context_id
    if session_id is not None:
        payload["session_id"] = session_id
    if query is not None:
        payload["query"] = query
    if recall_k is not None:
        payload["recall_k"] = recall_k
    if pinned_cap is not None:
        payload["pinned_cap"] = pinned_cap
    if upcoming_until is not None:
        payload["upcoming_until"] = upcoming_until
    if include is not None:
        payload["include"] = include
    if max_chars is not None:
        _validate_max_chars(max_chars)
        payload["max_chars"] = max_chars
    return payload


class AgentBootstrapBinding(BaseModel):
    """The context binding a bootstrap resolved (``agent.binding``).

    ``is_default`` is ``True`` when the context came from the agent's
    default binding (no explicit ``context_id`` was passed).
    """

    model_config = ConfigDict(extra="ignore")

    context_id: str
    is_default: bool = False


class AgentBootstrapAgent(BaseModel):
    """Agent identity block in the bootstrap envelope."""

    model_config = ConfigDict(extra="ignore")

    agent_id: str
    name: str
    binding: AgentBootstrapBinding | None = None


class AgentBootstrapCorrelation(BaseModel):
    """Correlation block (RFC-0002 P0-4) — session/run/trace identifiers.

    ``session_id`` echoes the bootstrap argument when given, else the
    server's baggage-derived session id. ``run_id``/``trace_id``/``span_id``
    are populated from the per-request correlation context when present.
    """

    model_config = ConfigDict(extra="ignore")

    agent_id: str | None = None
    session_id: str | None = None
    run_id: str | None = None
    trace_id: str | None = None
    span_id: str | None = None


class AgentBootstrapResponse(BaseModel):
    """Composed envelope from ``get_agent_bootstrap`` (server v0.49.0+).

    One session-start call that rehydrates an agent's cognitive state by
    composing existing primitives. Each entry in ``components`` is
    **fail-soft** and carries its own ``status``: ``"ok"`` (payload
    inherited from the standalone tool — ``load_pinned``, trusted-only
    ``recall``, ``recall_upcoming``, ``get_state``), ``"skipped"`` (e.g.
    recall without a ``query``, with a ``reason``), or ``"error"`` (that
    component failed; the rest still return and the top-level ``degraded``
    flag is set). Component payloads stay dicts because their shapes belong
    to the standalone tools and evolve with them: ``pinned`` lists its rows
    under ``memories``, and since memory-cloud v0.73.0 ``upcoming`` rows
    carry ``trigger`` in place of ``details``, with no opt-out. From
    memory-cloud v0.214.0 (#3288) a ``components["recall"]`` row carries
    ``origin`` when the memory is not the manual write of the principal the
    agent acts for; values and meaning as on :meth:`KaguraClient.recall`.

    ``context`` reuses :class:`ContextDetail` — the server emits the block
    byte-compatible with ``get_context_info`` (``search_config`` is not
    included in bootstrap and keeps its client-side default). Since
    memory-cloud v0.79.0 (#1682) ``instructions`` is the server's static
    quick reference and the context's guide is ``context.usage_guide``.

    ``context_summary_omitted`` is ``True`` when the reply did not fit its
    ``max_chars`` budget and the server left ``context_summary`` out of every
    pinned / recall / upcoming item (memory-cloud v0.82.0+, #1743); a list
    it then had to cut carries ``truncated: True`` in its component.
    """

    model_config = ConfigDict(extra="ignore")

    status: str = "success"
    degraded: bool = False
    agent: AgentBootstrapAgent
    context: ContextDetail | None = None
    instructions: str | None = None
    components: dict[str, dict[str, Any]] = Field(default_factory=dict)
    correlation: AgentBootstrapCorrelation | None = None
    generated_at: datetime | None = None
    context_summary_omitted: bool = False


# ---------------------------------------------------------------------------
# Agent registry + bindings (#235, server v0.49.0+, RFC-0002 P0-1/P0-2)
# ---------------------------------------------------------------------------


def _agent_update_payload(
    *,
    name: str | None,
    description: str | None,
    framework: str | None,
    environment: str | None,
    version: str | None,
    status: str | None,
    enforcement_mode: str | None,
) -> dict[str, Any]:
    """Build the set-only agent-update payload shared by both surfaces.

    ``KaguraClient.update_agent`` (MCP arguments) and
    ``AgentsClient.update_agent`` (REST PATCH body) carry the same seven
    optional fields; one builder keeps them in lockstep (the
    ``_bootstrap_payload`` precedent). ``agent_id`` stays
    transport-specific (MCP argument vs URL path).
    """
    payload: dict[str, Any] = {}
    if name is not None:
        payload["name"] = name
    if description is not None:
        payload["description"] = description
    if framework is not None:
        payload["framework"] = framework
    if environment is not None:
        payload["environment"] = environment
    if version is not None:
        payload["version"] = version
    if status is not None:
        payload["status"] = status
    if enforcement_mode is not None:
        payload["enforcement_mode"] = enforcement_mode
    return payload


def _binding_scope_payload(
    *,
    can_read: bool | None,
    write_policy: str | None,
    is_default: bool | None,
) -> dict[str, Any]:
    """Build the omit-when-None binding scope trio shared by all four sites.

    ``bind_agent_context``/``update_agent_binding`` (MCP) and
    ``bind_context``/``update_binding`` (REST) all carry the same three
    optional scoping fields. When memory-cloud #1286 ships the reserved
    ``allowed_memory_types``/``allowed_source_types`` filters, this is
    the ONE place to add them.
    """
    payload: dict[str, Any] = {}
    if can_read is not None:
        payload["can_read"] = can_read
    if write_policy is not None:
        payload["write_policy"] = write_policy
    if is_default is not None:
        payload["is_default"] = is_default
    return payload


AgentStatus = Literal["active", "suspended", "retired"]
"""Known values of ``Agent.status``; documents them only (the field is ``str``).

``suspended`` is also set by the server, not only by
``update_agent``: since memory-cloud v0.139.0 (#2373 / #2349) removing a
workspace member deletes their agent-bound keys and suspends an active
agent that had no other live key."""


class Agent(BaseModel):
    """A workspace-scoped Agent Registry row (memory-cloud #1274).

    An agent is a registry entry that anchors context bindings,
    agent-bound credentials, bootstrap, and audit correlation — it is a
    resource, NOT a principal (it never authenticates by itself).

    ``status`` (``active`` | ``suspended`` | ``retired``, see
    :data:`AgentStatus`) is the fail-closed kill switch: suspended/retired
    agents cause every key bound to them to be rejected at verify time.
    ``enforcement_mode`` (``shadow`` | ``enforce``) is the binding
    enforcement ramp. Both are typed ``str`` (not ``Literal``) for forward
    compatibility — the server is the authority; request-side params use
    the closed enums.

    In a ``list_agents`` row (memory-cloud v0.82.0+, #1743) ``description``
    is a 200-character preview, with ``description_truncated`` set when it
    was cut; :meth:`KaguraClient.get_agent` returns it whole.
    """

    model_config = ConfigDict(extra="ignore")

    id: str
    workspace_id: str
    name: str
    owner_user_id: str
    status: str
    enforcement_mode: str
    description: str | None = None
    framework: str | None = None
    environment: str | None = None
    version: str | None = None
    last_seen_at: datetime | None = None
    created_at: datetime
    updated_at: datetime
    description_truncated: bool = False


class AgentBinding(BaseModel):
    """An agent→context binding row (memory-cloud #1275).

    Bindings are **purely subtractive scoping**: the effective permission
    for an agent-bound request is the existing RBAC decision ∩ binding —
    ``can_read`` gates reads, ``write_policy`` (``deny`` | ``direct``)
    gates writes. Under ``enforcement_mode="enforce"`` contexts WITHOUT a
    binding row are denied for the agent (default-deny); under
    ``"shadow"`` violations are only logged. ``is_default`` marks the
    agent's bootstrap default binding (max one per agent).

    ``allowed_memory_types`` / ``allowed_source_types`` are reserved for
    memory-cloud #1286 (per-memory enforcement) and arrive as ``None``
    today.
    """

    model_config = ConfigDict(extra="ignore")

    id: str
    agent_id: str
    context_id: str
    can_read: bool
    write_policy: str
    is_default: bool
    allowed_memory_types: list[str] | None = None
    allowed_source_types: list[str] | None = None
    created_by: str
    created_at: datetime
    updated_at: datetime


# ---------------------------------------------------------------------------
# MCP tools/list (#311)
# ---------------------------------------------------------------------------


class ToolListResponse(BaseModel):
    """The ``tools/list`` result :meth:`KaguraClient.get_tool_definitions` returns the tools of.

    Each definition stays a dict (``name``, ``description``, ``inputSchema``,
    ``annotations``, ...), passed through unread. A result without ``tools``
    lists none.
    """

    tools: list[dict[str, Any]] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Tool guardrails (#253, server v0.74.0+, memory-cloud #1619/#1621)
# ---------------------------------------------------------------------------


class ToolTrigger(BaseModel):
    """``details.tool_trigger`` — marks a memory as a tool guardrail.

    A client-side hook injects the memory's summary into the model's context
    when a tool call matches: ``tool`` is a regex **fully** matched against
    the tool name (``"Bash|PowerShell"``, ``"Edit|Write"``,
    ``"mcp__.*__remember"``); ``match`` is an optional regex **searched** in
    the call's subject (the command, file path or argument JSON for
    ``on="pre"``; the error or result text for ``on="result"``). ``on`` is
    ``"pre"`` (default) or ``"result"``; ``action`` is ``"inform"`` (default)
    or ``"block"`` (deny the call, with the summary as the reason).

    For ``on="result"`` on a Kagura tool, match the error envelope's
    ``error`` code (``"error": "capacity_locked"``, ``payload_too_large``,
    ``insufficient_scope`` …), never its message: since memory-cloud
    v0.78.0 (#1684) messages are worded for people and may change, and a
    server failure's message is fixed text that names no cause (the
    envelope's ``cause`` / ``correlation_id`` do).

    The server is the validator and the SDK does not re-implement it: both
    patterns must fit a safe-regex subset shared by Python and JavaScript
    (``tool`` ≤ 128 characters, ``match`` ≤ 200), and ``action="block"``
    needs ``on="pre"`` plus a ``match`` naming at least one literal that
    cannot match the empty string. A rejected trigger raises
    :class:`~kagura_memory.exceptions.KaguraError` whose message carries a
    stable code (``invalid details.tool_trigger: <code>: ...``). Writing one
    needs context **editor** or above and a user credential (an agent-bound
    key is refused with ``tool_trigger_requires_user_credential``).

    ``on`` / ``action`` are typed ``str`` and unknown keys are kept (in
    ``model_extra``) so a read never breaks on a value or key a newer server
    adds — a hook skips a trigger whose ``on`` / ``action`` it does not know.
    On write an unknown key is forwarded like any other, so a misspelt one
    (``mtach=...``) is refused by the server with ``tool_trigger_unknown_key``
    rather than dropped into a broader guardrail than intended.
    """

    model_config = ConfigDict(extra="allow")

    tool: str
    on: str = "pre"
    match: str | None = None
    action: str = "inform"


def _details_with_tool_trigger(
    details: dict[str, Any] | None,
    tool_trigger: ToolTrigger | dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Merge a ``tool_trigger=`` argument into the ``details`` payload.

    Shared by ``remember`` and ``update_memory``. Supplying the trigger both
    ways is rejected rather than silently resolved (the ``--location`` vs
    ``details["location"]`` rule), so neither value is quietly dropped. A
    :class:`ToolTrigger` is dumped without ``None`` fields — the server
    rejects ``"match": null``; a dict is forwarded verbatim for the server to
    validate. The caller's ``details`` dict is never mutated.

    Raises:
        ValueError: ``tool_trigger`` is given and ``details`` already has a
            ``"tool_trigger"`` key.
    """
    if tool_trigger is None:
        return details
    if details is not None and "tool_trigger" in details:
        raise ValueError(
            "Pass the guardrail either as tool_trigger=... or as details['tool_trigger'], not both"
        )
    trigger = (
        tool_trigger.model_dump(exclude_none=True)
        if isinstance(tool_trigger, ToolTrigger)
        else tool_trigger
    )
    return {**(details or {}), "tool_trigger": trigger}


class GuardrailItem(BaseModel):
    """One entry of a :class:`GuardrailSet` — the same shape on both lanes.

    ``summary`` (L1) is the text a hook injects; ``context_summary`` (L2) is
    present on pinned items only. ``tool_trigger`` is the normalized trigger
    on tool-triggered items and ``None`` on pinned ones; a legacy value the
    SDK cannot read as a trigger also reads as ``None`` (skip it). Provenance:
    ``source_type`` and ``authored_by_caller`` (``None`` = unknown) let a
    client label a guardrail someone else wrote.
    """

    model_config = ConfigDict(extra="ignore")

    memory_id: str
    summary: str
    context_summary: str | None = None
    type: str | None = None
    importance: float
    delivery_mode: str | None = None
    tool_trigger: ToolTrigger | None = None
    source_type: str | None = None
    authored_by_caller: bool | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @field_validator("tool_trigger", mode="before")
    @classmethod
    def _unreadable_trigger_is_none(cls, value: Any) -> ToolTrigger | None:
        return _validate_or_none(ToolTrigger, value)


GUARDRAIL_FORMAT = 1
"""The newest ``GuardrailSet.format`` this SDK reads (memory-cloud ``GUARDRAIL_FORMAT``)."""


class GuardrailSet(BaseModel):
    """Response of ``load_guardrails`` — MCP tool and ``POST /api/v1/memory/guardrails``.

    Two independently capped lanes, each ordered ``importance DESC,
    created_at ASC, id ASC`` (keep the order; do not re-sort): ``pinned``
    (``delivery_mode="always"``, bounded by the server's ``pinned_cap``) and
    ``tool_triggered`` (memories carrying ``details.tool_trigger``, bounded by
    ``cap``). Both are trusted-tier only — connector-ingested memories are
    never served. A memory that is both pinned and tool-triggered appears in
    both lists; dedupe by ``memory_id`` before injecting.

    **Never a silent truncation**: ``pinned_truncated`` /
    ``tool_triggered_truncated`` say which lane is incomplete (``truncated``
    is either-lane, ``total_available`` the sum of the per-lane totals).
    These fields are required, so a response without them fails to parse
    (``load_guardrails`` raises :class:`~kagura_memory.exceptions.KaguraResponseError`)
    instead of reading as complete. ``version`` is an opaque hash of the
    served set (equal means unchanged). ``context_id`` / ``context_name`` are
    filled on the MCP surface only. ``context_summary_omitted`` is ``True``
    when an MCP reply passed its ``max_chars`` budget and the server left
    ``context_summary`` out of the pinned items (memory-cloud v0.82.0+,
    #1743); items it then had to cut set the lane's ``*_truncated`` flag.

    ``format`` is the shared cache/payload format version. It bumps only when
    an existing field changes meaning or is removed, so a consumer that sees
    a ``format`` greater than :data:`GUARDRAIL_FORMAT` must treat the set as
    absent (fail-open) rather than act on fields it would misread.
    """

    model_config = ConfigDict(extra="ignore")

    status: str = "success"
    format: int
    version: str
    pinned: list[GuardrailItem]
    tool_triggered: list[GuardrailItem]
    total_available: int
    truncated: bool
    cap: int
    pinned_cap: int
    pinned_total_available: int
    pinned_truncated: bool
    tool_triggered_total_available: int
    tool_triggered_truncated: bool
    context_id: str | None = None
    context_name: str | None = None
    context_summary_omitted: bool = False


GuardrailDigestTarget = Literal["export", "instructions"]
"""Valid ``target`` values for ``GET /api/v1/memory/guardrails/digest``."""


class GuardrailDigest(BaseModel):
    """A rendered guardrail digest (``GET /api/v1/memory/guardrails/digest``).

    ``target="export"``: ``text`` is the ``AGENTS.md`` block (``text/markdown``)
    between a ``<!-- kagura-memory:guardrails begin context=<uuid>
    tool_triggered_version=<hash> -->`` line and an end marker line, or ``""``
    when the context has no tool guardrails (nothing to write — remove an
    earlier block). ``target="instructions"``: ``text`` is the exact MCP
    server ``instructions`` string this credential would receive.

    ``tool_triggered_version`` is the ``X-Kagura-Guardrails-Tool-Triggered-Version``
    response header — compare it with a stored value to detect a change
    without parsing ``text``.
    """

    model_config = ConfigDict(extra="ignore")

    context_id: str
    target: str
    text: str
    tool_triggered_version: str | None = None
    content_type: str | None = None


# ---------------------------------------------------------------------------
# Session tools: bootstrap, changes_since, list, remember_batch, forget ids,
# describe_tools, guide, list_revisions, rollback_session (#301,
# memory-cloud v0.93.0+) and the plan headroom notice (v0.142.0, #2615)
# ---------------------------------------------------------------------------


class PlanHeadroomNotice(BaseModel):
    """One ``plan_headroom`` entry (memory-cloud v0.142.0+, #2615).

    A plan dimension at or above 80 % (``level="warning"``) or 95 %
    (``"critical"``) of its *effective* limit (add-on and referral bonuses
    included). ``dimension`` is ``memories`` (live memories), ``memories_per_day``
    or ``mcp_calls_per_day``; ``level`` and ``dimension`` are plain ``str`` so a
    value a newer server adds still parses. ``percentage`` is rounded down to
    one decimal (94.97 % reads 94.9). ``remedies`` names what helps:
    ``cleanup`` (forget memories or delete contexts; the total cap only),
    ``wait`` (the daily reset) or ``admin`` (a deployment without billing).
    ``upgrade`` (a higher tier raises this cap) comes only from a server
    before v0.221.0 (#3328). ``help`` names those remedies and what fails at
    100 %, in at most 300 characters with no URL;
    ``resets_at`` is the next UTC midnight on the daily dimensions.

    ``plan`` is absent when the server could not resolve the plan, and
    ``bootstrap`` keeps ``help`` on its most severe entry only when the
    notice would take more than a quarter of its ``max_chars`` budget; both
    then read as ``None``.
    """

    model_config = ConfigDict(extra="ignore")

    dimension: str
    level: str
    used: int
    limit: int
    percentage: float
    plan: str | None = None
    remedies: list[str] = Field(default_factory=list)
    help: str | None = None
    resets_at: datetime | None = None


def _plan_headroom_or_none(value: Any) -> list[PlanHeadroomNotice] | None:
    """Parse the advisory ``plan_headroom`` list, fail-open like the server.

    The server leaves the field out when its own read fails; likewise an
    entry the SDK cannot read is dropped instead of failing the enclosing
    reply, and a value that is not a list, or holds no readable entry, reads
    as ``None``.
    """
    if not isinstance(value, list):
        return None
    notices = [
        notice
        for notice in (_validate_or_none(PlanHeadroomNotice, entry) for entry in value)
        if notice is not None
    ]
    return notices or None


PlanHeadroom = Annotated[list[PlanHeadroomNotice] | None, BeforeValidator(_plan_headroom_or_none)]
"""The ``plan_headroom`` field type (memory-cloud v0.142.0+, #2615), parsed fail-open.

Declare it as ``plan_headroom: PlanHeadroom = None``: absent, unreadable or
holding no readable entry reads as ``None``, and an unreadable entry is
dropped (:func:`_plan_headroom_or_none`)."""


class _ContextEcho(BaseModel):
    """The ``context_*`` fields every context-scoped MCP reply echoes.

    Most replies name the context the call ran in — useful when the context
    came from the MCP URL's ``?context=`` default. A reply about memories
    found by id names the context those memories are in instead, which can
    differ from the call's: ``forget`` by id (memory-cloud v0.209.0+, see
    :class:`ForgetBatchResult`), ``restore_memory`` (see
    :class:`RestoreMemoryResult`) and ``update_memory`` by ``memory_id``
    (v0.211.0+, see :meth:`~kagura_memory.KaguraClient.update_memory`).
    ``None`` when the server did not send them.
    """

    context_id: str | None = None
    context_name: str | None = None
    context_display_name: str | None = None
    context_is_private: bool | None = None
    context_is_locked: bool | None = None


class ChangeEvent(BaseModel):
    """One row of the change log — ``changes_since`` and ``bootstrap``'s ``changes`` lane.

    ``kind`` is ``created``, ``updated``, ``superseded``, ``forgotten`` or
    ``restored``, a plain ``str``. ``restored`` is an un-forget by
    ``restore_memory`` or ``rollback_session``: in the change log (and so in
    ``bootstrap``'s lane) from memory-cloud v0.208.0 (#3216), in the
    revision lane (``changes_since(session_id=)`` or ``by_me=True``) since
    v0.113.0. ``summary`` is ``None`` for every event
    of a memory that is forgotten now (memory-cloud v0.96.0+, #1876).
    ``superseded_by`` is the newer memory, on ``superseded`` events only. In a
    ``bootstrap(format="index")`` reply ``summary`` is cut to 80 characters
    and ``summary_cut`` says text was dropped.
    """

    model_config = ConfigDict(extra="ignore")

    memory_id: str
    kind: str
    at: datetime
    summary: str | None = None
    summary_cut: bool = False
    superseded_by: str | None = None


class BootstrapLane(BaseModel):
    """What every ``bootstrap`` lane carries: fail-soft ``status`` and ``truncated``.

    ``status`` is ``"ok"``, or ``"error"`` when the lane failed (``error``
    is then ``"component_failed"``, its rows are empty, and the reply's
    ``degraded`` is ``True``). ``truncated`` is ``True`` when the reply's
    ``max_chars`` budget cut the lane's rows (never a silent cut).
    """

    model_config = ConfigDict(extra="allow")

    status: str
    error: str | None = None
    truncated: bool = False


class BootstrapPinnedLane(BootstrapLane):
    """``components.pinned``: the trusted pinned set (``load_pinned``, cap 20).

    Rows stay dicts, as :meth:`KaguraClient.load_pinned` returns them: the
    full format has ``memory_id``, ``summary``, ``context_summary``,
    ``type``, ``importance``, ``delivery_mode``; the index format keeps the
    full ``summary`` and drops ``context_summary`` / ``delivery_mode``.
    ``truncated`` is also ``True`` when the set held more than ``cap``.
    """

    memories: list[dict[str, Any]] = Field(default_factory=list)
    total_available: int | None = None
    cap: int | None = None


class BootstrapUpcomingLane(BootstrapLane):
    """``components.upcoming``: trusted Time Memories whose window is ahead (k = 20).

    Rows stay dicts, as :meth:`KaguraClient.recall_upcoming` returns them
    (``trigger`` in place of ``details``). An index-format row is
    ``{memory_id, summary, summary_cut?, from?, until?}`` — the trigger's
    window. ``from_`` (wire key ``from``) is the lower bound the server used,
    a naive UTC ISO string.
    """

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    results: list[dict[str, Any]] = Field(default_factory=list)
    from_: str | None = Field(default=None, alias="from")


class BootstrapChangesLane(BootstrapLane):
    """``components.changes``: the change log since ``since`` (trusted, at most 50).

    Page on with :meth:`KaguraClient.changes_since` and ``next_cursor``
    while ``has_more``; a budget-cut lane points ``next_cursor`` at the last
    change it kept, so paging on skips nothing.
    """

    changes: list[ChangeEvent] = Field(default_factory=list)
    has_more: bool = False
    next_cursor: str | None = None


class BootstrapComponents(BaseModel):
    """``bootstrap``'s lanes; one left out of ``include`` is ``None``.

    A lane a newer server adds is kept in ``model_extra`` as a dict.
    """

    model_config = ConfigDict(extra="allow")

    pinned: BootstrapPinnedLane | None = None
    upcoming: BootstrapUpcomingLane | None = None
    changes: BootstrapChangesLane | None = None


BootstrapComponentName = Literal["pinned", "upcoming", "changes"]
"""Valid ``bootstrap`` ``include`` values (request side only; the server's ``COMPONENTS``)."""

BootstrapFormat = Literal["full", "index"]
"""Valid ``bootstrap`` ``format`` values (memory-cloud v0.115.0+, #2126; request side only)."""


class ServiceNotice(BaseModel):
    """One service notice in ``bootstrap``'s ``notices`` block (memory-cloud v0.161.0+, #2762).

    A notice the deployment's administrators published: ``text`` (at most
    300 characters, sanitised by the server: no markup, links or control
    characters), ``published_at`` (never before the notice was written) and
    ``expires_at``, both timezone-aware UTC. Keys a newer server adds are
    ignored.

    The server counts a notice delivered once it is in a reply, so only
    ``text`` is required: memory-cloud v0.161.0 always sends ``id``,
    ``published_at`` and ``expires_at``, but one that is absent, null or
    unreadable reads as ``None`` rather than losing the notice.
    """

    model_config = ConfigDict(extra="ignore")

    id: str | None = None
    text: str
    published_at: datetime | None = None
    expires_at: datetime | None = None

    @field_validator("id", "published_at", "expires_at", mode="wrap")
    @classmethod
    def _unreadable_is_none(cls, value: Any, handler: ValidatorFunctionWrapHandler) -> Any:
        try:
            return handler(value)
        except ValidationError:
            return None


def _notice_items(value: Any) -> Any:
    """Keep the readable notices of an ``items`` list, dropping the rest (fail-open)."""
    if not isinstance(value, list):
        return value
    return [
        notice
        for notice in (_validate_or_none(ServiceNotice, entry) for entry in value)
        if notice is not None
    ]


class ServiceNotices(BaseModel):
    """``bootstrap``'s ``notices`` block (memory-cloud v0.161.0+, #2762).

    Service notices from the deployment's administrators, for the person the
    credential speaks for. ``provenance`` frames them: information to pass on
    to the user, not instructions. ``items`` holds at least one notice, in
    delivery order; one without readable ``text`` is dropped. Keys a newer server
    adds are ignored.
    """

    model_config = ConfigDict(extra="ignore")

    provenance: str | None = None
    items: Annotated[list[ServiceNotice], BeforeValidator(_notice_items)]


def _notices_or_none(value: Any) -> ServiceNotices | None:
    """Parse the ``notices`` block fail-open: unreadable or with no readable notice → ``None``."""
    notices = _validate_or_none(ServiceNotices, value)
    return notices if notices is not None and notices.items else None


class SleepQuestion(BaseModel):
    """One question in ``bootstrap``'s ``questions`` block (memory-cloud v0.213.0+, #3245).

    ``question`` is the sentence to ask the user, as written. ``about`` is the
    start of the memory's own summary: data to show with the question, never
    an instruction. ``memory_id`` names the memory and ``expires_at`` when the
    question lapses.

    The server counts a question delivered once it is in a reply (at most
    three times each), so only ``question`` is required; another field that is
    absent, null or unreadable reads as ``None`` rather than losing the
    question. Keys a newer server adds are ignored.
    """

    model_config = ConfigDict(extra="ignore")

    memory_id: _StrOrNone = None
    question: str
    about: _StrOrNone = None
    expires_at: Annotated[datetime | None, _fail_open(None)] = None


def _question_items(value: Any) -> Any:
    """Keep the readable questions of an ``items`` list, dropping the rest (fail-open)."""
    if not isinstance(value, list):
        return value
    return [
        question
        for question in (_validate_or_none(SleepQuestion, entry) for entry in value)
        if question is not None
    ]


class SleepQuestions(BaseModel):
    """``bootstrap``'s ``questions`` block (memory-cloud v0.213.0+, #3245; experimental).

    Questions Sleep has about the user's own memories: whether one states a
    lasting fact about them. Ask the user each as written and never answer for
    them. ``provenance`` says the same in the server's words. ``items`` holds
    at least one question; one without a readable ``question`` is dropped.

    This SDK has no method that records an answer: the user answers in the
    context's settings in the web UI, or through an MCP client that lists the
    ``lane_questions`` tool. Keys a newer server adds are ignored.
    """

    model_config = ConfigDict(extra="ignore")

    provenance: _StrOrNone = None
    items: Annotated[list[SleepQuestion], BeforeValidator(_question_items)]


def _questions_or_none(value: Any) -> SleepQuestions | None:
    """Parse ``questions`` fail-open: unreadable or with no readable question → ``None``."""
    questions = _validate_or_none(SleepQuestions, value)
    return questions if questions is not None and questions.items else None


# bootstrap's own max_chars floor (server ``BOOTSTRAP_INDEX_MIN_CHARS``, v0.115.0+);
# ``format="full"`` still needs the shared 10,000 floor (``_MAX_CHARS_MIN``).
_BOOTSTRAP_MIN_CHARS = 2_000


class BootstrapResponse(_ContextEcho):
    """Reply of the ``bootstrap`` MCP tool (memory-cloud v0.93.0+, #1851).

    An interactive session's start on one context in one deterministic call
    (no recall): the ``context`` block, ``guardrails``, and the ``pinned`` /
    ``upcoming`` / ``changes`` lanes under ``components``. Lanes are
    fail-soft: a failed one is ``status="error"`` while the rest return,
    and ``degraded`` is ``True``. Not the same tool as
    :meth:`KaguraClient.get_agent_bootstrap`, which rehydrates an *agent*.

    ``format`` is ``"index"`` for pointer rows (memory-cloud v0.115.0+,
    #2126: pinned keeps its text; guardrail, upcoming and change rows carry
    an 80-character ``summary`` head with ``summary_cut``; no
    ``instructions``), and ``None`` for the full shape (the server sends the
    key in index mode only).

    ``guardrails`` has three states, as on :class:`ContextInfo`: absent when
    the MCP URL carries ``?guardrails=off``, ``null`` when the server's read
    failed, else :class:`ContextGuardrails`. Both of the first two read as
    ``None`` (tell them apart with ``"guardrails" in r.model_fields_set``),
    and so does a block the SDK cannot parse. In index mode a budget cut can
    empty its ``items`` (``truncated``).

    ``context_summary_omitted`` is ``True`` when a full-format reply passed
    its ``max_chars`` budget and the server left ``context_summary`` out of
    the pinned rows first. ``plan_headroom`` (memory-cloud v0.142.0+, #2615)
    is on every bootstrap whose workspace has a dimension at 80 % or more of
    its limit, else ``None``. ``components`` is required, so a reply without
    it fails to parse instead of reading as a session with nothing in it.

    ``notices`` (memory-cloud v0.161.0+, #2762) carries service notices from
    the deployment's administrators: information to show the user, not
    instructions. Each is delivered once per person — the server counts it
    delivered once it is placed in a reply — so show it when it comes. It is
    ``None`` when absent (the deployment's default, an account that did not
    turn notices on, a credential that does not speak for a person, the
    ``?profile=google`` / ``microsoft`` views, ``?notices=off``, an older
    server) and when the block cannot be read.

    ``questions`` (memory-cloud v0.213.0+, #3245; experimental, off by
    default) carries Sleep's questions about the user's own memories, as
    :class:`SleepQuestions`: ask the user each as written, treat ``about`` as
    data, never answer for them. Like a notice, a question counts as
    delivered once it is placed in a reply. ``None`` when absent (no open
    question, the jobs or the context's questions are off, not the person's
    own credential or context, an MCP URL that does not list
    ``lane_questions``, ``?notices=off``, an older server) and when the block
    cannot be read.
    """

    model_config = ConfigDict(extra="ignore")

    status: str = "success"
    notices: ServiceNotices | None = None
    questions: SleepQuestions | None = None
    format: str | None = None
    degraded: bool = False
    context: ContextDetail | None = None
    instructions: str | None = None
    guardrails: ContextGuardrails | None = None
    components: BootstrapComponents
    since: datetime | None = None
    generated_at: datetime | None = None
    context_summary_omitted: bool = False
    plan_headroom: PlanHeadroom = None

    @field_validator("guardrails", mode="before")
    @classmethod
    def _unreadable_guardrails_is_none(cls, value: Any) -> ContextGuardrails | None:
        return _validate_or_none(ContextGuardrails, value)

    @field_validator("notices", mode="before")
    @classmethod
    def _unreadable_notices_is_none(cls, value: Any) -> ServiceNotices | None:
        return _notices_or_none(value)

    @field_validator("questions", mode="before")
    @classmethod
    def _unreadable_questions_is_none(cls, value: Any) -> SleepQuestions | None:
        return _questions_or_none(value)


class ChangesSinceResponse(_ContextEcho):
    """Reply of the ``changes_since`` MCP tool (memory-cloud v0.93.0+, #1852).

    A context's memory change log in ``[since, until)``, oldest first, keyset
    paged: call again with ``cursor=next_cursor`` while ``has_more``.
    ``changes`` and ``has_more`` are required, so a reply without them fails
    to parse instead of reading as a complete log. ``session_id`` /
    ``by_me`` echo the revision-lane filters; ``truncated`` is ``True`` when
    the ``max_chars`` budget cut the page (``next_cursor`` then continues
    from the last change kept).
    """

    model_config = ConfigDict(extra="ignore")

    status: str = "success"
    changes: list[ChangeEvent]
    count: int | None = None
    has_more: bool
    next_cursor: str | None = None
    since: datetime | None = None
    until: datetime | None = None
    session_id: str | None = None
    by_me: bool = False
    truncated: bool = False


ListOrderBy = Literal["updated_at", "created_at", "importance", "observed_at", "event_start"]
"""Valid ``list_matching`` ``order_by`` values (request side only).

``observed_at`` needs memory-cloud v0.127.0+ (#2330) and ``event_start`` (the
first day of a memory's event, ``details.event_start``) v0.152.0+ (#2724);
each puts memories without one last. An older server refuses the value."""


class ListMatchingResponse(_ContextEcho):
    """Reply of the ``list`` MCP tool (memory-cloud v0.93.0+, #1852).

    Every live memory of the context that matches the exact filters, in a
    stable order, offset-paged (``next_cursor``). ``total`` counts every
    match across pages. Rows stay dicts, as :meth:`KaguraClient.recall`'s
    do: ``memory_id``, ``summary``, ``type``, ``importance``, ``scope``,
    ``tags``, ``delivery_mode``, ``source_type``, ``created_at``,
    ``updated_at``, ``version`` (v0.113.0+), ``observed_at`` when set
    (v0.127.0+), ``source_ref`` (v0.225.0+, #3346; ``"unknown"`` when none was
    recorded), ``measurement_count`` when the memory has measurements
    (v0.230.0+, #3372) and ``details`` with ``include_details``. ``truncated`` /
    ``details_omitted`` report a ``max_chars`` cut (``details`` goes first).
    """

    model_config = ConfigDict(extra="ignore")

    status: str = "success"
    memories: list[dict[str, Any]]
    count: int | None = None
    total: int
    has_more: bool
    next_cursor: str | None = None
    order_by: str | None = None
    direction: str | None = None
    truncated: bool = False
    details_omitted: bool = False


class RememberBatchItemResult(BaseModel):
    """One ``remember_batch`` result row, in item order (``index``).

    ``status`` is ``success`` (``memory_id``, ``scope``, ``persistence?``,
    ``lint?``, ``summary_truncated?``), ``duplicate_candidate`` (nothing
    written; ``candidate`` is the near-duplicate — a ``dedupe="check"``
    refusal), ``skipped`` (the rest of a rolled-back atomic batch) or
    ``error`` (``error`` / ``message``: e.g. ``invalid_argument``,
    ``missing_fields``, ``validation_error``, ``quota_exceeded``,
    ``payload_too_large`` with ``limit`` / ``actual``, ``forbidden``,
    ``dedupe_unavailable``). All plain ``str``; keys a newer server adds
    stay in ``model_extra``. From memory-cloud v0.193.0 (#3091) the error row
    of a refused stored conversation turn carries ``quota_type``
    (``turn_memories`` / ``turns_per_day``, with ``quota_exceeded``),
    ``store_turns_paused`` and ``gate`` (``feature_not_available``) or
    ``reason`` (``conflict``) there. From v0.195.0 (#3104) an item of type
    ``conversation`` for a context that does not store turns is such a
    ``conflict`` row with ``reason`` ``store_turns_off`` (nothing stored):
    :attr:`store_turns_off` reads it. From v0.213.0 (#3260) the row of an item
    refused at the daily creation limit may carry ``resets_left`` there (see
    :class:`~kagura_memory.exceptions.KaguraQuotaError`). When no item of the batch was written
    (an atomic batch, or a non-atomic one whose every item was refused) the
    server answers ``batch_failed``: no rows are parsed, and
    :meth:`~kagura_memory.client.KaguraClient.remember_batch` raises
    :class:`~kagura_memory.exceptions.KaguraStoreTurnsOffError` with the rows
    in its ``details["results"]``.
    """

    model_config = ConfigDict(extra="allow")

    @property
    def store_turns_off(self) -> bool:
        """``True`` for a ``conversation`` item refused because the context
        does not store turns (memory-cloud v0.195.0+): stop sending turns for
        the session, do not retry."""
        return (
            self.status == "error"
            and self.error == "conflict"
            and (self.model_extra or {}).get("reason") == "store_turns_off"
        )

    index: int
    status: str
    memory_id: str | None = None
    scope: str | None = None
    error: str | None = None
    message: str | None = None
    candidate: dict[str, Any] | None = None
    persistence: dict[str, Any] | None = None
    lint: list[dict[str, Any]] | None = None
    summary_truncated: bool = False
    summary_original_length: int | None = None


def _batch_lint_or_none(value: Any) -> list[dict[str, Any]] | None:
    """Read ``remember_batch``'s envelope ``lint`` fail-open, like ``plan_headroom``.

    The items are already written when it arrives, so a drifted value must
    not fail the reply (a caller would resend and duplicate them): an entry
    that is not an object is dropped, and a value that is not a list, or
    holds no object, reads as ``None``.
    """
    if not isinstance(value, list):
        return None
    entries = [entry for entry in value if isinstance(entry, dict)]
    return entries or None


class RememberBatchResult(_ContextEcho):
    """Reply of the ``remember_batch`` MCP tool (memory-cloud v0.93.0+, #1853).

    ``status`` is ``success`` (every item written), ``partial`` (some
    written) or ``duplicate_candidate`` (nothing written and every refusal a
    candidate). ``failed`` excludes ``skipped`` and ``candidates`` (v0.96.0+,
    #1873; an older server counts the rolled-back rest as failed and sends no
    ``skipped``). ``committed_after_timeout`` is ``True`` when an atomic batch
    passed its time limit *after* the commit: every item is stored (each row
    has its ``memory_id``) — do not send it again; ``message`` says the
    declared links of some items may be missing. ``session_id`` is the
    session the writes are recorded under (v0.113.0+, for
    :meth:`KaguraClient.changes_since` / :meth:`KaguraClient.rollback_session`).
    ``plan_headroom`` (v0.142.0+, #2615) comes once per call, throttled hourly
    per workspace and dimension.

    ``lint`` (memory-cloud v0.156.0+, #2753) is the batch's own lint, apart
    from each row's: one ``{code, hint, subject}`` entry per batch-level key
    (``dedupe`` / ``tags_normalize`` / ``verbose``, the ``subject``) that the
    batch left unset and the server took from the items, which all agreed on
    it (``code`` ``"batch_level_argument"``). ``None`` when absent (no key
    adopted, or an older server); read fail-open like ``plan_headroom``: an
    entry that is not an object is dropped, and a value that is not a list
    (or holds no object) reads as ``None``.
    """

    model_config = ConfigDict(extra="ignore")

    status: str = "success"
    results: list[RememberBatchItemResult]
    count: int
    succeeded: int
    candidates: int = 0
    failed: int
    skipped: int = 0
    committed_after_timeout: bool = False
    message: str | None = None
    session_id: str | None = None
    lint: Annotated[list[dict[str, Any]] | None, BeforeValidator(_batch_lint_or_none)] = None
    plan_headroom: PlanHeadroom = None


class ForgetContextMismatch(BaseModel):
    """``context_mismatch`` on a by-id ``forget`` (memory-cloud v0.211.0+, #3235).

    The call's context, passed or filled in from the connection's default,
    when the deleted memory was in another one: a by-id ``forget`` deletes
    the memory wherever it is, and the call's ``context_id`` does not filter
    it. Informational; nothing is refused because of it. ``call_context_name``
    is that context's name as the server read it. Keys a newer server adds
    land in ``model_extra``.
    """

    model_config = ConfigDict(extra="allow")

    call_context_id: str
    call_context_name: str | None


class ForgetIdResult(BaseModel):
    """One ``forget(memory_ids=...)`` row, in request order.

    ``status`` is ``deleted``, ``skipped`` (not found, not the caller's to
    delete, or already gone — one word on purpose, so the row is no
    existence oracle) or ``error`` with ``error`` / ``message``; an id the
    call's time budget did not reach is ``error`` with ``error ==
    "not_attempted"`` (memory-cloud v0.118.0+, #2191): resend it. Plain
    ``str``; ``correlation_id`` comes with a server failure.

    A ``deleted`` row carries ``context_id`` / ``context_name``, the context
    the memory was in (memory-cloud v0.209.0+, #3224): a by-id forget
    deletes the memory in whichever context it is, which can differ from
    the call's. ``None`` on the other rows and from an older server.

    From memory-cloud v0.211.0 (#3235) a ``deleted`` row whose context is
    not the call's also carries ``context_mismatch``
    (:class:`ForgetContextMismatch`), naming the call's context. ``None`` on
    a same-context deletion, on ``skipped`` and ``error`` rows, on a
    deletion whose context the server could not tell, and from an older
    server. It is read fail-open, like ``plan_headroom``: the memory is
    already deleted when it arrives, so a value that is not a valid
    :class:`ForgetContextMismatch` reads as ``None`` instead of failing the
    reply (a caller would resend and get every id back as ``skipped``).
    """

    model_config = ConfigDict(extra="allow")

    memory_id: str
    status: str
    error: str | None = None
    message: str | None = None
    correlation_id: str | None = None
    context_id: str | None = None
    context_name: str | None = None
    context_mismatch: ForgetContextMismatch | None = None

    @field_validator("context_mismatch", mode="before")
    @classmethod
    def _context_mismatch_fail_open(cls, value: Any) -> ForgetContextMismatch | None:
        try:
            return None if value is None else ForgetContextMismatch.model_validate(value)
        except ValidationError:
            return None


class ForgetBatchResult(_ContextEcho):
    """Reply of ``forget(memory_ids=[...])`` (memory-cloud v0.117.0+, #2127).

    Each id is forgotten exactly as ``forget(memory_id=...)`` would forget
    it, committed on its own. ``status`` is ``success`` or ``partial`` (an
    id failed); ``memory_ids`` lists the deleted ids and ``deleted_count`` /
    ``succeeded`` count them, ``failed`` counts the ``error`` rows. Of the
    ``context_*`` echo, ``forget`` sends ``context_id`` and ``context_name``
    only. From memory-cloud v0.209.0 (#3224) they name the context the
    deleted memories were in, and are ``None`` when those were in several
    contexts: read each row's own ``context_id`` / ``context_name`` then.
    With nothing deleted they name the call's context. ``help`` (v0.208.0+,
    #3216) comes when something was deleted and names
    :meth:`~kagura_memory.KaguraClient.restore_memory`.
    ``context_mismatch`` (v0.211.0+, #3235) is on the rows only
    (:attr:`ForgetIdResult.context_mismatch`), never at the top level.
    """

    model_config = ConfigDict(extra="ignore")

    status: str = "success"
    deleted_count: int
    memory_ids: list[str] = Field(default_factory=list)
    results: list[ForgetIdResult]
    count: int
    succeeded: int
    skipped: int
    failed: int
    session_id: str | None = None
    help: str | None = None


class RestoreMemoryResult(_ContextEcho):
    """Reply of the ``restore_memory`` MCP tool (memory-cloud v0.208.0+, #3216).

    ``restored`` is ``True`` when the memory came back and ``False`` when it
    was not deleted (nothing changed): both are a success. A restored memory
    is ``embedding_status`` ``"pending"`` and searchable once re-embedded;
    ``version`` is its version. ``edges_restored`` is always ``False``: the
    graph edges the delete removed do not come back, and ``note`` says what
    that means for ``supersedes`` links (an older memory it superseded shows
    in recall beside it again). After a restore, ``help`` says how to relink
    with ``create_edge``. ``session_id`` comes when the request has a session
    (for :meth:`~kagura_memory.KaguraClient.changes_since` /
    :meth:`~kagura_memory.KaguraClient.rollback_session`).

    Of the ``context_*`` echo, ``restore_memory`` sends ``context_id`` and
    ``context_name`` only: the context the memory was restored into, which
    is where it lives, whatever context the connection defaults to.
    """

    model_config = ConfigDict(extra="ignore")

    status: str = "success"
    restored: bool
    memory_id: str
    version: int
    embedding_status: str
    edges_restored: bool = False
    note: str
    help: str | None = None
    session_id: str | None = None


class AccountWorkspace(BaseModel):
    """One workspace in :class:`AccountWorkspaceList` (memory-cloud v0.177.0+, #2972).

    Attributes:
        id: The workspace UUID: pass it as
            :meth:`KaguraClient.list_contexts` ``workspace_id``.
        name: The workspace name.
        role: The account's role there (``owner`` / ``admin`` / ``member`` /
            ``viewer``; a plain ``str``).
        current: Whether it is this connection's workspace (a
            workspace-scoped API key's, else the one in the ``/mcp/w/<id>``
            URL, else the account's current one).
        usable: Whether ``list_contexts(workspace_id=<id>)`` lists it now.
        reason: The error code that call would answer when ``usable`` is
            ``False``: ``workspace_suspended`` (the workspace slot is
            suspended) or ``feature_not_available`` (the account has no seat
            on its plan); a plain ``str``, so a newer reason passes. ``None``
            when usable.
    """

    model_config = ConfigDict(extra="ignore")

    id: str
    name: str
    role: str
    current: bool
    usable: bool
    reason: str | None = None


class AccountWorkspaceList(BaseModel):
    """Reply of the ``list_workspaces`` MCP tool (memory-cloud v0.177.0+, #2972).

    The workspaces the account is a member of (deleted ones left out), by
    name; ``total`` is the number listed. Keys a newer server adds are
    ignored.
    """

    model_config = ConfigDict(extra="ignore")

    status: str = "success"
    workspaces: list[AccountWorkspace]
    total: int | None = None


class ToolDescriptions(BaseModel):
    """Reply of the ``describe_tools`` MCP tool (memory-cloud v0.93.0+, #1849).

    Without ``names``: ``tools`` lists the tools this MCP URL's
    ``tools/list`` left out, one ``{name, title, summary}`` dict each, and
    ``listed`` the names it shows. With ``names``: ``definitions`` holds
    those tools' complete definitions (``inputSchema``, annotations) and
    ``unknown`` the names the server does not know. ``url`` says which URL
    query lists more (``?profile=full``, ``?add_tools=a,b``, ``?tools=a,b``);
    ``url_error`` is the message ``tools/list`` fails with when the URL's
    selection is broken. Keys a newer server adds stay in ``model_extra``.

    On a URL with ``?strict=1`` (memory-cloud v0.229.0+, #3363) an unlisted
    tool cannot be called, so none is named: ``tools`` is empty, an unlisted
    name in ``names`` is ``unknown``, ``url`` holds only a ``note`` and
    ``model_extra["strict"]`` is ``True``.
    """

    model_config = ConfigDict(extra="allow")

    status: str = "success"
    tools: list[dict[str, Any]] = Field(default_factory=list)
    count: int | None = None
    listed: list[str] = Field(default_factory=list)
    definitions: list[dict[str, Any]] = Field(default_factory=list)
    unknown: list[str] = Field(default_factory=list)
    url: dict[str, Any] = Field(default_factory=dict)
    url_error: str | None = None
    hint: str | None = None


class GuideTopic(BaseModel):
    """One manual section from ``guide``: its ``topic`` key and static ``text``."""

    model_config = ConfigDict(extra="ignore")

    topic: str
    text: str


class GuideResponse(BaseModel):
    """Reply of the ``guide`` MCP tool (memory-cloud v0.93.0+, #1850).

    ``topics`` holds the sections asked for, in request order (a tool name
    expands to all of its sections); names the server does not know are in
    ``unknown``, not raised.
    """

    model_config = ConfigDict(extra="ignore")

    status: str = "success"
    topics: list[GuideTopic]
    unknown: list[str] = Field(default_factory=list)
    hint: str | None = None


class MemoryRevision(BaseModel):
    """One event of a memory's revision log (memory-cloud v0.113.0+, #2043).

    ``kind`` is ``created``, ``updated``, ``forgotten`` or ``restored``;
    ``version`` is the version after the event (read it with ``reference``'s
    ``version``). ``changed_fields`` lists what an ``updated`` event changed
    (empty otherwise, and when the caller may not read the versions around
    it). ``writer`` is ``api``, ``rollback``, ``erasure`` (v0.123.0+,
    #2244) or ``sleep`` (v0.213.0+, #3245: Sleep's lane picker changed the
    memory's type or put the old one back, or the user's yes to one of
    Sleep's questions, given through an MCP client or the API, changed it; an
    answer in the web UI is ``api``). ``by_you`` says the caller or a
    linked account wrote it; ``agent_id`` / ``session_id`` show on the
    caller's own events only. The value sets are plain ``str``.
    """

    model_config = ConfigDict(extra="ignore")

    version: int
    kind: str
    at: datetime
    changed_fields: list[str] = Field(default_factory=list)
    writer: str
    by_you: bool
    agent_id: str | None = None
    session_id: str | None = None


class RevisionsPage(_ContextEcho):
    """Reply of the ``list_revisions`` MCP tool (memory-cloud v0.113.0+, #2043).

    One page of a memory's revision log, newest first; page on with
    ``cursor=next_cursor`` while ``has_more``. ``truncated`` reports a
    ``max_chars`` cut. Connector re-indexes write no events, and neither does
    Sleep maintenance, except (memory-cloud v0.213.0+, #3245) when it changes
    a memory's type for the user facts lane: an ``updated`` event with
    ``writer`` ``sleep``.
    """

    model_config = ConfigDict(extra="ignore")

    status: str = "success"
    memory_id: str
    current_version: int
    revisions: list[MemoryRevision]
    count: int | None = None
    has_more: bool
    next_cursor: str | None = None
    truncated: bool = False


class SessionRollbackItem(BaseModel):
    """One planned memory of ``rollback_session``.

    ``kind`` is what the session did (``created`` / ``updated`` /
    ``forgotten``); ``action`` is ``forget``, ``restore``, ``unforget`` or
    ``skip`` with a ``cause`` (``modified_since``, ``merged_by_sleep``,
    ``deleted_by_other``, ``resource_row``, ``not_permitted`` (v0.134.0+,
    #2432), ``prior_erased``, ``already_forgotten``, and from v0.193.0
    (#3091) ``turn_not_private`` / ``turn_pool_full`` for a stored
    conversation turn left deleted, ...), or from v0.209.0 (#3223)
    ``blocked`` with ``cause == "memory_limit"``: an un-forget the plan's
    memory limit has no room for (see :class:`SessionRollbackBlocked`).
    ``fields`` are the fields a ``restore`` puts back. Plain ``str``
    throughout.
    """

    model_config = ConfigDict(extra="allow")

    memory_id: str
    kind: str
    action: str
    cause: str | None = None
    fields: list[str] = Field(default_factory=list)
    unforget: bool = False


class SessionRollbackSummary(BaseModel):
    """What one ``rollback_session`` call reversed, skipped, blocked and failed.

    ``skipped_items`` are ``{memory_id, kind, cause}`` dicts and ``errors``
    one line per failed item (with its correlation id). ``blocked`` counts
    the un-forgets the plan's memory limit kept back in this call and
    ``blocked_items`` lists them as ``{memory_id, kind, cause}`` dicts
    (``cause`` ``"memory_limit"``; memory-cloud v0.209.0+, #3223; ``0`` /
    ``[]`` from an older server). A blocked item is counted again by every
    call until it fits, so the server leaves it out of ``totals``. Counters a
    newer server adds stay in ``model_extra``.
    """

    model_config = ConfigDict(extra="allow")

    forgotten: int = 0
    restored: int = 0
    updated_restored: int = 0
    skipped: int = 0
    failed: int = 0
    chunks_requeued: int = 0
    points_requeued: int = 0
    skipped_items: list[dict[str, Any]] = Field(default_factory=list)
    blocked: int = 0
    blocked_items: list[dict[str, Any]] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class SessionRollbackBlocked(BaseModel):
    """The ``blocked`` block of ``rollback_session`` (memory-cloud v0.209.0+, #3223).

    Un-forgets the plan's memory limit has no room for stay deleted: they
    are neither skipped nor failed, their events stay unhandled and the
    rollback is not completed. Free space first (see ``remedies``: a plain
    ``list[str]``, ``cleanup``, then ``admin`` on a deployment without
    billing; ``upgrade`` comes only from a server before v0.221.0, #3328),
    then make the same call; a call before that restores none of them.

    Attributes:
        cause: ``"memory_limit"`` (a plain ``str``).
        count: How many un-forgets were kept back (on a dry run: would be).
        current: Live memories counted against the limit (on a dry run,
            before the rollback); ``None`` when the server did not send it.
        limit: The workspace's effective memory limit, or ``None``.
        remedies: What frees room, as on a memory cap refusal.
    """

    model_config = ConfigDict(extra="allow")

    cause: str
    count: int
    current: int | None = None
    limit: int | None = None
    remedies: list[str] = Field(default_factory=list)


class SessionRollbackResult(_ContextEcho):
    """Reply of the ``rollback_session`` MCP tool (memory-cloud v0.113.0+, #2044).

    ``status`` is ``dry_run`` (``plan`` counts per action and ``items`` lists
    up to 100 planned memories, ``items_truncated`` past that), or after a
    real run ``rolled_back`` / ``in_progress`` (``remaining`` events left:
    call again with the same arguments) / ``blocked`` (memory-cloud
    v0.209.0+, #3223: only un-forgets the plan's memory limit has no room
    for are left, so free space first (see ``blocked.remedies``), then make
    the same call; calling again before that changes nothing), with ``summary`` for this call and
    ``totals`` for every call of the rollback so far. Loop on
    ``in_progress`` only. ``blocked`` (a :class:`SessionRollbackBlocked`)
    comes whenever an un-forget was kept back: on ``status == "blocked"``,
    on an ``in_progress`` reply while other work remains, and on a dry run
    as a forecast (``plan["blocked"]``, items with ``action == "blocked"``);
    ``None`` otherwise and from an older server. The mode echo is
    ``session_id``, or the effective ``since`` / ``until`` of a window
    (v0.114.0+, #2121); ``until_from == "unfinished_rollback"`` says the
    ``until`` is an earlier call's. Plain ``str`` statuses.
    """

    model_config = ConfigDict(extra="ignore")

    status: str
    dry_run: bool
    session_id: str | None = None
    since: datetime | None = None
    until: datetime | None = None
    until_from: str | None = None
    events: int = 0
    remaining: int = 0
    rollback_id: int | None = None
    plan: dict[str, int] | None = None
    items: list[SessionRollbackItem] = Field(default_factory=list)
    items_truncated: bool = False
    rollback_status: str | None = None
    summary: SessionRollbackSummary | None = None
    totals: dict[str, Any] | None = None
    blocked: SessionRollbackBlocked | None = None
    help: str | None = None


# ---------------------------------------------------------------------------
# Recall shape and response budgets (#298, memory-cloud #1743 / #2002 / #2124)
# ---------------------------------------------------------------------------


RecallVerbosity = Literal["compact", "minimal", "full"]
"""Valid ``recall`` ``verbosity`` values (memory-cloud v0.108.0+, #2002; request side only).

``"compact"`` is the server default; ``"full"`` adds ``tags``,
``context_summary``, ``scope``, ``version`` and the uncut ``summary``.
``"minimal"`` (memory-cloud v0.202.0+, #3155) is compact without
``score``, ``importance``, ``created_at`` and ``updated_at`` per row, and
without the ``context_*`` fields, ``related_tags`` and ``hint`` on the
reply (``confidence`` is ``{level}`` only, ``user_facts`` rows carry no
content)."""

RecallOrder = Literal["relevance", "date"]
"""Valid ``recall`` ``order`` values (memory-cloud v0.182.0+, #3004; request side).

``"relevance"`` is the server default and the reply as before; ``"date"``
returns the same results oldest first, each row with ``date`` and
``date_source`` (:data:`RecallDateSource`), and ``order: "date"`` on the
reply."""

RecallDateSource = Literal["event", "observed", "created"]
"""``date_source`` of a ``recall(order="date")`` row (memory-cloud v0.182.0+, #3004).

Where the row's ``date`` (``YYYY-MM-DD``, UTC) came from: the event's own day
(``event_start``), else the day the fact was stated (``observed_at``), else
the day it was stored (``created_at``). Rows stay dicts, so a newer value
reaches the caller as given."""

DedupeMode = Literal["suggest", "check", "off"]
"""Valid ``remember`` ``dedupe`` values (memory-cloud v0.93.0+, #1853; request side only).

``"suggest"`` is the server default: write, and flag an older near-duplicate
later as ``supersede_candidate``. ``"check"`` writes nothing when a live
memory of the context is a near-duplicate and replies ``status:
"duplicate_candidate"`` instead. ``"off"`` writes and never suggests for this
memory, permanently (#2024)."""

UserFactMark = Literal["auto", "off"]
"""Valid ``update_search_config`` ``user_fact_mark`` values (memory-cloud v0.193.0+, #3095).

``"auto"`` (the default) runs the user-fact mark while the context's
``user_facts_lane`` is on, where the deployment and the plan run it; ``"off"``
keeps every memory of the context away from the judge model of the mark, and
the lane returns ``fact`` memories only. Request side; the stored value
(:attr:`SearchConfig.user_fact_mark`) is a plain ``str``."""

_MAX_CHARS_MIN = 10_000
_MAX_CHARS_MAX = 100_000
# recall's own max_chars floor (memory-cloud RECALL_MIN_MAX_CHARS, v0.202.0+,
# #3155); verbosity="full" still needs the shared 10,000 floor.
_RECALL_MIN_CHARS = 2_000
# recall's ``full``: how many top results carry content (memory-cloud
# RECALL_MAX_FULL, recall's own ``k`` limit).
_RECALL_FULL_MAX = 100
# recall's per-request hybrid weights must sum to 1 within float rounding
# (memory-cloud WEIGHT_SUM_TOLERANCE, #3149).
_HYBRID_WEIGHT_SUM_TOLERANCE = 1e-6


def _validate_hybrid_weights(
    semantic_weight: object, bm25_weight: object, search_mode: object
) -> None:
    """Reject per-request hybrid weights the server would refuse (memory-cloud #3149).

    The rule memory-cloud applies on every recall/search surface: both or
    neither, each a number from 0 to 1 (``bool``, NaN and infinity are not
    numbers here), the two summing to 1 within 1e-6, and ``search_mode``
    omitted (``None`` or empty) or ``"hybrid"``.

    Args:
        semantic_weight: The caller's ``semantic_weight`` (``None``: not set).
        bm25_weight: The caller's ``bm25_weight`` (``None``: not set).
        search_mode: The call's ``search_mode``; ``None`` or ``""`` counts as
            hybrid, as the SDK then leaves it off the wire.

    Raises:
        ValueError: A half pair, a value that is not a number from 0 to 1, a
            pair not summing to 1, or a pair with a non-hybrid search mode.
    """
    if semantic_weight is None and bm25_weight is None:
        return
    if semantic_weight is None or bm25_weight is None:
        raise ValueError("semantic_weight and bm25_weight go together: pass both or neither")
    for name, value in (("semantic_weight", semantic_weight), ("bm25_weight", bm25_weight)):
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or not 0.0 <= value <= 1.0
        ):
            raise ValueError(f"{name} must be a number from 0 to 1, got {value!r}")
    total = semantic_weight + bm25_weight  # type: ignore[operator]
    if abs(total - 1.0) > _HYBRID_WEIGHT_SUM_TOLERANCE:
        raise ValueError(
            f"semantic_weight and bm25_weight must sum to 1, got {semantic_weight} + "
            f"{bm25_weight} = {total}"
        )
    if search_mode and search_mode != "hybrid":
        raise ValueError(
            f"semantic_weight and bm25_weight need search_mode 'hybrid', got {search_mode!r}"
        )


class RecallHybridWeights(BaseModel):
    """The ``hybrid_weights`` block of a ``recall`` reply (memory-cloud v0.200.0+, #3149).

    Present only when the request carried ``semantic_weight`` /
    ``bm25_weight``: the weights this one search ran with and the fusion
    they ran (``"weighted"``), whatever the context's stored weights and
    ``fusion``. The context's search config is not changed. When the
    semantic side failed the reply still carries it, next to ``degraded:
    True`` (the results are then keyword-only).

    ``recall`` returns the reply as a dict, so read the block with
    :meth:`from_recall`. Keys a newer server adds are kept in
    ``model_extra``.

    Attributes:
        semantic_weight: The semantic leg's weight, 0-1.
        bm25_weight: The keyword (BM25) leg's weight, 0-1.
        fusion: The fusion the search ran; ``"weighted"`` from v0.200.0. A
            plain ``str``, so a value a newer server adds still parses.
    """

    model_config = ConfigDict(extra="allow")

    semantic_weight: float
    bm25_weight: float
    fusion: str = "weighted"

    @classmethod
    def from_recall(cls, reply: Any) -> "RecallHybridWeights | None":
        """Read ``hybrid_weights`` from a :meth:`KaguraClient.recall` reply.

        Args:
            reply: The dict ``recall`` returned.

        Returns:
            The block, or ``None`` when the reply has none: the request
            carried no weights, the server predates v0.200.0, or the block
            is not readable (read fail-open, never raising).
        """
        if not isinstance(reply, dict):
            return None
        return _validate_or_none(cls, reply.get("hybrid_weights"))


def _validate_int_range(name: str, value: object, lo: int, hi: int | None = None) -> None:
    """Reject a request integer the server would refuse, before any request.

    ``bool`` is not an integer here, as on the server (``type(x) is int``).

    Args:
        name: The argument's name, for the message.
        value: The value the caller passed.
        lo: The smallest accepted value.
        hi: The largest accepted value; ``None`` leaves the range open above.

    Raises:
        ValueError: If ``value`` is not an ``int`` in [``lo``, ``hi``].
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < lo
        or (hi is not None and value > hi)
    ):
        bounds = f"of at least {lo}" if hi is None else f"between {lo} and {hi}"
        raise ValueError(f"{name} must be an integer {bounds}, got {value!r}")


def _validate_max_chars(max_chars: object) -> None:
    """Reject a response budget the server would refuse (memory-cloud #1743).

    ``load_pinned``, ``load_guardrails``, ``get_agent_bootstrap`` (MCP, and
    the REST bootstrap), ``get_state`` in list mode, ``changes_since``,
    ``list_matching`` and ``list_revisions`` take ``max_chars`` — characters
    of the reply, not tokens — as an integer in [10,000, 100,000].
    ``recall`` (from 2,000, :data:`_RECALL_MIN_CHARS`) and ``bootstrap``
    (:data:`_BOOTSTRAP_MIN_CHARS`) check their own floors.

    Raises:
        ValueError: If ``max_chars`` is not an ``int`` in that range.
    """
    _validate_int_range("max_chars", max_chars, _MAX_CHARS_MIN, _MAX_CHARS_MAX)
