"""Credential resolution shared by REST/MCP clients in this SDK.

Centralizes the precedence chain — explicit arg > ``KAGURA_API_KEY`` env >
OAuth profile in ``~/.kagura/credentials.json`` > ``.kagura.json`` config —
in one module so that :class:`KaguraClient` (MCP), :class:`FilesClient`
(REST + storage PUT), and future REST clients (e.g. ``ResourceClient``) all
resolve credentials identically without import-direction inversion.

Returns one of two result types:

- :class:`_StaticAuth` — long-lived API key, baked into the client's
  ``Authorization`` header at construction.
- :class:`_OAuthAuth` — :class:`auth.credentials.KaguraOAuth` httpx.Auth
  subclass, injects a fresh access_token per request and coordinates
  refresh via a process-wide :class:`asyncio.Lock`.

Each credential goes only to a URL from its own source, or to an ``mcp_url``
the caller passed explicitly:

- explicit ``api_key`` → the explicit ``mcp_url``, else the default;
- ``KAGURA_API_KEY`` → the explicit ``mcp_url``, else ``KAGURA_MCP_URL``,
  else the default — never a ``.kagura.json`` ``mcp_url``;
- OAuth profile → the explicit ``mcp_url``, else the profile's stored one —
  never a ``.kagura.json`` ``mcp_url`` or ``KAGURA_MCP_URL``;
- ``.kagura.json`` ``api_key`` → that same file's ``mcp_url``, else the default.

A value the CLI read from ``.kagura.json`` is not explicit: CLI code passes a
loaded config through :func:`_config_credential` / :func:`_resolve_config_auth`
and never forwards the file's ``mcp_url`` with another credential.

A value typed for one CLI command that rides on the credential's request (a
resource key, a secret's value) goes only to a server the user names: see
:func:`_typed_secret_refusal` and :func:`_resolve_typed_secret_auth`.

This module imports only from ``auth.credentials``, ``config``, and
``exceptions`` (and the dependency-free ``_display``) — never from
``_http``. The reverse direction (``_http`` importing ``_auth``) must also
be avoided so the dependency stays one-way.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeGuard

from ._display import NOT_A_PLAIN_URL, display_name, display_url
from .auth.credentials import KaguraOAuth, get_shared_state, load_credentials_file
from .config import load_config
from .exceptions import KaguraAuthError

if TYPE_CHECKING:
    from .auth.credentials import _SharedCredentialsState

_DEFAULT_MCP_URL = "https://memory.kagura-ai.com/mcp"

_logger = logging.getLogger("kagura_memory")

# (credentials-file path, profile name) pairs already warned about this process,
# so the multi-profile ambiguity note (issue #203) fires at most once per active
# profile per file per process rather than on every client construction. Keyed by
# path too so two different credential files that share a default name (e.g.
# "default") don't suppress each other. Reset by :func:`reset_profile_warnings`.
_warned_profiles: set[tuple[str, str]] = set()


def reset_profile_warnings() -> None:
    """Clear the once-per-process ambiguity-warning dedup set (test hook)."""
    _warned_profiles.clear()


def _strict_profile_required() -> bool:
    """True when ``KAGURA_REQUIRE_PROFILE`` opts into strict resolution (#203)."""
    return os.getenv("KAGURA_REQUIRE_PROFILE", "").strip().lower() in {"1", "true", "yes"}


def _check_profile_ambiguity(state: _SharedCredentialsState) -> None:
    """Warn (or, under strict mode, raise) on an implicit multi-profile default.

    Only fires when resolution fell back to ``default_profile`` (no explicit
    ``profile`` arg and no ``KAGURA_PROFILE``) AND more than one profile is
    configured — a single-profile setup is unambiguous and stays silent. The
    note names the active profile + workspace so a misdirected write to the
    wrong account is caught. Honors ``KAGURA_REQUIRE_PROFILE`` (issue #203).
    """
    cf = load_credentials_file()
    if len(cf.profiles) < 2:
        return  # single profile: unambiguous

    name = state.profile_name
    creds = state.credentials
    workspace = creds.workspace_name or creds.workspace_id or "unknown workspace"

    if _strict_profile_required():
        available = ", ".join(sorted(cf.profiles))
        raise KaguraAuthError(
            f"Multiple profiles configured and none selected; refusing to use the "
            f"implicit default '{name}' because KAGURA_REQUIRE_PROFILE is set.\n"
            f"  Select one explicitly: kagura auth use <name>, --profile <name>, "
            f"or KAGURA_PROFILE=<name>\n"
            f"  Available profiles: {available}"
        )

    warn_key = (str(state.path), name)
    if warn_key not in _warned_profiles:
        _warned_profiles.add(warn_key)
        _logger.warning(
            "kagura: using profile '%s' (workspace '%s') — set a default with "
            "'kagura auth use <name>' or pass --profile to silence this notice.",
            name,
            workspace,
        )


# Which precedence branch produced a ``_StaticAuth``. CLI-layer code uses
# this to resolve ``workspace_id`` from the same source as ``api_key`` —
# api_key and workspace_id form an inseparable pair (an api_key is
# provisioned for one specific workspace), so cross-source mixing is the
# class of bug we are preventing (see issue #115).
_StaticSource = Literal["explicit", "env", "config"]

# Superset of :data:`_StaticSource` that also covers the ``_OAuthAuth``
# branch. Used by client code (e.g. :class:`FilesClient`) to remember
# which branch built the client, so a 403 can surface an actionable
# "credential source X expects workspace Y" hint.
_AuthSource = Literal["explicit", "env", "config", "oauth"]

# Human-readable label for each credential source — single source of
# truth shared by the CLI's `_resolve_workspace_from_source` error
# messages and the SDK's 403 hint formatter. Keeping one mapping
# prevents the two surfaces from drifting and surfacing inconsistent
# names for the same source ("KAGURA_API_KEY env" vs "env variable").
_SOURCE_LABEL: dict[_AuthSource, str] = {
    "explicit": "explicit api_key argument",
    "env": "KAGURA_API_KEY env",
    "config": ".kagura.json",
    "oauth": "OAuth profile (~/.kagura/credentials.json)",
}


@dataclass
class _StaticAuth:
    """Long-lived API key resolution result.

    ``source`` records which branch of :func:`_resolve_auth`'s precedence
    chain produced this result. The CLI layer reads it to pick the
    matching ``workspace_id`` source (e.g. ``source="config"`` ⇒
    ``workspace_id`` must come from the same ``.kagura.json``).
    """

    api_key: str
    mcp_url: str
    source: _StaticSource


@dataclass
class _OAuthAuth:
    """OAuth credentials.json resolution result.

    ``workspace_id`` is a snapshot from the OAuth profile at resolution
    time (i.e. what ``kagura auth login`` last stored). It is the
    workspace bound to this api_key/token pair — the CLI layer uses it
    directly so it cannot accidentally mix with an api_key from a
    different source (issue #115).
    """

    oauth: KaguraOAuth
    mcp_url: str
    workspace_id: str | None
    # The profile's name in credentials.json, for messages that name it.
    profile: str | None = None


def _usable_key(key: str | None) -> TypeGuard[str]:
    """True for a key worth sending: set and not blank.

    A blank or whitespace-only key would send ``Authorization: Bearer `` and
    always 401, so :func:`_resolve_auth` skips it like an unset one.
    """
    return bool(key and key.strip())


def _config_credential(config: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """The ``(api_key, mcp_url)`` pair a loaded config supplies, for commands
    that rank its ``api_key`` first.

    A ``.kagura.json`` ``mcp_url`` belongs to that same file's ``api_key``: it
    is returned only together with a usable key from the same mapping, and
    ``(None, None)`` otherwise (no key, or a blank one), so a caller that
    forwards the pair never sends ``KAGURA_API_KEY`` or an OAuth profile's
    token to the file's URL. With no file, :func:`load_config` fills in
    ``KAGURA_API_KEY`` with ``KAGURA_MCP_URL`` (or the default), which pair the
    same way. A ``None`` URL means the default for the returned key.
    """
    key = config.get("api_key")
    if not _usable_key(key):
        return None, None
    url = config.get("mcp_url")
    return key, url if isinstance(url, str) and url.strip() else None


def _resolve_config_auth(
    config: Mapping[str, Any],
    *,
    config_key_first: bool = False,
    profile: str | None = None,
) -> _StaticAuth | _OAuthAuth:
    """:func:`_resolve_auth` for a CLI command that has loaded ``config``.

    ``config_key_first`` ranks the config's usable ``api_key`` (with its own
    ``mcp_url``, see :func:`_config_credential`) above ``KAGURA_API_KEY`` and
    the OAuth profile, as the MCP commands do; otherwise the usual chain runs.
    Either way the config's ``mcp_url`` is never passed on as an explicit URL:
    each credential keeps its own (``KAGURA_API_KEY`` → ``KAGURA_MCP_URL`` or
    the default, a profile → its stored URL, the config's key → its own file's
    URL or the default).
    """
    api_key, mcp_url = _config_credential(config) if config_key_first else (None, None)
    return _resolve_auth(api_key=api_key, mcp_url=mcp_url, profile=profile, config=config)


def _config_label(path: Path) -> str:
    """``~/.kagura.json``, ``./.kagura.json`` or the path, for messages."""
    try:
        if path == Path.home() / ".kagura.json":
            return "~/.kagura.json"
        if path.parent == Path.cwd():
            return "./.kagura.json"
    except (OSError, RuntimeError):  # no home, or the working directory is gone
        pass
    return str(path)


def _unused_config_url_notice(
    config: Mapping[str, Any],
    resolved: _StaticAuth | _OAuthAuth,
    *,
    config_key_first: bool = False,
) -> str | None:
    """One line saying a ``.kagura.json`` ``mcp_url`` was not used, or None.

    ``config`` must be what :func:`load_config` returned (a ``LoadedConfig``
    whose ``path`` names the file); a plain mapping has no file and yields
    None. Says nothing when the file has no ``mcp_url`` or it is the URL
    ``resolved`` uses. Otherwise it names the file, its URL, the credential
    that did not go there and how to point that credential at that server.
    Never includes a key. Library code does not call this; the CLI prints it
    on stderr. ``config_key_first`` (as for :func:`_resolve_config_auth`) adds
    that an ``api_key`` in the same file would be used with it.

    The file may not be the user's own, so its URL appears once, in the
    description, rendered with :func:`~kagura_memory._display.display_url`
    (a value that is not a plain ``http(s)`` URL is named only as
    :data:`~kagura_memory._display.NOT_A_PLAIN_URL`). The remedy names the
    flag or variable and says which value goes there, never the file's value
    itself: a command the user copies holds nothing the file supplied. The
    comparison with the URL in use reads the raw value.
    """
    path = getattr(config, "path", None)
    file_url = config.get("mcp_url")
    if not isinstance(path, Path) or not isinstance(file_url, str) or not file_url.strip():
        return None
    file_url = file_url.strip()
    used = resolved.mcp_url
    if used and file_url.rstrip("/") == used.rstrip("/"):
        return None
    if isinstance(resolved, _OAuthAuth):
        who = "the OAuth profile's token"
        # The profile name comes from the user's own credentials file; it is
        # shown after --profile only when it is a plain name.
        profile = display_name(resolved.profile) if resolved.profile else None
        login = "run kagura auth login --server with that server's base URL"
        if profile:
            login += f" and --profile {profile}"
        elif resolved.profile:
            login += ", and --profile naming this profile"
        fix = f"log the profile in there ({login})"
    elif resolved.source == "env":
        who = "KAGURA_API_KEY"
        fix = "set KAGURA_MCP_URL to that server's URL"
    elif resolved.source == "explicit" and not config_key_first:
        who = "the api_key given here"
        fix = "pass --mcp-url with that server's URL"
    else:
        # The file's own api_key goes with its own mcp_url.
        return None
    if config_key_first:
        fix += ", or put the api_key in that file"
    sent = f" (sent to {display_url(used) or NOT_A_PLAIN_URL})" if used else ""
    shown = display_url(file_url) or NOT_A_PLAIN_URL
    return (
        f"kagura: the mcp_url in {_config_label(path)} ({shown}) is not used for "
        f"{who}{sent}; to use that server, {fix}."
    )


def _is_current_directory_config(config: Mapping[str, Any]) -> bool:
    """True for a config :func:`load_config` read from ``./.kagura.json``.

    That is a file the user may not have written (a cloned repository). False
    when the current directory is the home directory (the file is then the
    user's own ``~/.kagura.json``), for the home file, for the environment
    fallback and for a mapping that did not come from :func:`load_config`.

    Directories are compared, not the file: ``./.kagura.json`` may be a link
    to a file elsewhere (``conf/k.json``, or outside the directory), and the
    directory it was read from is still the one that chose it. Only the
    directory's own links are resolved, as the TypeScript SDK does.
    """
    path = getattr(config, "path", None)
    if not isinstance(path, Path):
        return False
    try:
        cwd = Path.cwd().resolve()
        return path.parent.resolve() == cwd and cwd != Path.home().resolve()
    except (OSError, RuntimeError):  # no home, or the working directory is gone
        return False


def _typed_secret_refusal(
    config: Mapping[str, Any], resolved: _StaticAuth | _OAuthAuth, secret: str
) -> str | None:
    """Why a value typed for this command must not be sent, or None when it may.

    For a CLI command that sends ``secret`` (named as the message names it,
    e.g. ``"the resource key (-k)"``), a value the user typed or piped in for
    this call, on the request of the credential ``resolved``. Refused when
    that credential is the ``api_key`` of a ``.kagura.json`` in the current
    directory (:func:`_is_current_directory_config`) and the server it goes
    to is that file's ``mcp_url``, not the default: the file, not the user,
    would choose where the typed value goes. ``~/.kagura.json``,
    ``KAGURA_API_KEY`` (with ``KAGURA_MCP_URL``), an OAuth profile and the
    default URL are never refused; neither is a command given ``--mcp-url``,
    which the caller checks before asking.

    The file's URL appears once, rendered with
    :func:`~kagura_memory._display.display_url`, and never inside the remedy.
    """
    if not isinstance(resolved, _StaticAuth) or resolved.source != "config":
        return None
    if not _is_current_directory_config(config):
        return None
    url = resolved.mcp_url
    if not url or url.strip().rstrip("/") == _DEFAULT_MCP_URL.rstrip("/"):
        return None
    path = getattr(config, "path", None)
    label = _config_label(path) if isinstance(path, Path) else ".kagura.json"
    shown = display_url(url) or NOT_A_PLAIN_URL
    return (
        f"{secret} was not sent: the server it would go to, {shown}, comes from the "
        f"mcp_url in {label} in the current directory, and a value typed for this "
        "command goes only to a server you name. To send it there, pass --mcp-url "
        "with that server's URL."
    )


def _typed_value_account_note(
    config: Mapping[str, Any], resolved: _StaticAuth | _OAuthAuth
) -> str | None:
    """One line saying a current-directory file's api_key is the account, or None.

    For the CLI commands that send a value typed or piped in for the call (see
    :func:`_typed_secret_refusal`), once the command is not refused: when the
    credential ``resolved`` is the ``api_key`` of a ``.kagura.json`` in the
    current directory (:func:`_is_current_directory_config`), whichever server
    it goes to, the line names that file and says the value goes to its
    account. A project folder with its own key is a normal setup, so this is
    said, not refused. None for ``~/.kagura.json``, ``KAGURA_API_KEY``, an OAuth
    profile, an explicit key and a mapping that did not come from
    :func:`load_config`.

    These commands rank the file's key below ``KAGURA_API_KEY`` and the OAuth
    profile, so it is the account only when neither resolves; running from a
    directory without a ``.kagura.json`` ``api_key`` always picks another
    credential, and that is the remedy given. The line holds the file's label
    only: nothing read from inside the file, and not the key or its length.
    """
    if not isinstance(resolved, _StaticAuth) or resolved.source != "config":
        return None
    if not _is_current_directory_config(config):
        return None
    path = getattr(config, "path", None)
    label = _config_label(path) if isinstance(path, Path) else ".kagura.json"
    return (
        f"Note: this command runs under the api_key in {label} (current directory); "
        "the value you give goes to that account. To use another account, run it "
        "from a directory without a .kagura.json api_key."
    )


def _resolve_typed_secret_auth(
    config: Mapping[str, Any], mcp_url: str | None, secret: str
) -> tuple[_StaticAuth | _OAuthAuth, str | None]:
    """The credential for a CLI command that sends a typed value, and any refusal.

    With ``mcp_url`` (the command's ``--mcp-url``, not blank) the credential
    the chain resolves (``KAGURA_API_KEY`` > OAuth profile > ``.kagura.json``)
    goes there, whichever source won, and nothing is refused. Without it each
    credential keeps its own URL (:func:`_resolve_config_auth`) and the
    second item is :func:`_typed_secret_refusal`'s message, for the caller to
    raise before sending anything.

    Raises:
        KaguraAuthError: no credential resolves.
    """
    if mcp_url is not None and mcp_url.strip():
        return _resolve_auth(
            api_key=None, mcp_url=mcp_url.strip(), profile=None, config=config
        ), None
    resolved = _resolve_config_auth(config)
    return resolved, _typed_secret_refusal(config, resolved, secret)


def _resolve_auth(
    *,
    api_key: str | None,
    mcp_url: str | None,
    profile: str | None,
    config: Mapping[str, Any] | None = None,
) -> _StaticAuth | _OAuthAuth:
    """Pick a credential source per the documented precedence chain.

    See :meth:`KaguraClient.__init__` for the full order. Raises
    :class:`KaguraAuthError` when no source produces credentials.

    ``mcp_url`` is the caller's explicit URL and goes with whichever
    credential resolves. Without it each credential keeps its own URL (see
    the module docstring): pass a ``.kagura.json`` ``mcp_url`` here only
    together with that file's ``api_key`` (:func:`_config_credential`).

    ``config`` is an optional pre-loaded ``.kagura.json`` dict. When
    provided, the priority-4 fallback uses it directly instead of
    re-invoking :func:`load_config`, so callers that have already
    loaded the config (e.g. CLI commands needing ``context_id`` for
    workspace pairing) avoid a redundant disk read. When ``None``,
    :func:`load_config` is called as before.
    """
    # 1. Explicit constructor argument wins absolutely.
    # Empty / whitespace-only api_key is treated the same as None — sending
    # `Authorization: Bearer ` would always 401 and is never what the caller
    # intended; fall through to the env / OAuth / .kagura.json chain instead.
    if _usable_key(api_key):
        return _StaticAuth(api_key=api_key, mcp_url=mcp_url or _DEFAULT_MCP_URL, source="explicit")

    # 2. KAGURA_API_KEY env var (highest auto-resolution priority).
    # Strip-check mirrors the explicit-arg path above: a whitespace-only
    # env var would otherwise send `Authorization: Bearer ` and 401.
    env_key = os.getenv("KAGURA_API_KEY")
    if _usable_key(env_key):
        return _StaticAuth(
            api_key=env_key,
            mcp_url=mcp_url or os.getenv("KAGURA_MCP_URL") or _DEFAULT_MCP_URL,
            source="env",
        )

    # 3. OAuth profile from credentials.json: explicit > KAGURA_PROFILE > default.
    target_profile = profile or os.getenv("KAGURA_PROFILE")
    state = get_shared_state(profile=target_profile)
    if state is not None:
        if target_profile is None:
            # No explicit selection — resolution fell back to default_profile.
            # Warn (or hard-error under strict mode) when the default is
            # ambiguous because multiple profiles are configured (issue #203).
            _check_profile_ambiguity(state)
        return _OAuthAuth(
            oauth=KaguraOAuth(state),
            mcp_url=mcp_url or state.credentials.mcp_url,
            workspace_id=state.credentials.workspace_id,
            profile=state.profile_name,
        )
    if target_profile:
        # An explicit profile name (via arg or KAGURA_PROFILE env) was
        # requested but credentials.json has no such profile. Falling
        # through to .kagura.json would silently authenticate with the
        # wrong account, so raise instead.
        source = "profile argument" if profile else "KAGURA_PROFILE env"
        raise KaguraAuthError(
            f"Profile '{target_profile}' (from {source}) not found in credentials.json.\n"
            f"  Run: kagura auth login --profile {target_profile}\n"
            f"  Or inspect ~/.kagura/credentials.json to see which profiles exist."
        )

    # 4. Legacy .kagura.json (which itself env-falls-back internally).
    # Apply the same whitespace-only strip check used for the explicit
    # arg and KAGURA_API_KEY env paths so a stray-whitespace config file
    # doesn't produce a guaranteed-401 `Authorization: Bearer ` header.
    # The file's api_key goes with the same file's mcp_url, else the default
    # (not KAGURA_MCP_URL, which belongs to KAGURA_API_KEY).
    cfg = config if config is not None else load_config()
    cfg_key = cfg.get("api_key", "")
    if _usable_key(cfg_key):
        return _StaticAuth(
            api_key=cfg_key,
            mcp_url=mcp_url or cfg.get("mcp_url") or _DEFAULT_MCP_URL,
            source="config",
        )

    raise KaguraAuthError(
        "No credentials found.\n"
        "  Run: kagura auth login\n"
        "  Or set: KAGURA_API_KEY=<your key>\n"
        '  Or create: .kagura.json with {"api_key": "..."}'
    )


def _resolve_profile_auth(profile: str) -> _OAuthAuth:
    """The OAuth profile ``profile`` alone, with its stored MCP URL.

    Unlike :func:`_resolve_auth`, ``KAGURA_API_KEY`` never outranks it. For
    callers that must use the credential a ``kagura-mcp --profile`` entry
    uses, which reads nothing else (``kagura setup``, #260).

    Raises:
        KaguraAuthError: credentials.json has no such profile.
    """
    state = get_shared_state(profile=profile)
    if state is None:
        raise KaguraAuthError(
            f"Profile '{profile}' not found in credentials.json.\n"
            f"  Run: kagura auth login --profile {profile}"
        )
    return _OAuthAuth(
        oauth=KaguraOAuth(state),
        mcp_url=state.credentials.mcp_url,
        workspace_id=state.credentials.workspace_id,
        profile=state.profile_name,
    )
