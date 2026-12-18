"""Rendering file-supplied values in CLI notices, warnings and doctor checks.

A ``.kagura.json`` may come from a repository the user cloned rather than
from the user, so a value read from it (its ``mcp_url``, a server base
derived from that) is shown only in a form that cannot rewrite the terminal
or add lines to a log: :func:`display_url` returns the URL itself only when
it is a plain ``http(s)`` URL, and ``None`` otherwise, for the caller to show
:data:`NOT_A_PLAIN_URL` in its place. Comparisons and requests keep using the
raw value; only what is printed changes.

Such a value is only ever described, never placed inside a command the user
is meant to copy and run or after a flag or variable assignment: a remedy
names the flag or variable and says which value goes there ("pass --mcp-url
with that server's URL"). :func:`display_url` also refuses characters a shell
reads as syntax, so a rendered URL copied out of a message by hand is plain
text too.

This module imports nothing from the package, so any module may use it.
"""

from __future__ import annotations

import re
import unicodedata
from urllib.parse import urlsplit

NOT_A_PLAIN_URL = "(a value that is not a plain http(s) URL)"
"""What a notice shows in place of a value :func:`display_url` will not show."""

DISPLAY_URL_MAX = 200
"""The longest URL shown whole; a longer one is cut to this many characters."""

_ELLIPSIS = "..."

# Control characters (Cc: C0, DEL, C1), format characters (Cf: the
# bidirectional embeddings, overrides and isolates U+202A-202E and
# U+2066-2069, the marks U+200E/U+200F/U+061C, zero-width characters),
# lone surrogates (Cs) and separators (Zs/Zl/Zp).
_REFUSED_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Zs", "Zl", "Zp"})

# Characters a shell reads as syntax (or that start a glob or history
# expansion). '#', '~', '%' and '@' outside the authority are kept: a fragment,
# a home-relative path segment and percent-encoding are ordinary in a URL.
_SHELL_CHARS = frozenset("`$;&|<>'\"\\(){}[]*!")

# A profile name shown in a command to paste: nothing a shell would expand.
_PLAIN_NAME_RE = re.compile(r"[A-Za-z0-9._@+-]{1,64}")


def _plain_text(value: str) -> bool:
    return not any(ch.isspace() or unicodedata.category(ch) in _REFUSED_CATEGORIES for ch in value)


def display_url(value: object) -> str | None:
    """``value`` as it may be printed in a notice, or ``None`` to show nothing of it.

    The value is shown only when it is a string that parses as an ``http``
    or ``https`` URL with a host and no userinfo (``user:pass@``), and holds
    no control character (C0, C1, DEL), no bidirectional or other format
    character, no whitespace and none of :data:`_SHELL_CHARS`. A value longer
    than :data:`DISPLAY_URL_MAX` is cut to that length, ending in ``...``.
    The result is for the descriptive part of a message only, never for a
    command to paste.
    """
    if not isinstance(value, str) or not value or not _plain_text(value):
        return None
    if any(ch in _SHELL_CHARS for ch in value):
        return None
    try:
        parts = urlsplit(value)
        host = parts.hostname
    except ValueError:  # e.g. a bad port
        return None
    if parts.scheme.lower() not in ("http", "https") or not host:
        return None
    if "@" in parts.netloc:  # userinfo, even an empty one
        return None
    if len(value) <= DISPLAY_URL_MAX:
        return value
    return value[: DISPLAY_URL_MAX - len(_ELLIPSIS)] + _ELLIPSIS


def display_name(value: object) -> str | None:
    """A profile name as it may be pasted in a command, or ``None``.

    Only for a name from the user's own credentials file, never for a value
    read from a ``.kagura.json``.
    """
    if isinstance(value, str) and _PLAIN_NAME_RE.fullmatch(value):
        return value
    return None
