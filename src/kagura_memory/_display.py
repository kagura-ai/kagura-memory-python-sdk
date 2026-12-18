"""Rendering file-supplied values in CLI notices, warnings and doctor checks.

A ``.kagura.json`` may come from a repository the user cloned rather than
from the user, so a value read from it (its ``mcp_url``, a server base
derived from that) is shown only in a form that cannot rewrite the terminal
or add lines to a log: :func:`display_url` returns the URL itself only when
it is a plain ``http(s)`` URL, and ``None`` otherwise, for the caller to show
:data:`NOT_A_PLAIN_URL` in its place. Comparisons and requests keep using the
raw value; only what is printed changes.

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

# A profile name shown in a command to paste: nothing a shell would expand.
_PLAIN_NAME_RE = re.compile(r"[A-Za-z0-9._@+-]{1,64}")


def _plain_text(value: str) -> bool:
    return not any(ch.isspace() or unicodedata.category(ch) in _REFUSED_CATEGORIES for ch in value)


def display_url(value: object, *, whole: bool = False) -> str | None:
    """``value`` as it may be printed in a notice, or ``None`` to show nothing of it.

    The value is shown only when it is a string that parses as an ``http``
    or ``https`` URL with a host and holds no control character (C0, C1,
    DEL), no bidirectional or other format character and no whitespace. A
    value longer than :data:`DISPLAY_URL_MAX` is cut to that length, ending
    in ``...``; with ``whole=True`` (a command for the user to paste) it is
    not shown at all instead, since a cut URL would point somewhere else.
    """
    if not isinstance(value, str) or not value or not _plain_text(value):
        return None
    try:
        parts = urlsplit(value)
        host = parts.hostname
    except ValueError:  # e.g. an unbalanced IPv6 bracket or a bad port
        return None
    if parts.scheme.lower() not in ("http", "https") or not host:
        return None
    if len(value) <= DISPLAY_URL_MAX:
        return value
    if whole:
        return None
    return value[: DISPLAY_URL_MAX - len(_ELLIPSIS)] + _ELLIPSIS


def display_name(value: object) -> str | None:
    """A profile or similar name as it may be pasted in a command, or ``None``."""
    if isinstance(value, str) and _PLAIN_NAME_RE.fullmatch(value):
        return value
    return None
