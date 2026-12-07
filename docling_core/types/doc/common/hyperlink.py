# Copyright © Docling a Series of LF Projects, LLC
# For web site terms of use, trademark policy and other project policies please see https://lfprojects.org.
"""URI reference handling shared by text items and document exporters."""

import re
from typing import Final

_URI_SCHEME_RE: Final[re.Pattern[str]] = re.compile(r"([A-Za-z][A-Za-z0-9+.\-]*):")
_URI_IGNORED_CHARS_RE: Final[re.Pattern[str]] = re.compile(r"[\t\r\n]")
_URI_LEADING_CHARS: Final[str] = "".join(chr(c) for c in range(0x21))


def hyperlink_scheme(uri: str) -> str:
    """Read a leading scheme, ignoring whitespace and controls as browsers do."""
    cleaned = _URI_IGNORED_CHARS_RE.sub("", uri).lstrip(_URI_LEADING_CHARS)
    match = _URI_SCHEME_RE.match(cleaned)
    return match.group(1).lower() if match else ""


def protect_relative_path(path: str) -> str:
    """Restore the dot segment required by RFC 3986 §4.2, preserving drive letters."""
    return "./" + path if len(hyperlink_scheme(path)) > 1 else path
