"""Define classes for plain-text serialization."""

from pathlib import Path, PurePath
from typing import Any, Union

from pydantic import AnyUrl
from typing_extensions import override

from docling_core.transforms.serializer.base import BaseTableSerializer, BaseTextSerializer
from docling_core.transforms.serializer.markdown import (
    MarkdownDocSerializer,
    MarkdownParams,
    MarkdownTableSerializer,
    MarkdownTextSerializer,
)
from docling_core.types.doc.document import (
    SectionHeaderItem,
    TitleItem,
)


class PlainTextParams(MarkdownParams):
    """Plain-text serialization parameters."""

    escape_underscores: bool = False
    escape_html: bool = False
    image_placeholder: str = ""
    format_code_blocks: bool = False


class PlainTextTextSerializer(MarkdownTextSerializer):
    """Text serializer that emits headings and titles without ``#`` markers."""

    @override
    def _md_line_breaks(self, text: str) -> str:
        return text

    @override
    def _heading_line_breaks(self, text: str) -> str:
        return text

    @override
    def _format_heading(
        self,
        text: str,
        item: TitleItem | SectionHeaderItem,
        in_table_cell: bool = False,
    ) -> str:
        """Return the heading text without any ``#`` markers.

        Args:
            text: The heading text content, already post-processed.
            item: The title or section header item being formatted.
            in_table_cell: Accepted for interface compatibility; has no effect
                because this serializer always returns plain text.

        Returns:
            The undecorated heading text.
        """
        return text


class PlainTextTableSerializer(MarkdownTableSerializer):
    """Table serializer that emits document index entries without Markdown escapes."""

    @staticmethod
    @override
    def _escape_list_item_start(text: str) -> str:
        return text


class PlainTextDocSerializer(MarkdownDocSerializer):
    """Document serializer that produces clean plain text.

    Strips all Markdown decoration — heading markers, bold/italic/strikethrough
    markers, underline and sub/superscript tags, and hyperlink syntax — while
    keeping list bullets (``-``), ordered list numbers, and table-cell
    separators (``|``) intact.
    """

    text_serializer: BaseTextSerializer = PlainTextTextSerializer()
    table_serializer: BaseTableSerializer = PlainTextTableSerializer()
    params: PlainTextParams = PlainTextParams()

    @override
    def serialize_bold(self, text: str, **kwargs: Any) -> str:
        """Apply plain-text bold serialization."""
        return text

    @override
    def serialize_italic(self, text: str, **kwargs: Any) -> str:
        """Apply plain-text italic serialization."""
        return text

    @override
    def serialize_strikethrough(self, text: str, **kwargs: Any) -> str:
        """Apply plain-text strikethrough serialization."""
        return text

    @override
    def serialize_underline(self, text: str, **kwargs: Any) -> str:
        """Apply plain-text underline serialization."""
        return text

    @override
    def serialize_subscript(self, text: str, **kwargs: Any) -> str:
        """Apply plain-text subscript serialization."""
        return text

    @override
    def serialize_superscript(self, text: str, **kwargs: Any) -> str:
        """Apply plain-text superscript serialization."""
        return text

    @override
    def serialize_hyperlink(
        self,
        text: str,
        hyperlink: AnyUrl | PurePath,
        **kwargs: Any,
    ) -> str:
        """Return the link label only, discarding the URL."""
        return text
