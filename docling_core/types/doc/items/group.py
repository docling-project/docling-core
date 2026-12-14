"""Group (container) document items."""

import typing
from typing import TYPE_CHECKING

from pydantic import Field, SerializerFunctionWrapHandler, field_validator, model_serializer, model_validator
from typing_extensions import Self, deprecated

from docling_core.types.doc.common.reference import ProvenanceItem
from docling_core.types.doc.items.node import NodeItem
from docling_core.types.doc.items.text import ListItem
from docling_core.types.doc.labels import GroupLabel

if TYPE_CHECKING:
    from docling_core.types.doc.document import DoclingDocument


class GroupItem(NodeItem):  # Container type, can't be a leaf node
    """GroupItem."""

    name: str = (
        "group"  # Name of the group, e.g. "Introduction Chapter",
        # "Slide 5", "Navigation menu list", ...
    )
    # TODO narrow down to allowed values, i.e. excluding those used for subtypes
    label: GroupLabel = GroupLabel.UNSPECIFIED
    prov: list[ProvenanceItem] = Field(
        default_factory=list,
        description="Explicit layout provenance for this group; empty when its location is unknown.",
    )

    @model_validator(mode="after")
    def _inline_group_has_no_location(self) -> Self:
        # DocLang writes a located paragraph of runs as a located text item that holds the inline group.
        if self.label == GroupLabel.INLINE and self.prov:
            raise ValueError("An inline group has no location of its own; locate the text item that holds it.")
        return self

    @model_serializer(mode="wrap")
    def _custom_pydantic_serialize(self, handler: SerializerFunctionWrapHandler) -> dict:
        dumped = handler(self)
        if dumped.get("prov") == []:
            del dumped["prov"]
        return dumped


class ListGroup(GroupItem):
    """ListGroup."""

    label: typing.Literal[GroupLabel.LIST] = GroupLabel.LIST  # type: ignore[assignment]

    @field_validator("label", mode="before")
    @classmethod
    def patch_ordered(cls, value):
        """patch_ordered."""
        return GroupLabel.LIST if value == GroupLabel.ORDERED_LIST else value

    def first_item_is_enumerated(self, doc: "DoclingDocument"):
        """Whether the first list item is enumerated."""
        return (
            len(self.children) > 0
            and isinstance(first_child := self.children[0].resolve(doc), ListItem)
            and first_child.enumerated
        )


@deprecated("Use ListGroup instead.")
class OrderedList(GroupItem):
    """OrderedList."""

    label: typing.Literal[GroupLabel.ORDERED_LIST] = GroupLabel.ORDERED_LIST  # type: ignore[assignment]


class InlineGroup(GroupItem):
    """InlineGroup."""

    label: typing.Literal[GroupLabel.INLINE] = GroupLabel.INLINE


UnorderedList = ListGroup
