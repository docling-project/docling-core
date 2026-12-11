"""Text formatting models."""

from enum import Enum

from pydantic import BaseModel, Field, SerializerFunctionWrapHandler, model_serializer


class Script(str, Enum):
    """Text script position."""

    BASELINE = "baseline"
    SUB = "sub"
    SUPER = "super"


class Formatting(BaseModel):
    """Formatting."""

    bold: bool = False
    italic: bool = False
    underline: bool = False
    strikethrough: bool = False
    script: Script = Script.BASELINE
    quote: bool = Field(
        default=False,
        description=(
            "Whether the run is inline content quoted from another source (HTML `<q>`, PDF `Quote`). "
            "Quotation marks, if any, stay in the text."
        ),
    )

    @model_serializer(mode="wrap")
    def _custom_pydantic_serialize(self, handler: SerializerFunctionWrapHandler) -> dict:
        dumped = handler(self)

        # suppress the quote flag when unset, so that documents without quotes serialize as before:
        if dumped.get("quote") is False:
            del dumped["quote"]

        return dumped
