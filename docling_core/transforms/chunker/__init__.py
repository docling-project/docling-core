"""Define the chunker types."""

from typing import TYPE_CHECKING, Any

from docling_core.transforms.chunker.base import BaseChunk, BaseChunker, BaseMeta
from docling_core.transforms.chunker.code_chunking.base_code_chunking_strategy import (
    BaseCodeChunkingStrategy,
)
from docling_core.transforms.chunker.code_chunking.code_chunk import (
    CodeChunk,
    CodeChunkType,
    CodeDocMeta,
)
from docling_core.transforms.chunker.doc_chunk import DocChunk, DocMeta
from docling_core.transforms.chunker.hierarchical_chunker import HierarchicalChunker
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.page_chunker import PageChunker
from docling_core.types.doc.labels import CodeLanguageLabel

if TYPE_CHECKING:
    from docling_core.transforms.chunker.code_chunking.standard_code_chunking_strategy import (
        StandardCodeChunkingStrategy,
    )

__all__ = [
    "BaseChunk",
    "BaseChunker",
    "BaseCodeChunkingStrategy",
    "BaseMeta",
    "CodeChunk",
    "CodeChunkType",
    "CodeDocMeta",
    "CodeLanguageLabel",
    "DocChunk",
    "DocMeta",
    "HierarchicalChunker",
    "HybridChunker",
    "PageChunker",
    "StandardCodeChunkingStrategy",
]


def __getattr__(name: str) -> Any:
    """Lazily import optional code-chunking dependencies on first use."""
    if name == "StandardCodeChunkingStrategy":
        from docling_core.transforms.chunker.code_chunking.standard_code_chunking_strategy import (
            StandardCodeChunkingStrategy as cls,
        )

        globals()[name] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
