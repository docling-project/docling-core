import warnings
from collections.abc import Iterator
from functools import cached_property
from typing import Annotated, Any

from pydantic import ConfigDict, Field, computed_field

from docling_core.transforms.chunker import BaseChunk, BaseChunker, DocChunk, DocMeta
from docling_core.transforms.chunker.hierarchical_chunker import (
    ChunkingSerializerProvider,
)
from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer
from docling_core.transforms.chunker.tokenizer.huggingface import get_default_tokenizer
from docling_core.transforms.serializer.base import (
    BaseSerializerProvider,
)
from docling_core.types import DoclingDocument


class LineBasedTokenChunker(BaseChunker):
    """Tokenization-aware chunker that preserves line boundaries.

    This chunker serializes the document content into text and attempts to keep lines
    intact within chunks. It only splits a line if it exceeds the maximum token limit on
    its own. This is particularly useful for structured content like tables, code, or logs
    where line boundaries are semantically important.

    The chunker supports adding a repeated prefix to each chunk, which can be useful for
    keeping context like headers or metadata, while also offering flexibility when unusually
    long lines appear. If a line is too large to fit alongside the prefix, the chunker
    can either split the line across multiple prefixed chunks to maintain a consistent
    format, or temporarily drop the prefix for that line to preserve the line's
    integrity.

    Note:
        If the prefix itself exceeds max_tokens, it will be split into multiple
        standalone chunks and only included at the beginning of the output.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    tokenizer: Annotated[
        BaseTokenizer,
        Field(
            default_factory=get_default_tokenizer,
            description="The tokenizer to use; either instantiated object or name or path of respective pretrained model",
        ),
    ]

    max_tokens_override: Annotated[
        int | None,
        Field(
            gt=0, description="Optional token limit override to constrain chunk size independently of the tokenizer."
        ),
    ] = None

    prefix: Annotated[
        str,
        Field(
            default="",
            description="Text that appears at the beginning of each chunk. Useful for adding context like table headers",
        ),
    ]

    omit_prefix_on_overflow: Annotated[
        bool,
        Field(default=False, description="When True, omit prefix for lines that would overflow with it. "),
    ]

    serializer_provider: Annotated[
        BaseSerializerProvider,
        Field(
            default_factory=ChunkingSerializerProvider,
            description="Provider for document serialization during chunking",
        ),
    ]

    @computed_field  # type: ignore[misc]
    @cached_property
    def prefix_chunks(self) -> list[str]:
        """Cached list of prefix chunks, computed during initialization.

        If the prefix is larger than max_tokens, it will be split into multiple chunks.
        """
        if not self.prefix:
            return []

        token_count = self.tokenizer.count_tokens(self.prefix)
        if token_count >= self.max_tokens:
            warnings.warn(
                f"Chunks prefix is too long ({token_count} tokens) for chunk size {self.max_tokens}. "
                f"It will be split into multiple chunks and only included in the first chunk(s). "
                f"Consider increasing max_tokens to accommodate the full prefix in each chunk."
            )
            # Split the prefix into chunks using a temporary chunker with no prefix
            temp_chunker = LineBasedTokenChunker(
                tokenizer=self.tokenizer,
                max_tokens_override=self.max_tokens_override,
                prefix="",
                omit_prefix_on_overflow=False,
                serializer_provider=self.serializer_provider,
            )
            return temp_chunker.chunk_text([self.prefix])

        return [self.prefix]

    @computed_field  # type: ignore[misc]
    @cached_property
    def prefix_len(self) -> int:
        """Cached token count of the prefix that fits in a single chunk.

        Returns 0 if prefix needs to be split into multiple chunks.
        """
        if not self.prefix:
            return 0

        token_count = self.tokenizer.count_tokens(self.prefix)
        if token_count >= self.max_tokens:
            return 0
        return token_count

    @property
    def max_tokens(self) -> int:
        """Maximum number of tokens allowed in a chunk.

        Returns max_tokens_override if set, otherwise the maximum tokens
        reported by the tokenizer.
        """
        return self.max_tokens_override or self.tokenizer.get_max_tokens()

    def model_post_init(self, __context) -> None:
        # Trigger computation of prefix_chunks to validate prefix length
        _ = self.prefix_chunks
        # Track whether we've warned about prefix omission
        self._prefix_omitted_warned = False

    def chunk(self, dl_doc: DoclingDocument, **kwargs: Any) -> Iterator[BaseChunk]:
        """Chunk the provided document using line-based token-aware chunking.

        Args:
            dl_doc (DoclingDocument): document to chunk

        Yields:
            Iterator[BaseChunk]: iterator over extracted chunks
        """
        my_doc_ser = self.serializer_provider.get_serializer(doc=dl_doc)
        ser_res = my_doc_ser.serialize()

        if not ser_res.text:
            return

        text_chunks = self.chunk_text(lines=ser_res.text.splitlines(True))

        for chunk_text in text_chunks:
            yield DocChunk(
                text=chunk_text,
                meta=DocMeta(
                    doc_items=ser_res.get_unique_doc_items(),
                    headings=None,
                    origin=dl_doc.origin,
                ),
            )

    def chunk_text(self, lines: list[str]) -> list[str]:
        chunks = []

        # Handle prefix chunks - add them first if prefix is too large
        if self.prefix_chunks and self.prefix_len == 0:
            # Prefix is too large, add prefix chunks first
            chunks.extend(self.prefix_chunks)
            # Continue with regular chunking without prefix
            current = ""
            current_len = 0
        else:
            # Check if first line would overflow with prefix when omit_prefix_on_overflow=True
            # If yes, add prefix as a standalone chunk first to ensure it's visible
            if self.omit_prefix_on_overflow and self.prefix_len > 0 and lines:
                # If first line would overflow with prefix, add prefix as standalone chunk
                if not self._fits_within_budget(lines[0], 0, self.max_tokens, prefix=self.prefix):
                    chunks.append(self.prefix)
                    current = ""
                    current_len = 0
                else:
                    # First line fits with prefix, use normal flow
                    current = self.prefix
                    current_len = self.prefix_len
            else:
                # Normal case: prefix fits in a single chunk or no prefix
                current = self.prefix
                current_len = self.prefix_len

        for line in lines:
            pos = 0

            while True:
                available = self.max_tokens - current_len

                # If the remaining part fits entirely into current chunk → append and stop
                if self._fits_within_budget(line, pos, self.max_tokens, prefix=current):
                    current += line[pos:]
                    current_len = self.tokenizer.count_tokens(current)
                    break

                # Remaining does NOT fit into current chunk.
                # If it CAN fit into a fresh chunk → flush current and start new one.
                fresh_prefix = self.prefix if self.prefix_len > 0 else ""
                if self._fits_within_budget(line, pos, self.max_tokens, prefix=fresh_prefix):
                    if current:
                        chunks.append(current)
                    # Only add prefix to new chunks if it fits (prefix_len > 0)
                    current = fresh_prefix
                    current_len = self.prefix_len
                    # loop continues to retry fitting `line[pos:]`
                    continue

                # Check if omitting prefix would allow the line to fit
                # (only if line itself is not larger than max_tokens)
                if (
                    self.omit_prefix_on_overflow
                    and self.prefix_len > 0
                    and self._fits_within_budget(line, pos, self.max_tokens)
                ):
                    # Warn once when prefix is actually omitted
                    if not self._prefix_omitted_warned:
                        warnings.warn(
                            f"Prefix omitted for at least one line due to omit_prefix_on_overflow=True. "
                            f"Line would overflow with prefix ({self.prefix_len} tokens) but fits without it "
                            f"within max_tokens ({self.max_tokens}). This may result in inconsistent chunk formatting.",
                            UserWarning,
                            stacklevel=4,
                        )
                        self._prefix_omitted_warned = True

                    # Omit prefix for this line to make it fit
                    # Only append current if it contains more than just the prefix
                    if current and current != self.prefix:
                        chunks.append(current)
                    current = ""
                    current_len = 0
                    # loop continues to retry fitting `line[pos:]` without prefix
                    continue

                # Remaining is too large even for an empty chunk → split it.
                # Split off the first segment that fits into current.
                end = self._find_split_end(
                    line,
                    start=pos,
                    token_limit=available,
                    prefer_word_boundary=True,
                    prefix="",
                )
                take = line[pos:end]

                while take and self.tokenizer.count_tokens(current + take) > self.max_tokens:
                    take_limit = self.tokenizer.count_tokens(take) - 1
                    end = self._find_split_end(
                        line,
                        start=pos,
                        token_limit=take_limit,
                        prefer_word_boundary=True,
                        prefix="",
                    )
                    take = line[pos:end]

                if not take:
                    end = self._find_split_end(
                        line,
                        start=pos,
                        token_limit=self.max_tokens,
                        prefer_word_boundary=True,
                        prefix=current,
                    )
                    take = line[pos:end]

                if not take:
                    if current:
                        chunks.append(current)
                        if self.prefix_len > 0 and not self.omit_prefix_on_overflow:
                            current = self.prefix
                            current_len = self.prefix_len
                        else:
                            current = ""
                            current_len = 0
                        continue
                    raise ValueError(f"Character {line[pos]!r} cannot fit within the token budget of {self.max_tokens}")

                # Add the taken part and advance cursor
                current += take
                pos = end

                # flush the current chunk (full)
                chunks.append(current)

                # Determine whether to add prefix to the next chunk
                # If omit_prefix_on_overflow is True, don't add prefix for overflow chunks
                if self.prefix_len > 0 and not self.omit_prefix_on_overflow:
                    current = self.prefix
                    current_len = self.prefix_len
                else:
                    # Warn once when prefix is omitted for overflow chunks
                    if self.omit_prefix_on_overflow and self.prefix_len > 0 and not self._prefix_omitted_warned:
                        warnings.warn(
                            f"Prefix omitted for at least one line due to omit_prefix_on_overflow=True. "
                            f"Line would overflow with prefix ({self.prefix_len} tokens) but fits without it "
                            f"within max_tokens ({self.max_tokens}). This may result in inconsistent chunk formatting.",
                            UserWarning,
                            stacklevel=4,
                        )
                        self._prefix_omitted_warned = True
                    current = ""
                    current_len = 0

            # end while for this line

        # push final chunk if non-empty
        # Check against both empty string and prefix (for when prefix fits)
        if current and (self.prefix_len == 0 or current != self.prefix):
            chunks.append(current)

        return chunks

    def split_by_token_limit(
        self,
        text: str,
        token_limit: int,
        prefer_word_boundary: bool = True,
    ) -> tuple[str, str]:
        """Split `text` into (head, tail) where `head` has at most `token_limit` tokens,
        and `tail` is the remainder. Uses binary search on character indices to minimize
        calls to `count_tokens`.

        Args:
            text: Input string to split.
            token_limit: Maximum number of tokens allowed in the head.
            prefer_word_boundary: If True, try to end the head on a whitespace boundary (without violating
                the token limit). If no boundary exists in range, fall back to the
                exact max index found by search.

        Returns:
           (head, tail) where `head` contains at most `token_limit` tokens, `tail` is the remaining suffix. If `token_limit <= 0`, returns ("", text).
        """
        return self._split_by_token_limit(
            text,
            token_limit=token_limit,
            prefer_word_boundary=prefer_word_boundary,
            prefix="",
        )

    def _fits_within_budget(self, text: str, start: int, budget: int, prefix: str = "") -> bool:
        """Check whether `prefix + text[start:]` fits in `budget` without tokenizing multi-MB tails."""
        if len(text) - start <= max(2048, budget * 16):
            return self.tokenizer.count_tokens(prefix + text[start:]) <= budget

        step = max(1024, budget * 4)
        while start + step < len(text):
            # +2 margin guards against non-monotonic BPE merges across a single splice
            if self.tokenizer.count_tokens(prefix + text[start : start + step]) > budget + 2:
                return False
            step *= 2

        return self.tokenizer.count_tokens(prefix + text[start:]) <= budget

    def _find_split_end(
        self,
        text: str,
        start: int,
        token_limit: int,
        prefer_word_boundary: bool,
        prefix: str,
    ) -> int:
        """Return end index in `[start, len(text)]` whose slice fits `token_limit` in O(C log C)."""
        if token_limit <= 0 or start >= len(text):
            return start

        lo = start
        step = max(64, token_limit * 4)
        while start + step < len(text):
            end = start + step
            tok_count = self.tokenizer.count_tokens(prefix + text[start:end])
            if tok_count <= token_limit:
                lo = end
                step *= 2
            elif tok_count <= token_limit + 2:
                step *= 2
            else:
                hi = end
                break
        else:
            if self.tokenizer.count_tokens(prefix + text[start:]) <= token_limit:
                return len(text)
            hi = len(text)

        search_hi = hi
        best_idx: int | None = lo if lo > start else None
        while lo <= hi:
            mid = (lo + hi) // 2
            tok_count = self.tokenizer.count_tokens(prefix + text[start:mid])
            if tok_count <= token_limit:
                best_idx = mid
                lo = mid + 1
            else:
                hi = mid - 1

        if best_idx is None or best_idx <= start:
            best_idx = next(
                (
                    index
                    for index in range(min(search_hi, len(text) - 1), start, -1)
                    if self.tokenizer.count_tokens(prefix + text[start:index]) <= token_limit
                ),
                None,
            )
            if best_idx is None:
                return start

        if prefer_word_boundary:
            last_space_index = text.rfind(" ", start, best_idx)
            if (
                last_space_index > start
                and self.tokenizer.count_tokens(prefix + text[start:last_space_index]) <= token_limit
            ):
                best_idx = last_space_index

        return best_idx

    def _split_by_token_limit(
        self,
        text: str,
        token_limit: int,
        prefer_word_boundary: bool,
        prefix: str,
    ) -> tuple[str, str]:
        end = self._find_split_end(
            text,
            start=0,
            token_limit=token_limit,
            prefer_word_boundary=prefer_word_boundary,
            prefix=prefix,
        )
        return text[:end], text[end:]
