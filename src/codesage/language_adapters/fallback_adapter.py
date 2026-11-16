"""Fallback language adapter using deterministic line chunking."""

from typing import List, Optional, Set, Tuple

from codesage.extractors import CodeUnit, LineChunkExtractor
from codesage.language_adapters.base import BaseLanguageAdapter


class FallbackAdapter(BaseLanguageAdapter):
    """Deterministic line-based fallback chunker for unsupported languages or plain text."""

    def __init__(self, chunk_size: int = 50, language_name: str = "text"):
        self.chunk_size = chunk_size
        self._language_name = language_name
        self._chunker = LineChunkExtractor(chunk_size=chunk_size)

    @property
    def language_id(self) -> str:
        return self._language_name

    @property
    def supported_extensions(self) -> Set[str]:
        return set()

    def is_available(self) -> bool:
        return True

    def extract_code_units(
        self,
        rel_path: str,
        source_text: str,
        max_unit_lines: int = 250,
    ) -> Tuple[List[CodeUnit], str, List[str]]:
        reason = f"Language '{self._language_name}' using deterministic line chunk fallback"
        units = self._chunker.extract(
            rel_path=rel_path,
            source_text=source_text,
            language=self._language_name,
            reason=reason,
        )
        return units, "fallback", [reason]

