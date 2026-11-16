"""Base classes and standardized interfaces for language adapters."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from codesage.extractors import (
    CodeUnit,
    compute_sha256,
    make_unit_id,
    split_large_unit_if_needed,
)


@dataclass
class ImportStatement:
    """Represents an extracted module, package, or file import statement."""

    raw_statement: str
    source_path: str
    import_target: str
    imported_symbols: List[Tuple[str, Optional[str]]] = field(default_factory=list)  # (symbol, alias)
    is_relative: bool = False
    is_external: bool = False
    line: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_statement": self.raw_statement,
            "source_path": self.source_path,
            "import_target": self.import_target,
            "imported_symbols": self.imported_symbols,
            "is_relative": self.is_relative,
            "is_external": self.is_external,
            "line": self.line,
        }


@dataclass
class InheritanceRelation:
    """Represents class inheritance or interface implementation."""

    sub_class: str
    base_classes: List[str]
    source_unit_id: str
    line: Optional[int] = None
    is_interface_implementation: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sub_class": self.sub_class,
            "base_classes": self.base_classes,
            "source_unit_id": self.source_unit_id,
            "line": self.line,
            "is_interface_implementation": self.is_interface_implementation,
        }


@dataclass
class CallSite:
    """Represents a function call, method invocation, or class instantiation."""

    caller_unit_id: str
    callee_name: str
    line: Optional[int] = None
    is_constructor: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "caller_unit_id": self.caller_unit_id,
            "callee_name": self.callee_name,
            "line": self.line,
            "is_constructor": self.is_constructor,
        }


class BaseLanguageAdapter(ABC):
    """Abstract base class defining standardized operations across all languages."""

    @property
    @abstractmethod
    def language_id(self) -> str:
        """Canonical language identifier (e.g. 'python', 'javascript', 'dart')."""
        pass

    @property
    @abstractmethod
    def supported_extensions(self) -> Set[str]:
        """Set of file extensions handled by this adapter (e.g. {'.py', '.pyw'})."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if required parser dependencies are present and usable."""
        pass

    @abstractmethod
    def extract_code_units(
        self,
        rel_path: str,
        source_text: str,
        max_unit_lines: int = 250,
    ) -> Tuple[List[CodeUnit], str, List[str]]:
        """Extract structural code units (classes, methods, functions, etc.).

        Returns (units, parser_status, warnings).
        """
        pass

    def extract_imports(
        self,
        rel_path: str,
        source_text: str,
    ) -> List[ImportStatement]:
        """Extract import statements from source code."""
        return []

    def extract_inheritance(
        self,
        units: List[CodeUnit],
        source_text: str,
    ) -> List[InheritanceRelation]:
        """Extract class inheritance and interface relationships."""
        return []

    def extract_call_sites(
        self,
        units: List[CodeUnit],
        source_text: str,
    ) -> List[CallSite]:
        """Extract call sites and constructor invocations from code units."""
        return []

    def _get_node_lines(self, node: Any, total_lines: int) -> Tuple[int, int]:
        """Helper to convert Tree-sitter start and end points to 1-based inclusive lines."""
        s_row = node.start_point[0]
        e_row = node.end_point[0]
        e_col = node.end_point[1]
        start_line = s_row + 1
        end_line = e_row + 1
        if e_col == 0 and e_row > s_row:
            end_line = e_row
        start_line = max(1, min(start_line, total_lines))
        end_line = max(start_line, min(end_line, total_lines))
        return start_line, end_line

