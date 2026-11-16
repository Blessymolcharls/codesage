"""Registry for discovering and dispatching language adapters."""

from pathlib import Path
from typing import Dict, List, Optional, Set

from codesage.language_adapters.base import BaseLanguageAdapter
from codesage.language_adapters.dart_adapter import DartAdapter
from codesage.language_adapters.fallback_adapter import FallbackAdapter
from codesage.language_adapters.java_adapter import JavaAdapter
from codesage.language_adapters.javascript_adapter import JavaScriptAdapter
from codesage.language_adapters.python_adapter import PythonAdapter
from codesage.language_adapters.typescript_adapter import TypeScriptAdapter


class LanguageAdapterRegistry:
    """Central registry mapping file extensions and language names to adapters."""

    def __init__(self, chunk_size: int = 50):
        self.chunk_size = chunk_size
        self._adapters_by_language: Dict[str, BaseLanguageAdapter] = {}
        self._adapters_by_extension: Dict[str, BaseLanguageAdapter] = {}
        self._default_fallback = FallbackAdapter(chunk_size=chunk_size, language_name="text")
        self._init_defaults()

    def _init_defaults(self) -> None:
        adapters: List[BaseLanguageAdapter] = [
            PythonAdapter(chunk_size=self.chunk_size),
            JavaScriptAdapter(chunk_size=self.chunk_size),
            TypeScriptAdapter(chunk_size=self.chunk_size),
            DartAdapter(chunk_size=self.chunk_size),
            JavaAdapter(chunk_size=self.chunk_size),
        ]
        for adapter in adapters:
            self.register(adapter)

    def register(self, adapter: BaseLanguageAdapter) -> None:
        """Register a language adapter for its language ID and supported extensions."""
        self._adapters_by_language[adapter.language_id.lower()] = adapter
        for ext in adapter.supported_extensions:
            self._adapters_by_extension[ext.lower()] = adapter

    def get_adapter_for_path(self, path: Path | str) -> BaseLanguageAdapter:
        """Find appropriate adapter based on file extension, returning fallback if unknown."""
        p = Path(path)
        ext = p.suffix.lower()
        if ext in self._adapters_by_extension:
            return self._adapters_by_extension[ext]

        # Check language inference for generic extensions
        lang = self.detect_language_name(p)
        if lang in self._adapters_by_language:
            return self._adapters_by_language[lang]

        return FallbackAdapter(chunk_size=self.chunk_size, language_name=lang)

    def get_adapter_for_language(self, language: str) -> BaseLanguageAdapter:
        """Find appropriate adapter based on language name."""
        lang_clean = language.strip().lower()
        if lang_clean in self._adapters_by_language:
            return self._adapters_by_language[lang_clean]
        return FallbackAdapter(chunk_size=self.chunk_size, language_name=lang_clean)

    def detect_language_name(self, path: Path | str) -> str:
        """Infer canonical language name from file extension."""
        p = Path(path)
        ext = p.suffix.lower()
        if ext in (".py", ".pyw"):
            return "python"
        if ext in (".js", ".jsx", ".mjs", ".cjs"):
            return "javascript"
        if ext in (".ts", ".tsx"):
            return "typescript"
        if ext == ".dart":
            return "dart"
        if ext == ".java":
            return "java"
        if ext == ".go":
            return "go"
        if ext == ".rs":
            return "rust"
        if ext in (".c", ".h"):
            return "c"
        if ext in (".cpp", ".cc", ".cxx", ".hpp"):
            return "cpp"
        if ext == ".cs":
            return "csharp"
        if ext == ".rb":
            return "ruby"
        if ext == ".php":
            return "php"
        if ext == ".swift":
            return "swift"
        if ext in (".kt", ".kts"):
            return "kotlin"
        if ext == ".scala":
            return "scala"
        return "text"

    def list_supported_languages(self) -> List[str]:
        """Return list of distinct language IDs registered with full AST support."""
        return sorted(list(self._adapters_by_language.keys()))

    def list_supported_extensions(self) -> Set[str]:
        """Return all file extensions supported across all adapters."""
        return set(self._adapters_by_extension.keys())


# Global default registry instance
default_registry = LanguageAdapterRegistry()

