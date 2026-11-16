"""Language adapter package for multi-language AST extraction and graph analysis."""

from codesage.language_adapters.base import (
    BaseLanguageAdapter,
    CallSite,
    ImportStatement,
    InheritanceRelation,
)
from codesage.language_adapters.dart_adapter import DartAdapter
from codesage.language_adapters.fallback_adapter import FallbackAdapter
from codesage.language_adapters.java_adapter import JavaAdapter
from codesage.language_adapters.javascript_adapter import JavaScriptAdapter
from codesage.language_adapters.python_adapter import PythonAdapter
from codesage.language_adapters.registry import (
    LanguageAdapterRegistry,
    default_registry,
)
from codesage.language_adapters.typescript_adapter import TypeScriptAdapter

__all__ = [
    "BaseLanguageAdapter",
    "ImportStatement",
    "InheritanceRelation",
    "CallSite",
    "PythonAdapter",
    "JavaScriptAdapter",
    "TypeScriptAdapter",
    "DartAdapter",
    "JavaAdapter",
    "FallbackAdapter",
    "LanguageAdapterRegistry",
    "default_registry",
]

