# CodeSage — Language Adapter Architecture

**Document Version:** 1.0.0  
**Milestone:** 4.1 — Repository Independence & Language Generalization  
**Component:** `src/codesage/language_adapters/`  
**Date:** 2026-11-15  

---

## 1. Executive Summary & Design Rationale

Prior to Milestone 4.1, CodeSage's extraction and relationship graph pipelines were tightly coupled to the technology stack of the canonical research repository (DocuCharm: Dart frontend and CommonJS JavaScript backend):
1. **Scattered Parsing Logic**: Language detection and AST parsing were hardcoded across `src/codesage/extractors.py` and `src/codesage/graph.py`.
2. **Missing Language Parsers**: TypeScript was treated as an unparsed plain text fallback, while Java and other ubiquitous languages were rejected at the scanner stage.
3. **Graph Grammar Blindness**: The graph builder only recognized Dart `import 'package:...'` and JavaScript CommonJS `require(...)`. Python imports, ES module imports, and Python class inheritance were completely ignored.

To solve this fundamentally and sustainably without introducing ad-hoc language branches, CodeSage Milestone 4.1 introduces the **Language Adapter Architecture**. This architecture establishes:
- A standardized **Abstract Base Adapter** (`BaseLanguageAdapter`) defining strict contracts for code-unit extraction, import analysis, inheritance detection, and call-site mapping.
- An extensible **Language Adapter Registry** (`LanguageAdapterRegistry`) supporting multi-extension registration, lazy lookup, and deterministic fallback.
- Individual production-grade AST adapters for **Python**, **JavaScript**, **TypeScript/TSX**, **Java**, and **Dart**.
- A guaranteed **Deterministic Fallback Adapter** (`FallbackLineAdapter`) ensuring that any source file in an allowlisted language without an AST parser is indexed via deterministic line chunks.

---

## 2. Architecture & Data Flow

```mermaid
flowchart TD
    subgraph Ingestion ["Ingestion & Scanning"]
        A[Source File] --> B[RepositoryScanner]
        B -->|Allowlisted Extension| C[CodeUnitExtractor]
    end

    subgraph Registry ["Language Adapter Registry"]
        C --> D[LanguageAdapterRegistry]
        D -->|Extension Match| E{Adapter Lookup}
        E -->|Python .py/.pyw| F[PythonAdapter]
        E -->|JS .js/.jsx/.mjs/.cjs| G[JavaScriptAdapter]
        E -->|TS .ts/.tsx| H[TypeScriptAdapter]
        E -->|Java .java| I[JavaAdapter]
        E -->|Dart .dart| J[DartAdapter]
        E -->|Unknown / Unsupported| K[FallbackLineAdapter]
    end

    subgraph Extraction ["Code Unit & Relation Output"]
        F & G & H & I & J & K -->|Standardized Extraction| L[List of CodeUnit]
        F & G & H & I & J -->|Relational Primitives| M[Imports, Inheritance, Calls]
    end

    subgraph Graph ["Graph Construction"]
        M --> N[RepositoryGraphBuilder]
        L --> N
        N --> O[(Relationship Graph Nodes & Edges)]
    end

    subgraph Retrieval ["Multi-Regime Retrieval"]
        L --> P[Lexical Index: TF-IDF]
        L --> Q[Dense Semantic: all-MiniLM-L6-v2]
        L --> R[Code Semantic: st-codesearch]
        O --> S[Graph Reranker]
        P & Q & R & S --> T[Hybrid RRF Retriever k=60]
    end
```

---

## 3. Core Interface Contracts

All adapters reside in `src/codesage/language_adapters/` and derive from `BaseLanguageAdapter`.

### 3.1 Relational Primitives (`src/codesage/language_adapters/base.py`)

Adapters expose structured relational data via immutable Pydantic dataclasses:

```python
@dataclass(frozen=True)
class ImportStatement:
    """Represents an import statement extracted from source code."""
    source_file: str
    target_module: str
    imported_symbols: List[str] = field(default_factory=list)
    is_relative: bool = False
    raw_statement: str = ""

@dataclass(frozen=True)
class InheritanceRelation:
    """Represents an inheritance or interface implementation relationship."""
    subclass_name: str
    superclass_name: str
    relation_type: str = "extends"  # "extends" or "implements"
    source_file: str = ""

@dataclass(frozen=True)
class CallSite:
    """Represents a call site inside a source file or code unit."""
    caller_symbol: Optional[str]
    callee_name: str
    line_number: int
    source_file: str = ""
```

### 3.2 The Abstract Base Adapter (`BaseLanguageAdapter`)

```python
class BaseLanguageAdapter(ABC):
    """Abstract base class for all language adapters."""

    def __init__(self, language: str, supported_extensions: Sequence[str]) -> None:
        self.language = language
        self.supported_extensions = set(supported_extensions)

    @abstractmethod
    def extract_code_units(self, file_path: str, content: str) -> List[CodeUnit]:
        """Extract structural code units (functions, classes, methods)."""
        pass

    def extract_imports(self, file_path: str, content: str) -> List[ImportStatement]:
        """Extract import statements for dependency graph construction."""
        return []

    def extract_inheritance(self, file_path: str, content: str) -> List[InheritanceRelation]:
        """Extract class inheritance and interface implementation relations."""
        return []

    def extract_call_sites(self, file_path: str, content: str) -> List[CallSite]:
        """Extract method/function call sites for call-graph construction."""
        return []

    def supports_ast(self) -> bool:
        """Return True if this adapter performs AST-level symbol extraction."""
        return True
```

---

## 4. Adapter Implementations

### 4.1 Python Adapter (`PythonAdapter`)
- **Engine**: Python's native standard-library `ast` module.
- **Symbol Extraction**:
  - `ast.ClassDef`: Extracted as `unit_type="class"`. Docstrings extracted via `ast.get_docstring()`. Decorators normalized via `ast.unparse()`. Base classes captured.
  - `ast.FunctionDef`, `ast.AsyncFunctionDef`: Extracted as `unit_type="function"` (or `"method"` when nested within a class). Full typed signature reconstructed.
- **Graph Primitives**:
  - `extract_imports`: Parses `ast.Import` (`import os, sys`) and `ast.ImportFrom` (`from collections import defaultdict`). Handles relative level (`.` and `..`).
  - `extract_inheritance`: Inspects `node.bases` to emit `InheritanceRelation` with `relation_type="extends"`.
  - `extract_call_sites`: Walks `ast.Call` nodes to capture callee expressions (`func()` or `obj.method()`).

### 4.2 JavaScript Adapter (`JavaScriptAdapter`)
- **Engine**: Tree-sitter with `tree_sitter_javascript.language()`.
- **Symbol Extraction**:
  - Function declarations: `function foo(...) { ... }`
  - Function expressions / Arrow functions: `const foo = (...) => { ... }`
  - Class declarations & expressions: `class Foo { ... }`
  - Methods: `method_definition` inside class bodies, including constructors.
- **Graph Primitives**:
  - `extract_imports`: Dual extraction supporting:
    - CommonJS: `require('...')` expressions.
    - ES Modules: `import ... from '...'` declarations (default, named, and namespace imports).
  - `extract_inheritance`: Parses `class_heritage` clauses (`extends BaseClass`).
  - `extract_call_sites`: Walks `call_expression` nodes.

### 4.3 TypeScript / TSX Adapter (`TypeScriptAdapter`)
- **Engine**: Tree-sitter with dual grammars:
  - `tree_sitter_typescript.language_typescript()` for `.ts` files.
  - `tree_sitter_typescript.language_tsx()` for `.tsx` files.
- **Export Unwrapping**: Top-level `export_statement` nodes in Tree-sitter encapsulate declarations (e.g., `export function`, `export class`). The adapter unwraps `node.child_by_field_name('declaration')` transparently.
- **Structural Code Units**:
  - Classes and Methods: Standard TS classes with type annotations.
  - Interfaces: `interface_declaration` extracted with `unit_type="interface"`.
  - Type Aliases: `type_alias_declaration` extracted with `unit_type="type_alias"`.
  - Enums: `enum_declaration` extracted with `unit_type="enum"`.
- **Graph Primitives**:
  - `extract_imports`: ESM import declarations.
  - `extract_inheritance`: Inspects `class_heritage`, identifying `extends_clause` (`EXTENDS`) and `implements_clause` (`IMPLEMENTS`).
  - `extract_call_sites`: Walks TS call expressions.

### 4.4 Java Adapter (`JavaAdapter`)
- **Engine**: Tree-sitter with `tree_sitter_java.language()`.
- **Structural Code Units**:
  - Classes: `class_declaration` (`unit_type="class"`).
  - Interfaces: `interface_declaration` (`unit_type="interface"`).
  - Enums: `enum_declaration` (`unit_type="enum"`).
  - Records: `record_declaration` (`unit_type="record"`).
  - Methods: `method_declaration` (`unit_type="method"`).
  - Constructors: `constructor_declaration` (`unit_type="constructor"`).
- **Graph Primitives**:
  - `extract_imports`: Parses `package_declaration` (namespace definition) and `import_declaration` (single and wildcard imports).
  - `extract_inheritance`: Inspects `superclass` field (`extends`) and `super_interfaces` field (`implements`).
  - `extract_call_sites`: Walks `method_invocation` nodes.

### 4.5 Dart Adapter (`DartAdapter`)
- **Engine**: Tree-sitter with `tree_sitter_dart.language()`.
- **Symbol Extraction**:
  - Classes: `class_definition` (`unit_type="class"`).
  - Methods: `method_signature` + `function_body` pairs inside `class_body`.
  - Constructors: Generative, factory, and named constructors.
  - Top-level Functions: `function_signature` + `function_body`.
- **Graph Primitives**:
  - `extract_imports`: Directives matching `import '...';`.
  - `extract_inheritance`: Matches `extends`, `with`, `implements` clauses.
  - `extract_call_sites`: Walks invocation expressions.

### 4.6 Fallback Line Chunker (`FallbackLineAdapter`)
- **Purpose**: Universal safety net. Any file with an allowlisted extension that does not match a specialized AST parser (e.g. `.go`, `.rs`, `.c`, `.cpp`, `.cs`, `.rb`, `.php`, `.swift`) is processed through deterministic line chunking.
- **Behavior**:
  - Generates overlapping sliding windows (default: 40 lines window, 10 lines overlap).
  - Assigns unique deterministic IDs (`<file_path>:chunk:<line_start>_<line_end>`).
  - Content hash, token count, and byte ranges are accurately populated.
  - Returns empty lists for graph primitives (`extract_imports`, `extract_inheritance`, `extract_call_sites`).

---

## 5. Registry & Resolution Strategy

The `LanguageAdapterRegistry` (`src/codesage/language_adapters/registry.py`) manages adapter lifecycles and routing:

```mermaid
flowchart LR
    File[File Path / Extension] --> Norm[Normalize Extension]
    Norm --> Map{In Registry?}
    Map -->|Yes| Adapter[Return Specific AST Adapter]
    Map -->|No| Fallback[Return FallbackLineAdapter]
```

Key features:
1. **Singleton Factory**: `LanguageAdapterRegistry.get_default()` lazily instantiates all default adapters once.
2. **Multi-Extension Binding**: One adapter can bind to multiple extensions (e.g., Python binds to `.py`, `.pyw`; JavaScript binds to `.js`, `.jsx`, `.mjs`, `.cjs`).
3. **Graceful Fallback**: If a requested language has no registered adapter, or if Tree-sitter fails to initialize for a given grammar, `get_adapter_for_file` returns `FallbackLineAdapter` instead of failing.
4. **Zero Overhead**: Adapters are stateless workers. Multiple files can be parsed concurrently across worker threads without race conditions.

---

## 6. Integration with Core Subsystems

### 6.1 `CodeUnitExtractor` (`src/codesage/extractors.py`)
`CodeUnitExtractor` was refactored to delegate directly to `LanguageAdapterRegistry`:

```python
class CodeUnitExtractor:
    def __init__(self, registry: Optional[LanguageAdapterRegistry] = None, ...):
        self.registry = registry or LanguageAdapterRegistry.get_default()

    def extract_from_file(self, file_path: str, content: str) -> List[CodeUnit]:
        adapter = self.registry.get_adapter_for_file(file_path)
        return adapter.extract_code_units(file_path, content)
```
*Backward Compatibility*: All existing method signatures and parameter defaults (`chunk_size`, `chunk_overlap`) were preserved, maintaining 100% test compatibility.

### 6.2 `RepositoryGraphBuilder` (`src/codesage/graph.py`)
`RepositoryGraphBuilder` now invokes language adapters rather than relying on language-specific regexes:
- **`_extract_imports`**: Calls `adapter.extract_imports(path, content)`. Emits `IMPORTS_FILE` edges (resolving relative paths and package structures) and `IMPORTS_SYMBOL` edges.
- **`_extract_class_memberships_and_inheritance`**: Calls `adapter.extract_inheritance(path, content)`. Emits `EXTENDS` and `IMPLEMENTS` edges uniformly across Python, Dart, JavaScript, TypeScript, and Java.
- **`_extract_calls`**: Calls `adapter.extract_call_sites(path, content)`. Maps calls against the workspace symbol table to emit typed `CALLS` edges.

---

## 7. Verification & Safety Guarantees

1. **Syntactic Resilience**: Syntax errors or incomplete files do not raise uncaught exceptions; adapters log a debug message and gracefully return valid units extracted up to the syntax boundary.
2. **Encoding Safety**: All file reads enforce UTF-8 with strict error replacement (`surrogateescape` / `replace`), preventing ingestion aborts on binary or corrupted files.
3. **Workspace Isolation**: Adapters operate strictly on in-memory strings and paths passed to them; no shared mutable state exists across workspace boundaries.

