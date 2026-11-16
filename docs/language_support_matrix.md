# CodeSage — Language Support & Compatibility Matrix

**Document Version:** 1.0.0  
**Milestone:** 4.1 — Repository Independence & Language Generalization  
**Last Updated:** 2026-11-15  
**Component:** `src/codesage/language_adapters/`  

---

## 1. Overview

CodeSage implements a pluggable **Language Adapter Architecture** (`src/codesage/language_adapters/`) designed to provide high-fidelity Abstract Syntax Tree (AST) symbol extraction, import graph resolution, and call-site mapping across multi-language codebases.

Every language adapter implements the standard `BaseLanguageAdapter` contract, translating language-specific AST queries into unified `CodeUnit` objects and graph relation primitives (`ImportStatement`, `InheritanceRelation`, `CallSite`). When a language does not have an AST parser binding, CodeSage automatically degrades gracefully to deterministic line chunking via `FallbackLineAdapter`, guaranteeing that no source code is left unindexed.

---

## 2. Comprehensive Language Support Matrix

| Language | Recognized File Extensions | Parser Engine | Structural Units Extracted | Graph Import Resolution | Inheritance & Hierarchy | Call-Site Extraction | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **Python** | `.py`, `.pyw` | Python Built-in `ast` Engine | Functions, Methods, Classes, Decorator metadata, Docstrings | Full (`import x`, `from x import y`, relative & intra-package) | Full (`class Sub(Base):`, multiple inheritance) | Full (AST call visitor mapped to imported/local symbols) | **Production Verified** (`DocuCharm`, `bottlepy/bottle`) |
| **JavaScript** | `.js`, `.jsx`, `.mjs`, `.cjs` | Tree-sitter (`tree_sitter_javascript`) | Functions, Arrow Functions, Classes, Methods, Constructors | Full (CommonJS `require(...)` & ESM `import ... from ...`) | Full (`class Sub extends Base`) | Full (Identifier call expressions matched across modules) | **Production Verified** (`DocuCharm`, `redux-thunk`) |
| **TypeScript / TSX** | `.ts`, `.tsx` | Tree-sitter (`tree_sitter_typescript`) | Functions, Arrow Functions, Classes, Methods, Interfaces, Type Aliases, Enums | Full (ESM `import ... from ...`, named & default imports) | Full (`class Sub extends Base implements IFace`, `interface X extends Y`) | Full (Call expressions matched across local & imported symbols) | **Production Verified** (`reduxjs/redux-thunk`) |
| **Java** | `.java` | Tree-sitter (`tree_sitter_java`) | Classes, Interfaces, Enums, Records, Methods, Constructors | Full (`package x.y.z;`, `import a.b.C;`, wildcards) | Full (`class A extends B implements C, D`, interface inheritance) | Full (Method invocation expressions matched to scope) | **Production Verified** (`square/javapoet`) |
| **Dart** | `.dart` | Tree-sitter (`tree_sitter_dart`) | Classes, Methods, Constructors, Top-Level Functions | Full (`import 'package:...';`, relative imports) | Full (`class Sub extends Base with M implements I`) | Full (Call invocations matched via symbol table) | **Production Verified** (`DocuCharm` baseline) |
| **Fallback (General)** | `.go`, `.rs`, `.c`, `.cpp`, `.cc`, `.cxx`, `.h`, `.hpp`, `.cs`, `.rb`, `.php`, `.swift`, `.kt`, `.kts`, `.scala`, etc. | `FallbackLineAdapter` (Deterministic Line Chunker) | Overlapping line chunks (`unit_type="line_chunk"`, default 40 lines / 10 overlap) | None (Syntax agnostic) | None (Syntax agnostic) | None (Syntax agnostic) | **Production Verified** (Deterministic fallback) |

---

## 3. Structural Extraction Capabilities by Language

### 3.1 Python (`PythonAdapter`)
- **Classes**: Full class definitions, docstrings, decorators, and base classes.
- **Methods**: Instance methods (`self`), class methods (`@classmethod`), static methods (`@staticmethod`), property getters/setters (`@property`).
- **Functions**: Standalone functions, generator functions, async coroutines (`async def`).
- **Signatures**: Normalized parameter lists including type annotations (`def route(path: str, method: str = "GET") -> Response:`).
- **Import Handling**:
  - `import os, sys`
  - `from collections import defaultdict, namedtuple`
  - `from .module import helper` (relative package resolution)
- **Inheritance**: Captured directly from AST `bases` nodes and emitted to relationship graph as `EXTENDS` edges.

### 3.2 JavaScript (`JavaScriptAdapter`)
- **Classes**: ES6+ class declarations, class expressions, constructors, static methods, instance methods.
- **Functions**: Function declarations, function expressions, and ES6 arrow functions assigned to variables (`const fn = (...) => {...}`).
- **Import Handling**:
  - CommonJS: `const { a, b } = require('./lib')`
  - ES Modules: `import defaultExport from 'module'`, `import { x, y as z } from './utils'`
- **Inheritance**: `class Sub extends Base` parsed from `class_heritage` AST nodes and emitted as `EXTENDS` edges.

### 3.3 TypeScript & TSX (`TypeScriptAdapter`)
- **Grammar Support**: Dual Tree-sitter grammars: `tree_sitter_typescript.language_typescript()` for `.ts` and `tree_sitter_typescript.language_tsx()` for `.tsx`.
- **Export Unwrapping**: Top-level `export_statement` nodes are systematically unwrapped to inspect the underlying `declaration` (e.g. `export class`, `export function`, `export interface`).
- **Structural Types**:
  - Interfaces: `interface Middleware<T> { ... }` extracted with `unit_type="interface"`.
  - Type Aliases: `type ThunkAction = ...` extracted with `unit_type="type_alias"`.
  - Enums: `enum HttpStatus { ... }` extracted with `unit_type="enum"`.
- **Inheritance & Implementation**:
  - Extends: `class C extends B` -> `EXTENDS`
  - Implements: `class C implements I1, I2` -> `IMPLEMENTS`
  - Interface inheritance: `interface I2 extends I1` -> `EXTENDS`

### 3.4 Java (`JavaAdapter`)
- **OOP Structures**:
  - Classes: Standard classes, abstract classes, inner classes, static nested classes.
  - Interfaces: Interface declarations, default methods, static methods.
  - Enums: Enum declarations and enum constants.
  - Records: Java 16+ record declarations (`record Point(int x, int y) { ... }`).
- **Members**:
  - Constructors: `constructor_declaration` extracted with `unit_type="constructor"`.
  - Methods: Instance, static, synchronized, generic, and native methods.
- **Package & Import Handling**:
  - Package statement: `package com.squareup.javapoet;` sets the file namespace.
  - Import statements: Single type imports (`import java.util.List;`) and wildcard on-demand imports (`import java.io.*;`).
- **Inheritance**:
  - Superclass: Extracted from `superclass` node (`extends SuperClass`).
  - Interfaces: Extracted from `interfaces` node (`implements InterfaceA, InterfaceB`).

### 3.5 Dart (`DartAdapter`)
- **Classes**: Class declarations, abstract classes, mixins.
- **Methods**: Instance methods, getters, setters, operator overloads.
- **Constructors**: Generative constructors, factory constructors, named constructors (`ClassName.named(...)`).
- **Functions**: Top-level functions.
- **Imports**: Package directives (`import 'package:flutter/material.dart';`) and relative file directives (`import '../models/user.dart';`).

### 3.6 Fallback Line Chunker (`FallbackLineAdapter`)
- Applied automatically when no dedicated parser exists for an allowlisted extension.
- Generates deterministic, overlapping line chunks (default: 40 lines window, 10 lines overlap).
- Computes content hash and line spans accurately to guarantee that lexical and dense neural embeddings index all source tokens without crashing the pipeline.

---

## 4. Relationship Graph Edge Mapping

The table below illustrates how extracted syntax structures across different languages map into the canonical CodeSage Relationship Graph:

| Edge Type | Source Node | Target Node | Dart | JavaScript | TypeScript | Java | Python |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`DEFINES`** | `file` | `code_unit` | Yes | Yes | Yes | Yes | Yes |
| **`CONTAINS_METHOD`** | `class` | `method` | Yes | Yes | Yes | Yes | Yes |
| **`MEMBER_OF`** | `method` | `class` | Yes | Yes | Yes | Yes | Yes |
| **`EXTENDS`** | `class` / `interface` | `class` / `interface` | Yes | Yes | Yes | Yes | Yes |
| **`IMPLEMENTS`** | `class` | `interface` | Yes | N/A | Yes | Yes | N/A |
| **`IMPORTS_FILE`** | `file` | `file` | Yes | Yes | Yes | Yes | Yes |
| **`IMPORTS_SYMBOL`**| `file` | `code_unit` | N/A | Yes | Yes | Yes | Yes |
| **`CALLS`** | `code_unit` | `code_unit` | Yes | Yes | Yes | Yes | Yes |

---

## 5. Empirical Multi-Repository Benchmark Results

Empirical results from indexing and querying active test workspaces across distinct languages and paradigms:

| Workspace ID | Repository | Dominant Language | Source Files | Extracted Units | Graph Nodes | Graph Edges | Retrieval Verification |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `default` | **DocuCharm** | Dart / JavaScript | 24 | 89 | 105 | 378 | All 5 models passed (Reference Benchmark) |
| `gh-bottlepy-bottle` | **bottlepy/bottle** | Python | 220 | 1,051 | 1,082 | 6,467 | All 5 models passed (TF-IDF, dense, code, hybrid, graph) |
| `gh-square-javapoet` | **square/javapoet** | Java | 50 | 948 | 987 | 4,897 | All 5 models passed (Lexical, dense, code, hybrid, graph) |
| `gh-reduxjs-redux-thunk`| **reduxjs/redux-thunk** | TypeScript | 31 | 20 | 26 | 26 | All 5 models passed (AST units: 12 fn, 3 type, 1 iface) |

---

## 6. Language Registry Configuration

The language registry is configured in `src/codesage/language_adapters/registry.py`:

```python
from codesage.language_adapters.registry import LanguageAdapterRegistry

registry = LanguageAdapterRegistry.get_default()

# Inspect supported extensions
extensions = registry.supported_extensions()
# ['.py', '.pyw', '.js', '.jsx', '.mjs', '.cjs', '.ts', '.tsx', '.dart', '.java']

# Retrieve adapter for file
adapter = registry.get_adapter_for_file("TypeSpec.java")
# <JavaAdapter language='java'>
```

