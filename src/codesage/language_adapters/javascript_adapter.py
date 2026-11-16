"""JavaScript language adapter using Tree-sitter."""

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from codesage.extractors import (
    CodeUnit,
    compute_sha256,
    make_unit_id,
    split_large_unit_if_needed,
)
from codesage.language_adapters.base import (
    BaseLanguageAdapter,
    CallSite,
    ImportStatement,
    InheritanceRelation,
)
from codesage.language_adapters.fallback_adapter import FallbackAdapter

# Patterns for CommonJS and ES Module import extraction
_JS_REQUIRE_PATTERN = re.compile(
    r"""(?:const|let|var)\s+(?:\{([^}]+)\}|([a-zA-Z0-9_$]+))\s*=\s*require\(\s*['"]([^'"]+)['"]\s*\)"""
)
_ESM_IMPORT_PATTERN = re.compile(
    r"""import\s+(?:(?:\*\s+as\s+([a-zA-Z0-9_$]+)|([a-zA-Z0-9_$]+)|(?:\{([^}]+)\}))(?:\s*,\s*(?:\{([^}]+)\}|([a-zA-Z0-9_$]+)))?\s+from\s+)?['"]([^'"]+)['"]"""
)
_ESM_REEXPORT_PATTERN = re.compile(
    r"""export\s+(?:(?:\*\s+as\s+[a-zA-Z0-9_$]+|\*|(?:\{([^}]+)\}))\s+from\s+)?['"]([^'"]+)['"]"""
)
_JS_CLASS_EXTENDS_PATTERN = re.compile(
    r"""class\s+([a-zA-Z0-9_$]+)\s+extends\s+([a-zA-Z0-9_$]+)"""
)
_CALL_IDENT_PATTERN = re.compile(r"""\b([a-zA-Z0-9_$]+)\s*\(""")


class JavaScriptAdapter(BaseLanguageAdapter):
    """Language adapter for JavaScript (.js, .jsx, .mjs, .cjs) using Tree-sitter."""

    def __init__(self, chunk_size: int = 50):
        self._fallback = FallbackAdapter(chunk_size=chunk_size, language_name="javascript")
        self._parser = None
        self._language = None
        self._init_parser()

    def _init_parser(self) -> None:
        try:
            import tree_sitter
            import tree_sitter_javascript
            self._language = tree_sitter.Language(tree_sitter_javascript.language())
            self._parser = tree_sitter.Parser(self._language)
        except Exception:
            self._parser = None

    @property
    def language_id(self) -> str:
        return "javascript"

    @property
    def supported_extensions(self) -> Set[str]:
        return {".js", ".jsx", ".mjs", ".cjs"}

    def is_available(self) -> bool:
        return self._parser is not None

    def extract_code_units(
        self,
        rel_path: str,
        source_text: str,
        max_unit_lines: int = 250,
    ) -> Tuple[List[CodeUnit], str, List[str]]:
        if not self.is_available():
            return self._fallback.extract_code_units(rel_path, source_text, max_unit_lines)

        source_bytes = source_text.encode("utf-8")
        try:
            tree = self._parser.parse(source_bytes)
        except Exception as e:
            fallback_units, _, _ = self._fallback.extract_code_units(rel_path, source_text, max_unit_lines)
            return fallback_units, "fallback", [f"Tree-sitter parse exception: {e}"]

        lines = source_text.splitlines(keepends=True)
        raw_units: List[CodeUnit] = []
        warnings: List[str] = []
        total_lines = len(lines)

        def get_slice(start_l: int, end_l: int) -> str:
            return "".join(lines[start_l - 1 : end_l])

        def visit(node: Any, parent_class: Optional[str] = None):
            node_type = node.type

            if node_type in ("class_declaration", "class"):
                name_node = node.child_by_field_name("name")
                name_str = name_node.text.decode("utf-8", errors="replace") if name_node else None
                s_line, e_line = self._get_node_lines(node, total_lines)
                text = get_slice(s_line, e_line)
                raw_units.append(
                    CodeUnit(
                        unit_id=make_unit_id(rel_path, "class", name_str, s_line, e_line),
                        repository_relative_path=rel_path,
                        language="javascript",
                        unit_type="class",
                        symbol_name=name_str,
                        parent_symbol=parent_class,
                        start_line=s_line,
                        end_line=e_line,
                        source_text=text,
                        content_sha256=compute_sha256(text),
                        extraction_method="tree_sitter",
                        parser_status="success",
                    )
                )

                body_node = node.child_by_field_name("body")
                if body_node:
                    for child in body_node.children:
                        visit(child, parent_class=name_str)
                return

            if node_type == "method_definition":
                name_node = node.child_by_field_name("name")
                name_str = name_node.text.decode("utf-8", errors="replace") if name_node else None
                s_line, e_line = self._get_node_lines(node, total_lines)
                text = get_slice(s_line, e_line)
                raw_units.append(
                    CodeUnit(
                        unit_id=make_unit_id(rel_path, "method", name_str, s_line, e_line),
                        repository_relative_path=rel_path,
                        language="javascript",
                        unit_type="method",
                        symbol_name=name_str,
                        parent_symbol=parent_class,
                        start_line=s_line,
                        end_line=e_line,
                        source_text=text,
                        content_sha256=compute_sha256(text),
                        extraction_method="tree_sitter",
                        parser_status="success",
                    )
                )
                return

            if node_type == "function_declaration":
                name_node = node.child_by_field_name("name")
                name_str = name_node.text.decode("utf-8", errors="replace") if name_node else None
                s_line, e_line = self._get_node_lines(node, total_lines)
                text = get_slice(s_line, e_line)
                raw_units.append(
                    CodeUnit(
                        unit_id=make_unit_id(rel_path, "function", name_str, s_line, e_line),
                        repository_relative_path=rel_path,
                        language="javascript",
                        unit_type="function",
                        symbol_name=name_str,
                        parent_symbol=parent_class,
                        start_line=s_line,
                        end_line=e_line,
                        source_text=text,
                        content_sha256=compute_sha256(text),
                        extraction_method="tree_sitter",
                        parser_status="success",
                    )
                )
                return

            if node_type in ("lexical_declaration", "variable_declaration"):
                for child in node.children:
                    if child.type == "variable_declarator":
                        name_n = child.child_by_field_name("name")
                        val_n = child.child_by_field_name("value")
                        if name_n and val_n and val_n.type in ("arrow_function", "function", "function_expression"):
                            name_str = name_n.text.decode("utf-8", errors="replace")
                            s_line, e_line = self._get_node_lines(node, total_lines)
                            text = get_slice(s_line, e_line)
                            raw_units.append(
                                CodeUnit(
                                    unit_id=make_unit_id(rel_path, "function", name_str, s_line, e_line),
                                    repository_relative_path=rel_path,
                                    language="javascript",
                                    unit_type="function",
                                    symbol_name=name_str,
                                    parent_symbol=parent_class,
                                    start_line=s_line,
                                    end_line=e_line,
                                    source_text=text,
                                    content_sha256=compute_sha256(text),
                                    extraction_method="tree_sitter",
                                    parser_status="success",
                                )
                            )
                            return

            # Traverse child nodes
            for child in node.children:
                visit(child, parent_class=parent_class)

        visit(tree.root_node)

        if not raw_units and len(lines) > 5:
            fallback_units, _, _ = self._fallback.extract_code_units(rel_path, source_text, max_unit_lines)
            return fallback_units, "fallback", ["Tree-sitter parsed JS file with no top-level symbols"]

        final_units: List[CodeUnit] = []
        for u in raw_units:
            final_units.extend(split_large_unit_if_needed(u, lines, max_unit_lines))

        return final_units, "success", warnings

    def extract_imports(
        self,
        rel_path: str,
        source_text: str,
    ) -> List[ImportStatement]:
        """Extract CommonJS require() and ES module imports."""
        imports: List[ImportStatement] = []

        # 1. CommonJS require
        for m in _JS_REQUIRE_PATTERN.finditer(source_text):
            named_symbols_raw, default_symbol, import_target = m.groups()
            imported_symbols: List[Tuple[str, Optional[str]]] = []
            if named_symbols_raw:
                for s in named_symbols_raw.split(","):
                    s = s.strip()
                    if s:
                        parts = s.split(" as ")
                        sym = parts[0].strip()
                        alias = parts[1].strip() if len(parts) > 1 else None
                        imported_symbols.append((sym, alias))
            elif default_symbol:
                imported_symbols.append((default_symbol.strip(), None))

            is_rel = import_target.startswith(".")
            imports.append(
                ImportStatement(
                    raw_statement=m.group(0),
                    source_path=rel_path,
                    import_target=import_target,
                    imported_symbols=imported_symbols,
                    is_relative=is_rel,
                    is_external=not is_rel,
                )
            )

        # 2. ES Module imports
        for m in _ESM_IMPORT_PATTERN.finditer(source_text):
            ns_import, default_import, named_imports_1, named_imports_2, second_default, import_target = m.groups()
            imported_symbols = []
            if default_import:
                imported_symbols.append((default_import.strip(), None))
            if second_default:
                imported_symbols.append((second_default.strip(), None))
            if ns_import:
                imported_symbols.append(("*", ns_import.strip()))

            for raw_names in [named_imports_1, named_imports_2]:
                if raw_names:
                    for s in raw_names.split(","):
                        s = s.strip()
                        if s:
                            parts = s.split(" as ")
                            sym = parts[0].strip()
                            alias = parts[1].strip() if len(parts) > 1 else None
                            imported_symbols.append((sym, alias))

            is_rel = import_target.startswith(".")
            imports.append(
                ImportStatement(
                    raw_statement=m.group(0),
                    source_path=rel_path,
                    import_target=import_target,
                    imported_symbols=imported_symbols,
                    is_relative=is_rel,
                    is_external=not is_rel,
                )
            )

        # 3. ES Module re-exports: export { x } from './y'
        for m in _ESM_REEXPORT_PATTERN.finditer(source_text):
            named_reexports, import_target = m.groups()
            imported_symbols = []
            if named_reexports:
                for s in named_reexports.split(","):
                    s = s.strip()
                    if s:
                        parts = s.split(" as ")
                        sym = parts[0].strip()
                        alias = parts[1].strip() if len(parts) > 1 else None
                        imported_symbols.append((sym, alias))

            is_rel = import_target.startswith(".")
            imports.append(
                ImportStatement(
                    raw_statement=m.group(0),
                    source_path=rel_path,
                    import_target=import_target,
                    imported_symbols=imported_symbols,
                    is_relative=is_rel,
                    is_external=not is_rel,
                )
            )

        return imports

    def extract_inheritance(
        self,
        units: List[CodeUnit],
        source_text: str,
    ) -> List[InheritanceRelation]:
        """Extract JavaScript class inheritance."""
        relations: List[InheritanceRelation] = []
        class_units = {u.symbol_name: u.unit_id for u in units if u.unit_type == "class" and u.symbol_name}

        for m in _JS_CLASS_EXTENDS_PATTERN.finditer(source_text):
            sub_class, base_class = m.group(1), m.group(2)
            if sub_class in class_units:
                relations.append(
                    InheritanceRelation(
                        sub_class=sub_class,
                        base_classes=[base_class],
                        source_unit_id=class_units[sub_class],
                    )
                )

        return relations

    def extract_call_sites(
        self,
        units: List[CodeUnit],
        source_text: str,
    ) -> List[CallSite]:
        """Extract call sites in JavaScript units."""
        call_sites: List[CallSite] = []
        for u in units:
            matches = _CALL_IDENT_PATTERN.findall(u.source_text)
            for callee in set(matches):
                if callee not in ("if", "for", "while", "switch", "catch", "return", "require", "super"):
                    call_sites.append(
                        CallSite(
                            caller_unit_id=u.unit_id,
                            callee_name=callee,
                        )
                    )
        return call_sites

