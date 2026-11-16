"""TypeScript and TSX language adapter using Tree-sitter."""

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

_TS_IMPORT_PATTERN = re.compile(
    r"""import\s+(?:type\s+)?(?:(?:\*\s+as\s+([a-zA-Z0-9_$]+)|([a-zA-Z0-9_$]+)|(?:\{([^}]+)\}))(?:\s*,\s*(?:\{([^}]+)\}|([a-zA-Z0-9_$]+)))?\s+from\s+)?['"]([^'"]+)['"]"""
)
_TS_CLASS_EXTENDS_PATTERN = re.compile(
    r"""class\s+([a-zA-Z0-9_$]+)(?:<[^>]+>)?\s+extends\s+([a-zA-Z0-9_$]+)"""
)
_TS_CLASS_IMPLEMENTS_PATTERN = re.compile(
    r"""class\s+([a-zA-Z0-9_$]+)(?:<[^>]+>)?(?:\s+extends\s+[a-zA-Z0-9_$]+(?:<[^>]+>)?)?\s+implements\s+([^\{]+)"""
)
_TS_INTERFACE_EXTENDS_PATTERN = re.compile(
    r"""interface\s+([a-zA-Z0-9_$]+)(?:<[^>]+>)?\s+extends\s+([^\{]+)"""
)
_CALL_IDENT_PATTERN = re.compile(r"""\b([a-zA-Z0-9_$]+)\s*\(""")


class TypeScriptAdapter(BaseLanguageAdapter):
    """Language adapter for TypeScript (.ts) and TSX (.tsx) using Tree-sitter."""

    def __init__(self, chunk_size: int = 50):
        self._fallback = FallbackAdapter(chunk_size=chunk_size, language_name="typescript")
        self._ts_parser = None
        self._tsx_parser = None
        self._init_parsers()

    def _init_parsers(self) -> None:
        try:
            import tree_sitter
            import tree_sitter_typescript

            ts_lang = tree_sitter.Language(tree_sitter_typescript.language_typescript())
            tsx_lang = tree_sitter.Language(tree_sitter_typescript.language_tsx())
            self._ts_parser = tree_sitter.Parser(ts_lang)
            self._tsx_parser = tree_sitter.Parser(tsx_lang)
        except Exception:
            self._ts_parser = None
            self._tsx_parser = None

    @property
    def language_id(self) -> str:
        return "typescript"

    @property
    def supported_extensions(self) -> Set[str]:
        return {".ts", ".tsx"}

    def is_available(self) -> bool:
        return self._ts_parser is not None and self._tsx_parser is not None

    def _get_parser(self, rel_path: str):
        if rel_path.endswith(".tsx"):
            return self._tsx_parser
        return self._ts_parser

    def extract_code_units(
        self,
        rel_path: str,
        source_text: str,
        max_unit_lines: int = 250,
    ) -> Tuple[List[CodeUnit], str, List[str]]:
        if not self.is_available():
            return self._fallback.extract_code_units(rel_path, source_text, max_unit_lines)

        parser = self._get_parser(rel_path)
        source_bytes = source_text.encode("utf-8")
        try:
            tree = parser.parse(source_bytes)
        except Exception as e:
            fallback_units, _, _ = self._fallback.extract_code_units(rel_path, source_text, max_unit_lines)
            return fallback_units, "fallback", [f"Tree-sitter TypeScript parse error: {e}"]

        lines = source_text.splitlines(keepends=True)
        raw_units: List[CodeUnit] = []
        warnings: List[str] = []
        total_lines = len(lines)

        def get_slice(start_l: int, end_l: int) -> str:
            return "".join(lines[start_l - 1 : end_l])

        def visit(node: Any, parent_class: Optional[str] = None):
            node_type = node.type

            # Handle export statement wrapping
            if node_type == "export_statement":
                decl = node.child_by_field_name("declaration")
                if decl:
                    visit(decl, parent_class=parent_class)
                    return
                # If no declaration field, check children directly
                for child in node.children:
                    if child.type in (
                        "function_declaration",
                        "class_declaration",
                        "abstract_class_declaration",
                        "interface_declaration",
                        "type_alias_declaration",
                        "enum_declaration",
                        "lexical_declaration",
                        "variable_declaration",
                    ):
                        visit(child, parent_class=parent_class)
                        return
                return

            # Class or abstract class
            if node_type in ("class_declaration", "abstract_class_declaration", "class"):
                name_node = node.child_by_field_name("name")
                name_str = name_node.text.decode("utf-8", errors="replace") if name_node else None
                s_line, e_line = self._get_node_lines(node, total_lines)
                text = get_slice(s_line, e_line)
                raw_units.append(
                    CodeUnit(
                        unit_id=make_unit_id(rel_path, "class", name_str, s_line, e_line),
                        repository_relative_path=rel_path,
                        language="typescript",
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

            # Method or constructor definition
            if node_type in ("method_definition", "constructor_definition"):
                name_node = node.child_by_field_name("name")
                name_str = name_node.text.decode("utf-8", errors="replace") if name_node else None
                s_line, e_line = self._get_node_lines(node, total_lines)
                text = get_slice(s_line, e_line)
                raw_units.append(
                    CodeUnit(
                        unit_id=make_unit_id(rel_path, "method", name_str, s_line, e_line),
                        repository_relative_path=rel_path,
                        language="typescript",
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

            # Interface declaration
            if node_type == "interface_declaration":
                name_node = node.child_by_field_name("name")
                name_str = name_node.text.decode("utf-8", errors="replace") if name_node else None
                s_line, e_line = self._get_node_lines(node, total_lines)
                text = get_slice(s_line, e_line)
                raw_units.append(
                    CodeUnit(
                        unit_id=make_unit_id(rel_path, "interface", name_str, s_line, e_line),
                        repository_relative_path=rel_path,
                        language="typescript",
                        unit_type="interface",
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

            # Type alias
            if node_type == "type_alias_declaration":
                name_node = node.child_by_field_name("name")
                name_str = name_node.text.decode("utf-8", errors="replace") if name_node else None
                s_line, e_line = self._get_node_lines(node, total_lines)
                text = get_slice(s_line, e_line)
                raw_units.append(
                    CodeUnit(
                        unit_id=make_unit_id(rel_path, "type", name_str, s_line, e_line),
                        repository_relative_path=rel_path,
                        language="typescript",
                        unit_type="type",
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

            # Enum declaration
            if node_type == "enum_declaration":
                name_node = node.child_by_field_name("name")
                name_str = name_node.text.decode("utf-8", errors="replace") if name_node else None
                s_line, e_line = self._get_node_lines(node, total_lines)
                text = get_slice(s_line, e_line)
                raw_units.append(
                    CodeUnit(
                        unit_id=make_unit_id(rel_path, "enum", name_str, s_line, e_line),
                        repository_relative_path=rel_path,
                        language="typescript",
                        unit_type="enum",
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

            # Function declaration
            if node_type == "function_declaration":
                name_node = node.child_by_field_name("name")
                name_str = name_node.text.decode("utf-8", errors="replace") if name_node else None
                s_line, e_line = self._get_node_lines(node, total_lines)
                text = get_slice(s_line, e_line)
                raw_units.append(
                    CodeUnit(
                        unit_id=make_unit_id(rel_path, "function", name_str, s_line, e_line),
                        repository_relative_path=rel_path,
                        language="typescript",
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

            # Lexical / Variable declaration: const foo = () => {}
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
                                    language="typescript",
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

            for child in node.children:
                visit(child, parent_class=parent_class)

        visit(tree.root_node)

        if not raw_units and len(lines) > 5:
            fallback_units, _, _ = self._fallback.extract_code_units(rel_path, source_text, max_unit_lines)
            return fallback_units, "fallback", ["Tree-sitter parsed TS file with no top-level symbols"]

        final_units: List[CodeUnit] = []
        for u in raw_units:
            final_units.extend(split_large_unit_if_needed(u, lines, max_unit_lines))

        return final_units, "success", warnings

    def extract_imports(
        self,
        rel_path: str,
        source_text: str,
    ) -> List[ImportStatement]:
        """Extract TypeScript ES module imports."""
        imports: List[ImportStatement] = []

        for m in _TS_IMPORT_PATTERN.finditer(source_text):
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

        return imports

    def extract_inheritance(
        self,
        units: List[CodeUnit],
        source_text: str,
    ) -> List[InheritanceRelation]:
        """Extract TypeScript class inheritance and interface implementation."""
        relations: List[InheritanceRelation] = []
        unit_by_symbol = {u.symbol_name: u.unit_id for u in units if u.symbol_name}

        # 1. class Sub extends Base
        for m in _TS_CLASS_EXTENDS_PATTERN.finditer(source_text):
            sub_class, base_class = m.group(1), m.group(2)
            if sub_class in unit_by_symbol:
                relations.append(
                    InheritanceRelation(
                        sub_class=sub_class,
                        base_classes=[base_class],
                        source_unit_id=unit_by_symbol[sub_class],
                    )
                )

        # 2. class Sub implements I1, I2
        for m in _TS_CLASS_IMPLEMENTS_PATTERN.finditer(source_text):
            sub_class, raw_impls = m.group(1), m.group(2)
            impl_bases = [b.strip().split("<")[0].strip() for b in raw_impls.split(",") if b.strip()]
            if sub_class in unit_by_symbol and impl_bases:
                relations.append(
                    InheritanceRelation(
                        sub_class=sub_class,
                        base_classes=impl_bases,
                        source_unit_id=unit_by_symbol[sub_class],
                        is_interface_implementation=True,
                    )
                )

        # 3. interface Sub extends Base1, Base2
        for m in _TS_INTERFACE_EXTENDS_PATTERN.finditer(source_text):
            sub_iface, raw_bases = m.group(1), m.group(2)
            iface_bases = [b.strip().split("<")[0].strip() for b in raw_bases.split(",") if b.strip()]
            if sub_iface in unit_by_symbol and iface_bases:
                relations.append(
                    InheritanceRelation(
                        sub_class=sub_iface,
                        base_classes=iface_bases,
                        source_unit_id=unit_by_symbol[sub_iface],
                    )
                )

        return relations

    def extract_call_sites(
        self,
        units: List[CodeUnit],
        source_text: str,
    ) -> List[CallSite]:
        """Extract call sites from TypeScript units."""
        call_sites: List[CallSite] = []
        for u in units:
            matches = _CALL_IDENT_PATTERN.findall(u.source_text)
            for callee in set(matches):
                if callee not in ("if", "for", "while", "switch", "catch", "return", "require", "super", "type"):
                    call_sites.append(
                        CallSite(
                            caller_unit_id=u.unit_id,
                            callee_name=callee,
                        )
                    )
        return call_sites

