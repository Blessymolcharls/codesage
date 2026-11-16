"""Dart language adapter using Tree-sitter."""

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

_DART_IMPORT_PATTERN = re.compile(
    r"""import\s+['"]([^'"]+)['"](?:\s+as\s+([a-zA-Z0-9_$]+))?(?:\s+show\s+([^;]+))?;"""
)
_DART_CLASS_EXTENDS_PATTERN = re.compile(
    r"""class\s+([a-zA-Z0-9_$]+)(?:<[^>]+>)?\s+extends\s+([a-zA-Z0-9_$]+)"""
)
_CALL_IDENT_PATTERN = re.compile(r"""\b([a-zA-Z0-9_$]+)\s*\(""")


class DartAdapter(BaseLanguageAdapter):
    """Language adapter for Dart (.dart) using Tree-sitter."""

    def __init__(self, chunk_size: int = 50):
        self._fallback = FallbackAdapter(chunk_size=chunk_size, language_name="dart")
        self._parser = None
        self._language = None
        self._init_parser()

    def _init_parser(self) -> None:
        try:
            import tree_sitter
            import tree_sitter_dart

            self._language = tree_sitter.Language(tree_sitter_dart.language())
            self._parser = tree_sitter.Parser(self._language)
        except Exception:
            self._parser = None

    @property
    def language_id(self) -> str:
        return "dart"

    @property
    def supported_extensions(self) -> Set[str]:
        return {".dart"}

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
            return fallback_units, "fallback", [f"Tree-sitter Dart parse error: {e}"]

        lines = source_text.splitlines(keepends=True)
        raw_units: List[CodeUnit] = []
        warnings: List[str] = []
        total_lines = len(lines)

        def get_slice(start_l: int, end_l: int) -> str:
            return "".join(lines[start_l - 1 : end_l])

        def find_identifier_in(node: Any) -> Optional[str]:
            if node.type == "identifier":
                return node.text.decode("utf-8", errors="replace")
            for c in node.children:
                res = find_identifier_in(c)
                if res:
                    return res
            return None

        def extract_from_children(children_list: List[Any], parent_class: Optional[str] = None):
            i = 0
            n = len(children_list)
            while i < n:
                child = children_list[i]
                c_type = child.type

                # Class / Enum / Mixin / Extension definitions
                if c_type in ("class_definition", "enum_declaration", "mixin_declaration", "extension_declaration"):
                    name_str = None
                    id_node = child.child_by_field_name("name")
                    if not id_node:
                        for sub in child.children:
                            if sub.type == "identifier":
                                name_str = sub.text.decode("utf-8", errors="replace")
                                break
                    else:
                        name_str = id_node.text.decode("utf-8", errors="replace")

                    s_line, e_line = self._get_node_lines(child, total_lines)
                    text = get_slice(s_line, e_line)
                    raw_units.append(
                        CodeUnit(
                            unit_id=make_unit_id(rel_path, "class", name_str, s_line, e_line),
                            repository_relative_path=rel_path,
                            language="dart",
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

                    body_node = None
                    for sub in child.children:
                        if sub.type in ("class_body", "enum_body"):
                            body_node = sub
                            break
                    if body_node:
                        extract_from_children(body_node.children, parent_class=name_str)

                    i += 1
                    continue

                # Method signature in class body
                if c_type == "method_signature":
                    name_str = find_identifier_in(child)
                    start_node = child
                    end_node = child

                    # Check if next child is function_body
                    if i + 1 < n and children_list[i + 1].type == "function_body":
                        end_node = children_list[i + 1]
                        i += 1

                    s_line = start_node.start_point[0] + 1
                    e_line = end_node.end_point[0] + 1
                    if end_node.end_point[1] == 0 and end_node.end_point[0] > start_node.start_point[0]:
                        e_line = end_node.end_point[0]
                    s_line = max(1, min(s_line, total_lines))
                    e_line = max(s_line, min(e_line, total_lines))

                    text = get_slice(s_line, e_line)
                    raw_units.append(
                        CodeUnit(
                            unit_id=make_unit_id(rel_path, "method", name_str, s_line, e_line),
                            repository_relative_path=rel_path,
                            language="dart",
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
                    i += 1
                    continue

                # Top-level or nested function signature + body
                if c_type == "function_signature":
                    name_str = find_identifier_in(child)
                    start_node = child
                    end_node = child
                    if i + 1 < n and children_list[i + 1].type == "function_body":
                        end_node = children_list[i + 1]
                        i += 1

                    s_line = start_node.start_point[0] + 1
                    e_line = end_node.end_point[0] + 1
                    if end_node.end_point[1] == 0 and end_node.end_point[0] > start_node.start_point[0]:
                        e_line = end_node.end_point[0]
                    s_line = max(1, min(s_line, total_lines))
                    e_line = max(s_line, min(e_line, total_lines))

                    text = get_slice(s_line, e_line)
                    raw_units.append(
                        CodeUnit(
                            unit_id=make_unit_id(rel_path, "function", name_str, s_line, e_line),
                            repository_relative_path=rel_path,
                            language="dart",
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
                    i += 1
                    continue

                i += 1

        extract_from_children(tree.root_node.children, parent_class=None)

        if not raw_units and len(lines) > 5:
            fallback_units, _, _ = self._fallback.extract_code_units(rel_path, source_text, max_unit_lines)
            return fallback_units, "fallback", ["Tree-sitter parsed Dart file with no top-level symbols"]

        final_units: List[CodeUnit] = []
        for u in raw_units:
            final_units.extend(split_large_unit_if_needed(u, lines, max_unit_lines))

        return final_units, "success", warnings

    def extract_imports(
        self,
        rel_path: str,
        source_text: str,
    ) -> List[ImportStatement]:
        """Extract Dart package and relative imports."""
        imports: List[ImportStatement] = []

        for m in _DART_IMPORT_PATTERN.finditer(source_text):
            import_target = m.group(1)
            alias = m.group(2)
            show_symbols_raw = m.group(3)

            imported_symbols = []
            if show_symbols_raw:
                for s in show_symbols_raw.split(","):
                    s = s.strip()
                    if s:
                        imported_symbols.append((s, None))
            elif alias:
                imported_symbols.append(("*", alias))

            is_rel = import_target.startswith(".")
            is_pkg = import_target.startswith("package:")
            imports.append(
                ImportStatement(
                    raw_statement=m.group(0),
                    source_path=rel_path,
                    import_target=import_target,
                    imported_symbols=imported_symbols,
                    is_relative=is_rel,
                    is_external=is_pkg and not import_target.startswith("package:docucharm"),
                )
            )

        return imports

    def extract_inheritance(
        self,
        units: List[CodeUnit],
        source_text: str,
    ) -> List[InheritanceRelation]:
        """Extract Dart class inheritance."""
        relations: List[InheritanceRelation] = []
        class_units = {u.symbol_name: u.unit_id for u in units if u.unit_type == "class" and u.symbol_name}

        for m in _DART_CLASS_EXTENDS_PATTERN.finditer(source_text):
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
        """Extract call sites in Dart units."""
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
