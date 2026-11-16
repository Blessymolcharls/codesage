"""Java language adapter using Tree-sitter."""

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

_JAVA_IMPORT_PATTERN = re.compile(
    r"""import\s+(?:static\s+)?([a-zA-Z0-9_$.]+(?:\.\*)?)\s*;"""
)
_JAVA_PACKAGE_PATTERN = re.compile(
    r"""package\s+([a-zA-Z0-9_$.]+)\s*;"""
)
_CALL_IDENT_PATTERN = re.compile(r"""\b([a-zA-Z0-9_$]+)\s*\(""")


class JavaAdapter(BaseLanguageAdapter):
    """Language adapter for Java (.java) source files using Tree-sitter."""

    def __init__(self, chunk_size: int = 50):
        self._fallback = FallbackAdapter(chunk_size=chunk_size, language_name="java")
        self._parser = None
        self._language = None
        self._init_parser()

    def _init_parser(self) -> None:
        try:
            import tree_sitter
            import tree_sitter_java

            self._language = tree_sitter.Language(tree_sitter_java.language())
            self._parser = tree_sitter.Parser(self._language)
        except Exception:
            self._parser = None

    @property
    def language_id(self) -> str:
        return "java"

    @property
    def supported_extensions(self) -> Set[str]:
        return {".java"}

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
            return fallback_units, "fallback", [f"Tree-sitter Java parse error: {e}"]

        lines = source_text.splitlines(keepends=True)
        raw_units: List[CodeUnit] = []
        warnings: List[str] = []
        total_lines = len(lines)

        def get_slice(start_l: int, end_l: int) -> str:
            return "".join(lines[start_l - 1 : end_l])

        def visit(node: Any, parent_class: Optional[str] = None):
            node_type = node.type

            # Class or Record declaration
            if node_type in ("class_declaration", "record_declaration"):
                name_node = node.child_by_field_name("name")
                name_str = name_node.text.decode("utf-8", errors="replace") if name_node else None
                s_line, e_line = self._get_node_lines(node, total_lines)
                text = get_slice(s_line, e_line)
                raw_units.append(
                    CodeUnit(
                        unit_id=make_unit_id(rel_path, "class", name_str, s_line, e_line),
                        repository_relative_path=rel_path,
                        language="java",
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
                        language="java",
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

                body_node = node.child_by_field_name("body")
                if body_node:
                    for child in body_node.children:
                        visit(child, parent_class=name_str)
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
                        language="java",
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

                body_node = node.child_by_field_name("body")
                if body_node:
                    for child in body_node.children:
                        visit(child, parent_class=name_str)
                return

            # Method or Constructor declaration
            if node_type in ("method_declaration", "constructor_declaration"):
                name_node = node.child_by_field_name("name")
                name_str = name_node.text.decode("utf-8", errors="replace") if name_node else None
                s_line, e_line = self._get_node_lines(node, total_lines)
                text = get_slice(s_line, e_line)
                raw_units.append(
                    CodeUnit(
                        unit_id=make_unit_id(rel_path, "method", name_str, s_line, e_line),
                        repository_relative_path=rel_path,
                        language="java",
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

            for child in node.children:
                visit(child, parent_class=parent_class)

        visit(tree.root_node)

        if not raw_units and len(lines) > 5:
            fallback_units, _, _ = self._fallback.extract_code_units(rel_path, source_text, max_unit_lines)
            return fallback_units, "fallback", ["Tree-sitter parsed Java file with no top-level symbols"]

        final_units: List[CodeUnit] = []
        for u in raw_units:
            final_units.extend(split_large_unit_if_needed(u, lines, max_unit_lines))

        return final_units, "success", warnings

    def extract_imports(
        self,
        rel_path: str,
        source_text: str,
    ) -> List[ImportStatement]:
        """Extract Java package and import statements."""
        imports: List[ImportStatement] = []

        for m in _JAVA_IMPORT_PATTERN.finditer(source_text):
            target = m.group(1).strip()
            parts = target.split(".")
            sym = parts[-1] if parts else target
            imports.append(
                ImportStatement(
                    raw_statement=m.group(0),
                    source_path=rel_path,
                    import_target=target,
                    imported_symbols=[(sym, None)] if sym != "*" else [("*", None)],
                    is_relative=False,
                    is_external=not target.startswith("com.") and not target.startswith("org."),
                )
            )

        return imports

    def extract_inheritance(
        self,
        units: List[CodeUnit],
        source_text: str,
    ) -> List[InheritanceRelation]:
        """Extract Java class inheritance and interface implementation using Tree-sitter AST."""
        if not self.is_available():
            return []

        try:
            tree = self._parser.parse(source_text.encode("utf-8"))
        except Exception:
            return []

        relations: List[InheritanceRelation] = []
        unit_by_symbol = {u.symbol_name: u.unit_id for u in units if u.symbol_name}

        def visit(node: Any):
            if node.type in ("class_declaration", "record_declaration", "interface_declaration"):
                name_node = node.child_by_field_name("name")
                if not name_node:
                    return
                cls_name = name_node.text.decode("utf-8", errors="replace")
                u_id = unit_by_symbol.get(cls_name)

                # Check superclass
                superclass_node = node.child_by_field_name("superclass")
                if superclass_node and u_id:
                    # superclass text is 'extends Foo'
                    sc_text = superclass_node.text.decode("utf-8", errors="replace").replace("extends", "").strip()
                    sc_base = sc_text.split("<")[0].strip()
                    if sc_base:
                        relations.append(
                            InheritanceRelation(
                                sub_class=cls_name,
                                base_classes=[sc_base],
                                source_unit_id=u_id,
                            )
                        )

                # Check interfaces
                interfaces_node = node.child_by_field_name("interfaces")
                if interfaces_node and u_id:
                    # interfaces text is 'implements I1, I2' or 'extends I1, I2'
                    raw_text = interfaces_node.text.decode("utf-8", errors="replace")
                    raw_text = re.sub(r"^(implements|extends)\s+", "", raw_text.strip())
                    iface_bases = [b.strip().split("<")[0].strip() for b in raw_text.split(",") if b.strip()]
                    if iface_bases:
                        relations.append(
                            InheritanceRelation(
                                sub_class=cls_name,
                                base_classes=iface_bases,
                                source_unit_id=u_id,
                                is_interface_implementation=True,
                            )
                        )

            for child in node.children:
                visit(child)

        visit(tree.root_node)
        return relations

    def extract_call_sites(
        self,
        units: List[CodeUnit],
        source_text: str,
    ) -> List[CallSite]:
        """Extract call sites in Java units."""
        call_sites: List[CallSite] = []
        for u in units:
            matches = _CALL_IDENT_PATTERN.findall(u.source_text)
            for callee in set(matches):
                if callee not in ("if", "for", "while", "switch", "catch", "return", "super", "this", "new", "try"):
                    call_sites.append(
                        CallSite(
                            caller_unit_id=u.unit_id,
                            callee_name=callee,
                        )
                    )
        return call_sites

