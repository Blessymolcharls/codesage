"""Python language adapter using Python's built-in AST parser."""

import ast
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


class PythonAdapter(BaseLanguageAdapter):
    """Language adapter for Python source files using standard library `ast`."""

    def __init__(self, chunk_size: int = 50):
        self._fallback = FallbackAdapter(chunk_size=chunk_size, language_name="python")

    @property
    def language_id(self) -> str:
        return "python"

    @property
    def supported_extensions(self) -> Set[str]:
        return {".py", ".pyw"}

    def is_available(self) -> bool:
        return True

    def extract_code_units(
        self,
        rel_path: str,
        source_text: str,
        max_unit_lines: int = 250,
    ) -> Tuple[List[CodeUnit], str, List[str]]:
        lines = source_text.splitlines(keepends=True)
        warnings: List[str] = []

        try:
            tree = ast.parse(source_text, filename=rel_path)
        except SyntaxError as e:
            fallback_units, _, _ = self._fallback.extract_code_units(
                rel_path=rel_path,
                source_text=source_text,
                max_unit_lines=max_unit_lines,
            )
            return (
                fallback_units,
                "fallback",
                [f"Python syntax error at line {e.lineno}: {e.msg}"],
            )

        raw_units: List[CodeUnit] = []

        def get_slice(start_l: int, end_l: int) -> str:
            return "".join(lines[start_l - 1 : end_l])

        def visit_node(node: ast.AST, parent_class: Optional[str] = None):
            if isinstance(node, ast.ClassDef):
                start = node.lineno
                end = getattr(node, "end_lineno", start)
                unit_text = get_slice(start, end)
                raw_units.append(
                    CodeUnit(
                        unit_id=make_unit_id(rel_path, "class", node.name, start, end),
                        repository_relative_path=rel_path,
                        language="python",
                        unit_type="class",
                        symbol_name=node.name,
                        parent_symbol=parent_class,
                        start_line=start,
                        end_line=end,
                        source_text=unit_text,
                        content_sha256=compute_sha256(unit_text),
                        extraction_method="python_ast",
                        parser_status="success",
                    )
                )
                for item in node.body:
                    visit_node(item, parent_class=node.name)

            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                start = node.lineno
                end = getattr(node, "end_lineno", start)
                unit_text = get_slice(start, end)
                u_type = "method" if parent_class else "function"
                raw_units.append(
                    CodeUnit(
                        unit_id=make_unit_id(rel_path, u_type, node.name, start, end),
                        repository_relative_path=rel_path,
                        language="python",
                        unit_type=u_type,
                        symbol_name=node.name,
                        parent_symbol=parent_class,
                        start_line=start,
                        end_line=end,
                        source_text=unit_text,
                        content_sha256=compute_sha256(unit_text),
                        extraction_method="python_ast",
                        parser_status="success",
                    )
                )
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        visit_node(item, parent_class=None)
            else:
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                        visit_node(child, parent_class=parent_class)

        for stmt in tree.body:
            visit_node(stmt, parent_class=None)

        if not raw_units and len(lines) > 5:
            # File has content but no top-level classes or functions -> fallback chunks
            fallback_units, _, _ = self._fallback.extract_code_units(
                rel_path=rel_path,
                source_text=source_text,
                max_unit_lines=max_unit_lines,
            )
            return fallback_units, "fallback", ["No top-level functions or classes extracted"]

        final_units: List[CodeUnit] = []
        for u in raw_units:
            final_units.extend(split_large_unit_if_needed(u, lines, max_unit_lines))

        return final_units, "success", warnings

    def extract_imports(
        self,
        rel_path: str,
        source_text: str,
    ) -> List[ImportStatement]:
        """Extract Python imports using AST."""
        try:
            tree = ast.parse(source_text, filename=rel_path)
        except Exception:
            return []

        imports: List[ImportStatement] = []

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(
                        ImportStatement(
                            raw_statement=f"import {alias.name}",
                            source_path=rel_path,
                            import_target=alias.name,
                            imported_symbols=[(alias.name, alias.asname)],
                            is_relative=False,
                            is_external=False,
                            line=node.lineno,
                        )
                    )
            elif isinstance(node, ast.ImportFrom):
                module_name = node.module or ""
                is_relative = node.level is not None and node.level > 0
                symbols = [(alias.name, alias.asname) for alias in node.names]
                raw_stmt = f"from {'.' * (node.level or 0)}{module_name} import {', '.join(a.name for a in node.names)}"
                imports.append(
                    ImportStatement(
                        raw_statement=raw_stmt,
                        source_path=rel_path,
                        import_target=module_name,
                        imported_symbols=symbols,
                        is_relative=is_relative,
                        is_external=False,
                        line=node.lineno,
                    )
                )

        return imports

    def extract_inheritance(
        self,
        units: List[CodeUnit],
        source_text: str,
    ) -> List[InheritanceRelation]:
        """Extract Python class inheritance relationships."""
        try:
            tree = ast.parse(source_text)
        except Exception:
            return []

        # Map class name to unit_id
        class_units = {u.symbol_name: u.unit_id for u in units if u.unit_type == "class" and u.symbol_name}
        relations: List[InheritanceRelation] = []

        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name in class_units:
                base_names: List[str] = []
                for b in node.bases:
                    if isinstance(b, ast.Name):
                        base_names.append(b.id)
                    elif isinstance(b, ast.Attribute):
                        base_names.append(b.attr)

                if base_names:
                    relations.append(
                        InheritanceRelation(
                            sub_class=node.name,
                            base_classes=base_names,
                            source_unit_id=class_units[node.name],
                            line=node.lineno,
                        )
                    )

        return relations

    def extract_call_sites(
        self,
        units: List[CodeUnit],
        source_text: str,
    ) -> List[CallSite]:
        """Extract call sites from Python AST."""
        try:
            tree = ast.parse(source_text)
        except Exception:
            return []

        call_sites: List[CallSite] = []

        # Map line range to unit
        def find_enclosing_unit(line: int) -> Optional[str]:
            for u in units:
                if u.start_line <= line <= u.end_line:
                    return u.unit_id
            return None

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                callee_name: Optional[str] = None
                if isinstance(node.func, ast.Name):
                    callee_name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    callee_name = node.func.attr

                if callee_name and callee_name not in ("super", "print", "len", "range", "isinstance", "type"):
                    caller_id = find_enclosing_unit(node.lineno)
                    if caller_id:
                        call_sites.append(
                            CallSite(
                                caller_unit_id=caller_id,
                                callee_name=callee_name,
                                line=node.lineno,
                            )
                        )

        return call_sites

