#!/usr/bin/env python3
"""CLI entry point for CodeSage repository scanning and code-unit extraction."""

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

# Ensure 'src' is in Python module search path
project_root = Path(__file__).resolve().parent.parent
src_dir = project_root / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from codesage.config import CodeSageConfig
from codesage.indexer import CodeSageIndexer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CodeSage: Ingest repository source code and build reproducible code-unit index."
    )
    parser.add_argument(
        "--repo-root",
        type=str,
        default="..",
        help="Path to the repository to index (default: '..')",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Path to directory for output artifacts (default: resolved --data-dir or 'codesage/data')",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Root CodeSage data directory containing workspaces and artifacts (overrides CODESAGE_DATA_DIR)",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Maximum number of source files to index (optional)",
    )
    parser.add_argument(
        "--max-file-size-kb",
        type=int,
        default=512,
        help="Maximum file size to index in kilobytes (default: 512)",
    )
    parser.add_argument(
        "--max-unit-lines",
        type=int,
        default=250,
        help="Maximum lines before a code unit is split into deterministic chunks (default: 250)",
    )
    parser.add_argument(
        "--workspace",
        type=str,
        default=None,
        help="Target workspace ID to index via WorkspaceManager (e.g. 'docucharm' or a custom repo ID)",
    )
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Perform incremental reindexing (requires --workspace)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Perform scanning and extraction without writing output index files",
    )
    return parser.parse_args()


def resolve_repo_path(raw_path: str) -> Path:
    """Resolve target repository path safely."""
    path = Path(raw_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Specified repository root does not exist: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"Specified repository root is not a directory: {path}")

    return path


def resolve_data_dir(raw_data_dir: Optional[str]) -> Path:
    """Resolve CodeSage data directory with precedence: CLI flag > CODESAGE_DATA_DIR > repo data/."""
    if raw_data_dir is not None:
        candidate = raw_data_dir.strip()
        if not candidate:
            raise ValueError("--data-dir cannot be empty.")
    else:
        env_dir = os.environ.get("CODESAGE_DATA_DIR", "").strip()
        candidate = env_dir if env_dir else str(project_root / "data")

    resolved = Path(candidate).resolve()
    if resolved == Path(resolved.anchor):
        raise PermissionError(f"Refusing to use filesystem root as data directory: {resolved}")
    if resolved.exists() and not resolved.is_dir():
        raise NotADirectoryError(f"Specified data directory is not a directory: {resolved}")
    return resolved


def resolve_output_path(raw_output: str) -> Path:
    """Resolve and validate output path safety."""
    out_path = Path(raw_output).resolve()

    # Prevent writing to root of filesystem
    if out_path == Path(out_path.anchor):
        raise PermissionError(f"Refusing to write index artifacts to filesystem root: {out_path}")

    # Ensure output path is either within codesage/data or explicitly specified safe dir
    return out_path


def main() -> int:
    args = parse_args()

    try:
        data_dir = resolve_data_dir(args.data_dir)
    except Exception as e:
        print(f"Invalid data directory: {e}", file=sys.stderr)
        return 1

    if args.workspace:
        from codesage.workspace import WorkspaceError, WorkspaceManager, WorkspaceNotFoundError

        manager = WorkspaceManager(data_dir)
        ws_id = args.workspace.strip()

        # Check if workspace exists, otherwise register it if repo_root is provided and valid
        try:
            ws = manager.get_workspace(ws_id)
        except WorkspaceNotFoundError:
            # Register new workspace
            try:
                repo_root = resolve_repo_path(args.repo_root)
                print(f"Registering new workspace '{ws_id}' pointing to: {repo_root}")
                ws = manager.register_workspace(ws_id, repo_root)
            except Exception as e:
                print(f"Error registering workspace '{ws_id}': {e}", file=sys.stderr)
                return 1
        except Exception as e:
            print(f"Workspace error: {e}", file=sys.stderr)
            return 1

        if args.incremental:
            print(f"Running incremental indexing for workspace '{ws_id}'...")
            try:
                ws, stats = manager.incremental_index(
                    ws_id,
                    max_file_size_kb=args.max_file_size_kb,
                    max_unit_lines=args.max_unit_lines,
                )
                print("=" * 60)
                print(f"Incremental Indexing Summary: {ws.metadata.name} ({ws_id})")
                print("=" * 60)
                print(f"Status:         {ws.metadata.status}")
                print(f"Total Units:    {ws.metadata.unit_count}")
                print(f"Files Added:    {stats.get('added', 0)}")
                print(f"Files Modified: {stats.get('modified', 0)}")
                print(f"Files Deleted:  {stats.get('deleted', 0)}")
                print(f"Files Unchanged:{stats.get('unchanged', 0)}")
                print(f"Code Units:     {ws.units_path}")
                print(f"Graph:          {ws.graph_path}")
                print("=" * 60)
                return 0
            except WorkspaceError as e:
                print(f"Incremental indexing error: {e}", file=sys.stderr)
                return 1

        print(f"Running full indexing for workspace '{ws_id}'...")
        try:
            ws = manager.index_workspace(
                ws_id,
                max_files=args.max_files,
                max_file_size_kb=args.max_file_size_kb,
                max_unit_lines=args.max_unit_lines,
            )
            print("=" * 60)
            print(f"Workspace Indexing Summary: {ws.metadata.name} ({ws_id})")
            print("=" * 60)
            print(f"Status:         {ws.metadata.status}")
            print(f"Total Units:    {ws.metadata.unit_count}")
            print(f"Total Files:    {ws.metadata.file_count}")
            print(f"Languages:      {', '.join(ws.metadata.languages) if ws.metadata.languages else 'None'}")
            print(f"Code Units:     {ws.units_path}")
            print(f"Graph:          {ws.graph_path}")
            print(f"Manifest:       {ws.manifest_path}")
            print("=" * 60)
            return 0
        except WorkspaceError as e:
            print(f"Indexing error: {e}", file=sys.stderr)
            return 1

    try:
        repo_root = resolve_repo_path(args.repo_root)
        output_target = args.output_dir if args.output_dir is not None else str(data_dir)
        output_dir = resolve_output_path(output_target)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    max_size_bytes = args.max_file_size_kb * 1024

    config = CodeSageConfig(
        repo_root=repo_root,
        output_dir=output_dir,
        max_file_size_bytes=max_size_bytes,
        max_files=args.max_files,
        max_unit_lines=args.max_unit_lines,
        dry_run=args.dry_run,
    )

    try:
        indexer = CodeSageIndexer(config)
        result = indexer.build_index()
    except Exception as e:
        print(f"Fatal error during indexing: {e}", file=sys.stderr)
        return 1

    manifest = result.manifest
    counts = manifest["counts"]

    print("=" * 60)
    print("CodeSage Repository Ingestion Summary")
    print("=" * 60)
    print(f"Repository Root:      {repo_root.name} ({repo_root})")
    print(f"Schema Version:       {manifest['schema_version']}")
    print(f"Dry Run:              {config.dry_run}")
    print(f"Discovered Files:     {counts['total_files_discovered']}")
    print(f"Indexed Files:        {counts['total_files_indexed']}")
    print(f"Skipped Files:        {counts['total_files_skipped']}")
    print(f"Extracted Units:      {counts['total_units_extracted']}")
    print("-" * 60)
    print("Units by Language:")
    for lang, cnt in counts["by_language"].items():
        print(f"  - {lang}: {cnt}")
    print("Units by Type:")
    for u_type, cnt in counts["by_unit_type"].items():
        print(f"  - {u_type}: {cnt}")
    print("Extraction Methods:")
    for method, cnt in counts["by_extraction_method"].items():
        print(f"  - {method}: {cnt}")
    print("Parser Statuses:")
    for status, cnt in counts["by_parser_status"].items():
        print(f"  - {status}: {cnt}")

    if manifest["skipped_files_by_reason"]:
        print("-" * 60)
        print("Skipped Files Breakdown:")
        for reason, cnt in manifest["skipped_files_by_reason"].items():
            print(f"  - {reason}: {cnt}")

    if manifest["parser_failures"]:
        print("-" * 60)
        print(f"Parser Failures ({len(manifest['parser_failures'])}):")
        for fail in manifest["parser_failures"][:5]:
            print(f"  - {fail['file']}: {fail['error']}")

    if not config.dry_run and result.jsonl_path and result.manifest_path:
        print("-" * 60)
        print(f"Wrote Code Units:     {result.jsonl_path}")
        print(f"Wrote Manifest:       {result.manifest_path}")

    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
