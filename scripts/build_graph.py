#!/usr/bin/env python3
"""Build and export the repository relationship graph for CodeSage."""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

# Add 'src' to python path
project_root = Path(__file__).resolve().parent.parent
src_dir = project_root / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from codesage.graph import RepositoryGraphBuilder
from codesage.retrieval import load_code_units_from_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build deterministic repository relationship graph for CodeSage."
    )
    parser.add_argument(
        "--workspace",
        type=str,
        default=None,
        help="Target workspace ID (reads units and repo root from workspace, writes graph to workspace directory)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Root CodeSage data directory containing workspaces and artifacts (overrides CODESAGE_DATA_DIR)",
    )
    parser.add_argument(
        "--index",
        type=str,
        default=None,
        help="Path to code_units.jsonl index (default: '<data-dir>/code_units.jsonl')",
    )
    parser.add_argument(
        "--repo-root",
        type=str,
        default=str(project_root.parent / "DocuCharm"),
        help="Path to target repository root (default: '../DocuCharm')",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for relationship graph JSON (default: '<data-dir>/relationship_graph.json')",
    )
    return parser.parse_args()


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


def main() -> None:
    args = parse_args()

    try:
        data_dir = resolve_data_dir(args.data_dir)
    except Exception as e:
        print(f"Invalid data directory: {e}", file=sys.stderr)
        sys.exit(1)

    if args.workspace:
        from codesage.workspace import WorkspaceError, WorkspaceManager

        manager = WorkspaceManager(data_dir)
        try:
            ws = manager.get_workspace(args.workspace.strip())
            if ws.metadata.is_canonical:
                print("Error: The canonical research baseline relationship graph is immutable.", file=sys.stderr)
                sys.exit(1)
            index_path = ws.units_path
            output_path = ws.graph_path
            repo_root = Path(ws.metadata.repo_path)
            print(f"Building relationship graph for workspace '{ws.id}' ({ws.metadata.name})...")
        except Exception as e:
            print(f"Error resolving workspace '{args.workspace}': {e}", file=sys.stderr)
            sys.exit(1)
    else:
        index_path = Path(args.index) if args.index is not None else (data_dir / "code_units.jsonl")
        output_path = Path(args.output) if args.output is not None else (data_dir / "relationship_graph.json")
        repo_root = Path(args.repo_root) if args.repo_root else None

    if not index_path.exists():
        print(f"Error: Index file not found at '{index_path}'", file=sys.stderr)
        sys.exit(1)

    print(f"Loading code units from: {index_path}")
    units = load_code_units_from_jsonl(index_path)
    print(f"Loaded {len(units)} code units.")

    print(f"Building relationship graph (repo root: {repo_root})...")
    t0 = time.perf_counter()
    builder = RepositoryGraphBuilder(repo_root=repo_root)
    graph = builder.build(units)
    elapsed = time.perf_counter() - t0

    graph_dict = graph.to_dict()
    counts = graph_dict["counts"]

    print(f"Graph construction completed in {elapsed:.3f}s:")
    print(f"  - Total nodes: {counts['total_nodes']}")
    print(f"  - Total edges: {counts['total_edges']}")
    print(f"  - Unresolved references: {counts['total_unresolved']}")
    print("\nEdges by relationship:")
    for rel, count in counts["edges_by_relationship"].items():
        print(f"  - {rel}: {count}")

    print("\nUnresolved references by type:")
    for call_type, count in counts["unresolved_by_type"].items():
        print(f"  - {call_type}: {count}")

    print(f"\nSaving graph to: {output_path}")
    graph.save_json(output_path)
    print("Done.")


if __name__ == "__main__":
    main()
