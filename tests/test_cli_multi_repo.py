"""Integration tests for CLI multi-repository, data directory isolation, and incremental indexing."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Set

import pytest

from codesage.workspace import WorkspaceManager


def _load_script_module(script_path: Path, module_name: str):
    """Import a CLI script module cleanly for resolver unit checks."""
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _snapshot_dir_entries(path: Path) -> Set[str]:
    if not path.exists():
        return set()
    return {child.name for child in path.iterdir()}


def test_cli_workspace_workflow(tmp_path: Path):
    project_root = Path(__file__).resolve().parent.parent
    live_data_dir = project_root / "data"
    live_workspaces_dir = live_data_dir / "workspaces"
    before_live_workspaces = _snapshot_dir_entries(live_workspaces_dir)

    isolated_data_dir = tmp_path / "codesage_data"
    manager = WorkspaceManager(isolated_data_dir)
    ws_id = "test-cli-ws"

    # 1. Create a dummy codebase
    repo_dir = tmp_path / "sample_cli_repo"
    repo_dir.mkdir()
    (repo_dir / "service.py").write_text(
        "def process_pdf_document(doc):\n    '''Process and convert PDF document.'''\n    return len(doc)\n",
        encoding="utf-8",
    )

    env = {
        k: v
        for k, v in os.environ.items()
        if k != "CODESAGE_DATA_DIR"
    }
    env["PYTHONPATH"] = str(project_root / "src")

    # 2. Test registration & full indexing via build_index.py inside isolated --data-dir
    res = subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "build_index.py"),
            "--data-dir",
            str(isolated_data_dir),
            "--workspace",
            ws_id,
            "--repo-root",
            str(repo_dir),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res.returncode == 0, f"build_index failed: {res.stderr}"
    assert f"Workspace Indexing Summary: {ws_id}" in res.stdout

    ws = manager.get_workspace(ws_id)
    assert ws.metadata.status == "ready"
    assert ws.units_path.exists()
    assert ws.units_path.resolve().is_relative_to(isolated_data_dir.resolve())

    # 3. Test build_graph.py with --workspace and --data-dir
    res_graph = subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "build_graph.py"),
            "--data-dir",
            str(isolated_data_dir),
            "--workspace",
            ws_id,
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_graph.returncode == 0, f"build_graph failed: {res_graph.stderr}"
    assert ws.graph_path.exists()
    assert ws.graph_path.resolve().is_relative_to(isolated_data_dir.resolve())

    # 4. Test canonical graph immutability guard in build_graph.py inside isolated --data-dir
    res_canon = subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "build_graph.py"),
            "--data-dir",
            str(isolated_data_dir),
            "--workspace",
            "default",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_canon.returncode != 0
    assert "canonical research baseline relationship graph is immutable" in res_canon.stderr

    # 5. Test search.py with --workspace and --data-dir
    res_search = subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "search.py"),
            "process_pdf_document",
            "--data-dir",
            str(isolated_data_dir),
            "--workspace",
            ws_id,
            "--json",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_search.returncode == 0, f"search failed: {res_search.stderr}"
    data = json.loads(res_search.stdout)
    assert data["workspace_id"] == ws_id
    assert data["results_count"] > 0
    assert any("process_pdf_document" in r["preview"] for r in data["results"])

    # Test rerank flag with tfidf
    res_rerank = subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "search.py"),
            "process_pdf_document",
            "--data-dir",
            str(isolated_data_dir),
            "--workspace",
            ws_id,
            "--mode",
            "tfidf",
            "--rerank",
            "--json",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_rerank.returncode == 0, f"rerank search failed: {res_rerank.stderr}"
    data_rerank = json.loads(res_rerank.stdout)
    assert data_rerank["rerank_enabled"] is True

    # 6. Test incremental index via build_index.py --data-dir --workspace <id> --incremental
    (repo_dir / "helper.py").write_text(
        "def helper_token_utility():\n    return 42\n",
        encoding="utf-8",
    )
    res_inc = subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "build_index.py"),
            "--data-dir",
            str(isolated_data_dir),
            "--workspace",
            ws_id,
            "--incremental",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_inc.returncode == 0, f"incremental failed: {res_inc.stderr}"
    assert "Incremental Indexing Summary" in res_inc.stdout
    assert "Files Added:    1" in res_inc.stdout

    # 7. Confirm live repository data/workspaces remained completely untouched
    assert not (live_workspaces_dir / ws_id).exists()
    assert _snapshot_dir_entries(live_workspaces_dir) == before_live_workspaces


def test_cli_codesage_data_dir_env_fallback_and_precedence(tmp_path: Path):
    """Verify CODESAGE_DATA_DIR fallback, --data-dir override, and explicit --index/--output precedence."""
    project_root = Path(__file__).resolve().parent.parent
    repo_dir = tmp_path / "sample_repo"
    repo_dir.mkdir()
    (repo_dir / "alpha.py").write_text(
        "def compute_invoice_total(items):\n    return sum(items)\n",
        encoding="utf-8",
    )

    env_data_dir = tmp_path / "env_data"
    cli_data_dir = tmp_path / "cli_data"
    explicit_out_dir = tmp_path / "explicit_out"
    explicit_graph = tmp_path / "explicit_graph.json"

    env = {**os.environ, "PYTHONPATH": str(project_root / "src"), "CODESAGE_DATA_DIR": str(env_data_dir)}

    # 1. CODESAGE_DATA_DIR fallback without --data-dir
    res_idx = subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "build_index.py"),
            "--repo-root",
            str(repo_dir),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_idx.returncode == 0, res_idx.stderr
    assert (env_data_dir / "code_units.jsonl").exists()

    res_graph = subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "build_graph.py"),
            "--repo-root",
            str(repo_dir),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_graph.returncode == 0, res_graph.stderr
    assert (env_data_dir / "relationship_graph.json").exists()

    res_search = subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "search.py"),
            "compute_invoice_total",
            "--rerank",
            "--json",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_search.returncode == 0, res_search.stderr
    search_data = json.loads(res_search.stdout)
    assert search_data["results_count"] > 0
    assert search_data["rerank_enabled"] is True

    # 2. Explicit --data-dir overrides CODESAGE_DATA_DIR
    res_cli_ws = subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "build_index.py"),
            "--data-dir",
            str(cli_data_dir),
            "--workspace",
            "cli-override-ws",
            "--repo-root",
            str(repo_dir),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_cli_ws.returncode == 0, res_cli_ws.stderr
    assert (cli_data_dir / "workspaces" / "cli-override-ws" / "code_units.jsonl").exists()
    assert not (env_data_dir / "workspaces" / "cli-override-ws").exists()

    # 3. Explicit --output-dir / --index / --output retain precedence over --data-dir and CODESAGE_DATA_DIR
    res_exp_idx = subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "build_index.py"),
            "--data-dir",
            str(cli_data_dir),
            "--output-dir",
            str(explicit_out_dir),
            "--repo-root",
            str(repo_dir),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_exp_idx.returncode == 0, res_exp_idx.stderr
    assert (explicit_out_dir / "code_units.jsonl").exists()
    assert not (cli_data_dir / "code_units.jsonl").exists()

    res_exp_graph = subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "build_graph.py"),
            "--data-dir",
            str(cli_data_dir),
            "--index",
            str(explicit_out_dir / "code_units.jsonl"),
            "--output",
            str(explicit_graph),
            "--repo-root",
            str(repo_dir),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_exp_graph.returncode == 0, res_exp_graph.stderr
    assert explicit_graph.exists()
    assert not (cli_data_dir / "relationship_graph.json").exists()

    res_exp_search = subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "search.py"),
            "compute_invoice_total",
            "--data-dir",
            str(cli_data_dir),
            "--index",
            str(explicit_out_dir / "code_units.jsonl"),
            "--json",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_exp_search.returncode == 0, res_exp_search.stderr
    assert json.loads(res_exp_search.stdout)["results_count"] > 0


def test_cli_default_data_dir_resolution_without_writes(tmp_path: Path, monkeypatch):
    """Default data_dir resolves to repository data/ without writing when dry-run is used."""
    project_root = Path(__file__).resolve().parent.parent
    expected_default = (project_root / "data").resolve()
    monkeypatch.delenv("CODESAGE_DATA_DIR", raising=False)

    for script_name in ("build_index.py", "build_graph.py", "search.py"):
        mod = _load_script_module(project_root / "scripts" / script_name, f"_cli_{script_name[:-3]}")
        assert mod.resolve_data_dir(None) == expected_default
        anchor = Path(expected_default.anchor)
        with pytest.raises(PermissionError):
            mod.resolve_data_dir(str(anchor))

    # Dry-run without --data-dir executes cleanly and creates no workspace artifacts in live data/
    repo_dir = tmp_path / "dry_run_repo"
    repo_dir.mkdir()
    (repo_dir / "sample.py").write_text("def noop():\n    return None\n", encoding="utf-8")

    live_workspaces_dir = expected_default / "workspaces"
    before_live = _snapshot_dir_entries(live_workspaces_dir)

    env = {k: v for k, v in os.environ.items() if k != "CODESAGE_DATA_DIR"}
    env["PYTHONPATH"] = str(project_root / "src")
    res_dry = subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "build_index.py"),
            "--repo-root",
            str(repo_dir),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_dry.returncode == 0, res_dry.stderr
    assert "Dry Run:              True" in res_dry.stdout
    assert _snapshot_dir_entries(live_workspaces_dir) == before_live
