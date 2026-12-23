"""Phase 2D regression tests covering D-01 through D-09 backend reliability, security, and API correctness."""

import json
import logging
import shutil
import threading
import warnings
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import codesage.api as api_module
from codesage.api import app, state
from codesage.config import CodeSageConfig
from codesage.github import (
    FetchResult,
    GitHubRepoIdentity,
    GithubFetchError,
    GithubIngestionError,
    OversizedRepositoryError,
    UnsafeRepositoryContentError,
    fetch_github_repository,
)
from codesage.graph import RepositoryGraphBuilder
from codesage.indexer import CodeSageIndexer
from codesage.path_safety import atomic_write_json, is_link_or_junction, sanitize_error_message
from codesage.scanner import RepositoryScanner
from codesage.workspace import (
    DuplicateWorkspaceError,
    MAX_LOCAL_FILES_LIMIT,
    WorkspaceError,
    WorkspaceManager,
)


@pytest.fixture
def isolated_api_state(tmp_path: Path):
    """Isolate API WorkspaceManager and EngineState containers per test."""
    data_dir = tmp_path / "api_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "workspaces").mkdir(exist_ok=True)

    # Copy canonical files read-only so 'default' tests do not touch repo data/
    if api_module.INDEX_PATH.exists():
        shutil.copy2(api_module.INDEX_PATH, data_dir / "code_units.jsonl")
    if api_module.GRAPH_PATH.exists():
        shutil.copy2(api_module.GRAPH_PATH, data_dir / "relationship_graph.json")

    orig_mgr = state.workspace_manager
    orig_containers = dict(state.containers)
    orig_neural = state.neural_available
    state.workspace_manager = WorkspaceManager(data_dir)
    state.containers.clear()
    state.neural_available = False

    with TestClient(app) as tc:
        yield tc, data_dir

    state.containers.clear()
    state.containers.update(orig_containers)
    state.workspace_manager = orig_mgr
    state.neural_available = orig_neural


# ==============================================================================
# D-01: Failed Initial GitHub Ingestion Rollback & Retry
# ==============================================================================


def test_d01_failed_initial_github_ingestion_rolls_back_and_allows_retry(isolated_api_state, tmp_path: Path):
    """Failed initial GitHub fetch, size limit, index crash, and graph crash roll back cleanly and allow retry."""
    client, data_dir = isolated_api_state
    mock_src = tmp_path / "sample_repo"
    mock_src.mkdir()
    (mock_src / "app.py").write_text("def handle_request():\n    return 200\n", encoding="utf-8")

    # 1. Fetch failure -> 502 and clean rollback
    with patch("codesage.workspace.fetch_github_repository", side_effect=GithubFetchError("network failure")):
        r1 = client.post("/api/workspaces/github", json={"url": "https://github.com/org/retry-repo"})
        assert r1.status_code == 502
    assert not (data_dir / "workspaces" / "gh-org-retry-repo").exists()

    # 2. Oversized failure -> 413 and clean rollback
    with patch("codesage.workspace.fetch_github_repository", side_effect=OversizedRepositoryError("too many files")):
        r2 = client.post("/api/workspaces/github", json={"url": "https://github.com/org/retry-repo"})
        assert r2.status_code == 413
    assert not (data_dir / "workspaces" / "gh-org-retry-repo").exists()

    def _ok_fetch(identity, destination_dir, **kwargs):
        shutil.copytree(mock_src, destination_dir, dirs_exist_ok=True)
        return FetchResult(source_dir=destination_dir, commit_sha="a" * 40, total_files=1, total_bytes=50)

    # 3. Indexing crash -> rolled back cleanly
    with patch("codesage.workspace.fetch_github_repository", side_effect=_ok_fetch):
        with patch.object(CodeSageIndexer, "build_index", side_effect=RuntimeError("indexer boom")):
            r3 = client.post("/api/workspaces/github", json={"url": "https://github.com/org/retry-repo"})
            assert r3.status_code == 400
    assert not (data_dir / "workspaces" / "gh-org-retry-repo").exists()

    # 4. Graph construction crash -> rolled back cleanly
    with patch("codesage.workspace.fetch_github_repository", side_effect=_ok_fetch):
        with patch.object(RepositoryGraphBuilder, "build", side_effect=RuntimeError("graph boom")):
            r4 = client.post("/api/workspaces/github", json={"url": "https://github.com/org/retry-repo"})
            assert r4.status_code == 400
    assert not (data_dir / "workspaces" / "gh-org-retry-repo").exists()

    # 5. Immediate retry now succeeds cleanly with 201 Created
    with patch("codesage.workspace.fetch_github_repository", side_effect=_ok_fetch):
        r5 = client.post("/api/workspaces/github", json={"url": "https://github.com/org/retry-repo"})
        assert r5.status_code == 201, r5.text
        assert r5.json()["status"] == "ready"
        assert r5.json()["unit_count"] >= 1


def test_d01_auto_index_false_and_rollback_preserves_preexisting_ready_workspace(tmp_path: Path):
    """auto_index=False keeps unindexed workspace; rollback cleanup errors are surfaced and existing ready workspaces preserved."""
    manager = WorkspaceManager(tmp_path / "data")

    # 1. auto_index=False creates unindexed workspace cleanly
    ws_unindexed = manager.register_and_index_github_workspace(
        "https://github.com/org/manual-repo",
        auto_index=False,
    )
    assert ws_unindexed.metadata.status == "unindexed"
    assert ws_unindexed.workspace_dir.exists()

    # 2. Failed refresh on existing ready workspace preserves ready artifacts
    mock_src = tmp_path / "src_ready"
    mock_src.mkdir()
    (mock_src / "mod.py").write_text("def run(): return 1\n", encoding="utf-8")

    def _ok_fetch(identity, destination_dir, **kwargs):
        shutil.copytree(mock_src, destination_dir, dirs_exist_ok=True)
        return FetchResult(source_dir=destination_dir, commit_sha="b" * 40, total_files=1, total_bytes=40)

    with patch("codesage.workspace.fetch_github_repository", side_effect=_ok_fetch):
        ready_ws = manager.register_and_index_github_workspace("https://github.com/org/live-repo")
    assert ready_ws.metadata.status == "ready"

    with patch("codesage.workspace.fetch_github_repository", side_effect=GithubFetchError("timeout")):
        with pytest.raises(GithubFetchError):
            manager.refresh_github_workspace(ready_ws.id)
    assert manager.get_workspace(ready_ws.id).metadata.status == "ready"

    # 3. Rollback failure raises contextual GithubIngestionError
    with patch("codesage.workspace.fetch_github_repository", side_effect=GithubFetchError("clone failed")):
        with patch("codesage.workspace._safe_remove_dir", side_effect=PermissionError("locked")):
            with pytest.raises(GithubIngestionError, match="rollback cleanup failed"):
                manager.register_and_index_github_workspace("https://github.com/org/cleanup-fail-repo")


def test_d01_concurrent_failed_initial_ingestion_does_not_clobber_sibling(tmp_path: Path):
    """Concurrent initial registrations with different URLs do not interfere during rollback."""
    manager = WorkspaceManager(tmp_path / "data")
    barrier = threading.Barrier(2)

    mock_src = tmp_path / "good_src"
    mock_src.mkdir()
    (mock_src / "good.py").write_text("def ok(): return True\n", encoding="utf-8")

    def _branching_fetch(identity, destination_dir, **kwargs):
        barrier.wait(timeout=5)
        if identity.repo == "bad":
            raise GithubFetchError("simulated clone error")
        shutil.copytree(mock_src, destination_dir, dirs_exist_ok=True)
        return FetchResult(source_dir=destination_dir, commit_sha="c" * 40, total_files=1, total_bytes=40)

    results = {}

    def _worker(repo_name: str):
        try:
            ws = manager.register_and_index_github_workspace(f"https://github.com/org/{repo_name}")
            results[repo_name] = ("ok", ws.id)
        except Exception as exc:
            results[repo_name] = ("err", type(exc).__name__)

    with patch("codesage.workspace.fetch_github_repository", side_effect=_branching_fetch):
        t1 = threading.Thread(target=_worker, args=("good",))
        t2 = threading.Thread(target=_worker, args=("bad",))
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)

    assert results["good"] == ("ok", "gh-org-good")
    assert results["bad"] == ("err", "GithubFetchError")
    assert manager.get_workspace("gh-org-good").metadata.status == "ready"
    assert not (manager.workspaces_dir / "gh-org-bad").exists()


# ==============================================================================
# D-02: Duplicate Workspace Registration Prevention & Atomicity
# ==============================================================================


def test_d02_duplicate_local_and_explicit_github_registration_rejected(isolated_api_state, tmp_path: Path):
    """Duplicate workspace IDs return 409 and preserve existing indexed metadata and units."""
    client, _ = isolated_api_state
    repo_dir = tmp_path / "local_repo"
    repo_dir.mkdir()
    (repo_dir / "svc.py").write_text("def service_entry(): return 'v1'\n", encoding="utf-8")

    # 1. Register and index local workspace
    r1 = client.post("/api/workspaces", json={"id": "svc-ws", "repo_path": str(repo_dir), "name": "Service"})
    assert r1.status_code == 201
    idx = client.post("/api/workspaces/svc-ws/index", json={"incremental": False})
    assert idx.status_code == 200
    assert idx.json()["status"] == "ready"
    unit_count = idx.json()["unit_count"]

    # 2. Second local registration with same ID returns 409 and preserves existing ready index
    repo_other = tmp_path / "other_repo"
    repo_other.mkdir()
    r2 = client.post("/api/workspaces", json={"id": "svc-ws", "repo_path": str(repo_other), "name": "Overwrite"})
    assert r2.status_code == 409

    det = client.get("/api/workspaces/svc-ws")
    assert det.status_code == 200
    assert det.json()["status"] == "ready"
    assert det.json()["unit_count"] == unit_count
    assert det.json()["name"] == "Service"

    # 3. Direct WorkspaceManager explicit workspace_id collision on GitHub registration raises DuplicateWorkspaceError
    with pytest.raises(DuplicateWorkspaceError):
        state.workspace_manager.register_github_workspace(
            "https://github.com/org/unique-repo",
            workspace_id="svc-ws",
            allow_duplicate=True,
        )


def test_d02_concurrent_duplicate_local_registrations_single_winner(tmp_path: Path):
    """Only one thread succeeds when concurrently registering the same local workspace ID."""
    manager = WorkspaceManager(tmp_path / "data")
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "a.py").write_text("def a(): pass\n", encoding="utf-8")

    barrier = threading.Barrier(4)
    outcomes = []
    lock = threading.Lock()

    def _worker():
        barrier.wait(timeout=5)
        try:
            manager.register_workspace("race-ws", repo_dir)
            with lock:
                outcomes.append("created")
        except DuplicateWorkspaceError:
            with lock:
                outcomes.append("duplicate")

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert outcomes.count("created") == 1
    assert outcomes.count("duplicate") == 3


# ==============================================================================
# D-03: Filesystem Boundary & Windows Junction Containment
# ==============================================================================


def test_d03_is_link_or_junction_py_compat_and_mocked_junction(tmp_path: Path, monkeypatch):
    """is_link_or_junction works whether Path.is_junction exists or not, and detects junctions."""
    normal_dir = tmp_path / "normal"
    normal_dir.mkdir()
    assert is_link_or_junction(normal_dir) is False

    # Simulate Python < 3.12 where Path.is_junction is absent
    monkeypatch.delattr(Path, "is_junction", raising=False)
    assert is_link_or_junction(normal_dir) is False

    # Restore and mock Path.is_junction returning True on target folder
    monkeypatch.setattr(Path, "is_junction", lambda self: self.name == "fake_junction", raising=False)
    fake_junction = tmp_path / "fake_junction"
    assert is_link_or_junction(fake_junction) is True


def test_d03_scanner_github_delete_and_graph_boundary_protections(tmp_path: Path, monkeypatch):
    """Mocked directory junctions and out-of-root paths are safely blocked across scanner, fetch, delete, and graph."""
    # 1. Scanner skips mocked directory junction cleanly
    repo_root = tmp_path / "scan_repo"
    repo_root.mkdir()
    (repo_root / "ok.py").write_text("def ok(): pass\n", encoding="utf-8")
    ext_dir = repo_root / "external_junction"
    ext_dir.mkdir()
    (ext_dir / "secret.py").write_text("def leaked(): pass\n", encoding="utf-8")

    monkeypatch.setattr(
        "codesage.scanner.is_link_or_junction",
        lambda p: p.name == "external_junction",
    )
    scan_res = RepositoryScanner(CodeSageConfig(repo_root=repo_root, output_dir=tmp_path / "out")).scan()
    assert "ok.py" in scan_res.relative_paths
    assert all("external_junction" not in rp for rp in scan_res.relative_paths)
    assert scan_res.skip_reasons_count.get("symlink_outside_root", 0) >= 1

    # 2. GitHub fetch rejects mocked escaping directory junction and cleans staging
    monkeypatch.setattr(
        "codesage.github.is_link_or_junction",
        lambda p: p.name == "evil_junction",
    )
    dest_dir = tmp_path / "gh_dest"

    def _mock_clone_with_junction(cmd, *args, **kwargs):
        if "clone" in cmd:
            dest_dir.mkdir(parents=True, exist_ok=True)
            (dest_dir / "evil_junction").mkdir()
            return type("CP", (), {"returncode": 0, "stdout": "", "stderr": ""})()
        return type("CP", (), {"returncode": 0, "stdout": ("d" * 40) + "\n", "stderr": ""})()

    ident = GitHubRepoIdentity("org", "repo", "https://github.com/org/repo", "gh-org-repo")
    with patch("subprocess.run", side_effect=_mock_clone_with_junction):
        with pytest.raises(UnsafeRepositoryContentError, match="escaping root"):
            fetch_github_repository(ident, dest_dir, tmp_path)
    assert not dest_dir.exists()

    # 3. delete_workspace unlinks a junction workspace_dir without recursing into its target
    outside_target = tmp_path / "outside_victim"
    outside_target.mkdir()
    (outside_target / "keep.txt").write_text("important", encoding="utf-8")

    manager = WorkspaceManager(tmp_path / "ws_data")
    junc_ws = manager.workspaces_dir / "junc-ws"
    junc_ws.mkdir(parents=True, exist_ok=True)

    unlinked = []
    orig_unlink = Path.unlink

    def _fake_unlink(self, missing_ok=False):
        if self == junc_ws:
            unlinked.append(self)
            shutil.rmtree(self)
            return
        return orig_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr("codesage.workspace.is_link_or_junction", lambda p: p == junc_ws)
    monkeypatch.setattr(Path, "unlink", _fake_unlink)
    manager.delete_workspace("junc-ws")
    assert unlinked == [junc_ws]
    assert (outside_target / "keep.txt").exists()

    # 4. GraphBuilder ignores poisoned relative path escaping repo_root while indexing valid unit
    secret_outside = tmp_path / "outside_secret.py"
    secret_outside.write_text("import os\nclass EscapedSecret:\n    pass\n", encoding="utf-8")
    valid_repo = tmp_path / "graph_repo"
    valid_repo.mkdir()
    (valid_repo / "valid.py").write_text("class SafeClass:\n    pass\n", encoding="utf-8")

    builder = RepositoryGraphBuilder(repo_root=valid_repo)
    units = [
        {
            "unit_id": "valid.py:class:SafeClass:1_2",
            "repository_relative_path": "valid.py",
            "language": "python",
            "unit_type": "class",
            "symbol_name": "SafeClass",
            "source_text": "class SafeClass:\n    pass\n",
        },
        {
            "unit_id": "../outside_secret.py:class:EscapedSecret:1_3",
            "repository_relative_path": "../outside_secret.py",
            "language": "python",
            "unit_type": "class",
            "symbol_name": "EscapedSecret",
            "source_text": "",
        },
    ]
    graph = builder.build(units)
    assert "unit:valid.py:class:SafeClass:1_2" in graph.nodes
    assert all("os" not in e.target for e in graph.edges)


# ==============================================================================
# D-04: Resource Limits & Incremental Safeguards
# ==============================================================================


def test_d04_resource_limits_enforced_at_api_and_service_boundaries(isolated_api_state, tmp_path: Path):
    """Out-of-range max_files are explicitly rejected without silent clamping or corrupting existing indexes."""
    client, _ = isolated_api_state
    local_repo = tmp_path / "limit_repo"
    local_repo.mkdir()
    (local_repo / "one.py").write_text("def one(): return 1\n", encoding="utf-8")
    (local_repo / "two.py").write_text("def two(): return 2\n", encoding="utf-8")

    # API GitHub boundary: 0 and 5001 rejected with 422
    assert client.post(
        "/api/workspaces/github",
        json={"url": "https://github.com/org/lim", "max_files": 0},
    ).status_code == 422
    assert client.post(
        "/api/workspaces/github",
        json={"url": "https://github.com/org/lim", "max_files": 5001},
    ).status_code == 422

    # Register & index local workspace cleanly
    assert client.post("/api/workspaces", json={"id": "lim-ws", "repo_path": str(local_repo)}).status_code == 201
    ok_idx = client.post("/api/workspaces/lim-ws/index", json={"incremental": False})
    assert ok_idx.status_code == 200
    assert ok_idx.json()["unit_count"] == 2

    # API local index boundary: 20001 rejected cleanly with 422
    bad_api_idx = client.post("/api/workspaces/lim-ws/index", json={"max_files": 20001})
    assert bad_api_idx.status_code == 422

    # Service boundary: invalid max_files rejected directly and existing index remains intact
    with pytest.raises(WorkspaceError, match="20000"):
        state.workspace_manager.index_workspace("lim-ws", max_files=20001)
    with pytest.raises(WorkspaceError, match="20000"):
        state.workspace_manager.incremental_index("lim-ws", max_files=20001)

    # GitHub refresh rejects local-sized max_files (> 5000) cleanly without clamping
    gh_ws = state.workspace_manager.register_github_workspace("https://github.com/org/gh-lim")
    with pytest.raises(GithubIngestionError, match="5000"):
        state.workspace_manager.refresh_github_workspace(gh_ws.id, max_files=6000)
    assert client.post(f"/api/workspaces/{gh_ws.id}/refresh", json={"max_files": 6000}).status_code == 400

    # Incremental indexing with exceeded default cap preserves prior valid index
    (local_repo / "three.py").write_text("def three(): return 3\n", encoding="utf-8")
    with patch("codesage.workspace.MAX_LOCAL_FILES_LIMIT", 2):
        with pytest.raises(WorkspaceError, match="maximum limit"):
            state.workspace_manager.incremental_index("lim-ws")
    ws_after = state.workspace_manager.get_workspace("lim-ws")
    assert ws_after.metadata.status == "ready"
    assert ws_after.metadata.unit_count == 2


# ==============================================================================
# D-05: Canonical Code Unit Identifiers for Graph Lookup
# ==============================================================================


def test_d05_unit_details_normalized_lookup_matches_exact_graph_context(isolated_api_state):
    """Leading-slash and whitespace normalized unit_id queries return identical graph context."""
    client, _ = isolated_api_state
    search_resp = client.post("/api/search", json={"query": "PDF", "model": "tfidf", "top_k": 5})
    assert search_resp.status_code == 200
    results = search_resp.json()["results"]
    assert results
    uid = results[0]["unit_id"]

    exact_resp = client.get(f"/api/units/{uid}")
    assert exact_resp.status_code == 200
    exact_data = exact_resp.json()

    ws_resp = client.get(f"/api/units/ {uid} ")
    assert ws_resp.status_code == 200
    assert ws_resp.json()["graph_context"] == exact_data["graph_context"]

    slash_resp = client.get(f"/api/units/{'/' + uid}")
    assert slash_resp.status_code == 200
    assert slash_resp.json()["graph_context"] == exact_data["graph_context"]


# ==============================================================================
# D-06: Atomic Metadata Writes & EngineState Concurrency
# ==============================================================================


def test_d06_atomic_metadata_preserves_prior_file_and_survives_concurrent_readers(tmp_path: Path):
    """Atomic metadata write failure preserves previous valid JSON and concurrent readers see zero corruption."""
    manager = WorkspaceManager(tmp_path / "data")
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "mod.py").write_text("def x(): return 1\n", encoding="utf-8")
    ws = manager.register_workspace("atomic-ws", repo_dir)
    meta_file = ws.workspace_dir / "metadata.json"
    original_bytes = meta_file.read_bytes()

    # 1. Interrupted JSON serialization preserves previous valid metadata and cleans temp file
    with patch("codesage.path_safety.json.dump", side_effect=OSError("disk write error")):
        with pytest.raises(OSError):
            atomic_write_json(meta_file, {"corrupt": True})
    assert meta_file.read_bytes() == original_bytes
    assert not list(ws.workspace_dir.glob(".metadata_tmp_*"))

    # 2. Concurrent writers and readers see valid WorkspaceMetadata entries
    errors = []
    stop_event = threading.Event()

    def _reader():
        while not stop_event.is_set():
            try:
                items = manager.list_workspaces()
                assert any(w.id == "atomic-ws" for w in items)
            except Exception as err:
                errors.append(err)
                break

    def _writer():
        try:
            for i in range(25):
                ws.metadata.unit_count = i
                manager._save_metadata(ws)
        except Exception as err:
            errors.append(err)
        finally:
            stop_event.set()

    rt = threading.Thread(target=_reader)
    wt = threading.Thread(target=_writer)
    rt.start()
    wt.start()
    wt.join(timeout=10)
    stop_event.set()
    rt.join(timeout=10)
    assert errors == []


def test_d06_engine_state_per_workspace_locking_and_invalidation_generation(tmp_path: Path, monkeypatch):
    """Concurrent same-workspace loads build once; slow A doesn't block B; mid-load invalidation discards stale container."""
    data_dir = tmp_path / "state_data"
    manager = WorkspaceManager(data_dir)
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    repo_a.mkdir()
    repo_b.mkdir()
    (repo_a / "a.py").write_text("def a(): return 1\n", encoding="utf-8")
    (repo_b / "b.py").write_text("def b(): return 2\n", encoding="utf-8")
    manager.register_workspace("ws-a", repo_a)
    manager.register_workspace("ws-b", repo_b)
    manager.index_workspace("ws-a")
    manager.index_workspace("ws-b")

    orig_mgr = state.workspace_manager
    orig_containers = dict(state.containers)
    orig_neural = state.neural_available
    state.workspace_manager = manager
    state.containers.clear()
    state.neural_available = False

    try:
        # Pre-warm ws-b
        c_b = state.get_container("ws-b")
        assert c_b is not None

        a_entered = threading.Event()
        a_release = threading.Event()
        load_counts = {"ws-a": 0}
        orig_load = api_module.WorkspaceContainer.load

        def _controlled_load(self, neural_available: bool = True):
            if self.workspace.id == "ws-a":
                load_counts["ws-a"] += 1
                a_entered.set()
                a_release.wait(timeout=5)
            return orig_load(self, neural_available=neural_available)

        monkeypatch.setattr(api_module.WorkspaceContainer, "load", _controlled_load)

        holder = {}

        def _load_a_first():
            holder["first"] = state.get_container("ws-a")

        t_a1 = threading.Thread(target=_load_a_first)
        t_a1.start()
        assert a_entered.wait(timeout=5)

        # While ws-a is blocked loading, accessing cached ws-b succeeds immediately (no global deadlock)
        assert state.get_container("ws-b") is c_b

        # Invalidate ws-a mid-load so generation mismatches when t_a1 finishes first pass
        state.invalidate_container("ws-a")
        a_release.set()
        t_a1.join(timeout=10)

        # Generation mismatch forced reload -> 2 loads occurred, final container is cached
        assert load_counts["ws-a"] == 2
        assert state.get_container("ws-a") is holder["first"]

        # Alias invalidation ('docucharm' invalidates 'default')
        state.containers["default"] = c_b
        state.invalidate_container("docucharm")
        assert "default" not in state.containers
    finally:
        state.containers.clear()
        state.containers.update(orig_containers)
        state.workspace_manager = orig_mgr
        state.neural_available = orig_neural


# ==============================================================================
# D-07 & D-08: Error Sanitization, Safe Logging, Zero Deprecation Warnings
# ==============================================================================


def test_d07_d08_error_redaction_safe_logging_and_no_starlette_warnings(isolated_api_state, caplog):
    """Error messages redact paths/creds, unexpected failures avoid leaking raw details, and no Starlette deprecation warnings fire."""
    client, _ = isolated_api_state

    # 1. Path & credential sanitization helper
    raw = (
        r"Error reading C:\Users\alice\secret\repo.py and \\fileserver\share\priv "
        "and /private/var/folders/xx/repo and https://tok_user:supersecret@github.com/org/repo"
    )
    redacted = sanitize_error_message(raw)
    assert "alice" not in redacted
    assert "fileserver" not in redacted
    assert "/private/var" not in redacted
    assert "supersecret" not in redacted
    assert "[REDACTED_PATH]" in redacted
    assert "[REDACTED_CREDS]" in redacted

    # 2. Unexpected internal error returns generic 500 without leaking raw exception message
    with patch.object(state.workspace_manager, "register_workspace", side_effect=RuntimeError("db_secret_C:\\internal")):
        with caplog.at_level(logging.WARNING, logger="codesage.api"):
            r500 = client.post("/api/workspaces", json={"id": "err-ws", "repo_path": "/some/bad/path"})
        assert r500.status_code == 500
        assert "db_secret" not in r500.json()["detail"]
        assert "Unexpected internal error" in r500.json()["detail"]

    # 3. 413 & 422 handlers emit zero StarletteDeprecationWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        with patch("codesage.workspace.fetch_github_repository", side_effect=OversizedRepositoryError("too large")):
            assert client.post("/api/workspaces/github", json={"url": "https://github.com/o/r1"}).status_code == 413
        with patch("codesage.workspace.fetch_github_repository", side_effect=UnsafeRepositoryContentError("bad link")):
            assert client.post("/api/workspaces/github", json={"url": "https://github.com/o/r2"}).status_code == 422
    starlette_warns = [w for w in caught if "HTTP_413" in str(w.message) or "HTTP_422" in str(w.message)]
    assert starlette_warns == []


# ==============================================================================
# D-09: Workspace-Specific /api/models, /api/evaluations & /api/health Correctness
# ==============================================================================


def test_d09_workspace_specific_models_evaluations_and_health_responses(isolated_api_state, tmp_path: Path):
    """Non-default workspace_id validation returns 400/404 accurately and never mislabels canonical baseline data."""
    client, _ = isolated_api_state
    repo = tmp_path / "ws_repo"
    repo.mkdir()
    (repo / "util.py").write_text("def util(): return 1\n", encoding="utf-8")

    # 1. Default & 'docucharm' aliases remain valid
    assert client.get("/api/models").status_code == 200
    assert client.get("/api/models?workspace_id=docucharm").status_code == 200
    assert client.get("/api/evaluations").status_code == 200
    eval_doc = client.get("/api/evaluations?workspace_id=docucharm")
    assert eval_doc.status_code == 200
    assert eval_doc.json()["workspace_id"] == "default"

    # 2. Malformed -> 400, Nonexistent -> 404 on /api/models and /api/evaluations
    assert client.get("/api/models?workspace_id=../bad").status_code == 400
    assert client.get("/api/models?workspace_id=missing-ws").status_code == 404
    assert client.get("/api/evaluations?workspace_id=../bad").status_code == 400
    assert client.get("/api/evaluations?workspace_id=missing-ws").status_code == 404

    # 3. Health fallback stays 200 but accurately reports 'default' identity
    health_fallback = client.get("/api/health?workspace_id=missing-ws")
    assert health_fallback.status_code == 200
    assert health_fallback.json()["active_workspace"] == "default"

    # 4. Existing non-canonical workspace without experiments returns explicit None (no canonical substitution)
    assert client.post("/api/workspaces", json={"id": "eval-ws", "repo_path": str(repo)}).status_code == 201
    assert client.post("/api/workspaces/eval-ws/index", json={"incremental": False}).status_code == 200

    eval_ws = client.get("/api/evaluations?workspace_id=eval-ws")
    assert eval_ws.status_code == 200
    edata = eval_ws.json()
    assert edata["workspace_id"] == "eval-ws"
    assert edata["benchmark_comparison"] is None
    assert edata["study_results"] is None
    assert edata["graph_reranking_results"] is None
    assert edata["hybrid_fusion_results"] is None

    # 5. Workspace WITH own experiment file serves its own data
    ws_obj = state.workspace_manager.get_workspace("eval-ws")
    (ws_obj.workspace_dir / "experiments").mkdir(exist_ok=True)
    (ws_obj.workspace_dir / "experiments" / "benchmark_comparison.json").write_text(
        json.dumps({"custom_metric": 0.99}), encoding="utf-8"
    )
    eval_ws_custom = client.get("/api/evaluations?workspace_id=eval-ws")
    assert eval_ws_custom.status_code == 200
    assert eval_ws_custom.json()["benchmark_comparison"] == {"custom_metric": 0.99}
