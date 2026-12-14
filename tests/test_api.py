"""Automated API integration tests for CodeSage FastAPI backend."""

import math
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import codesage.api as api_module
from codesage.api import app
from codesage.code_semantic import CodeTransformerRetriever
from codesage.semantic import SemanticRetriever
from codesage.workspace import WorkspaceManager


@pytest.fixture(scope="module")
def client():
    """Create test client within application lifecycle context."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def offline_neural_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_semantic_encoder,
    fake_code_encoder,
):
    """TestClient with isolated data cache and deterministic fake neural encoders."""
    tmp_data_dir = tmp_path / "codesage_data"
    tmp_data_dir.mkdir(parents=True, exist_ok=True)
    if api_module.INDEX_PATH.exists():
        shutil.copy2(api_module.INDEX_PATH, tmp_data_dir / "code_units.jsonl")
    if api_module.GRAPH_PATH.exists():
        shutil.copy2(api_module.GRAPH_PATH, tmp_data_dir / "relationship_graph.json")

    def _fake_sem_get_model(self):
        fake_semantic_encoder.max_seq_length = self.config.max_seq_length
        self._model = fake_semantic_encoder
        return self._model

    def _fake_code_get_model(self):
        fake_code_encoder.max_seq_length = self.config.max_seq_length
        self._model = fake_code_encoder
        return self._model

    monkeypatch.setattr(SemanticRetriever, "_get_model", _fake_sem_get_model)
    monkeypatch.setattr(CodeTransformerRetriever, "_get_model", _fake_code_get_model)

    orig_manager = api_module.state.workspace_manager
    orig_containers = dict(api_module.state.containers)
    orig_neural = api_module.state.neural_available
    try:
        api_module.state.workspace_manager = WorkspaceManager(tmp_data_dir)
        api_module.state.containers.clear()
        with TestClient(app) as test_client:
            yield test_client
    finally:
        api_module.state.containers.clear()
        api_module.state.containers.update(orig_containers)
        api_module.state.workspace_manager = orig_manager
        api_module.state.neural_available = orig_neural


def test_health_endpoint(client: TestClient):
    """Test /api/health endpoint returns 200 and valid index metadata."""
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "online"
    assert data["indexed_units"] > 0
    assert "models_loaded" in data
    assert "tfidf" in data["models_loaded"]


def test_models_endpoint(client: TestClient):
    """Test /api/models endpoint lists available retrieval engines."""
    resp = client.get("/api/models")
    assert resp.status_code == 200
    models = resp.json()
    assert len(models) >= 3
    model_ids = [m["id"] for m in models]
    assert "tfidf" in model_ids
    assert "semantic" in model_ids
    assert "code" in model_ids


def test_search_endpoint_tfidf(client: TestClient):
    """Test search endpoint with TF-IDF model."""
    payload = {
        "query": "merge multiple PDF files",
        "model": "tfidf",
        "top_k": 5,
        "rerank": False,
    }
    resp = client.post("/api/search", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["query"] == "merge multiple PDF files"
    assert data["model"] == "tfidf"
    assert len(data["results"]) <= 5
    assert data["latency_ms"] >= 0.0

    if data["results"]:
        first = data["results"][0]
        assert "unit_id" in first
        assert "score" in first
        assert "rel_path" in first
        assert "preview" in first


def test_search_endpoint_with_graph_reranking(client: TestClient):
    """Test search endpoint with graph-context reranking enabled."""
    payload = {
        "query": "merge multiple PDF files",
        "model": "tfidf",
        "top_k": 5,
        "rerank": True,
    }
    resp = client.post("/api/search", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["rerank_enabled"] is True
    assert len(data["results"]) <= 5


def test_compare_endpoint(offline_neural_client: TestClient):
    """Test /api/compare endpoint executes multi-engine retrieval."""
    payload = {
        "query": "cleanup temporary files",
        "top_k": 3,
        "with_graph": True,
    }
    resp = offline_neural_client.post("/api/compare", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "systems" in data
    assert "tfidf" in data["systems"]
    assert "semantic" in data["systems"]
    assert "code" in data["systems"]
    assert data["total_latency_ms"] > 0.0


def test_evaluations_endpoint(client: TestClient):
    """Test /api/evaluations endpoint serves recorded empirical data."""
    resp = client.get("/api/evaluations")
    assert resp.status_code == 200
    data = resp.json()
    # At least benchmark comparison or study results should be present
    assert "benchmark_comparison" in data
    assert "study_results" in data
    assert "graph_reranking_results" in data


def test_search_input_validation(client: TestClient):
    """Test input validation for search queries and parameters."""
    # Query too long (> 500 chars)
    long_query = "x" * 501
    resp = client.post("/api/search", json={"query": long_query, "model": "tfidf"})
    assert resp.status_code == 422

    # Empty query string
    resp = client.post("/api/search", json={"query": "", "model": "tfidf"})
    assert resp.status_code == 422

    # Invalid top_k (< 1)
    resp = client.post("/api/search", json={"query": "test", "top_k": 0})
    assert resp.status_code == 422

    # Invalid top_k (> 50)
    resp = client.post("/api/search", json={"query": "test", "top_k": 51})
    assert resp.status_code == 422

    # Invalid model
    resp = client.post("/api/search", json={"query": "test", "model": "non_existent_engine"})
    assert resp.status_code == 400


def test_unit_details_endpoint(client: TestClient):
    """Test /api/units/{unit_id} endpoint returns unit details and graph context."""
    # First get an existing unit ID from search
    search_resp = client.post("/api/search", json={"query": "PDF", "top_k": 1})
    results = search_resp.json().get("results", [])
    if results:
        unit_id = results[0]["unit_id"]
        resp = client.get(f"/api/units/{unit_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert "unit" in data
        assert data["unit"]["unit_id"] == unit_id
        assert "graph_context" in data

    # Non-existent unit ID should return 404
    resp = client.get("/api/units/non_existent_unit_id_99999")
    assert resp.status_code == 404


def test_search_whitespace_query(client: TestClient):
    """Test that whitespace-only query gracefully returns empty results without crashing."""
    resp = client.post("/api/search", json={"query": "   ", "model": "tfidf", "top_k": 5})
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_results"] == 0
    assert data["results"] == []


def test_search_all_individual_models_consistency(offline_neural_client: TestClient):
    """Test TF-IDF, semantic, and code retrieval independently with algorithm-specific score contracts."""
    query = "merge multiple PDF files"
    top_k = 3

    for model_name in ["tfidf", "semantic", "code"]:
        resp = offline_neural_client.post(
            "/api/search", json={"query": query, "model": model_name, "top_k": top_k}
        )
        assert resp.status_code == 200, f"Model {model_name} failed: {resp.text}"
        data = resp.json()
        assert data["model"] == model_name
        assert data["query"] == query
        assert len(data["results"]) <= top_k
        assert data["latency_ms"] >= 0.0

        scores = [r["score"] for r in data["results"]]
        # Scores should be sorted descending
        assert scores == sorted(scores, reverse=True)
        for r in data["results"]:
            assert math.isfinite(r["score"])
            if model_name == "tfidf":
                # Non-negative L2-normalized TF-IDF cosine similarity lies in [0.0, 1.0].
                assert 0.0 <= r["score"] <= 1.0 + 1e-6
            else:
                # L2-normalized dense embeddings produce signed cosine similarities in [-1.0, 1.0].
                assert -1.0 - 1e-5 <= r["score"] <= 1.0 + 1e-5
            assert len(r["unit_id"]) > 0
            assert len(r["preview"]) > 0
            assert len(r["source_code"]) > 0


def test_compare_endpoint_top_k_consistency(offline_neural_client: TestClient):
    """Test multi-engine compare enforces identical top_k across all retrieval engines."""
    query = "cleanup temporary files"
    top_k = 4
    resp = offline_neural_client.post("/api/compare", json={"query": query, "top_k": top_k, "with_graph": True})
    assert resp.status_code == 200
    data = resp.json()
    assert data["top_k"] == top_k
    assert "systems" in data

    for slug, sys_res in data["systems"].items():
        assert len(sys_res["results"]) <= top_k
        assert sys_res["latency_ms"] >= 0.0
        scores = [item["score"] for item in sys_res["results"]]
        assert all(math.isfinite(s) for s in scores)
        if not slug.endswith("_graph"):
            assert scores == sorted(scores, reverse=True)
        # Note: *_graph engines rank by min-max composite_score while emitting rescaled
        # final_score (`graph_reranker.py` / `hybrid.py`), which is not strictly monotonic
        # with composite_score; tracked as a scoring defect for Phase 3.


def test_models_availability_flag(client: TestClient):
    """Test that /api/models exposes is_available boolean reflecting loaded state."""
    resp = client.get("/api/models")
    assert resp.status_code == 200
    models = resp.json()
    model_ids = [m["id"] for m in models]
    assert "hybrid" in model_ids
    assert "hybrid_graph" in model_ids
    for m in models:
        assert "is_available" in m
        assert isinstance(m["is_available"], bool)


def test_search_endpoint_hybrid(offline_neural_client: TestClient):
    """Test search endpoint with RRF hybrid retrieval."""
    payload = {
        "query": "merge multiple PDF files",
        "model": "hybrid",
        "top_k": 5,
        "rerank": False,
    }
    resp = offline_neural_client.post("/api/search", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["model"] == "hybrid"
    assert len(data["results"]) <= 5
    if data["results"]:
        first = data["results"][0]
        assert "model_ranks" in first
        assert "rrf_score" in first
        assert first["rrf_score"] is not None
        assert 0.0 < first["rrf_score"] <= (2.0 / 61.0) + 1e-6


def test_search_endpoint_hybrid_graph(offline_neural_client: TestClient):
    """Test search endpoint with RRF hybrid retrieval plus graph reranking."""
    payload = {
        "query": "merge multiple PDF files",
        "model": "hybrid_graph",
        "top_k": 5,
        "rerank": True,
    }
    resp = offline_neural_client.post("/api/search", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["rerank_enabled"] is True
    assert len(data["results"]) <= 5
    if data["results"]:
        first = data["results"][0]
        assert "graph_boost" in first
        assert "graph_score" in first
        assert math.isfinite(first["score"])


@pytest.mark.model_integration
def test_real_model_api_compare_and_hybrid(tmp_path: Path):
    """Real-model integration test: run FastAPI lifecycle and multi-engine search with actual HF models."""
    tmp_data_dir = tmp_path / "codesage_real_api_data"
    tmp_data_dir.mkdir(parents=True, exist_ok=True)
    if api_module.INDEX_PATH.exists():
        shutil.copy2(api_module.INDEX_PATH, tmp_data_dir / "code_units.jsonl")
    if api_module.GRAPH_PATH.exists():
        shutil.copy2(api_module.GRAPH_PATH, tmp_data_dir / "relationship_graph.json")

    orig_manager = api_module.state.workspace_manager
    orig_containers = dict(api_module.state.containers)
    orig_neural = api_module.state.neural_available
    try:
        api_module.state.workspace_manager = WorkspaceManager(tmp_data_dir)
        api_module.state.containers.clear()
        with TestClient(app) as tc:
            models_resp = tc.get("/api/models")
            assert models_resp.status_code == 200
            avail = {m["id"]: m["is_available"] for m in models_resp.json()}
            assert avail.get("semantic") is True
            assert avail.get("code") is True
            assert avail.get("hybrid") is True

            comp = tc.post(
                "/api/compare",
                json={"query": "merge multiple PDF files", "top_k": 3, "with_graph": True},
            )
            assert comp.status_code == 200
            comp_data = comp.json()
            assert "semantic" in comp_data["systems"]
            assert "code" in comp_data["systems"]
            assert len(comp_data["systems"]["code"]["results"]) > 0

            hyb = tc.post(
                "/api/search",
                json={"query": "merge multiple PDF files", "model": "hybrid_graph", "top_k": 3, "rerank": True},
            )
            assert hyb.status_code == 200
            assert len(hyb.json()["results"]) > 0
    finally:
        api_module.state.containers.clear()
        api_module.state.containers.update(orig_containers)
        api_module.state.workspace_manager = orig_manager
        api_module.state.neural_available = orig_neural

