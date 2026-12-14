"""Shared test infrastructure and deterministic offline encoder doubles for CodeSage."""

import hashlib
import re
from typing import Any, List, Sequence, Union

import numpy as np
import pytest


def _extract_deterministic_features(text: str) -> List[str]:
    """Extract stable lowercased word, snake/camel subtoken, and character-trigram features."""
    raw_tokens = re.findall(r"[A-Za-z0-9_]+", text)
    features: List[str] = []
    for tok in raw_tokens:
        lower = tok.lower()
        features.append(f"tok:{lower}")
        # Split camelCase and snake_case identifiers into stable subtokens
        parts = [p.lower() for p in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|[0-9]+", tok)]
        for part in parts:
            if len(part) >= 2:
                features.append(f"sub:{part}")
        if len(lower) >= 3:
            for i in range(len(lower) - 2):
                features.append(f"c3:{lower[i:i + 3]}")
    return features


class DeterministicFakeEncoder:
    """Deterministic SentenceTransformer-compatible test double using BLAKE2b feature hashing.

    Uses hashlib.blake2b (never Python's randomized built-in hash()) so embeddings are
    100% reproducible across processes and runs, match target embedding dimensions, and
    preserve token/subword cosine alignment for offline unit and API testing.
    """

    def __init__(self, embedding_dim: int, max_seq_length: int = 256) -> None:
        self.embedding_dim = embedding_dim
        self.max_seq_length = max_seq_length
        self.calls: int = 0

    def _encode_one(self, text: str, normalize_embeddings: bool) -> np.ndarray:
        vec = np.zeros(self.embedding_dim, dtype=np.float32)
        features = _extract_deterministic_features(text)
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little", signed=False)
            idx1 = val % self.embedding_dim
            idx2 = (val // self.embedding_dim) % self.embedding_dim
            sign1 = 1.0 if ((val >> 60) & 1) == 0 else -1.0
            sign2 = 1.0 if ((val >> 61) & 1) == 0 else -1.0
            vec[idx1] += sign1
            vec[idx2] += 0.5 * sign2

        if normalize_embeddings:
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec = vec / norm
            else:
                vec[0] = 1.0
        return vec.astype(np.float32)

    def encode(
        self,
        sentences: Union[str, Sequence[str]],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        **kwargs: Any,
    ) -> np.ndarray:
        del batch_size, show_progress_bar, convert_to_numpy, kwargs
        self.calls += 1

        if isinstance(sentences, str):
            return self._encode_one(sentences, normalize_embeddings=normalize_embeddings)

        batch = list(sentences)
        if not batch:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        rows = [self._encode_one(s, normalize_embeddings=normalize_embeddings) for s in batch]
        return np.vstack(rows).astype(np.float32)


@pytest.fixture
def fake_semantic_encoder() -> DeterministicFakeEncoder:
    """Return a deterministic 384-d encoder double matching all-MiniLM-L6-v2 shape."""
    return DeterministicFakeEncoder(embedding_dim=384, max_seq_length=256)


@pytest.fixture
def fake_code_encoder() -> DeterministicFakeEncoder:
    """Return a deterministic 768-d encoder double matching st-codesearch-distilroberta-base shape."""
    return DeterministicFakeEncoder(embedding_dim=768, max_seq_length=512)


@pytest.fixture
def mock_semantic_model(monkeypatch: pytest.MonkeyPatch, fake_semantic_encoder: DeterministicFakeEncoder):
    """Patch SemanticRetriever._get_model boundary with a deterministic offline encoder double."""
    from codesage.semantic import SemanticRetriever

    def _fake_get_model(self):
        fake_semantic_encoder.max_seq_length = self.config.max_seq_length
        self._model = fake_semantic_encoder
        return self._model

    monkeypatch.setattr(SemanticRetriever, "_get_model", _fake_get_model)
    return fake_semantic_encoder


@pytest.fixture
def mock_code_model(monkeypatch: pytest.MonkeyPatch, fake_code_encoder: DeterministicFakeEncoder):
    """Patch CodeTransformerRetriever._get_model boundary with a deterministic offline encoder double."""
    from codesage.code_semantic import CodeTransformerRetriever

    def _fake_get_model(self):
        fake_code_encoder.max_seq_length = self.config.max_seq_length
        self._model = fake_code_encoder
        return self._model

    monkeypatch.setattr(CodeTransformerRetriever, "_get_model", _fake_get_model)
    return fake_code_encoder
