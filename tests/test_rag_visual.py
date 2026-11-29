from __future__ import annotations

import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import rag_visual as rv  # noqa: E402


def hash_embed(texts) -> np.ndarray:
    """Offline stand-in for the real model: hashed bag of words."""
    texts = list(texts)
    out = np.zeros((len(texts), 256), dtype=np.float32)
    for i, text in enumerate(texts):
        for word in text.lower().split():
            out[i, int(hashlib.md5(word.strip(".,?!").encode()).hexdigest(), 16) % 256] += 1
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return out / norms


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(rv, "embed", hash_embed)
    monkeypatch.setattr(rv, "OUT_DIR", tmp_path / "visuals")
    return tmp_path / "visuals"


def test_the_space_has_a_point_per_document(offline: Path) -> None:
    doc_vecs, _, doc_xy = rv.build_space()
    assert doc_vecs.shape[0] == doc_xy.shape[0] == len(rv.CORPUS) == 19
    assert doc_xy.shape[1] == 2


def test_retrieval_ranks_by_similarity(offline: Path) -> None:
    doc_vecs, _, _ = rv.build_space()
    sims, order, _ = rv.retrieve(rv.CORPUS[5], doc_vecs)
    assert order[0] == 5  # a document is closest to itself
    assert np.all(np.diff(sims[order]) <= 0)


def test_main_without_show_saves_every_image_and_never_blocks(
    offline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def blocked() -> None:
        raise AssertionError("plt.show() would wait for a window to close")

    monkeypatch.setattr(plt, "show", blocked)
    rv.main(show=False)
    assert sorted(p.name for p in offline.glob("*.png")) == [
        f"rag_query_{i}.png" for i in range(1, 5)]


@pytest.mark.model
def test_what_the_example_queries_retrieve() -> None:
    """With the real model. Topics by index: space 0-3, cooking 4-7, music 8-11,
    machine learning 12-15, ocean 16-18."""
    doc_vecs, _, _ = rv.build_space()
    top3 = {q: rv.retrieve(q, doc_vecs)[1][:3].tolist() for q in rv.EXAMPLE_QUERIES}
    assert top3[rv.EXAMPLE_QUERIES[0]] == [12, 13, 15]  # all machine learning
    assert top3[rv.EXAMPLE_QUERIES[1]] == [7, 4, 6]  # all cooking
    assert top3[rv.EXAMPLE_QUERIES[3]] == [17, 16, 18]  # all ocean

    # The space question finds two space documents, then a machine-learning
    # one: top-k always returns k results, relevant or not. The low score is
    # the tell, and the README points it out.
    sims, order, _ = rv.retrieve(rv.EXAMPLE_QUERIES[2], doc_vecs)
    assert order[:3].tolist() == [1, 2, 15]
    assert sims[15] < 0.25
