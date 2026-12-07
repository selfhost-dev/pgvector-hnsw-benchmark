import numpy as np

from common import percentile_ms, recall_at_k, top_k_cosine


def test_recall_counts_overlap_with_true_top_k():
    assert recall_at_k([1, 2, 3], [3, 2, 9], k=3) == 2 / 3


def test_recall_with_fewer_rows_than_k_counts_missing_rows_as_misses():
    assert recall_at_k([5], [5, 6, 7, 8], k=4) == 0.25


def test_recall_ignores_rows_past_k():
    assert recall_at_k([9, 9, 1], [1, 2], k=2) == 0.0


def test_percentile_is_in_milliseconds():
    assert percentile_ms([0.001, 0.002, 0.003], 50) == 2.0


def test_top_k_cosine_orders_by_cosine_distance_and_returns_ids():
    base = np.array([[1, 0], [0, 1], [1, 1], [-1, 0]], dtype=np.float32)
    ids = np.array([10, 20, 30, 40])
    query = np.array([[1, 0.1]], dtype=np.float32)
    assert top_k_cosine(query, base, ids, k=2).tolist() == [[10, 30]]


def test_top_k_cosine_merges_chunks():
    rng = np.random.default_rng(1)
    base = rng.standard_normal((50, 8)).astype(np.float32)
    ids = np.arange(100, 150)
    query = rng.standard_normal((3, 8)).astype(np.float32)
    whole = top_k_cosine(query, base, ids, k=5, chunk=1000)
    chunked = top_k_cosine(query, base, ids, k=5, chunk=7)
    assert whole.tolist() == chunked.tolist()
