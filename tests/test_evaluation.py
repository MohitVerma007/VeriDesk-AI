from eval.metrics import hit_at_k, recall_at_k


def test_recall_and_hit_at_k_use_document_level_sources_with_multiple_expected_docs() -> None:
    expected = ["returns_policy.md", "refunds.md"]
    ranked_chunks = [
        {"source": "returns_policy.md"},
        {"source": "returns_policy.md"},
        {"source": "shipping.md"},
        {"source": "refunds.md"},
    ]

    assert recall_at_k(expected, ranked_chunks, 3) == 0.5
    assert hit_at_k(expected, ranked_chunks, 3) == 1.0
    assert recall_at_k(expected, ranked_chunks, 4) == 1.0
    assert hit_at_k(["warranty.md"], ranked_chunks, 4) == 0.0
