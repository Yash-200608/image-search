import numpy as np
import pytest

from imagesearch.evaluate import evaluate, report

VECTORS = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32)
LABELS = [frozenset({1, 2}), frozenset({1}), frozenset({2})]


def test_query_excluded_from_own_results():
    result = evaluate(VECTORS[:2], [frozenset({1}), frozenset({2})], ks=(1,))
    assert result["precision"][1] == 0.0


def test_metrics_on_three_image_hand_case():
    result = evaluate(VECTORS, LABELS, ks=(1, 2))
    assert result["precision"][1] == pytest.approx(2 / 3)
    assert result["precision"][2] == pytest.approx((1.0 + 0.5 + 0.5) / 3)
    assert result["ndcg"][1] == pytest.approx((1.0 + 1.0 + 0.0) / 3)


def test_unlabelled_queries_skipped_and_counted():
    result = evaluate(VECTORS, [frozenset({1}), frozenset({1}), frozenset()], ks=(1,))
    assert (result["queries"], result["skipped_unlabelled"]) == (2, 1)


def test_report_has_both_person_settings_and_random_baseline():
    text = report(VECTORS, LABELS, {1: "person", 2: "dog"}, (1,), 13)
    assert "without person" in text and "| random |" in text
