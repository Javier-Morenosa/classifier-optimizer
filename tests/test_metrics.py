from types import SimpleNamespace

from classifier.metrics import _compute_metric, compute_all_metrics, metric_factory


def test_compute_metric_handles_binary_labels():
    y_true = ["positive", "negative", "positive"]
    y_pred = ["positive", "positive", "positive"]
    labels = ["negative", "positive"]
    assert _compute_metric("accuracy", y_true, y_pred) == 2 / 3
    assert _compute_metric("recall", y_true, y_pred, labels) == 1.0
    assert _compute_metric("precision", y_true, y_pred, labels) == 2 / 3


def test_metric_factory_uses_example_labels():
    metric = metric_factory("accuracy", labels=["positive", "negative"])
    example = SimpleNamespace(gold_label="positive")
    prediction = SimpleNamespace(predicted_label="positive")
    assert metric(example, prediction) == 1.0


def test_compute_all_metrics_returns_expected_keys():
    scores = compute_all_metrics(
        ["a", "b", "a"],
        ["a", "a", "a"],
        labels=["a", "b"],
    )
    assert set(scores) == {"accuracy", "precision", "recall", "f1", "macro_f1", "micro_f1"}
    assert scores["accuracy"] == 2 / 3