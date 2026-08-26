from .signatures import TextClassifier
from .signatures_multilabel import MultiLabelClassifier
from .module import ClassifierProgram
from .module_multilabel import MultiLabelProgram
from .metrics import (
    accuracy_metric, f1_metric, macro_f1_metric, precision_metric, recall_metric,
    metric_factory, metric_with_feedback_factory,
)
from .metrics_multilabel import (
    multilabel_metric_factory, multilabel_metric_with_feedback_factory,
    compute_all_multilabel_metrics, MULTILABEL_METRIC_NAMES,
)
from .dataset import load_classification_dataset, build_dspy_examples
from .dataset_multilabel import load_multilabel_dataset, build_multilabel_examples
from .optimize import optimize_with_mipro, optimize_with_gepa
from .optimize_multilabel import optimize_multilabel_mipro, optimize_multilabel_gepa
from .evaluate import (
    evaluate_classifier, compare_metric_optimizations,
    print_eval_results, save_eval_results,
)
from .evaluate_multilabel import (
    evaluate_multilabel, print_multilabel_results, save_multilabel_results,
)

__all__ = [
    # Single-label
    "TextClassifier", "ClassifierProgram",
    "accuracy_metric", "f1_metric", "macro_f1_metric", "precision_metric", "recall_metric",
    "metric_factory", "metric_with_feedback_factory",
    "load_classification_dataset", "build_dspy_examples",
    "optimize_with_mipro", "optimize_with_gepa",
    "evaluate_classifier", "compare_metric_optimizations",
    "print_eval_results", "save_eval_results",
    # Multilabel
    "MultiLabelClassifier", "MultiLabelProgram",
    "multilabel_metric_factory", "multilabel_metric_with_feedback_factory",
    "compute_all_multilabel_metrics", "MULTILABEL_METRIC_NAMES",
    "load_multilabel_dataset", "build_multilabel_examples",
    "optimize_multilabel_mipro", "optimize_multilabel_gepa",
    "evaluate_multilabel", "print_multilabel_results", "save_multilabel_results",
]