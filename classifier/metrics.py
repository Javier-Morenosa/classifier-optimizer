"""
Métricas de clasificación compatibles con DSPy.

Cada métrica es una factory que devuelve una función (example, pred, trace) -> float.
El optimizador (MIPROv2/GEPA) maximiza ese float.

Métricas disponibles:
- accuracy: (TP+TN) / total. Simple, engañosa con desbalance.
- precision: TP / (TP+FP). Falsos positivos costosos.
- recall: TP / (TP+FN). Falsos negativos costosos.
- f1: 2*(P*R)/(P+R). Balance precision/recall.
- macro_f1: F1 por clase, promedio simple. Clases desbalanceadas.
- micro_f1: F1 global agregando TP/FP/FN. = accuracy en single-label.

La métrica define el problema: optimizar con recall produce un prompt
que prefiere falsos positivos sobre falsos negativos. Optimizar con
macro_f1 produce un prompt que trata las clases minoritarias con
el mismo peso que las mayoritarias.
"""

import dspy
from typing import Callable, List, Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
)


METRIC_NAMES = ["accuracy", "precision", "recall", "f1", "macro_f1", "micro_f1"]


def _get_labels(example) -> List[str]:
    """Extrae las etiquetas válidas del example o de un atributo global."""
    if hasattr(example, "all_labels"):
        return list(example.all_labels)
    if hasattr(example, "categories"):
        return list(example.categories)
    return []


def _compute_metric(metric_name: str, y_true, y_pred, labels=None) -> float:
    if metric_name == "accuracy":
        return float(accuracy_score(y_true, y_pred))
    elif metric_name == "precision":
        avg = "macro" if labels and len(labels) > 2 else "binary"
        pos_label = labels[1] if labels and len(labels) > 1 else 1
        return float(precision_score(y_true, y_pred, average=avg, labels=labels,
                                     pos_label=pos_label, zero_division=0))
    elif metric_name == "recall":
        avg = "macro" if labels and len(labels) > 2 else "binary"
        pos_label = labels[1] if labels and len(labels) > 1 else 1
        return float(recall_score(y_true, y_pred, average=avg, labels=labels,
                                  pos_label=pos_label, zero_division=0))
    elif metric_name == "f1":
        avg = "macro" if labels and len(labels) > 2 else "binary"
        pos_label = labels[1] if labels and len(labels) > 1 else 1
        return float(f1_score(y_true, y_pred, average=avg, labels=labels,
                              pos_label=pos_label, zero_division=0))
    elif metric_name == "macro_f1":
        return float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0))
    elif metric_name == "micro_f1":
        return float(f1_score(y_true, y_pred, average="micro", labels=labels, zero_division=0))
    else:
        raise ValueError(f"Unknown metric: {metric_name}. Available: {METRIC_NAMES}")


def metric_factory(metric_name: str = "f1", labels: Optional[List[str]] = None) -> Callable:
    """Factory para métrica compatible con MIPROv2. Devuelve (example, pred, trace) -> float."""
    def metric(example, pred, trace=None):
        lbls = labels or _get_labels(example)
        return _compute_metric(metric_name, [example.gold_label], [pred.predicted_label], lbls)
    return metric


def metric_with_feedback_factory(metric_name: str = "f1", labels: Optional[List[str]] = None) -> Callable:
    """Factory para métrica con feedback textual. Compatible con GEPA.
    
    Devuelve dspy.Prediction(score, feedback). El feedback describe qué salió bien/mal,
    qué etiqueta era correcta, y qué se predijo. GEPA usa este feedback para reflexionar.
    """
    def metric(example, pred, trace=None, pred_name=None, pred_trace=None, program_trace=None):
        lbls = labels or _get_labels(example)
        score = _compute_metric(metric_name, [example.gold_label], [pred.predicted_label], lbls)
        
        correct = (example.gold_label == pred.predicted_label)
        parts = []
        
        if correct:
            parts.append(f"Correctly classified as '{pred.predicted_label}'.")
        else:
            parts.append(
                f"MISCLASSIFICATION: predicted '{pred.predicted_label}' "
                f"but gold label was '{example.gold_label}'."
            )
            if hasattr(example, "text"):
                parts.append(f"Input: '{str(example.text)[:200]}'.")
                parts.append(
                    f"Consider what features indicate '{example.gold_label}' "
                    f"vs '{pred.predicted_label}'."
                )
            if hasattr(pred, "reasoning") and pred.reasoning:
                parts.append(f"Model reasoning: '{pred.reasoning[:150]}'.")
        
        parts.append(f"Score ({metric_name}): {score:.4f}.")
        return dspy.Prediction(score=score, feedback=" ".join(parts))
    
    return metric


# Métricas pre-construidas para uso directo
def accuracy_metric(example, pred, trace=None):
    return float(accuracy_score([example.gold_label], [pred.predicted_label]))

def f1_metric(example, pred, trace=None):
    labels = _get_labels(example)
    avg = "macro" if labels and len(labels) > 2 else "binary"
    return float(f1_score([example.gold_label], [pred.predicted_label], average=avg, labels=labels, zero_division=0))

def macro_f1_metric(example, pred, trace=None):
    labels = _get_labels(example)
    return float(f1_score([example.gold_label], [pred.predicted_label], average="macro", labels=labels, zero_division=0))

def precision_metric(example, pred, trace=None):
    labels = _get_labels(example)
    avg = "macro" if labels and len(labels) > 2 else "binary"
    return float(precision_score([example.gold_label], [pred.predicted_label], average=avg, labels=labels, zero_division=0))

def recall_metric(example, pred, trace=None):
    labels = _get_labels(example)
    avg = "macro" if labels and len(labels) > 2 else "binary"
    return float(recall_score([example.gold_label], [pred.predicted_label], average=avg, labels=labels, zero_division=0))


def compute_all_metrics(y_true: List[str], y_pred: List[str], labels: List[str]) -> dict:
    """Computa todas las métricas sobre un conjunto de predicciones."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", labels=labels, zero_division=0)),
    }


def get_confusion_matrix(y_true: List[str], y_pred: List[str], labels: List[str]):
    """Devuelve la matriz de confusión."""
    return confusion_matrix(y_true, y_pred, labels=labels)