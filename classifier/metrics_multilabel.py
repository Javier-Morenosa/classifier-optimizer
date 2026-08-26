"""
Métricas multilabel compatibles con DSPy.

En multilabel cada ejemplo puede tener 0..N etiquetas. Las métricas
son distintas a single-label:

- subset_accuracy: 1 si el set predicho == set real, 0 si no. Muy exigente.
- hamming_accuracy: fracción de etiquetas correctas (positivas y negativas).
- micro_f1: agrega TP/FP/FN sobre todas las etiquetas. Domina la frecuencia.
- macro_f1: F1 por etiqueta, promedio simple. Trata etiquetas raras igual que frecuentes.
- precision@k / recall@k: top-k evalúa solo las k etiquetas más confiables.
- one_error: si la etiqueta con mayor score está en el set real. Como MRR para multilabel.

La métrica define el comportamiento del prompt optimizado:
- subset_accuracy produce prompts conservadores (preferible no predecir que predecir mal).
- micro_f1 produce prompts que optimizan etiquetas frecuentes.
- macro_f1 produce prompts que no ignoran etiquetas raras.
"""

import dspy
import numpy as np
from typing import Callable, List, Optional, Set
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    multilabel_confusion_matrix,
)


MULTILABEL_METRIC_NAMES = [
    "subset_accuracy", "hamming_accuracy", "micro_f1", "macro_f1",
    "micro_precision", "micro_recall", "one_error",
]


def _to_binary_sets(pred_labels: List[str], gold_labels: List[str], all_labels: List[str]):
    """Convierte listas de etiquetas a vectores binarios para sklearn."""
    label_to_idx = {l: i for i, l in enumerate(all_labels)}
    y_pred = [0] * len(all_labels)
    y_true = [0] * len(all_labels)
    for l in pred_labels:
        if l in label_to_idx:
            y_pred[label_to_idx[l]] = 1
    for l in gold_labels:
        if l in label_to_idx:
            y_true[label_to_idx[l]] = 1
    return y_true, y_pred


def _compute_multilabel_metric(metric_name: str, y_true: list, y_pred: list) -> float:
    """y_true, y_pred son vectores binarios de len(all_labels)."""
    if metric_name == "subset_accuracy":
        return 1.0 if y_true == y_pred else 0.0
    
    elif metric_name == "hamming_accuracy":
        # Fracción de etiquetas correctas (positivas y negativas)
        correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
        return correct / len(y_true) if y_true else 0.0
    
    elif metric_name == "micro_f1":
        return float(f1_score([y_true], [y_pred], average="micro", zero_division=0))
    
    elif metric_name == "macro_f1":
        return float(f1_score([y_true], [y_pred], average="macro", zero_division=0))
    
    elif metric_name == "micro_precision":
        return float(precision_score([y_true], [y_pred], average="micro", zero_division=0))
    
    elif metric_name == "micro_recall":
        return float(recall_score([y_true], [y_pred], average="micro", zero_division=0))
    
    elif metric_name == "one_error":
        # Si la primera etiqueta predicha está en el gold set
        # Para un solo ejemplo: si hay predicciones y la primera es correcta
        pred_indices = [i for i, v in enumerate(y_pred) if v == 1]
        if not pred_indices:
            return 0.0
        first_pred = pred_indices[0]
        return 1.0 if y_true[first_pred] == 1 else 0.0
    
    else:
        raise ValueError(f"Unknown metric: {metric_name}. Available: {MULTILABEL_METRIC_NAMES}")


def multilabel_metric_factory(metric_name: str = "micro_f1", labels: Optional[List[str]] = None) -> Callable:
    """Factory para métrica multilabel compatible con MIPROv2."""
    def metric(example, pred, trace=None):
        all_labels = labels or list(getattr(example, "all_labels", []))
        y_true, y_pred = _to_binary_sets(pred.predicted_labels, example.gold_labels, all_labels)
        return _compute_multilabel_metric(metric_name, y_true, y_pred)
    return metric


def multilabel_metric_with_feedback_factory(metric_name: str = "micro_f1", labels: Optional[List[str]] = None) -> Callable:
    """Factory para métrica multilabel con feedback textual. Compatible con GEPA."""
    def metric(example, pred, trace=None, pred_name=None, pred_trace=None, program_trace=None):
        all_labels = labels or list(getattr(example, "all_labels", []))
        y_true, y_pred = _to_binary_sets(pred.predicted_labels, example.gold_labels, all_labels)
        score = _compute_multilabel_metric(metric_name, y_true, y_pred)
        
        pred_set = set(pred.predicted_labels)
        gold_set = set(example.gold_labels)
        
        correct = pred_set & gold_set
        missed = gold_set - pred_set
        extra = pred_set - gold_set
        
        parts = []
        if correct:
            parts.append(f"Correctly predicted {len(correct)} label(s): {sorted(correct)}.")
        if missed:
            parts.append(f"Missed {len(missed)} label(s): {sorted(missed)} — these should have been predicted.")
        if extra:
            parts.append(f"Predicted {len(extra)} incorrect label(s): {sorted(extra)} — these should NOT have been predicted.")
        if not correct and not missed and not extra:
            parts.append("Correctly predicted no labels (empty set).")
        
        if hasattr(example, "text"):
            parts.append(f"Input: '{str(example.text)[:150]}'.")
        
        parts.append(f"Score ({metric_name}): {score:.4f}.")
        return dspy.Prediction(score=score, feedback=" ".join(parts))
    
    return metric


def compute_all_multilabel_metrics(
    y_true_list: List[List[str]],
    y_pred_list: List[List[str]],
    all_labels: List[str],
) -> dict:
    """Computa todas las métricas multilabel sobre un conjunto de predicciones."""
    # Convertir a matrices binarias
    label_to_idx = {l: i for i, l in enumerate(all_labels)}
    n = len(all_labels)
    
    Y_true = []
    Y_pred = []
    for gold, pred in zip(y_true_list, y_pred_list):
        yt = [0] * n
        yp = [0] * n
        for l in gold:
            if l in label_to_idx:
                yt[label_to_idx[l]] = 1
        for l in pred:
            if l in label_to_idx:
                yp[label_to_idx[l]] = 1
        Y_true.append(yt)
        Y_pred.append(yp)
    
    results = {}
    
    # Subset accuracy
    results["subset_accuracy"] = float(np.mean([
        1.0 if yt == yp else 0.0 for yt, yp in zip(Y_true, Y_pred)
    ]))
    
    # Hamming accuracy
    results["hamming_accuracy"] = float(np.mean([
        sum(1 for t, p in zip(yt, yp) if t == p) / n
        for yt, yp in zip(Y_true, Y_pred)
    ]))
    
    # Micro y macro
    results["micro_f1"] = float(f1_score(Y_true, Y_pred, average="micro", zero_division=0))
    results["macro_f1"] = float(f1_score(Y_true, Y_pred, average="macro", zero_division=0))
    results["micro_precision"] = float(precision_score(Y_true, Y_pred, average="micro", zero_division=0))
    results["micro_recall"] = float(recall_score(Y_true, Y_pred, average="micro", zero_division=0))
    
    # One error
    one_errors = []
    for yt, yp in zip(Y_true, Y_pred):
        pred_indices = [i for i, v in enumerate(yp) if v == 1]
        if pred_indices:
            one_errors.append(1.0 if yt[pred_indices[0]] == 1 else 0.0)
        else:
            one_errors.append(0.0)
    results["one_error"] = float(np.mean(one_errors))
    
    # Per-label stats
    results["per_label"] = {}
    for label, idx in label_to_idx.items():
        tp = sum(1 for yt, yp in zip(Y_true, Y_pred) if yt[idx] == 1 and yp[idx] == 1)
        fp = sum(1 for yt, yp in zip(Y_true, Y_pred) if yt[idx] == 0 and yp[idx] == 1)
        fn = sum(1 for yt, yp in zip(Y_true, Y_pred) if yt[idx] == 1 and yp[idx] == 0)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        results["per_label"][label] = {
            "precision": precision, "recall": recall, "f1": f1,
            "support": tp + fn,
        }
    
    return results