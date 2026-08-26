"""Evaluación del clasificador y comparación multi-métrica."""

import json
import time
from typing import List, Dict, Optional
from pathlib import Path
from collections import Counter

import dspy
from tqdm import tqdm
from sklearn.metrics import classification_report

from .module import ClassifierProgram
from .metrics import compute_all_metrics, get_confusion_matrix


def evaluate_classifier(
    program: ClassifierProgram,
    testset: List[dspy.Example],
    label_names: List[str],
    show_progress: bool = True,
) -> Dict:
    """Evalúa el clasificador y devuelve todas las métricas + matriz de confusión."""
    y_true, y_pred = [], []
    errors = []
    
    start = time.time()
    iterator = tqdm(testset, desc="Evaluating") if show_progress else testset
    
    for example in iterator:
        try:
            pred = program(text=example.text, categories=example.categories)
            y_pred.append(pred.predicted_label)
        except Exception as e:
            y_pred.append(label_names[0])
            errors.append({"text": example.text[:100], "error": str(e)})
        
        y_true.append(example.gold_label)
    
    elapsed = time.time() - start
    metrics = compute_all_metrics(y_true, y_pred, label_names)
    cm = get_confusion_matrix(y_true, y_pred, label_names)
    
    # Per-class report
    report = classification_report(y_true, y_pred, labels=label_names, output_dict=True, zero_division=0)
    
    return {
        "metrics": metrics,
        "confusion_matrix": cm.tolist(),
        "label_names": label_names,
        "per_class": {k: v for k, v in report.items() if k in label_names},
        "errors": errors,
        "timing": {"total_seconds": elapsed, "per_example_seconds": elapsed / len(testset)},
        "num_examples": len(testset),
    }


def print_eval_results(results: Dict):
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"\nDataset: {results['num_examples']} examples")
    print(f"Timing: {results['timing']['total_seconds']:.1f}s")
    print("\n--- Metrics ---")
    for m, v in sorted(results["metrics"].items()):
        print(f"  {m:>12s}: {v:.4f} ({v*100:.1f}%)")
    
    print("\n--- Per-class ---")
    for label, stats in results.get("per_class", {}).items():
        print(f"  {label:>12s}: P={stats['precision']:.2f} R={stats['recall']:.2f} F1={stats['f1-score']:.2f} n={int(stats['support'])}")
    
    if results["confusion_matrix"]:
        print("\n--- Confusion Matrix ---")
        labels = results["label_names"]
        print(f"  {'':>12s} " + " ".join(f"{l[:6]:>8s}" for l in labels))
        for i, row in enumerate(results["confusion_matrix"]):
            print(f"  {labels[i][:12]:>12s} " + " ".join(f"{v:>8d}" for v in row))
    print("=" * 60)


def save_eval_results(results: Dict, path: str, tag: str = ""):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    output = {"tag": tag, **results}
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved to {path}")


def compare_metric_optimizations(
    baseline: Dict,
    optimizations: Dict[str, Dict],
) -> str:
    """Compara baseline vs varias optimizaciones (una por métrica)."""
    lines = ["\n" + "=" * 70, "COMPARACIÓN: BASELINE vs OPTIMIZACIONES POR MÉTRICA", "=" * 70, ""]
    
    all_metrics = sorted(baseline["metrics"].keys())
    
    # Header
    header = f"{'Metric':>12s}  {'Baseline':>10s}"
    for opt_name in sorted(optimizations.keys()):
        header += f"  {opt_name:>12s}"
    lines.append(header)
    lines.append("-" * (16 + 14 + len(optimizations) * 14))
    
    for m in all_metrics:
        row = f"{m:>12s}  {baseline['metrics'][m]:>10.4f}"
        for opt_name in sorted(optimizations.keys()):
            val = optimizations[opt_name]["metrics"].get(m, 0)
            row += f"  {val:>12.4f}"
        lines.append(row)
    
    lines.append("=" * 70)
    return "\n".join(lines)