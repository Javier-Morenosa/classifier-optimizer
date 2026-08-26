"""Evaluación multilabel."""

import json
import time
from typing import List, Dict
from pathlib import Path

import dspy
from tqdm import tqdm
from .module_multilabel import MultiLabelProgram
from .metrics_multilabel import compute_all_multilabel_metrics


def evaluate_multilabel(
    program: MultiLabelProgram,
    testset: List[dspy.Example],
    label_names: List[str],
    show_progress: bool = True,
) -> Dict:
    """Evalúa el clasificador multilabel."""
    y_true, y_pred = [], []
    errors = []
    
    start = time.time()
    iterator = tqdm(testset, desc="Evaluating") if show_progress else testset
    
    for example in iterator:
        try:
            pred = program(text=example.text, categories=example.categories)
            y_pred.append(pred.predicted_labels)
        except Exception as e:
            y_pred.append([])
            errors.append({"text": example.text[:100], "error": str(e)})
        y_true.append(example.gold_labels)
    
    elapsed = time.time() - start
    metrics = compute_all_multilabel_metrics(y_true, y_pred, label_names)
    
    return {
        "metrics": {k: v for k, v in metrics.items() if k != "per_label"},
        "per_label": metrics.get("per_label", {}),
        "label_names": label_names,
        "errors": errors,
        "timing": {"total_seconds": elapsed, "per_example_seconds": elapsed / len(testset)},
        "num_examples": len(testset),
    }


def print_multilabel_results(results: Dict):
    print("\n" + "=" * 60)
    print("MULTILABEL EVALUATION")
    print("=" * 60)
    print(f"\nDataset: {results['num_examples']} examples")
    print(f"Timing: {results['timing']['total_seconds']:.1f}s")
    print("\n--- Metrics ---")
    for m, v in sorted(results["metrics"].items()):
        print(f"  {m:>18s}: {v:.4f} ({v*100:.1f}%)")
    print("\n--- Per-label ---")
    for label, stats in results.get("per_label", {}).items():
        print(f"  {label:>15s}: P={stats['precision']:.2f} R={stats['recall']:.2f} F1={stats['f1']:.2f} n={stats['support']}")
    print("=" * 60)


def save_multilabel_results(results: Dict, path: str, tag: str = ""):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    output = {"tag": tag, **results}
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved to {path}")