#!/usr/bin/env python
"""
Experimentos de clasificación con DSPy.
Compara cómo diferentes métricas de optimización producen diferentes prompts.
Soporta single-label y multilabel.
"""

import argparse
import os
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import dspy

from classifier import (
    ClassifierProgram, MultiLabelProgram,
    load_classification_dataset, build_dspy_examples,
    load_multilabel_dataset, build_multilabel_examples,
    optimize_with_mipro, optimize_with_gepa,
    optimize_multilabel_mipro, optimize_multilabel_gepa,
    evaluate_classifier, print_eval_results, save_eval_results,
    compare_metric_optimizations,
    evaluate_multilabel, print_multilabel_results, save_multilabel_results,
)
from classifier.metrics import METRIC_NAMES
from classifier.metrics_multilabel import MULTILABEL_METRIC_NAMES


def setup_lm(lm_name, api_key=None, cache=True):
    if lm_name.startswith("ollama-cloud/"):
        model = lm_name.replace("ollama-cloud/", "")
        ollama_key = api_key or os.getenv("OLLAMA_API_KEY")
        if not ollama_key:
            raise ValueError("Ollama Cloud requires OLLAMA_API_KEY")
        lm = dspy.LM(f"openai/{model}", api_key=ollama_key, api_base="https://ollama.com/v1", cache=cache)
    else:
        kwargs = {"api_key": api_key} if api_key else {}
        lm = dspy.LM(lm_name, cache=cache, **kwargs)
    dspy.configure(lm=lm, track_usage=True)
    print(f"LM: {lm_name}")
    return lm


def main():
    p = argparse.ArgumentParser(description="Classifier optimization with DSPy")
    
    p.add_argument("--dataset", type=str, default="sst2")
    p.add_argument("--multilabel", action="store_true", help="Modo multilabel")
    p.add_argument("--max-examples", type=int, default=40)
    p.add_argument("--train-ratio", type=float, default=0.5)
    p.add_argument("--lm", type=str, default="openai/gpt-4o-mini")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--use-cot", action="store_true", default=True)
    p.add_argument("--optimizer", type=str, default="mipro", choices=["mipro", "gepa"])
    p.add_argument("--metric", type=str, default="f1")
    p.add_argument("--auto", type=str, default="light", choices=["light", "medium", "heavy"])
    p.add_argument("--no-optimize", action="store_true")
    p.add_argument("--compare-metrics", action="store_true")
    p.add_argument("--reflection-lm", type=str, default="openai/gpt-4o")
    p.add_argument("--results-dir", type=str, default="results")
    p.add_argument("--tag", type=str, default="")
    
    args = p.parse_args()
    
    # Validar métrica según modo y ajustar default
    if args.multilabel:
        available = MULTILABEL_METRIC_NAMES
        if args.metric == "f1":
            args.metric = "micro_f1"
    else:
        available = METRIC_NAMES
    if args.metric not in available:
        print(f"Error: metric '{args.metric}' not available. Options: {available}")
        sys.exit(1)
    
    # Setup LM
    if "ollama-cloud" in args.lm:
        api_key = os.getenv("OLLAMA_API_KEY")
    elif "openai" in args.lm:
        api_key = os.getenv("OPENAI_API_KEY")
    else:
        api_key = None
    setup_lm(args.lm, api_key=api_key, cache=not args.no_cache)
    
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"{args.dataset}_{args.optimizer}_{args.metric}"
    
    # Load dataset
    print(f"\n{'='*60}\nDataset: {args.dataset} ({'multilabel' if args.multilabel else 'single-label'})\n{'='*60}")
    if args.multilabel:
        raw, label_names = load_multilabel_dataset(args.dataset, max_examples=args.max_examples)
        trainset, valset = build_multilabel_examples(raw, label_names, train_ratio=args.train_ratio)
    else:
        raw, label_names = load_classification_dataset(args.dataset, max_examples=args.max_examples)
        trainset, valset = build_dspy_examples(raw, label_names, train_ratio=args.train_ratio)
    
    # Baseline
    print(f"\n{'='*60}\nBASELINE\n{'='*60}")
    if args.multilabel:
        program = MultiLabelProgram(use_cot=args.use_cot)
        baseline = evaluate_multilabel(program, valset, label_names)
        print_multilabel_results(baseline)
        save_multilabel_results(baseline, str(results_dir / f"{tag}_baseline.json"), tag=f"{tag}_baseline")
    else:
        program = ClassifierProgram(use_cot=args.use_cot)
        baseline = evaluate_classifier(program, valset, label_names)
        print_eval_results(baseline)
        save_eval_results(baseline, str(results_dir / f"{tag}_baseline.json"), tag=f"{tag}_baseline")
    
    if args.no_optimize:
        print(f"\nDone!")
        return
    
    # Métricas a comparar
    if args.compare_metrics:
        metrics_to_run = available
    else:
        metrics_to_run = [args.metric]
    
    all_results = {}
    
    for metric_name in metrics_to_run:
        print(f"\n{'='*60}\nOPTIMIZING with {metric_name.upper()}\n{'='*60}")
        log_dir = str(results_dir / f"{tag}_{metric_name}_logs")
        
        if args.multilabel:
            prog = MultiLabelProgram(use_cot=args.use_cot)
            if args.optimizer == "mipro":
                opt_prog = optimize_multilabel_mipro(prog, trainset, valset, metric_name=metric_name, labels=label_names, auto=args.auto, log_dir=log_dir)
            else:
                opt_prog = optimize_multilabel_gepa(prog, trainset, valset, metric_name=metric_name, labels=label_names, auto=args.auto, reflection_model=args.reflection_lm, log_dir=log_dir)
            results = evaluate_multilabel(opt_prog, valset, label_names)
            print_multilabel_results(results)
            save_multilabel_results(results, str(results_dir / f"{tag}_{metric_name}.json"), tag=f"{tag}_{metric_name}")
        else:
            prog = ClassifierProgram(use_cot=args.use_cot)
            if args.optimizer == "mipro":
                opt_prog = optimize_with_mipro(prog, trainset, valset, metric_name=metric_name, labels=label_names, auto=args.auto, log_dir=log_dir)
            else:
                opt_prog = optimize_with_gepa(prog, trainset, valset, metric_name=metric_name, labels=label_names, auto=args.auto, reflection_model=args.reflection_lm, log_dir=log_dir)
            results = evaluate_classifier(opt_prog, valset, label_names)
            print_eval_results(results)
            save_eval_results(results, str(results_dir / f"{tag}_{metric_name}.json"), tag=f"{tag}_{metric_name}")
        
        all_results[metric_name] = results
    
    # Comparar
    if len(all_results) > 1:
        if args.multilabel:
            # Comparación simple para multilabel
            print("\n" + "=" * 70)
            print("COMPARACIÓN POR MÉTRICA DE OPTIMIZACIÓN")
            print("=" * 70)
            all_m = sorted(baseline["metrics"].keys())
            header = f"{'Metric':>18s}  {'Baseline':>10s}"
            for mn in sorted(all_results.keys()):
                header += f"  {mn:>14s}"
            print(header)
            print("-" * (20 + 12 + len(all_results) * 16))
            for m in all_m:
                row = f"{m:>18s}  {baseline['metrics'][m]:>10.4f}"
                for mn in sorted(all_results.keys()):
                    row += f"  {all_results[mn]['metrics'].get(m, 0):>14.4f}"
                print(row)
            print("=" * 70)
        else:
            print(compare_metric_optimizations(baseline, all_results))
    
    print(f"\nDone! Results in {results_dir}/")


if __name__ == "__main__":
    main()