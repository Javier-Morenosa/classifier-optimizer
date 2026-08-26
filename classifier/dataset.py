"""Carga de datasets de clasificación (HuggingFace, CSV)."""

import os
import csv
import random
from typing import List, Tuple, Optional, Dict
import dspy


# Datasets predefinidos
HF_DATASETS = {
    "sst2": {
        "hf_name": "stanfordnlp/sst2",
        "text_field": "sentence",
        "label_field": "label",
        "label_names": ["negative", "positive"],
        "split": "validation",
    },
    "ag_news": {
        "hf_name": "fancyzhx/ag_news",
        "text_field": "text",
        "label_field": "label",
        "label_names": ["World", "Sports", "Business", "Sci/Tech"],
        "split": "test",
    },
    "trec": {
        "hf_name": "trec",
        "text_field": "text",
        "label_field": "coarse_label",
        "label_names": ["ABBR", "ENTY", "DESC", "HUM", "LOC", "NUM"],
        "split": "test",
    },
}


def load_classification_dataset(
    dataset_name: str,
    max_examples: Optional[int] = None,
    split: Optional[str] = None,
) -> Tuple[List[dict], List[str]]:
    """Carga un dataset de clasificación. Devuelve (examples_raw, label_names)."""
    if dataset_name in HF_DATASETS:
        config = HF_DATASETS[dataset_name]
        return _load_from_hf(config, max_examples, split)
    elif os.path.exists(dataset_name):
        return _load_from_csv(dataset_name, max_examples)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(HF_DATASETS.keys())} or CSV path")


def _load_from_hf(config: dict, max_examples: int, split: str) -> Tuple[List[dict], List[str]]:
    from datasets import load_dataset
    
    ds_split = split or config["split"]
    ds = load_dataset(config["hf_name"], split=ds_split)
    
    label_names = config["label_names"]
    text_field = config["text_field"]
    label_field = config["label_field"]
    
    examples = []
    for row in ds:
        label_idx = row[label_field]
        label = label_names[label_idx] if isinstance(label_idx, int) else label_idx
        examples.append({
            "text": row[text_field],
            "label": label,
        })
    
    if max_examples:
        random.seed(42)
        random.shuffle(examples)
        examples = examples[:max_examples]
    
    print(f"Loaded {len(examples)} examples from {config['hf_name']} ({ds_split})")
    print(f"Labels: {label_names}")
    
    # Distribution
    from collections import Counter
    dist = Counter(ex["label"] for ex in examples)
    for label, count in sorted(dist.items()):
        print(f"  {label}: {count} ({count/len(examples)*100:.1f}%)")
    
    return examples, label_names


def _load_from_csv(path: str, max_examples: int) -> Tuple[List[dict], List[str]]:
    examples = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            examples.append({
                "text": row.get("text", row.get("sentence", "")),
                "label": row.get("label", row.get("category", "")),
            })
    
    if max_examples:
        random.seed(42)
        random.shuffle(examples)
        examples = examples[:max_examples]
    
    label_names = list(set(ex["label"] for ex in examples))
    print(f"Loaded {len(examples)} examples from CSV")
    print(f"Labels: {label_names}")
    return examples, label_names


def build_dspy_examples(
    raw_examples: List[dict],
    label_names: List[str],
    train_ratio: float = 0.5,
) -> Tuple[List[dspy.Example], List[dspy.Example]]:
    """Construye dspy.Examples y split train/val."""
    examples = []
    for raw in raw_examples:
        ex = dspy.Example(
            text=raw["text"],
            categories=label_names,
            gold_label=raw["label"],
            all_labels=label_names,
        ).with_inputs("text", "categories")
        examples.append(ex)
    
    random.seed(42)
    random.shuffle(examples)
    split_idx = int(len(examples) * train_ratio)
    trainset, valset = examples[:split_idx], examples[split_idx:]
    print(f"Split: {len(trainset)} train / {len(valset)} val")
    return trainset, valset