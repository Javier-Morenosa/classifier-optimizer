"""Carga de datasets multilabel (HuggingFace, CSV)."""

import random
from typing import List, Tuple, Optional
import dspy


MULTILABEL_DATASETS = {
    "go_emotions": {
        "hf_name": "SetFit/go_emotions",
        "config": None,
        "text_field": "text",
        "label_field": "_binary_columns",
        "label_names": [
            "admiration", "amusement", "anger", "annoyance", "approval", "caring",
            "confusion", "curiosity", "desire", "disappointment", "disapproval",
            "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
            "joy", "love", "nervousness", "optimism", "pride", "realization",
            "relief", "remorse", "sadness", "surprise", "neutral",
        ],
        "split": "validation",
    },
    "reuters21578": {
        "hf_name": "mteb/reuters-21578-multilabel",
        "text_field": "text",
        "label_field": "label",
        "label_names": [],  # se auto-detectan
        "split": "test",
    },
}


def load_multilabel_dataset(
    dataset_name: str,
    max_examples: Optional[int] = None,
    split: Optional[str] = None,
) -> Tuple[List[dict], List[str]]:
    """Carga un dataset multilabel. Devuelve (examples_raw, label_names)."""
    if dataset_name in MULTILABEL_DATASETS:
        config = MULTILABEL_DATASETS[dataset_name]
        return _load_multilabel_hf(config, max_examples, split)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(MULTILABEL_DATASETS.keys())}")


def _load_multilabel_hf(config: dict, max_examples: int, split: str) -> Tuple[List[dict], List[str]]:
    from datasets import load_dataset
    
    ds_split = split or config["split"]
    hf_name = config["hf_name"]
    config_name = config.get("config")
    
    if config_name:
        ds = load_dataset(hf_name, config_name, split=ds_split)
    else:
        ds = load_dataset(hf_name, split=ds_split)
    
    label_names = config["label_names"]
    text_field = config["text_field"]
    label_field = config["label_field"]
    
    examples = []
    all_labels_seen = set()
    
    for row in ds:
        if label_field == "_binary_columns":
            # Cada etiqueta es una columna binaria separada
            labels = [l for l in label_names if row.get(l, 0) == 1]
        else:
            raw_labels = row[label_field]
            if isinstance(raw_labels, list):
                if label_names and isinstance(raw_labels[0], int):
                    labels = [label_names[i] for i in raw_labels]
                else:
                    labels = list(raw_labels)
                    all_labels_seen.update(labels)
            else:
                labels = [str(raw_labels)]
        
        examples.append({
            "text": row[text_field],
            "labels": labels,
        })
    
    # Auto-detectar labels si no estaban predefinidos
    if not label_names and all_labels_seen:
        label_names = sorted(all_labels_seen)
    
    if max_examples:
        random.seed(42)
        random.shuffle(examples)
        examples = examples[:max_examples]
    
    print(f"Loaded {len(examples)} examples from {hf_name} ({ds_split})")
    print(f"Labels ({len(label_names)}): {label_names[:10]}{'...' if len(label_names) > 10 else ''}")
    
    from collections import Counter
    label_dist = Counter()
    avg_labels = 0
    for ex in examples:
        for l in ex["labels"]:
            label_dist[l] += 1
        avg_labels += len(ex["labels"])
    
    avg_labels /= len(examples) if examples else 1
    print(f"Avg labels/example: {avg_labels:.1f}")
    for label, count in label_dist.most_common(10):
        print(f"  {label}: {count} ({count/len(examples)*100:.1f}%)")
    
    return examples, label_names


def build_multilabel_examples(
    raw_examples: List[dict],
    label_names: List[str],
    train_ratio: float = 0.5,
) -> Tuple[List[dspy.Example], List[dspy.Example]]:
    """Construye dspy.Examples para multilabel. gold_labels es una lista."""
    examples = []
    for raw in raw_examples:
        ex = dspy.Example(
            text=raw["text"],
            categories=label_names,
            gold_labels=raw["labels"],
            all_labels=label_names,
        ).with_inputs("text", "categories")
        examples.append(ex)
    
    random.seed(42)
    random.shuffle(examples)
    split_idx = int(len(examples) * train_ratio)
    trainset, valset = examples[:split_idx], examples[split_idx:]
    print(f"Split: {len(trainset)} train / {len(valset)} val")
    return trainset, valset