"""MultiLabelClassifierProgram: módulo DSPy para clasificación multilabel."""

import dspy
from typing import List
from .signatures_multilabel import MultiLabelClassifier


class MultiLabelProgram(dspy.Module):
    """Clasificador multilabel optimizable con DSPy.
    
    Args:
        use_cot: ChainOfThought (con reasoning) o Predict (directo).
    """
    
    def __init__(self, use_cot: bool = True):
        super().__init__()
        if use_cot:
            self.classifier = dspy.ChainOfThought(MultiLabelClassifier)
        else:
            self.classifier = dspy.Predict(MultiLabelClassifier)
    
    def forward(self, text: str, categories: List[str]) -> dspy.Prediction:
        pred = self.classifier(text=text, categories=categories)
        
        # Validar: filtrar etiquetas que no estén en las válidas
        raw_labels = pred.predicted_labels if isinstance(pred.predicted_labels, list) else [pred.predicted_labels]
        valid_set = set(categories)
        valid_labels = []
        for label in raw_labels:
            if label in valid_set and label not in valid_labels:
                valid_labels.append(label)
        
        return dspy.Prediction(
            predicted_labels=valid_labels,
            reasoning=getattr(pred, "reasoning", ""),
        )