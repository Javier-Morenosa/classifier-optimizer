"""ClassifierProgram: módulo DSPy para clasificación."""

import dspy
from typing import List
from .signatures import TextClassifier


class ClassifierProgram(dspy.Module):
    """Clasificador optimizable con DSPy.
    
    Args:
        use_cot: ChainOfThought (con reasoning) o Predict (directo).
    """
    
    def __init__(self, use_cot: bool = True):
        super().__init__()
        if use_cot:
            self.classifier = dspy.ChainOfThought(TextClassifier)
        else:
            self.classifier = dspy.Predict(TextClassifier)
    
    def forward(self, text: str, categories: List[str]) -> dspy.Prediction:
        pred = self.classifier(text=text, categories=categories)
        
        # Validar etiqueta
        if pred.predicted_label not in categories:
            # Fallback: buscar la categoría más parecida
            for cat in categories:
                if cat.lower() in pred.predicted_label.lower():
                    pred.predicted_label = cat
                    break
            else:
                pred.predicted_label = categories[0]
        
        return dspy.Prediction(
            predicted_label=pred.predicted_label,
            reasoning=getattr(pred, "reasoning", ""),
        )