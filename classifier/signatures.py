"""DSPy Signatures para clasificación de texto."""

import dspy
from typing import List


class TextClassifier(dspy.Signature):
    """Classify the input text into one of the provided categories.
    Analyze the text carefully and choose the single best category.
    """
    text: str = dspy.InputField(desc="The text to classify")
    categories: List[str] = dspy.InputField(desc="List of valid categories")
    reasoning: str = dspy.OutputField(desc="Brief reasoning for the classification")
    predicted_label: str = dspy.OutputField(desc="The chosen category (must be one of the categories)")