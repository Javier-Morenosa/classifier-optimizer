"""DSPy Signature para clasificación multilabel."""

import dspy
from typing import List


class MultiLabelClassifier(dspy.Signature):
    """Classify the input text into one or more of the provided categories.
    A text may belong to multiple categories simultaneously. Analyze the text
    carefully and select ALL categories that apply.
    """
    text: str = dspy.InputField(desc="The text to classify")
    categories: List[str] = dspy.InputField(desc="List of all possible categories")
    reasoning: str = dspy.OutputField(desc="Brief reasoning for which categories apply")
    predicted_labels: List[str] = dspy.OutputField(
        desc="List of categories that apply to the text (can be empty, one, or multiple)"
    )