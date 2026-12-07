# classifier-optimizer

Metric-aware classifier optimization with DSPy. The optimization metric is a
first-class experimental variable, not just a way to report the result.

## Research question

Changing the metric changes the prompt that an optimizer produces. A model
tuned for accuracy can ignore minority classes; a model tuned for recall can
prefer false positives over false negatives; macro-F1 gives each class equal
weight. The repository makes those trade-offs executable and measurable.

## Included diagnostic runs

The saved experiments use small samples so the full pipeline can be inspected.
They are diagnostics, not leaderboard claims.

On the 20-example SST-2 comparison, every optimized variant ties the baseline at
0.90 accuracy. The more informative run is GoEmotions-v2, also with 20 examples:

| Optimization objective | Subset accuracy | Hamming accuracy | Micro-F1 | Macro-F1 |
|---|---:|---:|---:|---:|
| Baseline | 0.050 | **0.921** | 0.290 | 0.171 |
| Hamming accuracy | 0.050 | **0.921** | 0.290 | 0.171 |
| Subset accuracy | 0.100 | 0.907 | 0.235 | 0.162 |
| Micro-F1 | 0.100 | 0.916 | 0.277 | 0.152 |
| Macro-F1 | 0.050 | **0.921** | 0.290 | 0.171 |
| One-error | **0.150** | **0.921** | **0.333** | **0.179** |

The metric used for optimization changes the resulting behavior, and no single
objective dominates every column. All numbers come from the JSON files in
`results/`.

## Repository layout

```text
classifier/
├── signatures.py             # DSPy signatures
├── module.py                 # ClassifierProgram
├── metrics.py                # accuracy, F1 variants, metric factories
├── dataset.py                # HuggingFace / CSV loading
├── optimize.py               # MIPROv2 / GEPA
└── evaluate.py               # Multi-metric evaluation
run_experiment.py
results/                       # Saved experiment outputs
```

Multilabel variants are in the `*_multilabel.py` modules.

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OLLAMA_API_KEY=your_key   # or OPENAI_API_KEY

python run_experiment.py --dataset sst2 --no-optimize
python run_experiment.py --dataset sst2 --optimizer mipro --metric f1
python run_experiment.py --dataset ag_news --optimizer mipro --metric macro_f1
python run_experiment.py --dataset sst2 --compare-metrics
```

## Tests

```bash
pip install dspy scikit-learn pytest
pytest tests -q
```

## Citation

If you use this code, please cite the repository using `CITATION.cff`.

## License

MIT.