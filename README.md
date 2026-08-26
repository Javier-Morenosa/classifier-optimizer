# classifier-optimizer

Experimentos sobre optimización automática de clasificadores con DSPy.

El foco principal son las **métricas de optimización**: cómo la elección de métrica
(accuracy, F1, macro-F1, precision, recall) cambia el prompt que el optimizador genera.

## Estructura

```
classifier-optimizer/
├── classifier/
│   ├── __init__.py
│   ├── signatures.py    # DSPy Signatures
│   ├── module.py        # ClassifierProgram dspy.Module
│   ├── metrics.py       # Accuracy, F1, macro-F1, precision, recall + factories DSPy
│   ├── dataset.py       # Carga de datasets (HuggingFace, CSV)
│   ├── optimize.py      # MIPROv2 / GEPA con métrica configurable
│   └── evaluate.py      # Evaluación y comparación multi-métrica
├── run_experiment.py    # Script principal
├── requirements.txt
└── results/             # JSONs con métricas y prompts optimizados
```

## Setup

```bash
pip install -r requirements.txt
export OLLAMA_API_KEY=your_key   # o OPENAI_API_KEY
```

## Uso

```bash
# Baseline
python run_experiment.py --dataset sst2 --no-optimize

# Optimizar con F1
python run_experiment.py --dataset sst2 --optimizer mipro --metric f1

# Optimizar con macro-F1 (clases desbalanceadas)
python run_experiment.py --dataset ag_news --optimizer mipro --metric macro_f1

# Comparar todas las métricas
python run_experiment.py --dataset sst2 --compare-metrics
```

## Pregunta de investigación

Si optimizas con accuracy, el optimizador ignora el desbalance de clases.
Si optimizas con macro-F1, el optimizador aprende a tratar todas las clases por igual.
Si optimizas con recall, el optimizador prefiere falsos positivos sobre falsos negativos.

La métrica no es solo una medida: es la definición del problema.