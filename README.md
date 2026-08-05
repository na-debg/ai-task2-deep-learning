# Task 2 — Deep Learning: Image Classification

Handwritten digit (0–9) image classification: a neural network built from
scratch in NumPy, compared against a scikit-learn MLP baseline, plus an
equivalent PyTorch script.
See `report_task2.docx` (or `.md`) for the full write-up, results, and plots.

## Files

- `deep_learning.py` — full experiment: NumPy neural net (manual backprop) + sklearn MLP baseline + plots
- `deep_learning.ipynb` — same content as a runnable Jupyter notebook
- `digits_pytorch_equivalent.py` — architecture-identical PyTorch version (for a networked machine/Colab)
- `metrics.json` — accuracy results
- `plots/` — sample images, training curves, confusion matrix
- `report_task2.md` / `report_task2.docx` — written report for submission

## Environment Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install numpy scikit-learn matplotlib

# Optional, only needed for the PyTorch script:
pip install torch
```

No external downloads needed — the dataset (`load_digits`) ships bundled
with scikit-learn.

## Exact Commands to Run

```bash
python deep_learning.py                     # NumPy + scikit-learn version
python digits_pytorch_equivalent.py          # optional PyTorch version
```

Or open `deep_learning.ipynb` in Jupyter/Colab and run all cells top to bottom:

```bash
pip install notebook
jupyter notebook deep_learning.ipynb
```

## Results Summary

| Model | Test Accuracy |
|---|---|
| From-scratch NumPy neural network | 96.9% |
| scikit-learn MLPClassifier | 96.7% |

Full architecture, training curves, and interpretation in `report_task2.docx`.
