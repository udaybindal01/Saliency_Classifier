"""Logistic Regression baseline for MENSA scene saliency.

This subpackage implements a lightweight, feature-based pipeline for
scene saliency classification using Logistic Regression. It includes:
- MENSA loader that flattens scenes and labels
- Feature extraction: TTR (with/without function words), surprisal
  statistics via a language model, readability metrics
- Training with options for over/under-sampling to handle imbalance
- Simple caching of extracted features per split
"""

__all__ = [
    "__version__",
]

__version__ = "0.1.0"

