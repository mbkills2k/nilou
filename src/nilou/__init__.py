"""NILOU: Network-Informed Learning and Optimisation Under Uncertainty.

Cross-cohort survival model for head and neck squamous cell carcinoma. Research software: not validated for clinical use.
"""
__version__ = "1.0.0"

from .modelio import NilouModel, load_model, save_model  # noqa: E402
from .predict import Prediction, score  # noqa: E402
from .train import Options, TrainingData, fit, prepare_training  # noqa: E402

__all__ = ["__version__", "NilouModel", "load_model", "save_model", "Prediction", "score", "Options", "TrainingData", "fit",
           "prepare_training"]
