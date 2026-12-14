"""EdgeVision-Context: reusable attention layers and edge-ready models for
fine-grained visual condition monitoring (spoilage, engagement)."""
from . import layers, models
from .layers import GCCA, MCSCAM, TDA, TEMAM

__version__ = "0.1.0"
__all__ = ["layers", "models", "TDA", "MCSCAM", "TEMAM", "GCCA"]
