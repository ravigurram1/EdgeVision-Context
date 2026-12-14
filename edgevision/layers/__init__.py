from .gcca import GraphContextualClassroomAttention
from .mcscam import MultiScaleContextualSpoilageAttention
from .tda import TextureDegradationAttention
from .temam import TemporalEngagementMemoryAttention

# Short aliases
TDA = TextureDegradationAttention
MCSCAM = MultiScaleContextualSpoilageAttention
TEMAM = TemporalEngagementMemoryAttention
GCCA = GraphContextualClassroomAttention

__all__ = [
    "TextureDegradationAttention", "MultiScaleContextualSpoilageAttention",
    "TemporalEngagementMemoryAttention", "GraphContextualClassroomAttention",
    "TDA", "MCSCAM", "TEMAM", "GCCA",
]
