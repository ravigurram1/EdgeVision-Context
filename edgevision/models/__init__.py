from .afr_mcsa_net import AdaptiveFreshnessRefinement, AFRMCSANet
from .baselines import alexnet, vgg11_bn
from .temam_gcca_net import FrameEncoder, TEMAMGCCANet

MODEL_REGISTRY = {
    "afr_mcsa_net": AFRMCSANet,
    "vgg11_bn": vgg11_bn,
    "alexnet": alexnet,
}


def build_model(name: str, num_classes: int = 2, **kwargs):
    if name not in MODEL_REGISTRY:
        raise ValueError(f"unknown model {name}; choose from {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](num_classes=num_classes, **kwargs)


__all__ = ["AFRMCSANet", "AdaptiveFreshnessRefinement", "TEMAMGCCANet", "FrameEncoder",
           "vgg11_bn", "alexnet", "MODEL_REGISTRY", "build_model"]
