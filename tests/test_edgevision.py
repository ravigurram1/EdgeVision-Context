import torch

from edgevision.layers import GCCA, MCSCAM, TDA, TEMAM
from edgevision.models import AFRMCSANet, TEMAMGCCANet, alexnet, vgg11_bn


def test_tda_shape_and_map():
    layer = TDA(32)
    x = torch.randn(2, 32, 28, 28)
    out, amap = layer(x, return_map=True)
    assert out.shape == x.shape and amap.shape == (2, 1, 28, 28)
    assert (amap >= 0).all() and (amap <= 1).all()


def test_mcscam_scale_weights_sum_to_one():
    layer = MCSCAM(16)
    out, w = layer(torch.randn(2, 16, 20, 20), return_scale_weights=True)
    assert out.shape == (2, 16, 20, 20)
    assert torch.allclose(w.sum(1), torch.ones(2, 20, 20), atol=1e-5)


def test_temam_attention_over_time():
    layer = TEMAM(32, heads=4).eval()
    out, w = layer(torch.randn(3, 10, 32), return_weights=True)
    assert out.shape == (3, 32)
    assert w.shape == (3, 10) and torch.allclose(w.sum(-1), torch.ones(3), atol=1e-5)


def test_gcca_respects_mask_and_radius():
    layer = GCCA(16, heads=2, radius=0.2).eval()
    x = torch.randn(1, 4, 16)
    pos = torch.tensor([[[0.1, 0.1], [0.15, 0.1], [0.9, 0.9], [0.5, 0.5]]])
    mask = torch.tensor([[True, True, True, False]])
    out = layer(x, pos, mask)
    assert out.shape == (1, 4, 16)
    assert torch.all(out[0, 3] == 0)                      # padded slot stays zero
    assert out.isfinite().all()
    # With the class-level context switched off, a student outside the radius
    # must have no influence on student 0.
    with torch.no_grad():
        layer.class_ctx.weight.zero_()
        layer.class_ctx.bias.zero_()
    x2 = x.clone()
    x2[0, 2] += 10.0                                      # student 2 is far from student 0
    assert torch.allclose(layer(x, pos, mask)[0, 0], layer(x2, pos, mask)[0, 0], atol=1e-6)
    x3 = x.clone()
    x3[0, 1] += 10.0                                      # student 1 is a neighbour
    assert not torch.allclose(layer(x, pos, mask)[0, 0], layer(x3, pos, mask)[0, 0], atol=1e-3)


def test_models_forward_and_backward():
    m = AFRMCSANet(num_classes=3)
    x = torch.randn(2, 3, 224, 224)
    logits = m(x)
    assert logits.shape == (2, 3)
    logits.sum().backward()
    for f in (vgg11_bn, alexnet):
        assert f(2)(torch.randn(1, 3, 224, 224)).shape == (1, 2)


def test_engagement_model():
    m = TEMAMGCCANet(num_levels=4, dim=64, heads=4)
    clips = torch.randn(1, 3, 5, 3, 64, 64)               # 1 clip, 3 students, 5 frames
    pos = torch.rand(1, 3, 2)
    assert m(clips, pos).shape == (1, 3, 4)


def test_afr_mcsa_is_lighter_than_baselines():
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(AFRMCSANet(2)) < count(alexnet(2)) < count(vgg11_bn(2))
