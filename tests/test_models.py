import pytest
import torch
from torch import nn

from dr_grading.models.layers import View, SwiGLU
from dr_grading.models.swin import Swin_V2_S, Swin_V2_B
from dr_grading.models.moe import MoE
from dr_grading.preprocessing import FourierTransform, InverseFourierTransform


def test_view_preserves_values_and_gradients():
    x = torch.randn(2, 32, requires_grad=True)
    result = View((4, 8))(x)
    assert result.shape == (2, 4, 8)
    assert torch.equal(result.reshape_as(x), x)
    result.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


def test_default_swiglu_and_moe_have_valid_gradients():
    x = torch.randn(2, 3, 8, requires_grad=True)
    for layer in [SwiGLU(8), MoE(8, "greedy", 2, 1, n_routed_experts=4, num_experts_per_tok=2)]:
        y = layer(x)
        assert y.shape == x.shape
        y.sum().backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("model_class", [Swin_V2_S, Swin_V2_B])
@pytest.mark.parametrize("with_encoder", [True, False])
def test_swin_executes_classifier_and_returns_backbone_features(model_class, with_encoder):
    # Bypass pretrained construction to test routing without network downloads.
    model = model_class.__new__(model_class)
    nn.Module.__init__(model)
    stages = [nn.Linear(3, 4)] if with_encoder else []
    stages.extend([nn.Linear(4 if with_encoder else 3, 8), nn.Linear(8, 5)])
    model.model = nn.Sequential(*stages)
    x = torch.randn(2, 3)
    model.return_latent = False
    assert torch.allclose(model(x), model.model(x))
    assert model(x).shape == (2, 5)
    model.return_latent = True
    assert torch.allclose(model(x), model.model[:-1](x))


@pytest.mark.parametrize("shift", [True, False])
def test_fourier_roundtrip(shift):
    x = torch.randn(2, 3, 8, 8)
    transformed = FourierTransform(shift=shift, return_abs=False).transform(x, {})
    restored = InverseFourierTransform(shift=shift).transform(transformed, {})
    assert torch.allclose(x, restored, atol=1e-6)
