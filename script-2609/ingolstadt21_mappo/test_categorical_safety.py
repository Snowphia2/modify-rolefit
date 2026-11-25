"""动作分布的掩码验证与零概率类别采样回退。"""

from unittest.mock import patch

import pytest
import torch

from harl.models.base.distributions import Categorical, FixedCategorical


def test_sampler_recovers_only_zero_support_rows() -> None:
    distribution = FixedCategorical(probs=torch.tensor([[0., 1., 0.], [.5, .5, 0.]]))
    with patch.object(torch.distributions.Categorical, 'sample', return_value=torch.tensor([2, 1])):
        actions = distribution.sample()
    assert actions.tolist() == [[1], [1]]
    assert torch.isfinite(distribution.log_probs(actions)).all()


def test_inverse_cdf_skips_zero_support_at_zero_draw() -> None:
    distribution = FixedCategorical(probs=torch.tensor([[0., 1., 0.]]))
    with patch.object(torch.distributions.Categorical, 'sample', return_value=torch.tensor([2])):
        with patch('torch.rand', return_value=torch.zeros((1, 1), dtype=torch.float64)):
            assert distribution.sample().item() == 1


def test_masks_reject_empty_and_invalid_rows() -> None:
    layer = Categorical(2, 4)
    inputs = torch.zeros((2, 2))
    for mask in (torch.zeros((2, 4)), torch.full((2, 4), float('nan')),
                 torch.ones((2, 3)), torch.full((2, 4), .5)):
        with pytest.raises(ValueError, match='mask'):
            layer(inputs, mask)


def test_heterogeneous_masks_exclude_invalid_actions_and_backpropagate() -> None:
    layer = Categorical(2, 4)
    inputs = torch.zeros((1024, 2))
    mask = torch.tensor([[1., 1., 0., 0.]]).expand(1024, -1)
    distribution = layer(inputs, mask)
    actions = distribution.sample()
    assert (actions < 2).all()
    assert (distribution.mode() < 2).all()
    loss = -(distribution.log_probs(actions).mean() + .01 * distribution.entropy().mean())
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())
