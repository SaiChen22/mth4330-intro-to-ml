"""Agreement with PyTorch autograd on identical inputs and parameters."""

import pytest

pytest.importorskip("torch")

from reference.torch_agreement import check_agreement


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("activation", ["relu", "tanh", "sigmoid"])
@pytest.mark.parametrize("weight_decay", [0.0, 0.1])
def test_gradients_match_torch(task, activation, weight_decay):
    check_agreement(task, activation, weight_decay)
