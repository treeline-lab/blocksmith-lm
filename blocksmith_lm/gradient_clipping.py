from torch.nn.parameter import Parameter
import torch
from typing import Iterable
import math

def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float, eps: float = 1e-6) -> None:
    """Scale all parameter gradients so their combined L2 norm is at most max_l2_norm."""

    param_list = list[Parameter](parameters)
    total_squared_norm = 0
    for p in param_list:
        if p.grad is not None:
            total_squared_norm += torch.sum(p.grad ** 2).item()
    total_norm = math.sqrt(total_squared_norm)
    clip_coefficient = max_l2_norm / (total_norm + eps)

    # clip and scalethe gradients if the total norm > the maximum l2 norm
    if total_norm + eps > max_l2_norm:
        for p in param_list:
            if p.grad is not None:
                p.grad.data.mul_(clip_coefficient)