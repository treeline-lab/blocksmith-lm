import torch
from typing import Iterable
from torch.nn.utils import clip_grad_norm_

def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    """Scale all parameter gradients so their combined L2 norm is at most max_l2_norm."""
    clip_grad_norm_(parameters, max_norm=max_l2_norm)

