import torch.optim as optim
from typing import Optional, Callable

class SGD(optim.Optimizer):
    """SGD with optional momentum and L2-style weight decay in the gradient."""

    def __init__(self, params, lr=0.01, momentum=0.0, weight_decay=0.0):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0 or momentum >= 1:
            raise ValueError(f"Invalid momentum: {momentum}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight decay: {weight_decay}")
        defaults = {"lr": lr, "momentum": momentum, "weight_decay": weight_decay}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        """Step the optimizer."""

        # todo: add momentum and weight decay
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            #momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad # Get the gradient of loss with respect to p.
                p.data -= lr * (grad + weight_decay * p.data) # Update weight tensor in-place.
                
        return loss
