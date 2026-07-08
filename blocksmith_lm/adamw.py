import torch
import torch.optim as optim
import math
from typing import Optional, Callable

class AdamW(optim.Optimizer):
    """Adam with decoupled weight decay (Loshchilov & Hutter)."""

    def __init__(self, params, lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if betas[0] < 0 or betas[0] > 1:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if betas[1] < 0 or betas[1] > 1:
            raise ValueError(f"Invalid beta2: {betas[1]}")
        if eps < 0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight decay: {weight_decay}")
        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        super().__init__(params, defaults)
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay

        # AdamW (decoupled weight decay). Symbol → code name:
        #   p.data     — parameter tensor θ (weights)
        #   g          — gradient p.grad = ∇_θ ℓ (from loss.backward() in the training loop)
        #   m          — first moment EMA of g (state["m"])
        #   v          — second moment EMA of g² (state["v"])
        #   step       — iteration t (state["step"], incremented each step)
        #   beta1      — β₁, betas[0]; beta2 — β₂, betas[1]
        #   lr         — learning rate α (hyperparameter; set in __init__, stored in
        #                param_groups; read each step as lr = group["lr"], not updated
        #                inside step()). To change lr during training, assign a new value
        #                to param_groups[i]["lr"] from outside (e.g. a LR schedule).
        #   weight_decay — λ (decoupled L2-style shrink on θ)
        #   eps        — ε, stabilizer in the denominator
        #   bias_correction1 — 1 − β₁^step
        #   bias_correction2 — 1 − β₂^step
        #   step_size  — lr / bias_correction1 (effective scale for m; this is what
        #                changes with step, not lr itself)
        #   denom      — sqrt(v) / sqrt(bias_correction2) + eps (bias-corrected denom for v)
        #
        # Per parameter p each step (after g is set by backward()):
        #   1. If first visit: m ← 0, v ← 0; then step ← step + 1
        #   2. bias_correction1 ← 1 − beta1**step; bias_correction2 ← 1 − beta2**step
        #   3. step_size ← lr / bias_correction1
        #   4. p.data ← p.data − lr * weight_decay * p.data   (weight decay)
        #   5. m ← beta1 * m + (1 − beta1) * g
        #   6. v ← beta2 * v + (1 − beta2) * g²
        #   7. denom ← sqrt(v) / sqrt(bias_correction2) + eps
        #   8. p.data ← p.data − step_size * m / denom          (addcdiv_)

    def step(self, closure: Optional[Callable] = None):
        """Step the optimizer."""
        # Shape checkpoint:
        # p.data:           (batch, seq, d_model)
        # g:                (batch, seq, d_model)
        # m:                (batch, seq, d_model)
        # v:                (batch, seq, d_model)
        # step:             (batch, seq, d_model)
        # beta1:            (batch, seq, d_model)
        # beta2:            (batch, seq, d_model)
        # eps:              (batch, seq, d_model)
        # weight_decay:     (batch, seq, d_model)
        # bias_correction1: (batch, seq, d_model)
        # bias_correction2: (batch, seq, d_model)
        # step_size:        (batch, seq, d_model)
        # denom:            (batch, seq, d_model)
        
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            betas = group["betas"]
            beta1, beta2 = betas
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p.data)
                    state["v"] = torch.zeros_like(p.data)
                m, v = state["m"], state["v"]
                state["step"] += 1
                step = state["step"]

                g = p.grad
                bias_correction1 = 1 - beta1 ** step
                bias_correction2 = 1 - beta2 ** step

                # compute the step size
                step_size = lr / bias_correction1

                # apply weight decay to the parameters
                p.data.add_(p.data, alpha=-lr * weight_decay)

                # update the first moment
                m.mul_(beta1).add_(g, alpha=1 - beta1)

                # update the second moment
                v.mul_(beta2).addcmul_(g, g, value=1 - beta2)

                # compute the denominator
                denom = (v.sqrt()/math.sqrt(bias_correction2)) + eps

                # update the parameters
                p.data.addcdiv_(m, denom, value=-step_size)

        return loss
