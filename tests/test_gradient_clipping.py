import torch
from torch.nn.utils.clip_grad import clip_grad_norm_

from blocksmith_lm.gradient_clipping import gradient_clipping


def test_gradient_clipping_matches_pytorch():
    generator = torch.Generator().manual_seed(0)
    tensors = [torch.randn((5, 5), generator=generator) for _ in range(6)]
    max_norm = 1e-2

    ours = tuple(torch.nn.Parameter(t.clone()) for t in tensors)
    ours[-1].requires_grad_(False)
    loss = torch.cat(ours).sum()
    loss.backward()
    gradient_clipping(ours, max_norm)
    ours_grads = [t.grad.clone() for t in ours if t.grad is not None]

    ref = tuple(torch.nn.Parameter(t.clone()) for t in tensors)
    ref[-1].requires_grad_(False)
    ref_loss = torch.cat(ref).sum()
    ref_loss.backward()
    clip_grad_norm_(ref, max_norm)
    ref_grads = [t.grad.clone() for t in ref if t.grad is not None]

    for g1, g2 in zip(ours_grads, ref_grads, strict=True):
        torch.testing.assert_close(g1, g2, atol=1e-6, rtol=1e-6)
