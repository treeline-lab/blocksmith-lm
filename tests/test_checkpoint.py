import numpy
import torch
import torch.nn as nn
import torch.nn.functional as F

from blocksmith_lm.adamw import AdamW
from blocksmith_lm.checkpoint import load_checkpoint, save_checkpoint


class _TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 4)

    def forward(self, x):
        return self.fc(x)


def _optimizers_equal(a: dict, b: dict, atol=1e-8, rtol=1e-5) -> bool:
    if set(a.keys()) != set(b.keys()):
        return False
    if a["param_groups"] != b["param_groups"]:
        return False
    if set(a["state"].keys()) != set(b["state"].keys()):
        return False
    for key in a["state"]:
        for sub_key in a["state"][key]:
            v1 = a["state"][key][sub_key]
            v2 = b["state"][key][sub_key]
            if torch.is_tensor(v1):
                if not torch.allclose(v1, v2, atol=atol, rtol=rtol):
                    return False
            elif v1 != v2:
                return False
    return True


def test_checkpoint_round_trip(tmp_path):
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    model = _TinyNet()
    optimizer = AdamW(model.parameters(), lr=1e-3)
    iteration = 0
    for _ in range(5):
        optimizer.zero_grad()
        x = torch.randn(8, generator=generator)
        loss = F.mse_loss(model(x), torch.randn(4, generator=generator))
        loss.backward()
        optimizer.step()
        iteration += 1

    path = tmp_path / "checkpoint.pt"
    save_checkpoint(model, optimizer, iteration, path)

    restored = _TinyNet()
    restored_opt = AdamW(restored.parameters(), lr=1e-3)
    loaded_iter = load_checkpoint(path, restored, restored_opt)
    assert loaded_iter == iteration

    for key in model.state_dict():
        numpy.testing.assert_allclose(
            model.state_dict()[key].detach().numpy(),
            restored.state_dict()[key].detach().numpy(),
        )
    assert _optimizers_equal(optimizer.state_dict(), restored_opt.state_dict())
