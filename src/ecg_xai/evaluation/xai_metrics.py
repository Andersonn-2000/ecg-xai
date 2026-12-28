import torch
import torch.nn as nn
import numpy as np

@torch.no_grad()
def fidelity_drop(
    model: nn.Module,
    x: torch.Tensor,
    attribution: np.ndarray,
    target_class: int,
    top_ratio: float = 0.2,
    device: str = "cpu",
) -> float:
    
    model.eval()
    x_dev = x.to(device)

    def _get_prob(inp: torch.Tensor) -> float:
        out = model(inp)
        if out.shape[-1] == 1:
            p1 = float(out.squeeze().item())
            return p1 if target_class == 1 else (1.0 - p1)
        return float(torch.softmax(out, dim=-1)[0, target_class].item())

    orig_prob = _get_prob(x_dev)
    t = x_dev.shape[-1]
    k = max(1, int(t * top_ratio))
    top_idx = np.argsort(attribution)[-k:]

    x_masked = x_dev.clone()
    x_masked[:, :, top_idx] = 0.0
    masked_prob = _get_prob(x_masked)
    return orig_prob - masked_prob


def sparsity_gini(attribution: np.ndarray) -> float:
    arr = np.abs(np.asarray(attribution, dtype=np.float64))
    if arr.sum() <= 1e-12:
        return 0.0

    arr = np.sort(arr)
    n = arr.size
    index = np.arange(1, n + 1)
    return float((2.0 * (index * arr).sum()) / (n * arr.sum()) - (n + 1.0) / n)