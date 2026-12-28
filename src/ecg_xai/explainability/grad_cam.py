import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

from typing import Tuple, Optional, Sequence
from ecg_xai.utils.dataset_config import leads

def find_last_conv1d(model: nn.Module) -> nn.Module:
    last_conv_layer = None
    for mod in model.modules():
        if isinstance(mod, nn.Conv1d):
            last_conv_layer = mod

    if last_conv_layer is None:
        raise ValueError("Nenhuma camada convolucional foi encontrada.")

    return last_conv_layer


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None) -> None:
        self.model = model.eval()
        self.target_layer = target_layer or find_last_conv1d(model)
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self.hooks = [
            self.target_layer.register_forward_hook(self._forward_hook),
            self.target_layer.register_full_backward_hook(self._backward_hook),
        ]

    def _forward_hook(self, module: nn.Module, input: Tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        self._activations = output.detach()

    def _backward_hook(
        self,
        module: nn.Module,
        grad_input: Tuple[Optional[torch.Tensor], ...],
        grad_output: Tuple[Optional[torch.Tensor], ...],
    ) -> None:
        
        if grad_output[0] is not None:
            self._gradients = grad_output[0].detach()

    def generate(
        self,
        x: torch.Tensor,
        target_class: Optional[int] = None,
        pp: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        
        self.model.zero_grad(set_to_none=True)
        outputs = self.model(x)

        if outputs.shape[-1] == 1:
            p1 = outputs.squeeze(-1)
            probs_t = torch.cat([1.0 - p1, p1], dim=-1)
        else:
            probs_t = torch.softmax(outputs, dim=-1)

        probs = probs_t.detach().cpu().numpy()[0]
        if target_class is None:
            target_class = int(np.argmax(probs))

        score = probs_t[:, target_class].sum()
        score.backward()

        assert self._activations is not None and self._gradients is not None
        acts = self._activations
        grads = self._gradients

        if pp:
            grads_2 = grads ** 2
            grads_3 = grads ** 3
            sum_acts = acts.sum(dim=-1, keepdim=True)
            denom = 2.0 * grads_2 + sum_acts * grads_3
            denom = torch.where(denom != 0.0, denom, torch.ones_like(denom))
            alpha = grads_2 / denom
            weights = (alpha * F.relu(grads)).sum(dim=-1, keepdim=True)
        else:
            weights = grads.mean(dim=-1, keepdim=True)

        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-1], mode="linear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()
        if cam_np.max() > cam_np.min():
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np, probs

    def remove_hooks(self) -> None:
        for h in self.hooks:
            h.remove()
        self.hooks.clear()


def plot_12_lead_gradcam(
    signal: np.ndarray,
    cam: np.ndarray,
    sampling_hz: float = 400.0,
    leads: Sequence[str] = leads,
    title: str = "Grad-CAM (12 leads)",
    threshold: float = 0.5,
) -> plt.Figure:
    
    n_leads, n_samples = signal.shape
    time = np.arange(n_samples) / sampling_hz

    fig, axes = plt.subplots(6, 2, figsize=(16, 12), sharex=True)
    axes_flat = axes.ravel()

    high_mask = cam >= threshold
    for idx in range(min(n_leads, 12)):
        ax = axes_flat[idx]
        ax.plot(time, signal[idx], color="#111827", linewidth=0.9)
        ax.fill_between(
            time,
            signal[idx].min(),
            signal[idx].max(),
            where=high_mask,
            color="#ef4444",
            alpha=0.22,
            interpolate=True,
        )

        cam_band = signal[idx].min() + cam * (signal[idx].max() - signal[idx].min()) * 0.25
        ax.plot(time, cam_band, color="#dc2626", linewidth=0.7, alpha=0.8)
        ax.set_ylabel(leads[idx], fontsize=9, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)

    for ax in axes_flat[-2:]:
        ax.set_xlabel("Time (s)")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig

