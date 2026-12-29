import shap
import numpy as np
import matplotlib.pyplot as plt

from ecg_xai.utils.dataset_config import leads
from typing import List, Sequence, Callable, Optional
from pathlib import Path


def extract_ecg_segment_features(
    signals: np.ndarray,
    segments_per_lead: int = 8,
    lead_names: Sequence[str] = leads,
) -> tuple[np.ndarray, List[str]]:
    
    n, c, t = signals.shape
    edges = np.linspace(0, t, segments_per_lead + 1, dtype=int)
    feats = np.empty((n, c * segments_per_lead), dtype=np.float32)
    names: List[str] = []

    col = 0
    for li in range(c):
        lname = lead_names[li] if li < len(lead_names) else f"L{li}"
        for si in range(segments_per_lead):
            s0, s1 = edges[si], edges[si + 1]
            feats[:, col] = np.sqrt(np.mean(signals[:, li, s0:s1] ** 2, axis=-1) + 1e-8)
            names.append(f"{lname}_w{si + 1}")
            col += 1

    return feats, names


class ShapExplainer:
    def __init__(
        self,
        predict_proba_from_features_fn: Callable[[np.ndarray], np.ndarray],
        background_features: np.ndarray,
        feature_names: Sequence[str],
    ) -> None:
        self.feature_names = list(feature_names)
        bg = shap.sample(background_features, min(50, len(background_features)))
        self.explainer = shap.KernelExplainer(predict_proba_from_features_fn, bg)

    def compute_values(self, features: np.ndarray, n_samples: int = 120) -> np.ndarray:
        raw_val = self.explainer.shap_values(features, nsample=n_samples, silent=True)
        if isinstance(raw_val, list):
            return np.stack(raw_val, axis=-1)
        return np.asarray(raw_val)


def plot_shap_bar_by_class(
    shap_values: np.ndarray,
    feature_names: Sequence[str],
    class_names: Sequence[str] = ("Class 0", "Class 1"),
    max_display: int = 15,
) -> plt.Figure:
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    total = mean_abs.sum(axis=-1)
    top_idx = np.argsort(total)[::-1][:max_display][::-1]

    y = np.arange(len(top_idx))
    left = np.zeros(len(top_idx), dtype=np.float64)
    palette = ["#0ea5e9", "#f43f5e", "#10b981", "#f59e0b"]

    fig, ax = plt.subplots(figsize=(10, 6))
    for k in range(mean_abs.shape[1]):
        vals = mean_abs[top_idx, k]
        label = class_names[k] if k < len(class_names) else f"Class {k}"
        ax.barh(y, vals, left=left, color=palette[k % len(palette)], label=label)
        left += vals

    ax.set_yticks(y)
    ax.set_yticklabels([feature_names[i] for i in top_idx])
    ax.set_xlabel("mean(|SHAP value|) (average impact on model output magnitude)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def plot_shap_beeswarm(
    shap_values: np.ndarray,
    features: np.ndarray,
    feature_names: Sequence[str],
    class_idx: int = 1,
    max_display: int = 15,
    save_path: Path | str | None = None,
) -> plt.Figure:
    sv = np.asarray(shap_values)
    fv = np.asarray(features)
    names = list(feature_names)

    if sv.ndim == 3:
        vals_c = sv[:, :, class_idx]
    elif sv.ndim == 2:
        vals_c = sv
    else:
        raise ValueError(f"shap_values inválido: shape={sv.shape}")

    if fv.shape != vals_c.shape:
        raise ValueError(f"features shape {fv.shape} != values shape {vals_c.shape}")
    if len(names) != vals_c.shape[1]:
        raise ValueError(f"feature_names ({len(names)}) != n_features ({vals_c.shape[1]})")

    exp = shap.Explanation(values=vals_c, data=fv, feature_names=names)
    plt.figure(figsize=(10, 6))
    shap.plots.beeswarm(exp, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig

def plot_shap_force(
    shap_values: np.ndarray,
    features: np.ndarray,
    feature_names: Sequence[str],
    *,
    base_value: float = 0.0,
    class_idx: int = 1,
    sample_idx: int = 0,
    max_display: int = 10,
    save_path: Optional[Path | str] = None,
) -> plt.Figure:
    """Gera o SHAP force plot estático (matplotlib=True) para um exame específico."""
    sv = np.asarray(shap_values, dtype=np.float64)
    fv = np.asarray(features, dtype=np.float64)
    names = list(feature_names)

    if sv.ndim == 3:
        if sample_idx >= sv.shape[0] or class_idx >= sv.shape[2]:
            raise IndexError(
                f"Índices fora do intervalo para shap_values shape={sv.shape}: "
                f"sample_idx={sample_idx}, class_idx={class_idx}"
            )
        vals_1d = sv[sample_idx, :, class_idx]
    elif sv.ndim == 2:
        if sample_idx >= sv.shape[0]:
            raise IndexError(f"sample_idx={sample_idx} fora do shape={sv.shape}")
        vals_1d = sv[sample_idx, :]
    else:
        raise ValueError(f"shap_values deve ter 2 ou 3 dimensões, recebido shape={sv.shape}")

    if fv.ndim == 2:
        feats_1d = fv[sample_idx, :]
    elif fv.ndim == 1:
        feats_1d = fv
    else:
        raise ValueError(f"features deve ter 1 ou 2 dimensões, recebido shape={fv.shape}")

    if feats_1d.shape != vals_1d.shape:
        raise ValueError(f"features shape {feats_1d.shape} != values shape {vals_1d.shape}")
    if len(names) != vals_1d.shape[0]:
        raise ValueError(f"len(feature_names)={len(names)} != n_features={vals_1d.shape[0]}")

    if len(vals_1d) > max_display:
        order = np.argsort(np.abs(vals_1d))[::-1][:max_display]
        vals_1d = vals_1d[order]
        feats_1d = feats_1d[order]
        names = [names[i] for i in order]

    shap.force_plot(float(base_value), vals_1d, np.round(feats_1d, 4), feature_names=names,
        matplotlib=True, show=False)
    
    fig = plt.gcf()
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
        
    return fig