import shap
import numpy as np
import matplotlib.pyplot as plt
from typing import Callable, List, Sequence
from ecg_xai.utils.dataset_config import leads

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
    def __init__(self,
                 predict_proba_from_features_fn: Callable[[np.ndarray], np.ndarray],
                 background_feaures: np.ndarray,
                 feature_names: Sequence[str]) -> None:

        self.feature_names = list(feature_names)
        bg = shap.sample(background_feaures, min(50, len(background_feaures)))
        self.explainer = shap.KernelExplainer(predict_proba_from_features_fn, bg)

    def compute_values(self, features: np.ndarray, n_samples: int = 120) -> np.ndarray:
        raw_val = self.explainer.shap_values(features, nsample=n_samples, silent=True)
        if isinstance(raw_val, list):
            vals = np.stack(raw_val, axis=-1)

        else: vals = np.asarray(raw_val)

        return vals

def plot_shap_bar_by_class(
    shap_values: np.ndarray,
    feature_names: Sequence[str],
    class_names: Sequence[str] = ("Class 0", "Class 1"),
    max_display: int = 15,
) -> plt.Figure:

    mean_abs = np.mean(np.abs(shap_values), axis=0)  # (F, K)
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
) -> plt.Figure:

    vals_c = shap_values[:, :, class_idx]
    exp = shap.Explanation(
        values=vals_c,
        data=features,
        feature_names=list(feature_names),
    )
    fig = plt.figure(figsize=(10, 6))
    shap.plots.beeswarm(exp, max_display=max_display, show=False)
    fig.tight_layout()
    return fig