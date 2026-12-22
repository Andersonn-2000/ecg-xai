import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Callable, List, Sequence

@dataclass
class LimeExplanation:
    segment_weights: np.ndarray
    probabilities: np.ndarray
    predicted_class: int
    segement_bounds: List[tuple]

class LimeECGExplainer:
    def __init__(self, num_segments: int = 16, num_samples: int = 400, seed: int = 42) -> None:
        self.num_segments = num_segments
        self.num_samples = num_samples
        self.rng = np.random.default_rng(seed)

    def explain(self,
                signal: np.ndarray,
                predict_proba_fn: Callable[[np.ndarray], np.ndarray],
                target_class: int,
                baseline_mode: str = "mean") -> LimeExplanation:

        _, total_len = signal.shape
        edges = np.linspace(0, total_len, self.num_segments + 1, dtype=int)
        bounds = [(int(edges[i]), int(edges[i + 1])) for i in range(self.num_segments)]

        if baseline_mode == "zeros":
            baseline = np.zeros_like(signal)
        else:
            baseline = np.repeat(signal.mean(axis=1, keepdims=True), total_len, axis=1)

        masks = self.rng.integers(0, 2, size=(self.num_samples, self.num_segments)).astype(np.float32)
        masks[0] = 1.0

        perturbed = np.empty((self.num_samples, signal.shape[0], total_len), dtype=np.float32)
        for i in range(self.num_samples):
            x_pert = baseline.copy()
            for s_idx, (start, end) in enumerate(bounds):
                if masks[i, s_idx] > 0.5:
                    x_pert[:, start:end] = signal[:, start:end]
            perturbed[i] = x_pert

        probs_all = predict_proba_fn(perturbed)
        orig_probs = probs_all[0]
        y_target = probs_all[:, target_class]

        distances = np.linalg.norm(1.0 - masks, axis=1) / np.sqrt(self.num_segments)
        weights = np.exp(-(distances ** 2) / (0.25 ** 2))

        w_sqrt = np.sqrt(weights)[:, None]
        X_design = np.column_stack([np.ones(self.num_samples), masks]) * w_sqrt
        y_target_w = y_target * w_sqrt[:, 0]
        reg = np.eye(X_design.shape[1]) * 1e-3
        reg[0, 0] = 0.0
        beta = np.linalg.solve(X_design.T @ X_design + reg, X_design.T @ y_target_w)

        return LimeExplanation(
            segment_weights=beta[1:],
            probabilities=orig_probs,
            predicted_class=int(np.argmax(orig_probs)),
            segment_bounds=bounds,
        )

def plot_lime_explanation(exp: LimeExplanation,
                          sampling_hz: float = 300.0,
                          class_names: Sequence[str] = ("class 0", "class 1"),
                          top_k: int = 8) -> plt.figure:

    fig, (ax_prob, ax_feat) = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1, 1.6]})
    y_pos = np.arange(len(class_names))
    colors = ["#2563eb" if i == 0 else "#ea580c" for i in range(len(class_names))]
    ax_prob.barh(y_pos, exp.probabilities, color=colors)
    ax_prob.set_yticks(y_pos)
    ax_prob.set_yticklabels(class_names)
    ax_prob.set_xlim(0, 1.0)
    ax_prob.set_xlabel("Probabilidade")
    ax_prob.set_title("Prediction probabilities")

    order = np.argsort(np.abs(exp.segment_weights))[::-1][:top_k][::-1]
    labels = [
        f"{exp.segment_bounds[i][0]/sampling_hz:.2f}-{exp.segment_bounds[i][1]/sampling_hz:.2f}s"
        for i in order
    ]
    vals = exp.segment_weights[order]
    bar_colors = ["#ea580c" if v >= 0 else "#2563eb" for v in vals]
    ax_feat.barh(np.arange(len(order)), vals, color=bar_colors)
    ax_feat.axvline(0, color="#374151", linewidth=0.9)
    ax_feat.set_yticks(np.arange(len(order)))
    ax_feat.set_yticklabels(labels)
    ax_feat.set_xlabel("Peso LIME")
    ax_feat.set_title("Segmentos mais influentes")

    fig.tight_layout()
    return fig