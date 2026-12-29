import torch
import numpy as np
import streamlit as st

from ecg_xai.explainability.grad_cam import GradCAM, plot_12_lead_gradcam
from ecg_xai.explainability.lime import LimeECGExplainer, plot_lime_explanation
from ecg_xai.explainability.shap import (ShapExplainer, extract_ecg_segment_features,
                                         plot_shap_bar_by_class, plot_shap_force)

from app.ui.ui_loaders import binary_probs_from_model
from typing import Any, Tuple


def compute_lead_importance_scores(
    signal: np.ndarray,
    model: torch.nn.Module,
    method: str,
    target_class: int,
    sampling_hz: float,
    lime_segments: int,
    shap_segments: int,
    canonical_leads: Tuple[str, ...],
) -> tuple[dict[str, float], list[tuple[str, Any]], bool]:
    x = torch.from_numpy(signal).unsqueeze(0)

    if method == "grad_cam":
        try:
            cam_engine = GradCAM(model)
            try:
                cam, probs = cam_engine.generate(x, target_class=target_class, pp=True)
            finally:
                cam_engine.remove_hooks()
            fig = plot_12_lead_gradcam(
                signal=signal,
                cam=cam,
                sampling_hz=sampling_hz,
                leads=canonical_leads,
                title=f"Grad-CAM 1D (classe alvo={target_class} | p={probs[target_class]:.3f})",
            )
            scores = {lead: float(np.mean(cam)) for lead in canonical_leads}
            return scores, [("Grad-CAM++ 1D", fig)], False
        except ValueError as exc:
            st.warning(
                f"Grad-CAM indisponível para esta arquitetura ({exc}). Usando energia RMS como fallback."
            )
            rms = np.sqrt(np.mean(signal ** 2, axis=1))
            norm = rms / (rms.max() + 1e-8)
            scores = {lead: float(norm[i]) for i, lead in enumerate(canonical_leads)}
            return scores, [], True

    if method == "lime":
        explainer = LimeECGExplainer(num_segments=lime_segments, num_samples=200, seed=42)
        exp = explainer.explain(
            signal=signal,
            predict_proba_fn=lambda arr: binary_probs_from_model(model, arr),
            target_class=target_class,
        )
        fig = plot_lime_explanation(
            exp, sampling_hz=sampling_hz, class_names=("Classe 0", "Classe 1")
        )
        lead_weights = np.zeros(signal.shape[0], dtype=np.float32)
        for (s0, s1), w in zip(exp.segment_bounds, exp.segment_weights):
            seg_energy = np.sqrt(np.mean(signal[:, s0:s1] ** 2, axis=1)) + 1e-6
            lead_weights += np.abs(w) * seg_energy
        norm = lead_weights / (lead_weights.max() + 1e-8)
        scores = {lead: float(norm[i]) for i, lead in enumerate(canonical_leads)}
        return scores, [("LIME", fig)], False

    feats_x, feat_names = extract_ecg_segment_features(
        signal[None, :, :], segments_per_lead=shap_segments, lead_names=canonical_leads
    )
    bg_signals = np.repeat(signal.mean(axis=1, keepdims=True)[None, :, :], 12, axis=0)
    feats_bg, _ = extract_ecg_segment_features(
        bg_signals, segments_per_lead=shap_segments, lead_names=canonical_leads
    )

    def predict_from_feats(feat_batch: np.ndarray) -> np.ndarray:
        n_samples = feat_batch.shape[0]
        synth = np.zeros((n_samples, signal.shape[0], signal.shape[1]), dtype=np.float32)
        edges = np.linspace(0, signal.shape[1], shap_segments + 1, dtype=int)
        col = 0
        for li in range(signal.shape[0]):
            for si in range(shap_segments):
                s0, s1 = edges[si], edges[si + 1]
                rms_target = feat_batch[:, col][:, None]
                base_seg = signal[li, s0:s1][None, :]
                base_rms = np.sqrt(np.mean(base_seg ** 2, axis=1, keepdims=True)) + 1e-6
                synth[:, li, s0:s1] = base_seg * (rms_target / base_rms)
                col += 1
        return binary_probs_from_model(model, synth)

    shap_exp = ShapExplainer(predict_from_feats, feats_bg, feat_names)
    shap_vals = shap_exp.compute_values(feats_x, n_samples=80)
    base_val = float(np.mean(predict_from_feats(feats_bg)[:, target_class]))

    fig_bar = plot_shap_bar_by_class(
        shap_vals, feat_names, class_names=("Classe 0", "Classe 1")
    )
    fig_force = plot_shap_force(
        shap_values=shap_vals,
        features=feats_x,
        feature_names=feat_names,
        base_value=base_val,
        class_idx=target_class,
        sample_idx=0,
        max_display=10,
    )

    figs = [
        ("SHAP — Importância por classe (Bar)", fig_bar),
        ("SHAP — Contribuição local do exame (Force)", fig_force),
    ]

    per_lead = np.zeros(signal.shape[0], dtype=np.float64)
    mean_abs = np.mean(np.abs(shap_vals), axis=(0, 2))
    for idx, val in enumerate(mean_abs):
        per_lead[idx // shap_segments] += float(val)
    norm = per_lead / (per_lead.max() + 1e-8)
    scores = {lead: float(norm[i]) for i, lead in enumerate(canonical_leads)}
    return scores, figs, False