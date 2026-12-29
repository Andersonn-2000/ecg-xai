import torch
import numpy as np
import streamlit as st

from ecg_xai.dataset.ecg_dataset import ECGDataset
from ecg_xai.explainability.shap import ShapExplainer, extract_ecg_segment_features, plot_shap_beeswarm
from app.ui.ui_loaders import binary_probs_from_model

from typing import Tuple


def render_cohort_shap_beeswarm_tab(
    dataset: ECGDataset,
    model: torch.nn.Module,
    model_name: str,
    shap_segments: int,
    canonical_leads: Tuple[str, ...],
) -> None:
    st.subheader("Análise global de coorte — SHAP Beeswarm")
    cohort_size = st.slider(
        "Tamanho da coorte (amostras)", min_value=8, max_value=64, value=24, step=8
    )
    max_display = st.slider("Top-K features exibidas", min_value=5, max_value=36, value=15, step=1)
    class_idx = st.selectbox("Classe alvo para o beeswarm", (0, 1), index=1)

    if st.button("Gerar SHAP Beeswarm da coorte"):
        n_avail = min(cohort_size, len(dataset))
        if n_avail < 2:
            st.warning("São necessárias pelo menos 2 amostras para gerar o beeswarm.")
            return

        signals = np.stack([dataset[i].signal for i in range(n_avail)], axis=0)
        feats_x, feat_names = extract_ecg_segment_features(
            signals, segments_per_lead=shap_segments, lead_names=canonical_leads
        )
        bg_signals = np.repeat(signals.mean(axis=0, keepdims=True), 8, axis=0)
        feats_bg, _ = extract_ecg_segment_features(
            bg_signals, segments_per_lead=shap_segments, lead_names=canonical_leads
        )

        def predict_from_feats(feat_batch: np.ndarray) -> np.ndarray:
            n_samples = feat_batch.shape[0]
            synth = np.zeros(
                (n_samples, signals.shape[1], signals.shape[2]), dtype=np.float32
            )
            edges = np.linspace(0, signals.shape[2], shap_segments + 1, dtype=int)
            col = 0
            for li in range(signals.shape[1]):
                for si in range(shap_segments):
                    s0, s1 = edges[si], edges[si + 1]
                    rms_target = feat_batch[:, col][:, None]
                    base_seg = signals[:n_samples, li, s0:s1]
                    base_rms = np.sqrt(np.mean(base_seg ** 2, axis=1, keepdims=True)) + 1e-6
                    synth[:, li, s0:s1] = base_seg * (rms_target / base_rms)
                    col += 1
            return binary_probs_from_model(model, synth)

        with st.spinner("Calculando valores SHAP da coorte em CPU..."):
            shap_exp = ShapExplainer(predict_from_feats, feats_bg, feat_names)
            shap_vals = shap_exp.compute_values(feats_x, n_samples=50)

        fig = plot_shap_beeswarm(
            shap_values=shap_vals,
            features=feats_x,
            feature_names=feat_names,
            class_idx=class_idx,
            max_display=max_display,
        )
        st.session_state["cohort_beeswarm"] = {
            "fig": fig,
            "model_name": model_name,
            "n_avail": n_avail,
            "class_idx": class_idx,
        }

    cached = st.session_state.get("cohort_beeswarm")
    if cached is not None:
        st.caption(
            f"Último gráfico gerado — Modelo: {cached['model_name']} | "
            f"N={cached['n_avail']} | classe={cached['class_idx']}"
        )
        st.pyplot(cached["fig"], clear_figure=False)