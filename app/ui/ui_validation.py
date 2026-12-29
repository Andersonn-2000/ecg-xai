from typing import Any

import streamlit as st
import torch

from ecg_xai.dataset.ecg_dataset import ECGDataset
from app.ui.ui_loaders import compute_lead_importance_scores
from ecg_xai.utils.dataset_config import DatasetConfig
from ecg_xai.utils.validation_db import ValidationStore

artifacts_options = (

    "none",
    "baseline_wander",
    "muscle_emg",
    "powerline_interference",
    "electrode_contact",
    "saturation_clipping"
)


def render_validation_tab(
    *,
    dataset: ECGDataset,
    dataset_cfg: DatasetConfig,
    store: ValidationStore,
    model: torch.nn.Module,
    model_name: str,
    ckpt_path: str,
    xai_method: str,
    split_choice: str,
    exam_id: int,
    threshold: float,
    reviewer_id: str,
) -> None:
    sample = dataset.load_sample_by_exam_id(exam_id)
    with torch.no_grad():
        prob_1 = float(model(torch.from_numpy(sample.signal).unsqueeze(0)).squeeze().item())
    pred_class = 1 if prob_1 >= threshold else 0

    col_info1, col_info2, col_info3, col_info4 = st.columns(4)
    col_info1.metric("exam_id", exam_id)
    col_info2.metric("Classe prevista", f"{pred_class}")
    col_info3.metric("Probabilidade (classe 1)", f"{prob_1:.3f}")
    col_info4.metric("Rótulo no parquet", f"{sample.label}")

    scores, figs, used_fallback = compute_lead_importance_scores(
        signal=sample.signal,
        model=model,
        method=xai_method,
        target_class=pred_class,
        sampling_hz=float(dataset_cfg.sampling_hz),
        lime_segments=dataset_cfg.lime_num_segments,
        shap_segments=dataset_cfg.shap_num_segments,
        canonical_leads=dataset_cfg.canonical_leads,
    )

    for label, fig in figs:
        st.caption(label)
        st.pyplot(fig, clear_figure=True)

    sorted_leads = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    highlighted = [lead for lead, score in sorted_leads[:3] if score >= 0.4]

    existing = store.get_validation(
        exam_id=exam_id,
        dataset_split=split_choice,
        model_name=model_name,
        xai_method=xai_method,
        reviewer_id=reviewer_id,
    )

    st.subheader("Validação das derivações apontadas pelo modelo")
    if used_fallback:
        st.caption(
            "Nota: destaque baseado em fallback RMS (sem camada convolucional compatível)."
        )

    with st.form("validation_form"):
        lead_inputs: list[dict[str, Any]] = []
        for lead in dataset_cfg.canonical_leads:
            is_highlighted = lead in highlighted
            prev_lead = existing["leads"].get(lead) if existing else None
            default_match = (
                bool(prev_lead["matches_clinical_reality"]) if prev_lead is not None else False
            )
            default_art = prev_lead["artifact_type"] if prev_lead else "none"

            r_col1, r_col2, r_col3, r_col4, r_col5 = st.columns([1, 1.2, 1.2, 1.5, 2])
            r_col1.write(f"**{lead}**")
            r_col2.caption(f"XAI: {scores.get(lead, 0.0):.2f}")
            r_col3.caption("Apontada" if is_highlighted else "—")
            matches = r_col4.checkbox(
                "Condiz com a clínica",
                value=default_match,
                key=f"match_{exam_id}_{lead}",
            )
            art = r_col5.selectbox(
                "Artefato",
                artifacts_options,
                index=artifacts_options.index(default_art)
                if default_art in artifacts_options
                else 0,
                key=f"art_{exam_id}_{lead}",
                label_visibility="collapsed",
            )
            lead_inputs.append(
                {
                    "lead_name": lead,
                    "model_highlighted": is_highlighted,
                    "matches_clinical_reality": matches,
                    "artifact_type": art,
                }
            )

        notes = st.text_area(
            "Observações clínicas (opcional)",
            value=existing["notes"] if existing else "",
        )
        submitted = st.form_submit_button("Salvar validação")

    if submitted:
        val_id = store.save_validation(
            exam_id=exam_id,
            model_name=model_name,
            xai_method=xai_method,
            predicted_class=pred_class,
            predicted_prob=prob_1,
            reviewer_id=reviewer_id,
            lead_rows=lead_inputs,
            dataset_split=split_choice,
            checkpoint_ref=ckpt_path,
            threshold=threshold,
            notes=notes,
        )
        st.success(f"Validação salva com sucesso (ID #{val_id}).")