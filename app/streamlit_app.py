import torch
import numpy as np
import streamlit as st

from ecg_xai.dataset.ecg_dataset import ECGDataset
from ecg_xai.explainability.grad_cam import GradCAM, plot_12_lead_gradcam
from ecg_xai.explainability.lime import LimeECGExplainer, plot_lime_explanation
from ecg_xai.explainability.shap import (ShapExplainer,
                                         extract_ecg_segment_features,
                                         plot_shap_bar_by_class,
                                         plot_shap_beeswarm)

from ecg_xai.utils.dataset_config import leads

st.set_page_config(page_title="ECG 12-Lead XAI", layout="wide")
st.title("Interpretability - ECG Quality")

h5_path = st.sidebar.text_input("File .h5", "data/test/signals.h5")
parquet_path = st.sidebar.text_input("File .parquet", "data/test/metadata.parquet")
sampling_hz = st.sidebar.number_input("Sampling Frequency", value=300.0)
technique = st.sidebar.selectbox("Explainability Technique", ["Grad-CAM", "LIME", "SHAP"])
shap_plot_type = st.sidebar.selectbox("SHAP Graph", ["bar", "basewarm"])

model = st.session_state.get("model")
if model is None:
    st.info("Conecte o carregamento do checkpoint do modelo em `st.session_state['model']` para inferência")
    st.stop()

dataset = ECGDataset(h5_path=h5_path, parquet_path=parquet_path)
exam_ids = dataset.records["exam_id"].to_list()
selected_exam = st.sidebar.selectbox("Exam (exam_id)", exam_ids)

sample = dataset.load_sample_by_exam_id(int(selected_exam))
x_tensor = torch.from_numpy(sample.signal).unsqueeze(0)
st.write(f"**Label anotado:** `{sample.label}` | **Shape:** `{sample.signal.shape}`")

def predict_proba_batch(batch_np: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(batch_np).float())
        return torch.softmax(logits, dim=1).cpu().numpy()

if technique == "Grad-CAM":
    cam_engine = GradCAM(model)
    cam, probs = cam_engine.generate(x_tensor, pp=True)
    cam_engine.remove_hooks()
    st.write(f"Probabilidades: `{np.round(probs, 4)}`")
    fig = plot_12_lead_gradcam(sample.signal, cam, sampling_hz=sampling_hz, leads=leads)
    st.pyplot(fig)

elif technique == "LIME":
    target_cls = st.sidebar.selectbox("Target Class", [0, 1])
    explainer = LimeECGExplainer(num_segments=16, num_samples=300)
    exp = explainer.explain(sample.signal, predict_proba_batch, target_class=target_cls)
    fig = plot_lime_explanation(exp, sampling_hz=sampling_hz)
    st.pyplot(fig)

else:
    n_bg = min(24, len(dataset))
    bg_signals = np.stack([dataset[i][0].numpy() for i in range(n_bg)], axis=0)
    bg_feats, feat_names = extract_ecg_segment_features(bg_signals, segments_per_lead=4)
    cur_feats, _ = extract_ecg_segment_features(sample.signal[None, ...], segments_per_lead=4)

    def predict_from_feats(feats: np.ndarray) -> np.ndarray:
        n_rows, total_f = feats.shape
        n_leads = len(leads)
        segs = total_f // n_leads
        t_len = sample.signal.shape[-1]
        edges = np.linspace(0, t_len, segs + 1, dtype=int)
        recon = np.zeros((n_rows, n_leads, t_len), dtype=np.float32)
        for r in range(n_rows):
            col = 0
            for l_idx in range(n_leads):
                for s_idx in range(segs):
                    scale = feats[r, col] / (np.sqrt(np.mean(sample.signal[l_idx, edges[s_idx]:edges[s_idx + 1]] ** 2)) + 1e-6)
                    recon[r, l_idx, edges[s_idx]:edges[s_idx + 1]] = sample.signal[l_idx, edges[s_idx]:edges[s_idx + 1]] * scale
                    col += 1
        return predict_proba_batch(recon)

    shap_exp = ShapExplainer(predict_from_feats, bg_feats, feat_names)
    shap_vals = shap_exp.compute_values(cur_feats, nsamples=80)
    if shap_plot_type == "bar":
        fig = plot_shap_bar_by_class(shap_vals, feat_names)
    else:
        cls_idx = st.sidebar.selectbox("Class for beeswarm", [0, 1], index=1)
        fig = plot_shap_beeswarm(shap_vals, cur_feats, feat_names, class_idx=cls_idx)
    st.pyplot(fig)