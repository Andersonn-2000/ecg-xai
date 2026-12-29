import sys
import streamlit as st
from pathlib import Path

_app_dir = Path(__file__).resolve().parent.parent
_root_dir = _app_dir.parent
_src_dir = _root_dir / "src"

for _p in (str(_app_dir), str(_src_dir)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ecg_xai.utils.dataset_config import DatasetConfig
from ecg_xai.utils.validation_db import ValidationStore
from app.ui.ui_cohort import render_cohort_shap_beeswarm_tab
from app.ui.ui_loaders import load_configs, load_dataset, load_model_checkpoint
from app.ui.ui_validation import render_validation_tab


def main() -> None:
    st.set_page_config(page_title="ECG XAI — Validação Clínica", layout="wide")
    st.title("Validação Manual de Derivações Apontadas por XAI")

    ds_cfg_path = st.sidebar.text_input("Config dataset", "configs/dataset.yaml")
    models_cfg_path = st.sidebar.text_input("Config modelos", "configs/models.yaml")
    db_path = st.sidebar.text_input("Banco SQLite", "validations/ecg_xai_validations.db")

    ds_raw, models_raw = load_configs(ds_cfg_path, models_cfg_path)
    dataset_cfg = DatasetConfig.from_dict(ds_raw)
    store = ValidationStore(db_path=db_path)

    reviewer_id = st.sidebar.text_input(
        "Identificação da profissional (ID/nome)", value="dra_01"
    ).strip()
    if not reviewer_id:
        st.warning("Informe a identificação da profissional na barra lateral para registrar validações.")
        st.stop()

    split_choice = st.sidebar.selectbox("Conjunto", ("test", "train"))
    if split_choice == "test":
        h5_path, pq_path = str(dataset_cfg.test_h5_path), str(dataset_cfg.test_parquet_path)
    else:
        h5_path, pq_path = str(dataset_cfg.train_h5_path), str(dataset_cfg.train_parquet_path)

    dataset = load_dataset(
        h5_path=h5_path,
        parquet_path=pq_path,
        target_length=dataset_cfg.target_length,
        signal_group=dataset_cfg.signal_group,
        id_col=dataset_cfg.id_col,
        label_col=dataset_cfg.label_col,
        canonical_leads=dataset_cfg.canonical_leads,
        normalize_per_lead=dataset_cfg.normalize_per_lead,
    )

    model_name = st.sidebar.selectbox("Modelo", list(models_raw.keys()))
    model_spec = models_raw[model_name]
    default_ckpt = Path(dataset_cfg.checkpoints_dir) / model_name / "best_model.pt"
    ckpt_path = st.sidebar.text_input("Checkpoint (.pt)", str(default_ckpt))
    threshold = st.sidebar.slider("Limiar de decisão", 0.1, 0.9, 0.5, 0.05)
    xai_method = st.sidebar.selectbox("Método XAI", ("grad_cam", "lime", "shap"))

    exam_ids = dataset.records[dataset_cfg.id_col].tolist()
    if not exam_ids:
        st.error("Nenhum exame encontrado no arquivo parquet selecionado.")
        st.stop()

    exam_id = int(st.sidebar.selectbox("Exame (exam_id)", exam_ids))

    stats = store.summary_counts(reviewer_id=reviewer_id)
    c1, c2 = st.sidebar.columns(2)
    c1.metric("Exames revisados", stats["total"])
    ratio = (stats["leads_matched"] / stats["leads_checked"]) if stats["leads_checked"] else 0.0
    c2.metric("Derivações OK", f"{ratio:.0%}")

    if st.sidebar.button("Exportar Parquet"):
        p_exams, p_leads = store.export_parquet()
        st.sidebar.success(f"Exportado: {p_exams.name}, {p_leads.name}")

    if not Path(ckpt_path).exists():
        st.error(f"Checkpoint não encontrado em: {ckpt_path}")
        st.stop()

    model = load_model_checkpoint(
        module_name=model_spec["module"],
        class_name=model_spec["class_name"],
        params=model_spec["params"],
        ckpt_path=ckpt_path,
    )

    tab_validacao, tab_coorte = st.tabs(["Validação por exame", "Análise global (Beeswarm)"])

    with tab_validacao:
        render_validation_tab(
            dataset=dataset,
            dataset_cfg=dataset_cfg,
            store=store,
            model=model,
            model_name=model_name,
            ckpt_path=ckpt_path,
            xai_method=xai_method,
            split_choice=split_choice,
            exam_id=exam_id,
            threshold=threshold,
            reviewer_id=reviewer_id,
        )

    with tab_coorte:
        render_cohort_shap_beeswarm_tab(
            dataset=dataset,
            model=model,
            model_name=model_name,
            shap_segments=dataset_cfg.shap_num_segments,
            canonical_leads=dataset_cfg.canonical_leads,
        )


if __name__ == "__main__":
    main()