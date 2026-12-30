import sys
import streamlit as st

from pathlib import Path

_root_dir = Path(__file__).resolve().parent.parent.parent
_src_dir = _root_dir / "src"
for _p in (str(_root_dir), str(_src_dir)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.ui.ui_cohort import render_cohort_shap_beeswarm_tab
from app.ui.ui_loaders import load_configs, load_dataset, load_model_checkpoint
from app.ui.ui_validation import render_validation_tab

from ecg_xai.utils.dataset_config import DatasetConfig
from ecg_xai.utils.validation_db import ValidationStore


def _build_exam_queue(*, exam_ids: list[int], store: ValidationStore, split_choice: str,
                        model_name: str, xai_method: str, reviewer_id: str) -> list[int]:

    """Prioriza exames ainda não validados; se todos já foram revisados, retorna a lista completa."""
    pending_ids = [
        eid
        for eid in exam_ids
        if store.get_validation(
            exam_id=eid,
            dataset_split=split_choice,
            model_name=model_name,
            xai_method=xai_method,
            reviewer_id=reviewer_id,
        )

        is None
    ]
    return pending_ids if pending_ids else exam_ids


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

    exam_ids = [int(x) for x in dataset.records[dataset_cfg.id_col].tolist()]
    if not exam_ids:
        st.error("Nenhum exame encontrado no arquivo parquet selecionado.")
        st.stop()

    queue_key = f"queue_{reviewer_id}_{split_choice}_{model_name}_{xai_method}"
    idx_key = f"{queue_key}_idx"
    if queue_key not in st.session_state:
        st.session_state[queue_key] = _build_exam_queue(
            exam_ids=exam_ids,
            store=store,
            split_choice=split_choice,
            model_name=model_name,
            xai_method=xai_method,
            reviewer_id=reviewer_id,
        )

        st.session_state[idx_key] = 0

    queue: list[int] = st.session_state[queue_key]
    idx = min(max(int(st.session_state.get(idx_key, 0)), 0), len(queue) - 1)
    st.session_state[idx_key] = idx
    exam_id = queue[idx]

    st.sidebar.markdown("---")
    st.sidebar.caption(f"Fila sequencial: exame {idx + 1} de {len(queue)} (ID: {exam_id})")
    nav_prev, nav_next = st.sidebar.columns(2)
    if nav_prev.button("◀ Anterior", disabled=(idx == 0), use_container_width=True):
        st.session_state[idx_key] = idx - 1
        st.rerun()
    if nav_next.button("Próximo ▶", disabled=(idx >= len(queue) - 1), use_container_width=True):
        st.session_state[idx_key] = idx + 1
        st.rerun()

    if st.sidebar.button("Recarregar pendentes", use_container_width=True):
        st.session_state.pop(queue_key, None)
        st.session_state.pop(idx_key, None)
        st.rerun()

    with st.sidebar.expander("Ir para um exam_id específico"):
        jump_id = st.selectbox("Exame (auditoria)", exam_ids, index=exam_ids.index(exam_id))
        if st.button("Abrir exame", use_container_width=True):
            if jump_id in queue:
                st.session_state[idx_key] = queue.index(jump_id)
            else:
                st.session_state[queue_key] = exam_ids
                st.session_state[idx_key] = exam_ids.index(jump_id)
            st.rerun()

    stats = store.summary_counts(reviewer_id=reviewer_id)
    c1, c2 = st.sidebar.columns(2)
    c1.metric("Exames revisados", stats["total"])
    ratio = (stats["leads_matched"] / stats["leads_checked"]) if stats["leads_checked"] else 0.0
    c2.metric("Derivações OK", f"{ratio:.0%}")

    if st.sidebar.button("Exportar Parquet", use_container_width=True):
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

    def _advance_queue() -> None:
        if idx + 1 < len(queue):
            st.session_state[idx_key] = idx + 1
            st.rerun()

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
            on_saved=_advance_queue,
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