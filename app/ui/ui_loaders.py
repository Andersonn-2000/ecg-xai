import torch
import importlib
import numpy as np
import streamlit as st

from typing import Any, Tuple
from ecg_xai.dataset.ecg_dataset import ECGDataset
from ecg_xai.utils.config import load_config

@st.cache_resource
def load_configs(dataset_config: str, models_config: str) -> Tuple[dict[str, Any], dict[str, Any]]:
    dataset_raw = load_config(dataset_config)
    models_raw = load_config(models_config)["models"]
    return dataset_raw, models_raw

@st.cache_resource
def load_dataset(h5_path: str, parquet_path: str, target_length: int, signal_group: str,
                 id_col: str, label_col: str, canonical_leads: Tuple[str, ...], normalize_per_lead: bool) -> ECGDataset:

    return ECGDataset(h5_path=h5_path, parquet_path=parquet_path, target_length=target_length,
                      signal_group=signal_group, id_col=id_col, label_col=label_col,
                      canonical_leads=canonical_leads, normalize_per_lead=normalize_per_lead)

@st.cache_resource
def load_model_checkpoint(module_name: str, class_name: str, params: dict[str, Any], checkpoint_path: str) -> torch.nn.Module:
    module = importlib.import_module(module_name)
    models_cls = getattr(module, class_name)
    model = models_cls(**params)
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model

def binary_probs_from_model(model: torch.nn.Module, batch: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(batch.astype(np.float32))
    with torch.no_grad():
        output = model(tensor).unsqueeze(-1).cpu().numpy()

    clip = np.clip(output, 0.0, 1.0)
    return np.column_stack([1.0 - clip, clip])