import h5py
import torch
import numpy as np
import pandas as pd

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional, Sequence

from torch.utils.data import Dataset
from ecg_xai.utils.dataset_config import leads, normalize_lead_name

@dataclass
class ECGSample: 
    exam_id: int
    signal: np.ndarray
    mask: np.ndarray
    label: int
    lead_order: List[int]

class ECGDataset(Dataset):
    def __init__(self,
                 h5_path: Path | str,
                 parquet_path: Path | str,
                 target_length: int = 4096,
                 signal_group: str = "signals",
                 id_col: str = "exam_id",
                 label_col: str = "report_doctor_class",
                 canonical_leads: Sequence[str] = leads,
                 normalize_per_lead: bool = True,
                 valid_exam_ids: Optional[Sequence[int]] = None) -> None:
        
        self.h5_path = Path(h5_path)
        self.parquet_path = Path(parquet_path)
        self.target_length = target_length
        self.signal_group = signal_group
        self.id_col = id_col
        self.label_col = label_col
        self.canonical_leads = canonical_leads
        self.normalize_per_lead = normalize_per_lead
        self._h5_file = Optional[h5py.File] = None

        df = pd.read_parquet(parquet_path)
        df = df.dropna(subset=[id_col, label_col]).copy()
        df[id_col] = df[id_col].astype(np.int64)
        df[label_col] = df[label_col].astype(np.int64)

        if valid_exam_ids is not None:
            allowed = set(int(x) for x in valid_exam_ids)
            df = df[df[id_col].isin(allowed)]

        self.records = df.reset_index(drop=True)

    def _get_h5(self) -> h5py.File:
        if self._h5_file is None:
            self._h5_file = h5py.File(self.h5_path, "r")
        return self._h5_file

    def _reorder_leads(self, signal: np.ndarray, raw_leads: Optional[Sequence[str]]) -> np.ndarray:
        n_leads = len(self.canonical_leads)
        output = np.zeros((n_leads, signal.shape[1]), dtype=np.float32)

        if raw_leads is None:
            usable = min(n_leads, signal.shape[0])
            output[:usable] = signal[:usable]
            return output

        norm_map = {normalize_lead_name(l): id for id, l in enumerate(raw_leads)}
        for target, lead in enumerate(self.canonical_leads):
            src_id = norm_map.get(normalize_lead_name(lead))
            if src_id is not None and src_id < signal.shape[0]:
                output[target] = signal[src_id]

        return output

    def _fit_length(self, signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        c, t = signal.shape
        target = self.target_length
        mask = np.zeros((target,), dtype=np.float32)

        if t == target:
            mask[:] = 1.0
            return signal.astype(np.float32), mask
        if t > target:
            mask[:] = 1.0
            return signal[:, :target].astype(np.float32), mask

        padded = np.zeros((c, target), dtype=np.float32)
        padded[:, :t] = signal.astype(np.float32)
        mask[:t] = 1.0
        return padded, mask
    
    def load_sample_by_exam_id(self, exam_id: int) -> ECGSample:
        h5 = self._get_h5()

        key = f"{self.signal_group}/{int(exam_id)}"
        if key not in h5:
            raise KeyError(f"Objeto '{key}' não encontrado em {self.h5_path}")

        ds = h5[key]
        raw = np.asarray(ds[()], dtype=np.float32)
        if raw.ndim == 1:
            raw = raw[None, :]

        attrs = ds.attrs
        layout = attrs.get("signal_layout", "(n_leads, n_samples)")
        if isinstance(layout, bytes):
            layout = layout.decode("utf-8")
        if "n_samples" in str(layout) and raw.shape[0] > raw.shape[1] and raw.shape[0] > 12:
            raw = raw.T

        raw_leads = attrs.get("lead_order", None)
        if raw_leads is not None:
            raw_leads = [
                x.decode("utf-8") if isinstance(x, bytes) else str(x)
                for x in raw_leads
            ]

        aligned = self._reorder_leads(raw, raw_leads)
        fitted, mask = self._fit_length(aligned)

        if self.normalize_per_lead:
            valid = mask > 0
            for c in range(fitted.shape[0]):
                vals = fitted[c, valid]
                if vals.size > 1:
                    std = float(vals.std())
                    if std > 1e-6:
                        fitted[c, valid] = (vals - float(vals.mean())) / std

        row = self.records[self.records[self.id_col] == int(exam_id)]
        label = int(row[self.label_col].iloc[0]) if not row.empty else -1

        return ECGSample(
            exam_id=int(exam_id),
            signal=fitted,
            mask=mask,
            label=label,
            lead_order=list(self.canonical_leads),
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        row = self.records.iloc[idx]
        exam_id = int(row[self.id_col])
        sample = self.load_sample_by_exam_id(exam_id)
        x = torch.from_numpy(sample.signal)
        y = int(row[self.label_col])
        return x, torch.tensor(y, dtype=torch.long), exam_id

    def close(self) -> None:
        if self._h5_file is not None:
            self._h5_file.close()
            self._h5_file = None
