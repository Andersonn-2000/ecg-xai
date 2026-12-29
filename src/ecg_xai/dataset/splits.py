import numpy as np
import pandas as pd

from dataclasses import dataclass
from typing import Dict, Tuple, Generator
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold, train_test_split

from ecg_xai.dataset.ecg_dataset import ECGDataset
from ecg_xai.utils.dataset_config import DatasetConfig

@dataclass
class ECGDataloaders:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    train_dataset: ECGDataset
    val_dataset: ECGDataset
    test_dataset: ECGDataset


def build_stratified_train_val_splits(
    parquet_path: str,
    id_col: str = "exam_id",
    label_col: str = "report_doctor_class",
    val_size: float = 0.15,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    
    df = pd.read_parquet(parquet_path).dropna(subset=[id_col, label_col]).copy()
    df[id_col] = df[id_col].astype(np.int64)
    df[label_col] = df[label_col].astype(np.int64)
    df = df.drop_duplicates(subset=[id_col], keep="first").reset_index(drop=True)

    exam_ids = df[id_col].to_numpy()
    labels = df[label_col].to_numpy()

    train_ids, val_ids, _, _ = train_test_split(
        exam_ids,
        labels,
        test_size=val_size,
        stratify=labels,
        random_state=seed,
    )
    return {"train": train_ids, "val": val_ids}


def build_dataloaders(
    config: DatasetConfig,
    val_size: float = 0.15,
    batch_size: int = 32,
    num_workers: int = 4,
    pin_memory: bool = False,
    seed: int = 42,
) -> ECGDataloaders:
    
    splits = build_stratified_train_val_splits(
        parquet_path=str(config.train_parquet_path),
        id_col=config.id_col,
        label_col=config.label_col,
        val_size=val_size,
        seed=seed,
    )

    train_kwargs = dict(
        h5_path=config.train_h5_path,
        parquet_path=config.train_parquet_path,
        target_length=config.target_length,
        signal_group=config.signal_group,
        id_col=config.id_col,
        label_col=config.label_col,
        canonical_leads=config.canonical_leads,
        normalize_per_lead=config.normalize_per_lead,
    )

    train_ds = ECGDataset(valid_exam_ids=splits["train"], **train_kwargs)
    val_ds = ECGDataset(valid_exam_ids=splits["val"], **train_kwargs)
    test_ds = ECGDataset(
        h5_path=config.test_h5_path,
        parquet_path=config.test_parquet_path,
        target_length=config.target_length,
        signal_group=config.signal_group,
        id_col=config.id_col,
        label_col=config.label_col,
        canonical_leads=config.canonical_leads,
        normalize_per_lead=config.normalize_per_lead,
    )

    loader_common = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )

    train_loader = DataLoader(dataset=train_ds, shuffle=True, **loader_common)
    val_loader = DataLoader(dataset=val_ds, shuffle=False, **loader_common)
    test_loader = DataLoader(dataset=test_ds, shuffle=False, **loader_common)

    return ECGDataloaders(
        train=train_loader,
        val=val_loader,
        test=test_loader,
        train_dataset=train_ds,
        val_dataset=val_ds,
        test_dataset=test_ds,
    )


def iter_kfold_dataset(
    config: DatasetConfig,
    n_splits: int = 5,
    seed: int = 42,
) -> Generator[Tuple[int, ECGDataset, ECGDataset], None, None]:
    
    common_kwargs = dict(
        h5_path=config.train_h5_path,
        parquet_path=config.train_parquet_path,
        target_length=config.target_length,
        signal_group=config.signal_group,
        id_col=config.id_col,
        label_col=config.label_col,
        canonical_leads=config.canonical_leads,
        normalize_per_lead=config.normalize_per_lead,
    )

    base_ds = ECGDataset(**common_kwargs)
    exam_ids = base_ds.records[config.id_col].to_numpy()
    labels = base_ds.records[config.label_col].to_numpy()
    base_ds.close()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (train_idx, val_idx) in enumerate(skf.split(exam_ids, labels)):
        train_ds = ECGDataset(**common_kwargs, valid_exam_ids=exam_ids[train_idx])
        val_ds = ECGDataset(**common_kwargs, valid_exam_ids=exam_ids[val_idx])
        yield fold, train_ds, val_ds