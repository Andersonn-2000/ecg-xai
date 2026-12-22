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

def build_stratified_exam_splits(parquet_path: str,
                                 id_col: str = "exam_id",
                                 label_col: str = "report_doctor_class",
                                 val_size: float = 0.15,
                                 test_size: float = 0.15,
                                 seed: int = 42) -> Dict[str, np.ndarray]:
    
    df = pd.read_parquet(parquet_path).dropna(subset=[id_col, label_col]).copy()
    df[id_col] = df[id_col].astype(np.int64)
    df[label_col] = df[label_col].astype(np.int64)
    df = df.drop_duplicates(subset=[id_col], keep="first").reset_index(drop=True)

    exams_id = df[id_col].to_numpy()
    labels = df[label_col].to_numpy()

    train_val_ids, test_ids, train_val_y, _ = train_test_split(
        exams_id, labels, test_size=test_size, stratify=labels, random_state=seed)

    rel_val = val_size / (1.0 - test_size)
    train_ids, val_ids, _, _ = train_test_split(
        train_val_ids, train_val_y, test_size=rel_val, stratify=train_val_y, random_state=seed)

    return {"train": train_ids, "test": test_ids, "val": val_ids}

def build_datataloaders(config: DatasetConfig,
                        batch_size: int = 32,
                        num_workers: int = 4,
                        seed: int = 42) -> ECGDataloaders:

    splits = build_stratified_exam_splits(parquet_path=config.parquet_path,
                                          id_col=config.id_col,
                                          label_col=config.label_col,
                                          seed=seed)
    common_wargs = dict(
        h5_path = config.h5_path,
        parquet_path = config.parquet_path,
        target_length = config.target_length,
        signal_group = config.signal_group,
        id_col = config.id_col,
        label_col = config.label_col,
        canonical_leads = config.canonical_leads
    )

    train_ds = ECGDataset(valid_exam_ids=splits["train"], **common_wargs)
    val_ds = ECGDataset(valid_exam_ids=splits["val"], **common_wargs)
    test_ds = ECGDataset(valid_exam_ids=splits["test"], **common_wargs)

    train_loader = DataLoader(dataset=train_ds,
                              batch_size=batch_size,
                              shuffle=True,
                              num_workers=num_workers,
                              pin_memory=False,
                              persistent_workers=num_workers > 0)

    test_loader = DataLoader(dataset=test_ds,
                             batch_size=batch_size,
                             shuffle=False,
                             num_workers=num_workers,
                             pin_memory=False,
                             persistent_workers=num_workers > 0)

    val_loader = DataLoader(dataset=val_ds,
                            batch_size=batch_size,
                            shuffle=False,
                            num_workers=num_workers,
                            pin_memory=False,
                            persistent_workers=num_workers > 0)

    return ECGDataloaders(train=train_loader, val=val_loader, test=test_loader,
                          train_dataset=train_ds, val_dataset=val_ds, test_dataset=test_ds)

def iter_kfold_dataset(config: DatasetConfig, n_splits: int = 5, seed: int = 42) -> Generator[Tuple[int, ECGDataset, ECGDataset]]:

    common_kwargs = dict(
            h5_path = config.h5_path,
            parquet_path = config.parquet_path,
            target_length = config.target_length,
            signal_group = config.signal_group,
            id_col = config.id_col,
            label_col = config.label_col,
            canonical_leads = config.canonical_leads)
    
    base_ds = ECGDataset(**common_kwargs)

    exams_id = base_ds.records[config.id_col].to_numpy()
    labels = base_ds.records[config.label_col].to_numpy()
    base_ds.close()
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (train_idx, val_idx) in enumerate(skf.split(exams_id, labels)):
        train_ds = ECGDataset(**common_kwargs, valid_exam_ids=exams_id[train_idx])
        val_ds = ECGDataset(**common_kwargs, valid_exam_ids=exams_id[val_idx])

        yield fold, train_ds, val_ds