from pathlib import Path
from dataclasses import dataclass, field
from typing import Tuple

leads: Tuple[str, ...] = (
    "I", "II", "III", "aVL", "aVF", "aVR",
    "V1", "V2", "V3", "V4", "V5", "V6",
)

lead_aliases = {
    "i": "I", "ii": "II", "iii": "III",
    "avl": "aVL", "avf": "aVF", "avr": "aVR",
    "v1": "V1", "v2": "V2", "v3": "V3",
    "v4": "V4", "v5": "V5", "v6": "V6",
}


@dataclass(frozen=True)
class DatasetConfig:
    train_h5_path: Path
    train_parquet_path: Path
    test_h5_path: Path
    test_parquet_path: Path
    target_length: int = 4096
    sampling_hz: int = 400
    signal_group: str = "signals"
    id_col: str = "exam_id"
    label_col: str = "report_doctor_class"
    canonical_leads: Tuple[str, ...] = leads
    class_names: Tuple[int, ...] = (0, 1)
    normalize_per_lead: bool = True
    lime_num_segments: int = 16
    shap_num_segments: int = 8
    checkpoints_dir: Path = field(default_factory=lambda: Path("checkpoints"))

    @classmethod
    def from_dict(cls, cfg: dict) -> DatasetConfig:
        ds = cfg["dataset"]
        exp = cfg.get("explainability", {})
        return cls(
            train_h5_path=Path(ds["train"]["h5_path"]),
            train_parquet_path=Path(ds["train"]["parquet_path"]),
            test_h5_path=Path(ds["test"]["h5_path"]),
            test_parquet_path=Path(ds["test"]["parquet_path"]),
            target_length=int(ds.get("target_length", 4096)),
            sampling_hz=int(ds.get("sampling_hz", 300)),
            signal_group=str(ds.get("signal_group", "signals")),
            id_col=str(ds.get("id_col", "exam_id")),
            label_col=str(ds.get("label_col", "report_doctor_class")),
            canonical_leads=tuple(ds.get("canonical_leads", leads)),
            class_names=tuple(int(c) for c in ds.get("class_names", (0, 1))),
            normalize_per_lead=bool(ds.get("normalize_per_lead", True)),
            lime_num_segments=int(exp.get("lime_num_segments", 16)),
            shap_num_segments=int(exp.get("shap_num_segments", 8)),
            checkpoints_dir=Path(ds.get("checkpoints_dir", "checkpoints")),
        )


def normalize_lead_name(name: str) -> str:
    cleaned = str(name).strip().lower()
    return lead_aliases.get(cleaned, str(name).strip())