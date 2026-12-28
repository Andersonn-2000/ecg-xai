import torch
import random
import numpy as np

import yaml
from pathlib import Path

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

def accuracy(outputs: torch.Tensor, labels: torch.Tensor) -> float:
    predictions = torch.argmax(outputs, dim=1)
    correct_preds = (predictions == labels).sum().item()
    total = labels.size(0)
    return correct_preds / total

def load_config(config_path: Path | str) -> dict:
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    return config