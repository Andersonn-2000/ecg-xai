import torch
import torch.nn as nn
import seaborn as sns
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
from pathlib import Path
from typing import Sequence

class EvaluateModel:
    def __init__(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        device: str = "cpu",
        classes: Sequence[str] = ("0", "1"),
        threshold: float = 0.5,
    ) -> None:
        
        self.model = model.to(device)
        self.test_loader = test_loader
        self.device = device
        self.classes = list(classes)
        self.threshold = threshold

    @torch.no_grad()
    def predict_dataset(self) -> tuple[list[int], list[int]]:
        self.model.eval()
        all_labels: list[int] = []
        all_predictions: list[int] = []

        for signals, labels in self.test_loader:
            signals = signals.to(self.device)
            outputs = self.model(signals)
            probs = outputs.squeeze(-1)
            preds = (probs >= self.threshold).long()

            all_labels.extend(labels.cpu().numpy().tolist())
            all_predictions.extend(preds.cpu().numpy().tolist())

        return all_labels, all_predictions

    def save_report(self, output_path: Path | str) -> str:
        labels, predictions = self.predict_dataset()
        report = classification_report(labels, predictions, target_names=self.classes,
                                       labels=list(range(len(self.classes))), zero_division=0)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8")
        return report

    def conf_matrix(self, output_path: Path | str) -> None:
        labels, predictions = self.predict_dataset()
        matrix = confusion_matrix(labels, predictions, labels=list(range(len(self.classes))))

        plt.figure(figsize=(10, 6))
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Purples", xticklabels=self.classes, yticklabels=self.classes)
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.tight_layout()

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out, dpi=300)
        plt.close()

    def load_weights(self, checkpoint_path: Path | str) -> nn.Module:
        state_dict = torch.load(Path(checkpoint_path), map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        return self.mode