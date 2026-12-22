import torch
import torch.nn as nn
import seaborn as sns
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

class EvaluateModel:

    classes = [0, 1]

    def __init__(self, model: nn.Module, test_loader: DataLoader, device: str) -> None:
        self.model = model
        self.test_loader = test_loader
        self.device = device

    @torch.no_grad()
    def predict_dataset(self) -> tuple[list, list]:
        self.model.eval()

        all_labels, all_predictions = [], []

        for signals, labels in self.test_loader:
            signals = signals.to(self.device)
            outputs = self.model(signals)

            preds = torch.argmax(outputs, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(preds.cpu().numpy())

        return all_labels, all_predictions

    def save_report(self) -> None:
        labels, predictions = self.predict_dataset()
        report = classification_report(labels,
                                       predictions,
                                       target_names=self.classes,
                                       labels=list(range(len(self.classes))),
                                       zero_division=0)

        with open("", "w") as file:
            file.write(report)

    def conf_matrix(self) -> None:
        labels, predictions = self.predict_dataset()
        matrix = confusion_matrix(labels, predictions)

        plt.figure(figsize=(10, 6))
        sns.heatmap(matrix, annot=True,
                    fmt="d", cmap="Purples",
                    xticklabels=self.classes, yticklabels=self.classes)
        
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.tight_layout()
        plt.savefig("", dpi=300)
        plt.close()

    def load_model(self) -> nn.Module:
        model = self.model()
        model.load_state_dict(torch.load("", map_location=self.device))
        model.to(self.device)
        return model