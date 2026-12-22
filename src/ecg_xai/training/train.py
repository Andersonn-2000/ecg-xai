import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from pathlib import Path
from src.ecg_xai.utils import accuracy

class TrainModel:
    def __init__(self, model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, device = str):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(
                                     filter(lambda p: p.requires_grad, self.model.parameters()),
                                     lr="",
                                     weight_decay="")
        self.best_val_loss = float("inf")

    def train_epoch(self) -> tuple[float, float]:
        self.model.train()

        running_loss = 0.0
        running_accuracy = 0.0

        for signals, labels in self.train_loader:
            signals = signals.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()

            outputs = self.model(signals)
            loss = self.criterion(outputs, labels)
            loss.backward()

            self.optimizer.step()

            running_loss += loss.item() * signals.size(0)
            running_accuracy += accuracy(outputs, labels) * signals.size(0)

        dataset_size = len(self.train_loader.dataset)
        epoch_loss = running_loss / dataset_size
        epoch_accuracy = running_accuracy / dataset_size

        return epoch_loss, epoch_accuracy

    @torch.no_grad()
    def validate(self) -> tuple:
        self.model.eval()

        running_loss = 0.0
        running_accuracy = 0.0

        for signals, labels in self.val_loader:
            signals = signals.to(self.device)
            labels = labels.to(self.device)
            outputs = self.model(signals)

            loss = self.criterion(outputs, labels)
            running_loss += loss.item() * signals.size(0)
            running_accuracy += accuracy(outputs, labels) * signals.size(0)


        dataset_size = len(self.val_loader.dataset)
        val_loss = running_loss / dataset_size
        val_accuracy = running_accuracy / dataset_size

        return val_loss, val_accuracy

    def save_checkpoint(self) -> None:
        Path("").parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), "")

    def fit(self):
        for epoch in range(""):
            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc = self.validate()

            print(
                "Epoch "
                f"{epoch + 1}/{""} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.4f}"
            )

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint()

    


