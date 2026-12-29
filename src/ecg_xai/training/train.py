import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from typing import Optional
from pathlib import Path

class TrainModel:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: str = "cpu",
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        checkpoint_path: Path | str = Path("checkpoints/best_model.pt")
    ) -> None:
        
        self.device = device
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.checkpoint_path = Path(checkpoint_path)

        self.criterion = nn.BCELoss()
        self.optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=lr,
            weight_decay=weight_decay,
        )
        self.best_val_loss = float("inf")

    @staticmethod
    def _binary_accuracy(outputs: torch.Tensor, labels: torch.Tensor, threshold: float = 0.5) -> float:
        probs = outputs.squeeze(-1)
        preds = (probs >= threshold).long()
        return (preds == labels.long()).float().mean().item()

    def train_epoch(self) -> tuple[float, float]:
        self.model.train()
        running_loss = 0.0
        running_acc = 0.0

        for signals, labels in self.train_loader:
            signals = signals.to(self.device)
            targets = labels.float().unsqueeze(-1).to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(signals)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()

            batch_size = signals.size(0)
            running_loss += loss.item() * batch_size
            running_acc += self._binary_accuracy(outputs.detach(), labels.to(self.device)) * batch_size

        total = len(self.train_loader.dataset)
        return running_loss / total, running_acc / total

    @torch.no_grad()
    def validate(self) -> tuple[float, float]:
        self.model.eval()
        running_loss = 0.0
        running_acc = 0.0

        for signals, labels in self.val_loader:
            signals = signals.to(self.device)
            targets = labels.float().unsqueeze(-1).to(self.device)

            outputs = self.model(signals)
            loss = self.criterion(outputs, targets)

            batch_size = signals.size(0)
            running_loss += loss.item() * batch_size
            running_acc += self._binary_accuracy(outputs, labels.to(self.device)) * batch_size

        total = len(self.val_loader.dataset)
        return running_loss / total, running_acc / total

    def save_checkpoint(self, path: Optional[Path] = None) -> None:
        target = Path(path) if path is not None else self.checkpoint_path
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), target)

    def fit(self, epochs: int) -> None:
        for epoch in range(epochs):
            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc = self.validate()

            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
            )

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint()

    


