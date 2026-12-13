import random

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader, Subset

from architecture import PacmanNetwork
from data import PacmanDataset

LR = 1e-3
BATCH_SIZE = 128
EPOCHS = 40
VAL_RATIO = 0.2
SEED = 42


class Pipeline(nn.Module):
    def __init__(self, path):
        """
        Initialize your training pipeline.

        Arguments:
            path: The file path to the pickled dataset.
        """
        super().__init__()
        torch.manual_seed(SEED)

        self.path = path
        self.dataset = PacmanDataset(self.path)
        self.model = PacmanNetwork()

        self.optimizer = Adam(self.model.parameters(), lr=LR)

        # Split train / validation par labyrinthe
        state_mazes = self.dataset.mazes
        unique_mazes = sorted(set(state_mazes))
        random.Random(SEED).shuffle(unique_mazes)

        n_val = int(len(unique_mazes) * VAL_RATIO)
        val_mazes = set(unique_mazes[:n_val])

        train_idx = []
        val_idx = []
        for i, maze in enumerate(state_mazes):
            if maze in val_mazes:
                val_idx.append(i)
            else:
                train_idx.append(i)

        self.train_loader = DataLoader(
            Subset(self.dataset, train_idx),
            batch_size=BATCH_SIZE,
            shuffle=True,
        )
        self.val_loader = DataLoader(
            Subset(self.dataset, val_idx),
            batch_size=BATCH_SIZE,
            shuffle=False,
        )

    def train(self):
        print("Beginning of the training of your network...")

        best_val_acc = 0.0

        for epoch in range(EPOCHS):
            # 1. Entrainement
            self.model.train()
            for x, y in self.train_loader:
                loss = self.model.loss(x, y)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            # 2. Validation (compter les bonnes reponses)
            self.model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for x, y in self.val_loader:
                    logits = self.model(x)
                    preds = logits.argmax(dim=1)
                    correct += (preds == y).sum().item()
                    total += len(y)

            val_acc = correct / total
            print(f"Epoch {epoch + 1}/{EPOCHS} - val_acc: {val_acc:.4f}")

            # 3. Sauvegarder uniquement si le modele s'ameliore
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), "pacman_model.pth")
                print("Model saved!")


if __name__ == "__main__":
    pipeline = Pipeline(path="datasets/pacman_dataset.pkl")
    pipeline.train()
