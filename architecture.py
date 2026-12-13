import torch.nn as nn

from data import ACTIONS, N_FEATURES


class PacmanNetwork(nn.Module):
    """
    Your neural network architecture.
    """

    def __init__(self, hidden_dim=64, dropout=0.2):
        super().__init__()
        n_actions = len(ACTIONS)

        self.mlp = nn.Sequential(
            nn.Linear(N_FEATURES, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_actions),
        )

        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x):
        return self.mlp(x)

    def loss(self, x, actions):
        logits = self.forward(x)
        return self.criterion(logits, actions)
