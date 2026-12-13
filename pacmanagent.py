import torch

from pacman_module.game import Agent, Directions
from data import ACTIONS, state_to_tensor


class PacmanAgent(Agent):
    def __init__(self, model):
        """
        Initialize the neural network Pacman agent.

        Arguments:
            model: The trained neural network model.
        """
        super().__init__()

        self.model = model.eval()

    def get_action(self, state):
        """
        Return the action chosen by the neural network given the
        current state.

        Arguments:
            state: a GameState object
        """
        x = state_to_tensor(state).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(x).squeeze(0)

        legal = state.getLegalPacmanActions()
        best_action = Directions.STOP
        best_score = None
        for i, action in enumerate(ACTIONS):
            score = logits[i].item()
            if action in legal and (best_score is None or score > best_score):
                best_score = score
                best_action = action

        return best_action
