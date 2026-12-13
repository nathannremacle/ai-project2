import pickle
from collections import deque

import numpy as np
import torch
from torch.utils.data import Dataset

ACTIONS = ["North", "South", "East", "West"]
MOVES = {"North": (0, 1), "South": (0, -1), "East": (1, 0), "West": (-1, 0)}
MAX_DIST = 20.0
MAX_FOOD = 20.0
MAX_GHOST = 4.0
N_FEATURES = 26


def bfs(walls, src):
    """Maze distances (walls included) from src to every reachable cell."""
    dist = np.full((walls.width, walls.height), -1)
    dist[src] = 0
    queue = deque([src])
    while queue:
        x, y = queue.popleft()
        for dx, dy in MOVES.values():
            nx, ny = x + dx, y + dy
            if (
                0 <= nx < walls.width
                and 0 <= ny < walls.height
                and not walls[nx][ny]
                and dist[nx, ny] < 0
            ):
                dist[nx, ny] = dist[x, y] + 1
                queue.append((nx, ny))
    return dist


def closest_distance(dist, positions):
    """Smallest reachable BFS distance from dist map to target positions."""
    best = MAX_DIST
    for x, y in positions:
        if 0 <= dist[x, y] < best:
            best = float(dist[x, y])
    return best


def state_to_tensor(state):
    """
    Build the input of your network.
    We encourage you to do some clever feature engineering here!

    Returns:
        A tensor of features representing the state

    Arguments:
        state: a GameState object
    """
    walls = state.getWalls()
    food = state.getFood()
    W = walls.width
    H = walls.height
    px, py = state.getPacmanPosition()
    ghosts = [(x, y) for x, y in state.getGhostPositions()]
    foods = [(x, y) for x in range(W) for y in range(H) if food[x][y]]

    dist_p = bfs(walls, (px, py))
    close_ghost = closest_distance(dist_p, ghosts)

    # [legal, d_ghost, d_food, delta_d_ghost, alert_ghost, alert_food]
    features = []
    for action in ACTIONS:
        dx, dy = MOVES[action]
        nx, ny = px + dx, py + dy
        if walls[nx][ny]:
            features += [0, 1, 1, 0, 0, 0]
            continue
        dist = bfs(walls, (nx, ny))
        raw_ghost = closest_distance(dist, ghosts)
        raw_food = closest_distance(dist, foods)
        d_ghost = raw_ghost / MAX_DIST
        d_food = raw_food / MAX_DIST
        delta_d_ghost = (raw_ghost - close_ghost) / 2.0
        features += [
            1,
            d_ghost,
            d_food,
            delta_d_ghost,
            float(raw_ghost <= 1),
            float(raw_food == 0),
        ]

    features += [len(foods) / MAX_FOOD, len(ghosts) / MAX_GHOST]
    return torch.tensor(features, dtype=torch.float32)


class PacmanDataset(Dataset):
    def __init__(self, path):
        """
        Load and transform the pickled dataset into a format suitable
        for training your architecture.

        Arguments:
            path: The file path to the pickled dataset.
        """
        with open(path, "rb") as f:
            data = pickle.load(f)

        self.inputs = []
        self.actions = []
        self.mazes = []

        for s, a in data:
            x = state_to_tensor(s)
            self.inputs.append(x)
            self.actions.append(ACTIONS.index(a))
            self.mazes.append(str(s.getWalls()))

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.actions[idx]
