
"""Exported PPO policy: numpy forward pass of the SB3 MlpPolicy
(shared weights, one-hot robot index).

In this initial implementation, a trained PPO policy is combined with rule-based defensive and attacking strategies. 
When possession is detected in the opposing team, both robots are directed toward the ball carrier using position-based movement decisions. 
For attacking, Robot 0 is programmed to advance toward the opponent’s goal while avoiding nearby defenders whenever possible. 
Once the shooting region is reached, the robot is aligned with the goal and an eastward kick is executed without evaluating potential interceptions. 
When none of these predefined conditions are satisfied, actions are selected by the original PPO neural network.

"""
import os
import numpy as np
from grid2v2.agents import Agent
from grid2v2.features import flatten

HERE = os.path.dirname(os.path.abspath(__file__))


class PolicyAgent(Agent):
    @staticmethod
    def load_shared():
        return dict(np.load(os.path.join(HERE, "weights.npz")))

    def __init__(self, adapter, rink, index=0, shared=None, **kw):
        super().__init__(adapter, rink, index, **kw)
        self.w = shared
        self.n_layers = int(self.w["n_layers"])
        self.discrete = bool(self.w["discrete"])

    def features(self, obs):
        return np.concatenate([
            flatten(obs, self.rink.width, self.rink.height),
            np.eye(2, dtype=np.float32)[self.index]
        ])

    def act(self, obs):

        # 1. DEFENSE: Robot 1 chases the opponent holding the ball
        if self.discrete:
            for opponent in obs["opponents"]:
                if opponent[2] > 0.5:
                    x, y = map(int, obs["self"][:2])
                    bx, by = map(int, opponent[:2])

                    dx = bx - x
                    dy = by - y

                    if abs(dy) > abs(dx):
                        return 1 if dy > 0 else 3  # NORTH / SOUTH

                    if dx != 0:
                        return 2 if dx > 0 else 4  # EAST / WEST

                    if dy != 0:
                        return 1 if dy > 0 else 3  # NORTH / SOUTH

                    return 0  # STAY

        # 2. ATTACK: Robot 0 advances while avoiding nearby defenders
        if self.discrete and self.index == 0 and obs["self"][2] > 0.5:
            x, y = map(int, obs["self"][:2])

            # Get opponent positions
            opponents = [
                (int(o[0]), int(o[1]))
                for o in obs["opponents"]
                if o[0] >= 0
            ]

            # Get occupied cells, including teammate
            occupied = set(opponents)

            mate = obs["mate"]
            if mate[0] >= 0:
                occupied.add((int(mate[0]), int(mate[1])))

            # Advance toward the opponent's goal
            if x < 15:
                next_cell = (x + 1, y)

                # Check whether EAST would bring us near a defender
                dangerous = any(
                    abs(ox - next_cell[0]) + abs(oy - next_cell[1]) <= 1
                    for ox, oy in opponents
                )

                blocked = next_cell in occupied

                if dangerous or blocked:

                    # Try moving around the defender
                    alternatives = [
                        (1, (x, y + 1)),  # NORTH
                        (3, (x, y - 1))   # SOUTH
                    ]

                    safe_moves = []

                    for action, cell in alternatives:
                        cx, cy = cell

                        # Stay inside the rink
                        if not (0 <= cy < self.rink.height):
                            continue

                        # Avoid occupied cells
                        if cell in occupied:
                            continue

                        # Avoid cells adjacent to opponents
                        near_opponent = any(
                            abs(ox - cx) + abs(oy - cy) <= 1
                            for ox, oy in opponents
                        )

                        if not near_opponent:
                            safe_moves.append((action, cell))

                    if safe_moves:
                        # Prefer the detour closer to center row
                        return min(
                            safe_moves,
                            key=lambda move: abs(move[1][1] - 5)
                        )[0]

                # Advance if clear or no safe detour exists
                return 2  # EAST

            # Align with the opponent's goal rows (4, 5, 6)
            if y > 6:
                return 3  # SOUTH

            if y < 4:
                return 1  # NORTH

            # Shoot toward the opponent's goal
            return 6  # KICK_E

        # 3. ORIGINAL PPO: Used when neither override applies
        h = self.features(obs)

        for k in range(self.n_layers):
            h = np.tanh(
                self.w[f"W{k}"] @ h + self.w[f"b{k}"]
            )

        out = self.w["Wout"] @ h + self.w["bout"]

        if self.discrete:
            return int(np.argmax(out))

        return np.clip(out, -1.0, 1.0).astype(np.float32)
