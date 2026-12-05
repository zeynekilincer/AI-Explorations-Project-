
"""Exported PPO policy: numpy forward pass of the SB3 MlpPolicy
(shared weights, one-hot robot index).

In this version, two additional rule-based mechanisms are added to improve ball recovery and shooting decisions. 
First, a loose-ball recovery strategy is introduced, in which the closest robot is assigned to approach a stationary, unpossessed ball. 
Second, physics-based shooting-lane evaluation is implemented using the environment's simulate() function. 
Before a shot is executed by Robot 0, the predicted ball trajectory is evaluated to determine whether the goal could be reached without interception. 
When the current shooting lane is blocked, neighboring goal rows are examined, and repositioning is performed if a better shooting opportunity is identified. 
If no better alternative is found, the original eastward kick is retained. 
The existing defensive strategy and PPO fallback mechanism are preserved. 
This resulted in a hybrid controller with improved tactical decision-making.
"""

import os
import numpy as np
from grid2v2.agents import Agent
from grid2v2.features import flatten
from grid2v2.physics import simulate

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

        # 1. DEFENSE: Both robots chase the opponent holding the ball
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

            opponents = [
                (int(o[0]), int(o[1]))
                for o in obs["opponents"]
                if o[0] >= 0
            ]

            occupied = set(opponents)

            mate = obs["mate"]
            if mate[0] >= 0:
                occupied.add((int(mate[0]), int(mate[1])))

            # Advance toward the opponent's goal
            if x < 15:
                next_cell = (x + 1, y)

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

                        if not (0 <= cy < self.rink.height):
                            continue

                        if cell in occupied:
                            continue

                        near_opponent = any(
                            abs(ox - cx) + abs(oy - cy) <= 1
                            for ox, oy in opponents
                        )

                        if not near_opponent:
                            safe_moves.append((action, cell))

                    if safe_moves:
                        return min(
                            safe_moves,
                            key=lambda move: abs(move[1][1] - 5)
                        )[0]

                return 2  # EAST

            # Align with goal rows
            if y > 6:
                return 3  # SOUTH

            if y < 4:
                return 1  # NORTH

            # Check whether a shot would reach the goal
            shot_occupied = {
                pos: f"opp{i}"
                for i, pos in enumerate(opponents)
            }

            if mate[0] >= 0:
                mate_pos = (int(mate[0]), int(mate[1]))
                distance = abs(mate_pos[0] - x) + abs(mate_pos[1] - y)

                if distance >= self.min_pass:
                    shot_occupied[mate_pos] = "mate"

            event, _, _, _ = simulate(
                self.rink, x, y, 0.0, 3.0, shot_occupied
            )

            if event == ("goal", "right"):
                return 6  # KICK_E

            # Blocked shot: try a neighboring goal row
            for new_y in (y + 1, y - 1):
                if new_y not in self.rink.goal_rows:
                    continue

                new_cell = (x, new_y)

                if new_cell in occupied or self.forbidden(new_cell):
                    continue

                dangerous = any(
                    abs(ox - x) + abs(oy - new_y) <= 1
                    for ox, oy in opponents
                )

                if dangerous:
                    continue

                new_event, _, _, _ = simulate(
                    self.rink, x, new_y, 0.0, 3.0, shot_occupied
                )

                if new_event == ("goal", "right"):
                    return 1 if new_y > y else 3

            # No better immediate option: use the original kick
            return 6  # KICK_E


        # 3. LOOSE BALL: Closest robot recovers a stationary ball
        if self.discrete:
            me = obs["self"]
            mate = obs["mate"]
            ball = obs["ball"]

            ball_loose = (
                me[2] < 0.5
                and mate[2] < 0.5
                and not any(o[2] > 0.5 for o in obs["opponents"])
            )

            ball_stopped = (
                abs(ball[2]) < 0.01
                and abs(ball[3]) < 0.01
            )

            if ball_loose and ball_stopped:
                my_dist = (
                    abs(me[0] - ball[0])
                    + abs(me[1] - ball[1])
                )

                mate_dist = (
                    abs(mate[0] - ball[0])
                    + abs(mate[1] - ball[1])
                )

                closest = (
                    my_dist < mate_dist
                    or (my_dist == mate_dist and self.index == 0)
                )

                if closest:
                    x, y = map(int, me[:2])
                    bx, by = round(ball[0]), round(ball[1])

                    occupied = {
                        (int(o[0]), int(o[1]))
                        for o in obs["opponents"]
                        if o[0] >= 0
                    }

                    if mate[0] >= 0:
                        occupied.add(
                            (int(mate[0]), int(mate[1]))
                        )

                    # Move horizontally toward the ball
                    if bx != x:
                        nx = x + (1 if bx > x else -1)

                        if (nx, y) not in occupied:
                            return 2 if bx > x else 4

                    # Move vertically if horizontal move is unavailable
                    if by != y:
                        ny = y + (1 if by > y else -1)

                        if (x, ny) not in occupied:
                            return 1 if by > y else 3

        # 4. ORIGINAL PPO: Used when no override applies
        h = self.features(obs)

        for k in range(self.n_layers):
            h = np.tanh(
                self.w[f"W{k}"] @ h + self.w[f"b{k}"]
            )

        out = self.w["Wout"] @ h + self.w["bout"]

        if self.discrete:
            return int(np.argmax(out))

        return np.clip(out, -1.0, 1.0).astype(np.float32)
