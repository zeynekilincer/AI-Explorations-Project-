
"""Exported PPO policy: numpy forward pass of the SB3 MlpPolicy
(shared weights, one-hot robot index).
"""
import os
import numpy as np
from grid2v2.agents import Agent
from grid2v2.features import flatten

import math
from grid2v2.physics import simulate

# Tier 1 kick actions -> angle. ASSUMES N = +y (the existing code treats dy > 0 as NORTH).
# Check this against the action table in grid2v2/actions.py.
KICKS = {5: math.pi / 2, 6: 0.0, 7: -math.pi / 2, 8: math.pi}
KICK_SPEED = 3.0

USE_ROLES = True      # False -> no roles, planner only + PPO
USE_PLANNER = True    # False -> no kick planner
ADVANCE_X = 17        # dribble this far before shooting (crease starts at x=19)


def _go(x, y, tx, ty):
    """One move toward (tx, ty). ASSUMES 1=N(+y) 2=E 3=S 4=W; verify in actions.py."""
    dx, dy = tx - x, ty - y
    if dx == 0 and dy == 0:
        return 0
    if abs(dx) >= abs(dy):
        return 2 if dx > 0 else 4
    return 1 if dy > 0 else 3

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

    def plan_kick(self, obs, threshold=5.0):
        """Try the 4 kicks with physics.simulate, score the outcomes, return the best action or None."""
        x, y = int(obs["self"][0]), int(obs["self"][1])
        occupied = {}
        mate = obs["mate"]
        if mate[0] >= 0:
            mc = (int(mate[0]), int(mate[1]))
            # a teammate next to the kicker cannot receive: the ball passes through him
            if abs(mc[0] - x) + abs(mc[1] - y) > 1:
                occupied[mc] = "mate"
        for o in obs["opponents"]:
            if o[0] >= 0:
                occupied[(int(o[0]), int(o[1]))] = "opp"

        best_a, best_s = None, threshold
        for a, ang in KICKS.items():
            event, ball, steps, _ = simulate(self.rink, x, y, ang, KICK_SPEED, occupied)
            if event is None:                      # ball comes to rest, loose
                s = (ball.x - x) - 8.0
            elif event[0] == "goal":               # in my frame I attack the right goal
                s = 100.0 - 5.0 * steps if event[1] == "right" else -100.0
            elif event[1] == "mate":
                s = 4.0 + 2.0 * (ball.x - x)      # sideways = 4 (< threshold), forward 1+ cell = 6+
            else:                                  # intercepted by an opponent
                s = -50.0
            if s > best_s:
                best_a, best_s = a, s
        return best_a

    def ball_target(self, obs):
        """Cell where the ball will come to rest (or be taken), or its current cell if still."""
        bx, by, vx, vy = (float(v) for v in obs["ball"])
        here = (int(round(bx)), int(round(by)))
        if abs(vx) + abs(vy) < 1e-6:
            return here
        try:
            occ = {(int(o[0]), int(o[1])): "opp" for o in obs["opponents"] if o[0] >= 0}
            m = obs["mate"]
            if m[0] >= 0:
                occ[(int(m[0]), int(m[1]))] = "mate"
            _, b, _, _ = predict(self.rink, bx, by, vx, vy, occ)
            return (min(max(int(round(b.x)), 0), self.rink.width - 1),
                    min(max(int(round(b.y)), 0), self.rink.height - 1))
        except Exception:
            return here

    def ppo(self, obs):
        h = self.features(obs)
        for k in range(self.n_layers):
            h = np.tanh(self.w[f"W{k}"] @ h + self.w[f"b{k}"])
        out = self.w["Wout"] @ h + self.w["bout"]
        if self.discrete:
            return int(np.argmax(out))
        return np.clip(out, -1.0, 1.0).astype(np.float32)

    def clear_shot_rows(self, obs, x):
        """Goal rows from which a straight kick east from column x scores, with everyone standing still."""
        occ = {(int(o[0]), int(o[1])): "opp" for o in obs["opponents"] if o[0] >= 0}
        m = obs["mate"]
        if m[0] >= 0:
            occ[(int(m[0]), int(m[1]))] = "mate"
        rows = []
        for r in self.rink.goal_rows:
            event, _, _, _ = simulate(self.rink, x, r, 0.0, KICK_SPEED, occ)
            if event is not None and event[0] == "goal":
                rows.append(r)
        return rows

    def carry(self, obs, x, y):
        """Ball carrier with no good kick: dribble forward, then line up a clear shot row."""
        opps = [(int(o[0]), int(o[1])) for o in obs["opponents"] if o[0] >= 0]
        mate = obs["mate"]
        occupied = set(opps)
        if mate[0] >= 0:
            occupied.add((int(mate[0]), int(mate[1])))
        if x < ADVANCE_X:
            if (x + 1, y) in occupied:                      # blocked: sidestep toward the centre row
                return 1 if y < 5 else 3
            return 2
        rows = self.clear_shot_rows(obs, x)
        if rows:
            r = min(rows, key=lambda r: abs(r - y))
        else:                                               # all rows covered: go to the least covered one
            def clearance(r):
                return min([abs(oy - r) for _, oy in opps] or [9])
            r = max(self.rink.goal_rows, key=clearance)
        if r == y:
            return 6                                        # kick east
        return 1 if r > y else 3

    def act(self, obs):
        if not self.discrete:
            return self.ppo(obs)
        has_ball = obs["self"][2] > 0.5
        if not USE_ROLES:
            if USE_PLANNER and has_ball:
                a = self.plan_kick(obs)
                if a is not None:
                    return a
            return self.ppo(obs)

        if obs["self"][3] > 0:                              # stunned: the move is ignored anyway
            return 0
        x, y = int(obs["self"][0]), int(obs["self"][1])

        if has_ball:
            if USE_PLANNER:
                a = self.plan_kick(obs)
                if a is not None:
                    return a
            return self.carry(obs, x, y)

        mate = obs["mate"]
        carriers = [o for o in obs["opponents"] if o[2] > 0.5]
        if carriers:
            tx, ty = int(carriers[0][0]), int(carriers[0][1])
        else:
            tx, ty = self.ball_target(obs)

        if mate[2] > 0.5:                                   # teammate has it: get ahead of it to receive
            gx = min(int(mate[0]) + 3, ADVANCE_X)
            return _go(x, y, gx, int(mate[1]))

        my_d = abs(tx - x) + abs(ty - y)
        mate_d = (abs(tx - int(mate[0])) + abs(ty - int(mate[1]))) if mate[0] >= 0 else 99
        if my_d < mate_d or (my_d == mate_d and self.index == 0):
            return _go(x, y, tx, ty)                        # chaser: tackle or pick up

        gy = min(max(int(round(float(obs["ball"][1]))), 4), 6)
        return _go(x, y, 1, gy)                             # guard: sit in front of my goal