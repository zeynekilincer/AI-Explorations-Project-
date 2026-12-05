"""Hybrid team: roles + kick planner + exported PPO fallback (numpy forward pass of the SB3 MlpPolicy,
shared weights, one-hot robot index).

New: a fine kick planner (16 directions x 3 speeds, the capability in the brief's "own Adapter" figure).
It needs a tier that can express an angle and a speed, so the team plays on Tier 2 (Box): set TIER = "box" in
__init__.py.  All Tier 1 decisions (roles, carry, the 9-way PPO) are converted to Box vectors by to_box().
"""
import os
import math
import numpy as np
from grid2v2.agents import Agent
from grid2v2.features import flatten
from grid2v2.physics import simulate, predict

# Tier 1 kick actions -> angle. ASSUMES N = +y (the existing code treats dy > 0 as NORTH).
# Check this against DiscreteKick in grid2v2/actions.py.
KICKS = {5: math.pi / 2, 6: 0.0, 7: -math.pi / 2, 8: math.pi}
KICK_SPEED = 3.0

USE_ROLES = True      # False -> no roles, planner only + PPO
USE_PLANNER = True    # False -> no kick planner at all
ADVANCE_X = 17        # dribble this far before shooting (crease starts at x=19)

OUTPUT_BOX = True     # True: act() returns Box(4) vectors (needs TIER = "box"); False: Tier 1 ints (TIER = "discrete")
USE_FINE_KICKS = True # True: plan over N_ANGLES x FINE_SPEEDS kicks (only has an effect when OUTPUT_BOX)
N_ANGLES = 16         # kick directions, evenly spaced
FINE_SPEEDS = (1.5, 2.25, 3.0)   # cells/step; Box speed = 1 + 2*|k| in [1.4, 3], so these are |k| = 0.25, 0.625, 1.0


def _go(x, y, tx, ty):
    """One move toward (tx, ty). ASSUMES 1=N(+y) 2=E 3=S 4=W; verify in actions.py."""
    dx, dy = tx - x, ty - y
    if dx == 0 and dy == 0:
        return 0
    if abs(dx) >= abs(dy):
        return 2 if dx > 0 else 4
    return 1 if dy > 0 else 3


# ---- Tier 1 / Box conversion (Box(4) = (mx, my, kx, ky), see the README) ----
_MOVES = {0: (0.0, 0.0), 1: (0.0, 1.0), 2: (1.0, 0.0), 3: (0.0, -1.0), 4: (-1.0, 0.0)}   # N = +y assumed
_KICK_DIRS = {5: (0.0, 1.0), 6: (1.0, 0.0), 7: (0.0, -1.0), 8: (-1.0, 0.0)}               # all at speed 3 (|k| = 1)


def kick_vector(angle, speed):
    """Box action that kicks at `angle` (radians, physics frame) and `speed`: |k| = (speed - 1) / 2, must be > 0.2."""
    m = min(1.0, max(0.0, (speed - 1.0) / 2.0))
    return np.array([0.0, 0.0, m * math.cos(angle), m * math.sin(angle)], dtype=np.float32)


def to_box(action):
    """Convert a Tier 1 action (int 0-8) to a Box(4) vector. Arrays (a Box policy's output) pass through."""
    if not isinstance(action, (int, np.integer)):
        return action
    a = int(action)
    if a in _MOVES:
        mx, my = _MOVES[a]
        return np.array([mx, my, 0.0, 0.0], dtype=np.float32)
    kx, ky = _KICK_DIRS[a]
    return np.array([0.0, 0.0, kx, ky], dtype=np.float32)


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

    # ---- kick planning ----
    def _occupied(self, obs, x, y):
        """Cells that stop a kick from (x, y): opponents, and a teammate who is not adjacent to the kicker."""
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
        return occupied

    @staticmethod
    def _score(event, ball, steps, x):
        """Value of a simulated kick (robots assumed to stand still)."""
        if event is None:                          # ball comes to rest, loose
            return (ball.x - x) - 8.0
        if event[0] == "goal":                     # in my frame I attack the right goal
            return 100.0 - 5.0 * steps if event[1] == "right" else -100.0
        if event[1] == "mate":                     # completed pass: sideways = 4 (< threshold), forward 1+ cell = 6+
            return 4.0 + 2.0 * (ball.x - x)
        return -50.0                               # intercepted by an opponent

    def plan_kick(self, obs, threshold=5.0):
        """Tier 1: try the 4 kicks with physics.simulate, return the best action number or None."""
        x, y = int(obs["self"][0]), int(obs["self"][1])
        occupied = self._occupied(obs, x, y)
        best_a, best_s = None, threshold
        for a, ang in KICKS.items():
            event, ball, steps, _ = simulate(self.rink, x, y, ang, KICK_SPEED, occupied)
            s = self._score(event, ball, steps, x)
            if s > best_s:
                best_a, best_s = a, s
        return best_a

    def plan_fine_kick(self, obs, threshold=5.0):
        """Try N_ANGLES x len(FINE_SPEEDS) kicks, return the best (angle, speed) or None.
        Includes angled shots, bank shots (simulate bounces off walls) and soft passes that stop at a teammate."""
        x, y = int(obs["self"][0]), int(obs["self"][1])
        occupied = self._occupied(obs, x, y)
        best, best_s = None, threshold
        for i in range(N_ANGLES):
            ang = 2.0 * math.pi * i / N_ANGLES
            for sp in FINE_SPEEDS:
                event, ball, steps, _ = simulate(self.rink, x, y, ang, sp, occupied)
                s = self._score(event, ball, steps, x)
                if s > best_s:
                    best, best_s = (ang, sp), s
        return best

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

    def act_t1(self, obs):
        """The hybrid policy in Tier 1 action numbers (roles, planner, carry, PPO fallback)."""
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

    def act(self, obs):
        if not OUTPUT_BOX:
            return self.act_t1(obs)
        has_ball = obs["self"][2] > 0.5
        stunned = obs["self"][3] > 0
        if USE_FINE_KICKS and USE_PLANNER and has_ball and not stunned:
            k = self.plan_fine_kick(obs)
            if k is not None:
                return kick_vector(*k)
        return to_box(self.act_t1(obs))