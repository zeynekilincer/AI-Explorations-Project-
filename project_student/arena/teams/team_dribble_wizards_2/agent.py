"""
Box PPO + tactical rules, with PPO used when no tactical rule applies.
"""
import math
import os

import numpy as np
from grid2v2.agents import Agent
from grid2v2.features import flatten
from grid2v2.physics import predict, simulate

HERE = os.path.dirname(os.path.abspath(__file__))

# Box supports continuous kick speeds up to 3, so the planner tests 2.0, 2.5, 3.0.
USE_PLANNER = True
USE_ROLES = True
N_ANGLES = 16
BOX_SPEEDS = (2.0, 2.5, 3.0)
KICK_SPEED = 3.0
ADVANCE_X = 17
CHASE_RADIUS = 6            # Only override PPO to chase when near the ball.
DEFEND_BALL_X = 7           # Guard the home goal when the ball is in our third.

# Internal movement IDs: STAY=0, N=1, E=2, S=3, W=4.
# Actual Box moves are encoded through self.adapter.encode_move.
DELTAS = {0: (0, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1), 4: (-1, 0)}


def _go(x, y, tx, ty):
    """Pick a cardinal move toward a target, as in the original tactical agent."""
    dx, dy = tx - x, ty - y
    if dx == 0 and dy == 0:
        return 0
    if abs(dx) >= abs(dy):
        return 2 if dx > 0 else 4
    return 1 if dy > 0 else 3


class PolicyAgent(Agent):
    @staticmethod
    def load_shared():
        return dict(np.load(os.path.join(HERE, "weights.npz")))

    def __init__(self, adapter, rink, index=0, shared=None, **kw):
        super().__init__(adapter, rink, index, **kw)
        self.w = shared
        self.n_layers = int(self.w["n_layers"])
        if bool(self.w["discrete"]) or self.w["Wout"].shape[0] != 4:
            raise ValueError("This hybrid requires exported Box PPO weights (4 continuous outputs).")
        self.trace_ppo = os.getenv("HYBRID_TRACE_PPO", "0") == "1"
        self.fallback_calls = 0

    def reset(self):
        self.fallback_calls = 0

    def features(self, obs):
        return np.concatenate([
            flatten(obs, self.rink.width, self.rink.height),
            np.eye(2, dtype=np.float32)[self.index],
        ])

    def ppo(self, obs):
        """Unmodified deterministic action from the exported pure Box PPO."""
        h = self.features(obs)
        for k in range(self.n_layers):
            h = np.tanh(self.w[f"W{k}"] @ h + self.w[f"b{k}"])
        out = self.w["Wout"] @ h + self.w["bout"]
        return np.clip(out, -1.0, 1.0).astype(np.float32)

    def _occupied(self, obs, x, y):
        """Positions that may intercept a kick; adjacent teammates cannot receive."""
        occupied = {}
        mate = obs["mate"]
        if mate[0] >= 0:
            mc = (int(mate[0]), int(mate[1]))
            if abs(mc[0] - x) + abs(mc[1] - y) > 1:
                occupied[mc] = "mate"
        for opp in obs["opponents"]:
            if opp[0] >= 0:
                occupied[(int(opp[0]), int(opp[1]))] = "opp"
        return occupied

    @staticmethod
    def _score(event, ball, steps, x):
        """kick scoring function."""
        if event is None:
            return (ball.x - x) - 8.0
        if event[0] == "goal":
            return 100.0 - 5.0 * steps if event[1] == "right" else -100.0
        if event[1] == "mate":
            return 4.0 + 2.0 * (ball.x - x)
        return -50.0

    def plan_box_kick(self, obs, threshold=5.0):
        """Find a shot/pass or None; evaluate speeds directly representable by Box."""
        x, y = int(obs["self"][0]), int(obs["self"][1])
        occupied = self._occupied(obs, x, y)
        best, best_score = None, threshold
        for direction in range(N_ANGLES):
            angle = 2.0 * math.pi * direction / N_ANGLES
            for speed in BOX_SPEEDS:
                event, ball, steps, _ = simulate(
                    self.rink, x, y, angle, speed, occupied
                )
                score = self._score(event, ball, steps, x)
                if score > best_score:
                    best, best_score = (angle, speed), score
        return best

    def ball_target(self, obs):
        """Estimate where the moving ball will end up, as in the original agent."""
        bx, by, vx, vy = (float(v) for v in obs["ball"])
        here = (int(round(bx)), int(round(by)))
        if abs(vx) + abs(vy) < 1e-6:
            return here
        try:
            occupied = {
                (int(o[0]), int(o[1])): "opp"
                for o in obs["opponents"] if o[0] >= 0
            }
            mate = obs["mate"]
            if mate[0] >= 0:
                occupied[(int(mate[0]), int(mate[1]))] = "mate"
            _, ball, _, _ = predict(self.rink, bx, by, vx, vy, occupied)
            return (
                min(max(int(round(ball.x)), 0), self.rink.width - 1),
                min(max(int(round(ball.y)), 0), self.rink.height - 1),
            )
        except Exception:
            return here

    def clear_shot_rows(self, obs, x):
        """Goal rows allowing a straight east shot (opponents stationary)."""
        occupied = {
            (int(o[0]), int(o[1])): "opp"
            for o in obs["opponents"] if o[0] >= 0
        }
        mate = obs["mate"]
        if mate[0] >= 0:
            occupied[(int(mate[0]), int(mate[1]))] = "mate"
        rows = []
        for row in self.rink.goal_rows:
            event, _, _, _ = simulate(self.rink, x, row, 0.0, KICK_SPEED, occupied)
            if event is not None and event[0] == "goal" and event[1] == "right":
                rows.append(row)
        return rows

    def _blocked_positions(self, obs):
        """Other robots; for carrying/support, avoid stepping into occupied cells."""
        occupied = {
            (int(o[0]), int(o[1]))
            for o in obs["opponents"] if o[0] >= 0
        }
        mate = obs["mate"]
        if mate[0] >= 0:
            occupied.add((int(mate[0]), int(mate[1])))
        return occupied

    def _move_if_open(self, x, y, action, occupied, allow_tackle=False):
        """Return a Box-encoded move if useful; otherwise None to invoke PPO."""
        if action == 0:
            return None
        dx, dy = DELTAS[action]
        tx, ty = x + dx, y + dy
        if not (0 <= tx < self.rink.width and 0 <= ty < self.rink.height):
            return None
        if not allow_tackle and (tx, ty) in occupied:
            return None
        return self.adapter.encode_move(action)

    def tactic(self, obs):
        """Return a Box action only when a tactical rule applies; else None."""
        if obs["self"][3] > 0:               # Stunned; no useful action possible.
            return self.adapter.noop()

        x, y = int(obs["self"][0]), int(obs["self"][1])
        occupied = self._blocked_positions(obs)
        has_ball = obs["self"][2] > 0.5

        if has_ball:
            if USE_PLANNER:
                planned = self.plan_box_kick(obs)
                if planned is not None:
                    return self.adapter.encode_kick(*planned)

            if not USE_ROLES:
                return None

            # Preserve the carry-forward rule, but only if the move is feasible.
            if x < ADVANCE_X:
                east = self._move_if_open(x, y, 2, occupied)
                if east is not None:
                    return east
                # Original strategy: sidestep toward the center if blocked.
                if y < 5:
                    return self._move_if_open(x, y, 1, occupied)
                if y > 5:
                    return self._move_if_open(x, y, 3, occupied)
                return None

            # Near their goal, line up for a clear straight shot.
            rows = self.clear_shot_rows(obs, x)
            if not rows:
                return None                 # No valid straight shot -> PPO.
            row = min(rows, key=lambda r: abs(r - y))
            if row == y:
                return self.adapter.encode_kick(0.0, KICK_SPEED)
            direction = 1 if row > y else 3
            return self._move_if_open(x, y, direction, occupied)

        if not USE_ROLES:
            return None

        mate = obs["mate"]
        if mate[2] > 0.5:
            # move ahead of the ball carrier to receive.
            goal_x = min(int(mate[0]) + 3, ADVANCE_X)
            direction = _go(x, y, goal_x, int(mate[1]))
            return self._move_if_open(x, y, direction, occupied)

        carriers = [o for o in obs["opponents"] if o[2] > 0.5]
        if carriers:
            target_x, target_y = int(carriers[0][0]), int(carriers[0][1])
        else:
            target_x, target_y = self.ball_target(obs)

        my_distance = abs(target_x - x) + abs(target_y - y)
        mate_distance = (
            abs(target_x - int(mate[0])) + abs(target_y - int(mate[1]))
            if mate[0] >= 0 else 99
        )
        is_chaser = my_distance < mate_distance or (
            my_distance == mate_distance and self.index == 0
        )
        if is_chaser and 0 < my_distance <= CHASE_RADIUS:
            direction = _go(x, y, target_x, target_y)
            # Contact with the opponent is useful when tackling.
            action = self._move_if_open(
                x, y, direction, occupied, allow_tackle=bool(carriers)
            )
            if action is not None:
                return action

        # A defensive guard rule only applies when the ball is near home.
        if float(obs["ball"][0]) <= DEFEND_BALL_X:
            guard_y = min(max(int(round(float(obs["ball"][1]))), 4), 6)
            direction = _go(x, y, 1, guard_y)
            return self._move_if_open(x, y, direction, occupied)

        return None                         # No tactical rule applies -> PPO.

    def act(self, obs):
        action = self.tactic(obs)
        if action is not None:
            return np.asarray(action, dtype=np.float32)

        # PPO is a real fallback, not bypassed by unconditional role rules.
        self.fallback_calls += 1
        if self.trace_ppo and self.fallback_calls <= 3:
            print(f"[hybrid Box agent {self.index}] PPO fallback #{self.fallback_calls}")
        return self.ppo(obs)
