"""Hybrid team: roles + kick planner + exported PPO fallback (numpy forward pass of the SB3 MlpPolicy,
shared weights, one-hot robot index).

v2 changes (from reading a logged match against scripted_box, 7-5):
  * KEEPER: when an opponent carries the ball in our half, simulate every kick he could make (N_ANGLES x FINE_SPEEDS),
    keep the ones that score, and stand on the cell (x in KEEPER_XS, a goal row) that blocks the most of them.
    The ball flies before the robots move, so the keeper has to be there BEFORE the kick.
    A ball already flying at our goal is handled with physics.predict.
  * The guard moves vertically first (get onto the row, then along it), instead of along the longer axis.
  * SHADOW: the chaser goes to the goal-side cell next to the carrier instead of lunging at him every step, and
    tackles only when adjacent and the carrier is in our half (x <= TACKLE_X). A failed tackle stuns the tackler.
  * Fine kicks (16 directions x 3 speeds) as before; needs TIER = "box" in __init__.py.

v3 change:
  * BREAKAWAY: if the carrier has no outfield defender level with or ahead of him, and every defender behind him is
    too far to catch him before he can shoot, he stops passing and dribbling sideways: he runs straight at the goal,
    shoots from BREAK_SHOOT_X (the first column a speed-3 kick reaches the goal from), and only takes a kick that
    scores (BREAK_MIN).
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
USE_KEEPER = True     # False -> old guard: sit at x=1 on the ball's row
USE_SHADOW = True     # False -> old chaser: run at the carrier every step
USE_BREAKAWAY = True  # False -> no breakaway mode
ADVANCE_X = 17        # dribble this far before shooting (crease starts at x=19)

BREAK_SHOOT_X = 15    # first column a speed-3 kick reaches the goal from (range 6 vs 5.5 cells to the wall)
BREAK_MARGIN = 1      # a defender behind must be at least (cells I still dribble + this) away: he gains ~0.5 cell/step
BREAK_MIN = 40.0      # on a breakaway take only kicks that score (a goal is worth 100 - 5 per step)
KEEPER_X = 18         # an opponent at or beyond this column is treated as the keeper, not a defender

KEEPER_WATCH_X = 9    # react to an opponent carrier at or below this column
KEEPER_XS = (1, 2)    # columns the keeper may stand on
TACKLE_X = 9          # tackle an adjacent carrier only at or below this column; otherwise hold the lane

OUTPUT_BOX = True     # True: act() returns Box(4) vectors (needs TIER = "box"); False: Tier 1 ints (TIER = "discrete")
USE_FINE_KICKS = True # True: plan over N_ANGLES x FINE_SPEEDS kicks (only has an effect when OUTPUT_BOX)
N_ANGLES = 16         # kick directions, evenly spaced
FINE_SPEEDS = (1.5, 2.25, 3.0)   # cells/step; Box speed = 1 + 2*|k| in [1.4, 3], so these are |k| = 0.25, 0.625, 1.0


def _go(x, y, tx, ty):
    """One move toward (tx, ty), along the longer axis. ASSUMES 1=N(+y) 2=E 3=S 4=W; verify in actions.py."""
    dx, dy = tx - x, ty - y
    if dx == 0 and dy == 0:
        return 0
    if abs(dx) >= abs(dy):
        return 2 if dx > 0 else 4
    return 1 if dy > 0 else 3


def _go_vfirst(x, y, tx, ty):
    """One move toward (tx, ty), vertically first: get onto the right row, then walk along it."""
    if y != ty:
        return 1 if ty > y else 3
    if x != tx:
        return 2 if tx > x else 4
    return 0


_STEP = {1: (0, 1), 2: (1, 0), 3: (0, -1), 4: (-1, 0)}


def _step(x, y, tx, ty, avoid):
    """Like _go, but never walks into a cell in `avoid` (walking into the ball carrier would be a tackle)."""
    a = _go(x, y, tx, ty)
    if a == 0:
        return 0
    d = _STEP[a]
    if (x + d[0], y + d[1]) in avoid:
        if ty != y:
            return 1 if ty > y else 3
        return 1 if y < 5 else 3                            # same row as the blocker: sidestep toward the centre
    return a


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

    # ---- keeper ----
    def keeper_cell(self, obs, carrier):
        """Cell the keeper should stand on against the opponent `carrier`, or None if he has no scoring kick.
        Takes every kick he could make, keeps the ones that score if nobody blocks, and picks the candidate cell
        (x in KEEPER_XS, any goal row) that takes the most of them (faster kicks count more: they are harder to stop)."""
        cx, cy = int(carrier[0]), int(carrier[1])
        me = (int(obs["self"][0]), int(obs["self"][1]))
        others = {}                                          # robots that block regardless of what I do
        for o in obs["opponents"]:
            if o[0] >= 0 and (int(o[0]), int(o[1])) != (cx, cy):
                others[(int(o[0]), int(o[1]))] = "opp"
        m = obs["mate"]
        if m[0] >= 0:
            others[(int(m[0]), int(m[1]))] = "mate"
        threats = []                                         # (angle, speed) of kicks that score on my goal
        for i in range(N_ANGLES):
            ang = 2.0 * math.pi * i / N_ANGLES
            for sp in FINE_SPEEDS:
                ev, _, _, _ = simulate(self.rink, cx, cy, ang, sp, others)
                if ev is not None and ev[0] == "goal" and ev[1] == "left":
                    threats.append((ang, sp))
        if not threats:
            return None
        best, best_key = None, None
        for gx in KEEPER_XS:
            for gy in self.rink.goal_rows:
                cell = (gx, gy)
                if cell in others or cell == (cx, cy):
                    continue
                occ = dict(others)
                occ[cell] = "me"
                blocked = 0.0
                for ang, sp in threats:
                    ev, _, _, _ = simulate(self.rink, cx, cy, ang, sp, occ)
                    if ev is not None and ev[0] == "taken" and ev[1] == "me":
                        blocked += sp
                key = (blocked, -(abs(cell[0] - me[0]) + abs(cell[1] - me[1])))   # most blocked, then nearest to me
                if best_key is None or key > best_key:
                    best, best_key = cell, key
        return best

    def incoming_cell(self, obs):
        """If a loose ball is flying into my goal, a cell on its path near the goal; else None."""
        bx, by, vx, vy = (float(v) for v in obs["ball"])
        if vx >= -0.5:
            return None
        try:
            occ = {}
            for o in obs["opponents"]:
                if o[0] >= 0:
                    occ[(int(o[0]), int(o[1]))] = "opp"
            ev, _, _, pts = predict(self.rink, bx, by, vx, vy, occ)
        except Exception:
            return None
        if ev is None or ev[0] != "goal" or ev[1] != "left":
            return None
        near = [p for p in pts if p[0] <= 2.0]
        px, py = near[0] if near else pts[-1]
        return (max(0, int(round(px))), min(max(int(round(py)), 0), self.rink.height - 1))

    def guard_move(self, obs, x, y, carriers):
        """Non-chaser: keep the goal. Default is x=1 on the ball's row (clamped to the goal rows)."""
        if USE_KEEPER:
            cell = None
            if carriers:
                c = carriers[0]
                if int(c[0]) <= KEEPER_WATCH_X:
                    cell = self.keeper_cell(obs, c)
            else:
                cell = self.incoming_cell(obs)
            if cell is not None:
                return _go_vfirst(x, y, cell[0], cell[1])
            gy = min(max(int(round(float(obs["ball"][1]))), 4), 6)
            return _go_vfirst(x, y, 1, gy)
        gy = min(max(int(round(float(obs["ball"][1]))), 4), 6)
        return _go(x, y, 1, gy)

    def shadow(self, x, y, c):
        """Chaser against a carrier at c: take the goal-side cell next to him; tackle only when adjacent and he is
        in our half, otherwise hold the lane (a kick at me is taken by me)."""
        cx, cy = c
        if abs(cx - x) + abs(cy - y) == 1:
            if cx <= TACKLE_X:
                return _go(x, y, cx, cy)                    # step into him: tackle
            return 0
        if cx - 1 < 0:
            return _step(x, y, cx, cy, set())
        return _step(x, y, cx - 1, cy, {(cx, cy)})

    def is_breakaway(self, obs):
        """True if the carrier can run at the goal unchallenged: no outfield opponent level with or ahead of me, and
        every one behind me is farther away than the cells I still have to dribble (a carrier moves 0.5 cell/step on
        average, a chaser about 1, so a defender d cells behind catches me after about 2d steps)."""
        x, y = int(obs["self"][0]), int(obs["self"][1])
        opps = [(int(o[0]), int(o[1])) for o in obs["opponents"] if o[0] >= 0]
        keeper = None
        if opps:
            k = max(opps, key=lambda p: p[0])
            if k[0] >= KEEPER_X:
                keeper = k
        n = max(0, BREAK_SHOOT_X - x)                       # cells still to dribble before I can shoot
        for ox, oy in opps:
            if (ox, oy) == keeper:
                continue
            if ox >= x:                                     # level with or ahead of me: he can tackle or block
                return False
            if (x - ox) + abs(oy - y) < n + BREAK_MARGIN:   # behind me but close enough to catch me
                return False
        return True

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

    def carry(self, obs, x, y, brk=False):
        """Ball carrier with no good kick: dribble forward, then line up a clear shot row.
        On a breakaway (brk) stop dribbling at BREAK_SHOOT_X, but keep advancing while no row is clear."""
        opps = [(int(o[0]), int(o[1])) for o in obs["opponents"] if o[0] >= 0]
        mate = obs["mate"]
        occupied = set(opps)
        if mate[0] >= 0:
            occupied.add((int(mate[0]), int(mate[1])))
        stop_x = BREAK_SHOOT_X if brk else ADVANCE_X
        if x < stop_x:
            if (x + 1, y) in occupied:                      # blocked: sidestep toward the centre row
                return 1 if y < 5 else 3
            return 2
        rows = self.clear_shot_rows(obs, x)
        if brk and not rows and x < ADVANCE_X:              # no clear row yet: get closer, the keeper has less time
            if (x + 1, y) not in occupied:
                return 2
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
            brk = USE_BREAKAWAY and self.is_breakaway(obs)
            if USE_PLANNER:
                a = self.plan_kick(obs, threshold=BREAK_MIN if brk else 5.0)
                if a is not None:
                    return a
            return self.carry(obs, x, y, brk)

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
            if carriers and USE_SHADOW:
                return self.shadow(x, y, (tx, ty))          # chaser: shadow goal-side, tackle when adjacent
            return _go(x, y, tx, ty)                        # chaser: pick up a loose ball

        return self.guard_move(obs, x, y, carriers)         # guard: keep the goal

    def act(self, obs):
        if not OUTPUT_BOX:
            return self.act_t1(obs)
        has_ball = obs["self"][2] > 0.5
        stunned = obs["self"][3] > 0
        if USE_FINE_KICKS and USE_PLANNER and has_ball and not stunned:
            brk = USE_BREAKAWAY and self.is_breakaway(obs)
            k = self.plan_fine_kick(obs, threshold=BREAK_MIN if brk else 5.0)
            if k is not None:
                return kick_vector(*k)
        return to_box(self.act_t1(obs))