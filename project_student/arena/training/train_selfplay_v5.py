"""Three-stage PPO training (v5): v4 plus the seeding fix.
  TIER = "discrete"  -> Tier 1, Discrete(9)
  TIER = "fine"      -> 16 kick directions x 3 speeds + 5 moves = Discrete(53)
  TIER = "box"       -> Tier 2, Box(4)

  Stage 1: PPO vs the fixed baselines (scripted / scripted_box / random, weighted).
  Stage 2: PPO vs random only.
  Stage 3: self-play against a pool of its own snapshots, mixed with the baselines so it does not forget scripted.
Every checkpoint is exported to a team folder (also the opponent snapshot) and evaluated; results go to data/.
Adapted from training/train_ppo_first.py (which used tools.vs_env.TeamVsEnv).

Changes from v4:
  * PPO(..., seed=...) removed: SB3 then calls env.seed(), which SuperSuit's ConcatVecEnv does not have
    (AttributeError). Python/numpy/torch are seeded with set_random_seed instead; the environments are still
    seeded through TeamVsEnv(seed=...).

Run from the arena folder:  python -m training.train_selfplay_v5
"""
import csv, os, random, re, subprocess, sys
import numpy as np
import supersuit as ss
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed
from tools.vs_env import TeamVsEnv

# ---- action tier ----
TIER = "fine"                         # "discrete" | "fine" | "box"  (tier NAME as the arena knows it, not a number)
# A Tier 1 model (9-way output) cannot be continued on "fine" (53-way output). Leave START_FROM empty for a new
# tier; point it at a same-tier .zip only to continue a run.
START_FROM = ""
SNAP_DIR = f"training/snapshots_{TIER}"   # separate folders per tier, so tiers never mix
MODEL_DIR = f"models/selfplay_{TIER}"
LOG = f"data/selfplay_{TIER}_log.csv"

# ---- configuration (reasons in comments; the report asks for each) ----
CHUNK = 100_000                       # steps per opponent draw; one opponent per chunk (coarse, but needs no env internals)

STAGE1_CHUNKS = 15                    # 1.5M steps vs the fixed baselines (53 actions to explore, from scratch)
STAGE2_CHUNKS = 5                     # 500k steps vs random only
STAGE3_CHUNKS = 15                    # 1.5M steps of self-play

STAGE1_SHAPING = 0.1                  # chase shaping helped early learning; it can be farmed, so it is tapered off
STAGE2_SHAPING = 0.05                 # half-way taper, so the switch to goals-only is less of a jolt
STAGE3_SHAPING = 0.0                  # self-play on goals only, so nothing is left to exploit except the game
SHAPING_MODE = "chase"

N_COPIES = 4                          # parallel env copies (x2 agents each)
FIXED = {"baselines.scripted": 0.6, "baselines.scripted_box": 0.3, "baselines.random": 0.1}
STAGE1_WEIGHTS = FIXED                # stage 1 draws only from the fixed baselines
P_LATEST, P_OLDER, P_FIXED = 0.5, 0.2, 0.3   # stage 3: latest snapshot / older snapshot / baselines
POOL_INCLUDES_RANDOM_STAGE = True     # False: stage-2 checkpoints are not used as self-play opponents

# ---- resume (to continue an interrupted run) ----
RESUME = False                        # True: load existing snapshot folders into the opponent pool
NAME_TAG = ""                         # prefix for new snapshot names, e.g. "r2_", so old folders are not overwritten
STEP_OFFSET = 0                       # steps already trained before this run (for the log's step column)

EVAL_GAMES = 20
EVAL_OPPONENTS = ["baselines.scripted", "baselines.scripted_box", "baselines.random"]
PPO_KW = dict(
    learning_rate=3e-4,               # SB3 default; Adam on a small MLP
    n_steps=256,                      # per env copy: 256 x 8 = 2048 samples per update
    batch_size=256,                   # less noisy gradient than 64; 8 minibatches per epoch
    n_epochs=10,
    gamma=0.99,                       # 600-step horizon, goals are rare, so keep credit reasonably long
    gae_lambda=0.95,
    clip_range=0.2,                   # Schulman et al. 2017 default
    ent_coef=0.01,                    # small entropy bonus to keep exploring kicks
    device="cpu",
    verbose=0,
)
SEED = 0

for d in (SNAP_DIR, MODEL_DIR, "data"):
    os.makedirs(d, exist_ok=True)
for p in ("training/__init__.py", f"{SNAP_DIR}/__init__.py"):
    if not os.path.exists(p):
        open(p, "w", encoding="utf-8").close()

SNAP_PKG = SNAP_DIR.replace("/", ".")  # importable package path of the snapshot folder
random.seed(SEED)
snapshots = []                        # module names, oldest first
if RESUME:
    snapshots = [f"{SNAP_PKG}.{d}" for d in sorted(os.listdir(SNAP_DIR))
                 if os.path.isdir(os.path.join(SNAP_DIR, d)) and not d.startswith("__")]
    print(f"resume: {len(snapshots)} snapshots loaded into the pool")


def make_env(opponent, shaping, seed):
    env = TeamVsEnv(opponent=opponent, tier=TIER, shaping=shaping, shaping_mode=SHAPING_MODE, seed=seed)
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    return ss.concat_vec_envs_v1(env, N_COPIES, num_cpus=0, base_class="stable_baselines3")


def export(model, name):
    """Save the model and export it as a numpy-only team folder. Returns the module name."""
    path = f"{MODEL_DIR}/{name}.zip"
    model.save(path)
    out = f"{SNAP_DIR}/{name}"
    subprocess.run([sys.executable, "tools/export_team.py", path, out, "--tier", TIER],
                   check=True, env={**os.environ, "PYTHONUTF8": "1"})
    return f"{SNAP_PKG}.{name}"


def evaluate(module, stage, chunk, steps, trained_vs):
    rows = []
    for opp in EVAL_OPPONENTS:
        res = subprocess.run([sys.executable, "-m", "grid2v2.match", "--red", module, "--blue", opp,
                              "--games", str(EVAL_GAMES), "--seed", str(1000 + steps // CHUNK)],
                             capture_output=True, text=True, env={**os.environ, "PYTHONUTF8": "1"})
        out = res.stdout
        m = re.search(r"W(\d+) D(\d+) L(\d+), goals (\d+)-(\d+)", out)
        if not m:
            print("EVAL FAILED:", (out + res.stderr)[-600:])
            continue
        if re.search(r"forfeits \[\(", out):           # a forfeit is a crash, not a result: do not log it
            print(f"  eval vs {opp}: FORFEITS (team failed to load or crashed), not logged:")
            print("  ", out[-400:])
            continue
        w, d, l, gf, ga = map(int, m.groups())
        rows.append([stage, chunk, steps, trained_vs, opp, w, d, l, gf, ga])
        print(f"  eval vs {opp}: W{w} D{d} L{l} goals {gf}-{ga}")
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["stage", "chunk", "steps", "trained_vs", "eval_opp", "W", "D", "L", "GF", "GA"])
        wr.writerows(rows)


def pick_stage1():
    names, w = zip(*STAGE1_WEIGHTS.items())
    return random.choices(names, weights=w)[0]


def pick_random():
    return "baselines.random"


def pick_selfplay():
    r = random.random()
    if snapshots and r < P_LATEST:
        return snapshots[-1]
    if len(snapshots) > 1 and r < P_LATEST + P_OLDER:
        return random.choice(snapshots[:-1])
    names, w = zip(*FIXED.items())
    return random.choices(names, weights=w)[0]


def build_model(env):
    """Continue from START_FROM if it exists and matches this tier; otherwise start from scratch."""
    if START_FROM and os.path.exists(START_FROM):
        try:
            model = PPO.load(START_FROM, env=env, **{k: v for k, v in PPO_KW.items() if k != "verbose"})
            print("continuing from", START_FROM)
            return model
        except Exception as e:                          # e.g. action-space mismatch (9-way model on a 53-way env)
            print(f"could not continue from {START_FROM} ({type(e).__name__}: {e}); training from scratch")
    set_random_seed(SEED)                               # seeds python, numpy and torch; env.seed() is not available here
    return PPO("MlpPolicy", env, **PPO_KW)


def run():
    print(f"tier = {TIER}; snapshots in {SNAP_DIR}; log {LOG}")
    env = make_env("baselines.scripted", STAGE1_SHAPING, SEED)
    print("action space:", env.action_space)
    model = build_model(env)
    env.close()

    stages = (
        (1, STAGE1_CHUNKS, STAGE1_SHAPING, pick_stage1),
        (2, STAGE2_CHUNKS, STAGE2_SHAPING, pick_random),
        (3, STAGE3_CHUNKS, STAGE3_SHAPING, pick_selfplay),
    )
    steps = STEP_OFFSET
    for stage, n_chunks, shaping, pick in stages:
        for c in range(n_chunks):
            opp = pick()
            print(f"[stage {stage} chunk {c + 1}/{n_chunks}] training vs {opp}")
            env = make_env(opp, shaping, SEED + steps // CHUNK)
            model.set_env(env)
            model.learn(CHUNK, reset_num_timesteps=False)
            env.close()
            steps += CHUNK
            name = f"{NAME_TAG}s{stage}_{c + 1:02d}"
            module = export(model, name)
            if stage != 2 or POOL_INCLUDES_RANDOM_STAGE:
                snapshots.append(module)
            evaluate(module, stage, c + 1, steps, opp)
    model.save(f"{MODEL_DIR}/{NAME_TAG}final.zip")
    print("done; log in", LOG)


if __name__ == "__main__":
    run()