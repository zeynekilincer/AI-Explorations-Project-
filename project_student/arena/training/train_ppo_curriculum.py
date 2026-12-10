"""Continue the original PPO for 500k steps against Random + Scripted.
"""

import sys
import time
from pathlib import Path

import supersuit as ss
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.utils import set_random_seed

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.vs_env import TeamVsEnv
from tools.export_team import export


SOURCE = ROOT / "models" / "ppo_1m.zip"
OUTPUT = ROOT / "models" / "ppo_curriculum_500k.zip"
TEAM = ROOT / "teams" / "ppo_curriculum_500k"
EXTRA_STEPS = 500_000


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Pretrained PPO not found: {SOURCE}")
    if OUTPUT.exists() or TEAM.exists():
        raise FileExistsError("Curriculum output already exists; keep it and use a different name.")

    # Stage 2: keep the learned network and optimizer, change the opponents.
    env = TeamVsEnv(
        opponent="baselines.random,baselines.scripted",
        tier="discrete",
        shaping=0.1,
        shaping_mode="chase",
        seed=0,
    )
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, 4, num_cpus=0, base_class="stable_baselines3")

    try:
        set_random_seed(0)
        # seed=None avoids ConcatVecEnv.seed() error 
        # Loading preserves the original PPO hyperparameters and trained weights.
        model = PPO.load(str(SOURCE), env=env, device="cpu", seed=None)
        print(f"Loaded {SOURCE.name}: {model.num_timesteps:,} steps already trained")
        print(f"Continuing for {EXTRA_STEPS:,} steps against Random + Scripted")

        checkpoint = CheckpointCallback(
            save_freq=max(1, 100_000 // env.num_envs),
            save_path=str(ROOT / "models"),
            name_prefix="ppo_curriculum_500k",
        )
        start = time.monotonic()
        model.learn(total_timesteps=EXTRA_STEPS, callback=checkpoint, reset_num_timesteps=False)
        model.save(str(OUTPUT))
        print(f"Finished in {time.monotonic() - start:.1f}s; saved {OUTPUT}")
    finally:
        env.close()

    # A pure PPO team.
    export(str(OUTPUT), str(TEAM), "discrete")
    print(f"Exported {TEAM}")


if __name__ == "__main__":
    main()
