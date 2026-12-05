
"""Train a shared PPO policy for the Robo-Soccer 2v2 environment."""

import os

import supersuit as ss
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

from tools.vs_env import TeamVsEnv


# --------------------------------------------------
# 1. Training configuration
# --------------------------------------------------

TOTAL_TIMESTEPS = 1_000_000
CHECKPOINT_INTERVAL = 100_000

os.makedirs("models/checkpoints", exist_ok=True)


# --------------------------------------------------
# 2. Create the soccer training environment
# --------------------------------------------------

env = TeamVsEnv(
    opponent="baselines.random",
    tier="discrete",
    shaping=0.1,
    shaping_mode="chase",
    seed=0,
)


# --------------------------------------------------
# 3. Convert PettingZoo environment for SB3
# --------------------------------------------------

env = ss.pettingzoo_env_to_vec_env_v1(env)

env = ss.concat_vec_envs_v1(
    env,
    4,
    num_cpus=0,
    base_class="stable_baselines3",
)

print(f"Number of parallel agent environments: {env.num_envs}")


# --------------------------------------------------
# 4. Create the PPO model
# --------------------------------------------------

model = PPO(
    "MlpPolicy",
    env,
    learning_rate=3e-4,
    n_steps=256,
    batch_size=64,
    device="cpu",
    verbose=1,
)

# --------------------------------------------------
# 5. Configure checkpoint saving
# --------------------------------------------------

checkpoint_callback = CheckpointCallback(
    save_freq=max(CHECKPOINT_INTERVAL // env.num_envs, 1),
    save_path="models/checkpoints",
    name_prefix="ppo_chase",
    verbose=1,
)


# --------------------------------------------------
# 6. Train PPO
# --------------------------------------------------

print("Starting PPO training...")

model.learn(
    total_timesteps=TOTAL_TIMESTEPS,
    callback=checkpoint_callback,
)


# --------------------------------------------------
# 7. Save final trained model
# --------------------------------------------------

model.save("models/ppo_1m")

env.close()

print("Training completed!")
print("Final model: models/ppo_1m.zip")
print("Checkpoints: models/checkpoints/")
