"""ppo_selfplay_fine_v5 — exported PPO team (fine tier).  See agent.py."""
from .agent import PolicyAgent

TIER = "box"


def make_team(team, agent_ids, env):
    shared = PolicyAgent.load_shared()
    return {a: PolicyAgent(env.adapters[a], env.rink, index=i, shared=shared) for i, a in enumerate(agent_ids)}
