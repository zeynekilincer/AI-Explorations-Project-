# Dribble Wizards: AI Explorations ROBO-SOCCER project

Faith Hamilton and Zeynep Kilincer

## Layout
- `teams/<team_name>/`: final team folder (same one uploaded to the tournament dropbox)
- `training/`: scripts that produced the weights
- `models/`: checkpoints referred to in the report
- `data/`: training logs, evaluation results, tables behind the figures
- `supplementary/`: rendered match, behavior clips, screenshots

`grid2v2/` and `baselines/` are not included; copy them from the course arena.

## Run a match
From the arena root:
python -m grid2v2.match --red teams.<team_name> --blue baselines.scripted --games 3

## How training was run
- Initial PPO (Tier 1, vs Random): `python training/train_ppo_first.py`
- Curriculum PPO: `python training/train_ppo_curriculum.py`
- Three-stage + self-play (Box): `python training/train_selfplay_box_v5.py`
Run from the arena root. Evaluation logs are saved in `data/`.
[Add Python/package versions, seed, and approximate run time.]

## AUTHORSHIP

### Who wrote what
- Zeynep Kilincer: [PPO training scripts, training and evaluation, report Section II.C]
- Faith Hamilton: [tactical agent / hybrid rules, report Section II.B]

### Provided by the course (not written by us)
- `grid2v2/`, `baselines/` (including `ScriptedAgent`, `physics.simulate`/`predict`)
- `tools/vs_env.py` (TeamVsEnv), `tools/export_team.py`; our training scripts
  are adapted from these.

### Libraries
Stable-Baselines3, SuperSuit, PettingZoo, PyTorch, NumPy.

### AI assistance
Tool: Claude (Anthropic), used in 
Tool: Chatgpt (OpenAI), used in
We reviewed and can explain all AI-assisted code.
